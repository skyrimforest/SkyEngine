"""
@Project ：SkyEngine
@File    ：coordinator.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/10/27 22:37
"""

from sky_executor.grid_factory.factory.Component.JobSolver.template_solver.job_solver import (
    JobSolver,
)
from sky_executor.grid_factory.factory.Component.RouteSolver.template_solver.route_solver import (
    RouteSolver,
)
from sky_executor.grid_factory.factory.Component.Assigner.template_assigner.assigner import (
    Assigner,
)
from sky_executor.grid_factory.factory.Component.RouteSolver.route_solver_factory import \
    RouteSolverFactory
from sky_executor.grid_factory.factory.Component.JobSolver.job_solver_factory import JobSolverFactory
from sky_executor.grid_factory.factory.Component.Assigner.assigner_factory import AssignerFactory
from sky_executor.grid_factory.factory.Metrics.schedule_revision import (
    ScheduleRevisionTracker,
)
from copy import deepcopy


class Coordinator:
    """
    每次step时都进行调用。

    支持运输感知: 通过 transfer_time_estimator 参数传入真实运输时间预估，
    FJSP 调度器会在机器选择时考虑运输代价。
    """

    def __init__(
            self,
            job_solver: JobSolver|str = None,
            route_solver: RouteSolver|str = None,
            assigner: Assigner|str = None,
            job_solver_kwargs: dict = None,
            route_solver_kwargs: dict = None,
            assigner_kwargs: dict = None,
            transfer_time_estimator=None,
    ):
        self.transfer_time_estimator = transfer_time_estimator

        # RouteSolver 初始化
        if isinstance(route_solver, str):
            self.route_solver = RouteSolverFactory.create(route_solver, **(route_solver_kwargs or {}))
        elif route_solver is not None:
            self.route_solver = route_solver
        else:
            # todo 删了
            self.route_solver = RouteSolverFactory.create("astar")

        # JobSolver 初始化 — 注入 transfer_time_estimator
        if job_solver_kwargs is None:
            job_solver_kwargs = {}
        if transfer_time_estimator is not None and "transfer_time_estimator" not in job_solver_kwargs:
            job_solver_kwargs["transfer_time_estimator"] = transfer_time_estimator

        if isinstance(job_solver, str):
            self.job_solver = JobSolverFactory.create(job_solver, **(job_solver_kwargs or {}))
        elif job_solver is not None:
            self.job_solver = job_solver
        else:
            # todo 删了
            self.job_solver = JobSolverFactory.create("greedy", **(job_solver_kwargs or {}))

        # Assigner 初始化
        if isinstance(assigner, str):
            self.assigner = AssignerFactory.create(assigner, **(assigner_kwargs or {}))
        elif assigner is not None:
            self.assigner = assigner
        else:
            self.assigner = AssignerFactory.create("random")
        self.schedule_revision_tracker = ScheduleRevisionTracker()

    @staticmethod
    def _global_route_observation(task_observation, agent_count):
        obstacles = task_observation.get("obstacle_grid")
        agents = task_observation.get("agents") or []
        if obstacles is None:
            raise ValueError(
                "global RouteSolver requires task_observation.obstacle_grid"
            )
        agents_by_id = {
            int(getattr(agent, "id", index)): agent
            for index, agent in enumerate(agents)
        }
        observations = []
        for agent_id in range(agent_count):
            agent = agents_by_id.get(agent_id)
            if agent is None:
                raise ValueError(
                    f"global RouteSolver is missing AGV {agent_id}"
                )
            position = tuple(int(value) for value in agent.pos)
            task = getattr(agent, "current_task", None)
            goal = (
                getattr(task, "current_goal", None)
                if task is not None
                else None
            )
            observations.append(
                {
                    "global_obstacles": obstacles,
                    "global_xy": position,
                    "global_target_xy": (
                        tuple(int(value) for value in goal)
                        if goal is not None
                        else position
                    ),
                }
            )
        return observations

    def decide(self, obs):
        # 解包输入
        job_observation = obs.get("job_observation", None)  # 当前的Job，解析出任务
        assert job_observation is not None, "请提供机器观测信息"
        agent_observation = obs.get("agent_observation", None)  # Pogema处理即可
        assert agent_observation is not None, "请提供智能体观测信息"
        task_observation = obs.get("task_observation", None)  # 当前完成任务的AGV、任务列表、Machine列表等
        assert task_observation is not None, "请提供任务观测信息"

        # 1 获取 Job 层计划
        if hasattr(self.job_solver, "set_context"):
            self.job_solver.set_context(task_observation)
        job_decision = self.job_solver.plan(job_observation)
        if hasattr(self.job_solver, "get_schedule_audit"):
            self.schedule_revision_tracker.observe(
                self.job_solver.get_schedule_audit(),
                timeline=task_observation.get("env_timeline"),
            )

        # 2 获取 环境状态 并分配
        assign_decision = self.assigner.plan(task_observation)
    
        # 3 获取 Route 层动作
        if hasattr(self.route_solver, "set_context"):
            self.route_solver.set_context(task_observation)
        route_observation = agent_observation
        if getattr(self.route_solver, "observation_mode", "local") == "global":
            route_observation = self._global_route_observation(
                task_observation,
                len(agent_observation),
            )
        route_decision = self.route_solver.plan(route_observation)

        # 4 任务结算层,确定当前已经完成的任务,交付给协调器
        return {
            "job_actions": job_decision,
            "agent_actions": route_decision,
            "assign_actions": assign_decision,
        }

    @staticmethod
    def _component_state(component):
        if hasattr(component, "get_state"):
            return deepcopy(component.get_state())
        return {"attributes": deepcopy(vars(component))}

    @staticmethod
    def _restore_component(component, state):
        if hasattr(component, "set_state"):
            component.set_state(deepcopy(state))
            return
        vars(component).clear()
        vars(component).update(deepcopy(state.get("attributes", {})))

    def get_state(self) -> dict:
        return {
            "schema_version": "skycausal.coordinator-state.v1",
            "job_solver": self._component_state(self.job_solver),
            "route_solver": self._component_state(self.route_solver),
            "assigner": self._component_state(self.assigner),
            "schedule_revision_tracker": (
                self.schedule_revision_tracker.get_state()
            ),
        }

    def set_state(self, state: dict) -> None:
        self._restore_component(self.job_solver, state["job_solver"])
        self._restore_component(self.route_solver, state["route_solver"])
        self._restore_component(self.assigner, state["assigner"])
        self.schedule_revision_tracker.set_state(
            state.get("schedule_revision_tracker", {})
        )

    def get_schedule_nervousness(self) -> dict:
        return {
            **self.schedule_revision_tracker.get_metrics(),
            "schedule_revision_events": (
                self.schedule_revision_tracker.get_events()
            ),
        }
