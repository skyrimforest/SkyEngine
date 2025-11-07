from pogema.envs import PogemaLifeLong, GridConfig
import random
from typing import Optional, List
from sky_executor.grid_factory.factory.grid_factory_env.Utils.structure import (
    Machine,
    Job, RoutingTask, AGV
)


class PogemaLifeLongWithAssign(PogemaLifeLong):
    def __init__(self, grid_config=GridConfig(num_agents=2)):
        super().__init__(grid_config)
        # 机器相关信息
        self.machines: List[Machine] = []
        self.activated_machines: List[Machine] = []
        self.machine_process_time = []
        self.hash_machines = {}  # 从idx到machine的映射
        # 任务相关信息
        self.jobs: List[Job] = []
        self.pending_transfers: List[RoutingTask] = []  # Job层给的任务
        self.active_transfers: List[RoutingTask] = []  # 当前执行中的运输任务
        # AGV相关的路由信息由pogema本身管理
        self.agv_current_task: List[RoutingTask | None] = [None] * self.grid_config.num_agents
        self.agv_finished_tasks: List[List[RoutingTask]] = [[]] * self.grid_config.num_agents

    def get_agv_info(self):
        agv_list = []
        for idx in range(self.grid_config.num_agents):
            agv_list.append(AGV(
                id=idx,  # agent 索引
                pos=self.grid.positions_xy[idx],  # 当前坐标
                current_task=self.agv_current_task[idx],  # 正在执行的任务 或 None
                finished_tasks=self.agv_finished_tasks[idx]  # 已完成任务（可选）
            ))
        return agv_list

    def reset(
            self,
            seed: Optional[int] = None,
            return_info: bool = True,
            options: Optional[dict] = None,
    ):
        super().reset(seed, return_info, options)
        # 重新分配可能的目标
        for idx in range(self.grid_config.num_agents):
            self.grid.finishes_xy[idx] = random.choice(
                self.grid_config.possible_targets_xy
            )
        if return_info:
            return self._obs(), self._get_infos()
        return self._obs()

    def create_hash_machines(self):
        """创建从idx到machine的映射"""
        hash_machines = {}
        for m in self.machines:
            hash_machines[m.id] = m
        return hash_machines

    def machine_reset(
            self,
            machines: list[Machine],
    ):
        """重置所有机器"""
        self.machines = machines if machines else []
        self.activated_machines = [] * len(self.machines)
        self.machine_process_time = [0] * len(self.machines)
        self.hash_machines = self.create_hash_machines()
        # 返回obs和info
        obs = {
            "machines": self.machines,
            "pending_transfers": self.pending_transfers,
            "agents": self.get_agv_info(),
        }

        infos = {"num_machines": len(self.machines)}
        return obs, infos

    def job_reset(self, jobs: list[Job]):
        """重置任务状态"""
        self.jobs = jobs if jobs else []
        self.pending_transfers.clear()
        self.active_transfers.clear()
        # 返回obs和info
        obs = {
            "jobs": self.jobs,
            "machines": self.machines
        }
        infos = {"num_jobs": len(self.jobs)}
        return obs, infos

    def machine_process(self):
        """处理机器的任务推进,应该在assign层,machine处理后自由资源可以交给assign层处理"""
        finished_ops = []
        for m in self.activated_machines:
            current_op = getattr(m, "current_op", None)
            if (
                    current_op is not None
                    and self.machine_process_time[m.id] >= current_op["proc_time"]
            ):
                # 工序完成
                self.activated_machines.remove(m)
                finished_ops.append(current_op)
                m.current_op = None
            self.machine_process_time[m.id] += 1

    def job_step(self, actions=None):
        """
        Job 层根据当前job,输出routing tasks
        """
        observations, rewards, terminations, infos = {}, {}, {}, {}

        # 采取动作:append 到 pending_transfers
        if actions is not None:
            # 新的转运请求加入 pending_transfers
            new_transfers = actions.get("transfer_requests", [])
            self.pending_transfers.extend(new_transfers)

        rewards = {}
        terminations = {}
        truncations = {}
        infos = {}

        observations = {
            "jobs": self.jobs,
            "machines": self.machines,
        }

        return observations, rewards, terminations, truncations, infos

    def task_step(self, action: dict):
        """处理任务层"""
        rewards = []
        infos = [dict() for _ in range(self.grid_config.num_agents)]
        # 推进机器层的机械执行
        self.machine_process()

        # 采取动作: 根据assigner的指派,将任务分配给agv
        for agent_idx in range(self.grid_config.num_agents):
            on_goal = self.grid.on_goal(agent_idx)
            active = self.grid.is_active[agent_idx]

            if on_goal and active:
                rewards.append(1.0)
                # 根据机器位置添加机器到activated_machines中去
                target_machine: Machine = self.hash_machines[
                    self.grid.finishes_xy[agent_idx]
                ]
                # todo
                target_machine.current_op = target_operation
                self.activated_machines.append(target_machine)

                # 根据assigner指定的动作给agv分配target
                self.grid.finishes_xy[agent_idx] = action.get(agent_idx, None)

            else:
                rewards.append(0.0)

            infos[agent_idx]["is_active"] = self.grid.is_active[agent_idx]

        # 返回需要的观察信息,包括当前可用的machine的执行状态与坐标,agv当前的绝对坐标等状态等
        obs = {
            "machines": [m for m in self.machines if m.current_op is None],
            "pending_transfers": self.pending_transfers,
            "agents": self.get_agv_info(),
        }
        terminated = [False] * self.grid_config.num_agents
        truncated = [False] * self.grid_config.num_agents
        return obs, rewards, terminated, truncated, infos

    def step(self, action: list):
        """移动小车"""
        rewards = []
        infos = [dict() for _ in range(self.grid_config.num_agents)]
        # 移动agents
        self.move_agents(action)
        # 返回需要的观察信息,也就是正常的pogema信息
        obs = self._obs()
        terminated = [False] * self.grid_config.num_agents
        truncated = [False] * self.grid_config.num_agents
        return obs, rewards, terminated, truncated, infos

    # todo 这里没有check是否有用
    def activate_task(self):
        """
        上层只负责：pending / active 任务列表、激活任务、接收完成任务回调
        """
        ready_tasks = [
            t for t in self.pending_transfers if t["ready_time"] <= self.env_timeline
        ]
        for task in ready_tasks:
            self.assigner_env.add_task(task)  # 上层只把任务提交给 assign 环境
            self.pending_transfers.remove(task)

    def update_transfer_status(self, assigner_info):
        """同步 Pogema-Assign 环境完成任务状态"""
        finished_tasks = assigner_info.get("finished_tasks", [])
        for task in finished_tasks:
            if task in self.active_transfers:
                self.active_transfers.remove(task)
