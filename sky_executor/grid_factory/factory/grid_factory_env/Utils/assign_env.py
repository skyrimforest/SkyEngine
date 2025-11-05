from pogema.envs import PogemaLifeLong, GridConfig
import random
from typing import Optional
from sky_executor.grid_factory.factory.grid_factory_env.Utils.structure import (
    Machine,
    Operation,
)

# todo 这里还没更新


class PogemaLifeLongWithAssign(PogemaLifeLong):
    def __init__(self, grid_config=GridConfig(num_agents=2)):
        super().__init__(grid_config)
        # 机器相关信息
        self.machines = []
        self.activated_machines = []
        self.machine_process_time = []
        self.hash_machines = {}  # 从idx到machine的映射
        # 任务相关信息
        self.jobs = []
        self.pending_transfers = []  # Job层给的任务
        self.active_transfers = []  # 当前执行中的运输任务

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
            hash_machines[m.idx] = m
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
            "machines": [
                {
                    "machine_id": m.idx,
                    "pos": getattr(m, "pos", None),
                    "status": "busy" if getattr(m, "current_op", None) else "idle",
                    "current_op": getattr(m, "current_op", None),
                }
                for m in self.machines
            ]
        }

        infos = {"num_machines": len(self.machines)}
        return obs, infos

    def job_reset(self, jobs: list[Machine]):
        """重置任务状态"""
        self.jobs = jobs if jobs else []
        self.pending_transfers.clear()
        self.active_transfers.clear()
        # 返回obs和info
        obs = {
            "jobs": [
                {
                    "job_id": job.idx,
                    "operations": [
                        {
                            "op_id": op.idx,
                            "status": getattr(op, "status", "waiting"),
                            "machine_id": getattr(op, "machine_id", None),
                        }
                        for op in job.operations
                    ],
                }
                for job in self.jobs
            ],
            "pending_transfers": [],
        }
        infos = {"num_jobs": len(self.jobs)}
        return obs, infos

    def machine_step(self):
        """处理机器层"""
        finished_ops = []
        for m in self.activated_machines:
            current_op = getattr(m, "current_op", None)
            if (
                current_op is not None
                and self.machine_process_time[m.idx] >= current_op["proc_time"]
            ):
                # 工序完成
                self.activated_machines.remove(m)
                finished_ops.append(current_op)
                m.current_op = None
            self.machine_process_time[m.idx] += 1

    def job_step(self, actions=None):
        """
        Job 层根据当前job,输出routing tasks
        """
        observations, rewards, terminations, infos = {}, {}, {}, {}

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
        self.machine_step()

        # 执行分配层任务
        for agent_idx in range(self.grid_config.num_agents):
            on_goal = self.grid.on_goal(agent_idx)
            active = self.grid.is_active[agent_idx]

            if on_goal and active:
                rewards.append(1.0)
                # 根据机器位置添加机器到activated_machines中去
                target_machine: Machine = self.hash_machines[
                    self.grid.finishes_xy[agent_idx]
                ]
                target_machine.current_op = target_operation
                self.activated_machines.append(target_machine)

                # 根据assigner指定的动作给agv分配target
                self.grid.finishes_xy[agent_idx] = action.get(agent_idx, None)

            else:
                rewards.append(0.0)

            infos[agent_idx]["is_active"] = self.grid.is_active[agent_idx]

        # 返回需要的观察信息,包括machine的执行状态与坐标,agv当前的绝对坐标等状态等
        available_machine = [m for m in self.machines if m.current_op is None]
        obs = None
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
                LOGGER.info(f"[GridFactoryEnv] 任务完成：Job {task['job_id']}")
                self.active_transfers.remove(task)
