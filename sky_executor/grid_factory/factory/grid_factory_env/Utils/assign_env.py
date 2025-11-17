from pogema.envs import PogemaLifeLong, GridConfig
import random
from typing import Optional, List
from sky_executor.grid_factory.factory.grid_factory_env.Utils.structure import (
    Machine,
    Job,
    RoutingTask,
    AGV,
)


class PogemaLifeLongWithAssign(PogemaLifeLong):
    def __init__(self, grid_config=GridConfig(num_agents=2), random_target=False, padding_init_request=True):
        super().__init__(grid_config)
        self.env_timeline = 0
        self.random_target = random_target
        self.padding_init_request = padding_init_request
        # machine机器相关信息
        self.machines: List[Machine] = []
        self.activated_machines: List[Machine] = []
        self.machine_process_time = {}
        self.finish_operations = []
        self.hash_machines = {}  # 从idx到machine的映射
        # job任务相关信息
        self.jobs: List[Job] = []
        self.op_location_cache: dict[tuple[int, int], tuple[int, int]] = {}  # (job_id, op_id) -> location
        self.pending_transfers: List[RoutingTask] = []  # Job层达到ready_time的任务,按理应执行的任务

        self.transfers_to_assign: List[RoutingTask] = []  # 待分配任务
        self.active_transfers: List[RoutingTask] = []  # 当前执行中的运输任务
        # AGV相关的路由信息由pogema本身管理
        self.agv_current_task: List[RoutingTask | None] = [None] * self.grid_config.num_agents  # 当前的路由任务
        self.agv_finished_tasks: List[List[RoutingTask]] = [[] for _ in range(self.grid_config.num_agents)]  # 当前已完成的任务

    def get_agv_info(self):
        agv_list = []
        for idx in range(self.grid_config.num_agents):
            agv_list.append(
                AGV(
                    id=idx,  # agent 索引
                    pos=self.grid.positions_xy[idx],  # 当前坐标
                    current_task=self.agv_current_task[idx],  # 正在执行的任务 或 None
                    finished_tasks=self.agv_finished_tasks[idx],  # 已完成任务（可选）
                )
            )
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
            if self.padding_init_request:
                # 填充初始目标
                self.grid.finishes_xy[idx] = random.choice(
                    self.grid_config.possible_targets_xy
                )
                # 构造填充初始transfer_requests
                self.agv_current_task[idx] = None
            else:
                # 不填充初始目标
                self.grid.finishes_xy[idx] = self.grid.positions_xy[idx]
                self.agv_current_task[idx] = None

        if return_info:
            return self._obs(), self._get_infos()
        return self._obs()

    def create_hash_machines(self):
        """创建从idx到machine的映射"""
        hash_machines = {}
        for m in self.machines:
            hash_machines[m.location] = m
        return hash_machines

    def machine_reset(
            self,
            machines: list[Machine],
    ):
        """重置所有机器"""
        self.machines = machines if machines else []
        self.activated_machines = []
        self.machine_process_time = {m.id: 0 for m in self.machines}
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
        obs = {"jobs": self.jobs, "machines": self.machines}
        infos = {"num_jobs": len(self.jobs)}
        return obs, infos

    def machine_process(self):
        """处理机器的任务推进。修复点：
           - 若 machine.current_op is None，清理 activated_machines（避免占位）
           - 给有 current_op 的机器推进计时器并判断完成
           - 完成后统一后处理：移除 activated、重置计时器、记录完成时间等
        """
        finished = []  # 当前时间步完成的机器
        print(f"activated_machines:{self.activated_machines}")
        for m in list(self.activated_machines):  # 用 list(...) 防止遍历时修改
            current_op = getattr(m, "current_op", None)
            print(f"当前机器{m.id}正在处理任务{m.current_op.job_id} job {m.current_op.op_id} op")

            # 没有操作，无法推进，跳过
            if current_op is None:
                self.activated_machines.remove(m)
                self.machine_process_time[m.id] = 0

            # 推进处理时间
            self.machine_process_time[m.id] += 1

            # 判断是否完成
            if self.machine_process_time[m.id] >= current_op.proc_time:
                finished.append((m, current_op))

        # 后处理：统一移除已完成机器并记录
        if finished:
            print(f"machine_process,当前完成的操作为:{finished}")
            print(f"machine_process,当前计时器为:{self.machine_process_time}")
        # 后处理：统一从 activated_machines 删除
        for m, op in finished:
            self.activated_machines.remove(m)
            self.machine_process_time[m.id] = 0
            op.release = self.env_timeline  # 记录做完的时间
            self.finish_operations.append(op)
            m.current_op = None

    def job_step(self, actions=None):
        """
        Job 层根据当前job,输出routing tasks
        """
        # 动作:append 到 pending_transfers
        if actions is not None:
            # 新的转运请求加入 pending_transfers
            new_transfers = actions.get("transfer_requests", [])
            self.pending_transfers = new_transfers

        rewards = {}
        terminations = {}
        truncations = {}
        infos = {}

        observations = {
            "jobs": self.jobs,
            "machines": self.machines,
        }

        return observations, rewards, terminations, truncations, infos

    def get_relative_position(self, tuples, padding=4):
        if isinstance(tuples, tuple):
            new_tuples = (tuples[0] + padding, tuples[1] + padding)
        else:
            tuple_list = tuples
            new_tuples = []
            for tu in tuple_list:
                tu0 = tu[0] + padding
                tu1 = tu[1] + padding
                new_tuples.append((tu0, tu1))
        return new_tuples

    def task_step(self, action: dict):
        """处理任务层,合并任务、移除已分配、整理可调度任务"""
        # === Step 0. 整理任务集合 ===
        print()
        print(f"==========看这里:{action}==========")
        assignments = action.get("assignments", {})  # 新分配的任务
        last_step_transfers = action.get("pending_transfers", [])  # 上一步未执行完的任务

        # === Step 1. 合并未完成的transfer ===
        all_new_requests = self.pending_transfers  # pending_transfers: Job层本周期新增的任务
        self.pending_transfers = []  # 清空，避免重复加入
        self.transfers_to_assign = last_step_transfers + all_new_requests

        # === Step 2. 更新Job操作的source位置 ===
        # for agv_id, assigned_transfer in assignments.items():
        #     job_id = assigned_transfer["job_id"]
        #     op_id = assigned_transfer["op_id"]
        #     destination = assigned_transfer["destination"]
        #
        #     # 缓存该操作的输出位置
        #     self.op_location_cache[(job_id, op_id)] = destination
        #
        #     # 更新依赖该操作的下游操作source
        #     job = self.jobs[job_id]
        #     for next_op_id in range(op_id + 1, len(job.ops)):
        #         next_task = job.ops[next_op_id]
        #         deps = getattr(next_task, "deps", [op_id])  # 默认顺序依赖
        #         if op_id in deps:
        #             next_task.source = destination

        # === Step 3. 推进机器处理逻辑 ===
        self.machine_process()

        # === Step 4. 处理每个AGV的当前任务 ===
        infos = [dict() for _ in range(self.grid_config.num_agents)]
        # 采取动作: 根据assigner的指派,将任务分配给agv
        print(f"当前分配策略:{assignments}")
        for agent_idx in range(self.grid_config.num_agents):
            on_goal = self.grid.on_goal(agent_idx)
            active = self.grid.is_active[agent_idx]
            current_transfer = self.agv_current_task[agent_idx]
            print(f"AGV {agent_idx} 当前任务:{current_transfer}")
            if on_goal and active:
                # --- Case A: AGV 到达目标位置 该周期刚放下物料后,必然不可能接收到新的物料---
                if current_transfer is not None:
                    # 根据机器位置添加机器到activated_machines中去
                    pos = self.grid.finishes_xy[agent_idx]
                    job_id = current_transfer.job_id
                    op_id = current_transfer.op_id

                    target_machine: Optional[Machine] = self.hash_machines.get(pos, None)
                    print(
                        f"AGV {agent_idx} 运输到机器 {target_machine.id} {self.agv_current_task[agent_idx].job_id}job {self.agv_current_task[agent_idx].op_id}operation.")

                    current_op = self.jobs[job_id].ops[op_id]
                    current_op.due = self.env_timeline  # 记录当前到达的时间
                    target_machine.current_op = current_op
                    print(f"machine_process,当前机器为:{target_machine}")
                    if target_machine.id not in [m.id for m in self.activated_machines]:
                        self.activated_machines.append(target_machine)
                        print(f"machine_process,所有激活的机器为:{self.activated_machines}")
                        self.machine_process_time[target_machine.id] = 0  # 关键：重置该机器的计时器，保证从0开始计时

                    # ✅ 更新该任务状态为完成
                    self.agv_finished_tasks[agent_idx].append(current_transfer)  # 记录该任务完成
                    if current_transfer in self.active_transfers:  # 该任务不再为active
                        self.active_transfers.remove(current_transfer)
                    self.agv_current_task[agent_idx] = None  # 清空当前AGV的任务
                # --- Case B: AGV 空闲且有新任务分配 ---
            if current_transfer is None:
                if self.random_target == True:  # 若指定随机分配
                    self.grid.finishes_xy[agent_idx] = random.choice(self.grid_config.possible_targets_xy)
                    continue
                if assignments.get(agent_idx) is not None:
                    new_transfer = assignments[agent_idx]
                    self.agv_current_task[agent_idx] = new_transfer
                    self.active_transfers.append(new_transfer)
                    self.grid.finishes_xy[agent_idx] = new_transfer.destination
                    print(
                        f"AGV {agent_idx} 开始运输{assignments[agent_idx].job_id}job {assignments[agent_idx].op_id}operation.")
            infos[agent_idx]["is_active"] = self.grid.is_active[agent_idx]

        # 返回需要的观察信息,包括当前可用的machine的执行状态与坐标,agv当前的绝对坐标等状态等
        obs = {
            "machines": [m for m in self.machines if m.current_op is None],
            "pending_transfers": self.transfers_to_assign,
            "agents": self.get_agv_info(),
        }
        terminated = [False] * self.grid_config.num_agents
        truncated = [False] * self.grid_config.num_agents
        print("========== 一次演进结束 ==========")
        print()
        return obs, [], terminated, truncated, infos

    def step(self, action: list):
        """移动小车"""
        rewards = []
        infos = [dict() for _ in range(self.grid_config.num_agents)]
        # 移动agents
        self.move_agents(action)
        # 将确认其是否on_target的职责移给task_step
        # 返回需要的观察信息,也就是正常的pogema信息
        obs = self._obs()
        terminated = [False] * self.grid_config.num_agents
        truncated = [False] * self.grid_config.num_agents

        self.env_timeline += 1
        return obs, rewards, terminated, truncated, infos
