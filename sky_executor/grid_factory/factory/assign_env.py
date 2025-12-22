from pogema.envs import PogemaLifeLong, GridConfig
import random
from typing import Optional, List, Dict
from sky_executor.grid_factory.factory.Utils.structure import (
    Machine,
    Job,
    RoutingTask,
    AGV,
    Operation,
)
import pickle, copy, json


class PogemaLifeLongWithAssign(PogemaLifeLong):
    def __init__(
        self,
        grid_config=GridConfig(num_agents=2),
        random_target=False,
        padding_init_request=True,
        debug_mode=False,
    ):
        super().__init__(grid_config)
        self.debug_mode = debug_mode  # 用于调试
        self.env_timeline = 0
        self.random_target = random_target
        self.padding_init_request = padding_init_request
        # machine机器相关信息
        self.machines: List[Machine] = []
        self.activated_machines: List[Machine] = []
        self.machine_process_time = {}
        self.hash_machines = {}  # 从(x,y)到machine的映射
        # job任务相关信息
        self.jobs: List[Job] = []
        self.hash_operations: Dict[tuple[int, int], Operation] = (
            {}
        )  # 从(job_id,op_id)到operation的映射
        self.pending_transfers: List[RoutingTask] = (
            []
        )  # Job层达到ready_time的任务,按理应执行的任务

        self.transfers_to_assign: List[RoutingTask] = []  # 待分配任务
        self.active_transfers: List[RoutingTask] = []  # 当前执行中的运输任务
        # AGV相关的路由信息由pogema本身管理
        self.agv_current_task: List[RoutingTask | None] = [
            None
        ] * self.grid_config.num_agents  # 当前的路由任务
        self.agv_finished_tasks: List[List[RoutingTask]] = [
            [] for _ in range(self.grid_config.num_agents)
        ]  # 当前已完成的任务
        self.agv_stats = {
            i: {"dist": 0, "loaded": 0, "empty": 0, "idle": 0}
            for i in range(self.grid_config.num_agents)
        } # 当前agv的状态

    def get_agv_info(self):
        agv_list = []
        if not hasattr(self, "agv_stats"):
            self.agv_stats = {
                i: {"dist": 0, "loaded": 0, "empty": 0, "idle": 0}
                for i in range(self.grid_config.num_agents)
            }

        for idx in range(self.grid_config.num_agents):
            stats = self.agv_stats[idx]
            agv_list.append(
                AGV(
                    id=idx,
                    pos=self.grid.positions_xy[idx],
                    current_task=self.agv_current_task[idx],
                    finished_tasks=self.agv_finished_tasks[idx],
                    # 填入统计数据
                    total_distance=stats["dist"],
                    total_loaded_time=stats["loaded"],
                    total_empty_time=stats["empty"],
                    total_idle_time=stats["idle"],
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

    def create_hash_operations(self):
        """创建从idx到operation的映射
        
        关键：确保 hash_operations 中的 Operation 对象就是 job.ops 中的同一个对象（引用相同）
        这样修改任一引用的属性时，另一引用也会自动更新
        """
        hash_operations = {}
        for job in self.jobs:
            for op in job.ops:
                # 直接使用 job.ops 中的引用，不创建副本
                hash_operations[(job.job_id, op.op_id)] = op
        return hash_operations

    def machine_reset(
        self,
        machines: list[Machine],
    ):
        """重置所有机器"""
        self.machines = machines if machines else []
        self.grid_config.possible_targets_xy = [
            m.location for m in self.machines
        ]  # 设置可能的机器位置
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
        self.hash_operations = self.create_hash_operations()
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
        for m in list(self.activated_machines):  # 用 list(...) 防止遍历时修改
            current_op = getattr(m, "current_op", None)
            # 没有操作，无法推进，跳过
            if current_op is None:
                self.activated_machines.remove(m)
                self.machine_process_time[m.id] = 0
                continue

            # 这里的 current_op 可能是来自 Machine 对象的引用
            # 为了保险起见，我们始终通过 hash_operations 获取该操作的“真身”进行状态修改
            hash_op = (current_op.job_id, current_op.op_id)

            # --- [Metrics] 记录开始加工时间 ---
            if self.machine_process_time[m.id] == 0:
                self.hash_operations[hash_op].start_process_at = self.env_timeline
                self.hash_operations[hash_op].status = "PROCESSING"

            # 推进处理时间
            self.machine_process_time[m.id] += 1
            # --- [Metrics] 累加机器工作时间 ---
            m.total_work_time += 1

            # 判断是否完成
            if self.machine_process_time[m.id] >= current_op.proc_time:
                finished.append((m, current_op))

        # 后处理：统一从 activated_machines 删除
        for m, op in finished:
            self.activated_machines.remove(m)
            self.machine_process_time[m.id] = 0
            # --- [Metrics] 记录完成信息 ---
            hash_op = (op.job_id, op.op_id)

            self.hash_operations[hash_op].finish_process_at = self.env_timeline
            self.hash_operations[hash_op].status = "FINISHED"

            # 这里的 release 更新为完成时间，方便下一个工序判断 ready
            # op.release = self.env_timeline

            # --- [Metrics] 记录 Machine 完成的任务 ---
            m.processed_ops_count += 1
            m.history_ops.append(
                (op.job_id, op.op_id, op.start_process_at, op.finish_process_at)
            )

            m.current_op = None

            # --  - [Metrics] 检查 Job 是否全部完成 ---
            job = self.jobs[op.job_id]
            # 注意：由于 job.ops 中的 Operation 对象和 hash_operations 中的对象应该是同一个引用，
            # 修改 hash_operations 中的状态应该也会反映在 job.ops 中
            # 但如果出现问题，可以改为直接检查 hash_operations 中的状态
            
            # 双重检查：既检查 job.ops 中的对象，也检查 hash_operations 中的对象
            job_ops_completed = job.is_completed
            hash_ops_completed = all(
                self.hash_operations[(job.job_id, op_inner.op_id)].status == "FINISHED"
                for op_inner in job.ops
            )
            
            # DEBUG 输出
            if self.debug_mode:
                print(f"[ASSIGN_ENV_DEBUG] Timeline {self.env_timeline}: Op ({op.job_id}, {op.op_id}) finished")
                print(f"  - op.status: {self.hash_operations[(op.job_id, op.op_id)].status}")
                print(f"  - job_ops_completed (job.is_completed): {job_ops_completed}")
                print(f"  - hash_ops_completed: {hash_ops_completed}")
                print(f"  - job.completion_time before: {job.completion_time}")
                print(f"  - Job {job.job_id} ops status:")
                for op_inner in job.ops:
                    hash_op_inner = (job.job_id, op_inner.op_id)
                    print(f"      Op {op_inner.op_id}: job.ops={op_inner.status}, hash={self.hash_operations[hash_op_inner].status}")
            
            if (job_ops_completed or hash_ops_completed) and job.completion_time == -1:
                job.completion_time = self.env_timeline
                if self.debug_mode:
                    print(f"  - [SUCCESS] Job {job.job_id} completion_time set to {self.env_timeline}")
            elif self.debug_mode and job.completion_time != -1:
                print(f"  - [INFO] Job {job.job_id} already has completion_time: {job.completion_time}")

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
        assignments = action.get("assignments", {})  # 新分配的任务
        last_step_transfers = action.get(
            "pending_transfers", []
        )  # 上一步未执行完的任务

        # === Step 1. 合并未完成的transfer ===
        all_new_requests = (
            self.pending_transfers
        )  # pending_transfers: Job层本周期新增的任务
        # --- [Metrics] 标记新任务的创建时间 ---
        for task in all_new_requests:
            task.create_time = self.env_timeline
        self.pending_transfers = []  # 清空，避免重复加入
        self.transfers_to_assign = last_step_transfers + all_new_requests

        # === Step 2. 更新Job操作的source位置 ===
        pass

        # === Step 3. 推进机器处理逻辑 ===
        self.machine_process()

        # === Step 4. 处理每个AGV的当前任务 ===
        infos = [dict() for _ in range(self.grid_config.num_agents)]
        # 采取动作: 根据assigner的指派,将任务分配给agv
        for agent_idx in range(self.grid_config.num_agents):
            on_goal = self.grid.on_goal(agent_idx)
            active = self.grid.is_active[agent_idx]
            current_transfer = self.agv_current_task[agent_idx]
            if on_goal and active:
                # --- Case A: AGV 到达目标位置 该周期刚放下物料后,必然不可能接收到新的物料---
                if current_transfer is not None:
                    # 根据机器位置添加机器到activated_machines中去
                    pos = self.grid.finishes_xy[agent_idx]
                    # --- [Metrics] 记录运输完成 ---
                    current_transfer.finish_time = self.env_timeline

                    job_id = current_transfer.job_id
                    op_id = current_transfer.op_id
                    hash_op = (job_id, op_id)
                    target_machine: Optional[Machine] = self.hash_machines.get(
                        pos, None
                    )

                    # --- [Metrics] 记录物料到达机器的时间 ---
                    self.hash_operations[hash_op].arrive_machine_at = self.env_timeline
                    self.hash_operations[hash_op].assigned_machine = target_machine.id

                    target_machine.current_op = self.hash_operations[hash_op]
                    if target_machine.id not in [m.id for m in self.activated_machines]:
                        self.activated_machines.append(target_machine)
                        self.machine_process_time[target_machine.id] = 0

                    # ✅ 更新该任务状态为完成
                    self.agv_finished_tasks[agent_idx].append(
                        current_transfer
                    )  # 记录该任务完成
                    if current_transfer in self.active_transfers:  # 该任务不再为active
                        self.active_transfers.remove(current_transfer)
                    self.agv_current_task[agent_idx] = None  # 清空当前AGV的任务
                # --- Case B: AGV 空闲且有新任务分配 ---
            if current_transfer is None:
                if self.random_target == True:  # 若指定随机分配
                    self.grid.finishes_xy[agent_idx] = random.choice(
                        self.grid_config.possible_targets_xy
                    )
                    continue
                if assignments.get(agent_idx) is not None:
                    new_transfer = assignments[agent_idx]
                    # --- [Metrics] 记录分配时间 ---
                    new_transfer.assign_time = self.env_timeline
                    self.agv_current_task[agent_idx] = new_transfer
                    self.active_transfers.append(new_transfer)
                    self.grid.finishes_xy[agent_idx] = new_transfer.destination
            infos[agent_idx]["is_active"] = self.grid.is_active[agent_idx]

        # 返回需要的观察信息,包括当前可用的machine的执行状态与坐标,agv当前的绝对坐标等状态等
        obs = {
            "machines": [m for m in self.machines if m.current_op is None],
            "pending_transfers": self.transfers_to_assign,
            "agents": self.get_agv_info(),
        }
        terminated = [False] * self.grid_config.num_agents
        truncated = [False] * self.grid_config.num_agents
        return obs, [], terminated, truncated, infos

    def step(self, action: list):
        """移动小车"""
        # 保存移动前的位置用于计算距离
        prev_positions = self.grid.positions_xy.copy()

        # 此处不能直接调用父类的step,因为会在到达目标时自动分配，不符合要求。
        rewards = []
        infos = [dict() for _ in range(self.grid_config.num_agents)]
        self.move_agents(action)
        obs = self._obs()
        terminated = [False] * self.grid_config.num_agents
        truncated = [False] * self.grid_config.num_agents

        # --- [Metrics] 更新 AGV 指标 ---
        for idx in range(self.grid_config.num_agents):
            current_pos = self.grid.positions_xy[idx]
            prev_pos = prev_positions[idx]

            # 1. 计算距离 (曼哈顿距离或直接判断坐标是否变化)
            dist = abs(current_pos[0] - prev_pos[0]) + abs(current_pos[1] - prev_pos[1])

            # 更新 AGV 对象里的数据 (这里需要一种方式获取到 persistent 的 AGV 对象，或者在 get_agv_info 里动态计算)
            # 由于 get_agv_info 是动态生成的 AGV 对象，建议在 Env 类里维护一个统计字典
            if not hasattr(self, "agv_stats"):
                self.agv_stats = {
                    i: {"dist": 0, "loaded": 0, "empty": 0, "idle": 0}
                    for i in range(self.grid_config.num_agents)
                }

            stats = self.agv_stats[idx]
            stats["dist"] += dist

            has_task = self.agv_current_task[idx] is not None
            is_moving = dist > 0

            if has_task and is_moving:
                stats["loaded"] += 1
            elif not has_task and is_moving:
                stats["empty"] += 1
            else:
                stats["idle"] += 1

        self.env_timeline += 1
        return obs, rewards, terminated, truncated, infos

    def get_state(self) -> dict:
        """
        获取当前环境的完整状态快照（压缩）。
        使用 pickle 进行序列化，确保保存的是状态的深度拷贝（Deep Copy）。
        """
        # 1. 提取 Pogema 自身的 Grid 状态
        # 注意：我们需要保存 list 的副本，防止引用被后续修改
        grid_state = {
            "positions_xy": list(self.grid.positions_xy),
            "finishes_xy": list(self.grid.finishes_xy),
            "is_active": list(self.grid.is_active),
        }

        # 2. 提取自定义环境状态
        # 我们将所有状态放入一个字典，pickle 会自动处理对象之间的引用关系
        # (例如：确保 restored_activated_machines 里的对象指引依然指向 restored_machines 里的对象)
        state_dict = {
            # --- 基础标量 ---
            "env_timeline": self.env_timeline,
            # --- 核心对象 (Machine, Job, Operation) ---
            "machines": self.machines,
            "jobs": self.jobs,
            "activated_machines": self.activated_machines,
            "machine_process_time": self.machine_process_time,
            # --- 任务队列 ---
            "pending_transfers": self.pending_transfers,
            "transfers_to_assign": self.transfers_to_assign,
            "active_transfers": self.active_transfers,
            # --- AGV 状态 ---
            "agv_current_task": self.agv_current_task,
            "agv_finished_tasks": self.agv_finished_tasks,
            "agv_stats": getattr(self, "agv_stats", None),  # 防止未初始化
            # --- Grid 状态 ---
            "grid_state": grid_state,
        }

        # 序列化为字节流
        # return pickle.dumps(state_dict)
        return state_dict

    def set_state(self, state_files):
        """
        从快照中恢复环境状态（解压）。
        """
        # 1. 反序列化
        # 支持三种输入形式：
        # - 直接传入已解析好的 state dict
        # - 传入 pickle 文件路径（首选，因为对象包含非 JSON 可序列化的自定义对象）
        # - 传入 json 文件路径（备用）
        if isinstance(state_files, dict):
            state_dict = state_files
        else:
            # 尝试用 pickle 读取（二进制）
            try:
                with open(state_files, "rb") as f:
                    state_dict = pickle.load(f)
            except Exception:
                # 回退到 JSON 读取（文本）
                with open(state_files, "r", encoding="utf-8") as f:
                    state_dict = json.load(f)

        # 2. 恢复自定义变量
        self.env_timeline = state_dict["env_timeline"]

        # 恢复对象列表 (这里得到的都是全新的对象实例，与之前的环境完全隔离)
        self.machines = state_dict["machines"]
        self.jobs = state_dict["jobs"]
        self.activated_machines = state_dict["activated_machines"]
        self.machine_process_time = state_dict["machine_process_time"]

        self.pending_transfers = state_dict["pending_transfers"]
        self.transfers_to_assign = state_dict["transfers_to_assign"]
        self.active_transfers = state_dict["active_transfers"]

        self.agv_current_task = state_dict["agv_current_task"]
        self.agv_finished_tasks = state_dict["agv_finished_tasks"]

        if state_dict.get("agv_stats") is not None:
            self.agv_stats = state_dict["agv_stats"]
        elif hasattr(self, "agv_stats"):
            # 如果快照里没有 stats 但当前环境有，需要清空或重置，防止数据错乱
            del self.agv_stats

        # 3. 恢复 Pogema Grid 状态
        g_state = state_dict["grid_state"]
        # 务必使用切片赋值或拷贝，确保修改的是 self.grid 下的数据
        self.grid.positions_xy[:] = g_state["positions_xy"]
        self.grid.finishes_xy[:] = g_state["finishes_xy"]
        self.grid.is_active[:] = g_state["is_active"]

        # 4. 【关键步骤】重建索引 (Hash Maps)
        # 因为 self.machines 和 self.jobs 已经是新生成的对象了，
        # 之前的 self.hash_machines 指向的是旧对象，必须重新生成映射。
        self.hash_machines = self.create_hash_machines()
        self.hash_operations = self.create_hash_operations()

    def job_all_done(self):
        return all([job.is_completed for job in self.jobs])
