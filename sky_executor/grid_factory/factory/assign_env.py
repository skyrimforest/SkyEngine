from pogema.envs import PogemaLifeLong, GridConfig
import os
import random
from typing import Optional, List, Dict, Union
from sky_executor.grid_factory.factory.Utils.structure import (
    Machine,
    Job,
    RoutingTask,
    AGV,
    Operation,
)
from sky_executor.grid_factory.factory.Utils.processing_time import ProcessingTimeSampler
import pickle, json
from copy import deepcopy


class PogemaLifeLongWithAssign(PogemaLifeLong):
    def __init__(
        self,
        grid_config: Optional[GridConfig] = None,  # [修复] 避免使用可变对象作为默认参数
        random_target=False,
        padding_init_request=True,
        debug_mode=False,
        processing_time_config: Optional[dict] = None,
    ):
        if grid_config is None:
            grid_config = GridConfig(num_agents=2)

        super().__init__(grid_config)
        self.debug_mode = debug_mode
        self.env_timeline = 0
        self.random_target = random_target
        self.padding_init_request = padding_init_request
        self.processing_time_sampler = ProcessingTimeSampler.from_config(processing_time_config)

        # machine机器相关信息
        self.machines: List[Machine] = []
        self.activated_machines: List[Machine] = []
        self.machine_process_time = {}
        self.hash_machines = {}

        # job任务相关信息
        self.jobs: List[Job] = []
        self.hash_operations: Dict[tuple[int, int], Operation] = {}
        self.pending_transfers: List[RoutingTask] = []
        self.transfers_to_assign: List[RoutingTask] = []
        self.active_transfers: List[RoutingTask] = []
        self.active_transfers: List[RoutingTask] = []
        # 存放那些 Solver 发过来了，但因为前置工序没做完，暂时不能执行的任务
        self.buffered_tasks: List[RoutingTask] = []

        # AGV相关的路由信息
        self.agv_current_task: List[Union[RoutingTask, None]] = [
            None
        ] * self.grid_config.num_agents
        self.agv_finished_tasks: List[List[RoutingTask]] = [
            [] for _ in range(self.grid_config.num_agents)
        ]
        self.agv_status: List[str] = ["OK"] * self.grid_config.num_agents
        self.agv_repair_remaining: List[int] = [0] * self.grid_config.num_agents
        self.agv_down_reason: List[Union[str, None]] = [None] * self.grid_config.num_agents

        self.event_epoch = 0
        self.map_epoch = 0
        self.machine_epoch = 0
        self.agv_epoch = 0
        self.job_epoch = 0
        self.last_events = []
        self.event_metrics = {}

        # 初始化统计信息
        self.agv_stats = {
            i: {"dist": 0, "loaded": 0, "empty": 0, "idle": 0}
            for i in range(self.grid_config.num_agents)
        }

    def get_agv_info(self):
        agv_list = []
        # 确保统计数据存在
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
                    status=self.agv_status[idx] if idx < len(self.agv_status) else "OK",
                    repair_remaining=(
                        self.agv_repair_remaining[idx]
                        if idx < len(self.agv_repair_remaining) else 0
                    ),
                    down_reason=(
                        self.agv_down_reason[idx]
                        if idx < len(self.agv_down_reason) else None
                    ),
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
        # 确保 possible_targets_xy 存在 (防止在 machine_reset 之前调用 reset 报错)
        if (
            not hasattr(self.grid_config, "possible_targets_xy")
            or not self.grid_config.possible_targets_xy
        ):
            # 如果没有机器位置信息，暂时用全图或当前位置兜底
            self.grid_config.possible_targets_xy = list(self.grid.positions_xy)

        super().reset(seed, return_info, options)

        for idx in range(self.grid_config.num_agents):
            if self.padding_init_request and self.grid_config.possible_targets_xy:
                self.grid.finishes_xy[idx] = random.choice(
                    self.grid_config.possible_targets_xy
                )
                self.agv_current_task[idx] = None
            else:
                self.grid.finishes_xy[idx] = self.grid.positions_xy[idx]
                self.agv_current_task[idx] = None

        self.agv_status = ["OK"] * self.grid_config.num_agents
        self.agv_repair_remaining = [0] * self.grid_config.num_agents
        self.agv_down_reason = [None] * self.grid_config.num_agents
        self.agv_finished_tasks = [
            [] for _ in range(self.grid_config.num_agents)
        ]
        self.agv_stats = {
            i: {"dist": 0, "loaded": 0, "empty": 0, "idle": 0}
            for i in range(self.grid_config.num_agents)
        }

        if return_info:
            return self._obs(), self._get_infos()
        return self._obs()

    def create_hash_machines(self):
        hash_machines = {}
        for m in self.machines:
            hash_machines[m.location] = m
        return hash_machines

    def create_hash_operations(self):
        hash_operations = {}
        for job in self.jobs:
            for op in job.ops:
                hash_operations[(job.job_id, op.op_id)] = op
        return hash_operations

    def machine_reset(self, machines: list[Machine]):
        self.machines = machines if machines else []
        self.grid_config.possible_targets_xy = [m.location for m in self.machines]
        self.raw_material_depots = [
            tuple(int(value) for value in position)
            for position in self.grid.positions_xy
        ]
        self.activated_machines = []
        self.machine_process_time = {m.id: 0 for m in self.machines}

        # [修复] 为每个机器初始化输入缓冲区 (Input Queue)，防止任务覆盖
        for m in self.machines:
            if not hasattr(m, "input_queue"):
                m.input_queue = []
            else:
                m.input_queue.clear()  # 清空旧数据
            m.current_op = None  # 确保初始状态为空
            m.suspended_ops = []
            m.urgent_reservations = set()
            m.status = "OK"
            m.repair_remaining = 0
            m.down_reason = None
            m.total_work_time = 0
            m.processed_ops_count = 0
            m.history_ops = []

        self.hash_machines = self.create_hash_machines()

        obs = {
            "machines": self.machines,
            "pending_transfers": self.pending_transfers,
            "agents": self.get_agv_info(),
        }
        infos = {"num_machines": len(self.machines)}
        return obs, infos

    def job_reset(self, jobs: list[Job]):
        self.jobs = jobs if jobs else []
        self.pending_transfers.clear()
        self.active_transfers.clear()
        self.transfers_to_assign.clear()
        self.buffered_tasks.clear()
        self.processing_time_sampler.reset()
        for job in self.jobs:
            job.completion_time = -1.0
            for op in job.ops:
                nominal = op.nominal_proc_time if op.nominal_proc_time is not None else op.proc_time
                op.proc_time = nominal
                op.sampled_proc_time = None
                op.processing_time_distribution = None
                op.assigned_machine = None
                op.assigned_robot = None
                op.assigned_node = None
                op.status = "PENDING"
                op.arrive_machine_at = -1
                op.start_process_at = -1
                op.finish_process_at = -1
                op.wait_for_machine_time = 0.0
                op.remaining_proc_time = None
                op.accumulated_process_time = 0.0
                op.preemption_count = 0
        self.hash_operations = self.create_hash_operations()
        self.event_epoch = 0
        self.map_epoch = 0
        self.machine_epoch = 0
        self.agv_epoch = 0
        self.job_epoch = 0
        self.last_events = []
        self.event_metrics = {}

        obs = {"jobs": self.jobs, "machines": self.machines}
        infos = {"num_jobs": len(self.jobs)}
        return obs, infos

    def machine_process(self):
        """
        [修复] 机器处理逻辑：
        1. 处理当前任务。
        2. 如果完成或空闲，检查输入队列 (input_queue)。
        3. 自动管理 activated_machines 列表。
        """
        # 使用副本遍历，因为我们可能会在循环中从 activated_machines 移除机器
        for m in list(self.activated_machines):
            if getattr(m, "status", "OK") != "OK":
                continue

            # --- 阶段 1: 尝试加载新任务 ---
            if m.current_op is None:
                urgent_index = next(
                    (idx for idx, op in enumerate(m.input_queue)
                     if getattr(op, "priority", 0) >= 200),
                    None,
                )
                if urgent_index is not None:
                    m.current_op = m.input_queue.pop(urgent_index)
                    self.machine_process_time[m.id] = 0
                elif m.urgent_reservations:
                    # 特急物料尚在运输，机器为它保留，不启动普通工序。
                    self.machine_process_time[m.id] = 0
                    continue
                elif m.suspended_ops:
                    m.current_op = m.suspended_ops.pop(0)
                    self.machine_process_time[m.id] = 0
                elif m.input_queue:
                    # 普通队列按优先级取任务；同优先级保持到达顺序。
                    best_index = max(
                        range(len(m.input_queue)),
                        key=lambda idx: getattr(m.input_queue[idx], "priority", 0),
                    )
                    m.current_op = m.input_queue.pop(best_index)
                    self.machine_process_time[m.id] = 0
                else:
                    # 既没有当前任务，队列也是空的 -> 休眠
                    self.activated_machines.remove(m)
                    self.machine_process_time[m.id] = 0
                    continue

            # --- 阶段 2: 执行加工逻辑 ---
            current_op = m.current_op
            # 获取 Operation 的真身引用
            hash_op = (current_op.job_id, current_op.op_id)
            real_op = self.hash_operations[hash_op]

            # [Metrics] 记录开始时间
            if self.machine_process_time[m.id] == 0:
                if real_op.remaining_proc_time is not None:
                    real_op.proc_time = float(real_op.remaining_proc_time)
                    real_op.remaining_proc_time = None
                else:
                    nominal = (
                        real_op.nominal_proc_time
                        if real_op.nominal_proc_time is not None
                        else real_op.proc_time
                    )
                    sampled, distribution = self.processing_time_sampler.sample_for_operation(
                        real_op,
                        m.id,
                        nominal,
                    )
                    real_op.proc_time = sampled
                    real_op.sampled_proc_time = sampled
                    real_op.processing_time_distribution = distribution
                if real_op.start_process_at < 0:
                    real_op.start_process_at = self.env_timeline
                real_op.status = "PROCESSING"

            # 推进时间
            self.machine_process_time[m.id] += 1
            m.total_work_time += 1

            # --- 阶段 3: 检查完成 ---
            if self.machine_process_time[m.id] >= current_op.proc_time:
                # [Metrics] 记录完成
                real_op.finish_process_at = self.env_timeline
                real_op.status = "FINISHED"
                real_op.accumulated_process_time += self.machine_process_time[m.id]

                # 记录历史
                m.processed_ops_count += 1
                m.history_ops.append(
                    (
                        real_op.job_id,
                        real_op.op_id,
                        real_op.start_process_at,
                        real_op.finish_process_at,
                    )
                )

                # 任务完成，清空槽位
                m.current_op = None
                self.machine_process_time[m.id] = 0

                # 检查 Job 是否全部完成 (Metrics)
                job = next(job for job in self.jobs if job.job_id == real_op.job_id)
                hash_ops_completed = all(
                    self.hash_operations[(job.job_id, op.op_id)].status == "FINISHED"
                    for op in job.ops
                )

                if hash_ops_completed and job.completion_time == -1:
                    job.completion_time = self.env_timeline
                    if self.debug_mode:
                        print(
                            f"  - [SUCCESS] Job {job.job_id} finished at {self.env_timeline}"
                        )

                # 注意：这里不从 activated_machines 移除
                # 下一次循环会检查 input_queue，如果有新任务则继续，没有则移除

    def _resolve_transfer(self, t: dict) -> RoutingTask:
        """将 HTTP solver 返回的 transfer dict 转为 RoutingTask，解析 machine_id → 实际坐标"""
        fields = {}
        for k, v in t.items():
            if k in ("source", "destination") and isinstance(v, list):
                fields[k] = tuple(v)
            else:
                fields[k] = v

        # destination: [machine_id, 0] → 机器的实际 location
        dest = fields.get("destination")
        if dest and len(dest) == 2 and dest[1] == 0:
            mid = dest[0]
            if 0 <= mid < len(self.machines):
                fields["destination"] = self.machines[mid].location

        # source: [machine_id, 0] → 机器坐标；[-1, 0] → job 固定原料仓。
        src = fields.get("source")
        if src and len(src) == 2 and src[1] == 0:
            if src[0] == -1:
                fields["source"] = self._raw_material_depot(
                    int(fields["job_id"])
                )
            elif src[0] >= 0:
                mid = src[0]
                if 0 <= mid < len(self.machines):
                    fields["source"] = self.machines[mid].location

        return RoutingTask(**fields)

    def _resolve_routing_task(self, task: RoutingTask) -> RoutingTask:
        """将本地 solver 生成的 RoutingTask 中的 (machine_id, 0) 解析为实际坐标"""
        src = task.source
        if src and isinstance(src, tuple) and len(src) == 2 and src[1] == 0:
            if src[0] == -1:
                task.source = self._raw_material_depot(task.job_id)
            elif src[0] >= 0:
                mid = src[0]
                if 0 <= mid < len(self.machines):
                    task.source = self.machines[mid].location

        dst = task.destination
        if dst and isinstance(dst, tuple) and len(dst) == 2 and dst[0] >= 0 and dst[1] == 0:
            mid = dst[0]
            if 0 <= mid < len(self.machines):
                task.destination = self.machines[mid].location

        return task

    def _raw_material_depot(self, job_id: int) -> tuple[int, int]:
        depots = getattr(self, "raw_material_depots", [])
        if not depots:
            raise RuntimeError("raw material depots are unavailable before reset")
        return depots[job_id % len(depots)]

    def _reserve_for_urgent_transfer(self, task: RoutingTask) -> None:
        """优先级 200 的运输任务可暂停目标机器上的非特急加工。"""
        if getattr(task, "priority", 0) < 200:
            return
        target_machine = self.hash_machines.get(task.destination)
        if target_machine is None:
            return
        task_key = (task.job_id, task.op_id)
        target_machine.urgent_reservations.add(task_key)
        current = target_machine.current_op
        if current is not None and getattr(current, "priority", 0) < 200:
            elapsed = float(self.machine_process_time.get(target_machine.id, 0))
            remaining = max(0.0, float(current.proc_time) - elapsed)
            if elapsed > 0 and remaining > 0:
                current.accumulated_process_time += elapsed
                current.remaining_proc_time = remaining
                current.preemption_count += 1
                current.status = "SUSPENDED"
                target_machine.suspended_ops.append(current)
                target_machine.current_op = None
                self.machine_process_time[target_machine.id] = 0
        if target_machine not in self.activated_machines:
            self.activated_machines.append(target_machine)

    def _direct_enqueue(self, task: RoutingTask):
        """同格运输(source==destination)免AGV: 物料本就在目标机器口, 直接入队。"""
        target_machine = self.hash_machines.get(task.destination, None)
        if target_machine is None:
            return False
        hash_op = (task.job_id, task.op_id)
        real_op = self.hash_operations.get(hash_op)
        if real_op is None:
            return False
        real_op.arrive_machine_at = self.env_timeline
        real_op.assigned_machine = target_machine.id
        if real_op.machine_options_with_time:
            for mid, pt in real_op.machine_options_with_time:
                if mid == target_machine.id:
                    real_op.nominal_proc_time = pt
                    real_op.proc_time = pt
                    real_op.sampled_proc_time = None
                    real_op.processing_time_distribution = None
                    break
        if not hasattr(target_machine, "input_queue"):
            target_machine.input_queue = []
        target_machine.input_queue.append(real_op)
        target_machine.urgent_reservations.discard(hash_op)
        if target_machine not in self.activated_machines:
            self.activated_machines.append(target_machine)
        return True

    def _displace_pooled(self, key: tuple[int, int]) -> bool:
        """移除尚未上车的同工序持有单(buffered/待分配), 返回是否移除过。

        语义: 计划可以改 —— 只要物料未上车, 最新计划获胜(替换而非追加),
        这是 re-issuing 求解器(如规则调度)在不产生重复运输前提下的前提。
        """
        removed = False
        kept_buf = []
        for t in self.buffered_tasks:
            if (t.job_id, t.op_id) == key:
                removed = True
            else:
                kept_buf.append(t)
        self.buffered_tasks = kept_buf
        kept_ta = [
            t for t in self.transfers_to_assign
            if (t.job_id, t.op_id) != key
        ]
        if len(kept_ta) != len(self.transfers_to_assign):
            removed = True
            self.transfers_to_assign = kept_ta
        return removed

    def job_step(self, actions=None):
        if actions is not None:
            new_transfers = actions.get("transfer_requests", [])
            resolved = []
            for t in new_transfers:
                if isinstance(t, dict):
                    task = self._resolve_transfer(t)
                elif isinstance(t, RoutingTask):
                    task = self._resolve_routing_task(t)
                else:
                    task = t
                if isinstance(task, RoutingTask):
                    self._reserve_for_urgent_transfer(task)
                    key = (task.job_id, task.op_id)
                    if (
                        os.environ.get("AGV_TRANSFER_DEDUPE", "1") != "0"
                        and getattr(
                            self.hash_operations.get(key),
                            "arrive_machine_at",
                            -1,
                        ) >= 0
                    ):
                        continue  # 物料已送达: 幽灵运输, 丢弃
                    if (
                        os.environ.get("AGV_SAMECELL_SKIP", "1") != "0"
                        and task.source is not None
                        and task.destination is not None
                        and tuple(task.source) == tuple(task.destination)
                    ):
                        if key in {
                            (t.job_id, t.op_id) for t in self.active_transfers
                        }:
                            # 在途单竞态: 让在途单完成投递(最新计划让位于物理)
                            continue
                        # 在池(buffered/待分配)持有者被新计划取代: 就地入队更优,
                        # 移除旧持有者并直接入机器队列
                        if self._displace_pooled(key):
                            if self._direct_enqueue(task):
                                continue
                        elif self._direct_enqueue(task):
                            continue  # 前后工序同机器: 物料就地, 无需AGV往返
                    resolved.append(task)
            self.pending_transfers = resolved

        rewards = {}
        terminations = {"job_done": self.job_all_done()}
        truncations = {}
        infos = {}
        observations = {
            "jobs": self.jobs,
            "machines": self.machines,
        }
        return observations, rewards, terminations, truncations, infos

    def task_step(self, action: dict):
        # === Step 0: 获取输入 ===
        assignments = action.get("assignments", {})
        # 上一步未分配的任务 (可能因为没有 AGV)
        last_step_unassigned = action.get("pending_transfers", [])

        # 来自 Solver 的新请求 (基于时间的)
        new_requests_from_solver = self.pending_transfers

        # 给新任务打时间戳
        for task in new_requests_from_solver:
            task.create_time = self.env_timeline

        # 清空 pending，防止重复
        self.pending_transfers = []

        # === [修订去重/最新计划获胜] 修订或规则求解器会为未开工工序重建
        # 运输请求。去重语义: 每工序至多一张活单 —— 在途(已上车)单不可撤,
        # 新请求让位; 未上车(缓冲/待分配)单可被最新请求替换(计划允许改,
        # 这同时是 re-issuing 求解器不产生幽灵运输的前提)。已送达: 永久拒绝。 ===
        if os.environ.get("AGV_TRANSFER_DEDUPE", "1") != "0":
            inflight_keys = {
                (t.job_id, t.op_id) for t in self.active_transfers
            } | {
                (t.job_id, t.op_id)
                for t in assignments.values() if t is not None
            }
            pooled_keys = {
                (t.job_id, t.op_id) for t in last_step_unassigned
            } | {(t.job_id, t.op_id) for t in self.buffered_tasks}
            kept = []
            seen = set()
            for task in new_requests_from_solver:
                key = (task.job_id, task.op_id)
                op = self.hash_operations.get(key)
                if op is not None and getattr(op, "arrive_machine_at", -1) >= 0:
                    if os.environ.get("AGV_TRANSFER_DEDUPE_DEBUG"):
                        print(f"[dedupe] t={self.env_timeline} drop DELIVERED {key}")
                    continue  # 物料已在机器口/已加工: 幽灵运输, 永久拒绝
                if key in seen:
                    continue  # 同批重复
                if key in inflight_keys:
                    if os.environ.get("AGV_TRANSFER_DEDUPE_DEBUG") or (
                            os.environ.get("DEDUPE_TRACE_KEY") and key == tuple(
                                int(x) for x in
                                os.environ["DEDUPE_TRACE_KEY"].split(","))):
                        print(f"[TRACE] drop INFLIGHT t={self.env_timeline} {key}", flush=True)
                    continue  # 在途不可撤: 新请求让位于物理
                if key in pooled_keys:
                    # 最新计划获胜: 撤下未上车的旧单, 放行新单
                    if os.environ.get("AGV_TRANSFER_DEDUPE_DEBUG"):
                        print(f"[dedupe] t={self.env_timeline} REPLACE pooled {key}")
                    self.buffered_tasks = [
                        t for t in self.buffered_tasks
                        if (t.job_id, t.op_id) != key
                    ]
                    last_step_unassigned = [
                        t for t in last_step_unassigned
                        if (t.job_id, t.op_id) != key
                    ]
                seen.add(key)
                kept.append(task)
            new_requests_from_solver = kept
            # 缓冲池清理只按"已送达"判定
            self.buffered_tasks = [
                t for t in self.buffered_tasks
                if getattr(
                    self.hash_operations.get((t.job_id, t.op_id)),
                    "arrive_machine_at",
                    -1,
                ) < 0
            ]

        # === [核心修复] Step 1: 物理约束检查 (Gatekeeping) ===
        # 将新任务加入缓冲池
        self.buffered_tasks.extend(new_requests_from_solver)

        ready_to_assign = []
        still_buffered = []

        for task in self.buffered_tasks:
            if self._check_physical_precondition(task):
                ready_to_assign.append(task)
            else:
                still_buffered.append(task)

        # 更新缓冲池 (剩下的继续等)
        self.buffered_tasks = still_buffered

        # 只有物理上就绪的任务，才会被加入待分配列表
        # 待分配列表 = 上次没分配完的 + 这次刚就绪的
        self.transfers_to_assign = last_step_unassigned + ready_to_assign

        # === Step 3: 机器处理 (先处理机器，可能腾出位置或者消耗队列) ===
        self.machine_process()

        # === Step 4: AGV 逻辑 ===
        infos = [dict() for _ in range(self.grid_config.num_agents)]

        # 端点不变量(仅忙碌AGV): 持任务AGV的"有效终点"互不相同,
        # 否则两个在途AGV同格终点使MAPF不可解(EECBS超时503)。
        # 注意: 空闲AGV停靠格不得计入 —— 否则空闲车泊在机器格时会把
        # 所有需要该格的任务无限缓发, 造成整体网格死锁(实测回归)。
        holds = getattr(self, "_delivery_holds", None)
        if holds is None:
            holds = set()
            self._delivery_holds = holds
        n_agv = self.grid_config.num_agents
        occ = {}
        for a in range(n_agv):
            t = self.agv_current_task[a]
            if t is not None:
                if a in holds:
                    occ[a] = tuple(self.grid.finishes_xy[a])
                else:
                    occ[a] = tuple(t.current_goal)
        # 暂存放行: 目的地空出后按 agent 序先到先得
        for a in sorted(holds):
            t = self.agv_current_task[a]
            if t is None or t.destination is None:
                holds.discard(a)
                continue
            d = tuple(t.destination)
            others = {v for b, v in occ.items() if b != a}
            if d not in others:
                occ[a] = d
                self.grid.finishes_xy[a] = t.destination
                holds.discard(a)
        # 解环(AGV_HOLD_CYCLE): 被扣住的AGV首尾相接时(甲的目的地是乙扣住的位置, 乙的目的地是
        # 丙扣住的位置, ...), 上面的放行条件永远不成立。让环里编号最小的一台靠边让路。
        if holds and os.environ.get("AGV_HOLD_CYCLE", "1") != "0":
            self._break_hold_cycles(holds, occ)
        reserved_cells = occ

        # 泊车纪律: 闲置AGV不得滞留机器格 —— 投递完成后原地泊车会把该
        # 机器变成路径层不可达(终点被永久占用), 后续对它的投递全部饿死。
        # 将其停放目标挪到邻近的非机器自由格。
        if os.environ.get("AGV_PARK_DISCIPLINE", "1") != "0":
            machine_cells = {tuple(m.location) for m in self.machines}
            taken = {tuple(p) for p in self.grid.positions_xy}
            for a in range(self.grid_config.num_agents):
                if self.agv_current_task[a] is not None:
                    continue
                pos = tuple(self.grid.positions_xy[a])
                if pos not in machine_cells:
                    continue
                if tuple(self.grid.finishes_xy[a]) != pos:
                    continue  # 已有未完成的停放目标
                for d in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                    cand = (pos[0] + d[0], pos[1] + d[1])
                    if cand in machine_cells or cand in taken:
                        continue
                    try:
                        if self.grid.obstacles[cand[0]][cand[1]]:
                            continue
                    except Exception:
                        pass
                    self.grid.finishes_xy[a] = cand
                    taken.add(cand)
                    break

        for agent_idx in range(self.grid_config.num_agents):
            agv_pos = tuple(self.grid.positions_xy[agent_idx])
            current_transfer = self.agv_current_task[agent_idx]
            agv_down = (
                hasattr(self, "agv_status")
                and agent_idx < len(self.agv_status)
                and self.agv_status[agent_idx] != "OK"
            )

            if agv_down:
                # 分配丢失守卫: 分配器可能把任务派给刚故障的AGV —— 任务
                # 已不在待分配池(分配器视为已派出), 若不回滚就永久蒸发。
                if (
                    os.environ.get("AGV_ASSIGN_LOSS_GUARD", "1") != "0"
                    and assignments.get(agent_idx) is not None
                ):
                    self.buffered_tasks.append(assignments[agent_idx])
                infos[agent_idx]["is_active"] = self.grid.is_active[agent_idx]
                infos[agent_idx]["agv_status"] = self.agv_status[agent_idx]
                infos[agent_idx]["repair_remaining"] = self.agv_repair_remaining[agent_idx]
                continue

            # --- Case A: AGV 到达当前运输阶段目标 ---
            if (
                current_transfer is not None
                and agv_pos == current_transfer.current_goal
            ):
                self._advance_transfer_at_position(
                    agent_idx,
                    current_transfer,
                    agv_pos,
                )

            # --- Case B: AGV 空闲分配新任务 ---
            if self.agv_current_task[agent_idx] is None:
                if self.random_target:
                    if self.grid_config.possible_targets_xy:
                        self.grid.finishes_xy[agent_idx] = random.choice(
                            self.grid_config.possible_targets_xy)
                    continue

                if assignments.get(agent_idx) is not None:
                    new_transfer = assignments[agent_idx]
                    # 兜底: 物料已送达的运输任务不再执行(防幽灵二次投递)
                    _op = self.hash_operations.get(
                        (new_transfer.job_id, new_transfer.op_id)
                    )
                    if (
                        os.environ.get("AGV_TRANSFER_DEDUPE", "1") != "0"
                        and _op is not None
                        and getattr(_op, "arrive_machine_at", -1) >= 0
                    ):
                        new_transfer = None
                    elif (
                        os.environ.get("AGV_CELL_RESERVE", "1") != "0"
                        and new_transfer.current_goal is not None
                        and tuple(new_transfer.current_goal) in {
                            v for b, v in reserved_cells.items()
                            if b != agent_idx
                        }
                    ):
                        # 端点冲突回避: 该格已是其他AGV(忙碌在途或空闲停靠)的
                        # 有效终点, 再派去会让MAPF不可解, 本步先缓发
                        self.transfers_to_assign.append(new_transfer)
                        new_transfer = None
                    if new_transfer is not None:
                        new_transfer.assign_time = self.env_timeline
                        new_transfer.assigned_from = agv_pos
                        new_transfer.assigned_agent_id = agent_idx
                        if new_transfer.source is None:
                            new_transfer.pickup_time = self.env_timeline
                            new_transfer.pickup_at = agv_pos

                        self.agv_current_task[agent_idx] = new_transfer
                        self.active_transfers.append(new_transfer)
                        self.grid.finishes_xy[agent_idx] = (
                            new_transfer.current_goal
                        )
                        if new_transfer.current_goal is not None:
                            reserved_cells[agent_idx] = tuple(
                                new_transfer.current_goal
                            )

                        # 分配时已在 source/destination 时立即推进当前阶段。
                        agv_pos_now = tuple(self.grid.positions_xy[agent_idx])
                        if agv_pos_now == new_transfer.current_goal:
                            self._advance_transfer_at_position(
                                agent_idx,
                                new_transfer,
                                agv_pos_now,
                            )

            infos[agent_idx]["is_active"] = self.grid.is_active[agent_idx]

        obs = {
            "machines": self.machines,
            "pending_transfers": self.transfers_to_assign,
            "agents": self.get_agv_info(),
            "env_timeline": self.env_timeline,
            "obstacle_grid": self.grid.obstacles,
            "grid_height": self.grid.obstacles.shape[0],
            "grid_width": self.grid.obstacles.shape[1],
            "event_epoch": getattr(self, "event_epoch", 0),
            "map_epoch": getattr(self, "map_epoch", 0),
            "machine_epoch": getattr(self, "machine_epoch", 0),
            "agv_epoch": getattr(self, "agv_epoch", 0),
            "job_epoch": getattr(self, "job_epoch", 0),
            "events": getattr(self, "last_events", []),
            "event_metrics": getattr(self, "event_metrics", {}),
            "agv_status": list(getattr(self, "agv_status", [])),
            "agv_repair_remaining": list(getattr(self, "agv_repair_remaining", [])),
        }
        terminated = [False] * self.grid_config.num_agents
        truncated = [False] * self.grid_config.num_agents
        return obs, [], terminated, truncated, infos

    def step(self, action: list):
        prev_positions = self.grid.positions_xy.copy()

        rewards = []
        infos = [dict() for _ in range(self.grid_config.num_agents)]
        self.move_agents(action)
        obs = self._obs()
        terminated = [False] * self.grid_config.num_agents
        truncated = [False] * self.grid_config.num_agents

        if not hasattr(self, "agv_stats"):
            self.agv_stats = {
                i: {"dist": 0, "loaded": 0, "empty": 0, "idle": 0}
                for i in range(self.grid_config.num_agents)
            }

        for idx in range(self.grid_config.num_agents):
            current_pos = self.grid.positions_xy[idx]
            prev_pos = prev_positions[idx]
            dist = abs(current_pos[0] - prev_pos[0]) + abs(current_pos[1] - prev_pos[1])

            stats = self.agv_stats[idx]
            stats["dist"] += dist

            current_task = self.agv_current_task[idx]
            is_moving = dist > 0

            if current_task is not None and current_task.is_loaded and is_moving:
                stats["loaded"] += 1
            elif is_moving:
                stats["empty"] += 1
            else:
                stats["idle"] += 1

        self.env_timeline += 1
        return obs, rewards, terminated, truncated, infos

    def get_state(self) -> dict:
        grid_state = {
            "positions_xy": list(self.grid.positions_xy),
            "positions": self.grid.positions.copy(),
            "finishes_xy": list(self.grid.finishes_xy),
            "is_active": dict(self.grid.is_active) if isinstance(self.grid.is_active, dict) else list(self.grid.is_active),
            "obstacles": self.grid.obstacles.copy(),
            "starts_xy": list(getattr(self.grid, "starts_xy", [])),
            "was_on_goal": list(getattr(self, "was_on_goal", [])),
            "grid_rng_state": deepcopy(self.grid.rnd.bit_generator.state),
            "random_generator_states": [
                deepcopy(generator.bit_generator.state)
                for generator in getattr(self, "random_generators", [])
            ],
            "action_sampler_rng_state": deepcopy(
                self._multi_action_sampler._rnd.bit_generator.state
            ),
        }

        # 由于 Machine 对象是自定义类，pickle 会自动保存其属性包括 input_queue
        state_dict = {
            "env_timeline": self.env_timeline,
            "machines": self.machines,
            "jobs": self.jobs,
            "activated_machines": self.activated_machines,
            "machine_process_time": self.machine_process_time,
            "pending_transfers": self.pending_transfers,
            "buffered_tasks": self.buffered_tasks,  # [新增]
            "transfers_to_assign": self.transfers_to_assign,
            "active_transfers": self.active_transfers,
            "agv_current_task": self.agv_current_task,
            "agv_finished_tasks": self.agv_finished_tasks,
            "agv_status": getattr(self, "agv_status", None),
            "agv_repair_remaining": getattr(self, "agv_repair_remaining", None),
            "agv_down_reason": getattr(self, "agv_down_reason", None),
            "agv_stats": getattr(self, "agv_stats", None),
            "event_epoch": getattr(self, "event_epoch", 0),
            "map_epoch": getattr(self, "map_epoch", 0),
            "machine_epoch": getattr(self, "machine_epoch", 0),
            "agv_epoch": getattr(self, "agv_epoch", 0),
            "job_epoch": getattr(self, "job_epoch", 0),
            "last_events": getattr(self, "last_events", []),
            "event_metrics": getattr(self, "event_metrics", {}),
            "active_exception_obstacles": getattr(
                self,
                "_active_exception_obstacles",
                [],
            ),
            "raw_material_depots": getattr(self, "raw_material_depots", []),
            "processing_time_sampler": self.processing_time_sampler.get_state(),
            "mapf_heatmaps": deepcopy(getattr(self, "_mapf_heatmaps", None)),
            "grid_state": grid_state,
        }
        return state_dict

    def set_state(self, state_files):
        if isinstance(state_files, dict):
            state_dict = state_files
        else:
            try:
                with open(state_files, "rb") as f:
                    state_dict = pickle.load(f)
            except Exception:
                with open(state_files, "r", encoding="utf-8") as f:
                    state_dict = json.load(f)

        self.env_timeline = state_dict["env_timeline"]
        self.machines = state_dict["machines"]
        self.jobs = state_dict["jobs"]
        self.activated_machines = state_dict["activated_machines"]
        self.machine_process_time = state_dict["machine_process_time"]
        self.pending_transfers = state_dict["pending_transfers"]
        self.buffered_tasks = state_dict.get("buffered_tasks", [])  # [新增]
        self.transfers_to_assign = state_dict["transfers_to_assign"]
        self.active_transfers = state_dict["active_transfers"]
        self.agv_current_task = state_dict["agv_current_task"]
        self.agv_finished_tasks = state_dict["agv_finished_tasks"]
        self.agv_status = state_dict.get(
            "agv_status", ["OK"] * self.grid_config.num_agents
        )
        self.agv_repair_remaining = state_dict.get(
            "agv_repair_remaining", [0] * self.grid_config.num_agents
        )
        self.agv_down_reason = state_dict.get(
            "agv_down_reason", [None] * self.grid_config.num_agents
        )
        self.event_epoch = state_dict.get("event_epoch", 0)
        self.map_epoch = state_dict.get("map_epoch", 0)
        self.machine_epoch = state_dict.get("machine_epoch", 0)
        self.agv_epoch = state_dict.get("agv_epoch", 0)
        self.job_epoch = state_dict.get("job_epoch", 0)
        self.last_events = state_dict.get("last_events", [])
        self.event_metrics = state_dict.get("event_metrics", {})
        self._active_exception_obstacles = state_dict.get(
            "active_exception_obstacles",
            [],
        )
        self.raw_material_depots = state_dict.get("raw_material_depots", [])
        if state_dict.get("processing_time_sampler") is not None:
            self.processing_time_sampler.set_state(
                state_dict["processing_time_sampler"]
            )

        if state_dict.get("agv_stats") is not None:
            self.agv_stats = state_dict["agv_stats"]
        elif hasattr(self, "agv_stats"):
            del self.agv_stats

        g_state = state_dict["grid_state"]
        self.grid.positions_xy[:] = g_state["positions_xy"]
        self.grid.positions[:] = g_state["positions"]
        self.grid.finishes_xy[:] = g_state["finishes_xy"]
        self.grid.obstacles[:] = g_state["obstacles"]
        if hasattr(self.grid, "starts_xy") and "starts_xy" in g_state:
            self.grid.starts_xy[:] = g_state["starts_xy"]
        if hasattr(self, "was_on_goal"):
            self.was_on_goal[:] = g_state.get("was_on_goal", [])
        if g_state.get("grid_rng_state") is not None:
            self.grid.rnd.bit_generator.state = deepcopy(
                g_state["grid_rng_state"]
            )
        for generator, generator_state in zip(
            getattr(self, "random_generators", []),
            g_state.get("random_generator_states", []),
        ):
            generator.bit_generator.state = deepcopy(generator_state)
        if g_state.get("action_sampler_rng_state") is not None:
            self._multi_action_sampler._rnd.bit_generator.state = deepcopy(
                g_state["action_sampler_rng_state"]
            )
        if isinstance(self.grid.is_active, dict):
            if isinstance(g_state["is_active"], dict):
                self.grid.is_active.update(g_state["is_active"])
            else:
                for i, v in enumerate(g_state["is_active"]):
                    self.grid.is_active[i] = bool(v)
        else:
            self.grid.is_active[:] = g_state["is_active"]

        self.hash_machines = self.create_hash_machines()
        self.hash_operations = self.create_hash_operations()
        self._mapf_heatmaps = deepcopy(state_dict.get("mapf_heatmaps"))
        self._mapf_hm_obstacles = (
            self.grid.obstacles
            if self._mapf_heatmaps is not None
            else None
        )
        self._bfs_cache_obstacles = None
        self._bfs_cache = {}

    def job_all_done(self):
        return all([job.is_completed for job in self.jobs])

    def _check_physical_precondition(self, task: RoutingTask) -> bool:
        """
        检查任务的物理前置条件是否满足。
        对于 JSSP，主要是检查前置工序是否 FINISHED。
        """
        # 第一道工序，无前置约束，直接通过
        if task.op_id == 0:
            return True

        # 获取 Job 信息
        # 注意：self.jobs 里的状态是由 machine_process 实时更新的
        job = next((job for job in self.jobs if job.job_id == task.job_id), None)
        if job is None:
            return False

        # 边界检查
        if task.op_id > 0 and task.op_id < len(job.ops):
            prev_op = job.ops[task.op_id - 1]
            # 只有前置工序彻底完成了，物料才存在，才能开始运输
            if prev_op.status == "FINISHED":
                return True
        else:
            # 异常 op_id
            return False

        return False

    def _break_hold_cycles(self, holds: set, occ: Dict[int, tuple]) -> None:
        """被扣住的AGV首尾相接成环时解环, 就地修改 holds 和 occ(忙碌AGV -> 有效终点)。

        环里编号最小的一台靠边让路: 它的有效终点改到旁边的一格空格, 车仍被扣住、目的地不变,
        忙碌AGV的有效终点互不相同仍然成立; 它原来站的格子不再是任何AGV的有效终点, 等那一格的车下一步就能放行。
        四边都让不开时退回到直接放行这一台。
        """
        owner = {}
        for a, cell in occ.items():
            owner.setdefault(cell, a)
        seen = set()
        for start in sorted(holds):
            if start in seen:
                continue
            chain, cur = [], start
            while cur is not None and cur not in seen:
                seen.add(cur)
                chain.append(cur)
                t = self.agv_current_task[cur]
                cur = owner.get(tuple(t.destination)) if cur in holds and t is not None else None
            if cur is None or cur not in chain:
                continue
            a = min(chain[chain.index(cur):])
            side = self._hold_side_cell(a, occ)
            if side is None:
                side = self.agv_current_task[a].destination
                holds.discard(a)
            occ[a] = tuple(side)
            self.grid.finishes_xy[a] = side

    def _hold_side_cell(self, a: int, occ: dict) -> Optional[tuple[int, int]]:
        """被扣住的AGV a 让路去的格子: 与它当前的有效终点相邻, 不是墙、不是机器格、没有别的AGV,
        也不是任何忙碌AGV的有效终点或待分配任务的目标。找不到返回 None。"""
        base = tuple(self.grid.finishes_xy[a])
        taken = {tuple(p) for p in self.grid.positions_xy}
        taken |= set(occ.values())
        taken |= {tuple(m.location) for m in self.machines}
        taken |= {tuple(t.current_goal) for t in self.transfers_to_assign if t.current_goal is not None}
        obstacles = self.grid.obstacles
        for d in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            cand = (base[0] + d[0], base[1] + d[1])
            if cand in taken:
                continue
            try:
                if not (0 <= cand[0] < len(obstacles) and 0 <= cand[1] < len(obstacles[0])):
                    continue
                if obstacles[cand[0]][cand[1]]:
                    continue
            except Exception:
                continue
            return cand
        return None

    def _deliver(self, agent_idx: int, transfer):
        """AGV 卸货: 将物料放入目标机器的 input_queue"""
        if os.environ.get("DEDUPE_TRACE_KEY") and (
                (transfer.job_id, transfer.op_id)
                == tuple(int(x) for x in os.environ["DEDUPE_TRACE_KEY"].split(","))):
            print("[TRACE] _deliver t=%s task=%s create=%s assign=%s pick=%s"
                  % (self.env_timeline, (transfer.job_id, transfer.op_id),
                     transfer.create_time, transfer.assign_time,
                     transfer.pickup_time), flush=True)
        # 用 transfer.destination 查找机器，不用 finishes_xy
        # 因为 pogema on_target="restart" 会自动将 finishes_xy 改为随机目标
        target_machine = self.hash_machines.get(transfer.destination, None)

        if target_machine is None:
            if self.debug_mode:
                print(
                    f"[WARNING] Agent {agent_idx} arrived at "
                    f"{transfer.destination} but no machine found."
                )
            return

        # Metrics 记录
        transfer.finish_time = self.env_timeline
        hash_op = (transfer.job_id, transfer.op_id)
        real_op = self.hash_operations[hash_op]
        real_op.arrive_machine_at = self.env_timeline
        real_op.assigned_machine = target_machine.id

        # 解析 machine_options_with_time 获取机器实际加工时间
        if real_op.machine_options_with_time:
            for mid, pt in real_op.machine_options_with_time:
                if mid == target_machine.id:
                    real_op.nominal_proc_time = pt
                    real_op.proc_time = pt
                    real_op.sampled_proc_time = None
                    real_op.processing_time_distribution = None
                    break
        # 如果 machine_options_with_time 为空，保持原 proc_time 不变

        # 放入机器的 input_queue
        if not hasattr(target_machine, "input_queue"):
            target_machine.input_queue = []
        target_machine.input_queue.append(real_op)
        target_machine.urgent_reservations.discard((transfer.job_id, transfer.op_id))

        # 激活休眠机器
        if target_machine.id not in [m.id for m in self.activated_machines]:
            self.activated_machines.append(target_machine)

        # 记录任务完成
        self.agv_finished_tasks[agent_idx].append(transfer)
        if transfer in self.active_transfers:
            self.active_transfers.remove(transfer)
        self.agv_current_task[agent_idx] = None

    def _advance_transfer_at_position(
        self,
        agent_idx: int,
        transfer: RoutingTask,
        agv_pos: tuple[int, int],
    ) -> None:
        """Advance pickup/delivery without conflating empty and loaded travel."""
        if transfer.pickup_time < 0:
            if transfer.source is None or agv_pos != transfer.source:
                return
            transfer.pickup_time = self.env_timeline
            transfer.pickup_at = agv_pos
            # 取料后翻转目标前查占用(仅忙碌AGV): 目的地若是其他在途AGV的
            # 有效终点, 原地持料暂存(finishes保持在当前位置), 逐步放行
            if (
                os.environ.get("AGV_CELL_RESERVE", "1") != "0"
                and transfer.destination is not None
            ):
                holds = getattr(self, "_delivery_holds", None)
                if holds is None:
                    holds = set()
                    self._delivery_holds = holds
                occupied = set()
                for b in range(self.grid_config.num_agents):
                    bt = self.agv_current_task[b]
                    if bt is None or b == agent_idx:
                        continue
                    if b in holds:
                        occupied.add(tuple(self.grid.finishes_xy[b]))
                    else:
                        occupied.add(tuple(bt.current_goal))
                if tuple(transfer.destination) in occupied:
                    holds.add(agent_idx)
                    self.grid.finishes_xy[agent_idx] = agv_pos
                    return
            self.grid.finishes_xy[agent_idx] = transfer.destination

        if agv_pos == transfer.destination:
            self._deliver(agent_idx, transfer)
