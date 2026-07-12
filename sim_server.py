"""
SkyEngine 仿真控制服务 (sim_server.py)
=========================================

运行在引擎容器内部的 FastAPI 服务。
对引擎本身的运行进行管理。
提供在线仿真控制接口: create / play / pause / reset / stop / SSE stream。

设计原则:
1. 不依赖 run.py（run.py 是实验脚本，环境变量驱动，跑完退出）
2. 直接 import sky_executor 底层组件，自己组装
3. 所有参数通过 HTTP POST JSON 传入，不读环境变量
4. 配置解析逻辑和 use_io.py (joint_sim) 保持一致

启动: uv run python -u sim_server.py
端口: 8080
"""

import json
import os
import time
import uuid
import threading
import asyncio
import queue as thread_queue
import collections
from datetime import datetime

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pogema import GridConfig

from sky_executor.grid_factory.factory.Utils.structure import MachineConfig, JobConfig, Job, Operation
from sky_executor.grid_factory.factory.grid_factory_env import GridFactoryEnv
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator
from sky_executor.utils.diff import DiffEmitter, make_envelope

app = FastAPI()


# ==================== 配置解析（和 use_io.py 同款） ====================

def build_obstacle_map(topology, machine_positions, agent_positions):
    """
    从 topology.zones[type=obstacle] 构建 pogema 字符串障碍图。
    - 方正化为 size×size（size = max(gridWidth, gridHeight)）。
    - 机器格、AGV 起点格强制保持可通行。
    - 机器仍作为 possible_targets_xy（在 create_env_from_config 设置）。
    返回: 多行字符串，行=y, 列=x, '#' 障碍, '.' 自由。
    保持与 joint_sim/io/use_io.py 同步。
    """
    gw = topology.get("gridWidth", 20)
    gh = topology.get("gridHeight", 20)
    size = max(gw, gh)

    blocked = set()
    for z in topology.get("zones", []):
        if z.get("type") != "obstacle":
            continue
        area = z.get("area", {})
        x0 = area.get("x", 0)
        y0 = area.get("y", 0)
        w = area.get("w", 0)
        h = area.get("h", 0)
        for dy in range(h):
            for dx in range(w):
                blocked.add((x0 + dx, y0 + dy))

    for mx, my in machine_positions:
        blocked.discard((int(mx), int(my)))
    for ax, ay in agent_positions:
        blocked.discard((int(ax), int(ay)))

    rows = []
    for y in range(size):
        rows.append("".join("#" if (x, y) in blocked else "." for x in range(size)))
    return "\n".join(rows)


def create_env_from_config(config: dict, mapf_algorithm: str = "astar") -> GridFactoryEnv:
    """
    从 JSON 配置创建 GridFactoryEnv
    解析逻辑和 joint_sim/io/use_io.py 完全一致

    mapf_algorithm 控制 observation_type:
    - "mapf_gpt": observation_type="MAPF" (dict obs: global_xy/global_target_xy/global_obstacles)
    - 其他 (astar 等): observation_type="POMAPF" (默认 numpy array obs, 多 layer)
    http_route_solver 透传 env 返回的 obs，格式由 GridConfig.observation_type 决定。
    """
    topology = config.get("topology", {})
    agvs = config.get("agvs", [])

    # ---- GridConfig ----
    grid_width = topology.get("gridWidth", 20)
    grid_height = topology.get("gridHeight", 20)
    grid_size = max(grid_width, grid_height)
    num_agents = len(agvs)
    agents_start_xy = [tuple(agv["initialLocation"]) for agv in agvs]
    machine_positions_for_excl = [
        tuple(m["location"]) for m in topology.get("machines", {}).values()
    ]
    obstacle_map = build_obstacle_map(
        topology, machine_positions_for_excl, agents_start_xy
    )

    # observation_type: mapf_gpt 需要 MAPF (dict obs)，astar 保持 pogema default (numpy array)
    # http_route_solver 透传 env 返回的 obs，格式由 GridConfig.observation_type 决定
    grid_cfg_kwargs = dict(
        size=grid_size,
        map=obstacle_map,
        num_agents=num_agents,
        seed=42,
        max_episode_steps=256,
        obs_radius=5,
        on_target="restart",
        agents_xy=agents_start_xy if agents_start_xy else None,
        targets_xy=agents_start_xy if agents_start_xy else None,
    )
    if mapf_algorithm == "mapf_gpt":
        # MAPF-GPT 的 _prepare_inputs 需要 dict 格式 obs (global_xy/global_target_xy/global_obstacles)
        # 默认 POMAPF obs 是 numpy array，会导致 forward() 里 b,t = idx.size() 维度错误
        grid_cfg_kwargs["observation_type"] = "MAPF"

    # size 显式传入：部分 pogema 版本里 agents_xy 校验先于 map 推导 size 执行，
    # 不传 size 会用默认值导致 "Position is out of bounds!"。
    grid_cfg = GridConfig(**grid_cfg_kwargs)

    # ---- MachineConfig ----
    machines = topology.get("machines", {})
    machine_positions = [tuple(m["location"]) for m in machines.values()]

    machine_cfg = MachineConfig(
        num_machines=len(machines),
        strategy="custom",
        custom_positions=machine_positions,
        seed=42,
    )

    # ---- JobConfig ----
    jobs = config.get("jobs", {})
    job_list = jobs.get("job_list", [])

    custom_jobs = []
    all_durations = []
    # 优先使用 machine_options_with_time 字段（标准 FJSP：每 op 多机器候选 + 各自时间）；
    # 存在则走 custom_time strategy，generate_jobs 会填 Operation.machine_options_with_time。
    use_custom_time = False

    for job in job_list:
        job_ops = []
        for op in job.get("operations", []):
            if "machine_options_with_time" in op:
                # 优先字段：List[[machine_id, proc_time]]
                use_custom_time = True
                mowt = op["machine_options_with_time"]
                # custom_time strategy 期望 op_info[0] = List[Tuple[machine_id, proc_time]]
                job_ops.append(([(m[0], m[1]) for m in mowt], mowt[0][1]))
                all_durations.extend(m[1] for m in mowt)
            else:
                # DEPRECATED: 旧格式 {machine_id, duration}（单机器，丢失 per-machine 时间）
                # 仅兼容历史配置；新数据集走 helper.convert_to_grid_factory 已输出新字段。
                machine_id = op.get("machine_id", 0)
                duration = op.get("duration", 1)
                machine_options = [machine_id] if isinstance(machine_id, int) else machine_id
                job_ops.append((machine_options, duration))
                all_durations.append(duration)
        custom_jobs.append(job_ops)

    job_cfg = JobConfig(
        num_jobs=len(job_list),
        min_ops_per_job=min((len(j) for j in custom_jobs), default=1),
        max_ops_per_job=max((len(j) for j in custom_jobs), default=1),
        min_proc_time=min(all_durations) if all_durations else 1,
        max_proc_time=max(all_durations) if all_durations else 1,
        machine_choices=1,
        total_machines=len(machines),
        seed=42,
        strategy="custom_time" if use_custom_time else "custom",
        custom_jobs=custom_jobs,
    )

    # ---- 设置机器位置为 possible_targets ----
    grid_cfg.possible_targets_xy = machine_positions

    return GridFactoryEnv(
        grid_config=grid_cfg,
        machine_config=machine_cfg,
        job_config=job_cfg,
        random_target=False,
    )


# ==================== 插单：spec v2 FJSP 格式（见 explore/0704插单spec重构.md）====================
#
# v2 直接吃 FJSP 实例文件格式（dataset/fjsp/*.json 风格）：
#   { "machines": N, "jobs": [ [ [{machine, processing}, ...], ... ], ... ] }
#        3 层数组嵌套：job → op → 候选机器
#
# v1（旧 ops/release/due 单 job spec）走 _v1_to_v2 转 v2，保留 6 个月过渡。
# 主入口：POST /sim/insert_jobs（复数）。POST /sim/insert_job（单数）作 alias。

def _parse_insert_body(body) -> tuple[list, dict, int | None]:
    """自识别 body 形状，统一输出 (jobs_data, extensions, machines_count)。
    jobs_data = FJSP jobs 数组；extensions = {release_offsets, due_times, priorities}（可为空 dict）；
    machines_count = 顶层 machines 字段（无则 None，跳过机器数校验）。
    失败抛 ValueError（HTTP handler 捕获后回 400 整批拒绝）。"""
    if not isinstance(body, dict):
        raise ValueError("body 必须是对象")
    if "jobs" not in body:
        raise ValueError("body 必须含 jobs 字段（FJSP 实例格式）")
    jobs_data = body["jobs"]
    if not isinstance(jobs_data, list) or len(jobs_data) == 0:
        raise ValueError("jobs 必须是非空数组")
    extensions = body.get("extensions") or {}
    if not isinstance(extensions, dict):
        raise ValueError("extensions 必须是对象")
    machines_count = body.get("machines")
    if machines_count is not None and not isinstance(machines_count, int):
        raise ValueError("machines 必须是 int 或省略")
    return jobs_data, extensions, machines_count


def _validate_fjsp_instance(jobs_data: list, extensions: dict,
                            num_machines: int) -> tuple[list, list]:
    """逐 job 校验，返回 (valid_job_specs, rejected)。
    valid_job_specs[i] = (candidates_per_op, release, due, priority)
    rejected = [{"index": int, "message": str}, ...]
    单 job 失败不阻塞其他（partial 语义）。
    extensions 长度不一致抛 ValueError（整批拒绝）。"""
    for ext_key in ("release_offsets", "due_times", "priorities"):
        if ext_key in extensions and len(extensions[ext_key]) != len(jobs_data):
            raise ValueError(
                f"extensions.{ext_key} 长度({len(extensions[ext_key])}) "
                f"必须与 jobs 长度({len(jobs_data)})一致"
            )

    valid = []
    rejected = []
    default_releases = [0.0] * len(jobs_data)
    default_dues = [None] * len(jobs_data)
    default_priorities = [3] * len(jobs_data)
    releases = extensions.get("release_offsets", default_releases)
    dues = extensions.get("due_times", default_dues)
    priorities = extensions.get("priorities", default_priorities)

    for i, job_spec in enumerate(jobs_data):
        try:
            if not isinstance(job_spec, list) or len(job_spec) == 0:
                raise ValueError("job 必须是非空 ops 数组")
            candidates_per_op = []
            for j, op_spec in enumerate(job_spec):
                if not isinstance(op_spec, list) or len(op_spec) == 0:
                    raise ValueError(f"op[{j}] 必须是非空候选列表")
                for k, cand in enumerate(op_spec):
                    if not isinstance(cand, dict):
                        raise ValueError(f"op[{j}][{k}] 必须是 {{machine, processing}} 对象")
                    mid = cand.get("machine")
                    proc = cand.get("processing")
                    if not isinstance(mid, int) or isinstance(mid, bool) or mid < 0 or mid >= num_machines:
                        raise ValueError(
                            f"op[{j}][{k}].machine={mid} 越界（机器数={num_machines}）"
                        )
                    if not isinstance(proc, (int, float)) or isinstance(proc, bool) or proc <= 0:
                        raise ValueError(f"op[{j}][{k}].processing 必须 > 0")
                candidates_per_op.append(op_spec)

            priority = priorities[i]
            if not isinstance(priority, int) or priority < 1 or priority > 5:
                raise ValueError(f"priorities[{i}]={priority} 必须在 1-5")

            valid.append((candidates_per_op, releases[i], dues[i], priority))
        except ValueError as e:
            rejected.append({"index": i, "message": str(e)})

    return valid, rejected


def _trim_machine_candidates(jobs_data: list, num_machines: int) -> list:
    """剔除每个 op 候选列表里 machine index >= num_machines 的候选。
    op 候选清空后保留为空 list，由 _validate_fjsp_instance 拒绝（partial）。"""
    trimmed = []
    for job in jobs_data:
        if not isinstance(job, list):
            trimmed.append(job)
            continue
        new_job = []
        for op in job:
            if not isinstance(op, list):
                new_job.append(op)
                continue
            new_op = [
                c for c in op
                if isinstance(c, dict)
                and isinstance(c.get("machine"), int)
                and not isinstance(c.get("machine"), bool)
                and 0 <= c["machine"] < num_machines
            ]
            new_job.append(new_op)
        trimmed.append(new_job)
    return trimmed


def _fjsp_to_job(candidates_per_op: list, job_id: int,
                 release: float = 0.0, due=None) -> Job:
    """单个 FJSP job（candidates_per_op = list of op 候选列表）→ Job + Operation[]。
    与 generate_jobs(strategy="custom_time") 同构。"""
    ops = []
    for op_id, candidates in enumerate(candidates_per_op):
        machine_options = [c["machine"] for c in candidates]
        machine_options_with_time = [(c["machine"], c["processing"]) for c in candidates]
        proc_time = candidates[0]["processing"]  # 占位：实际由 job_solver 决定
        op = Operation(
            job_id=job_id,
            op_id=op_id,
            machine_options=machine_options,
            machine_options_with_time=machine_options_with_time,
            proc_time=proc_time,
            release=release,
            due=due,
        )
        ops.append(op)
    return Job(job_id=job_id, ops=ops, release=release, due=due)


def _v1_to_v2(spec: dict) -> dict:
    """v1 spec（ops/release/due 单 job）→ v2 body（{jobs: [single]}）。
    alias 端点 /sim/insert_job 用此转换后走主逻辑。"""
    if not isinstance(spec, dict):
        raise ValueError("v1 spec 必须是对象")
    ops = spec.get("ops")
    if not isinstance(ops, list) or len(ops) == 0:
        raise ValueError("v1 spec.ops 必须是非空数组")

    fjsp_job = []
    for op_spec in ops:
        if not isinstance(op_spec, dict):
            raise ValueError("v1 spec.ops[*] 必须是对象")
        mowt = op_spec.get("machine_options_with_time")
        if mowt is not None:
            candidates = [{"machine": m[0], "processing": m[1]} for m in mowt]
        else:
            mid = op_spec.get("machine_id")
            dur = op_spec.get("duration")
            if not isinstance(mid, int) or not isinstance(dur, (int, float)):
                raise ValueError("v1 spec.ops[*] 需要 {machine_id, duration} 或 machine_options_with_time")
            candidates = [{"machine": mid, "processing": dur}]
        fjsp_job.append(candidates)

    body = {"jobs": [fjsp_job]}
    extensions = {}
    if "release" in spec:
        extensions["release_offsets"] = [spec["release"]]
    if "due" in spec and spec["due"] is not None:
        extensions["due_times"] = [spec["due"]]
    if extensions:
        body["extensions"] = extensions
    return body


# ==================== 仿真管理器 ====================

class SimulationManager:
    """
    L1 传输层：广播 + 快照 + 订阅者模型。

    - 每个订阅者（SSE 连接）拿到一个独立的 bounded threading.Queue。
    - 仿真线程通过 _broadcast 向所有订阅者投递事件。
    - threading.Queue 是线程安全的，解决了原先 asyncio.Queue 跨 event loop
      操作导致的 data race（put 在 self._loop / get 在 uvicorn loop）。
    - _latest_frame / _latest_metrics 快照让晚连接者（刷新页面）立即看到当前状态。
    - _episode_summary / _heatmaps 在 episode 结束后持久保存，新连接也能收到。
    """

    def __init__(self):
        self.env = None
        self.coordinator = None
        self.obs = None

        self.running = False
        self.paused = False
        self.step = 0
        self.max_steps = 1000

        self._thread = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()

        # L1: 订阅者集合（每个 SSE 连接一个 bounded threading.Queue）
        self._state_subs: set[thread_queue.Queue] = set()
        self._metrics_subs: set[thread_queue.Queue] = set()
        self._events_subs: set[thread_queue.Queue] = set()
        self._subs_lock = threading.Lock()

        # L1: 最新快照（晚连接 / 刷新页面可看到当前状态）
        self._latest_frame: dict | None = None
        self._latest_metrics: dict | None = None
        self._episode_summary: dict | None = None
        self._heatmaps: dict | None = None
        self._episode_status: str = "idle"  # idle | running | stopped

        # events diff 调度器（升级后：Rule 注册表 + 信封归一化，见 sky_executor/utils/diff.py）
        self._diff = DiffEmitter(self._on_diff_event)

        # ---- JSONL 落盘 sink（AnalysisService 离线归档数据源）----
        # 每个 episode 一个目录：${SKY_LOG_DIR}/<run_id>/{events.jsonl, summary.json}
        # env SKY_LOG_DIR 由 docker-compose 注入（默认 /app/sky_logs）
        self._log_dir: str = os.environ.get("SKY_LOG_DIR", "./sky_logs")
        self._run_id: str | None = None
        self._run_dir: str | None = None
        self._events_fp = None  # events.jsonl 文件句柄（append + line-buffered）

        # 插单队列（线程安全）：HTTP handler 入队，_run_loop 每步开头排空
        # 详见 explore/0704插单能力落地设计.md §3.3
        self._pending_inserts: collections.deque = collections.deque()
        self._insert_lock = threading.Lock()

    def _broadcast(self, subs: set, event: tuple):
        """向所有订阅者的 queue 投递事件（非阻塞，满了丢最旧）。"""
        for q in list(subs):
            try:
                q.put_nowait(event)
            except thread_queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(event)
                except Exception:
                    pass

    def subscribe(self, kind: str) -> thread_queue.Queue:
        """
        新订阅者：拿到一个 bounded queue + 立即收到最新快照。

        kind: "state" | "metrics" | "events"
        """
        q = thread_queue.Queue(maxsize=200)
        with self._subs_lock:
            if kind == "events":
                self._events_subs.add(q)
                # 开场事件（晚连接者也能看到）—— 走 canonical 信封
                q.put_nowait(("event", make_envelope(
                    self.step, f"T+{self.step}s",
                    etype="sim_started",
                    title="仿真启动",
                    message=f"仿真已启动 (step={self.step})",
                )))
            elif kind == "state":
                self._state_subs.add(q)
                # 补发最新快照（晚连接者能看到当前画面）
                if self._latest_frame is not None:
                    q.put_nowait(("state", {
                        "status": self._episode_status,
                        "frame": self._latest_frame,
                    }))
            elif kind == "metrics":
                self._metrics_subs.add(q)
                if self._episode_status == "stopped" and self._episode_summary is not None:
                    q.put_nowait(("metrics", {
                        "status": "stopped",
                        "step": self.step,
                        "episode_summary": self._episode_summary,
                        "heatmap": self._heatmaps,
                    }))
                elif self._latest_metrics is not None:
                    q.put_nowait(("metrics", self._latest_metrics))
        return q

    def unsubscribe(self, kind: str, q: thread_queue.Queue):
        with self._subs_lock:
            if kind == "state":
                self._state_subs.discard(q)
            elif kind == "metrics":
                self._metrics_subs.discard(q)
            elif kind == "events":
                self._events_subs.discard(q)

    def _open_run_log(self):
        """开启新 episode 的 JSONL 日志：生成 run_id + 创建目录 + 打开 events.jsonl 句柄。
        先关旧句柄（如有），保证一个 episode 一个文件。写盘失败不抛异常，仅打 log。"""
        self._close_run_log()
        try:
            self._run_id = datetime.now().strftime(f"run_%Y%m%d_%H%M%S_{uuid.uuid4().hex[:6]}")
            self._run_dir = os.path.join(self._log_dir, self._run_id)
            os.makedirs(self._run_dir, exist_ok=True)
            # buffering=1 → line-buffered，每行立即刷盘（episode 崩溃也不丢已写事件）
            self._events_fp = open(os.path.join(self._run_dir, "events.jsonl"), "a", buffering=1)
            print(f"[sim_server] JSONL sink 开启: {self._run_dir}/events.jsonl")
        except Exception as e:
            print(f"[sim_server] JSONL sink 开启失败（不影响 SSE 流）: {e}")
            self._run_id = None
            self._run_dir = None
            self._events_fp = None

    def _write_event_line(self, envelope: dict):
        """把单条 envelope 追加写入 events.jsonl。写盘异常吞掉，不影响 SSE。"""
        if self._events_fp is None:
            return
        try:
            self._events_fp.write(json.dumps(envelope, ensure_ascii=False) + "\n")
        except Exception as e:
            print(f"[sim_server] events.jsonl 写入失败: {e}")

    def _close_run_log(self, summary: dict | None = None):
        """关闭当前 episode 的 events.jsonl；若传入 summary，额外写 summary.json。"""
        if self._events_fp is None:
            return
        try:
            self._events_fp.flush()
            self._events_fp.close()
        except Exception as e:
            print(f"[sim_server] events.jsonl 关闭失败: {e}")
        finally:
            self._events_fp = None
        if summary is not None and self._run_dir is not None:
            try:
                with open(os.path.join(self._run_dir, "summary.json"), "w") as f:
                    json.dump({
                        "run_id": self._run_id,
                        "step": self.step,
                        "finished_at": datetime.now().isoformat(),
                        "summary": summary,
                    }, f, ensure_ascii=False, indent=2)
            except Exception as e:
                print(f"[sim_server] summary.json 写入失败: {e}")

    def _on_diff_event(self, envelope: dict):
        """DiffEmitter 的 emit 回调：把 canonical 信封包成 SSE 事件元组广播。
        envelope 来自 sky_executor/utils/diff.py 的 make_envelope。
        同时落盘到 events.jsonl（即使无 SSE 订阅者也写，保证离线归档有数据）。"""
        # 1) 落盘优先（即使没人订阅也写，保证归档数据源完整）
        self._write_event_line(envelope)
        # 2) SSE 广播
        if self._events_subs:
            self._broadcast(self._events_subs, ("event", envelope))

    def create(self, config: dict):
        print(f"[sim_server] 创建环境: {config}")

        factory_config = config.get("config", {})
        fjsp_algo = config.get("fjsp_algorithm", "pso")
        mapf_algo = config.get("mapf_algorithm", "astar")
        assigner = config.get("solver_assign", "nearest")

        # 用 use_io.py 同款逻辑解析配置 → 创建环境
        # 传入 mapf_algo 让 create_env_from_config 选择正确的 observation_type
        self.env = create_env_from_config(factory_config, mapf_algorithm=mapf_algo)
        self.obs, info = self.env.reset()

        # Coordinator: 固定用 HTTP 求解器，连接算法容器
        # 算法容器在同一 Docker 网络，用容器名 DNS 通信
        self.coordinator = Coordinator(
            job_solver="http",
            route_solver="http",
            assigner=assigner,
            job_solver_kwargs={
                "service_url": "http://fjsp:8002",
                "algorithm": fjsp_algo,
            },
            route_solver_kwargs={
                "service_url": "http://mapf:8001",
                "pogema_env": self.env.pogema_env,
            },
        )
        self.max_steps = 1000
        self.step = 0

        # L1: 重置 episode 状态与快照
        self._episode_status = "idle"
        self._latest_frame = None
        self._latest_metrics = None
        self._episode_summary = None
        self._heatmaps = None
        self._diff.reset()
        # 开启新 episode 的 JSONL 日志（生成 run_id + 打开 events.jsonl 句柄）
        self._open_run_log()

        print(f"[sim_server] 环境创建完成, fjsp={fjsp_algo}, mapf={mapf_algo}, assigner={assigner}")

    def play(self):
        if self.running and self.paused:
            self.paused = False
            self._pause_event.set()
            print("[sim_server] 仿真继续")
            return

        if self.running:
            return

        self.running = True
        self.paused = False
        self._episode_status = "running"
        self._stop_event.clear()
        self._pause_event.set()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        print("[sim_server] 仿真启动")

    def pause(self):
        self.paused = True
        self._pause_event.clear()
        print("[sim_server] 仿真暂停")

    def reset(self):
        self._stop_internal()
        if self.env:
            self.obs, info = self.env.reset()
            self.step = 0
            self._episode_status = "idle"
            self._latest_frame = None
            self._latest_metrics = None
            self._episode_summary = None
            self._heatmaps = None
            self._diff.reset()
            # 关闭当前 episode 的 events.jsonl（reset 等同 episode 边界，无 summary）
            self._close_run_log()
        print("[sim_server] 环境已重置")

    def stop(self):
        self._stop_internal()
        self._episode_status = "stopped"
        # 关闭当前 episode 的 events.jsonl（手动 stop 也是 episode 边界）
        self._close_run_log()
        print("[sim_server] 仿真停止")

    def _stop_internal(self):
        self._stop_event.set()
        self._pause_event.set()
        if self._thread:
            self._thread.join(timeout=10)
        self.running = False
        self._thread = None

    def _build_frame(self) -> dict:
        pogema = self.env.pogema_env
        agv_list = pogema.get_agv_info()

        # ---- op 队列长度: 按 assigned_machine 分组统计 PENDING op ----
        pending_count_by_machine: dict[int, int] = {}
        for job in pogema.jobs:
            for op in job.ops:
                if op.status == "PENDING" and op.assigned_machine is not None:
                    pending_count_by_machine[op.assigned_machine] = (
                        pending_count_by_machine.get(op.assigned_machine, 0) + 1
                    )

        # ---- machine 列表 (字段升级: current_op 改对象 + status/queue_length) ----
        machines_out = []
        for m in pogema.machines:
            op = m.current_op
            if op is not None:
                # 找到 op 在 job.ops 中的索引
                job = pogema.jobs[op.job_id] if op.job_id < len(pogema.jobs) else None
                index_in_job = -1
                total_in_job = len(job.ops) if job else 0
                if job is not None:
                    for idx, jop in enumerate(job.ops):
                        if jop.op_id == op.op_id:
                            index_in_job = idx
                            break
                # step_done: machine_process_time[m.id] 是当前 op 已加工步数
                step_done = pogema.machine_process_time.get(m.id, 0)
                proc_time = op.proc_time
                current_op_dict = {
                    "job_id": op.job_id,
                    "op_id": op.op_id,
                    "index_in_job": index_in_job,
                    "total_in_job": total_in_job,
                    "step_done": step_done,
                    "proc_time": proc_time,
                }
                status = "WORKING"
            else:
                current_op_dict = None
                # IDLE = 无 op 且无 transfer 阻塞; BLOCKED 暂用 IDLE 近似
                status = "IDLE"

            machines_out.append({
                "id": m.id,
                "location": list(m.location),
                "status": status,
                "current_op": current_op_dict,
                "queue_length": pending_count_by_machine.get(m.id, 0),
            })

        # ---- jobs 列表 (新增顶层字段, 遍历 pogema.jobs) ----
        jobs_out = []
        for job in pogema.jobs:
            ops_out = []
            done_count = 0
            for op in job.ops:
                if op.status == "FINISHED":
                    done_count += 1
                ops_out.append({
                    "op_id": op.op_id,
                    "status": op.status,
                    "proc_time": op.proc_time,
                    "assigned_machine": op.assigned_machine,
                    "arrive_machine_at": op.arrive_machine_at,
                    "start_process_at": op.start_process_at,
                    "finish_process_at": op.finish_process_at,
                    "wait_for_machine_time": op.wait_for_machine_time,
                })
            jobs_out.append({
                "job_id": job.job_id,
                "release": job.release,
                "due": job.due,
                "is_completed": job.is_completed,
                "completion_time": job.completion_time,
                "progress": {"done": done_count, "total": len(job.ops)},
                "ops": ops_out,
            })

        return {
            "timestamp": f"T+{self.step}s",
            "env_timeline": pogema.env_timeline,
            "grid_state": {
                "positions_xy": [list(agv.pos) for agv in agv_list],
                "is_active": [agv.current_task is not None for agv in agv_list],
            },
            "machines": machines_out,
            "jobs": jobs_out,
            "active_transfers": [
                {
                    "task_id": t.task_id,
                    "job_id": t.job_id,
                    "op_id": t.op_id,
                    "source": list(t.source),
                    "destination": list(t.destination) if t.destination else None,
                }
                for t in pogema.active_transfers
            ],
        }

    def _dump_agv_state(self, tag: str = ""):
        """诊断: 打印每个 AGV 的位置 + current_task，定位死锁。"""
        if not self.env:
            return
        try:
            pogema = self.env.pogema_env
            agv_list = pogema.get_agv_info()
            lines = []
            for i, agv in enumerate(agv_list):
                pos = tuple(agv.pos) if hasattr(agv, "pos") else "?"
                tgt = getattr(agv, "target", None)
                tgt = tuple(tgt) if tgt is not None else None
                task = getattr(agv, "current_task", None)
                lines.append(f"AGV{i}@{pos} tgt={tgt} task={task}")
            print(f"[sim_server] [{tag}] " + " | ".join(lines), flush=True)
        except Exception as e:
            print(f"[sim_server] [{tag}] dump 失败: {e}", flush=True)

    # ==================== 插单：API + drain ====================
    # 设计见 explore/0704插单能力落地设计.md §3.3
    # 关键不变量：
    #   1. job_id = len(pogema_env.jobs) + queue 内已分配数（保持 self.jobs[job_id] 索引一致）
    #   2. drain 原子更新 jobs + hash_operations（避免半更新态）
    #   3. drain 在 coordinator.decide 之前，下一步 obs 立即看到新 job

    def insert_jobs(self, body: dict) -> dict:
        """v2 主入口：解析 + 校验 FJSP body → 批量入队。返回 {status, inserted, rejected}。
        - 整批顶层校验失败（body shape / extensions 长度）→ 抛 ValueError，handler 回 error
        - 单 job 校验失败 → 进入 rejected，其他继续入队（status='partial'）
        - 全部成功 → status='ok'
        - machines 不匹配自适应：file < env 放行 warning；file > env 剔除越界候选 warning
        - episode 未启动时同样接受，挂入 _pending_inserts，play 后由 _run_loop 自动 drain
        线程安全：与 _run_loop 跨线程，_insert_lock 串行化 job_id 分配。"""
        if self.env is None:
            raise RuntimeError("环境尚未创建（请先 switch factory）")

        num_machines = len(self.env.pogema_env.machines)
        jobs_data, extensions, machines_count = _parse_insert_body(body)

        # 机器数自适应：少则放行（多余机器空闲），多则裁剪候选
        warnings = []
        if machines_count is not None and machines_count != num_machines:
            if machines_count > num_machines:
                warnings.append(
                    f"文件机器数({machines_count}) > 当前工厂({num_machines})，"
                    f"已自动剔除 machine ≥ {num_machines} 的候选；某些 op 可能因此被拒绝"
                )
                jobs_data = _trim_machine_candidates(jobs_data, num_machines)
            else:
                warnings.append(
                    f"文件机器数({machines_count}) < 当前工厂({num_machines})，"
                    f"多余机器将保持空闲"
                )

        valid_specs, rejected = _validate_fjsp_instance(jobs_data, extensions, num_machines)

        inserted = []
        with self._insert_lock:
            pending_count = len(self._pending_inserts)
            current_jobs = len(self.env.pogema_env.jobs)
            next_id = current_jobs + pending_count
            for candidates_per_op, release, due, _prio in valid_specs:
                job = _fjsp_to_job(candidates_per_op, next_id, release=release, due=due)
                self._pending_inserts.append(job)
                inserted.append({"job_id": next_id, "ops_count": len(job.ops)})
                next_id += 1

        status = "ok" if not rejected else "partial"
        queued = not self.running
        print(
            f"[sim_server] 批量插单入队：inserted={len(inserted)}, "
            f"rejected={len(rejected)}, job_ids={[i['job_id'] for i in inserted]}, "
            f"running={self.running}",
            flush=True,
        )
        result = {
            "status": status,
            "inserted": inserted,
            "rejected": rejected,
        }
        if warnings:
            result["warnings"] = warnings
        if queued:
            result["queued"] = True
            result["message"] = "episode 未启动，已挂起，play 后自动入队"
        return result

    def insert_job(self, spec: dict) -> dict:
        """v1 alias：旧 ops/release/due 单 job spec → 转 v2 → 走主逻辑。
        保留 6 个月过渡，新代码用 insert_jobs。"""
        body = _v1_to_v2(spec)
        return self.insert_jobs(body)

    def _drain_pending_inserts(self):
        """_run_loop 每步开头调用。把挂起的新 job 原子地接入 pogema_env。
        - append 到 pogema_env.jobs（episode 因 job_all_done() 自动延寿）
        - 增量更新 hash_operations（machine_process / _deliver 依赖此字典）

        持锁覆盖整个 append + hash 更新，避免与 insert_job 的 job_id 分配竞争
        （见 0704 设计风险 #9）。"""
        if not self._pending_inserts:
            return

        with self._insert_lock:
            pending = list(self._pending_inserts)
            self._pending_inserts.clear()
            if not pending:
                return

            pogema = self.env.pogema_env
            inserted = []
            for job in pending:
                pogema.jobs.append(job)
                # 增量更新 hash_operations（不全量重建，避免性能抖动）
                for op in job.ops:
                    pogema.hash_operations[(job.job_id, op.op_id)] = op
                inserted.append(job.job_id)

        print(f"[sim_server] 插单排空：{inserted}，当前 jobs 总数={len(pogema.jobs)}",
              flush=True)

    def _run_loop(self):
        import time
        try:
            while not self._stop_event.is_set():
                self._pause_event.wait()
                if self._stop_event.is_set():
                    break

                # ---- 插单：每步开头排空挂起的新 job（详见 0704插单能力落地设计.md）----
                # drain 必须在 decide 之前：新 job 进入 pogema_env.jobs 后，
                # self.obs["job_observation"]["jobs"] 因引用语义立刻可见，
                # coordinator.decide 即可调度。
                self._drain_pending_inserts()

                # ---- 诊断: decide 耗时 + 之前 AGV 状态 ----
                self._dump_agv_state("pre-decide")
                t0 = time.time()
                print(f"[sim_server] step={self.step} 开始 decide...", flush=True)
                actions = self.coordinator.decide(self.obs)
                t_decide = time.time() - t0
                # 提取关键 actions 字段避免日志过长
                aa = actions.get("agent_actions", []) if isinstance(actions, dict) else []
                ma = actions.get("job_actions", {}).get("machine_actions", []) if isinstance(actions, dict) else []
                tr = actions.get("job_actions", {}).get("transfer_requests", []) if isinstance(actions, dict) else []
                asn = actions.get("assign_actions", {}).get("assignments", {}) if isinstance(actions, dict) else {}
                pend = actions.get("assign_actions", {}).get("pending_transfers", []) if isinstance(actions, dict) else []
                print(f"[sim_server] step={self.step} decide 完成 ({t_decide:.2f}s): "
                      f"agent={aa}, machine_actions={len(ma)}, transfer_requests={len(tr)}, "
                      f"assignments={asn}, pending={len(pend)}", flush=True)

                # ---- 诊断: env.step 耗时 ----
                t1 = time.time()
                self.obs, rewards, terminations, truncations, infos = self.env.step(actions)
                t_step = time.time() - t1
                self.step += 1
                print(f"[sim_server] step={self.step} env.step 完成 ({t_step:.2f}s)", flush=True)

                frame = self._build_frame()
                self._latest_frame = frame
                print(f"[sim_server] step={self.step} frame 已生成, "
                      f"AGV数={len(frame['grid_state']['positions_xy'])}, "
                      f"机器数={len(frame['machines'])}, "
                      f"transfers={len(frame['active_transfers'])}", flush=True)

                # 派生业务事件（Rule 注册表 + 信封归一化）
                self._diff.diff(frame, step=self.step)

                state_event = ("state", {"status": "running", "frame": frame})
                metrics_data = {
                    "status": "running",
                    "step": self.step,
                    "metrics": infos.get("metrics", {}),
                    "metrics_reward": infos.get("metrics_reward", 0.0),
                }
                self._latest_metrics = metrics_data
                metrics_event = ("metrics", metrics_data)

                # L1: 广播给所有订阅者（线程安全的 threading.Queue）
                with self._subs_lock:
                    num_state_subs = len(self._state_subs)
                    num_metrics_subs = len(self._metrics_subs)
                    self._broadcast(self._state_subs, state_event)
                    self._broadcast(self._metrics_subs, metrics_event)

                print(f"[sim_server] step={self.step} 已广播: "
                      f"state订阅者={num_state_subs}, metrics订阅者={num_metrics_subs}", flush=True)

                if terminations.get("job_done") or self.step >= self.max_steps:
                    # lifecycle 事件：job_done → episode_completed；步数上限 → episode_truncated
                    if terminations.get("job_done"):
                        self._diff.emit_lifecycle("episode_completed", step=self.step)
                    else:
                        self._diff.emit_lifecycle("episode_truncated", step=self.step)
                    # episode 结束时发送汇总 + 热力图
                    summary = self.env.metrics_hub.get_episode_summary()
                    heatmaps = self.env.metrics_hub.get_heatmaps()
                    self._episode_summary = summary
                    self._heatmaps = {
                        "transit": heatmaps["transit"].tolist(),
                        "occupancy": heatmaps["occupancy"].tolist(),
                        "obstacles": heatmaps["obstacles"].tolist(),
                    }
                    done_metrics_event = ("metrics", {
                        "status": "stopped",
                        "step": self.step,
                        "episode_summary": summary,
                        "heatmap": self._heatmaps,
                    })
                    done_event = ("state", {"status": "stopped", "frame": frame})

                    self._episode_status = "stopped"
                    with self._subs_lock:
                        self._broadcast(self._metrics_subs, done_metrics_event)
                        self._broadcast(self._state_subs, done_event)
                    # 落盘 summary.json + 关闭 events.jsonl（episode 正常结束）
                    self._close_run_log(summary=summary)
                    self.running = False
                    break

                # 每步间隔，给前端渲染时间 + 避免 decide 过快压垮 fjsp/mapf
                self._stop_event.wait(0.5)
        except Exception as e:
            # _run_loop 线程异常退出（如 coordinator.decide 连不上 fjsp/mapf）。
            # 必须重置 running flag，否则后续 play() 会走 if self.running: return
            # 直接返回，仿真永远无法重启。
            import traceback
            print(f"[sim_server] _run_loop 异常崩溃:\n{traceback.format_exc()}")
            self._episode_status = "error"
            err_event = ("state", {"status": "error", "error": str(e), "frame": self._latest_frame})
            with self._subs_lock:
                self._broadcast(self._state_subs, err_event)
        finally:
            self.running = False
            self._thread = None
            # 兜底：异常崩溃也要关闭 events.jsonl（无 summary）
            self._close_run_log()


manager = SimulationManager()


# ==================== HTTP 接口 ====================

@app.post("/sim/create")
async def create_sim(config: dict):
    manager.create(config)
    return {"status": "ok"}


@app.post("/sim/play")
async def play():
    manager.play()
    return {"status": "ok"}


@app.post("/sim/pause")
async def pause():
    manager.pause()
    return {"status": "ok"}


@app.post("/sim/reset")
async def reset():
    manager.reset()
    return {"status": "ok"}


@app.post("/sim/stop")
async def stop():
    manager.stop()
    return {"status": "ok"}


@app.post("/sim/insert_jobs")
async def insert_jobs(body: dict):
    """v2 主端点：批量插单，吃 FJSP 实例格式。
    body = {machines?, jobs: [[[{machine, processing}]]], extensions?}
    成功返回 {status: ok|partial, inserted: [{job_id, ops_count}], rejected: [{index, message}]}。
    顶层校验失败返回 {status: error, message}（HTTP 200，错误体现在 body 里）。"""
    try:
        return manager.insert_jobs(body)
    except ValueError as e:
        # 顶层 body / extensions / machines 校验失败
        return {"status": "error", "message": str(e)}
    except RuntimeError as e:
        # episode 未运行
        return {"status": "error", "message": str(e)}


@app.post("/sim/insert_job")
async def insert_job(spec: dict):
    """v1 alias（deprecated，6 个月后移除）：旧 ops/release/due 单 job spec。
    内部走 _v1_to_v2 转 v2 后调用主逻辑。返回与 /sim/insert_jobs 一致的格式。"""
    try:
        return manager.insert_job(spec)
    except ValueError as e:
        return {"status": "error", "message": str(e)}
    except RuntimeError as e:
        return {"status": "error", "message": str(e)}


@app.get("/sim/state")
async def get_state():
    return {"step": manager.step, "running": manager.running}


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/stream/state")
async def stream_state():
    """L1: 每个连接独立订阅，断开时自动 unsubscribe。"""
    q = manager.subscribe("state")

    async def generate():
        try:
            while True:
                # threading.Queue.get(block=True, timeout=1.0)：
                # 带超时是为了让 executor 线程定期释放，避免客户端断开后
                # q.get() 永久阻塞导致线程泄漏 + event loop 卡死。
                try:
                    event = await asyncio.to_thread(q.get, True, 1.0)
                except thread_queue.Empty:
                    continue
                event_type, data = event
                yield f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
        finally:
            manager.unsubscribe("state", q)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/stream/metrics")
async def stream_metrics():
    """L1: 每个连接独立订阅，断开时自动 unsubscribe。"""
    q = manager.subscribe("metrics")

    async def generate():
        try:
            while True:
                try:
                    event = await asyncio.to_thread(q.get, True, 1.0)
                except thread_queue.Empty:
                    continue
                event_type, data = event
                yield f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
        finally:
            manager.unsubscribe("metrics", q)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/stream/events")
async def stream_events():
    """L1: 每个连接独立订阅 events，断开时自动 unsubscribe。"""
    q = manager.subscribe("events")

    async def generate():
        try:
            while True:
                try:
                    event = await asyncio.to_thread(q.get, True, 1.0)
                except thread_queue.Empty:
                    continue
                event_type, data = event
                yield f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
        finally:
            manager.unsubscribe("events", q)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
