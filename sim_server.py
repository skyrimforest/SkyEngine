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
from datetime import datetime
from collections import deque
from copy import deepcopy

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pogema import GridConfig

from sky_executor.grid_factory.factory.Utils.structure import (
    MachineConfig, JobConfig, Job, Operation,
)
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
    返回: 多行字符串，行=x, 列=y, '#' 障碍, '.' 自由。
    注意：pogema 的 Grid 使用 obstacles[x, y]，不是常规图像矩阵的 [row=y, col=x]。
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
    for x in range(size):
        rows.append("".join("#" if (x, y) in blocked else "." for y in range(size)))
    return "\n".join(rows)


def normalize_exception_config_for_env(exception_config: dict | None, obs_radius: int) -> dict | None:
    """Convert frontend-facing exception_config coordinates into Pogema internal grid coordinates."""
    if not exception_config:
        return exception_config
    normalized = deepcopy(exception_config)
    for event in normalized.get("schedule", []) or []:
        if event.get("type") != "temporary_obstacle" or "cell" not in event:
            continue
        cell = event.get("cell")
        if not isinstance(cell, (list, tuple)) or len(cell) < 2:
            continue
        event["cell"] = [int(cell[0]) + obs_radius, int(cell[1]) + obs_radius]
    return normalized


def extract_processing_time_config(op: dict) -> dict | None:
    """Return operation-level processing time config, if present."""
    for key in (
        "processing_time_config",
        "processing_time_distribution",
        "processing_time_distributions",
    ):
        value = op.get(key)
        if isinstance(value, dict):
            return deepcopy(value)
    return None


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
    obs_radius = grid_cfg.obs_radius or 0
    machine_positions = [
        (
            int(machine["location"][0]) + obs_radius,
            int(machine["location"][1]) + obs_radius,
        )
        for machine in machines.values()
    ]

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
    # 在线 FJSP 标准格式：每道工序必须给出候选机器及各自加工时间。
    for job_idx, job in enumerate(job_list):
        job_ops = []
        for op_idx, op in enumerate(job.get("operations", [])):
            mowt = op.get("machine_options_with_time")
            if not isinstance(mowt, list) or not mowt:
                raise ValueError(
                    "Invalid job operation format: "
                    f"jobs.job_list[{job_idx}].operations[{op_idx}] must define "
                    "machine_options_with_time as [[machine_id, proc_time], ...]."
                )
            options_with_time = []
            for opt_idx, item in enumerate(mowt):
                if not isinstance(item, (list, tuple)) or len(item) != 2:
                    raise ValueError(
                        "Invalid machine_options_with_time item: "
                        f"jobs.job_list[{job_idx}].operations[{op_idx}]."
                        f"machine_options_with_time[{opt_idx}] must be [machine_id, proc_time]."
                    )
                machine_id, proc_time = item
                options_with_time.append((int(machine_id), float(proc_time)))
                all_durations.append(float(proc_time))
            # custom_time strategy 期望 op_info[0] = List[Tuple[machine_id, proc_time]]
            # 第三个元素为可选工序级 processing_time_config。
            job_ops.append((options_with_time, options_with_time[0][1], extract_processing_time_config(op)))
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
        strategy="custom_time",
        custom_jobs=custom_jobs,
    )

    # ---- 设置机器位置为 possible_targets ----
    grid_cfg.possible_targets_xy = machine_positions

    exception_config = normalize_exception_config_for_env(
        config.get("exception_config"),
        grid_cfg.obs_radius or 0,
    )

    return GridFactoryEnv(
        grid_config=grid_cfg,
        machine_config=machine_cfg,
        job_config=job_cfg,
        random_target=False,
        exception_config=exception_config,
        processing_time_config=config.get("processing_time_config"),
    )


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
        self._machine_metadata: dict[int, dict] = {}

        self.running = False
        self.paused = False
        self.step = 0
        self.max_steps = 1000
        self.step_interval_seconds = 0.5

        self._thread = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._env_lock = threading.RLock()
        self._run_generation = 0
        self._last_error: dict | None = None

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
        self._termination_reason: str | None = None
        self._event_history: list[dict] = []
        self._insert_lock = threading.Lock()
        self._pending_inserts = deque()
        self._insertion_requests: list[dict] = []
        self._next_insert_id = 1
        self._next_job_id = 0
        self._plan_revision = 0
        self._fjsp_algorithm = ""
        self._mapf_algorithm = ""
        self._assigner_name = ""
        self._job_solver_name = ""
        self._route_solver_name = ""
        self._supports_job_insertion = False
        self._insertion_metrics = {
            "inserted_jobs_completed": 0,
            "job_replan_count": 0,
            "job_replan_failed": 0,
            "job_replan_latency_ms": 0.0,
            "urgent_response_time": 0.0,
        }

        # events diff 调度器（升级后：Rule 注册表 + 信封归一化，见 sky_executor/utils/diff.py）
        self._diff = DiffEmitter(self._on_diff_event)

        # ---- JSONL 落盘 sink（AnalysisService 离线归档数据源）----
        # 每个 episode 一个目录：${SKY_LOG_DIR}/<run_id>/{events.jsonl, summary.json}
        # env SKY_LOG_DIR 由 docker-compose 注入（默认 /app/sky_logs）
        self._log_dir: str = os.environ.get("SKY_LOG_DIR", "./sky_logs")
        self._run_id: str | None = None
        self._run_dir: str | None = None
        self._events_fp = None  # events.jsonl 文件句柄（append + line-buffered）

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
        q = thread_queue.Queue(maxsize=10000 if kind == "events" else 200)
        with self._subs_lock:
            if kind == "events":
                self._events_subs.add(q)
                for envelope in self._event_history:
                    q.put_nowait(("event", deepcopy(envelope)))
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
        envelope 来自 sky_executor/utils/diff.py 的 make_envelope。"""
        self._record_stream_event(envelope)

    def _record_stream_event(self, envelope: dict):
        self._event_history.append(deepcopy(envelope))
        if self._events_subs:
            self._broadcast(self._events_subs, ("event", envelope))

    @staticmethod
    def _parse_max_steps(factory_config: dict) -> int | None:
        """Read simulation_control.max_steps; None means run until job_done."""
        control = factory_config.get("simulation_control") or {}
        raw = control.get("max_steps", 1000)
        if raw is None:
            return None
        if isinstance(raw, str):
            value = raw.strip().lower()
            if value in {"", "none", "null", "unlimited", "infinite"}:
                return None
            raw = value
        try:
            return max(1, int(raw))
        except (TypeError, ValueError):
            return 1000

    @staticmethod
    def _parse_step_interval(config: dict, factory_config: dict) -> float:
        control = factory_config.get("simulation_control") or {}
        raw = config.get(
            "step_interval_seconds",
            control.get("step_interval_seconds", 0.5),
        )
        try:
            return max(0.0, float(raw))
        except (TypeError, ValueError):
            return 0.5

    def _exception_message(self, etype: str, payload: dict) -> tuple[str, str]:
        """Translate ExceptionInjector records into user-facing stream events."""
        if etype == "machine_breakdown":
            mid = payload.get("machine_id")
            duration = payload.get("duration_steps")
            return "机器故障", f"{self._machine_label(mid)} 故障，预计维修 {duration} 步"
        if etype == "machine_recovery":
            return "机器恢复", f"{self._machine_label(payload.get('machine_id'))} 已恢复"
        if etype == "agv_breakdown":
            aid = payload.get("agv_id")
            duration = payload.get("duration_steps")
            return "AGV 故障", f"AGV-{aid} 故障，预计维修 {duration} 步"
        if etype == "agv_recovery":
            return "AGV 恢复", f"AGV-{payload.get('agv_id')} 已恢复"
        if etype == "temporary_obstacle":
            cell = payload.get("cell")
            duration = payload.get("duration_steps")
            return "临时障碍", f"格点 {cell} 出现临时障碍，持续 {duration} 步"
        if etype == "obstacle_clear":
            return "障碍清除", f"格点 {payload.get('cell')} 临时障碍已清除"
        if etype == "urgent_job_arrival":
            return "紧急插单", f"新增紧急 Job{payload.get('job_id')}，共 {payload.get('op_count')} 道工序"
        return "异常事件", etype

    def _machine_label(self, runtime_id) -> str:
        try:
            machine_id = int(runtime_id)
        except (TypeError, ValueError):
            return f"M{runtime_id}"
        metadata = self._machine_metadata.get(machine_id, {})
        return str(metadata.get("display_name") or f"M{machine_id}")

    def _to_public_xy(self, pos):
        """Pogema stores positions with an obs_radius border; UI/config use map-local xy."""
        if self.env is None:
            return list(pos)
        pogema = self.env.pogema_env
        obs_radius = getattr(pogema.grid_config, "obs_radius", 0) or 0
        x, y = pos
        return [int(x) - obs_radius, int(y) - obs_radius]

    def _to_internal_xy(self, pos):
        """UI/config use map-local xy; Pogema stores coordinates with an obs_radius border."""
        if self.env is None:
            return list(pos)
        pogema = self.env.pogema_env
        obs_radius = getattr(pogema.grid_config, "obs_radius", 0) or 0
        x, y = pos
        return [int(x) + obs_radius, int(y) + obs_radius]

    def _public_exception_payload(self, etype: str, payload: dict) -> dict:
        public_payload = deepcopy(payload or {})
        if etype in {"machine_breakdown", "machine_recovery"}:
            machine_id = public_payload.get("machine_id")
            try:
                metadata = self._machine_metadata.get(int(machine_id), {})
            except (TypeError, ValueError):
                metadata = {}
            public_payload["display_name"] = metadata.get("display_name", f"M{machine_id}")
            public_payload["config_key"] = metadata.get("config_key")
        if etype in {"temporary_obstacle", "obstacle_clear"}:
            cell = public_payload.get("cell")
            if isinstance(cell, (list, tuple)) and len(cell) >= 2:
                public_payload["cell"] = self._to_public_xy(cell)
        if etype == "agv_breakdown":
            position = public_payload.get("position")
            if isinstance(position, (list, tuple)) and len(position) >= 2:
                public_payload["position"] = self._to_public_xy(position)
        return public_payload

    def _public_exception_event(self, event: dict) -> dict:
        public_event = deepcopy(event)
        etype = public_event.get("type", "exception")
        public_event["payload"] = self._public_exception_payload(
            etype,
            public_event.get("payload") or {},
        )
        return public_event

    def _emit_exception_events(self, events: list[dict], step: int):
        """Emit ExceptionInjector records through the same canonical event stream."""
        if not events:
            return
        for raw_event in events:
            event = self._public_exception_event(raw_event)
            etype = event.get("type", "exception")
            payload = event.get("payload") or {}
            title, message = self._exception_message(etype, payload)
            envelope = make_envelope(
                event.get("step", step),
                f"T+{event.get('step', step)}s",
                etype=etype,
                title=title,
                message=message,
                level=event.get("level"),
                payload=payload,
            )
            self._record_stream_event(envelope)

    def _normalize_manual_exception_event(self, event: dict) -> dict:
        normalized = deepcopy(event or {})
        if "delay_steps" in normalized:
            normalized["start_step"] = int(self.step) + max(0, int(normalized.get("delay_steps") or 0))
        if normalized.get("type") == "temporary_obstacle" and normalized.get("cell") is not None:
            cell = normalized.get("cell")
            if isinstance(cell, (list, tuple)) and len(cell) >= 2:
                normalized["cell"] = self._to_internal_xy(cell)
        return normalized

    def _normalize_manual_exception_target(self, target: dict | None) -> dict:
        normalized = deepcopy(target or {})
        if normalized.get("type") == "temporary_obstacle" and normalized.get("cell") is not None:
            cell = normalized.get("cell")
            if isinstance(cell, (list, tuple)) and len(cell) >= 2:
                normalized["cell"] = self._to_internal_xy(cell)
        return normalized

    def _broadcast_current_frame(self):
        if self.env is None:
            return
        frame = self._build_frame()
        self._latest_frame = frame
        with self._subs_lock:
            self._broadcast(self._state_subs, ("state", {"status": self._episode_status, "frame": frame}))

    def _emit_insert_event(self, etype: str, record: dict, **extra):
        payload = {
            "request_id": record["request_id"],
            "job_ids": list(record.get("job_ids", [])),
            "revision": record.get("revision"),
            "latency_ms": record.get("latency_ms"),
            "source": "manual",
            **extra,
        }
        titles = {
            "job_replan_started": ("插单重规划", "正在为紧急订单重排未承诺任务"),
            "urgent_job_arrival": ("紧急插单", "紧急订单已进入执行计划"),
            "job_replan_completed": ("重规划完成", "紧急订单已完成排程"),
            "job_replan_failed": ("重规划失败", record.get("error") or "无法生成新计划"),
        }
        title, message = titles[etype]
        self._record_stream_event(make_envelope(
            self.step, f"T+{self.step}s", etype=etype, title=title,
            message=message, level="error" if etype.endswith("failed") else "info",
            payload=payload,
        ))

    def _emit_insert_phase_event(self, record: dict):
        phase = record.get("phase", "queued")
        labels = {
            "queued": "排队", "replanning": "重规划", "scheduled": "已排程",
            "transporting": "运输中", "processing": "加工中",
            "completed": "已完成", "failed": "失败",
        }
        payload = {
            "request_id": record.get("request_id"),
            "phase": phase,
            "job_ids": list(record.get("job_ids", [])),
            "accepted_step": record.get("accepted_step"),
            "revision": record.get("revision"),
            "latency_ms": record.get("latency_ms"),
            "error": record.get("error"),
            "inserted": deepcopy(record.get("inserted", [])),
            "source": "manual",
        }
        self._record_stream_event(make_envelope(
            self.step, f"T+{self.step}s", etype="job_insertion_phase_changed",
            title="插单状态更新",
            message=f"{record.get('request_id')}：{labels.get(phase, phase)}",
            level="error" if phase == "failed" else ("success" if phase == "completed" else "info"),
            payload=payload,
        ))

    @staticmethod
    def _validate_insert_job(raw_job, machine_count):
        if not isinstance(raw_job, list) or not raw_job or len(raw_job) > 20:
            raise ValueError("Job 必须包含 1~20 道工序")
        normalized = []
        for op_index, raw_op in enumerate(raw_job):
            if not isinstance(raw_op, list) or not raw_op:
                raise ValueError(f"工序 {op_index} 缺少候选机器")
            alternatives = []
            seen = set()
            for alt in raw_op:
                if not isinstance(alt, dict):
                    raise ValueError(f"工序 {op_index} 候选项格式错误")
                machine = alt.get("machine")
                processing = alt.get("processing")
                if isinstance(machine, bool) or not isinstance(machine, int) or not 0 <= machine < machine_count:
                    raise ValueError(f"工序 {op_index} 包含非法机器 {machine}")
                if machine in seen:
                    raise ValueError(f"工序 {op_index} 的机器 {machine} 重复")
                if isinstance(processing, bool) or not isinstance(processing, (int, float)) or processing <= 0:
                    raise ValueError(f"工序 {op_index} 加工时间必须大于 0")
                seen.add(machine)
                alternatives.append({"machine": machine, "processing": float(processing)})
            normalized.append(alternatives)
        return normalized

    def enqueue_insert_jobs(self, body: dict) -> dict:
        if self.env is None or not self.running:
            return {"status": "error", "phase": "rejected", "message": "仿真未运行，无法插单"}
        if not self._supports_job_insertion:
            return {
                "status": "error",
                "phase": "rejected",
                "failure_type": "capability_unavailable",
                "message": (
                    "运行时插单尚未接入安全的 plan-revision 激活链路"
                ),
            }
        pogema = self.env.pogema_env
        machine_count = len(pogema.machines)
        if (isinstance(body.get("machines"), bool)
                or not isinstance(body.get("machines"), int)
                or body.get("machines") != machine_count):
            return {"status": "error", "phase": "rejected", "message": f"机器数必须为 {machine_count}"}
        jobs = body.get("jobs")
        if not isinstance(jobs, list) or not jobs or len(jobs) > 20:
            return {"status": "error", "phase": "rejected", "message": "单次请求必须包含 1~20 个 Job"}
        metadata = (body.get("extensions") or {}).get("job_metadata")
        if metadata is not None and (not isinstance(metadata, list) or len(metadata) != len(jobs)):
            return {"status": "error", "phase": "rejected", "message": "job_metadata 必须与 jobs 一一对应"}
        metadata = metadata or [{} for _ in jobs]

        accepted_step = int(self.step)
        with self._insert_lock:
            request_id = f"insert-{self._next_insert_id:04d}"
            self._next_insert_id += 1
            accepted, rejected, pending_jobs = [], [], []
            for index, (raw_job, raw_meta) in enumerate(zip(jobs, metadata)):
                try:
                    operations = self._validate_insert_job(raw_job, machine_count)
                    raw_meta = raw_meta or {}
                    priority = int(raw_meta.get("priority", 100))
                    if priority <= 0:
                        raise ValueError("priority 必须大于 0")
                    due_in = raw_meta.get("due_in_steps")
                    due = None if due_in in (None, "") else accepted_step + int(due_in)
                    if due is not None and due <= accepted_step:
                        raise ValueError("due_in_steps 必须大于 0")
                    job_id = self._next_job_id
                    self._next_job_id += 1
                    name = str(raw_meta.get("name") or f"急单-{job_id}")
                    item = {"index": index, "job_id": job_id, "name": name,
                            "priority": priority, "due": due, "operations": operations,
                            "request_id": request_id}
                    pending_jobs.append(item)
                    accepted.append({k: item[k] for k in ("index", "job_id", "name", "priority", "due")})
                except (TypeError, ValueError) as exc:
                    rejected.append({"index": index, "reason": str(exc)})
            if not accepted:
                return {"status": "error", "phase": "rejected", "request_id": request_id,
                        "accepted_step": accepted_step, "inserted": [], "rejected": rejected}
            record = {
                "request_id": request_id, "phase": "queued", "accepted_step": accepted_step,
                "inserted": accepted, "rejected": rejected, "job_ids": [j["job_id"] for j in pending_jobs],
                "timeline": [{"phase": "queued", "step": accepted_step}], "revision": None,
                "latency_ms": None, "error": None, "_jobs": pending_jobs,
            }
            self._pending_inserts.append(record)
            self._insertion_requests.append(record)
        self._emit_insert_phase_event(record)
        self._broadcast_current_frame()
        return {"status": "partial" if rejected else "ok", "phase": "queued",
                "request_id": request_id, "accepted_step": accepted_step,
                "inserted": accepted, "rejected": rejected}

    def _set_insert_phase(self, record, phase, **fields):
        if record.get("phase") == phase:
            return
        record["phase"] = phase
        record.update(fields)
        record.setdefault("timeline", []).append({"phase": phase, "step": int(self.step)})
        self._emit_insert_phase_event(record)

    def _build_replan_problem(self, new_jobs):
        pogema = self.env.pogema_env
        now = float(self.step)
        committed = set()
        frozen_completion = {}
        committed_destinations = {}
        allow_preemption = any(int(job.get("priority", 0)) >= 200 for job in new_jobs)
        machine_ready = [now] * len(pogema.machines)
        for job in pogema.jobs:
            for op in job.ops:
                if op.status in {"FINISHED", "PROCESSING", "SUSPENDED"}:
                    committed.add((job.job_id, op.op_id))
        for machine in pogema.machines:
            cursor = now
            available = now
            current = machine.current_op
            if current is not None:
                committed.add((current.job_id, current.op_id))
                elapsed = float(pogema.machine_process_time.get(machine.id, 0))
                cursor += max(0.0, float(current.proc_time) - elapsed)
                frozen_completion[(current.job_id, current.op_id)] = cursor
                if not allow_preemption or getattr(current, "priority", 0) >= 200:
                    available = cursor
            for reservation in list(getattr(machine, "urgent_reservations", set())):
                reserved_op = pogema.hash_operations.get(tuple(reservation))
                if reserved_op is None:
                    continue
                committed.add(tuple(reservation))
                cursor += float(reserved_op.remaining_proc_time or reserved_op.proc_time)
                frozen_completion[tuple(reservation)] = cursor
                available = cursor
            queued_ops = sorted(
                list(getattr(machine, "input_queue", [])),
                key=lambda op: -getattr(op, "priority", 0),
            )
            for queued in queued_ops:
                committed.add((queued.job_id, queued.op_id))
                cursor += float(queued.proc_time)
                frozen_completion[(queued.job_id, queued.op_id)] = cursor
                if not allow_preemption or getattr(queued, "priority", 0) >= 200:
                    available = cursor
            for suspended in list(getattr(machine, "suspended_ops", [])):
                committed.add((suspended.job_id, suspended.op_id))
                cursor += float(suspended.remaining_proc_time or suspended.proc_time)
                frozen_completion[(suspended.job_id, suspended.op_id)] = cursor
                if not allow_preemption:
                    available = cursor
            machine_ready[machine.id] = available
        for task in list(pogema.active_transfers) + [t for t in pogema.agv_current_task if t is not None]:
            key = (task.job_id, task.op_id)
            committed.add(key)
            candidates = list(getattr(task, "candidate_machines", []) or [])
            if candidates:
                committed_destinations[key] = int(candidates[0])
            else:
                destination = tuple(task.destination) if task.destination is not None else None
                target = next(
                    (machine for machine in pogema.machines if tuple(machine.location) == destination),
                    None,
                )
                if target is not None:
                    committed_destinations[key] = int(target.id)
            op = pogema.hash_operations.get(key)
            if op is not None:
                frozen_completion[key] = max(frozen_completion.get(key, now), now + float(op.proc_time))

        problem_jobs = []
        for job in pogema.jobs:
            remaining = [op for op in job.ops if (job.job_id, op.op_id) not in committed and op.status == "PENDING"]
            if not remaining:
                continue
            first = remaining[0]
            prev = job.ops[first.op_id - 1] if first.op_id > 0 else None
            ready = frozen_completion.get((job.job_id, first.op_id - 1), now)
            from_machine = getattr(prev, "assigned_machine", None) if prev else -1
            if from_machine is None and prev is not None:
                from_machine = committed_destinations.get((job.job_id, prev.op_id), -1)
            problem_jobs.append(self._problem_job(job, remaining, ready, from_machine))

        materialized = []
        for item in new_jobs:
            ops = []
            for op_id, alternatives in enumerate(item["operations"]):
                pairs = [(int(alt["machine"]), float(alt["processing"])) for alt in alternatives]
                ops.append(Operation(
                    job_id=item["job_id"], op_id=op_id,
                    machine_options=[mid for mid, _ in pairs], machine_options_with_time=pairs,
                    proc_time=min(pt for _, pt in pairs), nominal_proc_time=min(pt for _, pt in pairs),
                    release=now, due=item["due"], priority=item["priority"],
                    request_id=item["request_id"],
                ))
            job = Job(job_id=item["job_id"], ops=ops, release=now, due=item["due"],
                      priority=item["priority"], name=item["name"], request_id=item["request_id"])
            materialized.append(job)
            problem_jobs.append(self._problem_job(job, ops, now, -1))
        return {"current_step": now, "machines": len(pogema.machines),
                "machine_ready_times": machine_ready, "jobs": problem_jobs}, materialized

    @staticmethod
    def _problem_job(job, operations, ready_time, from_machine):
        return {
            "job_id": job.job_id, "ready_time": ready_time, "from_machine": from_machine,
            "priority": getattr(job, "priority", 0), "due": job.due,
            "request_id": getattr(job, "request_id", None),
            "operations": [{
                "op_id": op.op_id,
                "alternatives": [{"machine": int(mid), "processing": float(pt)}
                                 for mid, pt in (op.machine_options_with_time or [(op.assigned_machine, op.proc_time)])],
            } for op in operations],
        }

    def _drain_insert_queue(self):
        while True:
            with self._insert_lock:
                if not self._pending_inserts:
                    return
                record = self._pending_inserts.popleft()
            self._set_insert_phase(record, "replanning")
            self._emit_insert_event("job_replan_started", record)
            started = time.perf_counter()
            try:
                problem, new_jobs = self._build_replan_problem(record.pop("_jobs"))
                result = self.coordinator.job_solver.replan(problem)
                latency = float(result.get("latency_ms", (time.perf_counter() - started) * 1000))
                pogema = self.env.pogema_env
                for job in new_jobs:
                    job.request_id = record["request_id"]
                    for op in job.ops:
                        op.request_id = record["request_id"]
                    pogema.jobs.append(job)
                    for op in job.ops:
                        pogema.hash_operations[(job.job_id, op.op_id)] = op
                replanned_keys = {(j["job_id"], op["op_id"]) for j in problem["jobs"] for op in j["operations"]}
                for attr in ("pending_transfers", "buffered_tasks", "transfers_to_assign"):
                    setattr(pogema, attr, [task for task in getattr(pogema, attr, [])
                                          if (task.job_id, task.op_id) not in replanned_keys])
                if self.obs:
                    self.obs["job_observation"]["jobs"] = pogema.jobs
                    self.obs["job_observation"]["machines"] = pogema.machines
                    self.obs["task_observation"]["pending_transfers"] = pogema.transfers_to_assign
                pogema.job_epoch += 1
                self._plan_revision += 1
                self._set_insert_phase(record, "scheduled", revision=self._plan_revision, latency_ms=latency)
                self._insertion_metrics["job_replan_count"] += 1
                self._insertion_metrics["job_replan_latency_ms"] += latency
                self._emit_insert_event("urgent_job_arrival", record)
                self._emit_insert_event("job_replan_completed", record)
            except Exception as exc:
                self._set_insert_phase(record, "failed", error=str(exc),
                                       latency_ms=round((time.perf_counter() - started) * 1000, 3))
                self._insertion_metrics["job_replan_failed"] += 1
                self._emit_insert_event("job_replan_failed", record)

    def _update_insert_phases(self):
        if self.env is None:
            return
        pogema = self.env.pogema_env
        active = {(t.job_id, t.op_id) for t in pogema.active_transfers}
        jobs = {job.job_id: job for job in pogema.jobs}
        order = {"queued": 0, "replanning": 1, "scheduled": 2,
                 "transporting": 3, "processing": 4, "completed": 5, "failed": 99}
        for record in self._insertion_requests:
            if record["phase"] in {"queued", "replanning", "failed", "completed"}:
                continue
            tracked = [jobs[jid] for jid in record["job_ids"] if jid in jobs]
            target = "scheduled"
            if tracked and all(job.is_completed for job in tracked):
                target = "completed"
            elif any(op.status == "PROCESSING" for job in tracked for op in job.ops):
                target = "processing"
            elif any((job.job_id, op.op_id) in active for job in tracked for op in job.ops):
                target = "transporting"
            if order[target] > order.get(record["phase"], 0):
                start_index = order.get(record["phase"], 0) + 1
                for phase in ("scheduled", "transporting", "processing", "completed"):
                    if start_index <= order[phase] <= order[target]:
                        self._set_insert_phase(record, phase)
                if target == "completed":
                    self._insertion_metrics["inserted_jobs_completed"] += len(tracked)
                    response = max(0, self.step - record["accepted_step"])
                    self._insertion_metrics["urgent_response_time"] += response

    def inject_exception(self, event: dict) -> dict:
        if self.env is None:
            return {"status": "error", "message": "No simulation environment"}
        normalized = self._normalize_manual_exception_event(event)
        with self._env_lock:
            injector = getattr(self.env, "exception_injector", None)
            if injector is None:
                return {"status": "error", "message": "ExceptionInjector is unavailable"}
            result = injector.inject_manual(self.env.pogema_env, self.step, normalized)
            raw_events = list(result.get("events", []))
            public_events = [self._public_exception_event(e) for e in raw_events]
            result["events"] = public_events
            if result.get("status") == "ok":
                self._broadcast_current_frame()
        if result.get("status") == "ok":
            self._emit_exception_events(raw_events, step=self.step)
        return result

    def clear_exceptions(self, target: dict | None = None) -> dict:
        if self.env is None:
            return {"status": "error", "message": "No simulation environment"}
        normalized_target = self._normalize_manual_exception_target(target)
        with self._env_lock:
            injector = getattr(self.env, "exception_injector", None)
            if injector is None:
                return {"status": "error", "message": "ExceptionInjector is unavailable"}
            result = injector.clear_manual(self.env.pogema_env, self.step, normalized_target)
            raw_events = list(result.get("events", []))
            public_events = [self._public_exception_event(e) for e in raw_events]
            result["events"] = public_events
            if result.get("cleared"):
                self._broadcast_current_frame()
        if result.get("events"):
            self._emit_exception_events(raw_events, step=self.step)
        return result

    def create(self, config: dict):
        print(f"[sim_server] 创建环境: {config}")
        self._stop_internal()

        factory_config = config.get("config", {})
        fjsp_algo = str(config.get("fjsp_algorithm", "pso"))
        mapf_algo = str(config.get("mapf_algorithm", "astar"))
        assigner = str(config.get("solver_assign", "nearest"))
        job_solver_name = str(config.get("job_solver", "http")).lower()
        route_solver_name = str(config.get("route_solver", "http")).lower()
        self._fjsp_algorithm = fjsp_algo
        self._mapf_algorithm = mapf_algo
        self._assigner_name = assigner
        self._job_solver_name = job_solver_name
        self._route_solver_name = route_solver_name
        self._supports_job_insertion = False
        self._last_error = None
        self._termination_reason = None

        machines = (factory_config.get("topology") or {}).get("machines") or {}
        self._machine_metadata = {
            index: {
                "config_key": config_key,
                "config_id": machine.get("id", config_key),
                "display_name": machine.get("name") or machine.get("id") or config_key,
            }
            for index, (config_key, machine) in enumerate(machines.items())
        }

        # 用 use_io.py 同款逻辑解析配置 → 创建环境
        # 传入 mapf_algo 让 create_env_from_config 选择正确的 observation_type
        with self._env_lock:
            self.env = create_env_from_config(factory_config, mapf_algorithm=mapf_algo)
            self.env.reset()
            self.obs = self.env.observe()

        job_solver_kwargs = deepcopy(
            config.get("job_solver_config") or {}
        )
        if job_solver_name in {"http", "online_fjsp"}:
            job_solver_kwargs.setdefault(
                "service_url",
                os.getenv("FJSP_SERVICE_URL", "http://fjsp:8002"),
            )
            job_solver_kwargs.setdefault("algorithm", fjsp_algo)

        route_solver_kwargs = deepcopy(
            config.get("route_solver_config") or {}
        )
        if route_solver_name in {"http", "rolling_mapf_http"}:
            route_solver_kwargs.setdefault(
                "service_url",
                os.getenv("MAPF_SERVICE_URL", "http://mapf:8001"),
            )
            route_solver_kwargs.setdefault(
                "pogema_env",
                self.env.pogema_env,
            )

        self.coordinator = Coordinator(
            job_solver=job_solver_name,
            route_solver=route_solver_name,
            assigner=assigner,
            job_solver_kwargs=job_solver_kwargs,
            route_solver_kwargs=route_solver_kwargs,
            assigner_kwargs=deepcopy(
                config.get("assigner_config") or {}
            ),
        )
        self.max_steps = self._parse_max_steps(factory_config)
        self.step_interval_seconds = self._parse_step_interval(
            config,
            factory_config,
        )
        self.step = 0
        self._next_job_id = max((job.job_id for job in self.env.pogema_env.jobs), default=-1) + 1
        self._next_insert_id = 1
        self._plan_revision = 0
        self._pending_inserts.clear()
        self._insertion_requests = []
        self._insertion_metrics = {
            "inserted_jobs_completed": 0, "job_replan_count": 0,
            "job_replan_failed": 0, "job_replan_latency_ms": 0.0,
            "urgent_response_time": 0.0,
        }

        # L1: 重置 episode 状态与快照
        self._episode_status = "idle"
        self._latest_frame = None
        self._latest_metrics = None
        self._episode_summary = None
        self._heatmaps = None
        self._event_history = []
        self._diff.reset()
        # 开启新 episode 的 JSONL 日志（生成 run_id + 打开 events.jsonl 句柄）
        self._open_run_log()

        max_steps_label = self.max_steps if self.max_steps is not None else "unlimited"
        print(
            "[sim_server] 环境创建完成, "
            f"job_solver={job_solver_name}/{fjsp_algo}, "
            f"route_solver={route_solver_name}/{mapf_algo}, "
            f"assigner={assigner}, max_steps={max_steps_label}, "
            f"step_interval={self.step_interval_seconds}s"
        )

    def play(self):
        if self.env is None or self.coordinator is None:
            raise RuntimeError("请先调用 /sim/create 创建仿真环境")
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
        generation = self._run_generation
        self._thread = threading.Thread(target=self._run_loop, args=(generation,), daemon=True)
        self._thread.start()
        print("[sim_server] 仿真启动")

    def pause(self):
        self.paused = True
        self._pause_event.clear()
        print("[sim_server] 仿真暂停")

    def reset(self):
        self._stop_internal()
        if self.env:
            with self._env_lock:
                self.env.reset()
                self.obs = self.env.observe()
                self.step = 0
                self._episode_status = "idle"
                self._termination_reason = None
                self._latest_frame = None
                self._latest_metrics = None
                self._episode_summary = None
                self._heatmaps = None
                self._event_history = []
                self._pending_inserts.clear()
                self._insertion_requests = []
                self._next_job_id = max((job.job_id for job in self.env.pogema_env.jobs), default=-1) + 1
                self._next_insert_id = 1
                self._plan_revision = 0
                self._insertion_metrics = {
                    "inserted_jobs_completed": 0, "job_replan_count": 0,
                    "job_replan_failed": 0, "job_replan_latency_ms": 0.0,
                    "urgent_response_time": 0.0,
                }
                self._diff.reset()
        print("[sim_server] 环境已重置")

    def stop(self):
        self._stop_internal()
        self._episode_status = "stopped"
        if self._termination_reason is None:
            self._termination_reason = "manual_stop"
        # 关闭当前 episode 的 events.jsonl（手动 stop 也是 episode 边界）
        self._close_run_log()
        print("[sim_server] 仿真停止")

    def _stop_internal(self):
        self._run_generation += 1
        self._stop_event.set()
        self._pause_event.set()
        if self._thread:
            self._thread.join(timeout=10)
        self.running = False
        self._thread = None

    def _build_frame(self) -> dict:
        self._update_insert_phases()
        pogema = self.env.pogema_env
        agv_list = pogema.get_agv_info()

        # ---- op 队列长度: 按 assigned_machine 分组统计 PENDING op ----
        pending_count_by_machine: dict[int, int] = {}
        jobs_by_id = {job.job_id: job for job in pogema.jobs}
        for job in pogema.jobs:
            for op in job.ops:
                if op.status == "PENDING" and op.assigned_machine is not None:
                    pending_count_by_machine[op.assigned_machine] = (
                        pending_count_by_machine.get(op.assigned_machine, 0) + 1
                    )

        # ---- machine 列表 (字段升级: current_op 改对象 + status/queue_length) ----
        machines_out = []
        for m in pogema.machines:
            metadata = self._machine_metadata.get(m.id, {})
            op = m.current_op
            if op is not None:
                # 找到 op 在 job.ops 中的索引
                job = jobs_by_id.get(op.job_id)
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
                    "nominal_proc_time": getattr(op, "nominal_proc_time", None),
                    "sampled_proc_time": getattr(op, "sampled_proc_time", None),
                    "processing_time_distribution": getattr(op, "processing_time_distribution", None),
                    "accumulated_process_time": getattr(op, "accumulated_process_time", 0.0),
                    "preemption_count": getattr(op, "preemption_count", 0),
                }
                status = "WORKING"
            else:
                current_op_dict = None
                # IDLE = 无 op 且无 transfer 阻塞; BLOCKED 暂用 IDLE 近似
                status = "RESERVED" if getattr(m, "urgent_reservations", set()) else "IDLE"

            raw_status = getattr(m, "status", "OK")
            if raw_status == "DOWN":
                status = "BROKEN"

            machines_out.append({
                "id": m.id,
                "runtime_id": m.id,
                "config_key": metadata.get("config_key"),
                "config_id": metadata.get("config_id"),
                "display_name": metadata.get("display_name", f"M{m.id}"),
                "name": metadata.get("display_name", f"M{m.id}"),
                "location": list(m.location),
                "status": status,
                "raw_status": raw_status,
                "repair_remaining": int(getattr(m, "repair_remaining", 0) or 0),
                "down_reason": getattr(m, "down_reason", None),
                "current_op": current_op_dict,
                "queue_length": pending_count_by_machine.get(m.id, 0),
                "suspended_count": len(getattr(m, "suspended_ops", [])),
                "urgent_reservation_count": len(getattr(m, "urgent_reservations", set())),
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
                    "nominal_proc_time": getattr(op, "nominal_proc_time", None),
                    "sampled_proc_time": getattr(op, "sampled_proc_time", None),
                    "processing_time_distribution": getattr(op, "processing_time_distribution", None),
                    "assigned_machine": op.assigned_machine,
                    "arrive_machine_at": op.arrive_machine_at,
                    "start_process_at": op.start_process_at,
                    "finish_process_at": op.finish_process_at,
                    "wait_for_machine_time": op.wait_for_machine_time,
                    "priority": getattr(op, "priority", 0),
                    "request_id": getattr(op, "request_id", None),
                    "remaining_proc_time": getattr(op, "remaining_proc_time", None),
                    "accumulated_process_time": getattr(op, "accumulated_process_time", 0.0),
                    "preemption_count": getattr(op, "preemption_count", 0),
                })
            jobs_out.append({
                "job_id": job.job_id,
                "release": job.release,
                "due": job.due,
                "is_completed": job.is_completed,
                "completion_time": job.completion_time,
                "name": getattr(job, "name", None),
                "priority": getattr(job, "priority", 0),
                "request_id": getattr(job, "request_id", None),
                "progress": {"done": done_count, "total": len(job.ops)},
                "ops": ops_out,
            })

        exception_injector = getattr(self.env, "exception_injector", None)
        active_obstacles = getattr(exception_injector, "_active_obstacles", {}) or {}
        event_metrics = getattr(pogema, "event_metrics", {}) or {}
        last_events = getattr(pogema, "last_events", []) or []

        return {
            "timestamp": f"T+{self.step}s",
            "env_timeline": pogema.env_timeline,
            "grid_state": {
                "positions_xy": [self._to_public_xy(agv.pos) for agv in agv_list],
                "is_active": [agv.current_task is not None for agv in agv_list],
                "agv_status": list(getattr(pogema, "agv_status", [])),
                "agv_repair_remaining": list(getattr(pogema, "agv_repair_remaining", [])),
            },
            "event_epoch": int(getattr(pogema, "event_epoch", 0)),
            "map_epoch": int(getattr(pogema, "map_epoch", 0)),
            "machine_epoch": int(getattr(pogema, "machine_epoch", 0)),
            "agv_epoch": int(getattr(pogema, "agv_epoch", 0)),
            "job_epoch": int(getattr(pogema, "job_epoch", 0)),
            "event_metrics": dict(event_metrics),
            "events": [self._public_exception_event(event) for event in last_events],
            "blocked_cells": [self._to_public_xy(cell) for cell in active_obstacles.keys()],
            "machines": machines_out,
            "jobs": jobs_out,
            "active_transfers": [
                {
                    "task_id": t.task_id,
                    "job_id": t.job_id,
                    "op_id": t.op_id,
                    "source": list(t.source),
                    "destination": list(t.destination) if t.destination else None,
                    "priority": getattr(t, "priority", 0),
                    "request_id": getattr(t, "request_id", None),
                }
                for t in pogema.active_transfers
            ],
            "insertion_requests": [
                {key: deepcopy(value) for key, value in record.items() if not key.startswith("_")}
                for record in self._insertion_requests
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

    def _run_loop(self, generation: int):
        try:
            while not self._stop_event.is_set():
                self._pause_event.wait()
                if self._stop_event.is_set() or generation != self._run_generation:
                    break

                # ---- 诊断: decide 耗时 + 之前 AGV 状态 ----
                self._dump_agv_state("pre-decide")
                t0 = time.time()
                print(f"[sim_server] step={self.step} 开始 decide...", flush=True)
                with self._env_lock:
                    self._drain_insert_queue()
                actions = self.coordinator.decide(self.obs)
                if self._stop_event.is_set() or generation != self._run_generation:
                    break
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
                with self._env_lock:
                    if self._stop_event.is_set() or generation != self._run_generation:
                        break
                    self.obs, rewards, terminations, truncations, infos = self.env.step(actions)
                    if self._stop_event.is_set() or generation != self._run_generation:
                        break
                    t_step = time.time() - t1
                    self.step += 1
                    print(f"[sim_server] step={self.step} env.step 完成 ({t_step:.2f}s)", flush=True)

                    frame = self._build_frame()
                    self._latest_frame = frame
                print(f"[sim_server] step={self.step} frame 已生成, "
                      f"AGV数={len(frame['grid_state']['positions_xy'])}, "
                      f"机器数={len(frame['machines'])}, "
                      f"transfers={len(frame['active_transfers'])}", flush=True)

                # 异常事件（ExceptionInjector 主动扰动）与状态跃迁事件（DiffEmitter）共用前端 event stream。
                self._emit_exception_events(infos.get("events", []), step=self.step)

                # 派生业务事件（Rule 注册表 + 信封归一化）
                self._diff.diff(frame, step=self.step)

                state_event = ("state", {"status": "running", "frame": frame})
                metrics_payload = dict(infos.get("metrics", {}) or {})
                event_metrics_payload = dict(infos.get("event_metrics", {}) or {})
                metrics_payload.update(event_metrics_payload)
                metrics_payload.update(self._insertion_metrics)
                metrics_data = {
                    "status": "running",
                    "step": self.step,
                    "metrics": metrics_payload,
                    "event_metrics": event_metrics_payload,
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

                hit_step_limit = self.max_steps is not None and self.step >= self.max_steps
                if terminations.get("job_done") or hit_step_limit:
                    # lifecycle 事件：job_done → episode_completed；步数上限 → episode_truncated
                    if terminations.get("job_done"):
                        self._termination_reason = "job_done"
                        self._diff.emit_lifecycle("episode_completed", step=self.step)
                    else:
                        self._termination_reason = "step_limit"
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
                self._stop_event.wait(self.step_interval_seconds)
        except Exception as e:
            # _run_loop 线程异常退出（如 coordinator.decide 连不上 fjsp/mapf）。
            # 必须重置 running flag，否则后续 play() 会走 if self.running: return
            # 直接返回，仿真永远无法重启。
            import traceback
            failure_traceback = traceback.format_exc()
            print(f"[sim_server] _run_loop 异常崩溃:\n{failure_traceback}")
            self._episode_status = "error"
            self._termination_reason = "runtime_error"
            self._last_error = {
                "type": type(e).__name__,
                "message": str(e),
                "step": int(self.step),
                "traceback": failure_traceback,
            }
            err_event = ("state", {"status": "error", "error": str(e), "frame": self._latest_frame})
            with self._subs_lock:
                self._broadcast(self._state_subs, err_event)
        finally:
            if generation == self._run_generation:
                self.running = False
                self._thread = None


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


@app.post("/sim/exception/inject")
async def inject_exception(body: dict):
    return manager.inject_exception(body)


@app.post("/sim/exception/clear")
async def clear_exceptions(body: dict | None = None):
    return manager.clear_exceptions(body or {})


@app.post("/sim/insert_jobs")
async def insert_jobs(body: dict):
    return manager.enqueue_insert_jobs(body)


@app.get("/sim/state")
async def get_state():
    return {
        "step": manager.step,
        "running": manager.running,
        "paused": manager.paused,
        "episode_status": manager._episode_status,
        "termination_reason": manager._termination_reason,
        "max_steps": manager.max_steps,
        "step_interval_seconds": manager.step_interval_seconds,
        "job_solver": manager._job_solver_name,
        "fjsp_algorithm": manager._fjsp_algorithm,
        "route_solver": manager._route_solver_name,
        "mapf_algorithm": manager._mapf_algorithm,
        "assigner": manager._assigner_name,
        "supports_job_insertion": manager._supports_job_insertion,
        "last_error": deepcopy(manager._last_error),
    }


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
