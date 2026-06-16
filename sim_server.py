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
import threading
import asyncio
import queue as thread_queue

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pogema import GridConfig

from sky_executor.grid_factory.factory.Utils.structure import MachineConfig, JobConfig
from sky_executor.grid_factory.factory.grid_factory_env import GridFactoryEnv
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator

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

        # events diff 基线（_diff_and_emit 用）
        self._prev_frame: dict | None = None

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
                # 开场事件（晚连接者也能看到）
                q.put_nowait(("event", {
                    "timestamp": f"T+{self.step}s",
                    "type": "sim_started",
                    "message": f"仿真已启动 (step={self.step})",
                    "level": "info",
                }))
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

    def _emit_event(self, etype: str, message: str, level: str = "info"):
        """构造一条业务事件并广播给 events 订阅者。"""
        if not self._events_subs:
            return
        event = ("event", {
            "timestamp": f"T+{self.step}s",
            "type": etype,
            "message": message,
            "level": level,
        })
        self._broadcast(self._events_subs, event)

    def _diff_and_emit(self, frame: dict):
        """
        对比 _prev_frame 与当前 frame，派生业务事件并广播。
        - machine.current_op: None → (job,op) 触发 machine_start_op
                              (job,op) → None 触发 machine_idle
        - active_transfers: 新 task_id 触发 transfer_started
                            消失 task_id 触发 transfer_completed
        首次调用 (_prev_frame is None) 不触发任何事件，只建立基线。
        """
        prev = self._prev_frame
        ts = frame.get("timestamp", f"T+{self.step}s")

        if prev is None:
            self._prev_frame = frame
            return

        # ---- machines ----
        prev_ops = {m["id"]: m.get("current_op") for m in prev.get("machines", [])}
        for m in frame.get("machines", []):
            mid = m["id"]
            cur = m.get("current_op")
            old = prev_ops.get(mid)
            if old is None and cur is not None:
                job_id, op_id = cur
                self._emit_event(
                    "machine_start_op",
                    f"M{mid} 开始 Job{job_id}-Op{op_id}",
                    level="info",
                )
            elif old is not None and cur is None:
                self._emit_event(
                    "machine_idle",
                    f"M{mid} 完成加工，进入空闲",
                    level="success",
                )
            elif old is not None and cur is not None and old != cur:
                old_job, old_op = old
                new_job, new_op = cur
                self._emit_event(
                    "machine_start_op",
                    f"M{mid} 切换至 Job{new_job}-Op{new_op}",
                    level="info",
                )

        # ---- transfers ----
        prev_tasks = {t["task_id"] for t in prev.get("active_transfers", [])}
        cur_tasks = {t["task_id"]: t for t in frame.get("active_transfers", [])}
        for tid, t in cur_tasks.items():
            if tid not in prev_tasks:
                src = t.get("source")
                dst = t.get("destination")
                dst_str = f"→ {dst}" if dst else ""
                self._emit_event(
                    "transfer_started",
                    f"AGV 取货 Task{tid} (Job{t.get('job_id')}-Op{t.get('op_id')}) {src} {dst_str}",
                    level="info",
                )
        for tid in prev_tasks - set(cur_tasks):
            self._emit_event(
                "transfer_completed",
                f"AGV 完成 Task{tid}",
                level="success",
            )

        self._prev_frame = frame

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
        self._prev_frame = None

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
            self._prev_frame = None
        print("[sim_server] 环境已重置")

    def stop(self):
        self._stop_internal()
        self._episode_status = "stopped"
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
        return {
            "timestamp": f"T+{self.step}s",
            "grid_state": {
                "positions_xy": [list(agv.pos) for agv in agv_list],
                "is_active": [agv.current_task is not None for agv in agv_list],
            },
            "machines": [
                {
                    "id": m.id,
                    "location": list(m.location),
                    "current_op": (
                        (m.current_op.job_id, m.current_op.op_id)
                        if m.current_op else None
                    ),
                }
                for m in pogema.machines
            ],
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

    def _run_loop(self):
        import time
        try:
            while not self._stop_event.is_set():
                self._pause_event.wait()
                if self._stop_event.is_set():
                    break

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

                # 派生业务事件（对比 _prev_frame）
                self._diff_and_emit(frame)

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
