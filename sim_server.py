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

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pogema import GridConfig

from sky_executor.grid_factory.factory.Utils.structure import MachineConfig, JobConfig
from sky_executor.grid_factory.factory.grid_factory_env import GridFactoryEnv
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator

app = FastAPI()


# ==================== 配置解析（和 use_io.py 同款） ====================

def create_env_from_config(config: dict) -> GridFactoryEnv:
    """
    从 JSON 配置创建 GridFactoryEnv
    解析逻辑和 joint_sim/io/use_io.py 完全一致
    """
    topology = config.get("topology", {})
    agvs = config.get("agvs", [])

    # ---- GridConfig ----
    grid_width = topology.get("gridWidth", 20)
    grid_height = topology.get("gridHeight", 20)
    grid_size = max(grid_width, grid_height)
    num_agents = len(agvs)
    agents_start_xy = [tuple(agv["initialLocation"]) for agv in agvs]

    grid_cfg = GridConfig(
        size=grid_size,
        num_agents=num_agents,
        density=0.0,
        seed=42,
        max_episode_steps=256,
        obs_radius=5,
        on_target="restart",
        agents_xy=agents_start_xy if agents_start_xy else None,
        targets_xy=agents_start_xy if agents_start_xy else None,
    )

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
    for job in job_list:
        job_ops = []
        for op in job.get("operations", []):
            machine_id = op.get("machine_id", 0)
            duration = op.get("duration", 1)
            machine_options = [machine_id] if isinstance(machine_id, int) else machine_id
            job_ops.append((machine_options, duration))
        custom_jobs.append(job_ops)

    job_cfg = JobConfig(
        num_jobs=len(job_list),
        min_ops_per_job=min((len(j) for j in custom_jobs), default=1),
        max_ops_per_job=max((len(j) for j in custom_jobs), default=1),
        min_proc_time=1,
        max_proc_time=1,
        machine_choices=1,
        total_machines=len(machines),
        seed=42,
        strategy="custom",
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

        self._loop = asyncio.new_event_loop()
        self._state_queue: asyncio.Queue = asyncio.Queue()
        self._metrics_queue: asyncio.Queue = asyncio.Queue()

    def create(self, config: dict):
        print(f"[sim_server] 创建环境: {config}")

        factory_config = config.get("config", {})
        fjsp_algo = config.get("fjsp_algorithm", "pso")
        mapf_algo = config.get("mapf_algorithm", "astar")
        assigner = config.get("solver_assign", "nearest")

        # 用 use_io.py 同款逻辑解析配置 → 创建环境
        self.env = create_env_from_config(factory_config)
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
        print("[sim_server] 环境已重置")

    def stop(self):
        self._stop_internal()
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

    def _run_loop(self):
        while not self._stop_event.is_set():
            self._pause_event.wait()
            if self._stop_event.is_set():
                break

            actions = self.coordinator.decide(self.obs)
            self.obs, rewards, terminations, truncations, infos = self.env.step(actions)
            self.step += 1

            frame = self._build_frame()
            state_event = ("state", {"status": "running", "frame": frame})
            metrics_event = ("metrics", {
                "status": "running",
                "step": self.step,
                "reward": rewards,
            })

            asyncio.run_coroutine_threadsafe(
                self._state_queue.put(state_event), self._loop
            )
            asyncio.run_coroutine_threadsafe(
                self._metrics_queue.put(metrics_event), self._loop
            )

            if terminations.get("job_done") or self.step >= self.max_steps:
                done_event = ("state", {"status": "stopped", "frame": frame})
                asyncio.run_coroutine_threadsafe(
                    self._state_queue.put(done_event), self._loop
                )
                self.running = False
                break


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
    async def generate():
        while True:
            event = await manager._state_queue.get()
            event_type, data = event
            yield f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
            if data.get("status") == "stopped":
                break

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/stream/metrics")
async def stream_metrics():
    async def generate():
        while True:
            event = await manager._metrics_queue.get()
            event_type, data = event
            yield f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
