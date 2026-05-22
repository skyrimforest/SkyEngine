"""
SkyEngine 仿真控制服务 (sim_server.py)
=========================================

运行在引擎容器内部的 FastAPI 服务。
提供在线仿真控制接口: create / play / pause / reset / stop / SSE stream。

设计原则:
  1. 不依赖 run.py（run.py 是实验脚本，环境变量驱动，跑完退出）
  2. 直接 import sky_executor 底层组件，自己组装
  3. 所有参数通过 HTTP POST JSON 传入，不读环境变量

启动: uv run python -u sim_server.py
端口: 8080
"""

import json
import os
import threading
import asyncio
from pathlib import Path

import yaml
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pogema import GridConfig

from sky_executor.grid_factory.factory.Utils.structure import MachineConfig, JobConfig
from sky_executor.grid_factory.factory.grid_factory_env import GridFactoryEnv
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator

app = FastAPI()

DATA_DIR = os.getenv("DATA_DIR", "/dataset")


# ==================== 实例解析 ====================

def parse_fjsp_instance(path: str) -> dict:
    with open(path, "r") as f:
        data = json.load(f)
    jobs = []
    for job in data["jobs"]:
        job_tasks = []
        for op in job:
            alternatives = [(alt["processing"], alt["machine"]) for alt in op]
            job_tasks.append(alternatives)
        jobs.append(job_tasks)
    return {"jobs": jobs, "machine_number": data["machines"]}


def parse_mapf_instance(path: str, instance_name: str | None = None) -> dict:
    with open(path, "r") as f:
        maps = yaml.safe_load(f)
    if instance_name and instance_name in maps:
        return {"map": maps[instance_name]}
    first_key = next(iter(maps))
    return {"map": maps[first_key]}


def create_env(config: dict) -> GridFactoryEnv:
    """从 HTTP 请求参数创建 GridFactoryEnv，所有参数显式传入"""
    fjsp_dir = Path(DATA_DIR) / "fjsp"
    mapf_dir = Path(DATA_DIR) / "mapf"

    # FJSP
    fjsp_file = config.get("fjsp_instance", "J10P5M6.json")
    fjsp_path = fjsp_dir / fjsp_file
    fjsp_cfg = parse_fjsp_instance(str(fjsp_path))

    # MAPF
    mapf_raw = config.get("mapf_instance", "")
    if mapf_raw and "@" in mapf_raw:
        mapf_name, mapf_file = mapf_raw.split("@", 1)
    else:
        mapf_name = None
        mapf_file = mapf_raw or None

    if mapf_file:
        mapf_path = mapf_dir / mapf_file
    else:
        candidates = [p for p in mapf_dir.iterdir() if p.is_file() and not p.name.startswith(".")]
        mapf_path = candidates[0]

    mapf_cfg = parse_mapf_instance(str(mapf_path), mapf_name)

    # 组装
    jobs = fjsp_cfg["jobs"]
    machine_num = fjsp_cfg["machine_number"]
    grid_map = mapf_cfg["map"]

    custom_jobs = []
    for job in jobs:
        job_ops = []
        for alternatives in job:
            machine_options = [(mid, pt) for pt, mid in alternatives]
            job_ops.append((machine_options, 0))
        custom_jobs.append(job_ops)

    job_cfg = JobConfig(
        num_jobs=len(jobs),
        total_machines=machine_num,
        seed=config.get("seed", 42),
        strategy="custom_time",
        custom_jobs=custom_jobs,
    )
    machine_cfg = MachineConfig(
        num_machines=machine_num,
        strategy="random",
        seed=config.get("seed", 42),
    )
    grid_cfg = GridConfig(
        map=grid_map,
        num_agents=config.get("num_agv", 4),
        seed=config.get("seed", 42),
        max_episode_steps=config.get("max_steps", 256),
        obs_radius=config.get("obs_radius", 5),
        on_target="restart",
        observation_type=config.get("obs_type", "default"),
        agents_xy=None,
        targets_xy=None,
    )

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
        self.env = create_env(config)
        self.obs, info = self.env.reset()

        route_solver_kwargs = None
        if config.get("solver_route") == "http":
            route_solver_kwargs = {"pogema_env": self.env.pogema_env}

        self.coordinator = Coordinator(
            job_solver=config.get("solver_job", "greedy"),
            route_solver=config.get("solver_route", "astar"),
            assigner=config.get("solver_assign", "random"),
            route_solver_kwargs=route_solver_kwargs,
        )
        self.max_steps = config.get("max_steps", 1000)
        self.step = 0

        # 设置 HTTP 求解器地址 (如果算法容器已启动)
        mapf_url = config.get("mapf_service_url", "")
        fjsp_url = config.get("fjsp_service_url", "")
        if mapf_url:
            os.environ["MAPF_SERVICE_URL"] = mapf_url
        if fjsp_url:
            os.environ["FJSP_SERVICE_URL"] = fjsp_url

        print(f"[sim_server] 环境创建完成")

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
