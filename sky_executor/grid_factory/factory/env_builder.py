"""Dependency-free environment construction from factory config.

Extracted from sim_server.py so batch/search tooling can build
GridFactoryEnv without the FastAPI service stack. sim_server re-exports
everything below for backward compatibility.
"""

from __future__ import annotations

from copy import deepcopy

from pogema import GridConfig

from sky_executor.grid_factory.factory.Utils.structure import (
    JobConfig,
    MachineConfig,
)
from sky_executor.grid_factory.factory.grid_factory_env import GridFactoryEnv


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
    # config.jobs.job_list 是 job 级元数据的唯一权威源；
    # 到运行时 Job/Operation 的传播在 generate_jobs 中完成。
    custom_job_metadata = []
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
        meta = {}
        if job.get("arrival_time") is not None:
            meta["release"] = job["arrival_time"]
        if job.get("due_time") is not None:
            meta["due"] = job["due_time"]
        if job.get("priority") is not None:
            meta["priority"] = job["priority"]
        if job.get("name") is not None:
            meta["name"] = job["name"]
        custom_job_metadata.append(meta)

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
        custom_job_metadata=custom_job_metadata,
    )

    # ---- 设置机器位置为 possible_targets ----
    grid_cfg.possible_targets_xy = machine_positions

    exception_config = normalize_exception_config_for_env(
        config.get("exception_config"),
        grid_cfg.obs_radius or 0,
    )

    env = GridFactoryEnv(
        grid_config=grid_cfg,
        machine_config=machine_cfg,
        job_config=job_cfg,
        random_target=False,
        exception_config=exception_config,
        processing_time_config=config.get("processing_time_config"),
    )
    _validate_job_metadata_propagation(env, custom_job_metadata)
    return env


def _validate_job_metadata_propagation(env, custom_job_metadata) -> None:
    """fail-loud：config 声明的元数据必须逐字段出现在运行时 Job/Operation 上。

    缺失键（config 未声明）允许保持运行时默认值；
    声明了但运行时不一致视为源契约破坏，直接拒绝。
    """
    runtime_jobs = env.init_jobs
    if len(runtime_jobs) != len(custom_job_metadata):
        raise ValueError(
            "Job metadata propagation broken: runtime job count "
            f"{len(runtime_jobs)} != config job count "
            f"{len(custom_job_metadata)}."
        )
    for job_idx, (job, meta) in enumerate(
        zip(runtime_jobs, custom_job_metadata)
    ):
        checks = (
            ("release", meta.get("release"), job.release),
            ("due", meta.get("due"), job.due),
            ("priority", meta.get("priority"), job.priority),
            ("name", meta.get("name"), job.name),
        )
        for field, declared, actual in checks:
            if declared is None:
                continue
            if field == "priority":
                mismatch = int(actual) != int(declared)
            elif field in ("release", "due"):
                mismatch = float(actual) != float(declared)
            else:
                mismatch = str(actual) != str(declared)
            if mismatch:
                raise ValueError(
                    "Job metadata propagation broken at "
                    f"jobs.job_list[{job_idx}].{field}: "
                    f"config declares {declared!r}, runtime has {actual!r}."
                )
        for op in job.ops:
            op_checks = (
                ("release", meta.get("release"), op.release),
                ("due", meta.get("due"), op.due),
                ("priority", meta.get("priority"), op.priority),
            )
            for field, declared, actual in op_checks:
                if declared is None:
                    continue
                if field == "priority":
                    mismatch = int(actual) != int(declared)
                else:
                    mismatch = float(actual) != float(declared)
                if mismatch:
                    raise ValueError(
                        "Operation metadata propagation broken at "
                        f"jobs.job_list[{job_idx}].ops[{op.op_id}].{field}: "
                        f"config declares {declared!r}, runtime has {actual!r}."
                    )
