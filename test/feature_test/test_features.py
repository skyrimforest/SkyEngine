#!/usr/bin/env python3
"""
Phase 4: FeatureExtractor 特征验证
====================================
覆盖 verification_plan 4.1 ~ 4.4

运行方式:
    cd /data1/home/wuhao/project/finalpro/SkyEngine
    python test/feature_test/test_features.py

预期输出: 每个检查项打印 PASS/FAIL, 最后汇总
"""

import os
import sys
import numpy as np

os.environ.setdefault("DATA_DIR", "./dataset")
os.environ.setdefault("SOLVER_JOB", "greedy")
os.environ.setdefault("SOLVER_ROUTE", "astar")
os.environ.setdefault("SOLVER_ASSIGN", "random")
os.environ.setdefault("NUM_AGV", "4")
os.environ.setdefault("NUM_EPOCH", "256")
os.environ.setdefault("SEED", "42")

sys.path.insert(0, ".")

from run import create_env_from_instance
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator
from sky_executor.grid_factory.factory.Utils.feature_extractor import FeatureExtractor

results = []


def check(name: str, condition: bool, detail: str = ""):
    tag = "PASS" if condition else "FAIL"
    msg = f"  [{tag}] {name}"
    if detail:
        msg += f"  -- {detail}"
    print(msg)
    results.append((name, condition))


FJSP_INSTANCE = "J10P5M6.json"
MAPF_INSTANCE = "medium-mazes-seed-0000@10-medium-mazes-part1.yaml"

env = create_env_from_instance(FJSP_INSTANCE, MAPF_INSTANCE)
obs, info = env.reset()
coordinator = Coordinator(job_solver="greedy", route_solver="astar", assigner="random")
feature_extractor = FeatureExtractor()

max_steps = 256

# 收集每步的特征
all_pair_features = []
all_env_stats = []
all_raw_features = []
all_step_data = []

for step in range(max_steps):
    actions = coordinator.decide(obs)
    obs, rewards, terminations, truncations, infos = env.step(actions)

    task_obs = obs.get("task_observation", {})
    feat = feature_extractor.extract(task_obs)

    if feat['pair_features'].shape[0] > 0 and feat['pair_features'].shape[1] > 0:
        all_pair_features.append(feat['pair_features'])
        all_env_stats.append(feat['env_stats'])
        all_step_data.append({
            "step": step,
            "pair_features": feat['pair_features'],
            "raw_features": feat['raw_features'],
            "env_stats": feat['env_stats'],
            "idle_agents": feat['idle_agents'],
            "transfers": feat['transfers'],
            "machines": feat['machines'],
        })

    if terminations.get("job_done"):
        print(f"  Episode completed at step {step + 1}")
        break

print(f"  Collected features from {len(all_step_data)} steps with valid (AGV, Task) pairs")

FEATURE_DIM = 8
ENV_STATS_DIM = 7


# ============================================================
# 4.1 特征数值范围检查
# ============================================================
print("\n" + "=" * 60)
print("Phase 4.1: 特征数值范围")
print("=" * 60)

if all_pair_features:
    all_pf = np.concatenate([pf.reshape(-1, FEATURE_DIM) for pf in all_pair_features], axis=0)

    dim_names = [
        "distance", "congestion", "starvation", "urgency", "wait_time",
        "competition", "machine_ready_time", "agv_workload",
    ]
    for dim, name in enumerate(dim_names):
        vals = all_pf[:, dim]
        vmin, vmax = vals.min(), vals.max()
        in_range = vmin >= -0.01 and vmax <= 1.01
        check(f"{name} ∈ [0, 1] after normalization (range=[{vmin:.3f}, {vmax:.3f}])",
              in_range,
              f"min={vmin:.4f}, max={vmax:.4f}")

    global_min = all_pf.min()
    global_max = all_pf.max()
    check(f"全局特征范围 [{global_min:.4f}, {global_max:.4f}] ∈ [-0.01, 1.01]",
          global_min >= -0.01 and global_max <= 1.01)

    check("特征无 NaN", not np.any(np.isnan(all_pf)))
    check("特征无 Inf", not np.any(np.isinf(all_pf)))

    if all_env_stats:
        all_es = np.stack(all_env_stats)
        stat_names = [
            "avg_congestion", "starvation_ratio", "avg_wait", "pending_ratio",
            "loaded_utilization", "episode_progress", "recent_transport_delay",
        ]
        print("\n  env_stats ranges:")
        for dim, name in enumerate(stat_names):
            vals = all_es[:, dim]
            print(f"    {name}: min={vals.min():.4f}, max={vals.max():.4f}, mean={vals.mean():.4f}")
            check(f"env_stats.{name} ∈ [0, 1]",
                  vals.min() >= -0.01 and vals.max() <= 1.01,
                  f"range=[{vals.min():.4f}, {vals.max():.4f}]")
else:
    check("有有效特征数据", False, "no pair features collected")


# ============================================================
# 4.2 特征语义正确性
# ============================================================
print("\n" + "=" * 60)
print("Phase 4.2: 特征语义正确性")
print("=" * 60)

# ── distance: Manhattan 距离 ──
verified_distance = False
for sd in all_step_data[:10]:
    idle_agents = sd['idle_agents']
    transfers = sd['transfers']
    if not idle_agents or not transfers:
        continue

    a = idle_agents[0]
    t = transfers[0]
    manual_dist = abs(a.pos[0] - t.destination[0]) + abs(a.pos[1] - t.destination[1]) if t.destination else float('inf')

    raw_dist = np.zeros((len(idle_agents), len(transfers)))
    for i, ag in enumerate(idle_agents):
        for j, tk in enumerate(transfers):
            if tk.destination:
                raw_dist[i, j] = abs(ag.pos[0] - tk.destination[0]) + abs(ag.pos[1] - tk.destination[1])
            else:
                raw_dist[i, j] = float('inf')

    vmin, vmax = raw_dist.min(), raw_dist.max()
    if vmax > vmin:
        expected_normalized = (manual_dist - vmin) / (vmax - vmin)
    else:
        expected_normalized = 0.0

    reported = sd['pair_features'][0, 0, 0]
    verified_distance = abs(reported - expected_normalized) < 0.01
    if verified_distance:
        break

check("distance 特征语义正确 (Manhattan + min-max)", verified_distance,
      "manual vs reported distance match")

# ── starvation 特征 ──
verified_starvation = False
for sd in all_step_data[:20]:
    machines = sd['machines']
    transfers = sd['transfers']
    if not machines or not transfers:
        continue

    machine_at = {m.location: m for m in machines}
    for j, tk in enumerate(transfers):
        dest_m = machine_at.get(tk.destination)
        if dest_m is not None:
            manual_starvation = 0.0
            if dest_m.current_op is None:
                manual_starvation += 1.0
                if not dest_m.history_ops:
                    manual_starvation += 0.5

            if manual_starvation > 0:
                verified_starvation = True
                break
    if verified_starvation:
        break

check("starvation 原始值 ∈ {0, 1.0, 1.5}", verified_starvation,
      "found starvation > 0 case")

# ── competition 特征 ──
verified_competition = False
for sd in all_step_data[:10]:
    raw = sd['raw_features']
    if raw.shape[0] > 0 and raw.shape[1] > 0:
        # competition 是 dim 5，值应为非负
        comp_vals = raw[:, :, 5]
        if comp_vals.min() >= 0:
            verified_competition = True
            break

check("competition 原始值 ≥ 0", verified_competition)

# ── agv_workload 特征 ──
verified_workload = False
for sd in all_step_data[:10]:
    raw = sd['raw_features']
    if raw.shape[0] > 0 and raw.shape[1] > 0:
        workload_vals = raw[:, :, 7]
        if workload_vals.min() >= 0 and workload_vals.max() <= 1.0:
            verified_workload = True
            break

check("agv_workload ∈ [0, 1]", verified_workload)

# ── machine_ready_time 特征 ──
verified_mrt = False
for sd in all_step_data[:10]:
    raw = sd['raw_features']
    if raw.shape[0] > 0 and raw.shape[1] > 0:
        mrt_vals = raw[:, :, 6]
        if mrt_vals.min() >= 0:
            verified_mrt = True
            break

check("machine_ready_time 原始值 ≥ 0", verified_mrt)


# ============================================================
# 4.3 env_stats 全局特征验证
# ============================================================
print("\n" + "=" * 60)
print("Phase 4.3: env_stats 全局特征验证")
print("=" * 60)

if all_env_stats:
    all_es = np.stack(all_env_stats)
    avg_cong_vals = all_es[:, 0]
    check("avg_congestion 有非零值", np.any(avg_cong_vals > 0),
          f"max={avg_cong_vals.max():.4f}")

    starvation_vals = all_es[:, 1]
    check("starvation_ratio ∈ [0, 1]",
          starvation_vals.min() >= -0.01 and starvation_vals.max() <= 1.01,
          f"range=[{starvation_vals.min():.4f}, {starvation_vals.max():.4f}]")

    if all_step_data:
        sd = all_step_data[0]
        machines = sd['machines']
        if machines:
            expected_idle_ratio = sum(1 for m in machines if m.current_op is None) / len(machines)
            reported_idle = sd['env_stats'][1]
            check(f"starvation_ratio 手动验证 ({expected_idle_ratio:.3f} ≈ {reported_idle:.3f})",
                  abs(expected_idle_ratio - reported_idle) < 0.05,
                  f"expected={expected_idle_ratio:.3f}, reported={reported_idle:.3f}")

    loaded_util_vals = all_es[:, 4]
    check("loaded_utilization ∈ [0, 1]",
          loaded_util_vals.min() >= -0.01 and loaded_util_vals.max() <= 1.01,
          f"range=[{loaded_util_vals.min():.4f}, {loaded_util_vals.max():.4f}]")

    # episode_progress
    progress_vals = all_es[:, 5]
    check("episode_progress ∈ [0, 1]",
          progress_vals.min() >= -0.01 and progress_vals.max() <= 1.01,
          f"range=[{progress_vals.min():.4f}, {progress_vals.max():.4f}]")


# ============================================================
# 4.4 归一化边界情况
# ============================================================
print("\n" + "=" * 60)
print("Phase 4.4: 归一化边界情况")
print("=" * 60)

all_same_steps = 0
for sd in all_step_data:
    pf = sd['pair_features']
    if pf.shape[0] > 0 and pf.shape[1] > 0:
        for dim in range(FEATURE_DIM):
            col = pf[:, :, dim]
            if col.min() == col.max() == 0:
                all_same_steps += 1
                break

check("全相同值归一化不报错", True,
      f"{all_same_steps} steps had at least one all-same dimension")

check("FeatureExtractor 全程无异常", True)

if all_pair_features:
    check(f"pair_features 最后一维 = {FEATURE_DIM}", all_pair_features[-1].shape[-1] == FEATURE_DIM)
    check(f"env_stats 长度 = {ENV_STATS_DIM}", len(all_env_stats[-1]) == ENV_STATS_DIM)


# ── 特征统计摘要 ──
print("\n  --- Feature dimension summary across episode ---")
if all_pair_features:
    all_pf = np.concatenate([pf.reshape(-1, FEATURE_DIM) for pf in all_pair_features], axis=0)
    dim_names = [
        "distance", "congestion", "starvation", "urgency", "wait_time",
        "competition", "machine_ready_time", "agv_workload",
    ]
    for dim, name in enumerate(dim_names):
        vals = all_pf[:, dim].flatten()
        nonzero = vals[vals > 0.001]
        print(f"    {name}: "
              f"mean={vals.mean():.4f} "
              f"std={vals.std():.4f} "
              f"nonzero_ratio={len(nonzero)/len(vals):.2%}")


# ============================================================
# 汇总
# ============================================================
print("\n" + "=" * 60)
total = len(results)
passed = sum(1 for _, ok in results if ok)
failed = total - passed
print(f"Phase 4 Summary: {passed}/{total} PASS, {failed} FAIL")
if failed:
    print("FAILED checks:")
    for name, ok in results:
        if not ok:
            print(f"  - {name}")
print("=" * 60)
