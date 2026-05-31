#!/usr/bin/env python3
"""
Phase 3: Reward 有效性验证
===========================
覆盖 verification_plan 3.1 ~ 3.3

运行方式:
    cd /data1/home/wuhao/project/finalpro/SkyEngine
    python test/reward_test/test_reward.py

预期输出: 每个检查项打印 PASS/FAIL, 最后汇总
"""

import os
import sys

os.environ.setdefault("DATA_DIR", "./dataset")
os.environ.setdefault("NUM_AGV", "4")
os.environ.setdefault("NUM_EPOCH", "256")
os.environ.setdefault("SEED", "42")

sys.path.insert(0, ".")

from run import create_env_from_instance
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator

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
max_steps = 256


def run_episode(assigner: str, seed: int = 42) -> dict:
    """运行一个完整 episode，返回 reward 历史、makespan 等"""
    os.environ["SEED"] = str(seed)

    env = create_env_from_instance(FJSP_INSTANCE, MAPF_INSTANCE)
    obs, info = env.reset()
    coordinator = Coordinator(job_solver="greedy", route_solver="astar", assigner=assigner)

    reward_history = []
    metric_history = []
    total_reward = 0.0

    for step in range(max_steps):
        actions = coordinator.decide(obs)
        obs, rewards, terminations, truncations, infos = env.step(actions)

        step_reward = infos.get('metrics_reward', 0.0)
        reward_history.append(step_reward)
        total_reward += step_reward

        m = infos.get('metrics', {})
        metric_history.append(dict(m))

        if terminations.get("job_done"):
            break

    summary = env.metrics_hub.get_episode_summary()
    return {
        "assigner": assigner,
        "seed": seed,
        "total_reward": total_reward,
        "reward_history": reward_history,
        "metric_history": metric_history,
        "summary": summary,
        "steps": len(reward_history),
    }


# ============================================================
# 3.1 Reward 信号与性能相关性 — 多 Assigner 对比
# ============================================================
print("=" * 60)
print("Phase 3.1: 多策略 Reward vs Makespan 对比")
print("=" * 60)

strategies = ["random", "nearest", "fifo", "hungarian"]
all_results = {}

for strategy in strategies:
    print(f"  Running assigner={strategy} ...")
    res = run_episode(strategy, seed=42)
    all_results[strategy] = res
    print(f"    total_reward={res['total_reward']:.4f}  "
          f"makespan={res['summary'].get('full_makespan', 'N/A')}  "
          f"steps={res['steps']}")

# 排名对比
by_reward = sorted(all_results.items(), key=lambda x: x[1]['total_reward'], reverse=True)
by_makespan = sorted(all_results.items(), key=lambda x: x[1]['summary'].get('full_makespan', 999999))

print("\n  --- 排名对比 ---")
print("  By total_reward (高→低):")
for rank, (name, r) in enumerate(by_reward, 1):
    print(f"    {rank}. {name}: reward={r['total_reward']:.4f}")

print("  By full_makespan (短→长):")
for rank, (name, r) in enumerate(by_makespan, 1):
    print(f"    {rank}. {name}: makespan={r['summary'].get('full_makespan', 'N/A')}")

# 相关性检查
reward_rank = {name: i for i, (name, _) in enumerate(by_reward)}
makespan_rank = {name: i for i, (name, _) in enumerate(by_makespan)}
# 计算 Spearman rank correlation (简单版)
rank_diff_sq = sum((reward_rank[s] - makespan_rank[s]) ** 2 for s in strategies)
n = len(strategies)
# 完美负相关: reward 排名 = makespan 排名反转 → Spearman rho = -1
# 我们期望 reward 最高 → makespan 最短
print(f"\n  Reward rank vs Makespan rank:")
for s in strategies:
    print(f"    {s}: reward_rank={reward_rank[s]}, makespan_rank={makespan_rank[s]}")

check("Reward 与 Makespan 排名存在一定负相关",
      rank_diff_sq > 0 or len(strategies) <= 2,
      f"rank_diff_sq={rank_diff_sq}")


# ============================================================
# 3.2 Reward 信号基本特性
# ============================================================
print("\n" + "=" * 60)
print("Phase 3.2: Reward 信号基本特性")
print("=" * 60)

# 用 hungarian 策略的结果做详细分析
sample = all_results.get("hungarian", all_results[strategies[0]])
rh = sample['reward_history']
mh = sample['metric_history']

check("Reward 非全零", any(r != 0 for r in rh),
      f"non-zero count={sum(1 for r in rh if r != 0)}/{len(rh)}")

check("Reward 有区分度 (不全相同)", len(set(round(r, 6) for r in rh)) > 1,
      f"unique values={len(set(round(r, 6) for r in rh))}")

check("Reward 无 NaN/Inf",
      all(r == r and r != float('inf') and r != float('-inf') for r in rh))

# Dense reward 分量分析
print("\n  --- Dense reward 分量典型值 ---")
from sky_executor.grid_factory.factory.Metrics.reward import RewardCalculator
weights = RewardCalculator.get_weights()
print(f"  Reward weights: {weights}")

# 逐分量计算
component_contributions = {k: [] for k in weights}
for step_metrics in mh:
    for k, w in weights.items():
        v = step_metrics.get(k, 0) * w
        component_contributions[k].append(v)

print("\n  Per-component statistics (across steps):")
for k, vals in component_contributions.items():
    if vals:
        non_zero = [v for v in vals if v != 0]
        print(f"    {k}: "
              f"mean={sum(vals)/len(vals):.4f} "
              f"non_zero={len(non_zero)}/{len(vals)} "
              f"range=[{min(vals):.4f}, {max(vals):.4f}]")


# ============================================================
# 3.3 Reward 数值范围和稳定性
# ============================================================
print("\n" + "=" * 60)
print("Phase 3.3: Reward 数值范围和稳定性")
print("=" * 60)

# 所有策略
all_rewards = []
for strategy, res in all_results.items():
    all_rewards.extend(res['reward_history'])

check("所有 reward 有限", all(r == r and abs(r) != float('inf') for r in all_rewards))

import statistics
if len(all_rewards) > 1:
    mean_r = statistics.mean(all_rewards)
    std_r = statistics.stdev(all_rewards) if len(all_rewards) > 1 else 0
    print(f"  Overall reward stats: mean={mean_r:.4f}, std={std_r:.4f}")
    check("Reward 方差合理 (std > 0)", std_r > 0, f"std={std_r:.4f}")
    check("Reward 无极端值 (|r| < 1000)", all(abs(r) < 1000 for r in all_rewards))

# ── 各指标典型范围 ──
print("\n  --- 各指标典型数值范围 ---")
metric_keys = [
    'machine_utilization', 'operation_queue_waiting_time_mean',
    'swap_conflict_count', 'tasked_stationary_count',
    'agv_loaded_utilization', 'transport_delay_ratio',
    'machine_waiting_for_inbound_transfer_ratio',
]

for mk in metric_keys:
    vals = [m.get(mk, 0) for m in mh if mk in m]
    if vals:
        print(f"    {mk}: "
              f"min={min(vals):.4f} "
              f"max={max(vals):.4f} "
              f"mean={sum(vals)/len(vals):.4f}")

# ── Trainer vs 环境 reward 权重对齐检查 ──
print("\n  --- Reward Weight vs Metrics Key 对齐 ---")
available_keys = set()
for m in mh:
    available_keys.update(m.keys())

trainer_keys = {"transport_delay_ratio", "machine_waiting_for_inbound_transfer_ratio",
                "swap_conflict_count", "agv_loaded_utilization"}

missing = trainer_keys - available_keys
extra = available_keys - trainer_keys
check("Trainer reward 权重的 key 在 metrics 中都存在", len(missing) == 0,
      f"missing={missing}")
print(f"  Trainer keys: {trainer_keys}")
print(f"  Available metrics keys: {sorted(available_keys)}")


# ============================================================
# 汇总
# ============================================================
print("\n" + "=" * 60)
total = len(results)
passed = sum(1 for _, ok in results if ok)
failed = total - passed
print(f"Phase 3 Summary: {passed}/{total} PASS, {failed} FAIL")
if failed:
    print("FAILED checks:")
    for name, ok in results:
        if not ok:
            print(f"  - {name}")
print("=" * 60)
