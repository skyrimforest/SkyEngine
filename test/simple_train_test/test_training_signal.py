#!/usr/bin/env python3
"""
Phase 5: 训练信号验证 — GRPO Key 对齐 & Rollout 状态隔离
=========================================================
覆盖 verification_plan 5.1 ~ 5.3

运行方式:
    cd /data1/home/wuhao/project/finalpro/SkyEngine
    python test/simple_train_test/test_training_signal.py

预期输出: 每个检查项打印 PASS/FAIL, 最后汇总
"""

import os
import sys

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


# ============================================================
# 5.1 Trainer Reward Weight Key 对齐
# ============================================================
print("=" * 60)
print("Phase 5.1: Trainer Reward Weight vs Metrics Key 对齐")
print("=" * 60)

# 运行一个 episode 获取所有 metrics keys
env = create_env_from_instance(FJSP_INSTANCE, MAPF_INSTANCE)
obs, info = env.reset()
coordinator = Coordinator(job_solver="greedy", route_solver="astar", assigner="random")

all_metrics_keys = set()
for step in range(256):
    actions = coordinator.decide(obs)
    obs, rewards, terminations, truncations, infos = env.step(actions)
    m = infos.get('metrics', {})
    all_metrics_keys.update(m.keys())
    if terminations.get("job_done"):
        break

# 检查 summary 中也有
summary = env.metrics_hub.get_episode_summary()
all_metrics_keys.update(summary.keys())

print(f"  Available metrics keys ({len(all_metrics_keys)}):")
for k in sorted(all_metrics_keys):
    print(f"    {k}")

# Trainer 使用的 reward weight keys
trainer_reward_weights = {
    "transport_delay_ratio": -1.0,
    "machine_waiting_for_inbound_transfer_ratio": -2.0,
    "swap_conflict_count": -0.5,
    "agv_loaded_utilization": 0.3,
}

missing_in_metrics = set(trainer_reward_weights.keys()) - all_metrics_keys
check("Trainer reward_weights 的所有 key 在 metrics 中存在",
      len(missing_in_metrics) == 0,
      f"missing={missing_in_metrics}")

# 环境 RewardCalculator 使用的 key
from sky_executor.grid_factory.factory.Metrics.reward import RewardCalculator
env_weights = RewardCalculator.get_weights()
missing_env = set(env_weights.keys()) - all_metrics_keys
check("环境 RewardCalculator 的所有 key 在 metrics 中存在",
      len(missing_env) == 0,
      f"missing={missing_env}")

# 对比两者的 key 差异
trainer_only = set(trainer_reward_weights.keys()) - set(env_weights.keys())
env_only = set(env_weights.keys()) - set(trainer_reward_weights.keys())
print(f"\n  Trainer-only keys: {trainer_only}")
print(f"  Env-only keys: {env_only}")
print(f"  Common keys: {set(trainer_reward_weights.keys()) & set(env_weights.keys())}")

check("Trainer 与环境使用部分相同 key",
      bool(set(trainer_reward_weights.keys()) & set(env_weights.keys())))


# ============================================================
# 5.2 GRPO Rollout 状态隔离验证
# ============================================================
print("\n" + "=" * 60)
print("Phase 5.2: Rollout 状态隔离验证")
print("=" * 60)

# 模拟 GRPO K 个 rollout 的状态隔离问题
# 核心问题：K 个 rollout 是否从相同的 env 状态开始？

K = 4
print(f"  Simulating K={K} rollouts from same state ...")

# 创建环境，走到第 10 步
env_test = create_env_from_instance(FJSP_INSTANCE, MAPF_INSTANCE)
obs_test, _ = env_test.reset()
coord_test = Coordinator(job_solver="greedy", route_solver="astar", assigner="random")

# 先走 10 步
for _ in range(10):
    actions = coord_test.decide(obs_test)
    obs_test, _, _, _, _ = env_test.step(actions)

# 保存当前状态
state_before = env_test.pogema_env.get_state()
timeline_before = state_before['env_timeline']
positions_before = [tuple(p) for p in state_before['grid_state']['positions_xy']]
print(f"  State before rollouts: timeline={timeline_before}")

# 检查 env 是否支持 get_state / set_state
has_state_api = hasattr(env_test.pogema_env, 'get_state') and hasattr(env_test.pogema_env, 'set_state')
check("环境支持 get_state / set_state", has_state_api)

# 模拟 K 个 rollout (不恢复状态)
timelines_after = []
for k in range(K):
    for _ in range(5):  # 每个 rollout 5 步
        actions = coord_test.decide(obs_test)
        obs_test, _, _, _, _ = env_test.step(actions)
    state_k = env_test.pogema_env.get_state()
    timelines_after.append(state_k['env_timeline'])
    print(f"    Rollout {k}: timeline after = {state_k['env_timeline']}")

# 如果没有状态恢复，timeline 应该是递增的
# 理想情况：每个 rollout 结束后 timeline 相同（都恢复了状态）
timelines_increasing = all(timelines_after[i] < timelines_after[i+1] for i in range(K-1))
check("Rollout timeline 递增 → 无状态恢复 (BUG)", timelines_increasing,
      f"timelines={timelines_after}")

if timelines_increasing:
    print("  [WARNING] 检测到 K 个 rollout timeline 递增!")
    print("  这意味着 GRPO 的 K 组对比是从不同环境状态开始的。")
    print("  修复方案: 每次 rollout 后调用 env.pogema_env.set_state(saved_state)")

# 现在测试有状态恢复的情况
print(f"\n  Testing with state restoration ...")
env_test2 = create_env_from_instance(FJSP_INSTANCE, MAPF_INSTANCE)
obs_test2, _ = env_test2.reset()
coord_test2 = Coordinator(job_solver="greedy", route_solver="astar", assigner="random")

for _ in range(10):
    actions = coord_test2.decide(obs_test2)
    obs_test2, _, _, _, _ = env_test2.step(actions)

# 保存状态
import copy
saved_state = copy.deepcopy(env_test2.pogema_env.get_state())
timeline_saved = saved_state['env_timeline']
print(f"  Saved state: timeline={timeline_saved}")

# 获取底层 env 引用，绕过 gymnasium wrapper 私有属性限制
_inner = env_test2.pogema_env
while hasattr(_inner, 'env'):
    _inner = _inner.env
inner_env_cache = _inner

timelines_restored = []
obs_after_each = []

for k in range(K):
    # 从 saved_state 开始
    env_test2.pogema_env.set_state(copy.deepcopy(saved_state))
    # obs 需要重新从 env 获取
    obs_test2 = {
        "job_observation": {"jobs": env_test2.pogema_env.jobs, "machines": env_test2.pogema_env.machines},
        "task_observation": {
            "machines": env_test2.pogema_env.machines,
            "pending_transfers": env_test2.pogema_env.transfers_to_assign,
            "agents": env_test2.pogema_env.get_agv_info(),
            "env_timeline": env_test2.pogema_env.env_timeline,
        },
        "agent_observation": object.__getattribute__(inner_env_cache, '_obs')(),
    }

    # 走 5 步
    for _ in range(5):
        actions = coord_test2.decide(obs_test2)
        obs_test2, _, _, _, _ = env_test2.step(actions)

    state_k = env_test2.pogema_env.get_state()
    timelines_restored.append(state_k['env_timeline'])

all_same_after_restore = len(set(timelines_restored)) == 1
check("状态恢复后所有 rollout timeline 相同", all_same_after_restore,
      f"timelines={timelines_restored}")

# ── 检查 trainer 代码是否有状态恢复 ──
# 尝试找到 trainer.py
import importlib
trainer_has_restore = False
trainer_path = None

try:
    # 检查 moe_grpo 目录下是否有 trainer
    trainer_candidates = []
    for root, dirs, files in os.walk("experiment/moe_grpo"):
        for f in files:
            if "trainer" in f.lower() and f.endswith(".py"):
                trainer_candidates.append(os.path.join(root, f))

    if trainer_candidates:
        for tp in trainer_candidates:
            with open(tp, 'r') as f:
                content = f.read()
            if 'set_state' in content or 'get_state' in content:
                trainer_has_restore = True
                trainer_path = tp
                break
except Exception:
    pass

check("Trainer 代码包含状态恢复逻辑 (set_state/get_state)", trainer_has_restore,
      f"checked={trainer_candidates if not trainer_has_restore else trainer_path}")


# ============================================================
# 5.3 GRPO Loss 数值稳定性 (静态检查)
# ============================================================
print("\n" + "=" * 60)
print("Phase 5.3: GRPO Loss 数值稳定性 (静态检查)")
print("=" * 60)

# 检查 reward 数值是否可能导致 NaN/Inf
print("  Checking reward component magnitudes ...")

# 重新运行收集 reward 分量
env3 = create_env_from_instance(FJSP_INSTANCE, MAPF_INSTANCE)
obs3, _ = env3.reset()
coord3 = Coordinator(job_solver="greedy", route_solver="astar", assigner="random")

reward_components = {k: [] for k in trainer_reward_weights}
for step in range(256):
    actions = coord3.decide(obs3)
    obs3, _, terminations, _, infos = env3.step(actions)
    m = infos.get('metrics', {})
    for k in trainer_reward_weights:
        reward_components[k].append(m.get(k, 0))
    if terminations.get("job_done"):
        break

import math
all_finite = True
for k, vals in reward_components.items():
    has_nan = any(math.isnan(v) for v in vals if isinstance(v, float))
    has_inf = any(math.isinf(v) for v in vals if isinstance(v, float))
    w = trainer_reward_weights[k]
    contributions = [v * w for v in vals]
    max_contrib = max(abs(c) for c in contributions)
    print(f"    {k} (w={w}): "
          f"metric_range=[{min(vals):.4f}, {max(vals):.4f}] "
          f"max_contribution={max_contrib:.4f}")
    if has_nan or has_inf:
        all_finite = False

check("所有 reward 分量无 NaN/Inf", all_finite)

# 检查 reward 分量是否有数量级差异（某个分量压倒其他）
max_contributions = {}
for k, vals in reward_components.items():
    w = trainer_reward_weights[k]
    max_abs = max(abs(v * w) for v in vals)
    max_contributions[k] = max_abs

dominant = max(max_contributions, key=max_contributions.get)
total_max = sum(max_contributions.values())
dominant_ratio = max_contributions[dominant] / total_max if total_max > 0 else 0
check("无单一分量压倒性主导 (< 80% of total max contribution)",
      dominant_ratio < 0.8,
      f"dominant={dominant} ({dominant_ratio:.1%}), contributions={max_contributions}")


# ============================================================
# 汇总
# ============================================================
print("\n" + "=" * 60)
total = len(results)
passed = sum(1 for _, ok in results if ok)
failed = total - passed
print(f"Phase 5 Summary: {passed}/{total} PASS, {failed} FAIL")
if failed:
    print("FAILED checks:")
    for name, ok in results:
        if not ok:
            print(f"  - {name}")
print("=" * 60)
