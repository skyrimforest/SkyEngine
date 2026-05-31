"""
数据采集器 — 运行启发式 Assigner 采集 (features, teacher_score) 训练数据

采集流程:
  1. 对每个 teacher assigner，运行 N 个仿真 episode
  2. 每步决策时，用 FeatureExtractor 提取 pairwise features + env_stats
  3. 计算该启发式的 teacher score matrix（代价矩阵取负 → 偏好分）
  4. 展平为独立 pair 样本，保存为 .npz

支持的 teacher assigner 及其 score 提取方式:
  - coupling_hungarian: FeatureExtractor.compute_cost_matrix(raw, fixed_weights)
  - adaptive_coupling:  compute_cost_matrix(raw, adaptive_weights(env_stats))
  - nearest:            raw[:,:,0] (distance only)
  - urgency:            0.3 * normed[:,:,0] - normed[:,:,3]
  - greedy:             normed[:,:,0] - 0.5 * normed[:,:,4]
  - least_congestion:   normed[:,:,0] + 3.0 * normed[:,:,1]
  - hungarian:          raw[:,:,0]
"""

import os
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Callable

from sky_executor.grid_factory.factory.Utils.feature_extractor import (
    FeatureExtractor,
    FEATURE_NAME_TO_IDX,
)


# ============================================================
# Teacher Score 提取函数
# ============================================================

# coupling_hungarian 默认权重
_COUPLING_WEIGHTS = {
    "distance": 1.0,
    "congestion": 2.0,
    "starvation": -3.0,
    "urgency": -2.0,
    "wait_time": -1.5,
}


def _compute_adaptive_weights(env_stats: np.ndarray) -> Dict[str, float]:
    """从 adaptive_coupling assigner 复刻的动态权重逻辑。"""
    weights = dict(_COUPLING_WEIGHTS)

    avg_cong = float(env_stats[0])
    starvation_ratio = float(env_stats[1])
    avg_wait = float(env_stats[2])
    pending_ratio = float(env_stats[3])

    if avg_cong > 0.6:
        weights["congestion"] *= 2.0
    elif avg_cong > 0.4:
        weights["congestion"] *= 1.5

    if starvation_ratio > 0.6:
        weights["starvation"] *= 2.0
    elif starvation_ratio > 0.3:
        weights["starvation"] *= 1.5

    if avg_wait > 0.5:
        weights["urgency"] *= 1.5
        weights["wait_time"] *= 2.0
    elif avg_wait > 0.25:
        weights["wait_time"] *= 1.5

    if pending_ratio > 0.75:
        weights["urgency"] *= 1.3

    return weights


def _score_coupling_hungarian(raw_features, env_stats, normed_features):
    """coupling_hungarian teacher: 固定权重代价矩阵 → 取负为偏好。"""
    cost = FeatureExtractor.compute_cost_matrix(raw_features, _COUPLING_WEIGHTS)
    return -cost  # 取负: cost 越小 → preference 越大


def _score_adaptive_coupling(raw_features, env_stats, normed_features):
    """adaptive_coupling teacher: 动态权重代价矩阵 → 取负为偏好。"""
    adaptive_w = _compute_adaptive_weights(env_stats)
    cost = FeatureExtractor.compute_cost_matrix(raw_features, adaptive_w)
    return -cost


def _score_nearest(raw_features, env_stats, normed_features):
    """nearest teacher: 只看距离（代价）→ 取负。"""
    return -normed_features[:, :, 0]


def _score_urgency(raw_features, env_stats, normed_features):
    """urgency teacher: 0.3*distance - urgency → 取负（偏好高紧急度、近距离）。"""
    cost = 0.3 * normed_features[:, :, 0] - normed_features[:, :, 3]
    return -cost


def _score_greedy(raw_features, env_stats, normed_features):
    """greedy teacher: distance - 0.5*wait_time → 取负。"""
    cost = normed_features[:, :, 0] - 0.5 * normed_features[:, :, 4]
    return -cost


def _score_least_congestion(raw_features, env_stats, normed_features):
    """least_congestion teacher: distance + 3.0*congestion → 取负。"""
    cost = normed_features[:, :, 0] + 3.0 * normed_features[:, :, 1]
    return -cost


def _score_hungarian(raw_features, env_stats, normed_features):
    """hungarian teacher: 纯距离代价 → 取负。"""
    return -normed_features[:, :, 0]


# teacher assigner 名 → score 提取函数
TEACHER_SCORE_FNS: Dict[str, Callable] = {
    "coupling_hungarian": _score_coupling_hungarian,
    "adaptive_coupling": _score_adaptive_coupling,
    "nearest": _score_nearest,
    "urgency": _score_urgency,
    "greedy": _score_greedy,
    "least_congestion": _score_least_congestion,
    "hungarian": _score_hungarian,
}

SUPPORTED_TEACHERS = list(TEACHER_SCORE_FNS.keys())


# ============================================================
# 数据采集
# ============================================================


def collect_dataset(
    assigner_name: str,
    n_episodes: int = 50,
    max_steps: int = 500,
    seeds: Optional[List[int]] = None,
    save_dir: str = "experiment/distill_expert_to_nn/data",
    env_factory: Optional[Callable] = None,
    coordinator_factory: Optional[Callable] = None,
    verbose: bool = True,
) -> str:
    """
    运行启发式 assigner 采集蒸馏训练数据。

    Args:
        assigner_name: teacher 启发式名称
        n_episodes: 采集 episode 数
        max_steps: 每 episode 最大步数
        seeds: 随机种子列表
        save_dir: 数据保存目录
        env_factory: 可选的环境创建函数 () -> (env, obs)
        coordinator_factory: 可选的 coordinator 创建函数 (assigner_name) -> coordinator
        verbose: 是否打印进度

    Returns:
        保存的 .npz 文件路径
    """
    if assigner_name not in TEACHER_SCORE_FNS:
        raise ValueError(
            f"不支持的 teacher: {assigner_name}, 可选: {SUPPORTED_TEACHERS}"
        )

    if seeds is None:
        seeds = [42, 123, 456, 789]

    score_fn = TEACHER_SCORE_FNS[assigner_name]
    extractor = FeatureExtractor()

    all_pair_features = []
    all_env_stats = []
    all_teacher_scores = []

    for ep_idx in range(n_episodes):
        seed = seeds[ep_idx % len(seeds)]
        ep_data = _run_episode(
            assigner_name=assigner_name,
            score_fn=score_fn,
            extractor=extractor,
            max_steps=max_steps,
            seed=seed,
            env_factory=env_factory,
            coordinator_factory=coordinator_factory,
        )

        all_pair_features.append(ep_data["pair_features"])
        all_env_stats.append(ep_data["env_stats"])
        all_teacher_scores.append(ep_data["teacher_scores"])

        if verbose and (ep_idx + 1) % 10 == 0:
            total_pairs = sum(len(s) for s in all_teacher_scores)
            print(
                f"  [{assigner_name}] Episode {ep_idx + 1}/{n_episodes}, "
                f"累计 {total_pairs} pair 样本"
            )

    # 合并
    X_pair = np.concatenate(all_pair_features, axis=0)
    X_env = np.concatenate(all_env_stats, axis=0)
    y_score = np.concatenate(all_teacher_scores, axis=0)

    # 保存
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"{assigner_name}.npz")

    np.savez(
        save_path,
        pair_features=X_pair,
        env_stats=X_env,
        teacher_scores=y_score,
    )

    if verbose:
        print(f"[{assigner_name}] 采集完成: {len(y_score)} pair 样本 → {save_path}")

    return save_path


def _run_episode(
    assigner_name: str,
    score_fn: Callable,
    extractor: FeatureExtractor,
    max_steps: int,
    seed: int,
    env_factory: Optional[Callable] = None,
    coordinator_factory: Optional[Callable] = None,
) -> Dict[str, np.ndarray]:
    """
    运行单个 episode，采集所有决策步的 (features, teacher_score) 数据。

    Returns:
        {
            "pair_features": np.ndarray [N_pairs, 8],
            "env_stats":     np.ndarray [N_pairs, 7],
            "teacher_scores": np.ndarray [N_pairs],
        }
    """
    import os as _os

    _os.environ["SEED"] = str(seed)
    _os.environ["NUM_EPOCH"] = str(max_steps)

    # 创建环境和 coordinator
    if env_factory is not None:
        env, obs = env_factory()
    else:
        from run import create_env_from_instance

        fjsp = _os.getenv("FJSP_INSTANCE", "J10P5M6.json")
        mapf = _os.getenv("MAPF_INSTANCE", "")
        env = create_env_from_instance(fjsp, mapf, random_target=False)
        obs, _ = env.reset()

    if coordinator_factory is not None:
        coordinator = coordinator_factory(assigner_name)
    else:
        from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import (
            Coordinator,
        )

        coordinator = Coordinator(
            job_solver="greedy",
            route_solver="astar",
            assigner=assigner_name,
        )

    step_pair_features = []
    step_env_stats = []
    step_teacher_scores = []

    for step in range(max_steps):
        # 提取特征
        task_obs = obs.get("task_observation", obs)
        features = extractor.extract(task_obs, mode="coupling")

        idle_agents = features["idle_agents"]
        transfers = features["transfers"]
        raw_feat = features["raw_features"]
        env_stats = features["env_stats"]

        n_idle = len(idle_agents)
        n_task = len(transfers)

        if n_idle > 0 and n_task > 0:
            # 归一化特征（已在 pair_features 中）
            normed_feat = features["pair_features"]

            # 计算 teacher score matrix
            teacher_scores = score_fn(raw_feat, env_stats, normed_feat)

            if teacher_scores is not None and teacher_scores.size > 0:
                # 展平: [n_idle, n_task, 8] → [n_idle*n_task, 8]
                flat_pair = normed_feat.reshape(-1, 8)
                flat_scores = teacher_scores.reshape(-1)

                # env_stats 广播到每个 pair
                flat_env = np.tile(env_stats, (n_idle * n_task, 1))

                step_pair_features.append(flat_pair)
                step_env_stats.append(flat_env)
                step_teacher_scores.append(flat_scores)

        # 推进一步
        actions = coordinator.decide(obs)
        obs, rewards, terminations, truncations, infos = env.step(actions)

        if terminations.get("job_done", False):
            break

    if not step_pair_features:
        empty = np.zeros((0,), dtype=np.float32)
        return {
            "pair_features": empty.reshape(0, 8),
            "env_stats": empty.reshape(0, 7),
            "teacher_scores": empty,
        }

    return {
        "pair_features": np.concatenate(step_pair_features, axis=0).astype(np.float32),
        "env_stats": np.concatenate(step_env_stats, axis=0).astype(np.float32),
        "teacher_scores": np.concatenate(step_teacher_scores, axis=0).astype(
            np.float32
        ),
    }


def load_dataset(path: str) -> Dict[str, np.ndarray]:
    """加载已采集的 .npz 数据集。"""
    data = np.load(path)
    return {
        "pair_features": data["pair_features"],
        "env_stats": data["env_stats"],
        "teacher_scores": data["teacher_scores"],
    }


def dataset_stats(data: Dict[str, np.ndarray]) -> Dict[str, str]:
    """打印数据集统计信息。"""
    scores = data["teacher_scores"]
    return {
        "n_samples": str(len(scores)),
        "score_mean": f"{scores.mean():.4f}",
        "score_std": f"{scores.std():.4f}",
        "score_min": f"{scores.min():.4f}",
        "score_max": f"{scores.max():.4f}",
    }
