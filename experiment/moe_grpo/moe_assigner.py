"""
MoE-GRPO Assigner — Mixture of Experts 融合 + 匈牙利匹配

推理流程:
  1. FeatureExtractor: obs → pair_features [n_agv, n_task, 8] + env_stats [7]
  2. GatingNetwork: env_stats → w [N]
  3. N 个 Expert: pair_features → S_i [n_agv, n_task] each
  4. 融合: S = Σ w_i × S_i
  5. 匈牙利匹配: S → assignments

训练模式: 通过 GRPO 同时更新门控网络和专家网络。
"""

import numpy as np
from typing import Dict, Any, List, Optional

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from sky_executor.grid_factory.factory.Utils.feature_extractor import FeatureExtractor
from .expert import FEATURE_DIM


def hungarian_match(score_matrix: np.ndarray) -> List[tuple]:
    """
    对得分矩阵做匈牙利匹配 (最大化得分)。

    Returns:
        List of (agv_idx, task_idx) 匹配对
    """
    n_agv, n_task = score_matrix.shape
    n_match = min(n_agv, n_task)

    if n_match == 0:
        return []

    try:
        from scipy.optimize import linear_sum_assignment
        # 最大化得分 = 最小化负得分
        row_ind, col_ind = linear_sum_assignment(-score_matrix)
        return list(zip(row_ind, col_ind))
    except ImportError:
        # 贪心 fallback
        edges = []
        for i in range(n_agv):
            for j in range(n_task):
                edges.append((-score_matrix[i, j], i, j))
        edges.sort()

        used_a, used_t = set(), set()
        pairs = []
        for _, i, j in edges:
            if i not in used_a and j not in used_t:
                pairs.append((i, j))
                used_a.add(i)
                used_t.add(j)
                if len(pairs) == n_match:
                    break
        return pairs


if HAS_TORCH:

    class MoEAssigner:
        """
        MoE-GRPO Assigner

        将门控网络 + 专家池 + 匈牙利匹配整合为统一的 Assigner 接口。
        支持推理模式 (无梯度) 和训练模式 (采样 K 个方案)。
        """

        def __init__(
            self,
            experts: list,            # List[Expert]
            gating: 'nn.Module',      # GatingNetwork
            device: str = "cpu",
        ):
            self.experts = experts
            self.gating = gating
            self.feature_extractor = FeatureExtractor()
            self.device = device

        def forward(self, pair_features: 'torch.Tensor', env_stats: 'torch.Tensor') -> 'torch.Tensor':
            """
            MoE 前向: 特征 → 专家融合 → 得分矩阵

            Args:
                pair_features: [n_agv, n_task, 5]
                env_stats: [5]

            Returns:
                score_matrix: [n_agv, n_task]
            """
            # 门控权重
            weights = self.gating(env_stats)  # [N]

            n_agv, n_task, _ = pair_features.shape
            features_flat = pair_features.reshape(-1, FEATURE_DIM)  # [n_agv*n_task, 8]

            S_final = torch.zeros(n_agv * n_task, device=self.device)

            for i, expert in enumerate(self.experts):
                if getattr(expert, 'is_adaptive', False):
                    env_expanded = env_stats.unsqueeze(0).expand(n_agv * n_task, -1)
                    S_i = expert(features_flat, env_expanded)
                else:
                    S_i = expert(features_flat)  # [n_agv*n_task]
                S_final += weights[i] * S_i

            return S_final.reshape(n_agv, n_task)

        def forward_k(
            self,
            pair_features: 'torch.Tensor',
            env_stats: 'torch.Tensor',
            k: int = 4,
            tau: float = 1.0,
        ):
            """
            采样 K 组专家权重 → K 个得分矩阵 (训练用)

            Returns:
                k_scores: [K, n_agv, n_task]
                log_probs: [K] 每组权重的对数概率
                k_weights: [K, n_experts] 每组专家权重
            """
            k_weights, log_probs = self.gating.sample_k(env_stats, k=k, tau=tau)
            # k_weights: [K, n_experts]

            n_agv, n_task, _ = pair_features.shape
            features_flat = pair_features.reshape(-1, 5)

            k_scores = []
            for ki in range(k):
                S = torch.zeros(n_agv * n_task, device=self.device)
                for i, expert in enumerate(self.experts):
                    if getattr(expert, 'is_adaptive', False):
                        env_expanded = env_stats.unsqueeze(0).expand(n_agv * n_task, -1)
                        S_i = expert(features_flat, env_expanded)
                    else:
                        S_i = expert(features_flat)
                    S += k_weights[ki, i] * S_i
                k_scores.append(S.reshape(n_agv, n_task))

            return torch.stack(k_scores), log_probs, k_weights

        def plan(self, obs: Dict[str, Any]) -> Dict[str, Any]:
            """
            推理模式: obs → 分配方案 (无梯度)

            Args:
                obs: task_observation dict

            Returns:
                {"assignments": {agv_id: task | None}, "pending_transfers": [...]}
            """
            extracted = self.feature_extractor.extract(obs)
            all_agents = obs.get("agents", [])
            idle_agents = extracted["idle_agents"]
            transfers = extracted["transfers"]
            pair_features = extracted["pair_features"]
            env_stats = extracted["env_stats"]

            if len(idle_agents) == 0 or len(transfers) == 0:
                return {
                    "assignments": {a.id: None for a in all_agents},
                    "pending_transfers": transfers,
                }

            with torch.no_grad():
                pf_tensor = torch.FloatTensor(pair_features).to(self.device)
                es_tensor = torch.FloatTensor(env_stats).to(self.device)
                score_matrix = self.forward(pf_tensor, es_tensor).cpu().numpy()

            # pair_features 已经是 [n_idle, n_task]，score_matrix 也是 [n_idle, n_task]
            pairs = hungarian_match(score_matrix)

            assignments = {a.id: None for a in all_agents}
            assigned_indices = set()

            for local_i, local_j in pairs:
                assignments[idle_agents[local_i].id] = transfers[local_j]
                assigned_indices.add(local_j)

            remaining = [t for i, t in enumerate(transfers) if i not in assigned_indices]
            return {"assignments": assignments, "pending_transfers": remaining}

        def score_to_assignment(
            self,
            score_matrix: np.ndarray,
            idle_agents: list,
            all_agents: list,
            transfers: list,
        ) -> Dict[str, Any]:
            """
            将 score matrix 通过匈牙利匹配转化为分配方案。

            Args:
                score_matrix: [n_idle, n_task] (只含空闲 AGV)
                idle_agents: 空闲 AGV 列表
                all_agents: 所有 AGV 列表 (用于构建完整的 assignments dict)
                transfers: Task 列表
            """
            if len(idle_agents) == 0 or len(transfers) == 0:
                return {
                    "assignments": {a.id: None for a in all_agents},
                    "pending_transfers": transfers,
                }

            pairs = hungarian_match(score_matrix)

            assignments = {a.id: None for a in all_agents}
            assigned_indices = set()

            for local_i, local_j in pairs:
                assignments[idle_agents[local_i].id] = transfers[local_j]
                assigned_indices.add(local_j)

            remaining = [t for i, t in enumerate(transfers) if i not in assigned_indices]
            return {"assignments": assignments, "pending_transfers": remaining}
