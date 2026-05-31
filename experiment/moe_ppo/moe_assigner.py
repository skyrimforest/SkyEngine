"""
MoE-PPO Assigner — Mixture of Experts 融合 + 匈牙利匹配

推理流程:
  1. FeatureExtractor: obs → pair_features [n_agv, n_task, 8] + env_stats [7]
  2. GatingNetwork: env_stats → w [N]
  3. N 个 Expert: pair_features → S_i [n_agv, n_task] each
  4. 融合: S = Σ w_i × S_i
  5. 匈牙利匹配: S → assignments

训练模式: 通过 PPO 更新门控网络，Critic 网络提供基线。
"""

import numpy as np
from typing import Dict, Any, List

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
        row_ind, col_ind = linear_sum_assignment(-score_matrix)
        return list(zip(row_ind, col_ind))
    except ImportError:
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
        MoE-PPO Assigner

        将门控网络 + 专家池 + 匈牙利匹配整合为统一的 Assigner 接口。
        支持推理模式 (无梯度) 和 PPO 轨迹收集模式。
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
            MoE 前向: 特征 → 专家融合 → 得分矩阵 (确定性推理)
            """
            weights = self.gating(env_stats)  # [N]

            n_agv, n_task, _ = pair_features.shape
            features_flat = pair_features.reshape(-1, FEATURE_DIM)

            S_final = torch.zeros(n_agv * n_task, device=self.device)

            for i, expert in enumerate(self.experts):
                S_i = expert(features_flat)
                S_final += weights[i] * S_i

            return S_final.reshape(n_agv, n_task)

        def forward_with_log_prob(
            self,
            pair_features: 'torch.Tensor',
            env_stats: 'torch.Tensor',
            noise_std: float = 0.5,
        ):
            """
            PPO 轨迹收集: 带探索的采样

            Returns:
                score_matrix: [n_agv, n_task]
                sampled_logits: [n_experts] 采样的 logits (PPO action，用于 ratio)
                log_prob: scalar
            """
            weights, sampled_logits, log_prob = self.gating.forward_with_log_prob(
                env_stats, noise_std=noise_std
            )

            n_agv, n_task, _ = pair_features.shape
            features_flat = pair_features.reshape(-1, FEATURE_DIM)

            S_final = torch.zeros(n_agv * n_task, device=self.device)
            for i, expert in enumerate(self.experts):
                S_i = expert(features_flat)
                S_final += weights[i] * S_i

            return S_final.reshape(n_agv, n_task), sampled_logits, log_prob

        def plan(self, obs: Dict[str, Any]) -> Dict[str, Any]:
            """
            推理模式: obs → 分配方案 (无梯度)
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
            """将 score matrix 通过匈牙利匹配转化为分配方案。"""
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
