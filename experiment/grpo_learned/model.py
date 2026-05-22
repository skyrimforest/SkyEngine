"""
策略网络 — 为每个 (AGV, Task) 对输出匹配得分

架构:
  AGV Encoder  → agv_embed [N_agv, hidden]
  Task Encoder → task_embed [N_task, hidden]
  Pair Encoder → pair_feat [N_agv, N_task, hidden]
  Score Head   → score_matrix [N_agv, N_task]

得分矩阵经匈牙利匹配得到实际分配方案。
训练时加噪声采样 K 个方案用于 GRPO。
"""

import numpy as np
from typing import Dict

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from .encoder import ObsEncoder


if HAS_TORCH:

    class ScoreNetwork(nn.Module):
        """
        Score Matrix 网络

        输入: ObsEncoder 编码后的特征
        输出: score_matrix [batch, max_agvs, max_tasks]
        """

        def __init__(
            self,
            agv_dim: int = 5,
            task_dim: int = 6,
            pair_dim: int = 3,
            hidden: int = 64,
            temperature: float = 1.0,
        ):
            super().__init__()
            self.temperature = temperature

            # AGV 编码器
            self.agv_encoder = nn.Sequential(
                nn.Linear(agv_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
            )

            # Task 编码器
            self.task_encoder = nn.Sequential(
                nn.Linear(task_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
            )

            # Pairwise 评分头: [agv_hidden + task_hidden + pair_feat] → score
            self.score_head = nn.Sequential(
                nn.Linear(hidden * 2 + pair_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, 1),
            )

        def forward(self, encoded: Dict[str, 'torch.Tensor']) -> 'torch.Tensor':
            """
            Args:
                encoded: ObsEncoder 输出的 dict，转为 tensor

            Returns:
                score_matrix: [batch, max_agvs, max_tasks]
            """
            agv_feat = encoded["agv_features"]        # [B, N_a, agv_dim]
            task_feat = encoded["task_features"]        # [B, N_t, task_dim]
            pair_feat = encoded["pair_features"]        # [B, N_a, N_t, pair_dim]

            B, N_a, _ = agv_feat.shape
            _, N_t, _ = task_feat.shape

            # 编码
            agv_embed = self.agv_encoder(agv_feat)      # [B, N_a, H]
            task_embed = self.task_encoder(task_feat)    # [B, N_t, H]

            # 广播拼接: [B, N_a, 1, H] + [B, 1, N_t, H] + [B, N_a, N_t, pair_dim]
            agv_expanded = agv_embed.unsqueeze(2).expand(B, N_a, N_t, -1)
            task_expanded = task_embed.unsqueeze(1).expand(B, N_a, N_t, -1)
            combined = torch.cat([agv_expanded, task_expanded, pair_feat], dim=-1)

            # 打分
            scores = self.score_head(combined).squeeze(-1)  # [B, N_a, N_t]
            return scores / self.temperature

        def sample_k(self, encoded: Dict[str, 'torch.Tensor'], k: int = 4) -> 'torch.Tensor':
            """
            采样 K 个 score_matrix (加 Gumbel 噪声)

            Returns:
                [K, B, N_a, N_t]
            """
            base_scores = self.forward(encoded)  # [B, N_a, N_t]
            B, N_a, N_t = base_scores.shape

            # Gumbel 噪声
            samples = []
            for _ in range(k):
                gumbel = -torch.log(-torch.log(torch.rand_like(base_scores) + 1e-8) + 1e-8)
                samples.append(base_scores + gumbel)

            return torch.stack(samples)  # [K, B, N_a, N_t]


class GRPOAssigner:
    """
    GRPO 学习型 Assigner

    包装 ScoreNetwork + 匈牙利匹配，可注册为 Assigner 使用。
    支持推理模式（无梯度）和训练模式（采样 K 个方案）。
    """

    def __init__(self, model_path: str = None, temperature: float = 1.0):
        self.encoder = ObsEncoder()
        self.temperature = temperature
        self.model = None

        if not HAS_TORCH:
            raise ImportError("GRPO Assigner 需要 PyTorch")

        if model_path:
            self.model = ScoreNetwork(temperature=temperature)
            self.model.load_state_dict(torch.load(model_path, map_location="cpu"))
            self.model.eval()
        else:
            self.model = ScoreNetwork(temperature=temperature)
            self.model.eval()

    def score_to_assignment(self, score_matrix: np.ndarray, idle_mask: np.ndarray,
                            task_mask: np.ndarray, agents, transfers):
        """
        将 score matrix 通过匈牙利匹配转化为实际分配。

        Args:
            score_matrix: [N_a, N_t] 得分矩阵
            idle_mask: [N_a] 空闲 AGV 标记
            task_mask: [N_t] 有效 Task 标记
            agents: AGV 列表
            transfers: Task 列表

        Returns:
            assignments dict, remaining tasks list
        """
        try:
            from scipy.optimize import linear_sum_assignment
        except ImportError:
            from sky_executor.grid_factory.factory.Component.Assigner.coupling_hungarian_assigner.assigner import CouplingHungarianAssigner
            linear_sum_assignment = None

        # 只对空闲 AGV 和有效 Task 做匹配
        idle_indices = np.where(idle_mask)[0]
        task_indices = np.where(task_mask)[0]

        if len(idle_indices) == 0 or len(task_indices) == 0:
            assignments = {a.id: None for a in agents}
            return assignments, list(transfers)

        sub_matrix = score_matrix[np.ix_(idle_indices, task_indices)]
        n_match = min(len(idle_indices), len(task_indices))

        if linear_sum_assignment is not None and n_match > 1:
            import numpy as np
            # 最大化得分 → 最小化负得分
            row_ind, col_ind = linear_sum_assignment(-sub_matrix)
        else:
            # 贪心 fallback
            edges = []
            for i in range(len(idle_indices)):
                for j in range(len(task_indices)):
                    edges.append((-sub_matrix[i, j], i, j))
            edges.sort()
            used_a, used_t = set(), set()
            row_ind, col_ind = [], []
            for _, i, j in edges:
                if i not in used_a and j not in used_t:
                    row_ind.append(i)
                    col_ind.append(j)
                    used_a.add(i)
                    used_t.add(j)
                    if len(row_ind) == n_match:
                        break

        assignments = {a.id: None for a in agents}
        assigned_task_indices = set()

        for ri, ci in zip(row_ind, col_ind):
            agv_idx = idle_indices[ri]
            task_idx = task_indices[ci]
            if agv_idx < len(agents) and task_idx < len(transfers):
                assignments[agents[agv_idx].id] = transfers[task_idx]
                assigned_task_indices.add(task_idx)

        remaining = [t for i, t in enumerate(transfers) if i not in assigned_task_indices]
        return assignments, remaining
