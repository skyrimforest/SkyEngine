"""
价值网络 — PPO 的 Critic，估计状态价值 V(s)

输入: env_stats [7] 全局环境统计量
输出: V(s) ∈ R 标量状态价值估计

结构: MLP 与门控网络 encoder 规模对齐
"""

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


if HAS_TORCH:

    class ValueNetwork(nn.Module):
        """
        Critic 网络: env_stats → V(s)

        用于 PPO 中的:
          1. GAE 优势估计: δ_t = r_t + γV(s_{t+1}) - V(s_t)
          2. Value loss: L_VF = (V(s) - R_t)²
        """

        def __init__(self, stats_dim: int = 7, hidden_dim: int = 64):
            super().__init__()
            self.stats_dim = stats_dim

            self.net = nn.Sequential(
                nn.Linear(stats_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )

            # 小初始化，避免初始 value 估计过大
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

        def forward(self, env_stats: 'torch.Tensor') -> 'torch.Tensor':
            """
            env_stats: [B, stats_dim] 或 [stats_dim]
            return: [B] 或 scalar
            """
            squeeze = False
            if env_stats.dim() == 1:
                env_stats = env_stats.unsqueeze(0)
                squeeze = True

            value = self.net(env_stats).squeeze(-1)  # [B]

            if squeeze:
                value = value.squeeze(0)
            return value
