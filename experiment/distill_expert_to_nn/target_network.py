"""
学生网络 — 蒸馏目标

StaticExpert:  pair_features [8] → scalar score
  残差结构: output = linear(x) + nonlinear(x)
  与 experiment/moe_grpo/expert.py 的 Expert 结构完全一致，蒸馏后可直接替换。

AdaptiveExpert: pair_features [8] + env_stats [7] → scalar score
  超网络结构: env_stats → delta_weights，动态调整线性权重
  用于蒸馏 adaptive_coupling 等权重随环境变化的启发式。
"""

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

FEATURE_DIM = 8
STATS_DIM = 7


if HAS_TORCH:

    class StaticExpert(nn.Module):
        """
        静态专家网络: 8D pair features → scalar score

        残差结构: output = linear(x) + nonlinear(x)
        与 moe_grpo/expert.py 的 Expert 完全一致。
        """

        def __init__(self, feature_dim: int = FEATURE_DIM, hidden_dim: int = 32):
            super().__init__()
            self.feature_dim = feature_dim
            self.hidden_dim = hidden_dim
            self.is_adaptive = False

            self.linear = nn.Linear(feature_dim, 1, bias=True)
            nn.init.zeros_(self.linear.weight)
            nn.init.zeros_(self.linear.bias)

            self.nonlinear = nn.Sequential(
                nn.Linear(feature_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )
            nn.init.normal_(self.nonlinear[-1].weight, mean=0.0, std=0.01)
            nn.init.constant_(self.nonlinear[-1].bias, 0.0)

        def forward(self, x: 'torch.Tensor') -> 'torch.Tensor':
            return (self.linear(x) + self.nonlinear(x)).squeeze(-1)

    class AdaptiveExpert(nn.Module):
        """
        自适应专家网络: (pair_features[8], env_stats[7]) → scalar score

        结构:
          - base_linear: 固定基础线性权重
          - hyper: env_stats → delta_weights (调制线性权重)
          - nonlinear: concat(pair_features, env_stats) → score

        output = (base_w + delta_w) · x + nonlinear(cat(x, env_stats))
        """

        def __init__(
            self,
            feature_dim: int = FEATURE_DIM,
            stats_dim: int = STATS_DIM,
            hidden_dim: int = 32,
            hyper_hidden: int = 16,
        ):
            super().__init__()
            self.feature_dim = feature_dim
            self.stats_dim = stats_dim
            self.hidden_dim = hidden_dim
            self.is_adaptive = True

            # 基础线性层
            self.base_linear = nn.Linear(feature_dim, 1, bias=True)
            nn.init.zeros_(self.base_linear.weight)
            nn.init.zeros_(self.base_linear.bias)

            # 超网络: env_stats → delta weights
            self.hyper = nn.Sequential(
                nn.Linear(stats_dim, hyper_hidden),
                nn.ReLU(),
                nn.Linear(hyper_hidden, feature_dim),
            )
            nn.init.normal_(self.hyper[-1].weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.hyper[-1].bias)

            # 非线性路径: 拼接 pair_features + env_stats
            self.nonlinear = nn.Sequential(
                nn.Linear(feature_dim + stats_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )
            nn.init.normal_(self.nonlinear[-1].weight, mean=0.0, std=0.01)
            nn.init.constant_(self.nonlinear[-1].bias, 0.0)

        def forward(
            self, pair_features: 'torch.Tensor', env_stats: 'torch.Tensor'
        ) -> 'torch.Tensor':
            """
            Args:
                pair_features: [..., 8]
                env_stats: [7] 或 [..., 7]
            Returns:
                [...] scalar score
            """
            # 线性部分: base + hyper-modulated
            base_score = self.base_linear(pair_features)
            delta_w = self.hyper(env_stats)  # [..., 8] or [8]
            dynamic_score = (pair_features * delta_w).sum(dim=-1, keepdim=True)

            # 非线性部分: concat features
            if env_stats.dim() == 1:
                # env_stats [7] → broadcast to match pair_features batch
                n_dims = pair_features.dim() - 1
                expand_shape = pair_features.shape[:-1] + (self.stats_dim,)
                expanded_stats = env_stats.expand(expand_shape)
            else:
                expanded_stats = env_stats

            combined = torch.cat([pair_features, expanded_stats], dim=-1)
            nl_score = self.nonlinear(combined)

            return (base_score + dynamic_score + nl_score).squeeze(-1)

    def create_student(teacher_name: str) -> nn.Module:
        """根据 teacher 名称创建对应的学生网络。"""
        if teacher_name == "adaptive_coupling":
            return AdaptiveExpert()
        return StaticExpert()
