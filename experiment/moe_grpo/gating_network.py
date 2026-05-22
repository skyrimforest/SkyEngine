"""
门控网络 — 根据全局环境状态动态计算各专家的权重

输入: env_stats [5] 全局环境统计量
输出: w [N] softmax 归一化的专家权重

结构: env_stats → Encoder(z) → Linear → softmax → w
"""

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


if HAS_TORCH:

    class GatingNetwork(nn.Module):
        """
        门控网络: 输入全局环境统计量 → 输出专家权重

        env_stats → MLP → softmax → w ∈ R^N
        """

        def __init__(self, stats_dim: int = 5, hidden_dim: int = 64, n_experts: int = 6):
            super().__init__()
            self.stats_dim = stats_dim
            self.n_experts = n_experts

            self.encoder = nn.Sequential(
                nn.Linear(stats_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
            )
            self.router = nn.Linear(hidden_dim, n_experts)

            # 初始偏置: 倾向于均匀分布
            nn.init.zeros_(self.router.bias)

        def forward(self, env_stats: 'torch.Tensor') -> 'torch.Tensor':
            """
            env_stats: [B, stats_dim] 或 [stats_dim]
            return: [B, n_experts] 或 [n_experts]
            """
            if env_stats.dim() == 1:
                env_stats = env_stats.unsqueeze(0)
                squeeze = True
            else:
                squeeze = False

            z = self.encoder(env_stats)
            logits = self.router(z)
            weights = F.softmax(logits, dim=-1)

            if squeeze:
                weights = weights.squeeze(0)
            return weights

        def sample_k(self, env_stats: 'torch.Tensor', k: int = 4, tau: float = 1.0):
            """
            采样 K 组专家权重 (加 Gumbel 噪声)

            Args:
                env_stats: [stats_dim] 或 [B, stats_dim]
                k: 采样数
                tau: Gumbel-Softmax 温度

            Returns:
                weights: [K, n_experts] 或 [K, B, n_experts]
                log_probs: [K] 每组权重的对数概率
            """
            if env_stats.dim() == 1:
                env_stats = env_stats.unsqueeze(0)
                squeeze_batch = True
            else:
                squeeze_batch = False

            z = self.encoder(env_stats)
            base_logits = self.router(z)  # [B, N]

            B, N = base_logits.shape
            weights_list = []
            log_probs_list = []

            for _ in range(k):
                # Gumbel 噪声
                gumbel = -torch.log(-torch.log(torch.rand_like(base_logits) + 1e-8) + 1e-8)
                noisy_logits = (base_logits + gumbel) / tau
                w = F.softmax(noisy_logits, dim=-1)

                # log_prob = Σ w_i * log(w_i) (简化的熵度量)
                log_prob = (w * torch.log(w + 1e-8)).sum(dim=-1).mean()

                weights_list.append(w)
                log_probs_list.append(log_prob)

            weights = torch.stack(weights_list)  # [K, B, N]
            log_probs = torch.stack(log_probs_list)  # [K]

            if squeeze_batch:
                weights = weights.squeeze(1)  # [K, N]

            return weights, log_probs
