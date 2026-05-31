"""
门控网络 — 根据全局环境状态动态计算各专家的权重 (PPO 版本)

输入: env_stats [7] 全局环境统计量
输出: w [N] softmax 归一化的专家权重

与 GRPO 版本的区别:
  - 移除 sample_k (GRPO 专用)
  - 新增 forward_with_log_prob: 高斯探索 + log probability (PPO 轨迹收集)
  - 新增 evaluate: 给定 action (sampled_logits)，重算 log_prob 和 entropy (PPO 更新)
"""

import math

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

        PPO 模式: logits 上加高斯噪声 → softmax → 探索性权重
        """

        def __init__(self, stats_dim: int = 7, hidden_dim: int = 64, n_experts: int = 6):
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

            nn.init.zeros_(self.router.bias)

        def forward(self, env_stats: 'torch.Tensor') -> 'torch.Tensor':
            """
            推理模式: env_stats → 确定性专家权重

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

        def forward_with_log_prob(
            self,
            env_stats: 'torch.Tensor',
            noise_std: float = 0.5,
        ):
            """
            PPO 轨迹收集: 高斯探索 + 返回 (weights, log_prob)

            将 gating logits 视为高斯策略的均值:
              sampled_logits ~ N(base_logits, noise_std²)
              weights = softmax(sampled_logits)
              log_prob = log N(sampled_logits | base_logits, noise_std²)

            Args:
                env_stats: [stats_dim] 或 [B, stats_dim]
                noise_std: 探索噪声标准差

            Returns:
                weights: [B, n_experts] 或 [n_experts]
                sampled_logits: [B, n_experts] 或 [n_experts] 采样的原始 logits (PPO action)
                log_prob: [B] 或 scalar
            """
            if env_stats.dim() == 1:
                env_stats = env_stats.unsqueeze(0)
                squeeze = True
            else:
                squeeze = False

            z = self.encoder(env_stats)
            base_logits = self.router(z)  # [B, N]

            # 高斯采样
            noise = torch.randn_like(base_logits) * noise_std
            sampled_logits = base_logits + noise

            weights = F.softmax(sampled_logits, dim=-1)  # [B, N]

            # 高斯 log-likelihood: Σ_d [ -0.5 * ((x-μ)/σ)² ] - D/2*log(2π) - D*log(σ)
            log_prob = -0.5 * ((sampled_logits - base_logits) / noise_std) ** 2
            log_prob = log_prob.sum(dim=-1)  # [B]
            # 减去常数项 (ratio 计算时会消掉，这里保持完整性)
            log_prob = log_prob - 0.5 * self.n_experts * math.log(2 * math.pi) \
                       - self.n_experts * math.log(noise_std)

            if squeeze:
                weights = weights.squeeze(0)
                sampled_logits = sampled_logits.squeeze(0)
                log_prob = log_prob.squeeze(0)

            return weights, sampled_logits, log_prob

        def evaluate(
            self,
            env_stats: 'torch.Tensor',
            sampled_logits: 'torch.Tensor',
            noise_std: float = 0.5,
        ):
            """
            PPO 更新: 给定之前采样的 logits，用当前参数重算 log_prob 和 entropy

            Args:
                env_stats: [B, stats_dim]
                sampled_logits: [B, n_experts] 之前采样的 logits (即 "action")
                noise_std: 与采样时相同的噪声标准差

            Returns:
                log_prob: [B]
                entropy: [B] softmax 输出的熵
            """
            z = self.encoder(env_stats)
            base_logits = self.router(z)  # [B, N]

            # 高斯 log-likelihood
            log_prob = -0.5 * ((sampled_logits - base_logits) / noise_std) ** 2
            log_prob = log_prob.sum(dim=-1)
            log_prob = log_prob - 0.5 * self.n_experts * math.log(2 * math.pi) \
                       - self.n_experts * math.log(noise_std)

            # 确定性 softmax 熵 (作为探索性度量)
            det_weights = F.softmax(base_logits, dim=-1)
            entropy = -(det_weights * torch.log(det_weights + 1e-8)).sum(dim=-1)

            return log_prob, entropy
