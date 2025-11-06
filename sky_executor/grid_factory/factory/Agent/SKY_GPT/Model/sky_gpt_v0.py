# 这里给出MOE模型

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- 基础 MoE 层 ----------
class MoELayer(nn.Module):
    def __init__(self, hidden_size, expert_count=4, expert_hidden=512, top_k=2):
        super().__init__()
        self.expert_count = expert_count
        self.top_k = top_k

        # Gating 网络
        self.gate = nn.Linear(hidden_size, expert_count)

        # 多个专家
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_size, expert_hidden),
                    nn.ReLU(),
                    nn.Linear(expert_hidden, hidden_size),
                )
                for _ in range(expert_count)
            ]
        )

    def forward(self, x):
        """
        x: [batch, seq_len, hidden]
        """
        gate_scores = F.softmax(self.gate(x), dim=-1)  # [B, L, E]

        # 选取 top-k 专家
        topk_val, topk_idx = torch.topk(gate_scores, self.top_k, dim=-1)  # [B, L, k]

        # 初始化输出
        output = torch.zeros_like(x)

        # 对 top-k 专家加权求和
        for k in range(self.top_k):
            idx = topk_idx[..., k]  # [B, L]
            weight = topk_val[..., k].unsqueeze(-1)  # [B, L, 1]
            # 遍历专家
            for e_idx in range(self.expert_count):
                mask = (idx == e_idx).unsqueeze(-1).float()  # [B, L, 1]
                if mask.sum() == 0:
                    continue
                expert_output = self.experts[e_idx](x)
                output += weight * mask * expert_output

        return output


# ---------- Transformer Block ----------
class TransformerBlock(nn.Module):
    def __init__(self, hidden_size, n_heads, dropout=0.1, expert_count=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            hidden_size, n_heads, dropout=dropout, batch_first=True
        )
        self.moe = MoELayer(hidden_size, expert_count)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        attn_out, _ = self.attn(x, x, x, attn_mask=mask)
        x = self.norm1(x + self.dropout(attn_out))
        moe_out = self.moe(x)
        x = self.norm2(x + self.dropout(moe_out))
        return x


# ---------- SkyGPT-MoE 基础模型 ----------
class SkyGPTMoE(nn.Module):
    def __init__(
        self, vocab_size, hidden_size=256, n_layers=4, n_heads=4, expert_count=4
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(hidden_size, n_heads, expert_count=expert_count)
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids):
        x = self.embedding(input_ids)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        logits = self.output(x)
        return logits


# | 扩展点           | 说明                                                        |
# | ------------- | -------------------------------------------------------- |
# | 🔹 **多模态输入**  | 增加 Job Graph Embedding、Machine Embedding、Route Embedding |
# | 🔹 **层级 MoE** | 高层 Expert 负责 Job 调度，底层 Expert 负责 AGV 路由                  |
# | 🔹 **专家稀疏激活** | 使用 Switch Transformer 风格的 gating（仅激活 top-1 expert）       |
# | 🔹 **强化学习训练** | 利用 SkyEnv 奖励信号优化 gating 选择                               |
# | 🔹 **参数共享**   | 各专家可部分共享 FFN 层权重以减少内存占用                                  |
# | 🔹 **动态专家更新** | 支持在线增删专家（Self-Growing Expert Pool）                       |
