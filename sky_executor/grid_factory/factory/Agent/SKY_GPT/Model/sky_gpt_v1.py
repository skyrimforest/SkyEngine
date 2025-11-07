import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------
#  Utility initializers
# -----------------------------
def init_weights(module):
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


# -----------------------------
#  MoE Layer (top-k routing)
# -----------------------------
class MoELayer(nn.Module):
    """
    MoE layer that takes token embeddings [B, L, D] and routes them to experts.
    Each expert is a simple MLP (can be replaced with any subnetwork).
    Gating network outputs probabilities over experts per token.
    top_k experts are selected per token.
    """

    def __init__(
        self, d_model, expert_count=4, expert_hidden=512, top_k=2, capacity_factor=1.0
    ):
        super().__init__()
        self.d_model = d_model
        self.expert_count = expert_count
        self.top_k = top_k
        self.capacity_factor = capacity_factor

        # gating: maps token -> scores over experts
        self.gate = nn.Linear(d_model, expert_count)

        # experts: simple 2-layer MLP (can be customized)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_model, expert_hidden),
                    nn.ReLU(inplace=True),
                    nn.Linear(expert_hidden, d_model),
                )
                for _ in range(expert_count)
            ]
        )

        # small eps for numerical stability
        self.eps = 1e-9

    def forward(self, x):
        # x: [B, L, D]
        B, L, D = x.shape
        # gating probabilities
        logits = self.gate(x)  # [B, L, E]
        probs = F.softmax(logits, dim=-1)  # [B, L, E]

        # top-k indices and weights
        topk_vals, topk_idx = torch.topk(
            probs, self.top_k, dim=-1
        )  # [B, L, k], [B, L, k]

        # accumulate outputs
        out = torch.zeros_like(x)

        # Efficient per-expert batching: for simplicity, do loop over experts (ok for small E)
        # For larger scale, implement sparse scatter/gather or use xops for performance.
        for e in range(self.expert_count):
            # mask tokens routed to expert e for any of the top-k
            mask = topk_idx == e  # [B, L, k] boolean
            if not mask.any():
                continue
            # compute per-token weights: sum weights across k positions where idx==e
            # mask float shape [B,L,k]; topk_vals [B,L,k]
            mask_float = mask.float()
            weights = (topk_vals * mask_float).sum(dim=-1, keepdim=True)  # [B,L,1]
            # create masked input for this expert: x * indicator (but keep original values where not selected -> multiply by mask)
            # Instead of zeroing non-selected tokens, we feed all tokens through experts and multiply by weights*indicator:
            # to reduce computation we could gather only selected tokens; here we keep simple implementation.
            expert_out = self.experts[e](x)  # [B,L,D]
            out += expert_out * weights  # broadcast [B,L,D] * [B,L,1]

        return out  # [B, L, D]


# -----------------------------
#  Transformer Block with MoE as FFN
# -----------------------------
class TransformerMoEBlock(nn.Module):
    def __init__(
        self, d_model, nhead, dropout=0.1, expert_count=4, expert_hidden=1024, top_k=2
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        # Use MoE as the "FFN" component
        self.moe = MoELayer(
            d_model, expert_count=expert_count, expert_hidden=expert_hidden, top_k=top_k
        )

    def forward(self, x, attn_mask=None, key_padding_mask=None):
        # Self-attention
        attn_out, _ = self.self_attn(
            x, x, x, attn_mask=attn_mask, key_padding_mask=key_padding_mask
        )
        x = x + self.dropout(attn_out)
        x = self.norm1(x)

        # MoE FFN
        moe_out = self.moe(x)  # [B,L,D]
        x = x + self.dropout(moe_out)
        x = self.norm2(x)
        return x


# -----------------------------
#  Multi-channel Embedding
# -----------------------------
class MultiChannelEmbed(nn.Module):
    """
    Handles embeddings for three channels:
      - job features: categorical + numeric features per op
      - machine features: categorical + numeric
      - agv features: numeric + categorical
    We produce a unified token sequence concatenating job tokens, machine tokens, agv tokens.
    """

    def __init__(
        self,
        job_cat_dims,
        job_num_dim,
        machine_cat_dims,
        machine_num_dim,
        agv_cat_dims,
        agv_num_dim,
        d_model,
    ):
        """
        job_cat_dims: dict{name: vocab_size} for categorical job fields
        job_num_dim: number of numeric scalar features for job tokens
        similarly for machine, agv
        """
        super().__init__()
        self.d_model = d_model

        # Embedding modules for categorical fields: create one embedding per categorical feature
        def make_embeds(cat_dims):
            return nn.ModuleDict(
                {
                    name: nn.Embedding(vocab_size, d_model)
                    for name, vocab_size in cat_dims.items()
                }
            )

        self.job_cat_embeds = make_embeds(job_cat_dims) if job_cat_dims else None
        self.machine_cat_embeds = (
            make_embeds(machine_cat_dims) if machine_cat_dims else None
        )
        self.agv_cat_embeds = make_embeds(agv_cat_dims) if agv_cat_dims else None

        # numeric feature projection -> d_model
        self.job_num_proj = (
            nn.Linear(job_num_dim, d_model) if job_num_dim and job_num_dim > 0 else None
        )
        self.machine_num_proj = (
            nn.Linear(machine_num_dim, d_model)
            if machine_num_dim and machine_num_dim > 0
            else None
        )
        self.agv_num_proj = (
            nn.Linear(agv_num_dim, d_model) if agv_num_dim and agv_num_dim > 0 else None
        )

        # token-type embedding and positional embedding (we'll use learned positional up to max_len)
        self.token_type_embed = nn.Embedding(3, d_model)  # 0=job,1=machine,2=agv
        # we'll create positional embedding at runtime for max_len
        self.pos_embed = None

    def forward(self, job_cat, job_num, machine_cat, machine_num, agv_cat, agv_num):
        """
        Inputs:
          job_cat: dict{name: LongTensor} each shape [B, job_len]
          job_num: FloatTensor [B, job_len, job_num_dim] or None
          machine_cat: dict{name: LongTensor} each [B, mac_len]
          machine_num: FloatTensor [B, mac_len, mac_num_dim]
          agv_cat: dict{name: LongTensor} each [B, agv_len]
          agv_num: FloatTensor [B, agv_len, agv_num_dim]

        Returns:
          tokens: [B, L_total, D], token_types: [B, L_total] (0/1/2)
        """
        B = None
        job_tok = None
        mac_tok = None
        agv_tok = None

        # job tokens
        if job_cat is not None:
            # sum embeddings of categorical fields
            for i, (k, v) in enumerate(job_cat.items()):
                if B is None:
                    B = v.size(0)
                emb = self.job_cat_embeds[k](v)  # [B, job_len, D]
                job_tok = emb if i == 0 else job_tok + emb
        if self.job_num_proj is not None and job_num is not None:
            num_proj = self.job_num_proj(job_num)  # [B, job_len, D]
            job_tok = num_proj if job_tok is None else job_tok + num_proj

        # machines
        if machine_cat is not None:
            for i, (k, v) in enumerate(machine_cat.items()):
                emb = self.machine_cat_embeds[k](v)
                mac_tok = emb if i == 0 else mac_tok + emb
        if self.machine_num_proj is not None and machine_num is not None:
            num_proj = self.machine_num_proj(machine_num)
            mac_tok = num_proj if mac_tok is None else mac_tok + num_proj

        # agvs
        if agv_cat is not None:
            for i, (k, v) in enumerate(agv_cat.items()):
                emb = self.agv_cat_embeds[k](v)
                agv_tok = emb if i == 0 else agv_tok + emb
        if self.agv_num_proj is not None and agv_num is not None:
            num_proj = self.agv_num_proj(agv_num)
            agv_tok = num_proj if agv_tok is None else agv_tok + num_proj

        # now concatenate: job_tokens first, then machine, then agv
        seq_parts = []
        token_types = []
        if job_tok is not None:
            seq_parts.append(job_tok)  # [B, job_len, D]
            token_types.append(
                torch.zeros(job_tok.size()[:2], dtype=torch.long, device=job_tok.device)
            )
            if B is None:
                B = job_tok.size(0)
        if mac_tok is not None:
            seq_parts.append(mac_tok)
            token_types.append(
                torch.ones(mac_tok.size()[:2], dtype=torch.long, device=mac_tok.device)
            )
        if agv_tok is not None:
            seq_parts.append(agv_tok)
            token_types.append(
                torch.full(
                    agv_tok.size()[:2], 2, dtype=torch.long, device=agv_tok.device
                )
            )

        tokens = torch.cat(seq_parts, dim=1)  # [B, L_total, D]
        token_types = torch.cat(token_types, dim=1)  # [B, L_total]

        # add token_type embedding
        tokens = tokens + self.token_type_embed(token_types)

        # positional embeddings: create if not exist or too short
        L_total = tokens.size(1)
        if self.pos_embed is None or self.pos_embed.size(0) < L_total:
            # initialize pos embedding up to new length
            self.pos_embed = nn.Parameter(
                torch.zeros(max(512, L_total), self.d_model, device=tokens.device)
            )
            nn.init.normal_(self.pos_embed, mean=0.0, std=0.02)
        pos = self.pos_embed[:L_total, :].unsqueeze(0)  # [1, L_total, D]
        tokens = tokens + pos

        return tokens, token_types


# -----------------------------
#  Full SkyGPT MoE Model
# -----------------------------
class SkyGPTMoEModel(nn.Module):
    def __init__(
        self,
        job_cat_dims,
        job_num_dim,
        machine_cat_dims,
        machine_num_dim,
        agv_cat_dims,
        agv_num_dim,
        d_model=256,
        n_layers=4,
        nhead=4,
        expert_count=4,
        expert_hidden=1024,
        top_k=2,
        dropout=0.1,
        out_head_dim=None,
    ):
        super().__init__()
        # multi-channel embed
        self.embed = MultiChannelEmbed(
            job_cat_dims,
            job_num_dim,
            machine_cat_dims,
            machine_num_dim,
            agv_cat_dims,
            agv_num_dim,
            d_model,
        )

        # stack of TransformerMoE blocks
        self.blocks = nn.ModuleList(
            [
                TransformerMoEBlock(
                    d_model,
                    nhead,
                    dropout=dropout,
                    expert_count=expert_count,
                    expert_hidden=expert_hidden,
                    top_k=top_k,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model)

        # output heads:
        # For scheduling, typical outputs could be:
        # - job assignment logits for each job token over machine ids (or machine slots)
        # - agv assignment logits for each job token over AGV ids
        # For simplicity, provide a generic head generator:
        self.out_head_dim = out_head_dim or d_model
        self.job_out = nn.Linear(
            d_model, self.out_head_dim
        )  # can be interpreted per your label format
        self.machine_out = nn.Linear(d_model, self.out_head_dim)
        self.agv_out = nn.Linear(d_model, self.out_head_dim)

        # init
        self.apply(init_weights)

    def forward(
        self,
        job_cat,
        job_num,
        machine_cat,
        machine_num,
        agv_cat,
        agv_num,
        return_tokens=False,
    ):
        # tokens: [B, L_total, D]
        tokens, token_types = self.embed(
            job_cat, job_num, machine_cat, machine_num, agv_cat, agv_num
        )
        x = tokens
        # optionally create masks using token_types if you want to prevent cross-attention between some classes
        attn_mask = None
        for blk in self.blocks:
            x = blk(x, attn_mask=attn_mask)
        x = self.norm(x)  # [B, L_total, D]

        # split outputs back
        # lengths known from inputs
        job_len = None if job_cat is None else next(iter(job_cat.values())).size(1)
        mac_len = (
            None if machine_cat is None else next(iter(machine_cat.values())).size(1)
        )
        agv_len = None if agv_cat is None else next(iter(agv_cat.values())).size(1)

        idx = 0
        job_repr = None
        mac_repr = None
        agv_repr = None
        if job_len:
            job_repr = x[:, idx : idx + job_len, :]  # [B, job_len, D]
            idx += job_len
        if mac_len:
            mac_repr = x[:, idx : idx + mac_len, :]
            idx += mac_len
        if agv_len:
            agv_repr = x[:, idx : idx + agv_len, :]
            idx += agv_len

        job_logits = self.job_out(job_repr) if job_repr is not None else None
        machine_logits = self.machine_out(mac_repr) if mac_repr is not None else None
        agv_logits = self.agv_out(agv_repr) if agv_repr is not None else None

        if return_tokens:
            return job_logits, machine_logits, agv_logits, x, token_types
        return job_logits, machine_logits, agv_logits
