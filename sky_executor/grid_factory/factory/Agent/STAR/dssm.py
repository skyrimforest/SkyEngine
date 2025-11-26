'''
@Project ：SkyEngine 
@File    ：dssm.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/11/25 21:13
'''
# dual_tower_demo.py
import math
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

# -----------------------
# 超参数
# -----------------------
EMBED_DIM = 64
USER_FEAT_DIM = 16
ITEM_FEAT_DIM = 16
BATCH_SIZE = 128
LR = 1e-3
EPOCHS = 8
TEMPERATURE = 0.07
NUM_USERS = 2000
NUM_ITEMS = 1000
POS_PER_USER = 5  # 每个用户的正样本数量（用于合成）
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

# -----------------------
# 合成数据集
# -----------------------
class SynthPairDataset(Dataset):
    """
    生成 user_feat, item_feat (正样本)
    同时可在训练时为每个 user 在 batch 内使用其他 items 作为负样本（InfoNCE）
    """
    def __init__(self, user_feats, item_feats, user_pos_items):
        self.user_feats = user_feats.astype(np.float32)
        self.item_feats = item_feats.astype(np.float32)
        self.user_pos_items = user_pos_items  # dict: uid -> list of iid

        self.samples = []
        for uid, iids in user_pos_items.items():
            for iid in iids:
                self.samples.append((uid, iid))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        uid, iid = self.samples[idx]
        return {
            "user_id": np.int64(uid),
            "item_id": np.int64(iid),
            "user_feat": self.user_feats[uid],
            "item_feat": self.item_feats[iid]
        }

def make_synthetic_data(num_users, num_items, u_dim, i_dim, pos_per_user):
    # 基础特征：从不同高斯分布抽取，制造可学习的关系
    user_feats = np.random.normal(loc=0.0, scale=1.0, size=(num_users, u_dim))
    item_feats = np.random.normal(loc=0.0, scale=1.0, size=(num_items, i_dim))

    # 用一个隐含的线性关系决定正样本：item embedding 更接近用户 embedding
    W = np.random.normal(scale=0.5, size=(u_dim, i_dim))
    scores = user_feats.dot(W).dot(item_feats.T)  # (U x I)
    user_pos_items = {}
    for u in range(num_users):
        # top-k 最相似作为正样本
        topk = np.argsort(-scores[u])[:pos_per_user]
        user_pos_items[u] = topk.tolist()
    return user_feats, item_feats, user_pos_items

# -----------------------
# 模型定义：两个塔
# -----------------------
class Tower(nn.Module):
    def __init__(self, in_dim, hidden_dims, out_dim, dropout=0.1):
        super().__init__()
        layers = []
        last = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(last, h))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
            last = h
        layers.append(nn.Linear(last, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

class DualTowerModel(nn.Module):
    def __init__(self, user_in, item_in, embed_dim):
        super().__init__()
        # 简单两层 MLP
        self.user_tower = Tower(user_in, [128, 64], embed_dim)
        self.item_tower = Tower(item_in, [128, 64], embed_dim)

    def forward(self, user_x, item_x):
        # 返回未归一化的 embedding
        u_emb = self.user_tower(user_x)  # (B, D)
        v_emb = self.item_tower(item_x)  # (B, D)
        return u_emb, v_emb

# -----------------------
# Loss: InfoNCE / in-batch negatives
# -----------------------
def info_nce_loss(u_emb, v_emb, temperature=0.07):
    """
    u_emb: (B, D)
    v_emb: (B, D)  # assumed aligned: i-th v_emb is positive for i-th u_emb
    compute logits = u_emb @ v_emb.T / temp
    labels = torch.arange(B)
    cross-entropy
    """
    # L2 normalize
    u = nn.functional.normalize(u_emb, dim=1)
    v = nn.functional.normalize(v_emb, dim=1)
    logits = u @ v.T  # (B, B)
    logits = logits / temperature
    labels = torch.arange(u.size(0), device=u.device)
    loss = nn.functional.cross_entropy(logits, labels)
    return loss, logits

# -----------------------
# 训练流程
# -----------------------
def train_one_epoch(model, loader, opt, device):
    model.train()
    total_loss = 0.0
    for batch in loader:
        user_feat = batch["user_feat"].to(device)
        item_feat = batch["item_feat"].to(device)
        opt.zero_grad()
        u_emb, v_emb = model(user_feat, item_feat)
        loss, _ = info_nce_loss(u_emb, v_emb, temperature=TEMPERATURE)
        loss.backward()
        opt.step()
        total_loss += loss.item() * user_feat.size(0)
    return total_loss / len(loader.dataset)

# -----------------------
# 简单检索评估：Recall@K (全库暴力)
# -----------------------
def recall_at_k(model, user_feats, item_feats, user_pos_items, K=10, device='cpu', sample_users=200):
    model.eval()
    with torch.no_grad():
        users = torch.tensor(user_feats, dtype=torch.float32).to(device)
        items = torch.tensor(item_feats, dtype=torch.float32).to(device)
        u_emb = model.user_tower(users)  # (U, D)
        v_emb = model.item_tower(items)  # (I, D)
        u_emb = nn.functional.normalize(u_emb, dim=1)
        v_emb = nn.functional.normalize(v_emb, dim=1)
        # we will sample some users to speed up
        n_users = users.size(0)
        idxs = np.random.choice(n_users, min(sample_users, n_users), replace=False)
        hits = 0
        for u in idxs:
            scores = (u_emb[u:u+1] @ v_emb.T).squeeze(0).cpu().numpy()
            topk = np.argsort(-scores)[:K]
            pos = set(user_pos_items[u])
            if len(pos & set(topk)) > 0:
                hits += 1
        return hits / len(idxs)

# -----------------------
# main
# -----------------------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    user_feats, item_feats, user_pos_items = make_synthetic_data(NUM_USERS, NUM_ITEMS,
                                                                 USER_FEAT_DIM, ITEM_FEAT_DIM,
                                                                 POS_PER_USER)

    dataset = SynthPairDataset(user_feats, item_feats, user_pos_items)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    model = DualTowerModel(USER_FEAT_DIM, ITEM_FEAT_DIM, EMBED_DIM).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    print("Start training ...")
    for epoch in range(1, EPOCHS + 1):
        loss = train_one_epoch(model, loader, opt, device)
        r1 = recall_at_k(model, user_feats, item_feats, user_pos_items, K=1, device=device, sample_users=200)
        r10 = recall_at_k(model, user_feats, item_feats, user_pos_items, K=10, device=device, sample_users=200)
        print(f"Epoch {epoch:02d}  loss={loss:.4f}  Recall@1={r1:.4f}  Recall@10={r10:.4f}")

    # 演示：给定一个用户，列出 top-5 推荐 item id（全库搜索）
    model.eval()
    with torch.no_grad():
        u = 0
        u_vec = torch.tensor(user_feats[u:u+1], dtype=torch.float32).to(device)
        u_emb = nn.functional.normalize(model.user_tower(u_vec), dim=1)  # (1, D)
        all_items = torch.tensor(item_feats, dtype=torch.float32).to(device)
        v_emb = nn.functional.normalize(model.item_tower(all_items), dim=1)  # (I, D)
        scores = (u_emb @ v_emb.T).squeeze(0).cpu().numpy()
        top5 = np.argsort(-scores)[:5]
        print("User", u, "top-5 item ids:", top5.tolist(), "ground-truth positives:", user_pos_items[u])

if __name__ == "__main__":
    main()
