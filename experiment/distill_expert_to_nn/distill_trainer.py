"""
蒸馏训练器 — MSE + Ranking Loss

训练流程:
  1. 加载 .npz 数据集，80/20 划分 train/test
  2. 实例化学生网络 (StaticExpert / AdaptiveExpert)
  3. Adam + CosineAnnealing 训练
  4. 每 epoch 评估 MSE, Spearman rank, Assignment agreement
  5. 保存最佳模型
"""

import json
import os
import numpy as np
from pathlib import Path
from typing import Dict, Optional

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader, TensorDataset
    from torch.optim import Adam
    from torch.optim.lr_scheduler import CosineAnnealingLR
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from .target_network import StaticExpert, AdaptiveExpert, create_student, FEATURE_DIM, STATS_DIM


# ============================================================
# Loss 函数
# ============================================================

def ranking_hinge_loss(student_scores: 'torch.Tensor', teacher_scores: 'torch.Tensor',
                       margin: float = 0.1, n_samples: int = 256) -> 'torch.Tensor':
    """
    Pairwise ranking loss: 鼓励学生保持 teacher 的相对排序。

    同一决策步骤内的 pair 之间，teacher 认为 A > B 时，学生也应如此。

    Args:
        student_scores: [N]
        teacher_scores: [N]
        margin: hinge margin
        n_samples: 采样子集大小（控制计算量）
    """
    n = len(teacher_scores)
    if n < 2:
        return torch.tensor(0.0, device=student_scores.device)

    idx = torch.randperm(n, device=student_scores.device)[:min(n, n_samples)]
    s = student_scores[idx]
    t = teacher_scores[idx]

    # pairwise 差分
    s_diff = s.unsqueeze(0) - s.unsqueeze(1)  # [n, n]
    t_diff = t.unsqueeze(0) - t.unsqueeze(1)

    # sign 一致性: teacher 正偏好 → student 也应正
    agree = torch.sign(t_diff) * s_diff
    violation = F.relu(margin - agree)

    # 只统计 teacher 有明确偏好的 pair（避免 trivial pair）
    mask = (torch.abs(t_diff) > 1e-4).float()

    return (violation * mask).sum() / (mask.sum() + 1e-8)


def distillation_loss(student_scores: 'torch.Tensor', teacher_scores: 'torch.Tensor',
                      ranking_weight: float = 0.1) -> 'torch.Tensor':
    """
    蒸馏损失 = MSE + λ * ranking_hinge

    MSE: 分数绝对值拟合
    Ranking: 相对排序保持
    """
    mse = F.mse_loss(student_scores, teacher_scores)
    rloss = ranking_hinge_loss(student_scores, teacher_scores)
    return mse + ranking_weight * rloss


# ============================================================
# 评估指标
# ============================================================

def compute_spearman(student_scores: np.ndarray, teacher_scores: np.ndarray) -> float:
    """Spearman rank correlation (排序一致性)。"""
    try:
        from scipy.stats import spearmanr
        corr, _ = spearmanr(student_scores, teacher_scores)
        return float(corr) if np.isfinite(corr) else 0.0
    except ImportError:
        # 简单 fallback: Pearson on ranks
        n = len(student_scores)
        if n < 2:
            return 0.0
        s_rank = np.argsort(np.argsort(student_scores)).astype(float)
        t_rank = np.argsort(np.argsort(teacher_scores)).astype(float)
        s_rank = (s_rank - s_rank.mean()) / (s_rank.std() + 1e-8)
        t_rank = (t_rank - t_rank.mean()) / (t_rank.std() + 1e-8)
        return float(np.clip(np.mean(s_rank * t_rank), -1, 1))


def compute_assignment_agreement(
    student_scores: np.ndarray, teacher_scores: np.ndarray,
    n_agvs: int, n_tasks: int,
) -> float:
    """
    Assignment agreement rate: 用匈牙利匹配比较两者分配结果一致率。

    student_scores, teacher_scores 都是展平的 [n_agv * n_task]，还原为矩阵后做匹配。
    """
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError:
        return 0.0

    if n_agvs <= 0 or n_tasks <= 0:
        return 1.0

    s_mat = student_scores.reshape(n_agvs, n_tasks)
    t_mat = teacher_scores.reshape(n_agvs, n_tasks)

    # 最大化 preference → 最小化负 preference
    _, s_col = linear_sum_assignment(-s_mat)
    _, t_col = linear_sum_assignment(-t_mat)

    n_match = min(n_agvs, n_tasks)
    agree = sum(1 for i in range(n_match) if s_col[i] == t_col[i])
    return agree / max(n_match, 1)


# ============================================================
# Trainer
# ============================================================

class DistillTrainer:
    """
    蒸馏训练器

    用法:
        trainer = DistillTrainer(student_model, is_adaptive=False)
        metrics = trainer.train(train_data, val_data, n_epochs=100)
        trainer.save("best.pt")
    """

    def __init__(
        self,
        student: nn.Module,
        is_adaptive: bool = False,
        lr: float = 1e-3,
        batch_size: int = 4096,
        device: str = "cpu",
        ranking_weight: float = 0.1,
    ):
        self.student = student.to(device)
        self.is_adaptive = is_adaptive
        self.device = device
        self.batch_size = batch_size
        self.ranking_weight = ranking_weight

        self.optimizer = Adam(student.parameters(), lr=lr)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=100)
        self.best_agreement = -1.0

    def _make_loader(self, data: Dict[str, np.ndarray], shuffle: bool = True) -> DataLoader:
        pair = torch.FloatTensor(data["pair_features"])
        env = torch.FloatTensor(data["env_stats"])
        target = torch.FloatTensor(data["teacher_scores"])

        if self.is_adaptive:
            dataset = TensorDataset(pair, env, target)
        else:
            dataset = TensorDataset(pair, target)

        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle)

    def train_epoch(self, loader: DataLoader) -> float:
        """训练一个 epoch，返回平均 loss。"""
        self.student.train()
        total_loss = 0.0
        n_batches = 0

        for batch in loader:
            if self.is_adaptive:
                pair, env, target = [b.to(self.device) for b in batch]
                pred = self.student(pair, env)
            else:
                pair, target = [b.to(self.device) for b in batch]
                pred = self.student(pair)

            loss = distillation_loss(pred, target, self.ranking_weight)

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.student.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        self.scheduler.step()
        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> Dict[str, float]:
        """评估，返回 {mse, spearman}。"""
        self.student.eval()
        all_pred = []
        all_target = []

        for batch in loader:
            if self.is_adaptive:
                pair, env, target = [b.to(self.device) for b in batch]
                pred = self.student(pair, env)
            else:
                pair, target = [b.to(self.device) for b in batch]
                pred = self.student(pair)

            all_pred.append(pred.cpu().numpy())
            all_target.append(target.cpu().numpy())

        pred_np = np.concatenate(all_pred)
        target_np = np.concatenate(all_target)

        mse = float(np.mean((pred_np - target_np) ** 2))
        spearman = compute_spearman(pred_np, target_np)

        return {"mse": mse, "spearman": spearman}

    def train(
        self,
        train_data: Dict[str, np.ndarray],
        val_data: Dict[str, np.ndarray],
        n_epochs: int = 100,
        save_path: Optional[str] = None,
        verbose: bool = True,
    ) -> Dict[str, list]:
        """
        完整训练流程。

        Returns:
            {"train_loss": [...], "val_mse": [...], "val_spearman": [...]}
        """
        train_loader = self._make_loader(train_data, shuffle=True)
        val_loader = self._make_loader(val_data, shuffle=False)

        history = {"train_loss": [], "val_mse": [], "val_spearman": []}

        for epoch in range(n_epochs):
            train_loss = self.train_epoch(train_loader)
            val_metrics = self.evaluate(val_loader)

            history["train_loss"].append(train_loss)
            history["val_mse"].append(val_metrics["mse"])
            history["val_spearman"].append(val_metrics["spearman"])

            # 保存最佳模型（按 spearman）
            if val_metrics["spearman"] > self.best_agreement:
                self.best_agreement = val_metrics["spearman"]
                if save_path:
                    self.save(save_path)

            if verbose and (epoch + 1) % 10 == 0:
                print(
                    f"  Epoch {epoch+1:>3d}/{n_epochs}  "
                    f"train_loss={train_loss:.4f}  "
                    f"val_mse={val_metrics['mse']:.4f}  "
                    f"val_spearman={val_metrics['spearman']:.4f}  "
                    f"best_spearman={self.best_agreement:.4f}"
                )

        return history

    def save(self, path: str):
        """保存模型权重。"""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        torch.save(self.student.state_dict(), path)

    def save_meta(self, path: str, teacher_name: str, metrics: Dict):
        """保存元信息。"""
        meta = {
            "teacher_name": teacher_name,
            "is_adaptive": self.is_adaptive,
            "best_spearman": self.best_agreement,
            "metrics": {k: float(v) if isinstance(v, (int, float, np.floating)) else v
                        for k, v in metrics.items()},
        }
        with open(path, "w") as f:
            json.dump(meta, f, indent=2)


def split_dataset(data: Dict[str, np.ndarray], val_ratio: float = 0.2,
                  seed: int = 42) -> tuple:
    """划分训练集和验证集。"""
    n = len(data["teacher_scores"])
    rng = np.random.RandomState(seed)
    indices = rng.permutation(n)
    n_val = int(n * val_ratio)

    val_idx = indices[:n_val]
    train_idx = indices[n_val:]

    train_data = {k: v[train_idx] for k, v in data.items()}
    val_data = {k: v[val_idx] for k, v in data.items()}

    return train_data, val_data
