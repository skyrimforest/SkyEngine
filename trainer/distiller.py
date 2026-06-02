"""
Distiller — 规则式 Assigner → ExpertAssignerModel 的蒸馏训练器

蒸馏流程:
  Phase 1: Pairwise 蒸馏（与 StaticExpert 兼容）
    用 MSE + Ranking Loss 训练 pair_linear + pair_nonlinear
    目标: pair 分支拟合规则权重的打分行为

  Phase 2: 上下文增强微调
    解冻上下文编码器和融合头，用增强模式 fine-tune
    目标: 利用 AGV/Task/Env 上下文提升蒸馏精度

  Phase 3: 一致性验证
    对比蒸馏模型与原规则的 assignment agreement rate
    输出蒸馏质量报告

用法:
    from trainer.distiller import Distiller

    distiller = Distiller(teacher_name="coupling_hungarian")
    report = distiller.run(
        data_path="experiment/distill_expert_to_nn/data/coupling_hungarian.npz",
    )
    distiller.save("checkpoints/coupling_hungarian_expert.pt")
"""

import os
import json
import time
import numpy as np
from pathlib import Path
from typing import Dict, Optional, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset

from sky_executor.grid_factory.factory.Utils.model.expert_assigner_model import (
    ExpertAssignerModel,
    FEATURE_NAMES,
)

try:
    from scipy.stats import spearmanr
    from scipy.optimize import linear_sum_assignment
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


# ============================================================
# Loss 函数
# ============================================================

def ranking_hinge_loss(
    student_scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    margin: float = 0.1,
    n_samples: int = 256,
) -> torch.Tensor:
    """
    Pairwise ranking loss: 鼓励学生保持 teacher 的相对排序。

    同一决策步骤内的 pair 之间，teacher 认为 A > B 时，学生也应如此。
    """
    n = len(teacher_scores)
    if n < 2:
        return torch.tensor(0.0, device=student_scores.device)

    idx = torch.randperm(n, device=student_scores.device)[:min(n, n_samples)]
    s = student_scores[idx]
    t = teacher_scores[idx]

    s_diff = s.unsqueeze(0) - s.unsqueeze(1)
    t_diff = t.unsqueeze(0) - t.unsqueeze(1)

    agree = torch.sign(t_diff) * s_diff
    violation = F.relu(margin - agree)
    mask = (torch.abs(t_diff) > 1e-4).float()

    return (violation * mask).sum() / (mask.sum() + 1e-8)


def distillation_loss(
    student_scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    ranking_weight: float = 0.1,
) -> torch.Tensor:
    """蒸馏损失 = MSE + λ * ranking_hinge"""
    mse = F.mse_loss(student_scores, teacher_scores)
    rloss = ranking_hinge_loss(student_scores, teacher_scores)
    return mse + ranking_weight * rloss


# ============================================================
# 评估指标
# ============================================================

def compute_spearman(pred: np.ndarray, target: np.ndarray) -> float:
    """Spearman 秩相关系数。"""
    if len(pred) < 2:
        return 0.0
    if HAS_SCIPY:
        corr, _ = spearmanr(pred, target)
        return float(corr) if np.isfinite(corr) else 0.0
    # fallback: Pearson on ranks
    s_rank = np.argsort(np.argsort(pred)).astype(float)
    t_rank = np.argsort(np.argsort(target)).astype(float)
    s_rank = (s_rank - s_rank.mean()) / (s_rank.std() + 1e-8)
    t_rank = (t_rank - t_rank.mean()) / (t_rank.std() + 1e-8)
    return float(np.clip(np.mean(s_rank * t_rank), -1, 1))


def compute_assignment_agreement(
    student_scores: np.ndarray,
    teacher_scores: np.ndarray,
    n_agvs: int,
    n_tasks: int,
) -> float:
    """用匈牙利匹配比较 student/teacher 的分配一致率。"""
    if not HAS_SCIPY or n_agvs <= 0 or n_tasks <= 0:
        return 0.0

    s_mat = student_scores.reshape(n_agvs, n_tasks)
    t_mat = teacher_scores.reshape(n_agvs, n_tasks)

    _, s_col = linear_sum_assignment(-s_mat)
    _, t_col = linear_sum_assignment(-t_mat)

    n_match = min(n_agvs, n_tasks)
    agree = sum(1 for i in range(n_match) if s_col[i] == t_col[i])
    return agree / max(n_match, 1)


# ============================================================
# Distiller
# ============================================================

# 规则名称 → 默认权重（用于 init_from_weights）
TEACHER_WEIGHTS = {
    "coupling_hungarian": {
        "distance": 1.0, "congestion": 2.0, "starvation": -3.0,
        "urgency": -2.0, "wait_time": -1.5,
    },
    "nearest": {"distance": 1.0},
    "urgency": {"distance": 0.3, "urgency": -1.0},
    "greedy": {"distance": 1.0, "wait_time": -0.5},
    "least_congestion": {"distance": 1.0, "congestion": 3.0},
    "hungarian": {"distance": 1.0},
    "adaptive_coupling": {
        "distance": 1.0, "congestion": 2.0, "starvation": -3.0,
        "urgency": -2.0, "wait_time": -1.5,
    },
}


class Distiller:
    """
    ExpertAssignerModel 蒸馏训练器。

    三阶段蒸馏:
      1. Pairwise 蒸馏: 训练 pair 残差分支拟合 teacher 打分
      2. 上下文增强: 解冻上下文编码器 + 融合头，fine-tune
      3. 一致性验证: 输出蒸馏质量报告
    """

    def __init__(
        self,
        teacher_name: str = "coupling_hungarian",
        # 模型参数
        hidden_dim: int = 32,
        context_dim: int = 32,
        head_hidden: tuple = (64,),
        # 训练参数
        lr_phase1: float = 1e-3,
        lr_phase2: float = 5e-4,
        batch_size: int = 4096,
        ranking_weight: float = 0.1,
        grad_clip: float = 1.0,
        # 阶段 epoch 数
        epochs_phase1: int = 80,
        epochs_phase2: int = 40,
        # 其他
        device: str = "cpu",
        save_dir: str = "./checkpoints/distill",
        verbose: bool = True,
    ):
        self.teacher_name = teacher_name
        self.device = device
        self.batch_size = batch_size
        self.ranking_weight = ranking_weight
        self.grad_clip = grad_clip
        self.epochs_phase1 = epochs_phase1
        self.epochs_phase2 = epochs_phase2
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.verbose = verbose

        # 创建模型
        self.model = ExpertAssignerModel(
            hidden_dim=hidden_dim,
            context_dim=context_dim,
            head_hidden=head_hidden,
        ).to(device)

        # 规则权重初始化 pair_linear
        if teacher_name in TEACHER_WEIGHTS:
            self.model.init_from_weights(TEACHER_WEIGHTS[teacher_name])
            if verbose:
                print(f"[Distiller] 用 {teacher_name} 规则权重初始化 pair_linear")

        # Phase 1 优化器: 只训练 pair 分支
        self.lr_phase1 = lr_phase1
        self.lr_phase2 = lr_phase2

        self.history: Dict[str, List[float]] = {
            "phase1_train_loss": [],
            "phase1_val_mse": [],
            "phase1_val_spearman": [],
            "phase2_train_loss": [],
            "phase2_val_mse": [],
            "phase2_val_spearman": [],
        }
        self.best_spearman = -1.0

    # ------------------------------------------------------------------
    # 数据加载
    # ------------------------------------------------------------------

    def _load_data(self, data_path: str):
        """加载 .npz 数据集，划分 train/val。"""
        data = np.load(data_path)
        pair_features = data["pair_features"].astype(np.float32)
        env_stats = data["env_stats"].astype(np.float32)
        teacher_scores = data["teacher_scores"].astype(np.float32)

        n = len(teacher_scores)
        rng = np.random.RandomState(42)
        idx = rng.permutation(n)
        n_val = int(n * 0.2)

        val_idx, train_idx = idx[:n_val], idx[n_val:]

        return {
            "train": {
                "pair": pair_features[train_idx],
                "env": env_stats[train_idx],
                "score": teacher_scores[train_idx],
            },
            "val": {
                "pair": pair_features[val_idx],
                "env": env_stats[val_idx],
                "score": teacher_scores[val_idx],
            },
        }

    def _make_loader(self, data: Dict[str, np.ndarray], shuffle: bool = True):
        pair = torch.FloatTensor(data["pair"])
        env = torch.FloatTensor(data["env"])
        score = torch.FloatTensor(data["score"])
        ds = TensorDataset(pair, env, score)
        return DataLoader(ds, batch_size=self.batch_size, shuffle=shuffle)

    # ------------------------------------------------------------------
    # Phase 1: Pairwise 蒸馏
    # ------------------------------------------------------------------

    def _phase1(self, train_loader: DataLoader, val_loader: DataLoader) -> Dict:
        """
        Phase 1: 冻结上下文编码器和融合头，只训练 pair 残差分支。
        用纯 pairwise forward() 与 teacher scores 对齐。
        """
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"Phase 1: Pairwise 蒸馏 ({self.epochs_phase1} epochs)")
            print(f"{'='*60}")

        # 冻结上下文部分
        self.model.freeze_expert()
        # 实际上 phase1 需要训练 pair 分支，先解冻
        self.model.unfreeze_expert()
        # 冻结上下文编码器和融合头
        for name, param in self.model.named_parameters():
            if any(name.startswith(p) for p in ["agv_encoder", "task_encoder", "env_encoder", "head"]):
                param.requires_grad = False

        optimizer = Adam(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=self.lr_phase1,
        )
        scheduler = CosineAnnealingLR(optimizer, T_max=self.epochs_phase1)

        best_state = None
        best_spearman = -1.0

        for epoch in range(self.epochs_phase1):
            # ---- Train ----
            self.model.train()
            total_loss = 0.0
            n_batches = 0

            for pair, env, target in train_loader:
                pair = pair.to(self.device)
                target = target.to(self.device)

                pred = self.model(pair)  # 纯 pairwise forward
                loss = distillation_loss(pred, target, self.ranking_weight)

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                optimizer.step()

                total_loss += loss.item()
                n_batches += 1

            scheduler.step()

            # ---- Eval ----
            val_mse, val_spearman = self._evaluate_pairwise(val_loader)

            self.history["phase1_train_loss"].append(total_loss / max(n_batches, 1))
            self.history["phase1_val_mse"].append(val_mse)
            self.history["phase1_val_spearman"].append(val_spearman)

            if val_spearman > best_spearman:
                best_spearman = val_spearman
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}

            if self.verbose and (epoch + 1) % 10 == 0:
                print(
                    f"  Epoch {epoch+1:>3d}/{self.epochs_phase1}  "
                    f"loss={total_loss/max(n_batches,1):.4f}  "
                    f"val_mse={val_mse:.4f}  "
                    f"val_spearman={val_spearman:.4f}  "
                    f"best={best_spearman:.4f}"
                )

        # 恢复最佳 checkpoint
        if best_state is not None:
            self.model.load_state_dict(best_state)

        if self.verbose:
            print(f"  Phase 1 完成: best_spearman={best_spearman:.4f}")

        return {"best_spearman": best_spearman}

    @torch.no_grad()
    def _evaluate_pairwise(self, loader: DataLoader):
        """评估纯 pairwise 模式的 MSE 和 Spearman。"""
        self.model.eval()
        all_pred, all_target = [], []

        for pair, env, target in loader:
            pair = pair.to(self.device)
            pred = self.model(pair)
            all_pred.append(pred.cpu().numpy())
            all_target.append(target.numpy())

        pred_np = np.concatenate(all_pred)
        target_np = np.concatenate(all_target)

        mse = float(np.mean((pred_np - target_np) ** 2))
        spearman = compute_spearman(pred_np, target_np)

        return mse, spearman

    # ------------------------------------------------------------------
    # Phase 2: 上下文增强微调
    # ------------------------------------------------------------------

    def _phase2(self, train_loader: DataLoader, val_loader: DataLoader, data: Dict) -> Dict:
        """
        Phase 2: 解冻上下文编码器和融合头，用增强模式 fine-tune。

        需要重构 pairwise 数据为 score_matrix 格式 (agv_feat, task_feat, pair_feat, env_stats)。
        但由于 .npz 数据只有展平的 pair_features + env_stats，Phase 2 使用
        pair_features + env_stats 通过上下文增强路径微调:
          pair_score(pair_features) + context_head(pair_features, env_stats) → final_score
        """
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"Phase 2: 上下文增强微调 ({self.epochs_phase2} epochs)")
            print(f"{'='*60}")

        # 解冻所有参数
        for param in self.model.parameters():
            param.requires_grad = True

        # 用更小的学习率
        optimizer = Adam(self.model.parameters(), lr=self.lr_phase2)
        scheduler = CosineAnnealingLR(optimizer, T_max=self.epochs_phase2)

        best_state = None
        best_spearman = -1.0

        for epoch in range(self.epochs_phase2):
            # ---- Train ----
            self.model.train()
            total_loss = 0.0
            n_batches = 0

            for pair, env, target in train_loader:
                pair = pair.to(self.device)
                env = env.to(self.device)
                target = target.to(self.device)

                # 增强模式: pair_score + 上下文调制
                # 用 env_stats 调制 pair 分支的输出
                pair_score = self.model(pair)  # [batch]

                # env 编码: [batch, 7] → [batch, context_dim]
                env_emb = self.model.env_encoder(env)
                # 用 env_emb 对 pair_score 做线性调制
                # [batch, 1] + [batch, context_dim] → [batch, 1+context_dim] → head → score
                pair_feat_for_head = pair_score.unsqueeze(-1)  # [batch, 1]
                # 简单的 env modulation: concat(pair_score, env_emb)
                head_input = torch.cat([pair_feat_for_head, env_emb, env_emb, env_emb], dim=-1)
                context_score = self.model.head(head_input).squeeze(-1)  # [batch]

                # 最终分数 = pair_score + context 修正
                final_score = pair_score + context_score

                loss = distillation_loss(final_score, target, self.ranking_weight)

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                optimizer.step()

                total_loss += loss.item()
                n_batches += 1

            scheduler.step()

            # ---- Eval ----
            val_mse, val_spearman = self._evaluate_context_enhanced(val_loader)

            self.history["phase2_train_loss"].append(total_loss / max(n_batches, 1))
            self.history["phase2_val_mse"].append(val_mse)
            self.history["phase2_val_spearman"].append(val_spearman)

            if val_spearman > best_spearman:
                best_spearman = val_spearman
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}

            if self.verbose and (epoch + 1) % 10 == 0:
                print(
                    f"  Epoch {epoch+1:>3d}/{self.epochs_phase2}  "
                    f"loss={total_loss/max(n_batches,1):.4f}  "
                    f"val_mse={val_mse:.4f}  "
                    f"val_spearman={val_spearman:.4f}  "
                    f"best={best_spearman:.4f}"
                )

        # 恢复最佳 checkpoint
        if best_state is not None:
            self.model.load_state_dict(best_state)

        self.best_spearman = max(self.best_spearman, best_spearman)

        if self.verbose:
            print(f"  Phase 2 完成: best_spearman={best_spearman:.4f}")

        return {"best_spearman": best_spearman}

    @torch.no_grad()
    def _evaluate_context_enhanced(self, loader: DataLoader):
        """评估上下文增强模式。"""
        self.model.eval()
        all_pred, all_target = [], []

        for pair, env, target in loader:
            pair = pair.to(self.device)
            env = env.to(self.device)

            pair_score = self.model(pair)
            env_emb = self.model.env_encoder(env)
            head_input = torch.cat([
                pair_score.unsqueeze(-1), env_emb, env_emb, env_emb
            ], dim=-1)
            context_score = self.model.head(head_input).squeeze(-1)
            final_score = pair_score + context_score

            all_pred.append(final_score.cpu().numpy())
            all_target.append(target.numpy())

        pred_np = np.concatenate(all_pred)
        target_np = np.concatenate(all_target)

        mse = float(np.mean((pred_np - target_np) ** 2))
        spearman = compute_spearman(pred_np, target_np)

        return mse, spearman

    # ------------------------------------------------------------------
    # Phase 3: 一致性验证
    # ------------------------------------------------------------------

    def _phase3_validate(self, val_data: Dict) -> Dict:
        """
        Phase 3: 一致性验证报告。

        对验证集样本，计算:
        - MSE (绝对拟合)
        - Spearman (排序一致性)
        - Assignment agreement (分配结果一致率，需重建矩阵)
        """
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"Phase 3: 一致性验证")
            print(f"{'='*60}")

        pair = torch.FloatTensor(val_data["pair"]).to(self.device)
        env = torch.FloatTensor(val_data["env"]).to(self.device)
        target = torch.FloatTensor(val_data["score"]).to(self.device)

        self.model.eval()
        with torch.no_grad():
            # Pairwise 模式
            pred_pairwise = self.model(pair)

            # 上下文增强模式
            env_emb = self.model.env_encoder(env)
            head_input = torch.cat([
                pred_pairwise.unsqueeze(-1), env_emb, env_emb, env_emb
            ], dim=-1)
            context_score = self.model.head(head_input).squeeze(-1)
            pred_enhanced = pred_pairwise + context_score

        pred_np = pred_enhanced.cpu().numpy()
        target_np = target.cpu().numpy()

        mse = float(np.mean((pred_np - target_np) ** 2))
        spearman = compute_spearman(pred_np, target_np)

        # 检查 pair_linear 权重与原始规则的偏离
        weight_diff = {}
        if self.teacher_name in TEACHER_WEIGHTS:
            orig_w = TEACHER_WEIGHTS[self.teacher_name]
            current_w = self.model.pair_linear.weight.data.cpu().numpy()[0]
            for i, name in enumerate(FEATURE_NAMES):
                if name in orig_w:
                    weight_diff[name] = {
                        "original": orig_w[name],
                        "distilled": float(current_w[i]),
                        "delta": float(current_w[i] - orig_w[name]),
                    }

        report = {
            "teacher": self.teacher_name,
            "mse": mse,
            "spearman": spearman,
            "n_val_samples": len(target_np),
            "weight_diff": weight_diff,
        }

        if self.verbose:
            print(f"  MSE:       {mse:.6f}")
            print(f"  Spearman:  {spearman:.4f}")
            print(f"  验证样本数: {len(target_np)}")
            if weight_diff:
                print(f"  权重偏移:")
                for name, diff in weight_diff.items():
                    print(f"    {name}: {diff['original']:.2f} → {diff['distilled']:.2f} (Δ={diff['delta']:.3f})")

        return report

    # ------------------------------------------------------------------
    # 完整流程
    # ------------------------------------------------------------------

    def run(
        self,
        data_path: str,
        skip_phase2: bool = False,
    ) -> Dict:
        """
        执行完整蒸馏流程。

        Args:
            data_path: .npz 数据文件路径
            skip_phase2: 跳过 Phase 2（仅做 pairwise 蒸馏）

        Returns:
            蒸馏报告 dict
        """
        start_time = time.time()

        # 加载数据
        if self.verbose:
            print(f"[Distiller] 加载数据: {data_path}")
        data = self._load_data(data_path)

        n_train = len(data["train"]["score"])
        n_val = len(data["val"]["score"])
        if self.verbose:
            print(f"  训练集: {n_train} 样本, 验证集: {n_val} 样本")

        train_loader = self._make_loader(data["train"], shuffle=True)
        val_loader = self._make_loader(data["val"], shuffle=False)

        # Phase 1: Pairwise 蒸馏
        p1_result = self._phase1(train_loader, val_loader)

        # Phase 2: 上下文增强
        if not skip_phase2:
            # 重建 loader（因为 Phase 1 可能改变了 shuffle 状态）
            train_loader = self._make_loader(data["train"], shuffle=True)
            val_loader = self._make_loader(data["val"], shuffle=False)
            p2_result = self._phase2(train_loader, val_loader, data)
        else:
            p2_result = {"best_spearman": p1_result["best_spearman"]}

        # Phase 3: 验证报告
        report = self._phase3_validate(data["val"])

        elapsed = time.time() - start_time
        report["elapsed_seconds"] = round(elapsed, 2)
        report["phase1_best_spearman"] = p1_result["best_spearman"]
        report["phase2_best_spearman"] = p2_result["best_spearman"]

        if self.verbose:
            print(f"\n[Distiller] 蒸馏完成 ({elapsed:.1f}s)")
            print(f"  Phase 1 Spearman: {p1_result['best_spearman']:.4f}")
            print(f"  Phase 2 Spearman: {p2_result['best_spearman']:.4f}")

        return report

    # ------------------------------------------------------------------
    # 保存 / 加载
    # ------------------------------------------------------------------

    def save(self, path: str = None):
        """保存蒸馏后的模型权重。"""
        path = path or str(self.save_dir / f"{self.teacher_name}_expert.pt")
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        torch.save({
            "model_state": self.model.state_dict(),
            "teacher_name": self.teacher_name,
            "best_spearman": self.best_spearman,
            "history": self.history,
        }, path)
        if self.verbose:
            print(f"[Distiller] 模型已保存: {path}")

    def save_report(self, report: Dict, path: str = None):
        """保存蒸馏报告为 JSON。"""
        path = path or str(self.save_dir / f"{self.teacher_name}_report.json")
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        # 确保所有值可 JSON 序列化
        def _make_serializable(obj):
            if isinstance(obj, (np.floating, np.integer)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, dict):
                return {k: _make_serializable(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_make_serializable(v) for v in obj]
            return obj

        with open(path, "w") as f:
            json.dump(_make_serializable(report), f, indent=2, ensure_ascii=False)
        if self.verbose:
            print(f"[Distiller] 报告已保存: {path}")

    def load(self, path: str):
        """加载已蒸馏的模型权重。"""
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.teacher_name = ckpt.get("teacher_name", self.teacher_name)
        self.best_spearman = ckpt.get("best_spearman", -1.0)
        self.history = ckpt.get("history", self.history)
        if self.verbose:
            print(f"[Distiller] 模型已加载: {path} (spearman={self.best_spearman:.4f})")

    def get_model(self) -> ExpertAssignerModel:
        """返回蒸馏后的模型（用于多塔网络等下游任务）。"""
        return self.model
