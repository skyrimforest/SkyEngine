"""
蒸馏入口 — CLI 驱动的数据采集 + 训练 + 导出

Usage:
  # 蒸馏所有支持的启发式
  python -m experiment.distill_expert_to_nn.run_distillation --all

  # 蒸馏指定启发式
  python -m experiment.distill_expert_to_nn.run_distillation \
      --assigners coupling_hungarian adaptive_coupling nearest urgency

  # 只采集数据
  python -m experiment.distill_expert_to_nn.run_distillation \
      --collect-only --assigners nearest --episodes 100

  # 只训练（从已有数据）
  python -m experiment.distill_expert_to_nn.run_distillation \
      --train-only --assigners nearest --epochs 200
"""

import argparse
import json
import os
import sys
from pathlib import Path

from .data_collector import (
    collect_dataset,
    load_dataset,
    dataset_stats,
    SUPPORTED_TEACHERS,
)
from .distill_trainer import DistillTrainer, split_dataset
from .target_network import create_student


def run_single(
    assigner_name: str,
    n_episodes: int = 50,
    n_epochs: int = 100,
    lr: float = 1e-3,
    batch_size: int = 4096,
    collect_only: bool = False,
    train_only: bool = False,
    data_dir: str = "experiment/distill_expert_to_nn/data",
    save_dir: str = "experiment/distill_expert_to_nn/checkpoints",
    device: str = "cpu",
    verbose: bool = True,
):
    """对单个 teacher 执行 采集 → 训练 → 保存 流程。"""

    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(save_dir, exist_ok=True)

    data_path = os.path.join(data_dir, f"{assigner_name}.npz")

    # ---- Phase 1: 数据采集 ----
    if not train_only:
        print(f"\n{'='*60}")
        print(f"[{assigner_name}] Phase 1: 数据采集 ({n_episodes} episodes)")
        print(f"{'='*60}")

        data_path = collect_dataset(
            assigner_name=assigner_name,
            n_episodes=n_episodes,
            save_dir=data_dir,
            verbose=verbose,
        )

        # 打印统计
        data = load_dataset(data_path)
        stats = dataset_stats(data)
        print(f"  数据统计: {stats}")

    if collect_only:
        return

    # ---- Phase 2: 训练 ----
    print(f"\n{'='*60}")
    print(f"[{assigner_name}] Phase 2: 蒸馏训练 ({n_epochs} epochs)")
    print(f"{'='*60}")

    data = load_dataset(data_path)
    train_data, val_data = split_dataset(data, val_ratio=0.2)

    print(f"  训练集: {len(train_data['teacher_scores'])} 样本")
    print(f"  验证集: {len(val_data['teacher_scores'])} 样本")

    is_adaptive = (assigner_name == "adaptive_coupling")
    student = create_student(assigner_name)

    trainer = DistillTrainer(
        student=student,
        is_adaptive=is_adaptive,
        lr=lr,
        batch_size=batch_size,
        device=device,
    )

    model_path = os.path.join(save_dir, f"{assigner_name}_best.pt")
    meta_path = os.path.join(save_dir, f"{assigner_name}_meta.json")

    history = trainer.train(
        train_data=train_data,
        val_data=val_data,
        n_epochs=n_epochs,
        save_path=model_path,
        verbose=verbose,
    )

    # 保存元信息
    final_metrics = {
        "final_train_loss": history["train_loss"][-1],
        "final_val_mse": history["val_mse"][-1],
        "final_val_spearman": history["val_spearman"][-1],
        "best_val_spearman": max(history["val_spearman"]),
        "n_train": len(train_data["teacher_scores"]),
        "n_val": len(val_data["teacher_scores"]),
        "n_epochs": n_epochs,
    }
    trainer.save_meta(meta_path, assigner_name, final_metrics)

    print(f"\n[{assigner_name}] 完成:")
    print(f"  最佳 Spearman: {max(history['val_spearman']):.4f}")
    print(f"  模型: {model_path}")
    print(f"  元信息: {meta_path}")


def main():
    parser = argparse.ArgumentParser(description="蒸馏启发式 Assigner 到 NN Expert")

    parser.add_argument(
        "--assigners", nargs="+",
        default=["coupling_hungarian", "adaptive_coupling", "nearest", "urgency"],
        help=f"要蒸馏的启发式列表，可选: {SUPPORTED_TEACHERS}",
    )
    parser.add_argument("--all", action="store_true", help="蒸馏所有支持的启发式")
    parser.add_argument("--episodes", type=int, default=50, help="采集 episode 数")
    parser.add_argument("--epochs", type=int, default=100, help="训练 epoch 数")
    parser.add_argument("--lr", type=float, default=1e-3, help="学习率")
    parser.add_argument("--batch-size", type=int, default=4096, help="批次大小")
    parser.add_argument("--device", type=str, default="cpu", help="训练设备")
    parser.add_argument("--data-dir", type=str,
                        default="experiment/distill_expert_to_nn/data",
                        help="数据保存目录")
    parser.add_argument("--save-dir", type=str,
                        default="experiment/distill_expert_to_nn/checkpoints",
                        help="模型保存目录")
    parser.add_argument("--collect-only", action="store_true", help="只采集数据")
    parser.add_argument("--train-only", action="store_true", help="只训练（跳过采集）")

    args = parser.parse_args()

    assigners = SUPPORTED_TEACHERS if args.all else args.assigners

    for name in assigners:
        if name not in SUPPORTED_TEACHERS:
            print(f"WARNING: 跳过不支持的 teacher '{name}', 可选: {SUPPORTED_TEACHERS}")
            continue

        run_single(
            assigner_name=name,
            n_episodes=args.episodes,
            n_epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            collect_only=args.collect_only,
            train_only=args.train_only,
            data_dir=args.data_dir,
            save_dir=args.save_dir,
            device=args.device,
        )


if __name__ == "__main__":
    main()
