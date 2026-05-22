#!/usr/bin/env python3
"""
GRPO Assigner 训练脚本

在 SkyEngine 仿真环境中训练学习型 Assigner。

用法:
  python train_grpo.py --episodes 100 --save-dir ./grpo_checkpoints
  python train_grpo.py --resume ./grpo_checkpoints/model.pt

训练场景: 多种 FJSP × MAPF 组合轮训，增强泛化能力。
"""

import argparse
import os
import sys
import json
from pathlib import Path
from datetime import datetime

# 确保项目根目录在 sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pogema import GridConfig

from sky_executor.grid_factory.factory.Utils.structure import MachineConfig, JobConfig
from sky_executor.grid_factory.factory.grid_factory_env import GridFactoryEnv
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator
from sky_executor.grid_factory.factory.Component.Assigner.learned_assigner.grpo_trainer import GRPOTrainer


def create_env(fjsp_instance: str = "J10P5M6.json", mapf_instance: str = None,
               num_agv: int = 8, seed: int = 42):
    """创建训练环境"""
    # 复用 run.py 的创建逻辑
    from run import create_env_from_instance

    os.environ["NUM_AGV"] = str(num_agv)
    os.environ["SEED"] = str(seed)

    if mapf_instance is None:
        mapf_instance = "medium-mazes-seed-0000@10-medium-mazes-part1.yaml"

    env = create_env_from_instance(fjsp_instance, mapf_instance, random_target=False)
    return env


def train(args):
    """主训练循环"""
    print("=" * 60)
    print("GRPO Assigner Training")
    print("=" * 60)

    # 训练配置
    trainer = GRPOTrainer(
        hidden=args.hidden,
        temperature=args.temperature,
        k_samples=args.k_samples,
        rollout_steps=args.rollout_steps,
        clip_ratio=args.clip_ratio,
        lr=args.lr,
        save_dir=args.save_dir,
        device=args.device,
    )

    if args.resume:
        trainer.load(args.resume)

    # 训练场景
    fjsp_instances = ["J10P5M6.json"]
    seeds = list(range(args.episodes))

    # 日志
    log_path = Path(args.save_dir) / "training_log.json"

    print(f"\nConfig:")
    print(f"  Episodes: {args.episodes}")
    print(f"  K samples: {args.k_samples}")
    print(f"  Rollout steps: {args.rollout_steps}")
    print(f"  LR: {args.lr}")
    print(f"  Hidden: {args.hidden}")
    print(f"  Device: {args.device}")
    print(f"  Save dir: {args.save_dir}")
    print()

    best_reward = float('-inf')
    all_stats = []

    for ep in range(args.episodes):
        seed = seeds[ep % len(seeds)]
        fjsp_inst = fjsp_instances[ep % len(fjsp_instances)]

        print(f"\n--- Episode {ep + 1}/{args.episodes} (seed={seed}, fjsp={fjsp_inst}) ---")

        # 创建环境
        env = create_env(fjsp_instance=fjsp_inst, num_agv=args.num_agv, seed=seed)
        obs, info = env.reset()

        # 基础 Coordinator (用 nearest assigner 作为 baseline)
        coordinator = Coordinator(
            job_solver="greedy",
            route_solver="astar",
            assigner="nearest",
        )

        # 训练一个 episode
        stats = trainer.train_episode(env, coordinator, max_steps=args.max_steps)

        all_stats.append({
            "episode": ep + 1,
            "seed": seed,
            "fjsp_instance": fjsp_inst,
            **{k: v for k, v in stats.items() if not isinstance(v, dict)},
        })

        print(f"  Loss: {stats['loss']:.4f}  Avg Reward: {stats['avg_reward']:.4f}  "
              f"Decisions: {stats['n_decisions']}")

        if stats.get("final_metrics"):
            fm = stats["final_metrics"]
            print(f"  Makespan: {fm.get('completed_makespan', 'N/A')}  "
                  f"Delay: {fm.get('transport_delay_ratio', 'N/A'):.3f}  "
                  f"Util: {fm.get('agv_loaded_utilization', 'N/A'):.3f}")

        # 保存最佳模型
        if stats['avg_reward'] > best_reward:
            best_reward = stats['avg_reward']
            trainer.save(str(Path(args.save_dir) / "best_model.pt"))

        # 定期保存
        if (ep + 1) % args.save_interval == 0:
            trainer.save(str(Path(args.save_dir) / f"checkpoint_ep{ep + 1}.pt"))

            # 保存日志
            with open(log_path, "w") as f:
                json.dump(all_stats, f, indent=2)
            print(f"  Log saved to {log_path}")

    # 最终保存
    trainer.save(str(Path(args.save_dir) / "final_model.pt"))
    with open(log_path, "w") as f:
        json.dump(all_stats, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"Training complete. {args.episodes} episodes.")
    print(f"Best reward: {best_reward:.4f}")
    print(f"Models saved to: {args.save_dir}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GRPO Assigner Training")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--k-samples", type=int, default=4)
    parser.add_argument("--rollout-steps", type=int, default=20)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--clip-ratio", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-agv", type=int, default=8)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--save-dir", type=str, default="./grpo_checkpoints")
    parser.add_argument("--save-interval", type=int, default=10)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    train(args)
