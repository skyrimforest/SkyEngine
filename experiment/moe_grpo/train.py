"""
MoE-GRPO 训练脚本入口

使用方法:
  python -m experiment.moe_grpo.train --episodes 100 --k 4

或:
  python experiment/moe_grpo/train.py --episodes 100
"""

import argparse
import sys
import time
from pathlib import Path

# 确保可以 import sky_executor
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def parse_args():
    parser = argparse.ArgumentParser(description="MoE-GRPO Assigner Training")
    parser.add_argument("--episodes", type=int, default=100, help="训练 episode 数")
    parser.add_argument("--k", type=int, default=4, help="GRPO 采样数")
    parser.add_argument("--rollout", type=int, default=20, help="每方案的 rollout 步数")
    parser.add_argument("--lr_gating", type=float, default=3e-4, help="门控网络学习率")
    parser.add_argument("--lr_expert", type=float, default=1e-3, help="专家网络学习率")
    parser.add_argument("--device", type=str, default="cpu", help="训练设备")
    parser.add_argument("--save_dir", type=str, default="./moe_grpo_checkpoints")
    parser.add_argument("--save_every", type=int, default=10, help="每 N 个 episode 保存一次")
    parser.add_argument("--max_steps", type=int, default=500, help="每 episode 最大步数")
    return parser.parse_args()


def create_env_and_coordinator():
    """
    创建训练环境和基础 Coordinator。

    Returns:
        env, coordinator
    """
    from sky_executor.grid_factory.factory.grid_factory_env import GridFactoryEnv
    from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator

    env = GridFactoryEnv(
        # 使用默认配置，或从环境变量读取
        # config_path=...,
    )

    coordinator = Coordinator(
        job_solver="http",      # 通过 HTTP 调用 FJSP
        route_solver="http",    # 通过 HTTP 调用 MAPF
        assigner="random",      # 默认用 random，MoE-GRPO 会覆盖 assign 决策
    )

    return env, coordinator


def main():
    args = parse_args()

    print("=" * 60)
    print("MoE-GRPO Assigner Training")
    print("=" * 60)
    print(f"Episodes:    {args.episodes}")
    print(f"K samples:   {args.k}")
    print(f"Rollout:     {args.rollout}")
    print(f"LR gating:   {args.lr_gating}")
    print(f"LR expert:   {args.lr_expert}")
    print(f"Device:      {args.device}")
    print(f"Save dir:    {args.save_dir}")
    print()

    # 导入训练器
    from experiment.moe_grpo.trainer import MoEGRPOTrainer

    trainer = MoEGRPOTrainer(
        k_samples=args.k,
        rollout_steps=args.rollout,
        lr_gating=args.lr_gating,
        lr_expert=args.lr_expert,
        device=args.device,
        save_dir=args.save_dir,
    )

    # 打印专家初始化状态
    print("--- Expert Initialization ---")
    snapshot = trainer.get_expert_weights_snapshot()
    for name, weights in snapshot.items():
        print(f"  {name}: {[f'{w:.2f}' for w in weights]}")
    print()

    # 创建环境
    env, coordinator = create_env_and_coordinator()

    # 训练循环
    print("--- Training Start ---")
    best_reward = float('-inf')

    for ep in range(1, args.episodes + 1):
        t0 = time.time()

        # TODO: 每个 episode 可随机选择不同的场景配置
        stats = trainer.train_episode(env, coordinator, max_steps=args.max_steps)

        elapsed = time.time() - t0

        # 打印进度
        gating_w = trainer.get_gating_weights(
            trainer.feature_extractor.extract(
                {"agents": [], "machines": [], "pending_transfers": [], "env_timeline": 0}
            )["env_stats"]
        )
        gating_str = ", ".join([f"{w:.2f}" for w in gating_w])

        print(
            f"Ep {ep:3d}/{args.episodes} | "
            f"Loss: {stats['loss']:+.4f} | "
            f"Reward: {stats['avg_reward']:+.4f} | "
            f"Decisions: {stats['n_decisions']} | "
            f"Tau: {stats['tau']:.3f} | "
            f"Gate: [{gating_str}] | "
            f"Time: {elapsed:.1f}s"
        )

        # 保存最佳模型
        if stats['avg_reward'] > best_reward:
            best_reward = stats['avg_reward']
            trainer.save(str(Path(args.save_dir) / "best_model.pt"))

        # 定期保存
        if ep % args.save_every == 0:
            trainer.save(str(Path(args.save_dir) / f"checkpoint_ep{ep}.pt"))

            # 打印专家权重变化
            snapshot = trainer.get_expert_weights_snapshot()
            print("  Expert weights:")
            for name, weights in snapshot.items():
                print(f"    {name}: {[f'{w:.3f}' for w in weights]}")

    # 训练结束，保存最终模型和 numpy 参数
    trainer.save(str(Path(args.save_dir) / "final_model.pt"))
    trainer.export_numpy(str(Path(args.save_dir) / "final_model_numpy.npz"))

    print()
    print("--- Training Complete ---")
    print(f"Best reward: {best_reward:.4f}")
    print(f"Models saved in: {args.save_dir}")


if __name__ == "__main__":
    main()
