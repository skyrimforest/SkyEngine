"""
MoE-PPO 训练脚本入口

使用方法:
  python -m experiment.moe_ppo.train --episodes 100

或:
  python experiment/moe_ppo/train.py --episodes 100
"""

import argparse
import sys
import time
from pathlib import Path

# 确保可以 import sky_executor
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def parse_args():
    parser = argparse.ArgumentParser(description="MoE-PPO Assigner Training")

    # 基础参数
    parser.add_argument("--episodes", type=int, default=100, help="训练 episode 数")
    parser.add_argument("--max_steps", type=int, default=500, help="每 episode 最大步数")

    # PPO 参数
    parser.add_argument("--ppo_epochs", type=int, default=4, help="每次收集后 PPO 更新轮数")
    parser.add_argument("--mini_batch_size", type=int, default=32, help="PPO mini-batch 大小")
    parser.add_argument("--gamma", type=float, default=0.99, help="折扣因子")
    parser.add_argument("--gae_lambda", type=float, default=0.95, help="GAE λ")
    parser.add_argument("--clip_epsilon", type=float, default=0.2, help="PPO clip 范围 ε")

    # 探索参数
    parser.add_argument("--noise_std", type=float, default=0.5, help="初始探索噪声")
    parser.add_argument("--noise_std_end", type=float, default=0.1, help="最终探索噪声")
    parser.add_argument("--noise_std_decay", type=float, default=0.995, help="噪声衰减率")

    # 优化参数
    parser.add_argument("--lr_gating", type=float, default=3e-4, help="门控网络学习率")
    parser.add_argument("--lr_value", type=float, default=1e-3, help="价值网络学习率")
    parser.add_argument("--grad_clip", type=float, default=0.5, help="梯度裁剪")

    # Loss 系数
    parser.add_argument("--value_coef", type=float, default=0.5, help="Value loss 系数")
    parser.add_argument("--entropy_coef", type=float, default=0.01, help="Entropy bonus 系数")

    # 其他
    parser.add_argument("--device", type=str, default="cpu", help="训练设备")
    parser.add_argument("--save_dir", type=str, default="./moe_ppo_checkpoints")
    parser.add_argument("--save_every", type=int, default=10, help="每 N 个 episode 保存一次")

    return parser.parse_args()


def create_env_and_coordinator():
    """
    创建训练环境和基础 Coordinator。
    """
    from sky_executor.grid_factory.factory.grid_factory_env import GridFactoryEnv
    from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator

    env = GridFactoryEnv()

    coordinator = Coordinator(
        job_solver="http",
        route_solver="http",
        assigner="random",
    )

    return env, coordinator


def main():
    args = parse_args()

    print("=" * 60)
    print("MoE-PPO Assigner Training")
    print("=" * 60)
    print(f"Episodes:       {args.episodes}")
    print(f"PPO epochs:     {args.ppo_epochs}")
    print(f"Mini-batch:     {args.mini_batch_size}")
    print(f"γ (gamma):      {args.gamma}")
    print(f"λ (GAE):        {args.gae_lambda}")
    print(f"ε (clip):       {args.clip_epsilon}")
    print(f"Noise:          {args.noise_std} → {args.noise_std_end} (decay={args.noise_std_decay})")
    print(f"LR gating:      {args.lr_gating}")
    print(f"LR value:       {args.lr_value}")
    print(f"Value coef:     {args.value_coef}")
    print(f"Entropy coef:   {args.entropy_coef}")
    print(f"Device:         {args.device}")
    print(f"Save dir:       {args.save_dir}")
    print()

    # 导入训练器
    from experiment.moe_ppo.trainer import MoEPPOTrainer

    trainer = MoEPPOTrainer(
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_epsilon=args.clip_epsilon,
        ppo_epochs=args.ppo_epochs,
        mini_batch_size=args.mini_batch_size,
        noise_std_start=args.noise_std,
        noise_std_end=args.noise_std_end,
        noise_std_decay=args.noise_std_decay,
        lr_gating=args.lr_gating,
        lr_value=args.lr_value,
        grad_clip=args.grad_clip,
        value_coef=args.value_coef,
        entropy_coef=args.entropy_coef,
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
            f"P-Loss: {stats['policy_loss']:+.4f} | "
            f"V-Loss: {stats['value_loss']:.4f} | "
            f"Reward: {stats['total_reward']:+.4f} | "
            f"Entropy: {stats['entropy']:.4f} | "
            f"Noise: {stats['noise_std']:.3f} | "
            f"Decisions: {stats['n_decisions']} | "
            f"Gate: [{gating_str}] | "
            f"Time: {elapsed:.1f}s"
        )

        # 保存最佳模型
        if stats['total_reward'] > best_reward:
            best_reward = stats['total_reward']
            trainer.save(str(Path(args.save_dir) / "best_model.pt"))

        # 定期保存
        if ep % args.save_every == 0:
            trainer.save(str(Path(args.save_dir) / f"checkpoint_ep{ep}.pt"))

            # 打印专家权重变化
            snapshot = trainer.get_expert_weights_snapshot()
            print("  Expert weights:")
            for name, weights in snapshot.items():
                print(f"    {name}: {[f'{w:.3f}' for w in weights]}")

    # 训练结束
    trainer.save(str(Path(args.save_dir) / "final_model.pt"))
    trainer.export_numpy(str(Path(args.save_dir) / "final_model_numpy.npz"))

    print()
    print("--- Training Complete ---")
    print(f"Best reward: {best_reward:.4f}")
    print(f"Models saved in: {args.save_dir}")


if __name__ == "__main__":
    main()
