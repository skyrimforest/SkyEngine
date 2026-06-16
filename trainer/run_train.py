#!/usr/bin/env python3
"""
SkyEngine RL Assigner 训练入口

用法:
    python -m trainer.run_train --algorithm grpo --model tower --episodes 50
    python -m trainer.run_train --algorithm ppo --model tower --episodes 100 --device cuda
    python -m trainer.run_train --resume ./checkpoints/grpo/model.pt

支持的算法: reinforce, ppo, grpo, dqn
支持的模型: tower, plain, expert
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from datetime import datetime

# 确保项目根目录在 sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# FJSP / MAPF 默认实例
DEFAULT_FJSP = "J10P5M6.json"
DEFAULT_MAPF = "medium-mazes-seed-0000@10-medium-mazes-part1.yaml"


def create_env(fjsp_instance=None, mapf_instance=None, num_agv=4, seed=42):
    """创建 GridFactoryEnv"""
    from run import create_env_from_instance

    os.environ["NUM_AGV"] = str(num_agv)
    os.environ["SEED"] = str(seed)
    os.environ["NUM_EPOCH"] = os.environ.get("NUM_EPOCH", "512")

    # 推断 obs_type (与 run.py 一致)
    obs_type = os.getenv("OBS_TYPE", None)
    if obs_type is None:
        if os.getenv("SOLVER_ROUTE", "astar") == "http":
            mapf_image = os.getenv("MAPF_IMAGE", "")
            obs_type = "MAPF" if "gpt" in mapf_image.lower() else "default"
        else:
            obs_type = "default"

    return create_env_from_instance(
        fjsp_instance=fjsp_instance or DEFAULT_FJSP,
        mapf_instance=mapf_instance or DEFAULT_MAPF,
        random_target=False,
        obs_type=obs_type,
    )


# ── Eval: 确定性策略评估 ──

def evaluate(trainer, env, coordinator, max_steps=512):
    """
    用确定性策略 (argmax) 跑一个 episode，返回 eval 指标。
    临时关闭探索 (tau→0 / epsilon→0)。
    """
    import torch
    import numpy as np

    # 保存原始探索参数
    orig_tau = getattr(trainer, 'tau', None)
    orig_eps = getattr(trainer, 'epsilon', None)

    # 关闭探索
    if hasattr(trainer, 'tau'):
        trainer.tau = 1e-8
    if hasattr(trainer, 'epsilon'):
        trainer.epsilon = 0.0

    trainer.model.eval()

    obs, info = env.reset()
    total_reward = 0.0
    n_decisions = 0

    for step in range(max_steps):
        task_obs = obs.get("task_observation", {})
        agents = task_obs.get("agents", [])
        transfers = task_obs.get("pending_transfers", [])
        idle_agents = [a for a in agents if a.current_task is None]

        if not idle_agents or not transfers:
            actions = coordinator.decide(obs)
            obs, _, terminations, _, infos = env.step(actions)
            total_reward += infos.get("metrics_reward", 0.0)
            if terminations.get("job_done"):
                break
            continue

        # 特征提取 → 模型推理 (argmax, 无采样)
        raw_result = trainer.feature_extractor.extract_raw(task_obs)
        nn_input = trainer.feature_extractor._translate_feature_to_nn_input(raw_result)
        n_idle = nn_input["n_idle"]
        n_task = nn_input["n_task"]

        if n_idle == 0 or n_task == 0:
            actions = coordinator.decide(obs)
            obs, _, terminations, _, infos = env.step(actions)
            total_reward += infos.get("metrics_reward", 0.0)
            if terminations.get("job_done"):
                break
            continue

        agv_feat = nn_input["agv_feat"].to(trainer.device)
        task_feat = nn_input["task_feat"].to(trainer.device)
        pair_feat = nn_input["pair_feat"].to(trainer.device)
        env_stats = nn_input["env_stats"].to(trainer.device)
        pair_mask = nn_input["pair_mask"].to(trainer.device)

        with torch.no_grad():
            if hasattr(trainer.model, 'backbone'):
                # PPOValueHead
                score_matrix, _ = trainer.model(agv_feat, task_feat, pair_feat, env_stats, pair_mask=pair_mask)
            else:
                score_matrix = trainer.model.score_matrix(agv_feat, task_feat, pair_feat, env_stats, pair_mask=pair_mask)

        # Argmax 贪心分配
        assignment = [-1] * n_idle
        used = set()
        for i in range(n_idle):
            row = score_matrix[i]
            for j in range(n_task):
                if j in used:
                    row[j] = float('-inf')
            best_j = torch.argmax(row).item()
            if row[best_j] > float('-inf'):
                assignment[i] = best_j
                used.add(best_j)
        n_decisions += 1

        # 转为 env 格式
        assign_actions = _assignment_to_actions(
            assignment, nn_input["idle_agents"], nn_input["transfers"], agents,
        )
        job_decision = coordinator.job_solver.plan(obs.get("job_observation", {}))
        route_decision = coordinator.route_solver.plan(obs.get("agent_observation", {}))
        actions = {
            "job_actions": job_decision,
            "agent_actions": route_decision,
            "assign_actions": assign_actions,
        }

        obs, _, terminations, _, infos = env.step(actions)
        total_reward += infos.get("metrics_reward", 0.0)
        if terminations.get("job_done"):
            break

    # 恢复探索参数
    if orig_tau is not None:
        trainer.tau = orig_tau
    if orig_eps is not None:
        trainer.epsilon = orig_eps
    trainer.model.train()

    summary = env.metrics_hub.get_episode_summary()
    return {
        "reward": total_reward,
        "n_decisions": n_decisions,
        **{k: v for k, v in summary.items() if isinstance(v, (int, float, str, bool))},
    }


def _assignment_to_actions(assignment, idle_agents, transfers, all_agents):
    assignments = {a.id: None for a in all_agents}
    used = set()
    for i, j in enumerate(assignment):
        if j >= 0 and j not in used:
            assignments[idle_agents[i].id] = transfers[j]
            used.add(j)
    remaining = [t for idx, t in enumerate(transfers) if idx not in used]
    return {"assignments": assignments, "pending_transfers": remaining}


# ── LR Scheduling ──

def create_lr_scheduler(optimizer, algorithm, total_episodes, schedule="constant"):
    """创建学习率调度器"""
    if schedule == "constant" or total_episodes <= 0:
        return None
    import torch
    if schedule == "linear":
        # 线性衰减到 0
        lambda_fn = lambda ep: max(1.0 - ep / total_episodes, 0.01)
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda_fn)
    elif schedule == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_episodes, eta_min=1e-6)
    return None


# ── 主训练循环 ──

def train(args):
    from trainer import create_trainer
    from trainer.training_logger import TrainingLogger
    from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator

    # ---- 输出目录 ----
    if args.save_dir is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.save_dir = f"./checkpoints/{args.algorithm}_{args.model}_{ts}"
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # ---- Logger ----
    logger = TrainingLogger(str(save_dir))

    # ---- 创建 trainer ----
    trainer_kwargs = {"lr": args.lr, "device": args.device, "logger": logger}

    if args.algorithm == "grpo":
        trainer_kwargs.update({
            "k_samples": args.k_samples,
            "rollout_steps": args.rollout_steps,
            "tau": args.temperature,
        })
    elif args.algorithm == "ppo":
        trainer_kwargs.update({
            "ppo_epochs": args.ppo_epochs,
            "tau": args.temperature,
        })
    elif args.algorithm == "reinforce":
        trainer_kwargs.update({
            "tau": args.temperature,
        })
    elif args.algorithm == "dqn":
        trainer_kwargs.update({
            "epsilon_start": args.epsilon,
            "batch_size": args.batch_size,
        })

    trainer = create_trainer(
        algorithm=args.algorithm,
        model_name=args.model,
        trainer_kwargs=trainer_kwargs,
    )

    # ---- LR scheduler ----
    lr_scheduler = create_lr_scheduler(
        trainer.optimizer, args.algorithm, args.episodes, args.lr_schedule,
    )

    # ---- resume ----
    if args.resume:
        trainer.load(args.resume)
        print(f"[Train] Resumed from {args.resume}")

    # ---- 打印配置 ----
    print("=" * 60)
    print(f"SkyEngine RL Training — {args.algorithm.upper()} + {args.model}")
    print("=" * 60)
    print(f"  Episodes:      {args.episodes}")
    print(f"  Max steps:     {args.max_steps}")
    print(f"  Num AGV:       {args.num_agv}")
    print(f"  FJSP:          {args.fjsp}")
    print(f"  MAPF:          {args.mapf}")
    print(f"  Device:        {args.device}")
    print(f"  LR:            {args.lr}  schedule: {args.lr_schedule}")
    print(f"  Eval interval: {args.eval_interval}")
    print(f"  Save dir:      {save_dir}")
    print()

    # ---- HTTP 服务热身 ----
    if args.job_solver == "http" or args.route_solver == "http":
        import requests as _req
        def _wait_for_service(name, url, max_wait=120):
            health_url = url.rstrip("/") + "/health"
            deadline = time.time() + max_wait
            while time.time() < deadline:
                try:
                    resp = _req.get(health_url, timeout=5)
                    if resp.status_code == 200:
                        print(f"[Warmup] {name} is ready ({url})")
                        return True
                except Exception:
                    pass
                remaining = int(deadline - time.time())
                print(f"[Warmup] Waiting for {name} ({url})... {remaining}s remaining")
                time.sleep(2)
            print(f"[Warmup] WARNING: {name} ({url}) did not become ready within {max_wait}s")
            return False
        if args.job_solver == "http":
            _wait_for_service("FJSP", os.getenv("FJSP_SERVICE_URL", "http://fjsp:8002"))
        if args.route_solver == "http":
            _wait_for_service("MAPF", os.getenv("MAPF_SERVICE_URL", "http://mapf:8001"))

    # ---- 训练循环 ----
    best_reward = float('-inf')
    t_start = time.time()

    for ep in range(args.episodes):
        seed = args.seed + ep
        ep_start = time.time()

        # 创建环境 + coordinator
        env = create_env(
            fjsp_instance=args.fjsp,
            mapf_instance=args.mapf,
            num_agv=args.num_agv,
            seed=seed,
        )
        coordinator = Coordinator(
            job_solver=args.job_solver,
            route_solver=args.route_solver,
            assigner=args.assigner,
        )

        # 训练一个 episode
        stats = trainer.train_episode(env, coordinator, max_steps=args.max_steps)

        # 收集领域指标
        summary = env.metrics_hub.get_episode_summary()
        stats["final_metrics"] = summary

        # LR step
        if lr_scheduler is not None:
            lr_scheduler.step()

        ep_time = time.time() - ep_start

        # ---- Eval ----
        if (ep + 1) % args.eval_interval == 0:
            eval_env = create_env(
                fjsp_instance=args.fjsp,
                mapf_instance=args.mapf,
                num_agv=args.num_agv,
                seed=args.seed + args.episodes + ep,  # 不同 seed
            )
            eval_coordinator = Coordinator(
                job_solver=args.job_solver,
                route_solver=args.route_solver,
                assigner=args.assigner,
            )
            eval_metrics = evaluate(trainer, eval_env, eval_coordinator, max_steps=args.max_steps)
            logger.log_eval(ep + 1, eval_metrics)
            stats["eval"] = eval_metrics

        # ---- 打印 ----
        loss_str = f"{stats.get('loss', 0):.4f}"
        ep_reward = stats.get('avg_reward', stats.get('episode_reward', 0))
        n_dec = stats.get('n_decisions', stats.get('n_updates', 0))
        lr_now = trainer.optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t_start

        print(
            f"[Ep {ep+1:>3d}/{args.episodes}]  "
            f"loss={loss_str}  reward={ep_reward:.4f}  "
            f"decisions={n_dec}  lr={lr_now:.2e}  "
            f"time={ep_time:.1f}s  total={elapsed:.0f}s"
        )
        if summary:
            print(
                f"             "
                f"makespan={summary.get('completed_makespan', 'N/A')}  "
                f"delay={summary.get('transport_delay_ratio', 0):.3f}  "
                f"loadedUtil={summary.get('agv_loaded_utilization', 0):.3f}  "
                f"swapConflict={summary.get('swap_conflict_count', 0)}"
            )
        if "eval" in stats:
            ev = stats["eval"]
            print(
                f"    [EVAL]  reward={ev.get('reward', 0):.4f}  "
                f"makespan={ev.get('completed_makespan', 'N/A')}  "
                f"delay={ev.get('transport_delay_ratio', 0):.3f}"
            )

        # ---- 保存 ----
        if ep_reward > best_reward:
            best_reward = ep_reward
            trainer.save(str(save_dir / "best_model.pt"))

        if (ep + 1) % args.save_interval == 0:
            trainer.save(str(save_dir / f"checkpoint_ep{ep + 1}.pt"))

    # 最终保存
    trainer.save(str(save_dir / "final_model.pt"))
    logger.close()

    print(f"\n{'=' * 60}")
    print(f"Training complete. {args.episodes} episodes in {time.time() - t_start:.0f}s")
    print(f"Best reward: {best_reward:.4f}")
    print(f"Saved to: {save_dir}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    # docker-compose 环境变量映射:
    #   FJSP_INSTANCE, MAPF_INSTANCE, NUM_AGV, NUM_STEPS, SEED,
    #   SOLVER_JOB, SOLVER_ROUTE, SOLVER_ASSIGN, CUDA_VISIBLE_DEVICES
    _env = os.environ

    parser = argparse.ArgumentParser(description="SkyEngine RL Assigner Training")

    # 训练参数
    parser.add_argument("-a", "--algorithm", type=str,
                        default=_env.get("TRAIN_ALGORITHM", "grpo"),
                        choices=["reinforce", "ppo", "grpo", "dqn"])
    parser.add_argument("-m", "--model", type=str,
                        default=_env.get("TRAIN_MODEL", "tower"),
                        choices=["tower", "plain", "expert"])
    parser.add_argument("--episodes", type=int,
                        default=int(_env.get("TRAIN_EPISODES", "50")))
    parser.add_argument("--max-steps", type=int,
                        default=int(_env.get("NUM_STEPS", "512")))
    parser.add_argument("--lr", type=float,
                        default=float(_env.get("TRAIN_LR", "3e-4")))
    parser.add_argument("--lr-schedule", type=str,
                        default=_env.get("TRAIN_LR_SCHEDULE", "constant"),
                        choices=["constant", "linear", "cosine"])
    parser.add_argument("--device", type=str,
                        default="cuda" if _env.get("CUDA_VISIBLE_DEVICES") else "cpu")
    parser.add_argument("--seed", type=int,
                        default=int(_env.get("SEED", "42")))

    # 环境参数 (对齐 docker-compose engine 服务的环境变量)
    parser.add_argument("--num-agv", type=int,
                        default=int(_env.get("NUM_AGV", "4")))
    parser.add_argument("--fjsp", type=str,
                        default=_env.get("FJSP_INSTANCE", DEFAULT_FJSP))
    parser.add_argument("--mapf", type=str,
                        default=_env.get("MAPF_INSTANCE", DEFAULT_MAPF))
    parser.add_argument("--job-solver", type=str,
                        default=_env.get("SOLVER_JOB", "greedy"))
    parser.add_argument("--route-solver", type=str,
                        default=_env.get("SOLVER_ROUTE", "astar"))
    parser.add_argument("--assigner", type=str,
                        default=_env.get("SOLVER_ASSIGN", "nearest"))

    # 算法特定参数
    parser.add_argument("--temperature", type=float,
                        default=float(_env.get("TRAIN_TEMPERATURE", "1.0")))
    parser.add_argument("--k-samples", type=int,
                        default=int(_env.get("TRAIN_K_SAMPLES", "4")))
    parser.add_argument("--rollout-steps", type=int,
                        default=int(_env.get("TRAIN_ROLLOUT_STEPS", "20")))
    parser.add_argument("--ppo-epochs", type=int,
                        default=int(_env.get("TRAIN_PPO_EPOCHS", "4")))
    parser.add_argument("--epsilon", type=float,
                        default=float(_env.get("TRAIN_EPSILON", "1.0")))
    parser.add_argument("--batch-size", type=int,
                        default=int(_env.get("TRAIN_BATCH_SIZE", "32")))

    # 保存 & eval
    parser.add_argument("--save-dir", type=str,
                        default=_env.get("TRAIN_SAVE_DIR", None))
    parser.add_argument("--save-interval", type=int,
                        default=int(_env.get("TRAIN_SAVE_INTERVAL", "10")))
    parser.add_argument("--eval-interval", type=int,
                        default=int(_env.get("TRAIN_EVAL_INTERVAL", "5")),
                        help="每 N episode 跑一次 eval")
    parser.add_argument("--resume", type=str,
                        default=_env.get("TRAIN_RESUME", None))

    args = parser.parse_args()
    train(args)
