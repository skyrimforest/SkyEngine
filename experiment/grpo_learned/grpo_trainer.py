"""
GRPO 训练器 — Group Relative Policy Optimization for Assigner

训练流程:
1. 运行仿真，在每个决策点采样 K 个分配方案
2. 对每个方案执行若干步仿真，收集 reward
3. 组内相对排名计算 advantage
4. PPO-style clip 更新策略网络

Reward 设计:
  r_step = -α × Δ(transport_delay_ratio) - β × Δ(machine_starvation) - γ × Δ(congestion)
  r_episode = -makespan (归一化) + completion_bonus
"""

import os
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.optim import Adam
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from .encoder import ObsEncoder

if HAS_TORCH:
    from .model import ScoreNetwork


class GRPOTrainer:
    """
    GRPO 训练器

    在 SkyEngine 仿真环境中训练 ScoreNetwork。
    """

    def __init__(
        self,
        # 模型参数
        hidden: int = 64,
        temperature: float = 1.0,
        # GRPO 参数
        k_samples: int = 4,          # 每步采样数
        rollout_steps: int = 20,     # 每个方案的仿真步数
        clip_ratio: float = 0.2,     # PPO clip
        lr: float = 1e-4,
        # Reward 权重
        reward_weights: Dict[str, float] = None,
        # 训练设置
        save_dir: str = "./grpo_checkpoints",
        device: str = "cpu",
    ):
        if not HAS_TORCH:
            raise ImportError("GRPO Trainer 需要 PyTorch")

        self.hidden = hidden
        self.temperature = temperature
        self.k_samples = k_samples
        self.rollout_steps = rollout_steps
        self.clip_ratio = clip_ratio
        self.lr = lr
        self.device = device
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # Reward 权重
        self.reward_weights = reward_weights or {
            "transport_delay_ratio": -1.0,
            "machine_waiting_for_inbound_transfer_ratio": -2.0,
            "swap_conflict_count": -0.5,
            "agv_loaded_utilization": 0.3,
        }

        # 模型
        self.encoder = ObsEncoder()
        self.model = ScoreNetwork(
            hidden=hidden,
            temperature=temperature,
        ).to(device)
        self.optimizer = Adam(self.model.parameters(), lr=lr)

        # 日志
        self.training_log = []

    def compute_reward(self, metrics: Dict[str, float], prev_metrics: Dict[str, float] = None) -> float:
        """
        计算 step reward（指标改善量的加权和）
        """
        reward = 0.0
        for key, weight in self.reward_weights.items():
            val = metrics.get(key, 0.0)
            if prev_metrics:
                delta = val - prev_metrics.get(key, 0.0)
                reward += weight * delta
            else:
                reward += weight * val
        return reward

    def encode_obs_batch(self, obs: Dict) -> Dict[str, 'torch.Tensor']:
        """将 obs 编码为 batch tensor"""
        encoded = self.encoder.encode(obs)
        tensors = {}
        for key in ["agv_features", "task_features", "pair_features"]:
            t = torch.FloatTensor(encoded[key]).unsqueeze(0).to(self.device)  # [1, ...]
            tensors[key] = t
        for key in ["agv_mask", "task_mask", "idle_mask"]:
            t = torch.BoolTensor(encoded[key]).unsqueeze(0).to(self.device)
            tensors[key] = t
        return tensors

    def train_episode(
        self,
        env,
        coordinator_base,
        max_steps: int = 500,
    ) -> Dict:
        """
        在一个 episode 上进行 GRPO 训练。

        Args:
            env: GridFactoryEnv 环境
            coordinator_base: 基础 Coordinator（提供 job_solver 和 route_solver）
            max_steps: 最大仿真步数

        Returns:
            训练统计信息
        """
        self.model.train()
        obs, info = env.reset()

        total_loss = 0.0
        total_reward = 0.0
        n_decisions = 0
        episode_metrics = []

        prev_metrics = {}

        for step in range(max_steps):
            task_obs = obs.get("task_observation", {})
            agents = task_obs.get("agents", [])
            transfers = task_obs.get("pending_transfers", [])

            # 只在有决策点时训练
            idle_agents = [a for a in agents if a.current_task is None]
            if not idle_agents or not transfers:
                # 用默认 Coordinator 推进
                actions = coordinator_base.decide(obs)
                obs, rewards, terminations, truncations, infos = env.step(actions)
                if terminations.get("job_done"):
                    break
                continue

            # ---- GRPO 采样 ----
            encoded = self.encode_obs_batch(task_obs)

            # 采样 K 个 score matrix
            with torch.no_grad():
                k_scores = self.model.sample_k(encoded, k=self.k_samples)
                # [K, 1, N_a, N_t]
            k_scores_np = k_scores.squeeze(1).cpu().numpy()  # [K, N_a, N_t]

            # 对每个方案执行 rollout，收集 reward
            k_rewards = []
            encoded_masks = self.encoder.encode(task_obs)

            for ki in range(self.k_samples):
                score_matrix = k_scores_np[ki]
                assignments, remaining = self._score_to_assignment_with_masks(
                    score_matrix, encoded_masks, agents, transfers
                )

                # 在环境中执行这个分配方案
                assign_decision = {
                    "assignments": assignments,
                    "pending_transfers": remaining,
                }

                # 构建完整 actions
                job_decision = coordinator_base.job_solver.plan(obs.get("job_observation", {}))
                route_decision = coordinator_base.route_solver.plan(obs.get("agent_observation", {}))

                actions = {
                    "job_actions": job_decision,
                    "agent_actions": route_decision,
                    "assign_actions": assign_decision,
                }

                # Rollout 若干步
                rollout_reward = 0.0
                temp_obs = obs
                for r_step in range(self.rollout_steps):
                    temp_obs, r, term, trunc, infos = env.step(actions)
                    m = infos.get("metrics", {})
                    step_reward = self.compute_reward(m, prev_metrics if r_step == 0 else None)
                    rollout_reward += step_reward
                    prev_metrics = m
                    if term.get("job_done"):
                        break
                    # 后续步用默认 Coordinator
                    actions = coordinator_base.decide(temp_obs)

                k_rewards.append(rollout_reward)

            # ---- GRPO 更新 ----
            rewards_tensor = torch.FloatTensor(k_rewards).to(self.device)
            advantages = rewards_tensor - rewards_tensor.mean()
            advantages = advantages / (advantages.std() + 1e-8)

            # 重新前向（有梯度）
            scores = self.model(encoded)  # [1, N_a, N_t]

            # 用每个采样的 score 和 advantage 计算 loss
            loss = torch.tensor(0.0, device=self.device)
            for ki in range(self.k_samples):
                log_prob = -F.mse_loss(scores.squeeze(0), torch.FloatTensor(k_scores_np[ki]).to(self.device))
                loss -= advantages[ki] * log_prob  # 负号：增大高 advantage 的概率

            loss = loss / self.k_samples

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item()
            total_reward += np.mean(k_rewards)
            n_decisions += 1

            # 用均值方案推进环境
            actions = coordinator_base.decide(obs)
            obs, rewards, terminations, truncations, infos = env.step(actions)

            m = infos.get("metrics", {})
            episode_metrics.append(m)

            if terminations.get("job_done"):
                break

        stats = {
            "loss": total_loss / max(n_decisions, 1),
            "avg_reward": total_reward / max(n_decisions, 1),
            "n_decisions": n_decisions,
            "final_metrics": episode_metrics[-1] if episode_metrics else {},
        }
        self.training_log.append(stats)
        return stats

    def _score_to_assignment_with_masks(self, score_matrix, encoded_masks, agents, transfers):
        """用 score matrix + masks 做匈牙利匹配"""
        idle_mask = encoded_masks["idle_mask"]
        task_mask = encoded_masks["task_mask"]

        idle_indices = np.where(idle_mask)[0]
        task_indices = np.where(task_mask)[0]

        if len(idle_indices) == 0 or len(task_indices) == 0:
            return {a.id: None for a in agents}, list(transfers)

        sub_matrix = score_matrix[np.ix_(idle_indices, task_indices)]

        try:
            from scipy.optimize import linear_sum_assignment
            row_ind, col_ind = linear_sum_assignment(-sub_matrix)
        except (ImportError, Exception):
            # 贪心 fallback
            edges = []
            for i in range(len(idle_indices)):
                for j in range(len(task_indices)):
                    edges.append((-sub_matrix[i, j], i, j))
            edges.sort()
            used_a, used_t = set(), set()
            row_ind, col_ind = [], []
            for _, i, j in edges:
                if i not in used_a and j not in used_t:
                    row_ind.append(i)
                    col_ind.append(j)
                    used_a.add(i)
                    used_t.add(j)
                    if len(row_ind) == min(len(idle_indices), len(task_indices)):
                        break

        assignments = {a.id: None for a in agents}
        assigned_indices = set()
        for ri, ci in zip(row_ind, col_ind):
            agv_idx = idle_indices[ri]
            task_idx = task_indices[ci]
            if agv_idx < len(agents) and task_idx < len(transfers):
                assignments[agents[agv_idx].id] = transfers[task_idx]
                assigned_indices.add(task_idx)

        remaining = [t for i, t in enumerate(transfers) if i not in assigned_indices]
        return assignments, remaining

    def save(self, path: str = None):
        """保存模型"""
        path = path or str(self.save_dir / "model.pt")
        torch.save({
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "training_log": self.training_log,
        }, path)
        print(f"Model saved to {path}")

    def load(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.training_log = checkpoint.get("training_log", [])
        print(f"Model loaded from {path}")
