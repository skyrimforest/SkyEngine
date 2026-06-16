"""
GRPO Trainer — Group Relative Policy Optimization (for NN Assigner)

从现有 MoEGRPOTrainer 适配而来，但针对 AssignerNet/TowerAssignerNet。

核心思想:
1. 在每个决策点，用当前策略采样 K 组不同的分配方案
2. 每组方案 → rollout 评估 → reward
3. 组内相对排名计算 advantage (不需要 value network)
4. GRPO loss 更新模型参数

与 MoE-GRPO 的区别:
- MoE: K 组采样来自 K 组不同的专家权重
- 这里: K 组采样来自同一网络的不同 softmax 采样 (不同 random seed)
"""

import numpy as np
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
from torch.optim import Adam

from sky_executor.grid_factory.factory.Utils.feature_extractor import FeatureExtractor
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator
from .training_logger import TrainingLogger


class GRPOTrainer:
    """
    GRPO for NN Assigner (plain or tower model)
    """

    def __init__(
        self,
        model: nn.Module,
        # GRPO 参数
        k_samples: int = 4,
        rollout_steps: int = 20,
        tau: float = 1.0,
        tau_min: float = 0.3,
        tau_decay: float = 0.995,
        # 优化参数
        lr: float = 3e-4,
        grad_clip: float = 1.0,
        # reward 权重 (用于自定义 step reward，替代 metrics_reward)
        reward_weights: Dict[str, float] = None,
        # 其他
        device: str = "cpu",
        save_dir: str = "./checkpoints/grpo",
        logger: TrainingLogger = None,
    ):
        self.model = model.to(device)
        self.device = device
        self.k_samples = k_samples
        self.rollout_steps = rollout_steps
        self.tau = tau
        self.tau_min = tau_min
        self.tau_decay = tau_decay
        self.grad_clip = grad_clip
        self.lr = lr

        self.optimizer = Adam(model.parameters(), lr=lr)
        self.feature_extractor = FeatureExtractor()
        self.logger = logger or TrainingLogger(save_dir)

        self.reward_weights = reward_weights or {
            "transport_delay_ratio": -1.0,
            "machine_waiting_for_inbound_transfer_ratio": -2.0,
            "swap_conflict_count": -0.5,
            "agv_loaded_utilization": 0.3,
        }

        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.training_log: List[Dict] = []
        self._global_step = 0

    def _compute_step_reward(self, metrics: Dict, prev_metrics: Dict = None) -> float:
        """自定义 reward 计算 (基于 delta)"""
        reward = 0.0
        for key, weight in self.reward_weights.items():
            val = metrics.get(key, 0.0)
            if prev_metrics:
                delta = val - prev_metrics.get(key, 0.0)
                reward += weight * delta
            else:
                reward += weight * val
        return reward

    def _sample_k_assignments(
        self, score_matrix: torch.Tensor, n_idle: int, n_task: int, k: int
    ) -> List[List[int]]:
        """采样 K 组不同的分配方案"""
        assignments = []
        for _ in range(k):
            assignment = [-1] * n_idle
            used = set()
            for i in range(n_idle):
                row = score_matrix[i] / self.tau
                mask = torch.full_like(row, float('-inf'))
                for j in range(n_task):
                    if j not in used:
                        mask[j] = row[j]
                if torch.all(mask == float('-inf')):
                    continue
                probs = torch.softmax(mask, dim=-1)
                j = torch.multinomial(probs, 1).item()
                assignment[i] = j
                used.add(j)
            assignments.append(assignment)
        return assignments

    def _compute_log_prob(self, score_matrix: torch.Tensor, assignment: List[int]):
        """计算一组分配的 log_prob"""
        log_prob = torch.tensor(0.0, device=self.device)
        for i, j in enumerate(assignment):
            if j >= 0:
                row = score_matrix[i] / self.tau
                log_prob = log_prob + torch.log_softmax(row, dim=-1)[j]
        return log_prob

    def _assignment_to_actions(self, assignment, idle_agents, transfers, all_agents):
        assignments = {a.id: None for a in all_agents}
        used = set()
        for i, j in enumerate(assignment):
            if j >= 0 and j not in used:
                assignments[idle_agents[i].id] = transfers[j]
                used.add(j)
        remaining = [t for idx, t in enumerate(transfers) if idx not in used]
        return {"assignments": assignments, "pending_transfers": remaining}

    # ------------------------------------------------------------------
    # Episode 训练
    # ------------------------------------------------------------------

    def train_episode(
        self,
        env,
        coordinator: Coordinator,
        max_steps: int = 500,
    ) -> Dict:
        """
        GRPO 训练: 在每个决策点采样 K 组 → rollout → 组内排名 → 更新
        """
        self.model.train()
        obs, info = env.reset()
        total_loss = 0.0
        total_reward = 0.0
        n_decisions = 0
        prev_metrics = {}

        for step in range(max_steps):
            task_obs = obs.get("task_observation", {})
            agents = task_obs.get("agents", [])
            transfers = task_obs.get("pending_transfers", [])
            idle_agents = [a for a in agents if a.current_task is None]

            if not idle_agents or not transfers:
                actions = coordinator.decide(obs)
                obs, rewards, terminations, truncations, infos = env.step(actions)
                prev_metrics = infos.get("metrics", {})
                if terminations.get("job_done"):
                    break
                continue

            # ---- 特征提取 ----
            raw_result = self.feature_extractor.extract_raw(task_obs)
            nn_input = self.feature_extractor._translate_feature_to_nn_input(raw_result)
            n_idle = nn_input["n_idle"]
            n_task = nn_input["n_task"]

            if n_idle == 0 or n_task == 0:
                actions = coordinator.decide(obs)
                obs, _, terminations, _, infos = env.step(actions)
                prev_metrics = infos.get("metrics", {})
                if terminations.get("job_done"):
                    break
                continue

            agv_feat = nn_input["agv_feat"].to(self.device)
            task_feat = nn_input["task_feat"].to(self.device)
            pair_feat = nn_input["pair_feat"].to(self.device)
            env_stats = nn_input["env_stats"].to(self.device)

            # ---- 采样 K 组方案 ----
            pair_mask = nn_input["pair_mask"].to(self.device)
            score_matrix = self.model.score_matrix(agv_feat, task_feat, pair_feat, env_stats, pair_mask=pair_mask)
            k_assignments = self._sample_k_assignments(score_matrix, n_idle, n_task, self.k_samples)

            # 计算每组的 log_prob
            k_log_probs = []
            for assign in k_assignments:
                k_log_probs.append(self._compute_log_prob(score_matrix, assign))

            # ---- 每组 rollout 评估 ----
            k_rewards = []
            for ki in range(self.k_samples):
                assign_actions = self._assignment_to_actions(
                    k_assignments[ki], nn_input["idle_agents"], nn_input["transfers"], agents,
                )

                job_decision = coordinator.job_solver.plan(obs.get("job_observation", {}))
                route_decision = coordinator.route_solver.plan(obs.get("agent_observation", {}))
                actions = {
                    "job_actions": job_decision,
                    "agent_actions": route_decision,
                    "assign_actions": assign_actions,
                }

                rollout_reward = 0.0
                temp_obs = obs
                temp_prev = prev_metrics.copy()
                for r_step in range(self.rollout_steps):
                    temp_obs, _, term, _, infos = env.step(actions)
                    m = infos.get("metrics", {})
                    step_r = self._compute_step_reward(m, temp_prev if r_step == 0 else None)
                    rollout_reward += step_r
                    temp_prev = m
                    if term.get("job_done"):
                        break
                    actions = coordinator.decide(temp_obs)

                k_rewards.append(rollout_reward)

            # ---- GRPO 更新: 组内相对排名 ----
            rewards_t = torch.FloatTensor(k_rewards).to(self.device)
            advantages = rewards_t - rewards_t.mean()
            std = advantages.std()
            if std > 1e-8:
                advantages = advantages / std

            loss = torch.tensor(0.0, device=self.device)
            for ki in range(self.k_samples):
                loss = loss - advantages[ki] * k_log_probs[ki]
            loss = loss / self.k_samples

            self.optimizer.zero_grad()
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()

            total_loss += loss.item()
            total_reward += float(np.mean(k_rewards))
            n_decisions += 1
            self._global_step += 1

            # ---- 日志 ----
            self.logger.log_train(self._global_step, {
                "loss": loss.item(),
                "grad_norm": grad_norm.item() if hasattr(grad_norm, 'item') else float(grad_norm),
                "lr": self.optimizer.param_groups[0]["lr"],
                "tau": self.tau,
                "reward_mean": float(np.mean(k_rewards)),
                "reward_std": float(np.std(k_rewards)),
                "advantage_mean": advantages.mean().item(),
                "advantage_std": std.item() if std.item() > 1e-8 else 0.0,
            })

            # 用最佳方案推进仿真
            best_ki = int(np.argmax(k_rewards))
            assign_actions = self._assignment_to_actions(
                k_assignments[best_ki], nn_input["idle_agents"], nn_input["transfers"], agents,
            )
            job_decision = coordinator.job_solver.plan(obs.get("job_observation", {}))
            route_decision = coordinator.route_solver.plan(obs.get("agent_observation", {}))
            actions = {
                "job_actions": job_decision,
                "agent_actions": route_decision,
                "assign_actions": assign_actions,
            }
            obs, _, terminations, _, infos = env.step(actions)
            prev_metrics = infos.get("metrics", {})

            if terminations.get("job_done"):
                break

        # 温度衰减
        self.tau = max(self.tau * self.tau_decay, self.tau_min)

        stats = {
            "loss": total_loss / max(n_decisions, 1),
            "avg_reward": total_reward / max(n_decisions, 1),
            "n_decisions": n_decisions,
            "tau": self.tau,
        }
        self.training_log.append(stats)

        # Episode 日志
        self.logger.log_episode(len(self.training_log), stats)
        return stats

    # ------------------------------------------------------------------
    # 保存 / 加载
    # ------------------------------------------------------------------

    def save(self, path: str = None):
        path = path or str(self.save_dir / "grpo_model.pt")
        torch.save({
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "tau": self.tau,
            "training_log": self.training_log,
        }, path)
        print(f"[GRPO] Model saved to {path}")

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.tau = ckpt.get("tau", self.tau)
        self.training_log = ckpt.get("training_log", [])
        print(f"[GRPO] Model loaded from {path}")
