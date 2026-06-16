"""
PPO Trainer — Proximal Policy Optimization

与 REINFORCE 的区别:
- 带 Value Head (Critic)，用 GAE 估计 advantage
- Clipped surrogate objective，限制策略更新幅度
- 支持 multi-epoch minibatch 更新
- Entropy bonus 鼓励探索

网络: 在 backbone model 上附加一个 value head，
      共享 backbone，value head 输出 V(s)。
"""

import os
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam

from sky_executor.grid_factory.factory.Utils.feature_extractor import FeatureExtractor
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator
from .training_logger import TrainingLogger


class PPOValueHead(nn.Module):
    """
    在 backbone model 上附加一个 value head。
    backbone 输出 score_matrix [n_idle, n_task]，
    value head 对 score_matrix 做 mean pooling → V(s)。
    """

    def __init__(self, backbone: nn.Module, hidden_dim: int = 64):
        super().__init__()
        self.backbone = backbone
        # value head: score_matrix mean → MLP → scalar
        self.value_net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, agv_feat, task_feat, pair_feat, env_stats, pair_mask=None):
        """返回 score_matrix 和 value"""
        score_matrix = self.backbone.score_matrix(agv_feat, task_feat, pair_feat, env_stats, pair_mask=pair_mask)
        # 全局平均 → [1] → value
        global_score = score_matrix.mean()
        value = self.value_net(global_score.unsqueeze(0)).squeeze(0)
        return score_matrix, value


class PPOTrainer:
    """
    PPO for NN Assigner

    训练流程:
    1. rollout: 收集 (state, action, reward, value, log_prob) buffer
    2. GAE: 计算 advantage 和 returns
    3. multi-epoch: 在 buffer 上做多轮 minibatch 更新
    """

    def __init__(
        self,
        model: nn.Module,
        # PPO 超参
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        # PPO 更新
        ppo_epochs: int = 4,
        minibatch_size: int = 32,
        # 探索
        tau: float = 1.0,
        tau_min: float = 0.3,
        tau_decay: float = 0.995,
        # 其他
        device: str = "cpu",
        save_dir: str = "./checkpoints/ppo",
        logger: TrainingLogger = None,
    ):
        self.device = device
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.ppo_epochs = ppo_epochs
        self.minibatch_size = minibatch_size
        self.tau = tau
        self.tau_min = tau_min
        self.tau_decay = tau_decay

        # 包装 model 加 value head
        self.model = PPOValueHead(model).to(device)
        self.optimizer = Adam(self.model.parameters(), lr=lr)
        self.feature_extractor = FeatureExtractor()
        self.logger = logger or TrainingLogger(save_dir)

        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.training_log: List[Dict] = []
        self._global_step = 0

    def _sample_assignment(self, score_matrix: torch.Tensor, n_idle: int, n_task: int):
        """softmax 采样 → 分配"""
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

        return assignment

    def _compute_log_prob(self, score_matrix, assignment):
        """计算给定 assignment 的 log probability 和 entropy"""
        log_prob = torch.tensor(0.0, device=self.device)
        entropy = torch.tensor(0.0, device=self.device)

        for i, j in enumerate(assignment):
            if j >= 0:
                row = score_matrix[i] / self.tau
                logps = torch.log_softmax(row, dim=-1)
                log_prob = log_prob + logps[j]
                probs = torch.exp(logps)
                entropy = entropy - (probs * logps).sum()

        return log_prob, entropy

    def _compute_gae(self, rewards: List[float], values: List[torch.Tensor],
                     dones: List[bool]) -> Tuple[List[float], List[float]]:
        """GAE advantage + returns"""
        advantages = []
        returns = []
        gae = 0.0

        values_list = [v.item() for v in values] + [0.0]

        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.gamma * values_list[t + 1] * (1 - dones[t]) - values_list[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages.insert(0, gae)
            returns.insert(0, gae + values_list[t])

        return advantages, returns

    # ------------------------------------------------------------------
    # Rollout: 保存 state 信息以支持 PPO ratio 计算
    # ------------------------------------------------------------------

    def _collect_rollout(self, env, coordinator, max_steps):
        """收集一个完整 rollout buffer"""
        self.model.train()
        obs, info = env.reset()

        buffer = {
            "agv_feats": [],      # 保存 state 用于 PPO 重新 forward
            "task_feats": [],
            "pair_feats": [],
            "env_stats_list": [],
            "pair_masks": [],
            "assignments": [],
            "log_probs": [],
            "values": [],
            "rewards": [],
            "dones": [],
        }

        for step in range(max_steps):
            task_obs = obs.get("task_observation", {})
            agents = task_obs.get("agents", [])
            transfers = task_obs.get("pending_transfers", [])
            idle_agents = [a for a in agents if a.current_task is None]

            if not idle_agents or not transfers:
                actions = coordinator.decide(obs)
                obs, _, terminations, _, infos = env.step(actions)
                if terminations.get("job_done"):
                    if buffer["rewards"]:
                        buffer["rewards"][-1] += infos.get("metrics_reward", 0.0)
                    break
                if buffer["rewards"]:
                    buffer["rewards"][-1] += infos.get("metrics_reward", 0.0)
                continue

            # 特征提取
            raw_result = self.feature_extractor.extract_raw(task_obs)
            nn_input = self.feature_extractor._translate_feature_to_nn_input(raw_result)
            n_idle = nn_input["n_idle"]
            n_task = nn_input["n_task"]

            if n_idle == 0 or n_task == 0:
                actions = coordinator.decide(obs)
                obs, _, terminations, _, infos = env.step(actions)
                if terminations.get("job_done"):
                    break
                continue

            agv_feat = nn_input["agv_feat"].to(self.device)
            task_feat = nn_input["task_feat"].to(self.device)
            pair_feat = nn_input["pair_feat"].to(self.device)
            env_stats = nn_input["env_stats"].to(self.device)
            pair_mask = nn_input["pair_mask"].to(self.device)

            score_matrix, value = self.model(agv_feat, task_feat, pair_feat, env_stats, pair_mask=pair_mask)
            sampled = self._sample_assignment(score_matrix, n_idle, n_task)
            log_prob, _ = self._compute_log_prob(score_matrix, sampled)

            # 执行
            assign_actions = self._assignment_to_actions(
                sampled, nn_input["idle_agents"], nn_input["transfers"], obs, agents,
            )
            job_decision = coordinator.job_solver.plan(obs.get("job_observation", {}))
            route_decision = coordinator.route_solver.plan(obs.get("agent_observation", {}))
            actions = {
                "job_actions": job_decision,
                "agent_actions": route_decision,
                "assign_actions": assign_actions,
            }

            obs, _, terminations, _, infos = env.step(actions)
            done = terminations.get("job_done", False)
            reward = infos.get("metrics_reward", 0.0)

            # 保存到 buffer (detach 以供后续 PPO 更新)
            buffer["agv_feats"].append(agv_feat.detach())
            buffer["task_feats"].append(task_feat.detach())
            buffer["pair_feats"].append(pair_feat.detach())
            buffer["env_stats_list"].append(env_stats.detach())
            buffer["pair_masks"].append(pair_mask.detach())
            buffer["assignments"].append(sampled)
            buffer["log_probs"].append(log_prob.detach())
            buffer["values"].append(value.detach())
            buffer["rewards"].append(reward)
            buffer["dones"].append(done)

            if done:
                break

        return buffer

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
        PPO 训练: rollout → GAE → multi-epoch PPO update
        """
        # ---- 1. 收集 rollout ----
        buffer = self._collect_rollout(env, coordinator, max_steps)
        n = len(buffer["rewards"])

        if n == 0:
            return {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "n_decisions": 0}

        # ---- 2. GAE ----
        advantages, returns = self._compute_gae(
            buffer["rewards"], buffer["values"], buffer["dones"],
        )

        old_log_probs = torch.stack(buffer["log_probs"]).detach()
        advantages_t = torch.FloatTensor(advantages).to(self.device)
        returns_t = torch.FloatTensor(returns).to(self.device)

        if advantages_t.std() > 1e-8:
            advantages_t = (advantages_t - advantages_t.mean()) / advantages_t.std()

        # ---- 3. PPO multi-epoch update ----
        total_loss = 0.0
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        total_kl = 0.0
        total_clip_frac = 0.0
        n_updates = 0

        for epoch in range(self.ppo_epochs):
            epoch_loss = 0.0

            for t in range(n):
                # 重新 forward 得到 new log_prob 和 new value
                agv_f = buffer["agv_feats"][t]
                task_f = buffer["task_feats"][t]
                pair_f = buffer["pair_feats"][t]
                env_s = buffer["env_stats_list"][t]
                pair_m = buffer["pair_masks"][t]
                assignment = buffer["assignments"][t]

                score_matrix, new_value = self.model(agv_f, task_f, pair_f, env_s, pair_mask=pair_m)
                new_log_prob, entropy = self._compute_log_prob(score_matrix, assignment)

                # PPO clipped ratio
                ratio = torch.exp(new_log_prob - old_log_probs[t])
                surr1 = ratio * advantages_t[t]
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages_t[t]
                policy_loss = -torch.min(surr1, surr2)

                value_loss = F.mse_loss(new_value.squeeze(), returns_t[t])

                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()
                self._global_step += 1

                # 指标收集
                with torch.no_grad():
                    kl = (ratio.log() * ratio - ratio.log()).sum() if ratio.numel() > 1 else torch.tensor(0.0)
                    clip_frac = ((ratio - 1.0).abs() > self.clip_eps).float().mean()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.item()
                total_kl += kl.item()
                total_clip_frac += clip_frac.item()
                n_updates += 1

                self.logger.log_train(self._global_step, {
                    "loss": loss.item(),
                    "policy_loss": policy_loss.item(),
                    "value_loss": value_loss.item(),
                    "entropy": entropy.item(),
                    "grad_norm": grad_norm.item() if hasattr(grad_norm, 'item') else float(grad_norm),
                    "lr": self.optimizer.param_groups[0]["lr"],
                    "kl_divergence": kl.item(),
                    "clip_fraction": clip_frac.item(),
                    "tau": self.tau,
                })

                epoch_loss += loss.item()

            total_loss += epoch_loss / n

        total_loss /= self.ppo_epochs

        # 温度衰减
        self.tau = max(self.tau * self.tau_decay, self.tau_min)

        stats = {
            "loss": total_loss,
            "avg_reward": float(np.mean(buffer["rewards"])),
            "avg_return": float(np.mean(returns)),
            "n_decisions": n,
            "tau": self.tau,
        }
        self.training_log.append(stats)

        # Episode 日志
        ep_metrics = dict(stats)
        if n_updates > 0:
            ep_metrics.update({
                "policy_loss": total_policy_loss / n_updates,
                "value_loss": total_value_loss / n_updates,
                "entropy": total_entropy / n_updates,
                "kl_divergence": total_kl / n_updates,
                "clip_fraction": total_clip_frac / n_updates,
            })
        self.logger.log_episode(len(self.training_log), ep_metrics)
        return stats

    # ------------------------------------------------------------------
    # 工具
    # ------------------------------------------------------------------

    def _assignment_to_actions(self, assignment, idle_agents, transfers, obs, all_agents):
        assignments = {a.id: None for a in all_agents}
        used = set()
        for i, j in enumerate(assignment):
            if j >= 0 and j not in used:
                assignments[idle_agents[i].id] = transfers[j]
                used.add(j)
        remaining = [t for idx, t in enumerate(transfers) if idx not in used]
        return {"assignments": assignments, "pending_transfers": remaining}

    def save(self, path: str = None):
        path = path or str(self.save_dir / "ppo_model.pt")
        torch.save({
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "tau": self.tau,
            "training_log": self.training_log,
        }, path)
        print(f"[PPO] Model saved to {path}")

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.tau = ckpt.get("tau", self.tau)
        self.training_log = ckpt.get("training_log", [])
        print(f"[PPO] Model loaded from {path}")
