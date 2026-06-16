"""
REINFORCE Trainer — Monte Carlo Policy Gradient

最基础的策略梯度方法：
1. 跑完整 episode，收集 (log_prob, reward) trajectory
2. 计算每个决策点的 return G_t = Σ γ^k × r_{t+k}
3. baseline: 用 return 的 running mean 降低方差
4. loss = -Σ log_prob × (G_t - baseline)

探索: softmax 采样（非 argmax）
推理: argmax 贪心（Assigner 自身的行为）
"""

import os
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.optim import Adam

from sky_executor.grid_factory.factory.Utils.feature_extractor import FeatureExtractor
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator
from .training_logger import TrainingLogger


class REINFORCETrainer:
    """REINFORCE with baseline for NN Assigner"""

    def __init__(
        self,
        model: nn.Module,
        # 训练超参
        lr: float = 1e-3,
        gamma: float = 0.99,
        grad_clip: float = 1.0,
        tau: float = 1.0,            # softmax 温度
        tau_min: float = 0.3,
        tau_decay: float = 0.995,
        # reward 权重 (覆盖 RewardCalculator 默认值)
        reward_weights: Optional[Dict[str, float]] = None,
        # 其他
        device: str = "cpu",
        save_dir: str = "./checkpoints/reinforce",
        logger: TrainingLogger = None,
    ):
        self.model = model.to(device)
        self.device = device
        self.lr = lr
        self.gamma = gamma
        self.grad_clip = grad_clip
        self.tau = tau
        self.tau_min = tau_min
        self.tau_decay = tau_decay

        self.optimizer = Adam(model.parameters(), lr=lr)
        self.feature_extractor = FeatureExtractor()
        self.logger = logger or TrainingLogger(save_dir)

        # baseline: return 的 running mean
        self._baseline = 0.0
        self._baseline_count = 0

        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.training_log: List[Dict] = []
        self._global_step = 0

        # reward 权重
        if reward_weights:
            from sky_executor.grid_factory.factory.Metrics.reward import RewardCalculator
            RewardCalculator.set_weights(reward_weights)

    # ------------------------------------------------------------------
    # 采样: softmax 而非 argmax
    # ------------------------------------------------------------------

    def _sample_assignment(
        self, score_matrix: torch.Tensor, n_idle: int, n_task: int
    ) -> List[int]:
        """
        从 score_matrix [n_idle, n_task] 中贪心采样分配。
        对每行做 softmax，按概率采样 (探索)。

        Returns:
            assignment: List[int], assignment[i] = j 表示第 i 个 idle AGV 分配第 j 个 task
                        -1 表示不分配
        """
        assignment = [-1] * n_idle
        used = set()

        for i in range(n_idle):
            row = score_matrix[i] / self.tau  # temperature scaling
            # mask 已分配的 task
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
        REINFORCE: 跑完整 episode，收集 trajectory，再更新。

        Args:
            env: GridFactoryEnv
            coordinator: 提供 job_solver 和 route_solver
            max_steps: 最大步数

        Returns:
            训练统计
        """
        self.model.train()
        obs, info = env.reset()

        # ---- 收集 trajectory ----
        trajectory: List[Dict] = []  # [{"log_prob", "reward"}]

        for step in range(max_steps):
            task_obs = obs.get("task_observation", {})
            agents = task_obs.get("agents", [])
            transfers = task_obs.get("pending_transfers", [])
            idle_agents = [a for a in agents if a.current_task is None]

            # 没有决策点时，直接用 coordinator 推进
            if not idle_agents or not transfers:
                actions = coordinator.decide(obs)
                obs, rewards, terminations, truncations, infos = env.step(actions)
                if terminations.get("job_done"):
                    # 把剩余 reward 补到最后一个 transition
                    if trajectory:
                        trajectory[-1]["step_reward"] += infos.get("metrics_reward", 0.0)
                    break
                # 记录非决策步的 reward 给上一个决策点
                if trajectory:
                    trajectory[-1]["step_reward"] += infos.get("metrics_reward", 0.0)
                continue

            # ---- 特征提取 ----
            raw_result = self.feature_extractor.extract_raw(task_obs)
            nn_input = self.feature_extractor._translate_feature_to_nn_input(raw_result)
            n_idle = nn_input["n_idle"]
            n_task = nn_input["n_task"]

            if n_idle == 0 or n_task == 0:
                actions = coordinator.decide(obs)
                obs, rewards, terminations, truncations, infos = env.step(actions)
                if terminations.get("job_done"):
                    break
                continue

            # ---- 模型前向 → score matrix ----
            agv_feat = nn_input["agv_feat"].to(self.device)
            task_feat = nn_input["task_feat"].to(self.device)
            pair_feat = nn_input["pair_feat"].to(self.device)
            env_stats = nn_input["env_stats"].to(self.device)
            pair_mask = nn_input["pair_mask"].to(self.device)

            score_matrix = self.model.score_matrix(agv_feat, task_feat, pair_feat, env_stats, pair_mask=pair_mask)

            # ---- softmax 采样 → 分配 ----
            sampled_assignment = self._sample_assignment(score_matrix, n_idle, n_task)

            # ---- 计算 log_prob + entropy ----
            log_prob = torch.tensor(0.0, device=self.device)
            entropy = torch.tensor(0.0, device=self.device)
            for i, j in enumerate(sampled_assignment):
                if j >= 0:
                    row = score_matrix[i] / self.tau
                    logps = torch.log_softmax(row, dim=-1)
                    log_prob = log_prob + logps[j]
                    probs = torch.exp(logps)
                    entropy = entropy - (probs * logps).sum()

            # ---- 转为 env 可用的 actions ----
            assign_actions = self._assignment_to_actions(
                sampled_assignment, nn_input["idle_agents"], nn_input["transfers"],
                obs, agents,
            )

            job_decision = coordinator.job_solver.plan(obs.get("job_observation", {}))
            route_decision = coordinator.route_solver.plan(obs.get("agent_observation", {}))
            actions = {
                "job_actions": job_decision,
                "agent_actions": route_decision,
                "assign_actions": assign_actions,
            }

            obs, rewards, terminations, truncations, infos = env.step(actions)
            step_reward = infos.get("metrics_reward", 0.0)

            trajectory.append({
                "log_prob": log_prob,
                "step_reward": step_reward,
            })

            if terminations.get("job_done"):
                break

        # ---- 计算 returns ----
        returns = self._compute_returns(trajectory)

        # ---- 更新 baseline ----
        if returns:
            mean_return = float(np.mean(returns))
            self._baseline_count += 1
            self._baseline += (mean_return - self._baseline) / self._baseline_count

        # ---- REINFORCE loss ----
        loss = torch.tensor(0.0, device=self.device)
        for t, ret in enumerate(returns):
            advantage = ret - self._baseline
            loss = loss - trajectory[t]["log_prob"] * advantage

        if len(returns) > 0:
            loss = loss / len(returns)

        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.optimizer.step()
        self._global_step += 1

        # 温度衰减
        self.tau = max(self.tau * self.tau_decay, self.tau_min)

        stats = {
            "loss": loss.item(),
            "avg_return": float(np.mean(returns)) if returns else 0.0,
            "n_decisions": len(returns),
            "tau": self.tau,
            "baseline": self._baseline,
        }
        self.training_log.append(stats)

        # 日志
        self.logger.log_train(self._global_step, {
            "loss": loss.item(),
            "grad_norm": grad_norm.item() if hasattr(grad_norm, 'item') else float(grad_norm),
            "lr": self.optimizer.param_groups[0]["lr"],
            "entropy": entropy.item(),
            "tau": self.tau,
        })
        self.logger.log_episode(len(self.training_log), stats)
        return stats

    # ------------------------------------------------------------------
    # 工具方法
    # ------------------------------------------------------------------

    def _compute_returns(self, trajectory: List[Dict]) -> List[float]:
        """计算 G_t = Σ γ^k × r_{t+k}"""
        returns = []
        G = 0.0
        for t in reversed(range(len(trajectory))):
            G = trajectory[t]["step_reward"] + self.gamma * G
            returns.insert(0, G)
        return returns

    def _assignment_to_actions(
        self,
        assignment: List[int],
        idle_agents: list,
        transfers: list,
        obs: dict,
        all_agents: list,
    ) -> dict:
        """将采样的 assignment 转为 env 格式"""
        assignments = {a.id: None for a in all_agents}
        used = set()
        for i, j in enumerate(assignment):
            if j >= 0 and j not in used:
                assignments[idle_agents[i].id] = transfers[j]
                used.add(j)

        remaining = [t for idx, t in enumerate(transfers) if idx not in used]
        return {"assignments": assignments, "pending_transfers": remaining}

    # ------------------------------------------------------------------
    # 保存 / 加载
    # ------------------------------------------------------------------

    def save(self, path: str = None):
        path = path or str(self.save_dir / "reinforce_model.pt")
        torch.save({
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "tau": self.tau,
            "baseline": self._baseline,
            "training_log": self.training_log,
        }, path)
        print(f"[REINFORCE] Model saved to {path}")

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.tau = ckpt.get("tau", self.tau)
        self._baseline = ckpt.get("baseline", 0.0)
        self.training_log = ckpt.get("training_log", [])
        print(f"[REINFORCE] Model loaded from {path}")
