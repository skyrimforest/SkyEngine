"""
DQN Trainer — Deep Q-Network for NN Assigner

将 score_matrix [n_idle, n_task] 视为 Q-value matrix:
  Q(agv_i, task_j) = model 输出的分数

与 policy gradient 的区别:
- Off-policy: 经验回放 (replay buffer)
- ε-greedy 探索 (非 softmax)
- Target network 稳定训练
- TD loss: (Q(s,a) - (r + γ × max Q(s',a')))²

关键设计:
- state = (agv_feat, task_feat, pair_feat, env_stats) 的拼接
- action = 选中哪个 (i,j) pair 的 assignment
- 用贪心匈牙利/贪心选择从 Q matrix 中 decode 出完整 assignment
"""

import random
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam

from sky_executor.grid_factory.factory.Utils.feature_extractor import FeatureExtractor
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator
from .training_logger import TrainingLogger


class ReplayBuffer:
    """经验回放池"""

    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state: Dict, action: List[int], reward: float,
             next_state: Dict, done: bool):
        self.buffer.append({
            "state": state,
            "action": action,
            "reward": reward,
            "next_state": next_state,
            "done": done,
        })

    def sample(self, batch_size: int) -> List[Dict]:
        return random.sample(list(self.buffer), min(batch_size, len(self.buffer)))

    def __len__(self):
        return len(self.buffer)


class DQNTrainer:
    """
    DQN for NN Assigner

    把 model 的输出 score_matrix 当作 Q-value matrix。
    训练时用 ε-greedy 从 Q matrix 中 decode assignment。
    """

    def __init__(
        self,
        model: nn.Module,
        # DQN 超参
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
        # Replay buffer
        buffer_capacity: int = 10000,
        batch_size: int = 32,
        # Target network
        target_update_freq: int = 100,
        # 优化
        grad_clip: float = 1.0,
        # reward
        reward_weights: Dict[str, float] = None,
        # 其他
        device: str = "cpu",
        save_dir: str = "./checkpoints/dqn",
        logger: TrainingLogger = None,
    ):
        self.model = model.to(device)
        self.target_model = self._copy_model().to(device)
        self.device = device
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.grad_clip = grad_clip

        self.optimizer = Adam(model.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_capacity)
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

    def _copy_model(self) -> nn.Module:
        """深拷贝 model 作为 target network"""
        import copy
        return copy.deepcopy(self.model)

    def _update_target(self):
        """硬更新 target network"""
        self.target_model.load_state_dict(self.model.state_dict())

    def _compute_step_reward(self, metrics: Dict, prev_metrics: Dict = None) -> float:
        reward = 0.0
        for key, weight in self.reward_weights.items():
            val = metrics.get(key, 0.0)
            if prev_metrics:
                delta = val - prev_metrics.get(key, 0.0)
                reward += weight * delta
            else:
                reward += weight * val
        return reward

    def _epsilon_greedy_assignment(
        self, score_matrix: torch.Tensor, n_idle: int, n_task: int
    ) -> List[int]:
        """ε-greedy: 以 ε 概率随机分配，否则 argmax"""
        assignment = [-1] * n_idle
        used = set()

        for i in range(n_idle):
            if random.random() < self.epsilon:
                # 随机选一个未分配的 task
                available = [j for j in range(n_task) if j not in used]
                if available:
                    j = random.choice(available)
                    assignment[i] = j
                    used.add(j)
            else:
                # argmax
                row = score_matrix[i]
                best_j, best_val = -1, float('-inf')
                for j in range(n_task):
                    if j not in used and row[j].item() > best_val:
                        best_val = row[j].item()
                        best_j = j
                if best_j >= 0:
                    assignment[i] = best_j
                    used.add(best_j)

        return assignment

    def _state_to_tensor(self, state: Dict) -> Tuple[torch.Tensor, ...]:
        """将 state dict 转为 model 输入 tensor"""
        return (
            state["agv_feat"].to(self.device),
            state["task_feat"].to(self.device),
            state["pair_feat"].to(self.device),
            state["env_stats"].to(self.device),
            state["pair_mask"].to(self.device),
        )

    def _assignment_to_actions(self, assignment, idle_agents, transfers, all_agents):
        assignments = {a.id: None for a in all_agents}
        used = set()
        for i, j in enumerate(assignment):
            if j >= 0 and j not in used:
                assignments[idle_agents[i].id] = transfers[j]
                used.add(j)
        remaining = [t for idx, t in enumerate(transfers) if idx not in used]
        return {"assignments": assignments, "pending_transfers": remaining}

    def _extract_state(self, task_obs) -> Dict:
        """从 task_obs 提取 NN 输入 state"""
        raw_result = self.feature_extractor.extract_raw(task_obs)
        nn_input = self.feature_extractor._translate_feature_to_nn_input(raw_result)
        return nn_input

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
        DQN 训练: ε-greedy 收集经验 → replay buffer → batch update
        """
        self.model.train()
        self.target_model.eval()
        obs, info = env.reset()

        episode_reward = 0.0
        episode_loss = 0.0
        n_decisions = 0
        n_updates = 0
        prev_metrics = {}

        for step in range(max_steps):
            task_obs = obs.get("task_observation", {})
            agents = task_obs.get("agents", [])
            transfers = task_obs.get("pending_transfers", [])
            idle_agents = [a for a in agents if a.current_task is None]

            if not idle_agents or not transfers:
                actions = coordinator.decide(obs)
                obs, _, terminations, _, infos = env.step(actions)
                prev_metrics = infos.get("metrics", {})
                if terminations.get("job_done"):
                    break
                continue

            # ---- 提取 state ----
            state = self._extract_state(task_obs)
            n_idle = state["n_idle"]
            n_task = state["n_task"]

            if n_idle == 0 or n_task == 0:
                actions = coordinator.decide(obs)
                obs, _, terminations, _, infos = env.step(actions)
                prev_metrics = infos.get("metrics", {})
                if terminations.get("job_done"):
                    break
                continue

            # ---- Q-value matrix + ε-greedy ----
            state_tensors = self._state_to_tensor(state)
            with torch.no_grad():
                q_matrix = self.model.score_matrix(*state_tensors)

            assignment = self._epsilon_greedy_assignment(q_matrix, n_idle, n_task)

            # ---- 执行 action ----
            assign_actions = self._assignment_to_actions(
                assignment, state["idle_agents"], state["transfers"], agents,
            )
            job_decision = coordinator.job_solver.plan(obs.get("job_observation", {}))
            route_decision = coordinator.route_solver.plan(obs.get("agent_observation", {}))
            actions = {
                "job_actions": job_decision,
                "agent_actions": route_decision,
                "assign_actions": assign_actions,
            }

            obs, _, terminations, _, infos = env.step(actions)
            metrics = infos.get("metrics", {})
            reward = self._compute_step_reward(metrics, prev_metrics)
            prev_metrics = metrics
            done = terminations.get("job_done", False)

            episode_reward += reward
            n_decisions += 1

            # ---- 提取 next_state ----
            next_task_obs = obs.get("task_observation", {})
            next_state = self._extract_state(next_task_obs)

            # ---- 存入 replay buffer ----
            self.buffer.push(
                state={
                    "agv_feat": state["agv_feat"].cpu(),
                    "task_feat": state["task_feat"].cpu(),
                    "pair_feat": state["pair_feat"].cpu(),
                    "env_stats": state["env_stats"].cpu(),
                    "pair_mask": state["pair_mask"].cpu(),
                },
                action=assignment,
                reward=reward,
                next_state={
                    "agv_feat": next_state["agv_feat"].cpu(),
                    "task_feat": next_state["task_feat"].cpu(),
                    "pair_feat": next_state["pair_feat"].cpu(),
                    "env_stats": next_state["env_stats"].cpu(),
                    "pair_mask": next_state["pair_mask"].cpu(),
                },
                done=done,
            )

            # ---- Batch update ----
            if len(self.buffer) >= self.batch_size:
                batch = self.buffer.sample(self.batch_size)
                loss = self._compute_dqn_loss(batch)
                self.optimizer.zero_grad()
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()
                episode_loss += loss.item()
                n_updates += 1
                self._global_step += 1

                self.logger.log_train(self._global_step, {
                    "loss": loss.item(),
                    "grad_norm": grad_norm.item() if hasattr(grad_norm, 'item') else float(grad_norm),
                    "lr": self.optimizer.param_groups[0]["lr"],
                    "epsilon": self.epsilon,
                    "buffer_size": len(self.buffer),
                })

            # ---- Target network 更新 ----
            self._global_step += 1
            if self._global_step % self.target_update_freq == 0:
                self._update_target()

            if done:
                break

        # ε 衰减
        self.epsilon = max(self.epsilon * self.epsilon_decay, self.epsilon_end)

        stats = {
            "loss": episode_loss / max(n_updates, 1),
            "episode_reward": episode_reward,
            "n_decisions": n_decisions,
            "n_updates": n_updates,
            "epsilon": self.epsilon,
            "buffer_size": len(self.buffer),
        }
        self.training_log.append(stats)

        # Episode 日志
        self.logger.log_episode(len(self.training_log), stats)
        return stats

    def _compute_dqn_loss(self, batch: List[Dict]) -> torch.Tensor:
        """
        DQN TD loss: (Q(s,a) - (r + γ × max Q(s', a')))²

        注意: 由于每个 state 的 n_idle 和 n_task 不同，无法直接 batch，
        这里逐样本计算 loss 再平均。
        """
        total_loss = torch.tensor(0.0, device=self.device)

        for sample in batch:
            state = sample["state"]
            action = sample["action"]
            reward = sample["reward"]
            next_state = sample["next_state"]
            done = sample["done"]

            # Current Q
            s_tensors = self._state_to_tensor(state)
            q_matrix = self.model.score_matrix(*s_tensors)

            # 计算 action 对应的 Q 值之和
            q_value = torch.tensor(0.0, device=self.device)
            for i, j in enumerate(action):
                if j >= 0 and i < q_matrix.shape[0] and j < q_matrix.shape[1]:
                    q_value = q_value + q_matrix[i, j]

            # Target Q
            with torch.no_grad():
                ns_tensors = self._state_to_tensor(next_state)
                next_q = self.target_model.score_matrix(*ns_tensors)
                # max Q over all pairs
                if next_q.numel() > 0:
                    max_next_q = next_q.max()
                else:
                    max_next_q = torch.tensor(0.0, device=self.device)

            target = reward + self.gamma * max_next_q * (1 - float(done))
            total_loss = total_loss + F.mse_loss(q_value, target.detach())

        return total_loss / len(batch)

    # ------------------------------------------------------------------
    # 保存 / 加载
    # ------------------------------------------------------------------

    def save(self, path: str = None):
        path = path or str(self.save_dir / "dqn_model.pt")
        torch.save({
            "model_state": self.model.state_dict(),
            "target_state": self.target_model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "step_count": self._global_step,
            "training_log": self.training_log,
        }, path)
        print(f"[DQN] Model saved to {path}")

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.target_model.load_state_dict(ckpt["target_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.epsilon = ckpt.get("epsilon", self.epsilon)
        self._global_step = ckpt.get("step_count", 0)
        self.training_log = ckpt.get("training_log", [])
        print(f"[DQN] Model loaded from {path}")
