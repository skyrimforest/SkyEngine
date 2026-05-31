"""
PPO 训练器 — Proximal Policy Optimization for MoE

与 GRPO 的核心区别:
  1. Critic (ValueNetwork) 提供基线 V(s)，而非组内相对排名
  2. GAE (Generalized Advantage Estimation) 计算优势
  3. Clipped Surrogate Objective 防止策略更新过大
  4. 轨迹收集 → 多 epoch 更新 (on-policy)

训练流程:
  1. 运行仿真，在每个决策点采样专家权重 (高斯探索)
  2. 收集轨迹: (env_stats, sampled_logits, log_prob, reward, value, done)
  3. GAE 计算优势 + 回报
  4. PPO 更新: clipped loss + value loss + entropy bonus
  5. 重复 epoch 轮

Reward 设计:
  r_step = -α × Δ(transport_delay_ratio)
         - β × Δ(machine_starvation_ratio)
         + γ × Δ(agv_loaded_utilization)
"""

import os
import math
import time
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.optim import Adam
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from sky_executor.grid_factory.factory.Utils.feature_extractor import FeatureExtractor
from .expert import create_expert_pool, experts_parameters, FEATURE_DIM
from .gating_network import GatingNetwork
from .value_network import ValueNetwork
from .moe_assigner import MoEAssigner


class Transition(NamedTuple):
    """单步转移数据"""
    env_stats: np.ndarray        # [stats_dim]
    pair_features: np.ndarray    # [n_agv, n_task, FEATURE_DIM] (用于后续扩展)
    sampled_logits: np.ndarray   # [n_experts] PPO action
    log_prob: float              # 旧策略的 log probability
    value: float                 # V(s) 估计
    reward: float                # 步奖励
    done: bool                   # 是否终止


class RolloutBuffer:
    """PPO 轨迹缓冲区"""

    def __init__(self):
        self.transitions: List[Transition] = []

    def add(self, transition: Transition):
        self.transitions.append(transition)

    def __len__(self):
        return len(self.transitions)

    def clear(self):
        self.transitions.clear()

    def get_tensors(self, device: str = "cpu"):
        """将缓冲区数据转为 tensor dict"""
        if not self.transitions:
            return {}

        env_stats = torch.FloatTensor(np.stack([t.env_stats for t in self.transitions])).to(device)
        sampled_logits = torch.FloatTensor(np.stack([t.sampled_logits for t in self.transitions])).to(device)
        old_log_probs = torch.FloatTensor([t.log_prob for t in self.transitions]).to(device)
        old_values = torch.FloatTensor([t.value for t in self.transitions]).to(device)
        rewards = torch.FloatTensor([t.reward for t in self.transitions]).to(device)
        dones = torch.FloatTensor([1.0 if t.done else 0.0 for t in self.transitions]).to(device)

        return {
            "env_stats": env_stats,
            "sampled_logits": sampled_logits,
            "old_log_probs": old_log_probs,
            "old_values": old_values,
            "rewards": rewards,
            "dones": dones,
        }


def compute_gae(
    rewards: 'torch.Tensor',
    values: 'torch.Tensor',
    dones: 'torch.Tensor',
    gamma: float = 0.99,
    lam: float = 0.95,
) -> tuple:
    """
    GAE (Generalized Advantage Estimation)

    δ_t = r_t + γ * (1 - d_t) * V(s_{t+1}) - V(s_t)
    A_t = Σ_{l=0}^{T-t} (γλ)^l * δ_{t+l}

    Args:
        rewards: [T]
        values: [T] V(s_t)
        dones: [T] done flags
        gamma: 折扣因子
        lam: GAE λ

    Returns:
        advantages: [T]
        returns: [T] (advantages + values)
    """
    T = len(rewards)
    advantages = torch.zeros_like(rewards)
    last_gae = 0.0

    for t in reversed(range(T)):
        if t == T - 1:
            next_value = 0.0
        else:
            next_value = values[t + 1].item()

        # 如果 done，next_value = 0
        next_value = next_value * (1.0 - dones[t].item())
        delta = rewards[t].item() + gamma * next_value - values[t].item()

        last_gae = delta + gamma * lam * (1.0 - dones[t].item()) * last_gae
        advantages[t] = last_gae

    returns = advantages + values
    return advantages, returns


class MoEPPOTrainer:
    """
    MoE-PPO 训练器

    同时更新门控网络 (Actor) 和价值网络 (Critic)。
    专家网络作为固定的基函数 (rule-initialized)。
    """

    def __init__(
        self,
        # 专家配置
        expert_configs: list = None,
        hidden_dim_expert: int = 16,
        hidden_dim_gating: int = 64,
        hidden_dim_value: int = 64,
        # PPO 参数
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        ppo_epochs: int = 4,
        mini_batch_size: int = 32,
        # 探索参数
        noise_std_start: float = 0.5,
        noise_std_end: float = 0.1,
        noise_std_decay: float = 0.995,
        # 优化参数
        lr_gating: float = 3e-4,
        lr_value: float = 1e-3,
        grad_clip: float = 0.5,
        # Loss 系数
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        # Reward 权重
        reward_weights: Dict[str, float] = None,
        # 其他
        device: str = "cpu",
        save_dir: str = "./moe_ppo_checkpoints",
    ):
        if not HAS_TORCH:
            raise ImportError("MoE-PPO Trainer 需要 PyTorch")

        self.device = device
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.ppo_epochs = ppo_epochs
        self.mini_batch_size = mini_batch_size
        self.noise_std = noise_std_start
        self.noise_std_end = noise_std_end
        self.noise_std_decay = noise_std_decay
        self.grad_clip = grad_clip
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # Reward 权重
        self.reward_weights = reward_weights or {
            "transport_delay_ratio": -1.0,
            "machine_waiting_for_inbound_transfer_ratio": -2.0,
            "swap_conflict_count": -0.5,
            "agv_loaded_utilization": 0.3,
        }

        # 创建专家池 (PPO 中作为固定基函数)
        self.experts = create_expert_pool(expert_configs)
        n_experts = len(self.experts)

        # 创建门控网络 (Actor)
        self.gating = GatingNetwork(
            stats_dim=7,
            hidden_dim=hidden_dim_gating,
            n_experts=n_experts,
        ).to(device)

        # 创建价值网络 (Critic)
        self.value_net = ValueNetwork(
            stats_dim=7,
            hidden_dim=hidden_dim_value,
        ).to(device)

        # 将专家移到设备
        for e in self.experts:
            e.to(device)

        # 创建 MoE Assigner
        self.moe_assigner = MoEAssigner(
            experts=self.experts,
            gating=self.gating,
            device=device,
        )

        # 优化器: 门控网络 + 价值网络
        gating_params = list(self.gating.parameters())
        value_params = list(self.value_net.parameters())

        self.optimizer = Adam([
            {"params": gating_params, "lr": lr_gating},
            {"params": value_params, "lr": lr_value},
        ])

        self.feature_extractor = FeatureExtractor()
        self.buffer = RolloutBuffer()
        self.training_log = []

    def compute_reward(self, metrics: Dict[str, float], prev_metrics: Dict[str, float] = None) -> float:
        """计算 step reward"""
        reward = 0.0
        for key, weight in self.reward_weights.items():
            val = metrics.get(key, 0.0)
            if prev_metrics:
                delta = val - prev_metrics.get(key, 0.0)
                reward += weight * delta
            else:
                reward += weight * val
        return reward

    def collect_trajectory(
        self,
        env,
        coordinator_base,
        max_steps: int = 500,
    ) -> Dict:
        """
        收集一条完整轨迹 (on-policy)。

        在每个决策点:
          1. 提取 env_stats + pair_features
          2. Gating 高斯采样 → expert weights + log_prob
          3. Value network → V(s)
          4. Score matrix → 匈牙利匹配 → assignment
          5. 执行 action，获得 reward
          6. 存入 buffer

        Returns:
            收集统计信息
        """
        self.gating.eval()
        self.value_net.eval()
        for e in self.experts:
            e.eval()

        self.buffer.clear()
        obs, info = env.reset()
        total_reward = 0.0
        n_decisions = 0
        prev_metrics = {}
        episode_metrics = []

        for step in range(max_steps):
            task_obs = obs.get("task_observation", {})
            agents = task_obs.get("agents", [])
            transfers = task_obs.get("pending_transfers", [])

            idle_agents = [a for a in agents if a.current_task is None]

            # 无需分配决策时，直接推进
            if not idle_agents or not transfers:
                actions = coordinator_base.decide(obs)
                obs, rewards, terminations, truncations, infos = env.step(actions)
                m = infos.get("metrics", {})
                if prev_metrics:
                    step_reward = self.compute_reward(m, prev_metrics)
                    total_reward += step_reward
                prev_metrics = m
                episode_metrics.append(m)
                if terminations.get("job_done"):
                    break
                continue

            # ---- 提取特征 ----
            extracted = self.feature_extractor.extract(task_obs)
            pair_features_np = extracted["pair_features"]
            env_stats_np = extracted["env_stats"]
            extracted_idle_agents = extracted["idle_agents"]

            n_agv, n_task, _ = pair_features_np.shape
            if n_agv == 0 or n_task == 0:
                actions = coordinator_base.decide(obs)
                obs, rewards, terminations, truncations, infos = env.step(actions)
                m = infos.get("metrics", {})
                if prev_metrics:
                    step_reward = self.compute_reward(m, prev_metrics)
                    total_reward += step_reward
                prev_metrics = m
                episode_metrics.append(m)
                if terminations.get("job_done"):
                    break
                continue

            # ---- PPO: 采样 action ----
            with torch.no_grad():
                pf_tensor = torch.FloatTensor(pair_features_np).to(self.device)
                es_tensor = torch.FloatTensor(env_stats_np).to(self.device)

                score_matrix, sampled_logits, log_prob = self.moe_assigner.forward_with_log_prob(
                    pf_tensor, es_tensor, noise_std=self.noise_std
                )
                value = self.value_net(es_tensor)

            # ---- 匈牙利匹配 ----
            score_np = score_matrix.detach().cpu().numpy()
            assign_result = self.moe_assigner.score_to_assignment(
                score_np, extracted_idle_agents, agents, transfers
            )

            # ---- 执行 action ----
            job_decision = coordinator_base.job_solver.plan(obs.get("job_observation", {}))
            route_decision = coordinator_base.route_solver.plan(obs.get("agent_observation", {}))
            actions = {
                "job_actions": job_decision,
                "agent_actions": route_decision,
                "assign_actions": assign_result,
            }

            obs, rewards, terminations, truncations, infos = env.step(actions)
            m = infos.get("metrics", {})
            step_reward = self.compute_reward(m, prev_metrics)
            prev_metrics = m
            episode_metrics.append(m)

            done = terminations.get("job_done", False)

            # ---- 存入 buffer ----
            self.buffer.add(Transition(
                env_stats=env_stats_np,
                pair_features=pair_features_np,
                sampled_logits=sampled_logits.detach().cpu().numpy(),
                log_prob=log_prob.item() if isinstance(log_prob, torch.Tensor) else log_prob,
                value=value.item() if isinstance(value, torch.Tensor) else value,
                reward=step_reward,
                done=done,
            ))

            total_reward += step_reward
            n_decisions += 1

            if done:
                break

        return {
            "total_reward": total_reward,
            "n_decisions": n_decisions,
            "n_steps": step + 1,
            "final_metrics": episode_metrics[-1] if episode_metrics else {},
        }

    def ppo_update(self) -> Dict:
        """
        PPO 更新: 使用收集的轨迹进行多 epoch 梯度更新。

        Loss = L_CLIP + c1 * L_VF - c2 * H(π)

        Returns:
            训练统计信息
        """
        if len(self.buffer) == 0:
            return {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

        data = self.buffer.get_tensors(self.device)
        env_stats = data["env_stats"]           # [T, stats_dim]
        sampled_logits = data["sampled_logits"] # [T, n_experts]
        old_log_probs = data["old_log_probs"]   # [T]
        old_values = data["old_values"]         # [T]
        rewards = data["rewards"]               # [T]
        dones = data["dones"]                   # [T]

        # ---- GAE ----
        with torch.no_grad():
            advantages, returns = compute_gae(
                rewards, old_values, dones,
                gamma=self.gamma, lam=self.gae_lambda,
            )
            # 标准化优势
            adv_std = advantages.std()
            if adv_std > 1e-8:
                advantages = (advantages - advantages.mean()) / adv_std

        T = len(self.buffer)
        total_loss_sum = 0.0
        policy_loss_sum = 0.0
        value_loss_sum = 0.0
        entropy_sum = 0.0
        n_updates = 0

        # ---- 多 epoch PPO 更新 ----
        for epoch in range(self.ppo_epochs):
            # 随机打乱索引
            indices = torch.randperm(T).tolist()

            for start in range(0, T, self.mini_batch_size):
                end = min(start + self.mini_batch_size, T)
                batch_idx = indices[start:end]

                b_env_stats = env_stats[batch_idx]              # [B, stats_dim]
                b_sampled_logits = sampled_logits[batch_idx]    # [B, n_experts]
                b_old_log_probs = old_log_probs[batch_idx]      # [B]
                b_advantages = advantages[batch_idx]            # [B]
                b_returns = returns[batch_idx]                  # [B]

                # ---- 重算 log_prob 和 entropy ----
                new_log_probs, entropy = self.gating.evaluate(
                    b_env_stats, b_sampled_logits, noise_std=self.noise_std
                )

                # ---- PPO Clipped Surrogate ----
                ratio = torch.exp(new_log_probs - b_old_log_probs)
                surr1 = ratio * b_advantages
                surr2 = torch.clamp(
                    ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon
                ) * b_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # ---- Value Loss ----
                new_values = self.value_net(b_env_stats)
                value_loss = (new_values - b_returns).pow(2).mean()

                # ---- Entropy Bonus ----
                entropy_bonus = entropy.mean()

                # ---- Total Loss ----
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy_bonus

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.gating.parameters()) + list(self.value_net.parameters()),
                    self.grad_clip,
                )
                self.optimizer.step()

                total_loss_sum += loss.item()
                policy_loss_sum += policy_loss.item()
                value_loss_sum += value_loss.item()
                entropy_sum += entropy_bonus.item()
                n_updates += 1

        # ---- 噪声衰减 ----
        self.noise_std = max(self.noise_std * self.noise_std_decay, self.noise_std_end)

        return {
            "loss": total_loss_sum / max(n_updates, 1),
            "policy_loss": policy_loss_sum / max(n_updates, 1),
            "value_loss": value_loss_sum / max(n_updates, 1),
            "entropy": entropy_sum / max(n_updates, 1),
            "n_updates": n_updates,
        }

    def train_episode(
        self,
        env,
        coordinator_base,
        max_steps: int = 500,
    ) -> Dict:
        """
        一个完整的 PPO 训练 episode:
          1. collect_trajectory: 收集 on-policy 轨迹
          2. ppo_update: 多 epoch 梯度更新

        Returns:
            训练统计信息
        """
        # 1. 收集轨迹
        collect_stats = self.collect_trajectory(env, coordinator_base, max_steps=max_steps)

        # 2. PPO 更新
        self.gating.train()
        self.value_net.train()
        for e in self.experts:
            e.train()

        update_stats = self.ppo_update()

        stats = {
            **collect_stats,
            **update_stats,
            "noise_std": self.noise_std,
        }
        self.training_log.append(stats)
        return stats

    def get_expert_weights_snapshot(self) -> Dict[str, list]:
        """获取当前所有专家的 linear 层权重快照"""
        snapshot = {}
        for i, expert in enumerate(self.experts):
            w = expert.linear.weight.detach().cpu().numpy().flatten().tolist()
            snapshot[f"expert_{i}"] = w
        return snapshot

    def get_gating_weights(self, env_stats: np.ndarray) -> np.ndarray:
        """获取给定环境状态下的门控权重"""
        with torch.no_grad():
            es = torch.FloatTensor(env_stats).to(self.device)
            w = self.gating(es).cpu().numpy()
        return w

    def get_value_estimate(self, env_stats: np.ndarray) -> float:
        """获取给定环境状态下的价值估计"""
        with torch.no_grad():
            es = torch.FloatTensor(env_stats).to(self.device)
            v = self.value_net(es).cpu().item()
        return v

    def save(self, path: str = None):
        """保存模型"""
        path = path or str(self.save_dir / "moe_ppo_model.pt")
        state = {
            "gating_state": self.gating.state_dict(),
            "value_state": self.value_net.state_dict(),
            "experts_state": [e.state_dict() for e in self.experts],
            "optimizer_state": self.optimizer.state_dict(),
            "noise_std": self.noise_std,
            "training_log": self.training_log,
        }
        torch.save(state, path)
        print(f"Model saved to {path}")

    def load(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.gating.load_state_dict(checkpoint["gating_state"])
        self.value_net.load_state_dict(checkpoint["value_state"])
        for i, e_state in enumerate(checkpoint["experts_state"]):
            self.experts[i].load_state_dict(e_state)
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.noise_std = checkpoint.get("noise_std", self.noise_std)
        self.training_log = checkpoint.get("training_log", [])
        print(f"Model loaded from {path}")

    def export_numpy(self, path: str = None):
        """
        导出为纯 numpy 推理参数 (无需 torch)。
        """
        path = path or str(self.save_dir / "moe_ppo_numpy.npz")
        params = {}

        # 门控网络
        gating_sd = self.gating.state_dict()
        params["gating_encoder_0_W"] = gating_sd["encoder.0.weight"].numpy()
        params["gating_encoder_0_b"] = gating_sd["encoder.0.bias"].numpy()
        params["gating_encoder_2_W"] = gating_sd["encoder.2.weight"].numpy()
        params["gating_encoder_2_b"] = gating_sd["encoder.2.bias"].numpy()
        params["gating_router_W"] = gating_sd["router.weight"].numpy()
        params["gating_router_b"] = gating_sd["router.bias"].numpy()

        # 价值网络
        value_sd = self.value_net.state_dict()
        params["value_0_W"] = value_sd["net.0.weight"].numpy()
        params["value_0_b"] = value_sd["net.0.bias"].numpy()
        params["value_2_W"] = value_sd["net.2.weight"].numpy()
        params["value_2_b"] = value_sd["net.2.bias"].numpy()
        params["value_4_W"] = value_sd["net.4.weight"].numpy()
        params["value_4_b"] = value_sd["net.4.bias"].numpy()

        # 专家
        for i, expert in enumerate(self.experts):
            sd = expert.state_dict()
            params[f"expert_{i}_linear_W"] = sd["linear.weight"].numpy()
            params[f"expert_{i}_linear_b"] = sd["linear.bias"].numpy()
            params[f"expert_{i}_nl_W1"] = sd["nonlinear.0.weight"].numpy()
            params[f"expert_{i}_nl_b1"] = sd["nonlinear.0.bias"].numpy()
            params[f"expert_{i}_nl_W2"] = sd["nonlinear.2.weight"].numpy()
            params[f"expert_{i}_nl_b2"] = sd["nonlinear.2.bias"].numpy()

        np.savez(path, **params)
        print(f"Numpy parameters exported to {path}")
