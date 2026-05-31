"""
GRPO 训练器 — Group Relative Policy Optimization for MoE

训练流程:
1. 运行仿真，在每个决策点采样 K 组专家权重
2. 每组权重 → 融合 Score Matrix → 匈牙利匹配 → 仿真评估 → reward
3. 组内相对排名计算 advantage
4. GRPO loss 更新: 门控网络 + 所有专家 + Encoder

Reward 设计:
  r_step = -α × Δ(transport_delay_ratio)
         - β × Δ(machine_starvation_ratio)
         + γ × Δ(agv_loaded_utilization)
"""

import os
import time
import json
from pathlib import Path
from typing import Dict, List, Optional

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
from .expert import create_expert_pool, experts_parameters
from .gating_network import GatingNetwork
from .moe_assigner import MoEAssigner


class MoEGRPOTrainer:
    """
    MoE-GRPO 训练器

    同时更新门控网络和专家网络参数。
    """

    def __init__(
        self,
        # 专家配置
        expert_configs: list = None,
        hidden_dim_expert: int = 16,
        hidden_dim_gating: int = 64,
        # GRPO 参数
        k_samples: int = 4,
        rollout_steps: int = 20,
        tau_start: float = 1.0,
        tau_end: float = 0.3,
        tau_decay: float = 0.995,
        # 优化参数
        lr_gating: float = 3e-4,
        lr_expert: float = 1e-3,
        grad_clip: float = 1.0,
        # Reward 权重
        reward_weights: Dict[str, float] = None,
        # 其他
        device: str = "cpu",
        save_dir: str = "./moe_grpo_checkpoints",
    ):
        if not HAS_TORCH:
            raise ImportError("MoE-GRPO Trainer 需要 PyTorch")

        self.device = device
        self.k_samples = k_samples
        self.rollout_steps = rollout_steps
        self.tau = tau_start
        self.tau_end = tau_end
        self.tau_decay = tau_decay
        self.grad_clip = grad_clip
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # Reward 权重
        self.reward_weights = reward_weights or {
            "transport_delay_ratio": -1.0,
            "machine_waiting_for_inbound_transfer_ratio": -2.0,
            "swap_conflict_count": -0.5,
            "agv_loaded_utilization": 0.3,
        }

        # 创建专家池
        self.experts = create_expert_pool(expert_configs)
        n_experts = len(self.experts)

        # 创建门控网络
        self.gating = GatingNetwork(
            stats_dim=7,
            hidden_dim=hidden_dim_gating,
            n_experts=n_experts,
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

        # 优化器: 门控网络和专家网络分开学习率
        gating_params = list(self.gating.parameters())
        expert_params = experts_parameters(self.experts)

        self.optimizer = Adam([
            {"params": gating_params, "lr": lr_gating},
            {"params": expert_params, "lr": lr_expert},
        ])

        self.feature_extractor = FeatureExtractor()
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
        # 设置为训练模式
        self.gating.train()
        for e in self.experts:
            e.train()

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

            idle_agents = [a for a in agents if a.current_task is None]
            if not idle_agents or not transfers:
                actions = coordinator_base.decide(obs)
                obs, rewards, terminations, truncations, infos = env.step(actions)
                if terminations.get("job_done"):
                    break
                continue

            # ---- 提取特征 ----
            extracted = self.feature_extractor.extract(task_obs)
            pair_features = torch.FloatTensor(extracted["pair_features"]).to(self.device)
            env_stats = torch.FloatTensor(extracted["env_stats"]).to(self.device)
            extracted_idle_agents = extracted["idle_agents"]

            n_agv, n_task, _ = extracted["pair_features"].shape
            if n_agv == 0 or n_task == 0:
                actions = coordinator_base.decide(obs)
                obs, rewards, terminations, truncations, infos = env.step(actions)
                if terminations.get("job_done"):
                    break
                continue

            # ---- GRPO: 采样 K 组权重 ----
            k_scores, log_probs, k_weights = self.moe_assigner.forward_k(
                pair_features, env_stats, k=self.k_samples, tau=self.tau
            )
            # k_scores: [K, n_agv, n_task]
            k_scores_np = k_scores.detach().cpu().numpy()

            # ---- 每组权重 → rollout 评估 ----
            k_rewards = []
            for ki in range(self.k_samples):
                score_matrix = k_scores_np[ki]
                assign_result = self.moe_assigner.score_to_assignment(
                    score_matrix, extracted_idle_agents, agents, transfers
                )

                # 构建完整 actions
                job_decision = coordinator_base.job_solver.plan(obs.get("job_observation", {}))
                route_decision = coordinator_base.route_solver.plan(obs.get("agent_observation", {}))
                actions = {
                    "job_actions": job_decision,
                    "agent_actions": route_decision,
                    "assign_actions": assign_result,
                }

                # Rollout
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
                    actions = coordinator_base.decide(temp_obs)

                k_rewards.append(rollout_reward)

            # ---- GRPO 更新 ----
            rewards_tensor = torch.FloatTensor(k_rewards).to(self.device)
            advantages = rewards_tensor - rewards_tensor.mean()
            std = advantages.std()
            if std > 1e-8:
                advantages = advantages / std

            loss = torch.tensor(0.0, device=self.device)
            for ki in range(self.k_samples):
                loss -= advantages[ki] * log_probs[ki]
            loss = loss / self.k_samples

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.gating.parameters()) + experts_parameters(self.experts),
                self.grad_clip,
            )
            self.optimizer.step()

            total_loss += loss.item()
            total_reward += np.mean(k_rewards)
            n_decisions += 1

            # 用最佳方案推进仿真
            best_ki = int(np.argmax(k_rewards))
            best_score = k_scores_np[best_ki]
            assign_result = self.moe_assigner.score_to_assignment(
                best_score, extracted_idle_agents, agents, transfers
            )
            job_decision = coordinator_base.job_solver.plan(obs.get("job_observation", {}))
            route_decision = coordinator_base.route_solver.plan(obs.get("agent_observation", {}))
            actions = {
                "job_actions": job_decision,
                "agent_actions": route_decision,
                "assign_actions": assign_result,
            }
            obs, rewards, terminations, truncations, infos = env.step(actions)
            m = infos.get("metrics", {})
            episode_metrics.append(m)
            prev_metrics = m

            if terminations.get("job_done"):
                break

        # 温度衰减
        self.tau = max(self.tau * self.tau_decay, self.tau_end)

        stats = {
            "loss": total_loss / max(n_decisions, 1),
            "avg_reward": total_reward / max(n_decisions, 1),
            "n_decisions": n_decisions,
            "tau": self.tau,
            "final_metrics": episode_metrics[-1] if episode_metrics else {},
        }
        self.training_log.append(stats)
        return stats

    def get_expert_weights_snapshot(self) -> Dict[str, list]:
        """获取当前所有专家的 linear 层权重快照 (用于分析训练进度)"""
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

    def save(self, path: str = None):
        """保存模型"""
        path = path or str(self.save_dir / "moe_grpo_model.pt")
        state = {
            "gating_state": self.gating.state_dict(),
            "experts_state": [e.state_dict() for e in self.experts],
            "optimizer_state": self.optimizer.state_dict(),
            "tau": self.tau,
            "training_log": self.training_log,
        }
        torch.save(state, path)
        print(f"Model saved to {path}")

    def load(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.gating.load_state_dict(checkpoint["gating_state"])
        for i, e_state in enumerate(checkpoint["experts_state"]):
            self.experts[i].load_state_dict(e_state)
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.tau = checkpoint.get("tau", self.tau)
        self.training_log = checkpoint.get("training_log", [])
        print(f"Model loaded from {path}")

    def export_numpy(self, path: str = None):
        """
        导出为纯 numpy 推理参数 (无需 torch)。

        保存为 .npz 文件，包含:
        - gating_encoder_W1, gating_encoder_b1, gating_encoder_W2, gating_encoder_b2
        - gating_router_W, gating_router_b
        - expert_i_linear_W, expert_i_linear_b
        - expert_i_nonlinear_W1, expert_i_nonlinear_b1, expert_i_nonlinear_W2, expert_i_nonlinear_b2
        """
        path = path or str(self.save_dir / "moe_grpo_numpy.npz")
        params = {}

        # 门控网络
        gating_sd = self.gating.state_dict()
        params["gating_encoder_0_W"] = gating_sd["encoder.0.weight"].numpy()
        params["gating_encoder_0_b"] = gating_sd["encoder.0.bias"].numpy()
        params["gating_encoder_2_W"] = gating_sd["encoder.2.weight"].numpy()
        params["gating_encoder_2_b"] = gating_sd["encoder.2.bias"].numpy()
        params["gating_router_W"] = gating_sd["router.weight"].numpy()
        params["gating_router_b"] = gating_sd["router.bias"].numpy()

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
