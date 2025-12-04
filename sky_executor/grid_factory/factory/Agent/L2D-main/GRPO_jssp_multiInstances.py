from mb_agg import *
from agent_utils import eval_actions
from agent_utils import select_action
from models.actor_critic import ActorCritic
from copy import deepcopy
import torch
import time
import torch.nn as nn
import numpy as np
from Params import configs
from validation import validate

device = torch.device(configs.device)

class Memory:
    def __init__(self):
        self.adj_mb = []
        self.fea_mb = []
        self.candidate_mb = []
        self.mask_mb = []
        self.a_mb = []
        self.r_mb = []
        self.done_mb = []
        self.logprobs = []

    def clear_memory(self):
        del self.adj_mb[:]
        del self.fea_mb[:]
        del self.candidate_mb[:]
        del self.mask_mb[:]
        del self.a_mb[:]
        del self.r_mb[:]
        del self.done_mb[:]
        del self.logprobs[:]

class GRPO:
    def __init__(
        self,
        lr,
        clip_ratio, # 对应 PPO 的 eps_clip
        k_epochs,
        group_size, # GRPO 新增参数：每组有多少个样本
        n_j,
        n_m,
        num_layers,
        neighbor_pooling_type,
        input_dim,
        hidden_dim,
        num_mlp_layers_feature_extract,
        num_mlp_layers_actor,
        hidden_dim_actor,
        # 注意：不再需要 critic 的层数配置，为了兼容接口保留参数但这部分网络不会被训练
        num_mlp_layers_critic=2, 
        hidden_dim_critic=64, 
    ):
        self.lr = lr
        self.clip_ratio = clip_ratio
        self.k_epochs = k_epochs
        self.group_size = group_size

        # 初始化策略网络
        # 注意：这里虽然实例化了 ActorCritic，但在 GRPO 中我们只优化 Actor 部分
        # 如果追求极致性能，应该重写一个 OnlyActor 的模型类
        self.policy = ActorCritic(
            n_j=n_j,
            n_m=n_m,
            num_layers=num_layers,
            learn_eps=False,
            neighbor_pooling_type=neighbor_pooling_type,
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_mlp_layers_feature_extract=num_mlp_layers_feature_extract,
            num_mlp_layers_actor=num_mlp_layers_actor,
            hidden_dim_actor=hidden_dim_actor,
            num_mlp_layers_critic=num_mlp_layers_critic, # 实际上未被使用
            hidden_dim_critic=hidden_dim_critic,         # 实际上未被使用
            device=device,
        )
        self.policy_old = deepcopy(self.policy)
        self.policy_old.load_state_dict(self.policy.state_dict())
        
        # 优化器：只优化 Actor 的参数 (如果有 Critic 参数混在一起，因为计算图不涉及 Critic 输出，梯度这也是0，不影响，但最好显式过滤)
        # 这里假设 ActorCritic 的参数全部放进去，但 Loss 不涉及 Critic，所以 Critic 参数不会更新或随机游走
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer, step_size=configs.decay_step_size, gamma=configs.decay_ratio
        )

    def update(self, memories, n_tasks, g_pool):
        # memories 的长度应该是 num_envs
        # GRPO 假设环境是分组的，比如 num_envs = 16, group_size = 4，则有 4 个不同的问题，每个问题有 4 个副本
        
        ploss_coef = configs.ploss_coef
        entloss_coef = configs.entloss_coef

        # 1. 预处理数据
        rewards_all_env = []
        adj_mb_t_all_env = []
        fea_mb_t_all_env = []
        candidate_mb_t_all_env = []
        mask_mb_t_all_env = []
        a_mb_t_all_env = []
        old_logprobs_mb_t_all_env = []

        # 遍历所有环境收集 Trajectory
        for i in range(len(memories)):
            # 计算每条轨迹的 Return (累计回报)
            # JSSP 通常是最后一步才算总分，或者每步都有负奖励。
            # GRPO 关注的是 Episode 总回报（或者到达同一状态后的后续回报）
            ep_return = sum(memories[i].r_mb) 
            
            # 这里简单处理：将整个 Episode 的 Return 作为一个标量，广播到每一步
            # DeepSeek-R1 的 GRPO 通常针对整个回答打分。
            # 对于 JSSP，每一步动作都贡献了最终结果，所以用最终 Makespan (负值) 作为 Reward
            
            # 注意：原 PPO 代码用了 discount reward 序列。
            # GRPO 中，如果是通过完整 Episode 比较，通常直接用总回报。
            # 为了尽可能贴近原逻辑，我们计算 sum reward。
            rewards_all_env.append(ep_return) 

            # 处理状态数据
            adj_mb_t_all_env.append(aggr_obs(torch.stack(memories[i].adj_mb).to(device), n_tasks))
            
            fea_mb_t = torch.stack(memories[i].fea_mb).to(device)
            fea_mb_t = fea_mb_t.reshape(-1, fea_mb_t.size(-1))
            fea_mb_t_all_env.append(fea_mb_t)
            
            candidate_mb_t_all_env.append(torch.stack(memories[i].candidate_mb).to(device).squeeze())
            mask_mb_t_all_env.append(torch.stack(memories[i].mask_mb).to(device).squeeze())
            a_mb_t_all_env.append(torch.stack(memories[i].a_mb).to(device).squeeze())
            old_logprobs_mb_t_all_env.append(torch.stack(memories[i].logprobs).to(device).squeeze().detach())

        # 2. 计算 Group Relative Advantage
        # list 转 tensor -> [num_envs]
        all_returns = torch.tensor(rewards_all_env, dtype=torch.float32).to(device)
        
        # Reshape 成 [num_groups, group_size]
        # 假设 num_envs 能被 group_size 整除
        num_envs = len(memories)
        num_groups = num_envs // self.group_size
        
        grouped_returns = all_returns.view(num_groups, self.group_size)
        
        # 计算组内均值和标准差
        group_mean = grouped_returns.mean(dim=1, keepdim=True)
        group_std = grouped_returns.std(dim=1, keepdim=True)
        
        # 标准化 (Advantage)
        # [num_groups, group_size]
        grouped_advantages = (grouped_returns - group_mean) / (group_std + 1e-8)
        
        # 展平回 [num_envs]
        # 注意：这个 Advantage 是针对整个 Episode 的，对于 Episode 中的每一步 step，advantage 都是这个值
        flat_advantages = grouped_advantages.view(-1)

        # 3. 准备 Batch 数据用于网络前向传播
        mb_g_pool = g_pool_cal(g_pool, torch.stack(memories[0].adj_mb).to(device).shape, n_tasks, device)

        # 4. 训练循环
        for _ in range(self.k_epochs):
            loss_sum = 0
            # 遍历每个环境 (这里为了简单，实际上可以 Batch 处理所有环境的数据)
            # 原代码是逐个环境 update，这里保持一致，但在 Loss 计算时引入 Group Advantage
            
            for i in range(num_envs):
                # 这一步的 Advantage
                adv = flat_advantages[i]

                # 获取当前策略的输出
                # 注意：我们忽略 vals 输出
                pis, _ = self.policy(
                    x=fea_mb_t_all_env[i],
                    graph_pool=mb_g_pool,
                    adj=adj_mb_t_all_env[i],
                    candidate=candidate_mb_t_all_env[i],
                    mask=mask_mb_t_all_env[i],
                    padded_nei=None,
                )

                # 计算 Log Prob
                logprobs, ent_loss = eval_actions(pis.squeeze(), a_mb_t_all_env[i])
                
                # Ratio
                ratios = torch.exp(logprobs - old_logprobs_mb_t_all_env[i].detach())
                
                # PPO Loss (Surrogate Loss)
                # GRPO 直接使用 Group Advantage 替代了 GAE
                surr1 = ratios * adv
                surr2 = torch.clamp(ratios, 1 - self.clip_ratio, 1 + self.clip_ratio) * adv
                
                # 注意：adv 已经是标量（针对整个 episode），但 ratios 是 [steps] 维度的
                # 我们希望优化每一个 step 的动作，使其指向高分 trajectory
                p_loss = -torch.min(surr1, surr2).mean()
                
                # Entropy Loss
                ent_loss = -ent_loss.clone()

                # 总 Loss (无 Critic Loss)
                loss = ploss_coef * p_loss + entloss_coef * ent_loss
                loss_sum += loss
            
            self.optimizer.zero_grad()
            # 注意：原代码是将 loss 累加后 backward，这意味着 batch size = num_envs * steps
            # 这里保持原逻辑
            (loss_sum / num_envs).backward() 
            self.optimizer.step()

        # Update old policy
        self.policy_old.load_state_dict(self.policy.state_dict())
        if configs.decayflag:
            self.scheduler.step()
        
        return loss_sum.item(), 0.0 # Return 0 for v_loss as it doesn't exist

def main():
    from JSSP_Env import SJSSP
    from uniform_instance_gen import uni_instance_gen

    # GRPO 配置
    group_size = 4 # 每组4个环境处理同一个问题
    assert configs.num_envs % group_size == 0, "num_envs must be divisible by group_size"
    num_problem_instances = configs.num_envs // group_size

    # 初始化环境
    envs = [SJSSP(n_j=configs.n_j, n_m=configs.n_m) for _ in range(configs.num_envs)]
    
    # 数据生成器
    data_generator = uni_instance_gen

    # 加载验证集 (保持不变)
    dataLoaded = np.load(f"./DataGen/generatedData{configs.n_j}_{configs.n_m}_Seed{configs.np_seed_validation}.npy")
    vali_data = []
    for i in range(dataLoaded.shape[0]):
        vali_data.append((dataLoaded[i][0], dataLoaded[i][1]))

    # 设置种子
    torch.manual_seed(configs.torch_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(configs.torch_seed)
    np.random.seed(configs.np_seed_train)

    memories = [Memory() for _ in range(configs.num_envs)]

    # 实例化 GRPO
    grpo = GRPO(
        lr=configs.lr,
        clip_ratio=configs.eps_clip,
        k_epochs=configs.k_epochs,
        group_size=group_size, # 传入 Group Size
        n_j=configs.n_j,
        n_m=configs.n_m,
        num_layers=configs.num_layers,
        neighbor_pooling_type=configs.neighbor_pooling_type,
        input_dim=configs.input_dim,
        hidden_dim=configs.hidden_dim,
        num_mlp_layers_feature_extract=configs.num_mlp_layers_feature_extract,
        num_mlp_layers_actor=configs.num_mlp_layers_actor,
        hidden_dim_actor=configs.hidden_dim_actor,
    )

    g_pool_step = g_pool_cal(
        graph_pool_type=configs.graph_pool_type,
        batch_size=torch.Size([1, configs.n_j * configs.n_m, configs.n_j * configs.n_m]),
        n_nodes=configs.n_j * configs.n_m,
        device=device,
    )

    log = []
    validation_log = []
    record = 100000

    for i_update in range(configs.max_updates):
        ep_rewards = [0 for _ in range(configs.num_envs)]
        adj_envs = []
        fea_envs = []
        candidate_envs = []
        mask_envs = []

        # === 关键变化：生成 Group 数据 ===
        # 我们只生成 num_problem_instances 个问题，而不是 num_envs 个
        current_problems = []
        for _ in range(num_problem_instances):
             current_problems.append(data_generator(n_j=configs.n_j, n_m=configs.n_m, low=configs.low, high=configs.high))
        
        # 将这些问题分配给环境：Env 0-3 用 Problem 0, Env 4-7 用 Problem 1 ...
        for i, env in enumerate(envs):
            problem_idx = i // group_size
            problem_data = current_problems[problem_idx]
            
            # Reset 环境
            # 注意：这里我们传入的是同一个 problem_data 的深拷贝或引用
            # 必须确保环境内部使用的是同一份数据
            adj, fea, candidate, mask = env.reset(problem_data)
            
            adj_envs.append(adj)
            fea_envs.append(fea)
            candidate_envs.append(candidate)
            mask_envs.append(mask)
            ep_rewards[i] = -env.initQuality

        # 采样 Loop (保持不变，只是 Policy 现在只输出动作概率)
        while True:
            fea_tensor_envs = [torch.from_numpy(np.copy(fea)).to(device) for fea in fea_envs]
            adj_tensor_envs = [torch.from_numpy(np.copy(adj)).to(device).to_sparse() for adj in adj_envs]
            candidate_tensor_envs = [torch.from_numpy(np.copy(candidate)).to(device) for candidate in candidate_envs]
            mask_tensor_envs = [torch.from_numpy(np.copy(mask)).to(device) for mask in mask_envs]

            with torch.no_grad():
                action_envs = []
                a_idx_envs = []
                for i in range(configs.num_envs):
                    # GRPO Policy 只有 pi，忽略第二个返回值 (vals)
                    pi, _ = grpo.policy_old(
                        x=fea_tensor_envs[i],
                        graph_pool=g_pool_step,
                        padded_nei=None,
                        adj=adj_tensor_envs[i],
                        candidate=candidate_tensor_envs[i].unsqueeze(0),
                        mask=mask_tensor_envs[i].unsqueeze(0),
                    )
                    action, a_idx = select_action(pi, candidate_envs[i], memories[i])
                    action_envs.append(action)
                    a_idx_envs.append(a_idx)

            # Step 环境
            adj_envs = []
            fea_envs = []
            candidate_envs = []
            mask_envs = []
            
            all_done = True
            for i in range(configs.num_envs):
                memories[i].adj_mb.append(adj_tensor_envs[i])
                memories[i].fea_mb.append(fea_tensor_envs[i])
                memories[i].candidate_mb.append(candidate_tensor_envs[i])
                memories[i].mask_mb.append(mask_tensor_envs[i])
                memories[i].a_mb.append(a_idx_envs[i])

                adj, fea, reward, done, candidate, mask = envs[i].step(action_envs[i].item())
                
                adj_envs.append(adj)
                fea_envs.append(fea)
                candidate_envs.append(candidate)
                mask_envs.append(mask)
                ep_rewards[i] += reward
                memories[i].r_mb.append(reward)
                memories[i].done_mb.append(done)
                
                if not done:
                    all_done = False
            
            if all_done:
                break
        
        # JSSP 奖励修正 (减去初始 Quality 得到 Makespan 相关的负值)
        for j in range(configs.num_envs):
            ep_rewards[j] -= envs[j].posRewards

        # === Update 使用 GRPO ===
        loss, _ = grpo.update(memories, configs.n_j * configs.n_m, configs.graph_pool_type)
        
        for memory in memories:
            memory.clear_memory()

        mean_rewards_all_env = sum(ep_rewards) / len(ep_rewards)
        log.append([i_update, mean_rewards_all_env])
        
        if (i_update + 1) % 10 == 0:
            print(f"Episode {i_update+1}\t Last reward: {mean_rewards_all_env:.2f}\t Loss: {loss:.4f}")

        # Validation (保持不变)
        if (i_update + 1) % 100 == 0:
            vali_result = -validate(vali_data, grpo.policy).mean()
            validation_log.append(vali_result)
            if vali_result < record:
                torch.save(grpo.policy.state_dict(), f"./grpo_{configs.n_j}_{configs.n_m}.pth")
                record = vali_result
            print("The validation quality is:", vali_result)

if __name__ == "__main__":
    main()