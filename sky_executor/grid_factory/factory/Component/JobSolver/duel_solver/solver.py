import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Residual Conv Block for system tower (right tower)"""
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # Skip connection
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class SystemTower(nn.Module):
    """
    改进的System Tower (右塔) - 环境感知塔
    使用更深的CNN + 残差连接来编码地图和AGV系统状态
    输入: (Batch, 3, Map_H, Map_W) - 障碍物、AGV位置、拥堵热力图
    输出: (Batch, embedding_dim) - 环境特征向量
    """
    def __init__(self, embedding_dim=64):
        super(SystemTower, self).__init__()
        # 初始卷积
        self.conv_init = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )
        
        # 残差块序列 (逐步扩大通道数)
        self.layer1 = nn.Sequential(
            ResidualBlock(16, 32, stride=1),
            ResidualBlock(32, 32, stride=1)
        )
        self.pool1 = nn.MaxPool2d(2)  # H/2, W/2
        
        self.layer2 = nn.Sequential(
            ResidualBlock(32, 64, stride=1),
            ResidualBlock(64, 64, stride=1)
        )
        self.pool2 = nn.MaxPool2d(2)  # H/4, W/4
        
        self.layer3 = nn.Sequential(
            ResidualBlock(64, 128, stride=1),
            ResidualBlock(128, 128, stride=1)
        )
        
        # 自适应池化到固定大小，然后展平
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.fc_layers = nn.Sequential(
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, embedding_dim),
            nn.LayerNorm(embedding_dim)
        )
    
    def forward(self, x):
        # x: (Batch, 3, H, W)
        x = self.conv_init(x)
        x = self.layer1(x)
        x = self.pool1(x)
        x = self.layer2(x)
        x = self.pool2(x)
        x = self.layer3(x)
        x = self.adaptive_pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        return x


class QueryTower(nn.Module):
    """
    改进的Query Tower (左塔) - 任务态势感知塔
    使用Transformer编码器来理解并发任务队列的竞争关系
    输入1: all_jobs_features (Batch, Max_Jobs, job_feat_dim) - 所有待处理任务
    输入2: target_job_idx (Batch,) - 当前决策的目标任务索引
    输出: (Batch, embedding_dim) - 结合全局上下文和目标任务特征
    """
    def __init__(self, job_feat_dim=10, embedding_dim=64):
        super(QueryTower, self).__init__()
        
        # 任务特征投影到embedding空间
        self.job_embedding = nn.Linear(job_feat_dim, embedding_dim)
        
        # Transformer编码器 - 捕捉任务间的竞争关系
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=4,
            dim_feedforward=256,
            dropout=0.1,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        # 全局上下文生成器 (通过多头注意力池化)
        self.global_attention = nn.MultiheadAttention(
            embedding_dim, num_heads=4, dropout=0.1, batch_first=True
        )
    
    def forward(self, all_jobs_features, target_job_idx=None):
        """
        all_jobs_features: (Batch, Seq_Len, job_feat_dim) - 所有任务特征，Seq_Len是最大并发任务数
        target_job_idx: (Batch,) - 要预测的目标任务在all_jobs_features中的索引，可选
        返回: (Batch, embedding_dim) - 融合全局上下文和目标任务的特征
        """
        batch_size = all_jobs_features.size(0)
        
        # 1. 将任务特征投影到embedding空间
        job_embeds = self.job_embedding(all_jobs_features)  # (Batch, Seq_Len, Embed)
        
        # 2. 使用Transformer编码器处理任务间关系
        context_encoded = self.transformer_encoder(job_embeds)  # (Batch, Seq_Len, Embed)
        
        # 3. 生成全局上下文 (所有任务的加权平均，表示系统拥堵度)
        global_context, _ = self.global_attention(
            context_encoded.mean(dim=1, keepdim=True),  # Query: 全局向量
            context_encoded,  # Key/Value: 所有任务
            context_encoded
        )
        global_context = global_context.squeeze(1)  # (Batch, Embed)
        
        # 4. 提取目标任务特征 (如果提供了target_job_idx)
        if target_job_idx is not None:
            idx = target_job_idx.view(batch_size, 1, 1).expand(-1, -1, context_encoded.size(-1))
            target_feat = torch.gather(context_encoded, 1, idx).squeeze(1)  # (Batch, Embed)
            # 融合目标任务和全局上下文
            output = target_feat + global_context  # 残差连接风格
        else:
            output = global_context
        
        return output


class AGVTimePredictor(nn.Module):
    """
    改进的双塔AGV运输时间预测器
    
    架构:
    - System Tower (CNN with ResNet): 编码物理环境状态 (地图、障碍、拥堵)
    - Query Tower (Transformer): 编码任务队列的竞争关系和目标任务特征
    - Fusion & Prediction: 结合两个塔的输出，预测运输时间及不确定性
    
    输入:
    - system_map: (Batch, 3, H, W) - 环境地图 (障碍、AGV位置、拥堵热力图)
    - all_jobs: (Batch, Max_Jobs, job_feat_dim) - 所有待处理任务特征
    - target_jobs: (Batch, N_Candidates, 5) - 候选机器的路径特征 [start_x, start_y, end_x, end_y, priority]
    - target_job_idx: (Batch, N_Candidates) - 在all_jobs中的目标任务索引
    
    输出:
    - mu: (Batch, N_Candidates) - 预测时间均值
    - sigma: (Batch, N_Candidates) - 预测时间标准差
    """
    def __init__(self, map_size=100, embedding_dim=64, job_feat_dim=10):
        super(AGVTimePredictor, self).__init__()
        self.embedding_dim = embedding_dim
        
        # 右塔：环境感知 (物理供给侧)
        self.system_tower = SystemTower(embedding_dim=embedding_dim)
        
        # 左塔：任务态势感知 (需求侧)
        self.query_tower = QueryTower(job_feat_dim=job_feat_dim, embedding_dim=embedding_dim)
        
        # 候选机器特征编码 (简单路径编码)
        self.candidate_encoder = nn.Sequential(
            nn.Linear(5, 32),
            nn.ReLU(),
            nn.Linear(32, embedding_dim),
            nn.LayerNorm(embedding_dim)
        )
        
        # 融合与预测头
        # 输入: 环境特征 + 任务上下文 + 候选机器特征
        self.fusion = nn.Sequential(
            nn.Linear(embedding_dim * 3, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # 输出头：时间均值和方差
        self.mean_head = nn.Linear(128, 1)      # 预测时间均值
        self.log_var_head = nn.Linear(128, 1)   # 预测对数方差
        
        # --- 交互层与输出 ---
        # 拼接两个塔的特征
        self.predict_head = nn.Sequential(
            nn.Linear(embedding_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        
        # 输出头：时间均值和方差
        self.mean_head = nn.Linear(128, 1)      # 预测时间均值
        self.log_var_head = nn.Linear(128, 1)   # 预测对数方差
    
    def forward(self, system_map, all_jobs, target_jobs, target_job_idx=None):
        """
        前向传播
        
        Args:
            system_map: (Batch, 3, H, W) - 环境地图
            all_jobs: (Batch, Max_Jobs, job_feat_dim) - 所有待处理任务
            target_jobs: (Batch, N_Candidates, 5) - 候选机器特征
            target_job_idx: (Batch, N_Candidates) or None - 目标任务在all_jobs中的索引
        
        Returns:
            mu: (Batch, N_Candidates) - 预测时间均值
            sigma: (Batch, N_Candidates) - 预测时间标准差
        """
        batch_size, n_candidates = target_jobs.size(0), target_jobs.size(1)
        
        # 1. 右塔：编码物理环境
        env_feat = self.system_tower(system_map)  # (Batch, Embed)
        
        # 2. 左塔：编码任务队列上下文
        # 如果target_job_idx提供，提取对应的目标任务特征；否则使用全局上下文
        if target_job_idx is not None:
            # target_job_idx: (Batch, N_Candidates)
            # 对每个候选分别提取目标任务特征
            task_context_list = []
            for i in range(n_candidates):
                idx_i = target_job_idx[:, i]  # (Batch,)
                task_ctx = self.query_tower(all_jobs, idx_i)  # (Batch, Embed)
                task_context_list.append(task_ctx)
            task_context = torch.stack(task_context_list, dim=1)  # (Batch, N_Candidates, Embed)
        else:
            # 没有提供目标索引，使用全局上下文
            global_ctx = self.query_tower(all_jobs)  # (Batch, Embed)
            task_context = global_ctx.unsqueeze(1).expand(-1, n_candidates, -1)  # (Batch, N_Candidates, Embed)
        
        # 3. 编码候选机器特征
        flat_candidates = target_jobs.view(-1, 5)  # (Batch*N_Candidates, 5)
        candidate_feat = self.candidate_encoder(flat_candidates)  # (Batch*N_Candidates, Embed)
        candidate_feat = candidate_feat.view(batch_size, n_candidates, -1)  # (Batch, N_Candidates, Embed)
        
        # 4. 扩展环境特征以匹配候选数量
        env_feat_expanded = env_feat.unsqueeze(1).expand(-1, n_candidates, -1)  # (Batch, N_Candidates, Embed)
        
        # 5. 融合三个特征
        combined = torch.cat([env_feat_expanded, task_context, candidate_feat], dim=-1)  # (Batch, N_Candidates, Embed*3)
        
        # 6. 预测
        flat_combined = combined.view(-1, combined.size(-1))  # (Batch*N_Candidates, Embed*3)
        hidden = self.fusion(flat_combined)  # (Batch*N_Candidates, 128)
        
        mu = self.mean_head(hidden)  # (Batch*N_Candidates, 1)
        log_var = self.log_var_head(hidden)  # (Batch*N_Candidates, 1)
        sigma = torch.exp(0.5 * log_var)  # 保证方差为正
        
        # 恢复shape
        mu = mu.view(batch_size, n_candidates)
        sigma = sigma.view(batch_size, n_candidates)
        
        return mu, sigma


# --- 模拟使用场景 ---
if __name__ == "__main__":
    # 假设当前有一个工序，有 3 个机器可选 (Machine A, B, C)
    # 上一个工序在 (10, 10) 结束
    # 同时系统中有 5 个待处理任务
    
    batch_size = 2
    n_candidates = 3
    max_jobs = 5
    job_feat_dim = 10
    map_size = 100
    
    # 构造数据
    # 环境地图 (障碍、AGV位置、拥堵热力图)
    system_map = torch.randn(batch_size, 3, map_size, map_size)
    
    # 所有待处理任务的特征 (例如：[start_x, start_y, end_x, end_y, urgency, job_type_embed...])
    all_jobs = torch.randn(batch_size, max_jobs, job_feat_dim)
    
    # 候选机器的路径特征
    # [start_x, start_y, end_x, end_y, priority]
    target_jobs = torch.tensor([
        [[10., 10., 20., 20., 1.0],
         [10., 10., 50., 50., 1.0],
         [10., 10., 10., 80., 1.0]],
        [[15., 15., 30., 30., 2.0],
         [15., 15., 60., 60., 2.0],
         [15., 15., 20., 80., 2.0]]
    ])
    
    # 目标任务在all_jobs中的索引
    target_job_idx = torch.tensor([
        [0, 1, 2],
        [1, 2, 3]
    ])
    
    # 初始化模型
    model = AGVTimePredictor(map_size=map_size, embedding_dim=64, job_feat_dim=job_feat_dim)
    
    # 预测
    mu, sigma = model(system_map, all_jobs, target_jobs, target_job_idx)
    
    print("改进的双塔模型预测结果:")
    print(f"预测时间均值形状: {mu.shape}")
    print(f"预测时间标准差形状: {sigma.shape}")
    print(f"\n样本0的预测:")
    for i in range(n_candidates):
        print(f"  机器{i+1}: 预计耗时 {mu[0, i].item():.2f}s, 不确定性(Std) {sigma[0, i].item():.2f}s")
    
    print("\n改进点:")
    print("1. System Tower: 使用ResNet风格的残差块，更深的网络，更好的特征学习")
    print("2. Query Tower: 使用Transformer编码器捕捉任务间的竞争关系")
    print("3. 融合策略: 同时考虑物理环境(供给侧)、任务队列压力(需求侧)、候选机器特征")
    print("4. 输出: 预测时间分布(均值+标准差)，支持不确定性建模")
# 上一个工序在 (10, 10) 结束

# 构造数据
# 候选1: (10,10) -> Machine A (20, 20)
# 候选2: (10,10) -> Machine B (50, 50)
# 候选3: (10,10) -> Machine C (10, 80)
# candidates = torch.tensor([[
#     [10., 10., 20., 20., 1.0],
#     [10., 10., 50., 50., 1.0],
#     [10., 10., 10., 80., 1.0]
# ]]) # Batch=1, N=3, Feat=5
#
# # 模拟当前地图 (Batch=1, Channels=3, 100x100 grid)
# current_map = torch.randn(1, 3, 100, 100)
#
# # 初始化模型
# model = AGVTimePredictor(map_size=100)
#
# # 预测
# predicted_time, predicted_uncertainty = model(current_map, candidates)
#
# print("针对三个候选机器的预测结果:")
# for i, (t, s) in enumerate(zip(predicted_time[0], predicted_uncertainty[0])):
#     print(f"机器 {i+1}: 预计耗时 {t.item():.2f}s, 不确定性(Std) {s.item():.2f}")
#


"""
如果 Job Shop 中同时有 10 个任务在等待运输，即使路况（地图）很空闲，AGV 系统的负载（Workload）也很高，导致排队时间变长。如果左塔只看单个任务的坐标，它就变成了“瞎子”，无法感知到任务之间的资源竞争。
左塔不再是简单的“路径编码器”，而是一个**“任务态势感知器（Job State Encoder）”**。

架构修正：引入全局任务上下文
需要让左塔能够回答：“在当前的任务拥挤程度下，分配给这个机器，需要多久？”
    右塔（Supply Side - 供给侧）： 依然处理 AGV 系统的物理状态（位置、地图、拥堵热力图）。
    左塔（Demand Side - 需求侧）： 处理 Job Shop 的当前状态。输入： 不仅仅是当前正在决策的这一个 $O_{ij}$，而是当前所有待运送或正在运送的任务集合。
    编码方式： 使用 Transformer Encoder 或 DeepSets。因为待处理的任务数量是动态的（有时 3 个，有时 20 个），且任务之间没有固定的顺序，Attention 机制可以很好地捕捉任务之间的“竞争关系”。

核心逻辑：
    预测时间 $T = F(\text{物理路况}, \text{当前待处理任务队列的拥挤度}, \text{目标任务的具体特征})$

总结
    这个新版本的代码体现了你思想的升华：
    
    左塔 (Transformer): 捕捉了“任务间的竞争关系”（Contextual Demand）。
    
    右塔 (CNN): 捕捉了“环境的物理限制”（Physical Supply）。
    
    Loss (GaussianNLL): 捕捉了“系统的不确定性”（Risk）。
    
    这已经是一个非常接近工业界落地标准的 Sim2Real 预测模型架构了。你需要做的是搭建一个简单的仿真环境来生成这些训练数据。

"""