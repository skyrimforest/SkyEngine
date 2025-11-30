'''
@Project ：SkyEngine 
@File    ：solver_v1.py.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/11/30 14:42
'''
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


class AdvancedAGVTimePredictor(nn.Module):
    def __init__(self, map_channels=3, job_feat_dim=10, embed_dim=64):
        super().__init__()

        # --- 右塔：环境塔 (CNN 处理网格地图) ---
        self.map_encoder = nn.Sequential(
            nn.Conv2d(map_channels, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(32 * 16, embed_dim)
        )

        # --- 左塔：任务态势塔 (Transformer 处理任务队列) ---
        # 输入维度: job_feat_dim (包括: 起点x,y, 终点x,y, 紧急度, 任务类型embedding...)
        self.job_embedding = nn.Linear(job_feat_dim, embed_dim)

        # 使用 Transformer Encoder 来聚合所有并发任务的信息 (Context)
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=4, dim_feedforward=128, batch_first=True)
        self.job_context_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # --- 融合与预测 ---
        self.fusion = nn.Linear(embed_dim * 3, 128)  # Map + Global_Context + Target_Task

        self.head_mu = nn.Linear(128, 1)  # 预测时间均值
        self.head_var = nn.Linear(128, 1)  # 预测时间方差 (log space)

    def forward(self, map_data, all_jobs_list, target_job_idx):
        """
        map_data: (Batch, C, H, W) - AGV地图状态
        all_jobs_list: (Batch, Max_Jobs, Feat_Dim) - 当前所有的待运送任务(Padding到最大长度)
        target_job_idx: (Batch) - 指示哪一个是我们当前要预测的特定任务(candidate assignment)
        """
        batch_size = map_data.size(0)

        # 1. 右塔：编码物理环境
        env_feat = self.map_encoder(map_data)  # (Batch, Embed)

        # 2. 左塔：编码任务态势
        # 先把特征映射到向量空间
        job_feats = self.job_embedding(all_jobs_list)  # (Batch, Seq_Len, Embed)

        # 注意力机制提取全局上下文 (捕捉 "现在很忙" 这种特征)
        # 输出是包含了上下文信息的每个任务的特征
        context_feats = self.job_context_encoder(job_feats)  # (Batch, Seq_Len, Embed)

        # 3. 提取 "全局上下文向量" (例如对所有任务取平均，代表整体拥堵度)
        global_demand = torch.mean(context_feats, dim=1)  # (Batch, Embed)

        # 4. 提取 "目标任务向量" (我们具体关心的那个 Assignment)
        # target_job_idx 需要构造成 gather 的索引
        idx = target_job_idx.view(batch_size, 1, 1).expand(-1, -1, context_feats.size(-1))
        target_feat = torch.gather(context_feats, 1, idx).squeeze(1)  # (Batch, Embed)

        # 5. 拼接：环境 + 全局需求压力 + 目标任务具体特征
        combined = torch.cat([env_feat, global_demand, target_feat], dim=1)

        # 6. 预测
        x = F.relu(self.fusion(combined))
        mu = self.head_mu(x)
        log_var = self.head_var(x)
        var = torch.exp(log_var)  # 保证方差为正

        return mu, var



