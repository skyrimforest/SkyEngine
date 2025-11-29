import torch
import torch.nn as nn
import torch.nn.functional as F

class AGVTimePredictor(nn.Module):
    def __init__(self, map_size, embedding_dim=64):
        super(AGVTimePredictor, self).__init__()
        
        # --- 右塔：System Tower (环境感知) ---
        # 假设输入是一个 Grid Map 的通道 (例如：通道1=障碍物, 通道2=其他AGV位置, 通道3=历史拥堵热力图)
        # 输入形状: (Batch, 3, Map_H, Map_W)
        self.system_tower = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)), # 压缩成固定大小
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, embedding_dim),
            nn.LayerNorm(embedding_dim)
        )
        
        # --- 左塔：Query Tower (具体路径任务) ---
        # 输入: [Start_X, Start_Y, End_X, End_Y, Priority]
        self.query_tower = nn.Sequential(
            nn.Linear(5, 32),
            nn.ReLU(),
            nn.Linear(32, embedding_dim),
            nn.LayerNorm(embedding_dim)
        )
        
        # --- 交互层与输出 ---
        # 拼接两个塔的特征
        self.predict_head = nn.Sequential(
            nn.Linear(embedding_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        
        # 输出层：两个头
        self.mean_head = nn.Linear(32, 1)      # 预测时间均值
        self.log_var_head = nn.Linear(32, 1)   # 预测对数方差 (保证方差非负)

    def forward(self, system_map, task_features):
        """
        system_map: 当前工厂的全局状态图
        task_features: (Batch, N_Candidates, 5) -> 针对一个工序的N个候选机器的路径特征
        """
        batch_size, n_candidates, _ = task_features.size()
        
        # 1. 计算环境特征 (只需要计算一次，然后广播)
        # env_embedding: (Batch, Embedding_Dim)
        env_embedding = self.system_tower(system_map)
        
        # 扩展环境特征以匹配候选机器数量
        # (Batch, N_Candidates, Embedding_Dim)
        env_embedding_expanded = env_embedding.unsqueeze(1).expand(-1, n_candidates, -1)
        
        # 2. 计算任务特征 (对每个候选机器分别计算)
        # task_embedding: (Batch, N_Candidates, Embedding_Dim)
        # 需要先展平处理再变回来
        flat_task = task_features.view(-1, 5)
        flat_task_emb = self.query_tower(flat_task)
        task_embedding = flat_task_emb.view(batch_size, n_candidates, -1)
        
        # 3. 融合
        combined = torch.cat([env_embedding_expanded, task_embedding], dim=-1)
        
        # 4. 预测
        hidden = self.predict_head(combined)
        
        mu = self.mean_head(hidden)       # 形状: (Batch, N_Candidates, 1)
        log_var = self.log_var_head(hidden) # 形状: (Batch, N_Candidates, 1)
        sigma = torch.exp(0.5 * log_var)
        
        return mu.squeeze(-1), sigma.squeeze(-1)

# --- 模拟使用场景 ---

# 假设当前有一个工序，有 3 个机器可选 (Machine A, B, C)
# 上一个工序在 (10, 10) 结束

# 构造数据
# 候选1: (10,10) -> Machine A (20, 20)
# 候选2: (10,10) -> Machine B (50, 50)
# 候选3: (10,10) -> Machine C (10, 80)
candidates = torch.tensor([[
    [10., 10., 20., 20., 1.0], 
    [10., 10., 50., 50., 1.0],
    [10., 10., 10., 80., 1.0]
]]) # Batch=1, N=3, Feat=5

# 模拟当前地图 (Batch=1, Channels=3, 100x100 grid)
current_map = torch.randn(1, 3, 100, 100)

# 初始化模型
model = AGVTimePredictor(map_size=100)

# 预测
predicted_time, predicted_uncertainty = model(current_map, candidates)

print("针对三个候选机器的预测结果:")
for i, (t, s) in enumerate(zip(predicted_time[0], predicted_uncertainty[0])):
    print(f"机器 {i+1}: 预计耗时 {t.item():.2f}s, 不确定性(Std) {s.item():.2f}")