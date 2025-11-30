'''
@Project ：SkyEngine 
@File    ：solver_v1_trainer.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/11/30 14:43
'''
from sky_executor.grid_factory.factory.Component.JobSolver.duel_solver.solver_v1 import AdvancedAGVTimePredictor
from sky_executor.grid_factory.factory.Component.JobSolver.duel_solver.mock_dataset_v1 import SimulationDataset
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

def train_model():
    # 参数设置
    BATCH_SIZE = 32
    EPOCHS = 10
    LR = 1e-3

    # 准备数据
    dataset = SimulationDataset(num_samples=2000)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # 初始化模型
    model = AdvancedAGVTimePredictor()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    # Loss 函数
    nll_loss = nn.GaussianNLLLoss()

    model.train()
    print("开始训练 AGV 时间预测器...")

    for epoch in range(EPOCHS):
        total_loss = 0
        for batch in dataloader:
            # 数据搬运到 GPU
            maps = batch['map']
            jobs = batch['jobs']
            target_indices = batch['target_idx']
            true_times = batch['label_time']

            # 前向传播
            pred_mu, pred_var = model(maps, jobs, target_indices)

            # 计算 Loss
            # GaussianNLLLoss 要求 var 是方差
            loss = nll_loss(pred_mu, true_times, pred_var)

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch + 1}/{EPOCHS} | Loss: {avg_loss:.4f}")

    print("训练完成。")
    return model


# 运行训练
if __name__ == "__main__":
    trained_model = train_model()
