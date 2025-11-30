'''
@Project ：SkyEngine 
@File    ：mock_dataset_v1.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/11/30 14:43
'''
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

class SimulationDataset(Dataset):
    def __init__(self, num_samples=1000, map_size=64, max_jobs=10):
        self.num_samples = num_samples
        self.map_size = map_size
        self.max_jobs = max_jobs

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # 1. 模拟地图 (通道0: 障碍, 通道1: AGV位置, 通道2: 拥堵热力)
        map_data = torch.randn(3, self.map_size, self.map_size)

        # 2. 模拟任务列表 (N个任务，每个任务10维特征)
        # 特征: [Start_X, Start_Y, End_X, End_Y, Priority, Create_Time, ...]
        num_active_jobs = torch.randint(1, self.max_jobs, (1,)).item()
        jobs = torch.randn(self.max_jobs, 10)
        # Padding: 将非活跃任务置0 (真实代码中最好配合Mask)
        if num_active_jobs < self.max_jobs:
            jobs[num_active_jobs:] = 0

        # 3. 指定其中一个是我们的 "目标候选任务"
        target_idx = torch.randint(0, num_active_jobs, (1,)).item()

        # 4. 模拟真实耗时 (Label)
        # 假设距离越远、任务越多，时间越长 (加入一些随机噪声)
        dist = torch.norm(jobs[target_idx][:2] - jobs[target_idx][2:4])
        congestion = num_active_jobs * 2.0

        true_time = 10.0 + dist * 2.0 + congestion + torch.randn(1).item() * 5.0
        true_time = max(1.0, true_time)  # 时间必须为正

        return {
            'map': map_data,
            'jobs': jobs,
            'target_idx': torch.tensor(target_idx, dtype=torch.long),
            'label_time': torch.tensor([true_time], dtype=torch.float32)
        }



"""
## 1）`map`: 3×64×64

这是“环境状态”。
但你这里用的是 `torch.randn`，所以只是**随机噪声当地图**。

真实场景中应该是：

* 0 通道：障碍物固定地图
* 1 通道：AGV 当前的位置分布
* 2 通道：拥堵或流量热力图（过去若干步统计）

这是非常典型的调度 + 路径规划模型输入形式。

---

## 2）`jobs`: max_jobs × 10

每一行代表一个任务，10 维特征。
你现在是随机生成的。

真实情况中：

* Start_X, Start_Y：任务起点
* End_X, End_Y：任务终点
* Priority：优先级
* Create_Time：任务生成时间
* Deadline：截止时间
* Weight：价值
* Other feature...

如果当前任务数量不满 `max_jobs`，就 padding（设置为0）。

这个 tensor 就代表“当前调度时刻的所有任务信息”。

---

## 3）`target_idx`

**这是你希望模型预测的“哪一个任务”**。

现实中：

* 你可能要给每个任务算一个“耗时 / 延迟 / cost”
* 或者这个用于强化学习的“Q(s,a)” → 其中 `a` 就是选择哪个任务

这里你是随机挑一个任务作为 label 的对象。

---

## 4）`label_time`

你现在用公式模拟：

```
time = 10 + 距离×2 + 拥堵×2 + 噪声
```

真实情况中：
**label 必须通过仿真器 或 真实设备 运行得到**。
---
"""
