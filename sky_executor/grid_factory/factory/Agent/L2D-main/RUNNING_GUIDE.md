# L2D (Learning to Dispatch) 运行指南

## 项目概述
这是一个基于深度强化学习（PPO）的Job Shop Scheduling Problem（JSSP）求解器。采用Graph Neural Networks（GNN）作为特征提取器，用于学习调度策略。

## 环境要求

### 依赖包
```
PyTorch >= 1.6
Gym 0.17.3
NumPy
```

### 安装依赖
```bash
pip install torch==1.6 gym==0.17.3 numpy
```

### Docker 安装（可选）
```bash
# 构建镜像
sudo docker build -t l2d-image .

# 创建容器
sudo docker run --gpus all --name l2d-container -it l2d-image
```

---

## 配置参数

所有参数在 `Params.py` 中配置，主要参数包括：

### 设备配置
```python
--device    cuda (GPU) 或 cpu
```

### 环境参数
```python
--n_j                   job数量（默认15）
--n_m                   机器数量（默认15）
--low                   任务时长下界（默认1）
--high                  任务时长上界（默认99）
--rewardscale          奖励缩放系数
--np_seed_train        训练数据种子（默认200）
--np_seed_validation   验证数据种子（默认200）
--torch_seed           PyTorch随机种子（默认600）
```

### 网络参数
```python
--num_layers                        GNN层数（默认3）
--neighbor_pooling_type            邻域池化类型（默认sum）
--graph_pool_type                  图池化类型（默认average）
--input_dim                         输入特征维度（默认2）
--hidden_dim                        GNN隐藏维度（默认64）
--num_mlp_layers_feature_extract    特征提取MLP层数（默认2）
--hidden_dim_actor                  Actor隐藏维度（默认32）
--hidden_dim_critic                 Critic隐藏维度（默认32）
```

### PPO算法参数
```python
--num_envs              并行环境数（默认4）
--max_updates           训练更新轮数（默认10000）
--lr                    学习率（默认2e-5）
--gamma                 折扣因子（默认1）
--k_epochs              每次更新的训练轮数（默认1）
--eps_clip              PPO剪切参数（默认0.2）
--vloss_coef            Critic损失系数（默认1）
--ploss_coef            Policy损失系数（默认2）
--entloss_coef          熵损失系数（默认0.01）
```

---

## 快速开始

### 1. 推理（使用已训练模型）

#### 方式 A：在自己生成的实例上测试
```bash
python test_learned.py \
    --Pn_j 15 \
    --Pn_m 15 \
    --Nn_j 15 \
    --Nn_m 15 \
    --low 1 \
    --high 99 \
    --seed 200
```

**参数说明：**
- `--Pn_j`, `--Pn_m`：测试实例的规模（15×15）
- `--Nn_j`, `--Nn_m`：加载的预训练模型的训练规模（15×15）
- `--seed`：测试数据生成种子

**预加载的模型位置：** `./SavedNetwork/15_15_1_99.pth`

#### 方式 B：在标准基准集上测试
```bash
python test_learned_on_benchmark.py
```

这会使用 `BenchDataNmpy/` 中的标准基准数据集进行测试。

### 2. 训练

#### 修改训练参数
编辑 `Params.py` 中的相关参数：
```python
parser.add_argument('--n_j', type=int, default=15)      # 改为你想要的job数
parser.add_argument('--n_m', type=int, default=15)      # 改为你想要的机器数
parser.add_argument('--device', type=str, default="cuda")  # 选择device
parser.add_argument('--max_updates', type=int, default=10000)  # 训练轮数
```

#### 开始训练
```bash
python PPO_jssp_multiInstances.py
```

**训练过程：**
1. 初始化4个并行环境
2. 每个update：
   - 收集轨迹数据
   - 计算优势函数和奖励
   - PPO策略更新
   - 每100个episode验证一次模型
3. 在验证集上表现最好的模型自动保存到 `./SavedNetwork/`

**输出日志：**
- `log_15_15_1_99.txt`：训练奖励日志
- `vali_15_15_1_99.txt`：验证结果日志
- `15_15_1_99.pth`：模型检查点

### 3. 验证模型性能

编辑 `validation.py` 的 `__main__` 部分：
```python
python validation.py
```

---

## 详细工作流程

### 训练流程图
```
生成训练数据 (uniform_instance_gen) 
    ↓
初始化PPO Agent和4个JSSP环境
    ↓
FOR each update (max_updates轮):
    FOR each step (直到episode结束):
        ├─ 获取环境观察 (fea, adj, candidate, mask)
        ├─ 使用policy_old预测动作
        ├─ 执行动作，得到奖励和新观察
        └─ 保存到经验池(Memory)
    ↓
    PPO更新 (k_epochs轮):
        ├─ 计算累积奖励和优势函数
        ├─ 计算Policy Loss、Value Loss、Entropy Loss
        ├─ 反向传播更新参数
        └─ 复制权重到policy_old
    ↓
    每100个episode验证一次:
        ├─ 在验证集上评估模型
        └─ 如果效果最好则保存模型
```

### 推理流程图
```
加载预训练模型 (SavedNetwork/*.pth)
    ↓
设置环境参数 (n_j, n_m等)
    ↓
FOR each test instance:
    ├─ 环境reset
    ├─ WHILE episode not done:
    │   ├─ 获取特征和邻接矩阵
    │   ├─ forward pass (推理)
    │   ├─ 贪心选择动作
    │   └─ 环境step
    └─ 记录makespan
    ↓
输出结果统计
```

---

## 关键文件说明

| 文件 | 功能 |
|------|------|
| `Params.py` | 配置文件 |
| `PPO_jssp_multiInstances.py` | PPO训练主程序 |
| `test_learned.py` | 推理脚本 |
| `test_learned_on_benchmark.py` | 基准测试脚本 |
| `validation.py` | 验证函数 |
| `JSSP_Env.py` | Job Shop Scheduling环境 |
| `models/actor_critic.py` | Actor-Critic网络 |
| `models/graphcnn_congForSJSSP.py` | GNN特征提取器 |
| `mb_agg.py` | 图聚合函数 |
| `agent_utils.py` | Agent工具函数 |
| `DataGen/generate_data.py` | 数据生成脚本 |

---

## 常见问题

### Q1: 如何修改测试规模？
在 `test_learned.py` 中修改：
```python
parser.add_argument('--Pn_j', type=int, default=20)  # 改为20×20
parser.add_argument('--Pn_m', type=int, default=20)
```

### Q2: 预训练模型支持哪些规模？
当前 `SavedNetwork/` 包含的模型：
- 6×6, 10×10, 15×15, 20×15, 20×20, 30×15, 30×20, 50×15, 50×20

### Q3: 如何训练新规模的模型？
1. 修改 `Params.py` 中的 `n_j` 和 `n_m`
2. 运行 `python PPO_jssp_multiInstances.py`
3. 模型会自动保存到 `./SavedNetwork/` 中

### Q4: 如何使用GPU加速？
在 `Params.py` 中设置：
```python
parser.add_argument('--device', type=str, default="cuda")
```

### Q5: 训练过程中如何监控进度？
查看输出日志：
```
Episode 100     Last reward: -1234.56    Mean_Vloss: 0.00123456
The validation quality is: -1234.56
```

---

## 数据生成

### 生成自定义训练数据
```bash
cd DataGen
python generate_data.py
```

编辑 `generate_data.py` 中的参数：
```python
n_j = 15  # job数
n_m = 15  # 机器数
num_instances = 100  # 生成实例数
seed = 200
```

---

## 性能优化建议

1. **并行训练**：增加 `--num_envs` 加速数据收集
2. **学习率调度**：启用 `--decayflag=True`
3. **增加训练轮数**：提高 `--max_updates`
4. **调整网络结构**：修改 `--hidden_dim`, `--num_layers`

---

## 参考论文

Zhang et al. (2020). "Learning to Dispatch for Job Shop Scheduling via Deep Reinforcement Learning." NeurIPS.

https://proceedings.neurips.cc/paper/2020/file/11958dfee29b6709f48a9ba0387a2431-Paper.pdf
