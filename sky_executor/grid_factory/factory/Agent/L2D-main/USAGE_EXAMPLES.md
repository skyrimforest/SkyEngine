# L2D 使用示例与问题排查

## 快速示例

### 1. 最简单的推理（使用预训练模型）

在 L2D-main 目录下运行：

```bash
# 推理：在 15×15 的实例上测试
python test_learned.py

# 或使用快速启动脚本
python quickstart.py inference
```

**说明：**
- 会自动加载 `SavedNetwork/15_15_1_99.pth` 预训练模型
- 测试数据来自 `DataGen/generatedData15_15_Seed200.npy`
- 输出 makespan 结果

### 2. 训练一个新模型

```bash
# 方法1：直接运行（使用 Params.py 中的默认参数）
python PPO_jssp_multiInstances.py

# 方法2：使用快速启动脚本（更方便）
python quickstart.py train --n_j 15 --n_m 15 --max_updates 1000

# 方法3：使用不同规模
python quickstart.py train --n_j 20 --n_m 15 --max_updates 5000
```

**训练过程监控：**
```
Episode 100     Last reward: -1234.56    Mean_Vloss: 0.00123456
The validation quality is: -1234.56
Episode 200     Last reward: -1200.34    Mean_Vloss: 0.00098765
...
```

训练完成后，模型保存在：
- `SavedNetwork/15_15_1_99.pth` （如果是 15×15 规模）
- `log_15_15_1_99.txt` （训练日志）
- `vali_15_15_1_99.txt` （验证日志）

### 3. 在基准数据集上测试

```bash
python test_learned_on_benchmark.py
```

这会在以下数据集上自动测试：
- `BenchDataNmpy/tai15x15.npy`
- `BenchDataNmpy/tai20x15.npy`
- `BenchDataNmpy/tai20x20.npy`
- 等其他基准数据

### 4. 生成自定义训练数据

```bash
# 生成 20×20 规模的 100 个实例
python quickstart.py generate --n_j 20 --n_m 20 --num_instances 100

# 生成后的文件位置：
# DataGen/generatedData20_20_Seed200.npy
```

### 5. 测试自己训练的模型

假设你训练了一个 20×15 的模型：

```bash
python test_learned.py \
    --Pn_j 20 \
    --Pn_m 15 \
    --Nn_j 20 \
    --Nn_m 15 \
    --seed 200
```

---

## 完整工作流示例

### 场景 1：训练并测试一个 20×20 的模型

```bash
# 第 1 步：生成训练数据
python quickstart.py generate --n_j 20 --n_m 20 --num_instances 100

# 第 2 步：训练模型（需要 GPU，否则会很慢）
python quickstart.py train --n_j 20 --n_m 20 --max_updates 5000 --device cuda

# 第 3 步：测试训练好的模型
python test_learned.py --Pn_j 20 --Pn_m 20 --Nn_j 20 --Nn_m 20

# 第 4 步：验证模型（可选）
python validation.py
```

**预计耗时：**
- 数据生成：几秒
- 训练（5000 episode，GPU）：2-4 小时
- 测试：几分钟
- 验证：几分钟

### 场景 2：迁移学习（在新规模上微调）

假设你有 15×15 的预训练模型，想用它初始化 20×20 的训练：

```bash
# 编辑 Params.py，修改模型初始化代码：
# 在 PPO 类的 __init__ 中取消注释并修改：

# self.policy.load_state_dict(
#     torch.load(path='./{}.pth'.format(str(15) + '_' + str(15) + '_' + str(1) + '_' + str(99))))
```

然后训练：
```bash
python quickstart.py train --n_j 20 --n_m 20 --max_updates 3000
```

---

## 常见问题排查

### Q: 运行 test_learned.py 时报错：找不到模型文件

```
FileNotFoundError: SavedNetwork/15_15_1_99.pth not found
```

**解决方案：**
```bash
# 1. 检查模型是否存在
ls SavedNetwork/

# 2. 检查模型名称格式是否正确
# 应该是 SavedNetwork/15_15_1_99.pth
# 格式：{n_j}_{n_m}_{low}_{high}.pth

# 3. 确保 Pn_j, Pn_m, Nn_j, Nn_m 参数正确
python test_learned.py --Pn_j 15 --Pn_m 15 --Nn_j 15 --Nn_m 15
```

### Q: 运行 test_learned.py 时报错：找不到测试数据

```
FileNotFoundError: DataGen/generatedData15_15_Seed200.npy not found
```

**解决方案：**
```bash
# 生成数据
python quickstart.py generate --n_j 15 --n_m 15 --num_instances 100

# 或指定不同的种子
python test_learned.py --seed 200
```

### Q: 训练时出现 CUDA 显存不足错误

```
RuntimeError: CUDA out of memory
```

**解决方案：**
```bash
# 方法1：减少并行环境数
python quickstart.py train --num_envs 2 --n_j 15 --n_m 15

# 方法2：使用 CPU（速度会慢）
python quickstart.py train --device cpu --n_j 15 --n_m 15

# 方法3：减少网络隐藏层维度，编辑 Params.py：
# parser.add_argument('--hidden_dim', type=int, default=32)  # 改从 64 到 32
```

### Q: 训练速度太慢

**解决方案：**
```bash
# 1. 确认在使用 GPU
python quickstart.py check

# 2. 增加并行环境数
python quickstart.py train --num_envs 8 --n_j 15 --n_m 15

# 3. 减少训练轮数（先快速验证代码）
python quickstart.py train --max_updates 100 --n_j 15 --n_m 15

# 4. 减少网络层数，编辑 Params.py：
# parser.add_argument('--num_layers', type=int, default=2)  # 改从 3 到 2
```

### Q: 推理结果质量差（makespan 很大）

**可能原因和解决方案：**

```bash
# 1. 检查是否加载了正确的模型
# 验证 Nn_j 和 Nn_m 与实际保存的模型一致

# 2. 如果模型不是为这个规模训练的，会表现差
# 建议训练一个针对该规模的模型：
python quickstart.py train --n_j 20 --n_m 15 --max_updates 5000

# 3. 增加验证集大小，编辑 Params.py：
# parser.add_argument('--num_envs', type=int, default=8)  # 增加环境数
```

### Q: 验证集的 npy 文件找不到

```
FileNotFoundError: DataGen/generatedData...Seed200.npy not found
```

**解决方案：**
```bash
# 生成验证数据
python DataGen/generate_data.py
# 或在 DataGen 目录下编辑 generate_data.py，改变参数后运行
```

### Q: 导入模块失败

```
ModuleNotFoundError: No module named 'JSSP_Env'
```

**解决方案：**
```bash
# 确保在 L2D-main 目录下运行
cd d:\Project\finalPro\SkyEngine\sky_executor\grid_factory\factory\Agent\L2D-main
python test_learned.py

# 或检查 Python 路径
python -c "import sys; print(sys.path)"
```

---

## 输出文件说明

### 推理输出

```
Episode 1        Makespan: 1234.56
Episode 2        Makespan: 1245.67
...
Average Makespan: 1239.61
```

### 训练输出

```
Episode 100     Last reward: -1234.56    Mean_Vloss: 0.00123456
The validation quality is: -1234.56

Episode 200     Last reward: -1200.34    Mean_Vloss: 0.00098765
The validation quality is: -1210.45
...

最终生成的文件：
- SavedNetwork/15_15_1_99.pth        (最好的模型)
- log_15_15_1_99.txt                 (训练日志)
- vali_15_15_1_99.txt                (验证日志)
```

### 日志文件格式

`log_15_15_1_99.txt`:
```
[[0, -1500.34], [1, -1400.12], [2, -1350.45], ...]
```
第一列：episode 编号，第二列：该 episode 的平均奖励

`vali_15_15_1_99.txt`:
```
[-1234.56, -1210.45, -1189.34, ...]
```
每个元素是每次验证时的 makespan

---

## 性能参考

### 预期结果（15×15 规模）

| 阶段 | Makespan | 耗时 |
|------|----------|------|
| 初始化 | ~1500-2000 | - |
| 100 episode后 | ~1300 | 2 分钟 |
| 1000 episode后 | ~1200 | 20 分钟 |
| 5000 episode后 | ~1150 | 2 小时 |
| 10000 episode后 | ~1120 | 4 小时 |

### GPU 加速

- **Tesla V100**：约 4-5 小时训练 10000 episode（15×15）
- **RTX 3080**：约 2-3 小时训练 10000 episode（15×15）
- **Tesla K80**：约 8-10 小时训练 10000 episode（15×15）

---

## 调试技巧

### 1. 验证数据格式

```python
import numpy as np
data = np.load('DataGen/generatedData15_15_Seed200.npy')
print(data.shape)  # 应该输出 (n_instances, 2, 15, 15)
print(data[0][0])  # 打印第一个实例的机器矩阵
print(data[0][1])  # 打印第一个实例的任务矩阵
```

### 2. 单步调试推理过程

在 `test_learned.py` 中添加：

```python
# 添加这些行来调试
for i, data in enumerate(dataset):
    if i > 0:
        break  # 只测试第一个实例
    
    adj, fea, candidate, mask = env.reset(data)
    print(f"初始状态:")
    print(f"  候选动作数: {candidate.sum()}")
    print(f"  feature shape: {fea.shape}")
    print(f"  adj shape: {adj.shape}")
    
    for step in range(5):  # 只执行 5 步
        pi, _ = ppo.policy(...)
        action = greedy_select_action(pi, candidate)
        print(f"Step {step}: action={action.item()}")
        adj, fea, reward, done, candidate, mask = env.step(action)
```

### 3. 监控内存使用

```bash
# 在 GPU 上监控
nvidia-smi

# 持续监控
watch -n 1 nvidia-smi
```

---

## 进阶技巧

### 1. 自定义损失权重

编辑 `PPO_jssp_multiInstances.py` 中的 update 函数：

```python
vloss_coef = 1.0  # 改为 2.0 增加价值函数权重
ploss_coef = 2.0  # 改为 1.0 减少策略函数权重
entloss_coef = 0.01  # 改为 0.05 增加熵正则化
```

### 2. 使用学习率衰减

编辑 `Params.py`：

```python
parser.add_argument('--decayflag', type=bool, default=True)  # 启用
parser.add_argument('--decay_step_size', type=int, default=1000)
parser.add_argument('--decay_ratio', type=float, default=0.95)
```

### 3. 加载部分预训练权重

编辑 `PPO_jssp_multiInstances.py` 的 PPO 类：

```python
pretrained_path = './SavedNetwork/15_15_1_99.pth'
try:
    self.policy.load_state_dict(torch.load(pretrained_path), strict=False)
    print("加载预训练权重成功")
except:
    print("预训练权重加载失败，使用随机初始化")
```

---

## 进一步学习

1. 阅读原论文：https://arxiv.org/abs/2010.12543
2. 理解 JSSP 环境：查看 `JSSP_Env.py`
3. 学习 GNN 架构：查看 `models/graphcnn_congForSJSSP.py`
4. PPO 算法细节：查看 `PPO_jssp_multiInstances.py` 的 update 函数
