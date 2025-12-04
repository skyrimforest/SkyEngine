# L2D 快速命令参考

## 目录导航

```bash
cd d:\Project\finalPro\SkyEngine\sky_executor\grid_factory\factory\Agent\L2D-main
```

---

## 最常用的命令

### 🚀 推理（运行预训练模型）

```bash
# 最简单的方式（使用默认参数）
python test_learned.py

# 或者使用快速启动脚本
python quickstart.py inference

# 指定不同规模
python test_learned.py --Pn_j 20 --Pn_m 15 --Nn_j 20 --Nn_m 15
```

### 🎓 训练（从零开始训练）

```bash
# 训练 15×15 的模型
python PPO_jssp_multiInstances.py

# 使用快速启动脚本（更灵活）
python quickstart.py train --n_j 15 --n_m 15 --max_updates 5000

# 使用 GPU（确保有 CUDA）
python quickstart.py train --device cuda --num_envs 8
```

### 🔬 基准测试

```bash
# 在标准基准数据集上测试
python test_learned_on_benchmark.py
```

### 📊 验证模型

```bash
# 验证当前模型性能
python validation.py
```

### 📂 生成数据

```bash
# 生成 20×20 规模的 100 个训练实例
python quickstart.py generate --n_j 20 --n_m 20 --num_instances 100
```

### ✅ 环境检查

```bash
# 检查依赖是否安装
python quickstart.py check
```

---

## 详细参数列表

### test_learned.py（推理）

```bash
python test_learned.py \
  --Pn_j 15              # 测试实例的 job 数
  --Pn_m 15              # 测试实例的机器数
  --Nn_j 15              # 预训练模型的 job 数
  --Nn_m 15              # 预训练模型的机器数
  --low 1                # 任务时长下界
  --high 99              # 任务时长上界
  --seed 200             # 数据种子
```

### PPO_jssp_multiInstances.py（训练）

```bash
# 需要编辑 Params.py 来改参数
# 或使用 quickstart.py 脚本

python quickstart.py train \
  --n_j 15              # job 数
  --n_m 15              # 机器数
  --max_updates 10000   # 训练轮数
  --num_envs 4          # 并行环境数
  --lr 2e-5             # 学习率
  --device cuda         # 设备 (cuda/cpu)
```

---

## 常见任务组合

### 场景 1：快速测试（1分钟）

```bash
# 用预训练模型快速推理
python test_learned.py --Pn_j 15 --Pn_m 15 --Nn_j 15 --Nn_m 15
```

### 场景 2：训练新模型（4小时）

```bash
# 第1步：生成数据（可选）
python quickstart.py generate --n_j 15 --n_m 15 --num_instances 100

# 第2步：训练模型
python quickstart.py train --n_j 15 --n_m 15 --max_updates 10000 --device cuda

# 第3步：测试结果
python test_learned.py --Pn_j 15 --Pn_m 15 --Nn_j 15 --Nn_m 15
```

### 场景 3：在新规模上训练（6小时）

```bash
# 训练 20×20 的模型
python quickstart.py train --n_j 20 --n_m 20 --max_updates 10000 --device cuda

# 测试
python test_learned.py --Pn_j 20 --Pn_m 20 --Nn_j 20 --Nn_m 20
```

### 场景 4：快速迭代开发（测试代码）

```bash
# 只运行 100 个 episode 来快速验证代码
python quickstart.py train --n_j 15 --n_m 15 --max_updates 100 --device cuda

# 验证
python validation.py
```

### 场景 5：CPU 训练（低配置）

```bash
# 使用 CPU，减少并行环境
python quickstart.py train --n_j 15 --n_m 15 --device cpu --num_envs 2 --max_updates 1000
```

---

## 文件位置速查

| 文件/文件夹 | 用途 |
|-----------|------|
| `Params.py` | 配置文件 |
| `SavedNetwork/` | 预训练模型位置 |
| `DataGen/` | 训练数据 |
| `BenchDataNmpy/` | 基准数据集 |
| `log_*.txt` | 训练日志 |
| `vali_*.txt` | 验证日志 |
| `models/` | 网络模型定义 |

---

## 输出说明

### 训练输出示例

```
Episode 100     Last reward: -1234.56    Mean_Vloss: 0.00123456
The validation quality is: -1234.56

Episode 200     Last reward: -1200.34    Mean_Vloss: 0.00098765
The validation quality is: -1210.45
...
```

**含义：**
- `Episode N`：第 N 个训练 episode
- `Last reward`：最后一个环境的平均奖励（越大越好，负数表示时间成本）
- `Mean_Vloss`：价值函数损失（越小越好）
- `validation quality`：验证集上的 makespan（越小越好）

### 推理输出示例

```
Average Makespan: 1239.61
Std Dev: 12.34
```

---

## 问题排查速查表

| 问题 | 解决方案 |
|------|---------|
| 找不到模型 | 检查 `SavedNetwork/` 文件夹，确保 `{n_j}_{n_m}_{low}_{high}.pth` 存在 |
| 找不到数据 | 运行 `python quickstart.py generate` 生成数据 |
| CUDA 显存不足 | 减少 `--num_envs` 或使用 `--device cpu` |
| 训练很慢 | 确认使用 GPU，或增加 `--num_envs` |
| 导入错误 | 确保在 L2D-main 目录下运行，检查 Python 路径 |

---

## 性能参考（GPU 环境）

| 规模 | 数据量 | 训练时间 | 推理时间 |
|------|--------|---------|---------|
| 6×6 | 100 实例 | 30 分钟 | 1 秒 |
| 15×15 | 100 实例 | 2 小时 | 2 秒 |
| 20×20 | 100 实例 | 4 小时 | 5 秒 |
| 30×30 | 100 实例 | 8+ 小时 | 10+ 秒 |

---

## 快速调整参数

### 加快训练速度

```bash
python quickstart.py train \
  --num_envs 8 \          # 增加并行环境
  --n_j 15 --n_m 15 \     # 使用较小规模
  --device cuda           # 确保使用 GPU
```

### 提升模型质量

```bash
python quickstart.py train \
  --max_updates 20000 \   # 增加训练轮数
  --n_j 15 --n_m 15 \
  --device cuda
```

### 降低显存占用

```bash
python quickstart.py train \
  --num_envs 2 \          # 减少并行环境
  --n_j 15 --n_m 15
```

---

## 监控训练进度

### 实时监控日志

```bash
# Linux/Mac
tail -f log_15_15_1_99.txt

# PowerShell
Get-Content log_15_15_1_99.txt -Tail 10 -Wait

# 或直接在 VS Code 中打开文件，监控变化
```

### 监控 GPU 使用

```bash
# Linux/Mac
watch -n 1 nvidia-smi

# PowerShell
while($true) { nvidia-smi; sleep 1 }
```

---

## 环境依赖安装

```bash
# 如果还未安装依赖
pip install torch==1.6
pip install gym==0.17.3
pip install numpy

# 或一次性安装
pip install torch==1.6 gym==0.17.3 numpy
```

---

## 有用的文档

- 📖 **RUNNING_GUIDE.md** - 详细运行指南
- 📖 **USAGE_EXAMPLES.md** - 具体使用示例和问题排查
- 📖 **ARCHITECTURE.md** - 架构和概念详解
- 📖 **README.md** - 原始项目说明
- 📖 **RUNNING_GUIDE.md** - 配置和参数说明

---

## 快速启动模板

### 新手推荐

```bash
# 1. 检查环境
python quickstart.py check

# 2. 快速推理（使用预训练模型）
python quickstart.py inference

# 3. 查看结果
cat log_15_15_1_99.txt
```

### 进阶用户

```bash
# 1. 自定义规模训练
python quickstart.py train --n_j 20 --n_m 20 --max_updates 5000

# 2. 测试训练结果
python test_learned.py --Pn_j 20 --Pn_m 20 --Nn_j 20 --Nn_m 20

# 3. 分析性能
python validation.py
```

---

## 常见命令速查

```bash
# 推理
python test_learned.py

# 训练
python PPO_jssp_multiInstances.py

# 基准测试
python test_learned_on_benchmark.py

# 生成数据
cd DataGen && python generate_data.py && cd ..

# 查看帮助
python quickstart.py -h
python quickstart.py inference -h
```

---

**更多详细信息请参考完整文档：RUNNING_GUIDE.md, USAGE_EXAMPLES.md, ARCHITECTURE.md**
