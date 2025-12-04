# 🚀 从这里开始 - SkyEngine Algorithm Benchmark Platform

## 欢迎！👋

你现在拥有一个**完整的、生产级的 Job Shop Scheduling + MAPF 联合任务评测平台**。

这个文件会指导你快速开始。

---

## ⚡ 30 秒快速开始

在 SkyEngine 项目根目录运行：

```bash
python quick_start.py
```

这会自动：
1. ✅ 创建 benchmark 场景
2. ✅ 运行评估
3. ✅ 生成报告
4. ✅ 导出结果

完成后，查看 `benchmark_results/` 目录中的结果。

---

## 📚 文档快速导航

### 我是新用户，快速上手 (5 分钟)
👉 **阅读**: `BENCHMARK_GUIDE.md`  
👉 **运行**: `python quick_start.py`  
👉 **查看**: `benchmark_results/benchmark_report.md`

### 我想知道如何使用 API (10 分钟)
👉 **阅读**: `sky_executor/grid_factory/factory/Benchmark/QUICKSTART.md`  
这是一份 API 速查表，包含所有常见任务。

### 我想了解完整的功能和架构 (30 分钟)
👉 **阅读**: `sky_executor/grid_factory/factory/Benchmark/README.md`  
完整的用户指南，包括架构、例子、故障排查。

### 我想集成我的算法 (1 小时)
👉 **参考**: `sky_executor/grid_factory/factory/Benchmark/integration_guide.py`  
包含 L2D、MAPF-GPT、混合模型的实现示例。

### 我想深入了解项目 (1-2 小时)
👉 **阅读**: 
- `BENCHMARK_IMPLEMENTATION_SUMMARY.md` - 架构细节
- `PROJECT_STATUS.md` - 项目现状
- `COMPLETION_SUMMARY.md` - 完成清单

### 我想查找特定功能 (5 分钟)
👉 **使用**: `BENCHMARK_GUIDE.md` 中的"按任务查找文档"部分

---

## 💡 核心概念 (2 分钟速览)

### BenchmarkManager
管理完整的 benchmark 流程：定义算法 → 定义场景 → 运行评估 → 分析结果。

```python
manager = BenchmarkManager(env_factory=GridFactoryEnv)
results = manager.run_benchmark(algorithms, scenarios)
```

### AlgorithmConfig
封装一个算法/求解器，包括其工厂函数、名称和超参数。

```python
algo = AlgorithmConfig("MyAlgo", MySolver)
```

### BenchmarkScenario
定义一个测试场景（问题实例），包括网格大小、机器数、任务数等。

```python
scenario = BenchmarkScenario(grid_size=16, num_machines=8, num_jobs=6)
```

### 12 个自动追踪的 KPI
- Job Shop: makespan, flowtime, 操作数, 机器利用率
- MAPF: AGV 利用率, 行驶距离, 闲置时间
- 系统: 求解时间, 运行步数, 成功状态

---

## 🎯 常见场景解决方案

### 场景 1: 我想快速测试我的算法

```python
from sky_executor.grid_factory.factory.Benchmark import quick_benchmark, AlgorithmConfig

# 5 行代码
metrics = quick_benchmark(
    AlgorithmConfig("MyAlgo", MyCoordinator),
    scale=ProblemScale.SMALL
)
print(f"Makespan: {metrics.total_makespan}")
```

参考: `QUICKSTART.md` → "任务 1"

### 场景 2: 我想对比多个算法

```python
algorithms = [
    AlgorithmConfig("Algo1", Solver1),
    AlgorithmConfig("Algo2", Solver2),
]

scenarios = ScenarioBuilder.create_suite(
    [ProblemScale.SMALL, ProblemScale.MEDIUM],
    [42, 123]
)

results = manager.run_benchmark(algorithms, scenarios)
```

参考: `QUICKSTART.md` → "任务 2"

### 场景 3: 我想集成我的 L2D 模型

```python
class MyL2DDispatcher:
    def __init__(self, model_path):
        self.model = torch.load(model_path)
    
    def decide(self, observation):
        # 你的 L2D 推理逻辑
        return action

algo = AlgorithmConfig("L2D", MyL2DDispatcher, model_path="...")
```

参考: `integration_guide.py` → "示例 3"

### 场景 4: 我想生成论文用的结果

```python
# 标准测试集
scales = [ProblemScale.SMALL, ProblemScale.MEDIUM, ProblemScale.LARGE]
seeds = list(range(10))
scenarios = ScenarioBuilder.create_suite(scales, seeds)

# 运行 benchmark
results = manager.run_benchmark(algorithms, scenarios)

# 生成报告
reporter.generate_report(results)
reporter.plot_comparison(results)
```

参考: `README.md` → "例子 2"

---

## 📂 关键文件速查

| 需求 | 文件 |
|------|------|
| 快速启动 | `quick_start.py` |
| API 参考 | `sky_executor/grid_factory/factory/Benchmark/QUICKSTART.md` |
| 完整指南 | `sky_executor/grid_factory/factory/Benchmark/README.md` |
| 集成示例 | `sky_executor/grid_factory/factory/Benchmark/integration_guide.py` |
| 核心代码 | `sky_executor/grid_factory/factory/Benchmark/benchmark.py` |
| 报告生成 | `sky_executor/grid_factory/factory/Benchmark/reporter.py` |

---

## 🎓 推荐学习路径

### 第 1 天 (1 小时)
- [ ] 运行 `quick_start.py` (2 min)
- [ ] 阅读 `BENCHMARK_GUIDE.md` (5 min)
- [ ] 查看生成的报告 (3 min)
- [ ] 浏览 `QUICKSTART.md` API 参考 (10 min)
- [ ] 自己修改 `quick_start.py` 并运行 (30 min)

### 第 2 天 (1-2 小时)
- [ ] 阅读 `README.md` 完整指南 (20 min)
- [ ] 学习 `integration_guide.py` 中的集成示例 (20 min)
- [ ] 创建自己的 AlgorithmConfig (30 min)
- [ ] 对比 2-3 个算法 (30 min)

### 第 3 天+ (按需)
- [ ] 集成你的 L2D/MAPF-GPT 模型 (1-2 小时)
- [ ] 自定义指标和报告 (1 小时)
- [ ] 运行完整的论文级 benchmark (1-2 小时)

---

## ✅ 检查清单

### 我已经准备好了吗?

- [ ] Python 3.8+ 已安装
- [ ] SkyEngine 项目已克隆
- [ ] 在 SkyEngine 根目录
- [ ] 看到了这个文件 (START_HERE.md)

### 立即开始

- [ ] 运行 `python quick_start.py`
- [ ] 查看生成的报告
- [ ] 阅读 `BENCHMARK_GUIDE.md`

### 后续步骤

- [ ] 查看 `QUICKSTART.md` API 参考
- [ ] 修改 `quick_start.py` 进行测试
- [ ] 阅读完整的 `README.md`
- [ ] 集成自己的算法

---

## 🆘 快速故障排查

| 问题 | 解决方案 |
|------|--------|
| 找不到模块 | 确保在 SkyEngine 根目录运行 |
| 环境初始化失败 | 检查 GridFactoryEnv 是否正常工作 |
| 导入错误 | 确保 Benchmark 模块在 `sky_executor/grid_factory/factory/` 目录下 |
| 需要更多帮助 | 查看 `README.md` 的"故障排查"部分 |

---

## 🎁 你现在拥有

- ✅ 完整的 benchmark 框架 (880+ 行代码)
- ✅ 自动化启动脚本
- ✅ 15000+ 字详细文档
- ✅ 集成示例（L2D/MAPF-GPT）
- ✅ 12 个自动追踪的 KPI
- ✅ 多格式结果导出
- ✅ 生产级代码质量

---

## 📊 工作原理 (3 步理解)

### 步骤 1: 定义
```python
algorithms = [AlgorithmConfig(...), ...]      # 定义要评估的算法
scenarios = ScenarioBuilder.create_suite(...) # 定义要测试的场景
```

### 步骤 2: 运行
```python
manager = BenchmarkManager(env_factory=GridFactoryEnv)
results = manager.run_benchmark(algorithms, scenarios)
# 自动运行所有算法 × 所有场景的组合
# 自动收集 12 个 KPI
# 自动导出结果
```

### 步骤 3: 分析
```python
analyzer = MetricsAnalyzer(results)
analyzer.print_summary()  # 打印对比表格

reporter = BenchmarkReporter(...)
reporter.generate_report(results)  # 生成 Markdown 报告
```

---

## 🌟 功能亮点

| 功能 | 优势 |
|------|------|
| **一条命令启动** | 30 秒内获得完整结果 |
| **自动指标收集** | 无需手动计算，12 个 KPI 自动追踪 |
| **多格式导出** | CSV/JSON/Markdown/Excel/PNG |
| **完整文档** | 15000+ 字，从快速开始到深度学习 |
| **模块化设计** | 每个组件可独立使用 |
| **论文就绪** | 自动生成对比表格和图表 |

---

## 🚀 立即开始

现在就运行：

```bash
python quick_start.py
```

然后查看生成的报告：

```bash
cat benchmark_results/benchmark_report.md
```

需要帮助？查看 `BENCHMARK_GUIDE.md`。

---

## 📞 需要什么？

| 你想... | 查看... |
|--------|--------|
| 快速开始 | `quick_start.py` + `BENCHMARK_GUIDE.md` |
| 学习 API | `QUICKSTART.md` |
| 深入了解 | `README.md` |
| 集成算法 | `integration_guide.py` |
| 查找内容 | `BENCHMARK_GUIDE.md`（资源导航） |
| 了解架构 | `BENCHMARK_IMPLEMENTATION_SUMMARY.md` |

---

## ✨ 你现在是一个 SkyEngine Benchmark 用户了！

欢迎加入！祝你使用愉快！

**下一步**: 运行 `python quick_start.py` 🎉

---

**有问题?** 
- 查看文档: `BENCHMARK_GUIDE.md`
- 查看示例: `integration_guide.py`
- 查看代码: `benchmark.py`

**想要帮助?**
- API 参考: `QUICKSTART.md`
- 完整指南: `README.md`
- 故障排查: `README.md` → "故障排查"

---

**开始时间**: 现在  
**预计完成快速开始**: 5 分钟  
**预计学习完整功能**: 1-2 小时  

---

🚀 **现在就开始吧！** 运行 `python quick_start.py`
