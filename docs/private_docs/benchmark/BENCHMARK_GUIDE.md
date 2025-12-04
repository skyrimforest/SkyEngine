# SkyEngine Algorithm Benchmark Platform - 资源导航

> 完整的 Job Shop Scheduling + Multi-Agent Path Finding (MAPF) 联合任务评测平台

## 🚀 快速开始 (选一个)

### 选项 A: 自动启动 (推荐，1 分钟)
```bash
python quick_start.py
```
自动运行完整的 benchmark 示例，生成报告。

### 选项 B: 手动启动 (5 分钟)
参考 `sky_executor/grid_factory/factory/Benchmark/QUICKSTART.md` 中的代码示例。

### 选项 C: 深入学习 (20 分钟)
阅读完整的 `sky_executor/grid_factory/factory/Benchmark/README.md`。

---

## 📚 文档导航

### 核心文档

| 文件路径 | 内容 | 推荐对象 |
|---------|------|--------|
| **QUICKSTART.md** | API 速查表、常见任务、参数速查 | 开发者、有编程经验的人 |
| **README.md** | 完整用户指南、架构说明、例子 | 所有人 |
| **integration_guide.py** | 可运行的集成代码、模型包装示例 | 要集成自己算法的人 |

### 项目总结文档

| 文件路径 | 内容 | 推荐对象 |
|---------|------|--------|
| **PROJECT_STATUS.md** | 项目现状、成就总结、下一步建议 | 项目管理、论文写作 |
| **BENCHMARK_IMPLEMENTATION_SUMMARY.md** | 完整实现细节、架构亮点 | 深度学习、代码复审 |

---

## 🎯 按任务查找文档

### 我想快速验证我的算法

1. 创建一个实现 `decide(observation)` 方法的求解器类
2. 将其包装成 `AlgorithmConfig`
3. 运行:
   ```python
   from sky_executor.grid_factory.factory.Benchmark import quick_benchmark
   metrics = quick_benchmark(algo, ProblemScale.SMALL)
   print(metrics)
   ```
4. 参考: **QUICKSTART.md** → "任务 1: 运行单个算法的单次评估"

### 我想对比多个算法

1. 为每个算法创建 `AlgorithmConfig`
2. 使用 `ScenarioBuilder.create_suite()` 创建测试集
3. 使用 `BenchmarkManager.run_benchmark()` 运行对比
4. 使用 `MetricsAnalyzer` 分析结果
5. 参考: **QUICKSTART.md** → "任务 2: 对比多个算法"

### 我想集成 L2D 模型

1. 参考 **integration_guide.py** 中的 `L2DJobDispatcher` 类
2. 实现 `_load_model()` 方法加载你的模型
3. 实现 `_extract_features()` 和 `decide()` 方法
4. 使用 `create_l2d_solver()` 创建 AlgorithmConfig
5. 参考: **integration_guide.py** → "示例 3: 包装 L2D 模型"

### 我想集成 MAPF-GPT 模型

1. 参考 **integration_guide.py** 中的 `MapfGPTRouter` 类
2. 实现 `_load_model()` 方法
3. 实现 `_construct_prompt()` 和 `decide()` 方法
4. 使用 `create_mapf_gpt_solver()` 创建 AlgorithmConfig
5. 参考: **integration_guide.py** → "示例 4: 包装 MAPF-GPT 模型"

### 我想生成论文用的结果

1. 定义多个算法的 `AlgorithmConfig`
2. 使用 `ProblemScale.SMALL/MEDIUM/LARGE` 和多个 seeds
3. 运行完整的 `BenchmarkManager.run_benchmark()`
4. 使用 `BenchmarkReporter` 生成 Markdown 报告
5. 使用 `plot_comparison()` 生成图表
6. 导出 Excel 结果
7. 参考: **README.md** → "例子 2: 对比论文中的方法"

### 我想添加自定义 KPI

1. 在 `EvaluationRunner._extract_metrics()` 中添加计算逻辑
2. 在 `EvaluationMetrics` dataclass 中新增字段
3. 测试新指标是否正确计算
4. 参考: **README.md** → "高级配置" → "自定义指标收集"

### 我想重现之前的结果

1. 保存当时的 `seed` 值
2. 使用相同的 `BenchmarkScenario` 配置
3. 使用相同的 `AlgorithmConfig` 和超参数
4. 运行 `BenchmarkManager.run_benchmark()`
5. 参考: **QUICKSTART.md** → "任务 5: 使用特定的随机种子"

---

## 📂 代码文件导航

### Benchmark 框架模块

```
sky_executor/grid_factory/factory/Benchmark/
├── __init__.py              # 所有 public API 导出
├── benchmark.py             # 核心框架（550行）
│   ├── ProblemScale         # 预定义问题规模
│   ├── BenchmarkScenario    # 测试场景配置
│   ├── AlgorithmConfig      # 算法配置
│   ├── EvaluationMetrics    # 评估结果（12 个 KPI）
│   ├── ScenarioBuilder      # 快速创建测试集
│   ├── EvaluationRunner     # 单次运行执行器
│   ├── BenchmarkManager     # 完整 benchmark 管理
│   └── MetricsAnalyzer      # 结果分析和对比
│
├── reporter.py              # 报告生成（280行）
│   ├── BenchmarkReporter    # Markdown 报告和图表
│   └── ExcelExporter        # Excel 导出
│
├── integration_guide.py      # 集成示例（200行）
│   ├── create_baseline_solver()
│   ├── create_rule_based_solver()
│   ├── create_l2d_solver()
│   ├── create_mapf_gpt_solver()
│   ├── create_hybrid_solver()
│   └── main()               # 完整示例
│
├── README.md                # 完整用户指南
├── QUICKSTART.md            # API 速查表
└── [OUTPUT] *.csv, *.json, *.md, *.png, *.xlsx
```

### 示例和测试文件

```
test/pogema_test/
├── run_benchmark.py         # 完整 benchmark 工作流示例
├── sky_test_benchmark.py    # 扩展的环境测试
└── ...

sky_executor/grid_factory/factory/
├── grid_factory_env.py      # GridFactoryEnv 环境
├── Component/
│   └── Coordinator/
│       └── coordinator.py   # 基线求解器（Coordinator）
└── ...
```

### 快速启动脚本

```
quick_start.py              # 自动化快速启动脚本（150行）
```

---

## 🔑 核心 API 速查

### 导入必要的类

```python
from sky_executor.grid_factory.factory.Benchmark import (
    BenchmarkManager,      # 管理完整 benchmark
    EvaluationRunner,      # 执行单次评估
    MetricsAnalyzer,       # 分析结果
    BenchmarkReporter,     # 生成报告
    ExcelExporter,         # Excel 导出
    AlgorithmConfig,       # 算法配置
    BenchmarkScenario,     # 测试场景
    ScenarioBuilder,       # 快速创建场景
    ProblemScale,          # 预定义规模
    EvaluationMetrics,     # 评估结果
)
```

### 最简单的用法 (3 行)

```python
metrics = quick_benchmark(
    AlgorithmConfig("MyAlgo", MySolver),
    ProblemScale.SMALL,
)
print(f"Makespan: {metrics.total_makespan}")
```

### 标准用法 (5 步)

```python
# 1. 定义算法
algorithms = [AlgorithmConfig(...), ...]

# 2. 创建场景
scenarios = ScenarioBuilder.create_suite(...)

# 3. 运行 benchmark
manager = BenchmarkManager(env_factory=GridFactoryEnv)
results = manager.run_benchmark(algorithms, scenarios)

# 4. 分析结果
analyzer = MetricsAnalyzer(manager.all_results)
analyzer.print_summary()

# 5. 生成报告
reporter = BenchmarkReporter(manager.results_dir)
reporter.generate_report(results)
```

---

## 📊 KPI 参考

### 追踪的 12 个关键指标

| 类别 | 指标 | 含义 |
|------|------|------|
| **Job Shop** | `total_makespan` | 总完成时间 |
| | `total_flowtime` | 总流时间 |
| | `avg_job_flowtime` | 平均任务流时间 |
| | `total_ops_completed` | 完成的操作数 |
| | `machine_utilization` | 机器利用率 |
| **AGV/MAPF** | `agv_utilization` | AGV 利用率 |
| | `agv_avg_distance` | AGV 平均距离 |
| | `agv_avg_idle_time` | AGV 平均闲置时间 |
| **System** | `solution_time` | 求解时间 (秒) |
| | `episode_length` | 运行步数 |
| | `success` | 是否成功 |
| | `error_msg` | 错误信息 |

---

## 🎨 输出示例

### CSV 输出
```
algorithm_name,scenario_name,total_makespan,total_flowtime,...
Baseline,small_seed42,234.5,567.8,...
```

### Markdown 报告
```markdown
# Benchmark Report

## Summary
| Algorithm | Avg Makespan | Avg Flowtime | Success |
|-----------|------------|------------|---------|
| Baseline  | 240.1      | 573.3      | 100%    |
```

### 图表输出
- `comparison_makespan.png` - Makespan 分布
- `comparison_flowtime.png` - Flowtime 分布
- `comparison_utilization.png` - 利用率分布

---

## ⚡ 常见命令

### 运行快速启动
```bash
python quick_start.py
```

### 查看 API 参考
```bash
cat sky_executor/grid_factory/factory/Benchmark/QUICKSTART.md
```

### 查看完整指南
```bash
cat sky_executor/grid_factory/factory/Benchmark/README.md
```

### 查看集成示例
```bash
cat sky_executor/grid_factory/factory/Benchmark/integration_guide.py
```

### 运行示例 benchmark
```bash
python test/pogema_test/run_benchmark.py
```

---

## 🐛 故障排查

| 问题 | 解决方案 | 参考文档 |
|-----|--------|--------|
| 导入错误 | 确保在 SkyEngine 目录执行 | QUICKSTART.md |
| 环境初始化失败 | 检查 `GridFactoryEnv` 配置 | README.md → 故障排查 |
| 指标为 0/NaN | 检查环境是否正常运行 | README.md → 故障排查 |
| 内存溢出 | 减少问题规模或运行步数 | README.md → 故障排查 |

---

## 📖 推荐阅读顺序

### 第一次使用（推荐）
1. **quick_start.py** - 运行自动演示 (2 min)
2. **QUICKSTART.md** - 快速理解 API (5 min)
3. **integration_guide.py** - 学习如何集成你的算法 (10 min)
4. **README.md** - 深入理解系统 (20 min)

### 深度学习（可选）
1. **BENCHMARK_IMPLEMENTATION_SUMMARY.md** - 架构细节 (15 min)
2. **benchmark.py** - 源代码阅读 (20 min)
3. **PROJECT_STATUS.md** - 项目全景 (10 min)

---

## 🎓 学习资源

### 代码示例按难度

| 难度 | 文件 | 内容 |
|------|------|------|
| ⭐ 简单 | QUICKSTART.md | 3 行代码快速测试 |
| ⭐⭐ 中等 | integration_guide.py | 包装你的算法 |
| ⭐⭐⭐ 复杂 | benchmark.py | 理解完整框架 |

### 实战项目

| 项目 | 难度 | 时间 | 参考 |
|------|------|------|------|
| 验证单个算法 | ⭐ | 15 min | QUICKSTART.md |
| 对比两个算法 | ⭐⭐ | 30 min | README.md → 例子 1 |
| 集成 L2D 模型 | ⭐⭐ | 60 min | integration_guide.py |
| 完整论文实验 | ⭐⭐⭐ | 2-3 小时 | README.md → 例子 2 |

---

## 💾 文件输出位置

所有结果默认输出到: `./benchmark_results/`

```
benchmark_results/
├── benchmark_20240415_143022.csv     # 详细数据
├── results_20240415_143022.json      # 结构化结果
├── benchmark_report.md               # 对比报告
├── comparison_*.png                  # 图表
└── benchmark_results.xlsx            # Excel 导出
```

---

## 🔗 相关链接

- **SkyEngine 项目**: `d:\Project\finalPro\SkyEngine\`
- **GridFactoryEnv**: `sky_executor/grid_factory/factory/grid_factory_env.py`
- **Coordinator**: `sky_executor/grid_factory/factory/Component/Coordinator/`
- **数据收集**: `dataset/data_collector.py`

---

## 📝 笔记

- ✅ 平台已完全实现，可用于生产
- ✅ 支持任何实现 `decide()` 方法的求解器
- ✅ 12 个关键 KPI 自动追踪
- ✅ 支持多种导出格式
- ⏳ 可视化和 Excel 导出需要额外依赖 (可选)

---

## 🚀 快速开始的三种方式

### 最快 (30 秒)
```bash
python quick_start.py
```

### 最实用 (5 分钟)
编辑 `sky_executor/grid_factory/factory/Benchmark/integration_guide.py` 中的 `main()` 函数

### 最详细 (20 分钟)
阅读 `sky_executor/grid_factory/factory/Benchmark/README.md`

---

**当前状态**: ✅ 完全实现  
**最后更新**: 2024 年 4 月  
**版本**: 1.0  

**下一步**: 选择上面的一个快速开始方式，现在就开始使用吧！ 🎉
