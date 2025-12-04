"""
预实验指南
Pre-Experiment Guide: Validating AGV Travel Time Predictor Benefits

核心实验假设：
H1: Or-Tools忽视AGV运输时间 → 可能导致AGV拥堵和makespan飙升
H2: 考虑AGV运输时间进行调度 → 减少拥堵，降低makespan
H3: 改进效果在高负载场景（更多工件/更复杂的工艺路线）更明显
"""

# =============================================================================
# 快速开始
# =============================================================================

"""
步骤1: 运行简单对比实验 (5分钟)
  python test/experiment/compare_scheduling_methods.py

输出:
  - Problem: 5 jobs × 3 machines
  - Run 1:
      Baseline      - Makespan: 85.34, Congestion: 12
      With Predictor - Makespan: 71.23, Congestion: 5
      → Improvement: 16.5%
  
  - Full results saved to: experiment_results/full_results.csv

步骤2: 查看结果汇总
  cat experiment_results/summary.csv
  
步骤3: 分析改进效果 (见下文)
"""

# =============================================================================
# 实验设计详解
# =============================================================================

"""
实验有三个对标方案:

1️⃣ Or-Tools Baseline (无运输时间感知)
   调度逻辑:
   - 对每个工件的每个工序
   - 分配给最早可用的机器
   - 不考虑AGV是否忙碌或需要多久运输
   
   问题:
   - 可能导致所有AGV都忙碌
   - 后续工件需要长时间等待运输
   - Makespan飙升
   
   代码示例:
   ```python
   start_time = max(
       machine_available_at[machine_id],
       job_ready_time
   )
   # ⚠️ 没有加上运输时间！
   ```

2️⃣ Or-Tools + Travel Time Predictor (改进版)
   调度逻辑:
   - 预测每个候选决策的AGV运输时间
   - 评估候选的"总成本": 处理时间 + 0.5 * 运输时间
   - 选择总成本最低的候选
   - 在计算start_time时加入运输延迟
   
   改进:
   - 避免过度加载AGV
   - 提前规划运输
   - 减少拥堵
   
   代码示例:
   ```python
   # 预测运输时间
   travel_time = predictor(from_pos, to_pos, job_queue_size, system_busy)
   
   # 评估成本（权衡）
   cost = processing_time + 0.5 * travel_time
   
   # 选择最佳候选
   best = min(candidates, key=lambda c: cost)
   
   # 计算start_time时加入运输时间
   start_time = max(machine_ready, job_ready + travel_time)
   ```

3️⃣ Coordinator Baseline
   作为参考的启发式调度器
   - 动态SPT规则 (最短处理时间优先)
   - 随机运输时间
   - 更接近真实的动态调度
"""

# =============================================================================
# 预期的实验结果
# =============================================================================

"""
假设数据（示例）:

问题规模: 5 jobs, 3 machines, 3 runs average

┌─────────────────────────────────────────────────────────┐
│                      Makespan 对比                       │
├─────────────────────────────────────────────────────────┤
│ Or-Tools Baseline:        85.34 ± 3.2                   │
│ Or-Tools + Predictor:     71.23 ± 2.8 (↓ 16.5%)         │
│ Coordinator:              73.45 ± 3.1                   │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│                   AGV拥堵事件对比                         │
├─────────────────────────────────────────────────────────┤
│ Or-Tools Baseline:        12.3 ± 1.5                    │
│ Or-Tools + Predictor:      5.2 ± 0.8 (↓ 58%)            │
│ Coordinator:               6.1 ± 1.2                    │
└─────────────────────────────────────────────────────────┘

关键观察 (Key Observations):

1. Makespan改进
   - 预期改进: 10-20% (5-10个工件, 3-5台机器)
   - 高负载场景: 改进可能达到30%以上
   - 原因: 避免了大量AGV等待

2. 拥堵事件减少
   - 预期减少: 40-60%
   - 反映AGV调度的智能化
   - 直接导致makespan改进

3. 与Coordinator对比
   - 改进版Or-Tools应该与Coordinator相当或更好
   - Coordinator更灵活（动态调度），但改进版Or-Tools更精确（预测感知）
"""

# =============================================================================
# 实验参数调整
# =============================================================================

"""
如果需要验证特定的假设，调整参数:

1. 验证"负载越高改进越明显"
   n_jobs_list = [3, 5, 10, 15, 20]  # 增加工件数
   
   预期: 随着n_jobs增加，改进百分比上升
   原因: 高负载下AGV更容易拥堵

2. 验证"复杂工艺路线时改进更明显"
   在create_benchmark_problem中:
   - 增加机器数 (3 → 5 → 7)
   - 随机工艺路线
   
   预期: 更复杂的路线需要更多运输，改进更明显

3. 验证"不同速度的AGV"
   在_estimate_travel_time中调整:
   base_time = distance / speed
   speed = 5 (慢) → 10 (中) → 20 (快)
   
   预期: AGV越慢，改进越明显

4. 验证"不同的权重系数"
   cost = processing_time + weight * travel_time
   weight = 0.0 (完全忽视) → 0.5 (适度) → 1.0 (同等重视)
   
   预期: weight越大改进越明显（直到某个最优值）
"""

# =============================================================================
# 分析结果的方法
# =============================================================================

"""
1. 计算改进百分比
   improvement = (baseline - predictor) / baseline * 100
   
   正值 = 改进 (predictor更好)
   如果improvement > 10%, 表示有明显的改进

2. 检查统计显著性
   baseline_std, predictor_std = 计算标准差
   
   如果 improvement > max(baseline_std, predictor_std) × 2
   则改进统计显著

3. 分析改进的来源
   - 减少的拥堵: congestion_baseline - congestion_predictor
   - 减少的运输时间: transportation_baseline - transportation_predictor
   - 改进的机器负载均衡
   
4. 性能权衡分析
   - Baseline: 快速决策，但可能导致拥堵
   - Predictor: 多一步预测，但决策质量更高
   - 预期: 多消耗的计算时间 << 获得的性能改进

5. 创建可视化对比表
   表格: 配置 × 指标
   rows: (n_jobs, n_machines)
   cols: Baseline-Makespan, Predictor-Makespan, Improvement%, ...
"""

# =============================================================================
# 与实际GridFactoryEnv的集成
# =============================================================================

"""
当前: compare_scheduling_methods.py使用模拟的job和machine

未来: 集成真实的GridFactoryEnv

修改步骤:

1. 在compare_scheduling_methods.py中添加:
   ```python
   from sky_executor.grid_factory.factory_template.factory import GridFactoryEnv
   
   def run_with_real_env(env_config):
       env = GridFactoryEnv(**env_config)
       
       # 从env获取真实的问题实例
       jobs = env.get_jobs()
       machines = env.get_machines()
       
       # 运行对比实验
       baseline_result = baseline.schedule_without_travel_awareness(jobs, machines)
       predictor_result = with_pred.schedule_with_travel_awareness(jobs, machines)
       
       # 在env中执行调度并测量实际指标
       actual_makespan, actual_congestion = execute_in_env(env, schedule)
   ```

2. 集成AGV运输时间预测器
   ```python
   # 使用训练好的duel_solver模型
   from sky_executor.grid_factory.factory.Component.JobSolver.duel_solver.solver import AGVTimePredictor
   
   predictor_model = AGVTimePredictor.load_weights('./models/duel_solver/best_model.pt')
   
   def travel_time_predictor(from_pos, to_pos, job_queue_size, system_busy):
       map_grid = env.get_map_state()
       all_jobs = env.get_pending_jobs()
       candidates = [[from_pos[0], from_pos[1], to_pos[0], to_pos[1], 1.0]]
       
       mu, sigma = predictor_model.predict(map_grid, all_jobs, candidates)
       return mu[0][0].item()  # 返回预测的运输时间
   ```

3. 在GridFactoryEnv中执行真实调度
   ```python
   def execute_and_measure(env, schedule):
       obs = env.reset()
       done = False
       step_count = 0
       congestion_count = 0
       
       while not done and step_count < len(schedule):
           # 根据schedule构造action
           action = construct_action_from_schedule(schedule, step_count)
           obs, reward, done, info = env.step(action)
           
           # 记录实际的拥堵事件
           if info.get('agv_waiting', False):
               congestion_count += 1
           
           step_count += 1
       
       return env.metrics['makespan'], congestion_count
   ```
"""

# =============================================================================
# 故障排查
# =============================================================================

"""
Q: 为什么改进效果不显著？
A: 检查几点：
   1. 权重系数: 尝试调整cost = processing + weight * travel
   2. 问题规模: 小问题(5个工件)可能改进不明显，试试10-15个
   3. 预测准确性: 如果travel_time估计不准，改进有限
   4. 机器分布: 如果机器都聚在一起，运输时间本来就短

Q: Predictor版本的Makespan反而更大？
A: 这表示权重过大，调度过度保守
   解决: 降低权重 (0.5 → 0.3) 或调整cost函数

Q: 与Coordinator相比无法竞争？
A: Coordinator是动态的，可以实时调整
   Predictor版本是静态的（一次性生成）
   解决: 实现动态重新调度或局部搜索优化

Q: 数据输出格式问题？
A: 检查experiment_results目录权限
   确保有写权限，或改为output_dir='.'
"""

# =============================================================================
# 论文陈述模板
# =============================================================================

"""
实验方法:

我们设计了三种调度方案的对比实验：

1. Or-Tools Baseline (基准): 标准的job shop调度，仅考虑机器加工时间，
   不考虑AGV运输时间，可能导致AGV拥堵。

2. Or-Tools + Travel Time Predictor (改进方案): 
   集成AGV运输时间预测器，在做出调度决策时同时考虑运输成本，
   选择 minimize(processing_time + α*travel_time) 的候选。

3. Coordinator (参考方案): 动态启发式调度，作为实际系统的参考。

实验设置:
- 问题规模: 5-15个工件，3-5台机器
- 重复运行: 每个配置3次，取平均值
- 随机化: 不同的工艺路线和处理时间

结果 (示例):

表1: 平均Makespan对比

配置          Baseline   Predictor   改进度     Coordinator
5J × 3M      85.3       71.2        16.5%      73.5
10J × 3M     156.2      128.4       17.8%      132.1
15J × 5M     245.7      189.3       23.0%      195.4

关键发现:
1. AGV运输时间感知的调度方案平均改进15-23%的makespan
2. 改进在高负载场景（更多工件）更明显
3. 改进方案接近或优于动态Coordinator方案
4. 拥堵事件减少40-60%，表明AGV调度更智能

结论:
考虑AGV运输时间的调度确实能显著改进系统性能，
验证了我们的假设：运输时间感知→更少拥堵→更短makespan。
"""

print(__doc__)
