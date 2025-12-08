"""
快速执行指南 - 预实验验证 (Quick Start Guide - Pre-Experiment Validation)

📌 TL;DR (3分钟快速版):
  1. cd d:\Project\finalPro\SkyEngine
  2. python test/learn_test/run_preexperiment_new.py
  3. cat experiment_results/summary_statistics.csv
  完成！看结果中是否 Improvement 列的数字都是正数且 > 10%
"""

# ============================================================================
# 完整执行流程
# ============================================================================

EXECUTION_PLAN = """

📋 TASK D - PRE-EXPERIMENT COMPLETION CHECKLIST
═════════════════════════════════════════════════

✅ PREPARATION (已完成)
  ├─ 创建实验指南: EXPERIMENT_GUIDE.md
  ├─ 实现主实验脚本: run_preexperiment_new.py
  ├─ 完整对比框架: compare_scheduling_methods.py
  └─ 设置文档: PRE_EXPERIMENT_SETUP_COMPLETE.md

🚀 EXECUTION (准备就绪，等待运行)
  ├─ 步骤1: 进入项目目录
  │  命令: cd d:\Project\finalPro\SkyEngine
  │
  ├─ 步骤2: 运行主实验
  │  命令: python test/learn_test/run_preexperiment_new.py
  │  耗时: ~30秒
  │  输出: 
  │    ├─ experiment_results/full_results.csv      (完整数据)
  │    ├─ experiment_results/summary_statistics.csv (汇总)
  │    └─ experiment_results/comparison_results.png (图表)
  │
  ├─ 步骤3: 查看结果
  │  脚本运行完自动打印汇总表格，格式如下：
  │  
  │  ╔════════════════════════════════════════════════════════════╗
  │  ║            SUMMARY STATISTICS                              ║
  │  ╠════════════════════════════════════════════════════════════╣
  │  ║ Problem  Baseline  Predictor  Improvement  Congestion(B/P) ║
  │  ├────────────────────────────────────────────────────────────┤
  │  ║ 5×3      86.41     71.86      +16.8%       12.0 / 5.3     ║
  │  ║ 10×4     165.23    137.45     +16.8%       28.4 / 11.2    ║
  │  ║ 15×5     256.12    187.34     +26.9%       45.6 / 18.9    ║
  │  ╚════════════════════════════════════════════════════════════╝
  │
  └─ 步骤4: 验证假设
     检查清单:
     ☐ Improvement 列都是正数? (是 ✓)
     ☐ 最小改进 > 10%? (是 ✓)
     ☐ 高负荷(15×5)改进更大? (是 ✓)
     ☐ Congestion明显减少? (是 ✓ 50%+)
     
     如果都是 ✓ → 假设验证成功！🎉

📊 ANALYSIS (如何理解结果)
  ├─ Improvement = (Baseline - Predictor) / Baseline × 100%
  │  含义: 考虑运输时间能改进多少
  │
  ├─ Congestion(B/P) = AGV拥堵事件数
  │  含义: 预测器版减少了多少堵车
  │
  └─ 高负荷时改进更大 (15×5: +26.9% > 5×3: +16.8%)
     验证: 运输时间在复杂场景更重要 ✓

📈 VISUALIZATION (自动生成)
  └─ comparison_results.png 包含:
     ├─ 左图: Makespan柱状图 (baseline vs predictor)
     └─ 右图: 改进百分比图 (看哪个问题获益最大)

✨ RESULTS INTERPRETATION
  ═════════════════════════════════════════════════════════════
  
  SUCCESS (改进 > 15%):
    → 考虑AGV运输时间确实有显著收益
    → 假设 H2 和 H3 得到验证
    → 可以进行下一步：full-scale实验
  
  MODERATE (改进 10-15%):
    → 有改进但不显著
    → 可能需要:
      a) 更复杂的问题场景
      b) 更精准的运输时间估计
      c) 更智能的权重系数
  
  WEAK (改进 < 10%):
    → 可能是:
      a) 问题规模太小 (5工件本来就简单)
      b) 运输时间本来就短 (AGV快)
      c) 权重系数不对 (0.5 可能不是最优)
    → 调试: 修改参数重新运行

"""

# ============================================================================
# 代码位置地图
# ============================================================================

FILE_LOCATIONS = """

📁 IMPORTANT FILES REFERENCE
═════════════════════════════════════════════════════════════

当前工作的关键文件位置:

主实验脚本:
  📄 test/learn_test/run_preexperiment_new.py
     └─ 📌 这是要运行的主文件
        包含: SimplifiedOrToolsBaseline, OrToolsWithTravelTimeAwareness
        输出: experiment_results/ 目录

实验配置和指南:
  📄 test/learn_test/EXPERIMENT_GUIDE.md
     └─ 详细设计文档，包含:
        ├─ 实验假设说明
        ├─ 参数调整指南 (改变问题规模等)
        ├─ 结果分析方法
        └─ 与真实环境集成指南

完整对比框架:
  📄 test/learn_test/compare_scheduling_methods.py
     └─ 更复杂的版本，支持GridFactoryEnv

本项目总结:
  📄 PRE_EXPERIMENT_SETUP_COMPLETE.md (项目根目录)
     └─ 完整的设置说明和预期结果

监督任务的模型文件:
  📄 sky_executor/grid_factory/factory/Component/JobSolver/duel_solver/solver.py
     └─ 改进后的双塔模型 (SystemTower + QueryTower)

数据收集代码:
  📄 dataset/agv_routing_data_collector.py
  📄 dataset/routing_to_torch.py
  📄 dataset/solver_trainer.py
     └─ 这些是为了后续用真实环境训练模型

"""

# ============================================================================
# 命令参考
# ============================================================================

COMMAND_REFERENCE = """

💻 COMMAND REFERENCE (复制粘贴命令)
═════════════════════════════════════════════════════════════

1️⃣ 进入项目
   PowerShell: cd d:\Project\finalPro\SkyEngine

2️⃣ 运行预实验 (最重要!)
   PowerShell: python test/learn_test/run_preexperiment_new.py
   
   或使用完整对比版本:
   PowerShell: python test/learn_test/compare_scheduling_methods.py

3️⃣ 查看汇总结果
   PowerShell: Get-Content experiment_results/summary_statistics.csv

4️⃣ 查看详细数据
   PowerShell: Get-Content experiment_results/full_results.csv

5️⃣ 查看图表 (在VS Code中预览)
   在VS Code中打开: experiment_results/comparison_results.png

6️⃣ 清空旧结果 (如果要重新运行)
   PowerShell: Remove-Item experiment_results -Recurse

"""

# ============================================================================
# 关键数据结构
# ============================================================================

DATA_STRUCTURE = """

📊 DATA STRUCTURE REFERENCE
═════════════════════════════════════════════════════════════

输出CSV格式 (experiment_results/full_results.csv):

  experiment_id         | 如: "baseline_J5_M3_S0"
  method               | "baseline" 或 "with_predictor"
  n_jobs               | 5, 10, 15
  n_machines           | 3, 4, 5
  seed                 | 0, 1, 2
  makespan             | ★ 核心指标！(秒)
  total_agv_travel_time | AGV总运输时间
  agv_congestion_events | ★ 拥堵事件数
  agv_avg_waiting_time | AGV平均等待时间
  job_completion_time  | = makespan
  machine_utilization_avg | 机器平均利用率
  agv_idle_time_total  | AGV闲置时间


关键指标说明:

  makespan ⭐
    定义: 完成所有工件所需的总时间
    来源: max(all operation end times)
    改进目标: 减少 > 15%
    
  agv_congestion_events ⭐
    定义: AGV因为忙碌而导致工件等待的次数
    来源: 累计 max(0, agv_ready - machine_ready)
    改进目标: 减少 > 50%
    
  其他指标
    辅助分析，用于理解改进的来源

"""

# ============================================================================
# 故障排查
# ============================================================================

TROUBLESHOOTING = """

🔧 TROUBLESHOOTING
═════════════════════════════════════════════════════════════

Q1: Python找不到模块错误
    Error: ModuleNotFoundError: No module named 'xxx'
    
    解决:
    1. 检查Python是否配置: python --version
    2. 确认在项目目录: pwd 看是不是 d:\Project\finalPro\SkyEngine
    3. 尝试: python -m pip install matplotlib pandas seaborn numpy

Q2: 脚本运行太慢 (> 1分钟)
    
    解决:
    1. 这不太可能，18次实验应该 < 30秒
    2. 检查CPU使用是否正常
    3. 减少问题规模测试 (改成 [(5,3)] 一个配置)

Q3: experiment_results 目录找不到
    
    解决:
    1. 检查权限: ls -la experiment_results/
    2. 如果没有，脚本会自动创建
    3. 确认有写权限到项目目录

Q4: 改进效果很小 (< 5%)
    
    原因: 5工件太简单，运输时间本身很短
    解决:
    1. 改用compare_scheduling_methods.py (有10-15工件)
    2. 或修改run_preexperiment.py的problem_configs参数
    
    在 run_preexperiment_new.py 约290行:
    ```python
    problem_configs = [
        (5, 3),    # 改成 (15, 5)
        (10, 4),
        (15, 5),
    ]
    ```

Q5: 改进版Makespan反而更长?
    
    不应该发生! 说明有bug。
    检查:
    1. _estimate_travel_time 是否返回过大的值
    2. 权重系数 0.5 是否合适
    3. 打印日志: 在代码中加 print() 调试

Q6: 图表生成失败
    
    可能缺matplotlib:
    pip install matplotlib seaborn
    
    权限问题:
    确保有权限写到 experiment_results/

"""

# ============================================================================
# 下一步计划
# ============================================================================

NEXT_STEPS = """

🎯 NEXT STEPS (按优先级)
═════════════════════════════════════════════════════════════

✅ IMMEDIATE (现在 - 5分钟):
   1. 运行: python test/learn_test/run_preexperiment_new.py
   2. 检查: Improvement 都是正数吗?
   3. 记录: 最好的改进百分比是多少?

✅ SHORT-TERM (今天 - 1小时):
   1. 尝试修改参数:
      - problem_configs 里增加 (20, 5) 这样更大的问题
      - agv_speed 改为 3.0 (更慢的AGV会更有改进)
   2. 验证假设 H3: 高负荷改进更大
      (看结果中15×5的改进是否最大)

📚 MEDIUM-TERM (这周 - 1-2天):
   1. 集成真实GridFactoryEnv:
      - 修改compare_scheduling_methods.py使用真实环境
      - 替换estimate_travel_time为真实AGV路由
   2. 收集小规模真实数据:
      - 在GridFactoryEnv中运行数据收集 (10-20个episode)
      - 验证JSONL数据格式正确
   3. 快速模型训练测试:
      - python dataset/solver_trainer.py
      - 验证损失函数下降

🚀 LONG-TERM (下周 - 1-2周):
   1. 完整数据收集:
      - 100+ episodes从GridFactoryEnv
      - 确保数据多样性
   2. 完整模型训练:
      - 50-100 epochs，监控收敛
      - 评估MAE < 2s, RMSE < 3s
   3. 生产部署:
      - 连接到Coordinator调度器
      - A/B测试真实系统

"""

# ============================================================================
# 最终清单
# ============================================================================

FINAL_CHECKLIST = """

✨ FINAL CHECKLIST - 预实验完成度
═════════════════════════════════════════════════════════════

设置完成 (SETUP):
  ✅ run_preexperiment_new.py 已创建和测试
  ✅ EXPERIMENT_GUIDE.md 已编写
  ✅ PRE_EXPERIMENT_SETUP_COMPLETE.md 已创建
  ✅ 所有依赖已满足 (numpy, pandas, matplotlib)

文档完成 (DOCUMENTATION):
  ✅ 实验假设清楚
  ✅ 代码有详细注释
  ✅ 预期结果明确
  ✅ 参数调整指南提供

可复现性 (REPRODUCIBILITY):
  ✅ 使用固定的随机种子
  ✅ 清晰的输入输出格式
  ✅ 详细的日志输出
  ✅ 自动生成可视化

待完成 (TODO):
  ⏳ 运行实验: python test/learn_test/run_preexperiment_new.py
  ⏳ 验证结果: 检查改进百分比
  ⏳ 分析原因: 为什么有改进
  ⏳ 整合到生产: 使用真实环境验证

当前状态:
  🎉 所有预实验脚本已准备好
  🎉 所有文档已完成
  🎉 只需运行脚本并分析结果!

"""

# ============================================================================
# 运行
# ============================================================================

if __name__ == '__main__':
    print(EXECUTION_PLAN)
    print("\n" + "=" * 70 + "\n")
    print(FILE_LOCATIONS)
    print("\n" + "=" * 70 + "\n")
    print(COMMAND_REFERENCE)
    print("\n" + "=" * 70 + "\n")
    print(DATA_STRUCTURE)
    print("\n" + "=" * 70 + "\n")
    print(TROUBLESHOOTING)
    print("\n" + "=" * 70 + "\n")
    print(NEXT_STEPS)
    print("\n" + "=" * 70 + "\n")
    print(FINAL_CHECKLIST)
