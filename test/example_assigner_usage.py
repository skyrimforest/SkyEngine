#!/usr/bin/env python
"""
快速参考: Assigner 和 Monitor 使用指南

@Author: SkyEngine Team  
@Date: 2025/12/06
"""

# ============================================================================
# 快速开始: 使用不同的 Assigner 策略
# ============================================================================

def example_1_basic_assigner_usage():
    """示例1: 基本使用 - 切换不同的 Assigner"""
    
    from sky_executor.grid_factory.factory.grid_factory_env import GridFactoryEnv
    from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator
    from sky_executor.grid_factory.factory.Component.Assigner.assigner_factory import AssignerFactory
    from sky_executor.grid_factory.factory.Utils.structure import MachineConfig, JobConfig
    
    # 创建环境
    env = GridFactoryEnv(
        machine_config=MachineConfig(num_machines=4, seed=42),
        job_config=JobConfig(num_jobs=8, seed=42),
    )
    
    # 创建四种不同的 Coordinator（使用不同 Assigner）
    strategies = {
        "random": AssignerFactory.create("random"),
        "nearest": AssignerFactory.create("nearest"),
        "least_congestion": AssignerFactory.create("least_congestion"),
        "load_balance": AssignerFactory.create("load_balance"),
    }
    
    for strategy_name, assigner in strategies.items():
        print(f"\n{'=' * 50}")
        print(f"Testing: {strategy_name.upper()}")
        print(f"{'=' * 50}")
        
        # 创建 Coordinator
        coordinator = Coordinator(assigner=assigner)
        
        # 重置环境
        obs, info = env.reset(seed=42)
        
        # 运行一个完整的 episode
        makespan = 0
        for step in range(500):
            # 获取 Coordinator 的决策
            actions = coordinator.decide(obs)
            
            # 环境执行一步
            obs, rewards, terminated, truncated, info = env.step(actions)
            makespan = step
            
            # 检查是否所有任务完成
            jobs = env.pogema_env.jobs
            if all(job.is_completed for job in jobs):
                break
        
        print(f"Makespan: {makespan}")
        print(f"AGV Stats: {env.pogema_env.agv_stats}")


# ============================================================================
# 快速开始: 使用 CongestionHeatmapMonitor
# ============================================================================

def example_2_congestion_heatmap():
    """示例2: 使用拥堵热力图监视器"""
    
    from sky_executor.grid_factory.factory.grid_factory_env import GridFactoryEnv
    from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator
    from sky_executor.grid_factory.factory.Metrics.CongestionHeatmapMonitor import CongestionHeatmapMonitor
    from sky_executor.grid_factory.factory.Utils.structure import MachineConfig, JobConfig
    import config
    
    # 创建环境
    env = GridFactoryEnv(
        machine_config=MachineConfig(num_machines=4, seed=42),
        job_config=JobConfig(num_jobs=8, seed=42),
    )
    
    # 包装监视器
    heatmap_monitor = CongestionHeatmapMonitor(env)
    
    # 创建 Coordinator
    coordinator = Coordinator()
    
    # 运行实验
    obs, info = heatmap_monitor.reset(seed=42)
    
    for step in range(500):
        actions = coordinator.decide(obs)
        obs, rewards, terminated, truncated, info = heatmap_monitor.step(actions)
        
        jobs = heatmap_monitor.env.pogema_env.jobs
        if all(job.is_completed for job in jobs):
            break
    
    # 生成热力图
    heatmap_monitor.generate_heatmap(base_dir=config.METRICS_DIR)
    
    # 获取统计信息
    stats = heatmap_monitor.get_congestion_stats()
    print(f"Congestion Statistics:")
    print(f"  Total idle time: {stats['total_idle_time']}")
    print(f"  Total wait time: {stats['total_wait_time']}")
    print(f"  Total conflicts: {stats['total_conflicts']}")
    print(f"  Max congestion: {stats['max_congestion']:.2f}")
    print(f"  Mean congestion: {stats['mean_congestion']:.2f}")


# ============================================================================
# 快速开始: 对比实验
# ============================================================================

def example_3_comparison_experiment():
    """示例3: 对比多个 Assigner 的性能"""
    
    from sky_executor.grid_factory.factory.grid_factory_env import GridFactoryEnv
    from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator
    from sky_executor.grid_factory.factory.Component.Assigner.assigner_factory import AssignerFactory
    from sky_executor.grid_factory.factory.Metrics.CongestionHeatmapMonitor import CongestionHeatmapMonitor
    from sky_executor.grid_factory.factory.Utils.structure import MachineConfig, JobConfig
    import pandas as pd
    
    results = []
    
    assigner_names = ["random", "nearest", "least_congestion", "load_balance"]
    n_experiments = 3
    
    for assigner_name in assigner_names:
        for exp_id in range(n_experiments):
            print(f"Running {assigner_name} - experiment {exp_id + 1}/{n_experiments}...")
            
            # 创建环境
            env = GridFactoryEnv(
                machine_config=MachineConfig(num_machines=4, seed=exp_id),
                job_config=JobConfig(num_jobs=8, seed=exp_id),
            )
            
            # 包装监视器
            heatmap_monitor = CongestionHeatmapMonitor(env)
            
            # 创建 Coordinator
            assigner = AssignerFactory.create(assigner_name)
            coordinator = Coordinator(assigner=assigner)
            
            # 运行实验
            obs, info = heatmap_monitor.reset(seed=exp_id)
            
            makespan = 0
            for step in range(500):
                actions = coordinator.decide(obs)
                obs, _, _, _, _ = heatmap_monitor.step(actions)
                makespan = step
                
                jobs = heatmap_monitor.env.pogema_env.jobs
                if all(job.is_completed for job in jobs):
                    break
            
            # 收集结果
            stats = heatmap_monitor.get_congestion_stats()
            results.append({
                "assigner": assigner_name,
                "experiment": exp_id,
                "makespan": makespan,
                "idle_time": stats["total_idle_time"],
                "wait_time": stats["total_wait_time"],
                "conflicts": stats["total_conflicts"],
                "max_congestion": stats["max_congestion"],
            })
    
    # 分析结果
    df = pd.DataFrame(results)
    print("\n" + "=" * 70)
    print("EXPERIMENT RESULTS SUMMARY")
    print("=" * 70)
    print(df.groupby("assigner").agg({
        "makespan": ["mean", "std"],
        "idle_time": ["mean", "std"],
        "conflicts": ["mean", "std"],
        "max_congestion": ["mean", "std"],
    }).round(2))


# ============================================================================
# 快速命令参考
# ============================================================================

QUICK_REFERENCE = """

╔════════════════════════════════════════════════════════════════════╗
║          Assigner 和 Monitor 快速命令参考                         ║
╚════════════════════════════════════════════════════════════════════╝

1️⃣ 创建 Assigner:
   
   from sky_executor.grid_factory.factory.Component.Assigner.assigner_factory import AssignerFactory
   
   assigner = AssignerFactory.create("nearest")        # 最近距离
   assigner = AssignerFactory.create("least_congestion")  # 拥堵感知
   assigner = AssignerFactory.create("load_balance")   # 负载均衡
   assigner = AssignerFactory.create("random")         # 随机（基准）
   
   # 查看所有可用的 Assigner
   available = AssignerFactory.available()
   print(available)  # ['random', 'nearest', 'least_congestion', 'load_balance']


2️⃣ 创建 Coordinator（使用不同 Assigner）:
   
   from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator
   
   coord = Coordinator(assigner=AssignerFactory.create("nearest"))
   
   # 或使用默认配置（random assigner + astar route solver）
   coord = Coordinator()


3️⃣ 使用 CongestionHeatmapMonitor:
   
   from sky_executor.grid_factory.factory.Metrics.CongestionHeatmapMonitor import CongestionHeatmapMonitor
   
   # 包装环境
   heatmap_monitor = CongestionHeatmapMonitor(env)
   
   # 重置并运行
   obs, info = heatmap_monitor.reset()
   for step in range(max_steps):
       actions = coordinator.decide(obs)
       obs, _, _, _, _ = heatmap_monitor.step(actions)
   
   # 生成热力图和统计数据
   heatmap_monitor.generate_heatmap(base_dir="./output")
   stats = heatmap_monitor.get_congestion_stats()


4️⃣ 查看热力图输出:
   
   输出目录:
   ./output/0000/CongestionHeatmapMonitor_metrics/
   ├── congestion_heatmap.png        # 4个子热力图
   └── congestion_data.json          # 原始数据
   
   PNG 包含四个子图:
   - Overall Congestion Heatmap     # 总体拥堵热力图
   - AGV Idle Locations              # 空闲位置热力图
   - AGV Waiting Locations           # 等待位置热力图
   - AGV Conflict Locations          # 冲突位置热力图


5️⃣ Assigner 性能对比:
   
   运行对比实验: python experiment/pre_experiment/run_preexperiment.py
   
   期望输出:
   - full_results.csv          # 所有实验结果
   - summary_statistics.csv    # 汇总统计
   - comparison_results.png    # 对比图表
   - heatmap_instance_*/*.png  # 每个实例的热力图


6️⃣ 常见配置:

   # 最快完成
   coord = Coordinator(assigner=AssignerFactory.create("nearest"))
   
   # 最少碰撞
   coord = Coordinator(assigner=AssignerFactory.create("least_congestion"))
   
   # 最均衡
   coord = Coordinator(assigner=AssignerFactory.create("load_balance"))
   
   # 基准测试
   coord = Coordinator(assigner=AssignerFactory.create("random"))

"""

if __name__ == "__main__":
    print(QUICK_REFERENCE)
    
    # 取消注释以运行示例
    # example_1_basic_assigner_usage()
    # example_2_congestion_heatmap()
    # example_3_comparison_experiment()
