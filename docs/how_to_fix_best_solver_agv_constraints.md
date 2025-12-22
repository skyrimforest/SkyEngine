"""
修复说明：如何让Best Solver正确使用AGV约束

当前问题：
run_preexperiment.py创建job_solver时没有传递n_agvs参数，
导致Best solver以n_agvs=None（无限AGV）运行，AGV资源约束没有生效。

解决方案：
需要在创建job_solver时传递环境的实际AGV数量。
"""

# ============================================================================
# 修复步骤
# ============================================================================

## 步骤1: 在run_integrated_experiment函数中获取n_agvs
# 位置: experiment/pre_experiment/run_preexperiment.py 约第285行

# 修改前：
```python
env = GridFactoryEnv(
    machine_config=machine_cfg, job_config=job_cfg, random_target=False
)
```

# 修改后：
```python
env = GridFactoryEnv(
    machine_config=machine_cfg, job_config=job_cfg, random_target=False
)

# 获取环境中的AGV数量
n_agvs = env.grid_config.num_agents if hasattr(env, 'grid_config') else None
```

## 步骤2: 传递n_agvs给job_solver
# 位置: experiment/pre_experiment/run_preexperiment.py 约第308行

# 修改前：
```python
job_solver = JobSolverFactory.create(job_solver_name)
```

# 修改后：
```python
# 为best solver传递AGV约束参数
if job_solver_name == "best" and n_agvs is not None:
    job_solver = JobSolverFactory.create(
        job_solver_name,
        consider_agv_delay=True,  # 考虑AGV运输延迟
        n_agvs=n_agvs  # AGV数量约束
    )
    print(f"[Info] Best solver配置: consider_agv_delay=True, n_agvs={n_agvs}")
else:
    job_solver = JobSolverFactory.create(job_solver_name)
```

# ============================================================================
# 预期效果
# ============================================================================

## 修复后Best solver的行为：
1. ✅ OR-Tools模型会添加cumulative约束：任意时刻使用的AGV ≤ n_agvs
2. ✅ 会基于曼哈顿距离估计转运时间
3. ✅ 会考虑AGV资源竞争，调整操作时间

## 但仍然存在的局限（这些无法通过简单修复解决）：
1. ⚠️  转运时间估计仍然不准确（实际路径 > 曼哈顿距离）
2. ⚠️  路径冲突未建模（多个AGV在同一路径段会相互阻塞）
3. ⚠️  AGV位置和派遣策略未建模（不知道哪个AGV在哪里）

## 预期性能提升：
- Best (n_agvs=None): makespan=430  ← 当前
- Best (n_agvs=2):     makespan=400? ← 修复后（估计）
- Greedy:              makespan=381  ← 基线

即使修复后，Greedy可能仍然更优，因为：
- Greedy能看到实时AGV位置
- Greedy能动态适应路径冲突
- Greedy基于真实系统状态决策

# ============================================================================
# 完整测试代码示例
# ============================================================================

```python
#!/usr/bin/env python
"""测试Best solver with AGV constraints"""

from sky_executor.grid_factory.factory.grid_factory_env import GridFactoryEnv
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator
from sky_executor.grid_factory.factory.Component.JobSolver.job_solver_factory import JobSolverFactory
from sky_executor.grid_factory.factory.Component.RouteSolver.route_solver_factory import RouteSolverFactory
from sky_executor.grid_factory.factory.Component.Assigner.assigner_factory import AssignerFactory
from sky_executor.grid_factory.factory.Utils.structure import MachineConfig, JobConfig

def test_best_with_agv_constraints():
    # 创建环境
    machine_cfg = MachineConfig(num_machines=3, grid_spacing=5, seed=42)
    job_cfg = JobConfig(num_jobs=5, seed=42)
    env = GridFactoryEnv(
        machine_config=machine_cfg,
        job_config=job_cfg,
        random_target=False
    )
    
    # 获取AGV数量
    n_agvs = env.grid_config.num_agents
    print(f"环境AGV数量: {n_agvs}")
    
    # 创建Best solver（带AGV约束）
    job_solver = JobSolverFactory.create(
        "best",
        consider_agv_delay=True,
        n_agvs=n_agvs
    )
    
    route_solver = RouteSolverFactory.create("prioritized_planning")
    assigner = AssignerFactory.create("distance")
    
    coord = Coordinator(
        job_solver=job_solver,
        route_solver=route_solver,
        assigner=assigner
    )
    
    # 运行
    obs, info = env.reset(seed=42)
    
    timeline = 0
    max_steps = 1000
    
    while timeline < max_steps:
        actions = coord.decide(obs)
        obs, rewards, terminated, truncated, info = env.step(actions)
        
        jobs = obs.get("jobs", [])
        if all(job.is_completed for job in jobs):
            print(f"✅ 所有任务完成于: {timeline}")
            break
        
        timeline += 1
    
    print(f"Final makespan: {timeline}")
    
    # 检查solver配置
    if hasattr(job_solver, 'solver') and job_solver.solver:
        solver_config = job_solver.solver
        print(f"Solver配置:")
        print(f"  - consider_agv_delay: {solver_config.consider_agv_delay}")
        print(f"  - n_agvs: {solver_config.n_agvs}")

if __name__ == "__main__":
    test_best_with_agv_constraints()
```

# ============================================================================
# 建议的后续实验
# ============================================================================

对比以下四种配置：
1. Best (n_agvs=None, consider_agv_delay=False) - 最简单，假设无限AGV
2. Best (n_agvs=None, consider_agv_delay=True)  - 考虑延迟，但仍无限AGV
3. Best (n_agvs=实际, consider_agv_delay=True)  - 完整约束（修复后）
4. Greedy (SPT)                                  - 基线

预期结果：
配置1 < 配置2 < 配置3 < Greedy
(仍然Greedy最好，因为它有实时信息优势)
