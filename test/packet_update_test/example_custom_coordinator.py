"""
@Project ：SkyEngine
@File    ：example_custom_coordinator.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/12/16

自定义Coordinator示例
展示如何创建和使用自定义的JobSolver、RouteSolver和Assigner
"""

import sys
sys.path.insert(0, "e:/Project/FinalPro/SkyEngine")


def example_1_basic_coordinator():
    """示例1：使用默认Coordinator"""
    print("\n" + "="*80)
    print("示例 1: 使用默认Coordinator")
    print("="*80)
    
    from sky_executor.packet_factory.factory import PacketFactoryEnv
    from sky_executor.packet_factory.factory.Component.packet_coordinator import PacketCoordinator
    
    # 创建环境
    env = PacketFactoryEnv()
    obs, info = env.reset(seed=42)
    
    # 创建默认Coordinator
    coordinator = PacketCoordinator()
    
    print("\n✅ 默认Coordinator创建成功")
    print(f"   - JobSolver: {coordinator.job_solver}")
    print(f"   - RouteSolver: {coordinator.route_solver}")
    print(f"   - Assigner: {coordinator.assigner}")
    
    # 做决策
    actions = coordinator.decide(obs)
    print(f"\n✅ 生成的动作:")
    print(f"   - job_actions: {type(actions['job_actions'])}")
    print(f"   - agent_actions: {type(actions['agent_actions'])}")
    print(f"   - assign_actions: {type(actions['assign_actions'])}")


def example_2_coordinator_with_custom_route_solver():
    """示例2：使用自定义RouteSolver的Coordinator"""
    print("\n" + "="*80)
    print("示例 2: 使用自定义RouteSolver的Coordinator")
    print("="*80)
    
    from sky_executor.packet_factory.factory import PacketFactoryEnv
    from sky_executor.packet_factory.factory.Component.packet_coordinator import PacketCoordinator
    from sky_executor.grid_factory.factory.Component.RouteSolver.route_solver_factory import RouteSolverFactory
    
    # 创建环境
    env = PacketFactoryEnv()
    obs, info = env.reset(seed=42)
    
    # 创建自定义的RouteSolver（使用A*算法）
    try:
        route_solver = RouteSolverFactory.create("graph_astar")
        print("\n✅ 使用A*算法的RouteSolver创建成功")
    except Exception as e:
        print(f"\n⚠️  A*算法不可用，尝试使用Dijkstra: {e}")
        route_solver = RouteSolverFactory.create("graph_dijkstra")
        print("✅ 使用Dijkstra算法的RouteSolver创建成功")
    
    # 创建Coordinator并指定custom route solver
    coordinator = PacketCoordinator(route_solver=route_solver)
    
    # 做决策
    actions = coordinator.decide(obs)
    print(f"\n✅ 使用自定义RouteSolver生成动作成功")


def example_3_coordinator_decision_flow():
    """示例3：详细展示Coordinator的决策流程"""
    print("\n" + "="*80)
    print("示例 3: Coordinator的详细决策流程")
    print("="*80)
    
    from sky_executor.packet_factory.factory import PacketFactoryEnv
    from sky_executor.packet_factory.factory.Component.packet_coordinator import PacketCoordinator
    
    # 创建环境
    env = PacketFactoryEnv()
    obs, info = env.reset(seed=42)
    
    # 创建Coordinator
    coordinator = PacketCoordinator()
    
    print("\n1️⃣  初始观察 (PacketFactoryObservation)")
    print(f"   类型: {type(obs)}")
    if hasattr(obs, '__dict__'):
        print(f"   属性: {list(obs.__dict__.keys())}")
    
    print("\n2️⃣  调用Coordinator.decide(obs)")
    actions = coordinator.decide(obs)
    
    print("\n3️⃣  返回的动作")
    print(f"   返回类型: {type(actions)}")
    print(f"   包含的键: {list(actions.keys())}")
    
    print("\n4️⃣  各个动作的详细信息")
    for action_key, action_value in actions.items():
        print(f"   - {action_key}:")
        print(f"     类型: {type(action_value)}")
        if isinstance(action_value, (list, dict)):
            if isinstance(action_value, list) and len(action_value) > 0:
                print(f"     长度: {len(action_value)}")
                print(f"     第一个元素: {action_value[0]}")
            elif isinstance(action_value, dict):
                print(f"     键: {list(action_value.keys())[:3]}")
    
    print("\n✅ 决策流程展示完成")


def example_4_multi_step_with_coordinator():
    """示例4：多步模拟，展示Coordinator如何适应环境变化"""
    print("\n" + "="*80)
    print("示例 4: 多步模拟 - Coordinator对环境变化的适应")
    print("="*80)
    
    from sky_executor.packet_factory.factory import PacketFactoryEnv, JobConfig, AGVConfig
    from sky_executor.packet_factory.factory.Component.packet_coordinator import PacketCoordinator
    
    # 创建较小规模的环境以便观察
    env = PacketFactoryEnv(
        job_config=JobConfig(num_jobs=2, seed=42),
        agv_config=AGVConfig(num_agvs=2, seed=42),
    )
    obs, info = env.reset(seed=42)
    
    # 创建Coordinator
    coordinator = PacketCoordinator()
    
    print("\n初始状态:")
    print(f"  - 工件数: {len(env.jobs)}")
    print(f"  - AGV数: {len(env.agvs)}")
    print(f"  - 机器数: {len(env.machines)}")
    print(f"  - 环境时间: {env.env_timeline}")
    
    print("\n执行5步模拟，观察Coordinator的决策如何变化...\n")
    
    for step in range(5):
        print(f"步骤 {step + 1}:")
        
        # 获取当前状态
        print(f"  当前时间: {env.env_timeline:.2f}")
        completed = sum(1 for job in env.jobs if job.is_completed)
        print(f"  已完成工件: {completed}/{len(env.jobs)}")
        
        # Coordinator做决策
        try:
            actions = coordinator.decide(obs)
            print(f"  Coordinator生成动作: ✅")
            
            # 计数动作
            if isinstance(actions.get('job_actions'), (list, dict)):
                job_count = len(actions['job_actions']) if isinstance(actions['job_actions'], list) else len(actions['job_actions'])
                print(f"    - 工件动作数: {job_count}")
            
            if isinstance(actions.get('agent_actions'), (list, dict)):
                agent_count = len(actions['agent_actions']) if isinstance(actions['agent_actions'], list) else len(actions['agent_actions'])
                print(f"    - AGV动作数: {agent_count}")
        except Exception as e:
            print(f"  Coordinator决策失败: {e}")
            actions = {}
        
        # 执行动作
        try:
            obs, rewards, terminated, truncated, info = env.step(actions)
            print(f"  环境步长执行: ✅")
        except Exception as e:
            print(f"  环境步长失败: {e}")
            break
        
        print()
    
    print("✅ 多步模拟完成")


def example_5_coordinator_modularity():
    """示例5：展示Coordinator的模块化设计"""
    print("\n" + "="*80)
    print("示例 5: Coordinator的模块化设计")
    print("="*80)
    
    from sky_executor.packet_factory.factory.Component.packet_coordinator import PacketCoordinator
    
    print("""
    Coordinator的模块化设计允许以下灵活性：
    
    1. 独立替换JobSolver
       - 用于决定哪些工序被调度、分配给哪台机器
       - 实现策略：贪心、启发式、机器学习等
    
    2. 独立替换RouteSolver
       - 用于规划AGV的移动路径
       - 支持多种算法：
         * graph_dijkstra - 最短路径
         * graph_astar - A*搜索
         * 自定义路径规划
    
    3. 独立替换Assigner
       - 用于分配运输任务给具体的AGV
       - 实现策略：最近、负载均衡、优先级等
    
    4. 组合效果
       - 可以尝试不同的组合方案
       - 评估每种组合的性能
       - 找到最优的配置
    
    示例：
    ------
    # 使用贪心JobSolver + A*路径规划 + 负载均衡分配
    coordinator = PacketCoordinator(
        job_solver=GreedyJobSolver(),
        route_solver=AStarRouteSolver(),
        assigner=LoadBalancingAssigner()
    )
    
    # 或者使用RL-based的求解器
    coordinator = PacketCoordinator(
        job_solver=RLJobSolver(model='job_model.pth'),
        route_solver=RLRouteSolver(model='route_model.pth'),
        assigner=RLAssigner(model='assign_model.pth')
    )
    """)
    
    print("\n✅ 模块化设计演示完成")


def main():
    """运行所有示例"""
    print("\n")
    print("╔" + "═" * 78 + "╗")
    print("║" + " " * 78 + "║")
    print("║" + "  PacketFactory Coordinator 自定义示例".center(78) + "║")
    print("║" + "  展示如何创建和使用自定义Coordinator".center(78) + "║")
    print("║" + " " * 78 + "║")
    print("╚" + "═" * 78 + "╝")
    
    examples = [
        ("基础Coordinator", example_1_basic_coordinator),
        ("自定义RouteSolver", example_2_coordinator_with_custom_route_solver),
        ("决策流程详解", example_3_coordinator_decision_flow),
        ("多步模拟", example_4_multi_step_with_coordinator),
        ("模块化设计", example_5_coordinator_modularity),
    ]
    
    for i, (name, example_func) in enumerate(examples, 1):
        try:
            example_func()
        except Exception as e:
            print(f"\n❌ 示例异常: {e}")
            import traceback
            traceback.print_exc()
        
        # 示例间暂停
        if i < len(examples):
            print("\n按 Enter 继续下一个示例... ", end="", flush=True)
            try:
                input()
            except:
                pass
    
    print("\n" + "="*80)
    print("  所有示例完成！")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
