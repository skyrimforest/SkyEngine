"""
@Project ：SkyEngine
@File    ：tutorial_interactive_packetfactory.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/12/16

交互式PacketFactory教程
逐步演示新packet factory的使用方法

本教程包含以下内容：
1. 基础初始化：创建环境和配置
2. 环境重置：初始化所有组件
3. 观察环境：获取和理解观察数据
4. 执行动作：与环境交互
5. 高级功能：自定义配置和可视化
"""

import sys
sys.path.insert(0, "e:/Project/FinalPro/SkyEngine")

import time
from pathlib import Path


def print_section(title, level=1):
    """打印格式化的章节标题"""
    if level == 1:
        print("\n" + "="*80)
        print(f"  {title}")
        print("="*80)
    else:
        print(f"\n{'─'*80}")
        print(f"  {title}")
        print(f"{'─'*80}")


def print_step(step_num, description):
    """打印步骤"""
    print(f"\n📍 步骤 {step_num}: {description}")
    print("-" * 80)


def tutorial_1_basic_initialization():
    """
    教程1：基础初始化
    演示如何创建一个最简单的PacketFactory环境
    """
    print_section("教程 1: 基础初始化 - 最简单的方式", 1)
    
    print_step(1, "导入必要的模块")
    print("""
    from sky_executor.packet_factory.factory import PacketFactoryEnv
    
    这将导入：
    - PacketFactoryEnv: 主环境类
    - 其他相关的配置类和数据结构（在__init__.py中定义）
    """)
    
    try:
        from sky_executor.packet_factory.factory import PacketFactoryEnv
        print("✅ 模块导入成功")
    except Exception as e:
        print(f"❌ 导入失败: {e}")
        return False
    
    print_step(2, "创建环境实例")
    print("""
    env = PacketFactoryEnv()
    
    这会使用默认配置创建环境：
    - 25个图节点
    - 5台机器
    - 2台AGV
    - 若干个待调度的工件（Job）
    """)
    
    try:
        env = PacketFactoryEnv()
        print("✅ 环境创建成功")
        print(f"   环境名称: {env.__class__.__name__}")
        print(f"   元数据: {env.metadata}")
    except Exception as e:
        print(f"❌ 创建失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print_step(3, "重置环境")
    print("""
    obs, info = env.reset(seed=42)
    
    重置操作会：
    - 初始化图和节点
    - 创建机器并随机放置在图节点上
    - 创建AGV并初始化其位置
    - 生成工件和工序
    - 返回初始观察 (obs) 和环境信息 (info)
    """)
    
    try:
        obs, info = env.reset(seed=42)
        print("✅ 环境重置成功")
    except Exception as e:
        print(f"❌ 重置失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print_step(4, "检查初始化的组件")
    print(f"""
    图的信息：
    - 节点数: {len(env.graph.nodes)}
    - 边数: {len(env.graph.edges)}
    - 邻接表大小: {len(env.graph.adj_list)}
    
    机器信息：
    - 机器数量: {len(env.machines)}
    """)
    
    for i, machine in enumerate(env.machines[:3]):  # 显示前3台
        print(f"  机器 {i}: {machine}")
    
    if len(env.machines) > 3:
        print(f"  ... 还有 {len(env.machines) - 3} 台机器")
    
    print(f"""
    AGV信息：
    - AGV数量: {len(env.agvs)}
    """)
    
    for i, agv in enumerate(env.agvs[:3]):
        print(f"  AGV {i}: id={agv.id}, 当前节点={agv.current_node}, 状态={agv.status}")
    
    print(f"""
    工件信息：
    - 工件数量: {len(env.jobs)}
    """)
    
    for i, job in enumerate(env.jobs[:3]):
        print(f"  工件 {i}: id={job.job_id}, 工序数={len(job.ops)}")
    
    print(f"""
    环境时间：
    - 环境时间线: {env.env_timeline}
    - 时间步长: {env.time_step}
    """)
    
    print("\n✅ 基础初始化完成！")
    return True


def tutorial_2_understanding_observation():
    """
    教程2：理解观察空间
    演示如何获取和理解环境的观察数据
    """
    print_section("教程 2: 理解观察空间", 1)
    
    print_step(1, "创建和重置环境")
    try:
        from sky_executor.packet_factory.factory import PacketFactoryEnv
        env = PacketFactoryEnv()
        obs, info = env.reset(seed=42)
        print("✅ 环境创建和重置成功")
    except Exception as e:
        print(f"❌ 失败: {e}")
        return False
    
    print_step(2, "检查观察数据类型")
    print(f"""
    obs 类型: {type(obs)}
    obs 内容:
    """)
    
    if isinstance(obs, dict):
        print(f"  包含 {len(obs)} 个键:")
        for key in obs.keys():
            print(f"    - {key}: {type(obs[key])}")
    else:
        print(f"  {obs}")
    
    print_step(3, "检查环境信息")
    print(f"""
    info 类型: {type(info)}
    info 内容:
    """)
    
    if isinstance(info, dict):
        print(f"  包含 {len(info)} 个键:")
        for key, value in list(info.items())[:5]:  # 显示前5个
            print(f"    - {key}: {value}")
    
    print_step(4, "查询具体的组件信息")
    print(f"""
    1. 图信息：
    """)
    print(f"  - 第一个节点: {env.graph.get_node(0)}")
    print(f"  - 第一个节点的邻接节点: {env.graph.get_neighbors(0)[:3]}")
    
    print(f"""
    2. 机器的current_op（当前正在处理的工序）：
    """)
    for i, machine in enumerate(env.machines[:2]):
        print(f"  机器 {machine.id}:")
        print(f"    - 当前工序: {machine.current_op}")
        print(f"    - 等待队列长度: {len(machine.queue)}")
    
    print(f"""
    3. AGV状态：
    """)
    for i, agv in enumerate(env.agvs[:2]):
        print(f"  AGV {agv.id}:")
        print(f"    - 当前节点: {agv.current_node}")
        print(f"    - 目标节点: {agv.target_node}")
        print(f"    - 当前路径长度: {len(agv.path)}")
        print(f"    - 当前任务: {agv.current_task}")
        print(f"    - 已完成任务数: {len(agv.finished_tasks)}")
    
    print(f"""
    4. 工件状态：
    """)
    for job in env.jobs[:2]:
        print(f"  工件 {job.job_id}:")
        print(f"    - 是否完成: {job.is_completed}")
        print(f"    - 当前工序: {job.current_op}")
        print(f"    - 释放时间: {job.release}")
        print(f"    - 截止时间: {job.due}")
    
    print("\n✅ 观察空间理解完成！")
    return True


def tutorial_3_custom_configuration():
    """
    教程3：自定义配置
    演示如何使用自定义配置创建环境
    """
    print_section("教程 3: 自定义配置", 1)
    
    print_step(1, "导入配置类")
    print("""
    from sky_executor.packet_factory.factory import (
        PacketFactoryEnv,
        GraphConfig,
        MachineConfig,
        JobConfig,
        AGVConfig,
    )
    
    这些配置类允许你自定义环境的各个方面。
    """)
    
    try:
        from sky_executor.packet_factory.factory import (
            PacketFactoryEnv,
            GraphConfig,
            MachineConfig,
            JobConfig,
            AGVConfig,
        )
        print("✅ 配置类导入成功")
    except Exception as e:
        print(f"❌ 导入失败: {e}")
        return False
    
    print_step(2, "创建自定义的图配置")
    print("""
    graph_config = GraphConfig(
        num_nodes=16,      # 16个节点（4x4网格）
        layout="grid",     # 使用网格布局
        width=100.0,       # 宽度
        height=100.0,      # 高度
        seed=123           # 随机种子（用于可复现性）
    )
    """)
    
    try:
        graph_config = GraphConfig(
            num_nodes=16,
            layout="grid",
            width=100.0,
            height=100.0,
            seed=123
        )
        print("✅ 图配置创建成功")
        print(f"  节点数: {graph_config.num_nodes}")
        print(f"  布局: {graph_config.layout}")
    except Exception as e:
        print(f"❌ 创建失败: {e}")
        return False
    
    print_step(3, "创建自定义的机器配置")
    print("""
    machine_config = MachineConfig(
        num_machines=4,              # 4台机器
        placement_strategy="random", # 随机放置
        seed=123
    )
    """)
    
    try:
        machine_config = MachineConfig(
            num_machines=4,
            placement_strategy="random",
            seed=123
        )
        print("✅ 机器配置创建成功")
        print(f"  机器数: {machine_config.num_machines}")
    except Exception as e:
        print(f"❌ 创建失败: {e}")
        return False
    
    print_step(4, "创建自定义的工件和AGV配置")
    print("""
    job_config = JobConfig(
        num_jobs=3,    # 3个工件
        seed=123
    )
    
    agv_config = AGVConfig(
        num_agvs=2,    # 2台AGV
        seed=123
    )
    """)
    
    try:
        job_config = JobConfig(num_jobs=3, seed=123)
        agv_config = AGVConfig(num_agvs=2, seed=123)
        print("✅ 工件和AGV配置创建成功")
    except Exception as e:
        print(f"❌ 创建失败: {e}")
        return False
    
    print_step(5, "使用自定义配置创建环境")
    print("""
    env = PacketFactoryEnv(
        graph_config=graph_config,
        machine_config=machine_config,
        job_config=job_config,
        agv_config=agv_config
    )
    obs, info = env.reset()
    """)
    
    try:
        env = PacketFactoryEnv(
            graph_config=graph_config,
            machine_config=machine_config,
            job_config=job_config,
            agv_config=agv_config
        )
        obs, info = env.reset()
        print("✅ 自定义环境创建和重置成功")
        print(f"  机器数: {len(env.machines)}")
        print(f"  AGV数: {len(env.agvs)}")
        print(f"  工件数: {len(env.jobs)}")
        print(f"  图节点数: {len(env.graph.nodes)}")
    except Exception as e:
        print(f"❌ 失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n✅ 自定义配置完成！")
    return True


def tutorial_4_coordinator_usage():
    """
    教程4：Coordinator协调器的使用
    演示如何使用Coordinator来做调度决策
    """
    print_section("教程 4: Coordinator协调器的使用", 1)
    
    print_step(1, "导入Coordinator和相关组件")
    print("""
    from sky_executor.packet_factory.factory import PacketFactoryEnv
    from sky_executor.packet_factory.factory.Component.packet_coordinator import PacketCoordinator
    
    Coordinator是PacketFactory中的决策核心，负责：
    1. JobSolver：任务调度（选择哪个工序、分配给哪台机器）
    2. RouteSolver：路径规划（AGV如何移动）
    3. Assigner：任务分配（将运输任务分配给AGV）
    """)
    
    try:
        from sky_executor.packet_factory.factory import PacketFactoryEnv
        from sky_executor.packet_factory.factory.Component.packet_coordinator import PacketCoordinator
        print("✅ 导入成功")
    except Exception as e:
        print(f"❌ 导入失败: {e}")
        return False
    
    print_step(2, "创建和重置环境")
    try:
        env = PacketFactoryEnv()
        obs, info = env.reset(seed=42)
        print("✅ 环境创建和重置成功")
    except Exception as e:
        print(f"❌ 失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print_step(3, "创建Coordinator")
    print("""
    coordinator = PacketCoordinator()
    
    使用默认配置创建协调器：
    - 使用graph_dijkstra作为路径规划器
    - 其他求解器使用默认配置
    """)
    
    try:
        coordinator = PacketCoordinator()
        print("✅ Coordinator创建成功")
        print(f"   协调器对象: {coordinator}")
    except Exception as e:
        print(f"❌ 创建失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print_step(4, "获取初始观察（PacketFactoryObservation）")
    print(f"""
    初始观察包含三个主要部分：
    """)
    
    if isinstance(obs, dict) and "job_observation" in obs:
        print(f"""
    1. job_observation - 工件和工序信息
    2. agent_observation - AGV和路径信息  
    3. task_observation - 运输任务信息
    4. graph_observation - 图结构信息
    """)
    else:
        print(f"    观察格式: {type(obs)}")
    
    print_step(5, "使用Coordinator做决策")
    print("""
    actions = coordinator.decide(obs)
    
    Coordinator的decide方法接收观察，返回包含三种动作的字典：
    - job_actions: 工件调度决策（哪个工序分配到哪台机器）
    - agent_actions: AGV路由决策（AGV如何移动）
    - assign_actions: 任务分配决策（运输任务分配给哪个AGV）
    """)
    
    try:
        actions = coordinator.decide(obs)
        print("✅ Coordinator决策成功")
        print(f"   返回的动作类型: {type(actions)}")
        print(f"   动作包含的键:")
        if isinstance(actions, dict):
            for key in actions.keys():
                print(f"     - {key}")
    except Exception as e:
        print(f"❌ 决策失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print_step(6, "理解Coordinator的决策流程")
    print(f"""
    Coordinator的决策流程：
    
    1. 接收PacketFactoryObservation
       - job_observation: 当前所有工件和工序的状态
       - agent_observation: AGV和路径的信息
       - task_observation: 待运输的任务
       - graph_observation: 工厂的图结构
    
    2. 将观测转换为内部格式
       - 适配grid_factory的Coordinator接口
       - 将packet_factory的图结构传递给route_solver
    
    3. JobSolver做出工件调度决策
       - 分析每个工件的待处理工序
       - 选择合适的机器进行加工
       - 输出: job_actions（要加工的工序和目标机器）
    
    4. RouteSolver根据任务做出AGV路由决策
       - 获取所有待运输的任务
       - 规划AGV的最优路径
       - 支持多种路径算法：
         * graph_dijkstra: 基于图的最短路径
         * graph_astar: A*算法
         * 自定义算法
       - 输出: agent_actions（AGV的移动决策）
    
    5. Assigner做出任务分配决策
       - 将运输任务分配给最合适的AGV
       - 考虑AGV的当前位置和状态
       - 输出: assign_actions（任务分配）
    
    6. 返回综合的动作字典
       {{
         "job_actions": [...],
         "agent_actions": [...],
         "assign_actions": [...]
       }}
    
    这个流程是模块化的，可以：
    - 替换不同的JobSolver（不同的工件调度策略）
      * 贪心求解器
      * 机器学习求解器
      * 自定义求解器
    
    - 替换不同的RouteSolver（不同的路径规划算法）
      * 基于图的Dijkstra
      * A*算法
      * 机器学习策略
      * 自定义路径规划
    
    - 替换不同的Assigner（不同的任务分配策略）
      * 最近AGV分配
      * 负载均衡分配
      * 机器学习分配
      * 自定义分配
    """)
    
    print("\n✅ Coordinator使用演示完成！")
    return True


def tutorial_5_environment_interaction():
    """
    教程5：环境交互
    演示如何与环境进行交互（执行动作、获取反馈）
    """
    print_section("教程 5: 环境交互", 1)
    
    print_step(1, "创建和重置环境")
    try:
        from sky_executor.packet_factory.factory import PacketFactoryEnv
        env = PacketFactoryEnv()
        obs, info = env.reset(seed=42)
        print("✅ 环境创建和重置成功")
    except Exception as e:
        print(f"❌ 失败: {e}")
        return False
    
    print_step(2, "理解动作空间")
    print("""
    在PacketFactory中，动作主要包括：
    1. 工件/工序的调度决策
    2. AGV的路由决策
    3. 机器的任务分配
    
    动作的结构通常是字典形式，包含多个子动作。
    """)
    
    print_step(3, "执行一次环境步长")
    print("""
    在不提供动作的情况下执行一步（使用默认或随机决策）：
    """)
    
    try:
        obs, rewards, terminated, truncated, info = env.step()
        print("✅ 环境步长执行成功")
        print(f"  返回的观察类型: {type(obs)}")
        print(f"  奖励: {rewards}")
        print(f"  是否终止: {terminated}")
        print(f"  是否截断: {truncated}")
        print(f"  当前环境时间: {env.env_timeline}")
    except Exception as e:
        print(f"❌ 执行失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print_step(4, "检查环境状态变化")
    print(f"""
    在执行一步后，环境的状态发生了变化：
    
    1. 时间推进：
       - 环境时间线: {env.env_timeline}
       - 时间步长: {env.time_step}
    
    2. 机器状态变化（示例）：
    """)
    
    for i, machine in enumerate(env.machines[:2]):
        print(f"  机器 {machine.id}:")
        print(f"    - 当前工序: {machine.current_op}")
        print(f"    - 等待队列长度: {len(machine.queue)}")
    
    print(f"""
    3. AGV状态变化（示例）：
    """)
    
    for i, agv in enumerate(env.agvs[:2]):
        print(f"  AGV {agv.id}:")
        print(f"    - 当前节点: {agv.current_node}")
        print(f"    - 已完成任务: {len(agv.finished_tasks)}")
    
    print(f"""
    4. 工件状态变化（示例）：
    """)
    
    for job in env.jobs[:2]:
        print(f"  工件 {job.job_id}:")
        print(f"    - 是否完成: {job.is_completed}")
        if job.current_op:
            print(f"    - 当前工序状态: {job.current_op.status}")
    
    print("\n✅ 环境交互完成！")
    return True


def tutorial_6_simulation_loop_with_coordinator():
    """
    教程6：使用Coordinator的完整模拟循环
    演示如何运行一个完整的模拟，使用Coordinator做决策
    """
    print_section("教程 6: 使用Coordinator的完整模拟循环", 1)
    
    print_step(1, "创建环境和Coordinator")
    try:
        from sky_executor.packet_factory.factory import (
            PacketFactoryEnv,
            JobConfig,
            AGVConfig,
        )
        from sky_executor.packet_factory.factory.Component.packet_coordinator import PacketCoordinator
        
        # 为了演示效果，创建一个规模较小的环境
        env = PacketFactoryEnv(
            job_config=JobConfig(num_jobs=2, seed=42),
            agv_config=AGVConfig(num_agvs=2, seed=42),
        )
        obs, info = env.reset(seed=42)
        coordinator = PacketCoordinator()
        print("✅ 环境和Coordinator创建成功")
    except Exception as e:
        print(f"❌ 失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print_step(2, "运行模拟循环（使用Coordinator决策）")
    print("""
    我们将运行10步的模拟，每一步使用Coordinator做决策。
    Coordinator会根据当前观察，生成最优的动作序列。
    """)
    
    print("\n执行模拟...\n")
    
    start_time = time.time()
    
    # 记录统计信息
    stats = {
        "steps": 0,
        "total_completed_jobs": 0,
        "total_distance": 0,
        "machines_work_time": [],
    }
    
    for step in range(10):
        try:
            # 使用Coordinator生成动作
            actions = coordinator.decide(obs)
            
            # 执行动作
            obs, rewards, terminated, truncated, info = env.step(actions)
            stats["steps"] += 1
            
            # 更新统计
            completed_jobs = sum(1 for job in env.jobs if job.is_completed)
            stats["total_completed_jobs"] = completed_jobs
            
            # 计算AGV总距离
            total_distance = sum(agv.total_distance for agv in env.agvs)
            stats["total_distance"] = total_distance
            
            # 计算机器总工作时间
            machines_work = [m.total_work_time for m in env.machines]
            stats["machines_work_time"] = sum(machines_work)
            
            # 每3步打印一次进度
            if (step + 1) % 3 == 0:
                print(f"  步骤 {step + 1}:")
                print(f"    - 环境时间: {env.env_timeline:.2f}")
                print(f"    - 完成的工件: {completed_jobs}/{len(env.jobs)}")
                print(f"    - AGV总距离: {total_distance:.2f}")
                print(f"    - 机器总工作时间: {machines_work[0]:.2f}")
                print(f"    - Coordinator动作: {list(actions.keys())}")
            
        except Exception as e:
            print(f"❌ 步骤 {step + 1} 执行失败: {e}")
            import traceback
            traceback.print_exc()
            break
    
    elapsed_time = time.time() - start_time
    
    print_step(3, "模拟完成！最终统计")
    print(f"""
    执行统计：
    - 总步数: {stats['steps']}
    - 完成工件: {stats['total_completed_jobs']}/{len(env.jobs)}
    - 总AGV距离: {stats['total_distance']:.2f}
    - 总机器工作时间: {stats['machines_work_time']:.2f}
    - 模拟耗时: {elapsed_time:.3f}秒
    
    最终环境时间: {env.env_timeline:.2f}
    """)
    
    print_step(4, "检查最终状态")
    print(f"""
    工件完成情况：
    """)
    for job in env.jobs:
        print(f"  工件 {job.id}: 完成={job.is_completed}")
    
    print(f"""
    AGV统计：
    """)
    for agv in env.agvs:
        print(f"  AGV {agv.id}: 完成任务={len(agv.finished_tasks)}, 总距离={agv.total_distance:.2f}")
    
    print("\n✅ 模拟循环完成！")
    return True


def tutorial_7_advanced_features():
    """
    教程6：高级功能
    演示一些高级的使用特性
    """
    print_section("教程 6: 高级功能", 1)
    
    print_step(1, "创建环境")
    try:
        from sky_executor.packet_factory.factory import PacketFactoryEnv
        env = PacketFactoryEnv()
        obs, info = env.reset(seed=42)
        print("✅ 环境创建成功")
    except Exception as e:
        print(f"❌ 失败: {e}")
        return False
    
    print_step(2, "访问内部数据结构")
    print(f"""
    1. 机器的工序队列：
    """)
    
    for machine in env.machines[:2]:
        print(f"  机器 {machine.id}:")
        print(f"    - 当前处理: {machine.current_op}")
        print(f"    - 队列长度: {len(machine.queue)}")
        if machine.queue:
            print(f"    - 队列中的第一个工序: {machine.queue[0]}")
    
    print(f"""
    2. AGV的详细信息：
    """)
    
    for agv in env.agvs[:2]:
        print(f"  AGV {agv.id}:")
        print(f"    - 当前节点: {agv.current_node}")
        print(f"    - 速度: {agv.speed}")
        print(f"    - 状态: {agv.status}")
        print(f"    - 正在运输: {agv.carrying_job}")
        print(f"    - 总距离: {agv.total_distance:.2f}")
    
    print_step(3, "访问哈希索引（高效查询）")
    print(f"""
    环境维护了多个哈希索引以支持高效查询：
    
    1. 机器哈希索引：
    """)
    
    for node_id, machine in list(env.hash_machines.items())[:3]:
        print(f"  节点 {node_id} -> 机器 {machine.id}")
    
    print(f"""
    2. 工序哈希索引（通过 job_id, op_id 快速查询）：
    """)
    
    for (job_id, op_id), op in list(env.hash_operations.items())[:3]:
        print(f"  (工件{job_id}, 工序{op_id}) -> 工序对象")
    
    print_step(4, "转移任务管理")
    print(f"""
    环境管理三个转移任务列表：
    
    1. 待分配转移任务 (pending_transfers): {len(env.pending_transfers)} 个
    2. 正在执行的转移任务 (active_transfers): {len(env.active_transfers)} 个
    3. 已完成的转移任务 (completed_transfers): {len(env.completed_transfers)} 个
    
    这些列表随着模拟的进行而动态变化。
    """)
    
    # 运行几步来生成一些转移任务
    for _ in range(5):
        env.step()
    
    print(f"""
    执行5步后的转移任务状态：
    """)
    print(f"    待分配: {len(env.pending_transfers)}")
    print(f"    执行中: {len(env.active_transfers)}")
    print(f"    已完成: {len(env.completed_transfers)}")
    
    if env.active_transfers:
        print(f"    执行中的任务示例: {env.active_transfers[0]}")
    
    print_step(5, "图查询")
    print(f"""
    可以对图结构进行各种查询：
    """)
    
    # 查询示例节点
    node_0 = env.graph.get_node(0)
    print(f"    节点 0: {node_0}")
    
    neighbors = env.graph.get_neighbors(0)
    print(f"    节点 0 的邻接节点 (前3个): {neighbors[:3]}")
    
    if len(neighbors) >= 2:
        dist = env.graph.get_distance(0, neighbors[0][0])
        print(f"    节点 0 到节点 {neighbors[0][0]} 的距离: {dist:.2f}")
    
    print("\n✅ 高级功能演示完成！")
    return True


def main():
    """运行所有教程"""
    print("\n")
    print("╔" + "═" * 78 + "╗")
    print("║" + " " * 78 + "║")
    print("║" + "  PacketFactory 交互式教程".center(78) + "║")
    print("║" + "  完整的逐步使用指南".center(78) + "║")
    print("║" + " " * 78 + "║")
    print("╚" + "═" * 78 + "╝")
    
    tutorials = [
        ("基础初始化", tutorial_1_basic_initialization),
        ("理解观察空间", tutorial_2_understanding_observation),
        ("自定义配置", tutorial_3_custom_configuration),
        ("Coordinator协调器", tutorial_4_coordinator_usage),
        ("环境交互", tutorial_5_environment_interaction),
        ("完整模拟循环", tutorial_6_simulation_loop_with_coordinator),
        ("高级功能", tutorial_7_advanced_features),
    ]
    
    results = {}
    
    for i, (name, tutorial_func) in enumerate(tutorials, 1):
        try:
            result = tutorial_func()
            results[name] = "✅ 通过" if result else "❌ 失败"
        except Exception as e:
            print(f"\n❌ 教程异常: {e}")
            import traceback
            traceback.print_exc()
            results[name] = "❌ 异常"
        
        # 教程间暂停
        if i < len(tutorials):
            print("\n按 Enter 继续下一个教程... ", end="", flush=True)
            try:
                input()
            except:
                pass
    
    # 打印总结
    print_section("教程总结", 1)
    print("\n教程执行结果：\n")
    for name, result in results.items():
        print(f"  {name:<20} {result}")
    
    print("\n" + "="*80)
    print("  所有教程完成！")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
