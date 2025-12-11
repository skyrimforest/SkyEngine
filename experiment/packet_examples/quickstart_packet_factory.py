"""
@Project ：SkyEngine
@File    ：quickstart_packet_factory.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/12/10

PacketFactory Quick Start Example
展示如何使用重构后的packet_factory环境
"""

import sys
sys.path.insert(0, "d:/Project/finalPro/SkyEngine")

from sky_executor.packet_factory.factory import (
    PacketFactoryEnv,
    GraphConfig,
    MachineConfig,
    JobConfig,
    AGVConfig,
)
from sky_executor.packet_factory.factory.Component.packet_coordinator import PacketCoordinator


def example_1_basic_usage():
    """示例1：基本使用"""
    print("\n" + "="*70)
    print("Example 1: Basic Usage")
    print("="*70 + "\n")
    
    # 创建环境（使用默认配置）
    env = PacketFactoryEnv()
    
    # 重置环境
    obs, info = env.reset(seed=42)
    
    print(f"Environment initialized:")
    print(f"  - Nodes: {len(env.graph.nodes)}")
    print(f"  - Machines: {len(env.machines)}")
    print(f"  - AGVs: {len(env.agvs)}")
    print(f"  - Jobs: {len(env.jobs)}")
    print(f"  - Total operations: {len(env.hash_operations)}")
    
    # 创建协调器
    coordinator = PacketCoordinator()
    
    # 运行环境
    max_steps = 100
    for step in range(max_steps):
        # 获取决策
        actions = coordinator.decide(obs)
        
        # 执行动作
        obs, rewards, terminated, truncated, info = env.step(actions)
        
        # 渲染（每10步）
        if step % 10 == 0:
            env.render()
        
        # 检查终止条件
        if terminated or truncated:
            print(f"\nEnvironment finished at step {step}")
            print(f"  - Completed jobs: {info['completed_jobs']}/{len(env.jobs)}")
            print(f"  - Final timeline: {info['timeline']:.1f}")
            break
    
    env.close()


def example_2_custom_config():
    """示例2：自定义配置"""
    print("\n" + "="*70)
    print("Example 2: Custom Configuration")
    print("="*70 + "\n")
    
    # 自定义配置
    graph_config = GraphConfig(
        num_nodes=16,  # 4x4网格
        layout="grid",
        width=80.0,
        height=80.0,
        seed=123
    )
    
    machine_config = MachineConfig(
        num_machines=4,
        placement_strategy="random",
        machine_types=["milling", "drilling", "assembly"],
        seed=123
    )
    
    job_config = JobConfig(
        num_jobs=5,
        num_ops_range=(2, 3),
        proc_time_range=(10.0, 20.0),
        release_strategy="immediate",
        seed=123
    )
    
    agv_config = AGVConfig(
        num_agvs=2,
        speed=2.0,
        placement_strategy="random",
        seed=123
    )
    
    # 创建环境
    env = PacketFactoryEnv(
        graph_config=graph_config,
        machine_config=machine_config,
        job_config=job_config,
        agv_config=agv_config
    )
    
    obs, info = env.reset()
    
    print(f"Custom environment created:")
    print(f"  - Graph: {len(env.graph.nodes)} nodes, {len(env.graph.edges)} edges")
    print(f"  - Machines: {[(m.id, m.machine_type) for m in env.machines]}")
    print(f"  - AGVs: {[(agv.id, agv.current_node) for agv in env.agvs]}")
    print(f"  - Jobs: {len(env.jobs)}")
    
    # 打印图的邻接信息
    print(f"\nGraph adjacency (first 3 nodes):")
    for node_id in list(env.graph.nodes.keys())[:3]:
        neighbors = env.graph.get_neighbors(node_id)
        print(f"  Node {node_id}: {len(neighbors)} neighbors")


def example_3_with_different_solvers():
    """示例3：使用不同的Solver"""
    print("\n" + "="*70)
    print("Example 3: Different Solvers")
    print("="*70 + "\n")
    
    env = PacketFactoryEnv()
    obs, info = env.reset(seed=42)
    
    # 方案1：Dijkstra + Greedy + Random
    print("Testing: Dijkstra + Greedy + Random")
    coordinator1 = PacketCoordinator(
        job_solver="greedy",
        route_solver="graph_dijkstra",
        assigner="random"
    )
    
    for step in range(20):
        actions = coordinator1.decide(obs)
        obs, rewards, terminated, truncated, info = env.step(actions)
        if terminated or truncated:
            break
    
    print(f"  After 20 steps: {info['completed_jobs']} jobs completed")
    
    # 重置环境
    obs, info = env.reset(seed=42)
    
    # 方案2：A* + Greedy + Random
    print("\nTesting: A* + Greedy + Random")
    coordinator2 = PacketCoordinator(
        job_solver="greedy",
        route_solver="graph_astar",
        assigner="random"
    )
    
    for step in range(20):
        actions = coordinator2.decide(obs)
        obs, rewards, terminated, truncated, info = env.step(actions)
        if terminated or truncated:
            break
    
    print(f"  After 20 steps: {info['completed_jobs']} jobs completed")


def example_4_metrics_and_stats():
    """示例4：指标统计"""
    print("\n" + "="*70)
    print("Example 4: Metrics and Statistics")
    print("="*70 + "\n")
    
    env = PacketFactoryEnv()
    obs, info = env.reset(seed=42)
    
    coordinator = PacketCoordinator()
    
    # 运行环境
    for step in range(100):
        actions = coordinator.decide(obs)
        obs, rewards, terminated, truncated, info = env.step(actions)
        
        if terminated or truncated:
            break
    
    # 统计信息
    print(f"Simulation Results:")
    print(f"  - Total steps: {step + 1}")
    print(f"  - Final timeline: {env.env_timeline:.1f}")
    print(f"  - Completed jobs: {sum(1 for job in env.jobs if job.is_completed)}/{len(env.jobs)}")
    
    # Job统计
    print(f"\nJob Statistics:")
    for job in env.jobs[:3]:  # 前3个job
        if job.is_completed:
            print(f"  Job {job.job_id}:")
            print(f"    - Completion time: {job.completion_time:.1f}")
            print(f"    - Operations: {len(job.ops)}")
            for op in job.ops:
                print(f"      Op {op.op_id}: Machine {op.assigned_machine}, "
                      f"Process time: {op.proc_time:.1f}")
    
    # Machine统计
    print(f"\nMachine Statistics:")
    for machine in env.machines:
        utilization = machine.total_work_time / env.env_timeline if env.env_timeline > 0 else 0
        print(f"  Machine {machine.id}:")
        print(f"    - Location (node): {machine.node_id}")
        print(f"    - Utilization: {utilization*100:.1f}%")
        print(f"    - Processed ops: {machine.processed_ops_count}")
    
    # AGV统计
    print(f"\nAGV Statistics:")
    for agv in env.agvs:
        print(f"  AGV {agv.id}:")
        print(f"    - Current position (node): {agv.current_node}")
        print(f"    - Total distance: {agv.total_distance:.1f}")
        print(f"    - Completed tasks: {len(agv.finished_tasks)}")
        print(f"    - Status: {agv.status}")
    
    # 任务统计
    print(f"\nTask Statistics:")
    print(f"  - Completed transfers: {len(env.completed_transfers)}")
    print(f"  - Active transfers: {len(env.active_transfers)}")
    print(f"  - Pending transfers: {len(env.pending_transfers)}")


def example_5_graph_visualization_data():
    """示例5：获取可视化数据"""
    print("\n" + "="*70)
    print("Example 5: Graph Visualization Data")
    print("="*70 + "\n")
    
    env = PacketFactoryEnv()
    obs, info = env.reset(seed=42)
    
    # 导出图数据（用于可视化）
    print("Graph structure (for visualization):")
    print(f"\nNodes ({len(env.graph.nodes)}):")
    for node_id, node in list(env.graph.nodes.items())[:5]:  # 前5个
        print(f"  Node {node_id}: pos=({node.x:.1f}, {node.y:.1f}), type={node.node_type}")
    
    print(f"\nEdges ({len(env.graph.edges)}):")
    for edge in env.graph.edges[:5]:  # 前5条
        print(f"  Edge {edge.edge_id}: {edge.from_node} -> {edge.to_node}, "
              f"weight={edge.weight:.2f}, bidirectional={edge.bidirectional}")
    
    # 机器位置
    print(f"\nMachine positions:")
    for machine in env.machines:
        node = env.graph.get_node(machine.node_id)
        if node:
            print(f"  Machine {machine.id}: node {machine.node_id} at ({node.x:.1f}, {node.y:.1f})")
    
    # AGV位置
    print(f"\nAGV positions:")
    for agv in env.agvs:
        node = env.graph.get_node(agv.current_node)
        if node:
            print(f"  AGV {agv.id}: node {agv.current_node} at ({node.x:.1f}, {node.y:.1f})")


def main():
    """运行所有示例"""
    examples = [
        example_1_basic_usage,
        example_2_custom_config,
        example_3_with_different_solvers,
        example_4_metrics_and_stats,
        example_5_graph_visualization_data,
    ]
    
    for i, example_func in enumerate(examples, 1):
        try:
            example_func()
        except Exception as e:
            print(f"\n❌ Example {i} failed: {e}")
            import traceback
            traceback.print_exc()
        
        if i < len(examples):
            input("\nPress Enter to continue to next example...")
    
    print("\n" + "="*70)
    print("All examples completed!")
    print("="*70)


if __name__ == "__main__":
    main()
