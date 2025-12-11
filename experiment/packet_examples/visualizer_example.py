"""
PacketFactory Visualizer 使用示例
演示如何使用 PacketFactoryVisualizer 生成美观的工厂可视化图
"""

from sky_executor.packet_factory.factory.packet_factory_env import PacketFactoryEnv
from sky_executor.packet_factory.factory.Utils.structure import (
    GraphConfig, MachineConfig, JobConfig, AGVConfig,
    create_grid_graph
)
from sky_executor.packet_factory.factory.Metrics.PacketFactoryVisualizer import PacketFactoryVisualizer


def example_1_basic_visualization():
    """示例1：基础可视化 - 小型工厂"""
    print("\n" + "="*60)
    print("Example 1: Basic Visualization")
    print("="*60)
    
    # 创建简单的工厂配置
    graph_config = GraphConfig(layout="grid", grid_width=5, grid_height=4)
    machine_config = MachineConfig(
        num_machines=3,
        node_ids=[5, 10, 15],  # 在网格中间位置放置机器
        processing_time_range=(5.0, 15.0)
    )
    job_config = JobConfig(
        num_jobs=5,
        num_operations_range=(2, 4),
        processing_time_range=(3.0, 10.0)
    )
    agv_config = AGVConfig(
        num_agvs=2,
        speed=2.0,
        capacity=1
    )
    
    # 创建环境并包装可视化器
    env = PacketFactoryEnv(
        graph_config=graph_config,
        machine_config=machine_config,
        job_config=job_config,
        agv_config=agv_config
    )
    
    # 包装可视化器（每50步保存一次状态图）
    visualizer = PacketFactoryVisualizer(env, save_interval=50)
    
    print(f"Environment created with:")
    print(f"  - Graph: 5x4 grid ({len(env.graph.nodes)} nodes, {len(env.graph.edges)} edges)")
    print(f"  - Machines: {len(env.machines)}")
    print(f"  - AGVs: {len(env.agvs)}")
    print(f"  - Jobs: {len(env.jobs)}")
    
    # 运行仿真
    obs, info = visualizer.reset(seed=42)
    
    for step in range(200):
        # 空动作（让环境自己运行）
        actions = {
            'job_actions': {},
            'assign_actions': {},
            'agent_actions': {}
        }
        
        obs, rewards, terminated, truncated, info = visualizer.step(actions)
        
        if step % 50 == 0:
            print(f"Step {step}: Time={env.env_timeline:.1f}, "
                  f"Completed Jobs={sum(1 for j in env.jobs if j.is_completed)}/{len(env.jobs)}")
        
        if terminated:
            print(f"All jobs completed at step {step}!")
            break
    
    # 保存最终报告
    visualizer.save_final_report()
    print("\n✓ Visualization saved to: sky_logs/renders/packet_factory/run_XXXX/")


def example_2_large_factory():
    """示例2：大型工厂可视化"""
    print("\n" + "="*60)
    print("Example 2: Large Factory Visualization")
    print("="*60)
    
    # 更大的工厂
    graph_config = GraphConfig(layout="grid", grid_width=10, grid_height=8)
    machine_config = MachineConfig(
        num_machines=8,
        processing_time_range=(3.0, 20.0)
    )
    job_config = JobConfig(
        num_jobs=15,
        num_operations_range=(3, 6),
        processing_time_range=(5.0, 15.0)
    )
    agv_config = AGVConfig(
        num_agvs=5,
        speed=3.0,
        capacity=2
    )
    
    env = PacketFactoryEnv(
        graph_config=graph_config,
        machine_config=machine_config,
        job_config=job_config,
        agv_config=agv_config
    )
    
    # 更频繁地保存状态（每30步）
    visualizer = PacketFactoryVisualizer(env, save_interval=30)
    
    print(f"Large factory created:")
    print(f"  - Graph: 10x8 grid ({len(env.graph.nodes)} nodes)")
    print(f"  - Machines: {len(env.machines)}")
    print(f"  - AGVs: {len(env.agvs)}")
    print(f"  - Jobs: {len(env.jobs)}")
    
    obs, info = visualizer.reset(seed=123)
    
    # 运行300步
    for step in range(300):
        actions = {
            'job_actions': {},
            'assign_actions': {},
            'agent_actions': {}
        }
        
        obs, rewards, terminated, truncated, info = visualizer.step(actions)
        
        if step % 100 == 0:
            completed = sum(1 for j in env.jobs if j.is_completed)
            print(f"Step {step}: Completed {completed}/{len(env.jobs)} jobs")
    
    visualizer.save_final_report()
    print("\n✓ Large factory visualization complete!")


def example_3_custom_graph():
    """示例3：自定义图结构的可视化"""
    print("\n" + "="*60)
    print("Example 3: Custom Graph Visualization")
    print("="*60)
    
    # 手动创建一个圆形布局（使用字典格式）
    import numpy as np
    
    num_nodes = 12
    radius = 10.0
    custom_nodes = []
    
    # 创建圆形节点（转换为字典）
    for i in range(num_nodes):
        angle = 2 * np.pi * i / num_nodes
        x = radius * np.cos(angle)
        y = radius * np.sin(angle)
        node_type = 'machine' if i % 3 == 0 else 'waypoint'
        custom_nodes.append({
            'node_id': i,
            'x': float(x),
            'y': float(y),
            'node_type': node_type
        })
    
    # 中心节点
    custom_nodes.append({
        'node_id': num_nodes,
        'x': 0.0,
        'y': 0.0,
        'node_type': 'warehouse'
    })
    
    # 创建边：环形连接 + 辐射连接（转换为字典）
    custom_edges = []
    for i in range(num_nodes):
        # 环形
        custom_edges.append({
            'edge_id': i*2,
            'from_node': i,
            'to_node': (i+1) % num_nodes,
            'weight': 1.0,
            'bidirectional': True
        })
        # 辐射（连接到中心）
        custom_edges.append({
            'edge_id': i*2+1,
            'from_node': i,
            'to_node': num_nodes,
            'weight': 1.0,
            'bidirectional': True
        })
    
    graph_config = GraphConfig(
        layout="custom",
        custom_nodes=custom_nodes,
        custom_edges=custom_edges
    )
    
    machine_config = MachineConfig(
        num_machines=4,
        node_ids=[0, 3, 6, 9],  # 均匀分布的机器
        processing_time_range=(5.0, 12.0)
    )
    
    job_config = JobConfig(num_jobs=8, num_operations_range=(2, 4))
    agv_config = AGVConfig(num_agvs=3, speed=2.5)
    
    env = PacketFactoryEnv(
        graph_config=graph_config,
        machine_config=machine_config,
        job_config=job_config,
        agv_config=agv_config
    )
    
    visualizer = PacketFactoryVisualizer(env, save_interval=40)
    
    print(f"Custom circular factory:")
    print(f"  - Circular layout with {num_nodes} peripheral nodes + 1 central hub")
    print(f"  - {len(env.machines)} machines at cardinal points")
    print(f"  - {len(env.agvs)} AGVs")
    
    obs, info = visualizer.reset(seed=999)
    
    for step in range(200):
        actions = {
            'job_actions': {},
            'assign_actions': {},
            'agent_actions': {}
        }
        
        obs, rewards, terminated, truncated, info = visualizer.step(actions)
        
        if step % 50 == 0:
            print(f"Step {step}: Central hub traffic = "
                  f"{sum(1 for agv in env.agvs if agv.current_node == num_nodes)} AGVs")
    
    visualizer.save_final_report()
    print("\n✓ Custom graph visualization complete!")


def example_4_metrics_only():
    """示例4：只使用指标统计（不保存中间图）"""
    print("\n" + "="*60)
    print("Example 4: Metrics Only (No Intermediate Images)")
    print("="*60)
    
    graph_config = GraphConfig(layout="grid", grid_width=6, grid_height=5)
    machine_config = MachineConfig(num_machines=5)
    job_config = JobConfig(num_jobs=10, num_operations_range=(2, 5))
    agv_config = AGVConfig(num_agvs=3, speed=2.0)
    
    env = PacketFactoryEnv(
        graph_config=graph_config,
        machine_config=machine_config,
        job_config=job_config,
        agv_config=agv_config
    )
    
    # 设置很大的save_interval，避免中间保存
    visualizer = PacketFactoryVisualizer(env, save_interval=999999)
    
    obs, info = visualizer.reset(seed=555)
    
    for step in range(200):
        actions = {
            'job_actions': {},
            'assign_actions': {},
            'agent_actions': {}
        }
        
        obs, rewards, terminated, truncated, info = visualizer.step(actions)
    
    # 只保存最终报告
    visualizer.save_final_report()
    
    # 打印关键指标
    metrics = visualizer.get_metrics()
    print(f"\nFinal Metrics:")
    print(f"  - Total steps: {metrics['step_count']}")
    print(f"  - Completed tasks: {metrics['completed_tasks']}")
    print(f"  - Completed jobs: {metrics['completed_jobs']}")
    print(f"  - Total node visits: {sum(metrics['node_visit_count'].values())}")
    print(f"  - Total edge flows: {sum(metrics['edge_flow_count'].values())}")
    print("\n✓ Metrics-only mode complete!")


if __name__ == "__main__":
    # 运行所有示例
    examples = [
        example_1_basic_visualization,
        example_2_large_factory,
        example_3_custom_graph,
        example_4_metrics_only,
    ]
    
    print("\n" + "="*70)
    print("PacketFactory Visualizer Examples")
    print("="*70)
    print("\nThese examples demonstrate:")
    print("  1. Basic visualization on small factory")
    print("  2. Large-scale factory with more components")
    print("  3. Custom circular graph layout")
    print("  4. Metrics-only mode (no intermediate images)")
    print("\nAll visualizations will be saved to: sky_logs/renders/packet_factory/")
    print("="*70)
    
    for i, example_func in enumerate(examples, 1):
        try:
            example_func()
        except Exception as e:
            print(f"\n✗ Example {i} failed: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "="*70)
    print("All examples completed!")
    print("Check sky_logs/renders/packet_factory/ for output images")
    print("="*70)
