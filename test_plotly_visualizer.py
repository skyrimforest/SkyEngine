"""
测试Plotly交互式可视化器
展示：
1. 不使用matplotlib的可视化
2. AGV不同速度
3. 曲线路径
"""

from sky_executor.packet_factory.factory import (
    PacketFactoryEnv,
    GraphConfig,
    MachineConfig,
    JobConfig,
    AGVConfig,
)
from sky_executor.packet_factory.factory.Metrics.PlotlyFactoryVisualizer import PlotlyFactoryVisualizer


def test_plotly_with_varied_speeds_and_curves():
    """测试Plotly可视化器（不同速度AGV + 曲线路径）"""
    print("="*70)
    print("Plotly Interactive Visualizer Test")
    print("Features: Variable AGV speeds + Curved paths")
    print("="*70)
    
    # 创建自定义图（带曲线路径）
    from sky_executor.packet_factory.factory.Utils.structure import Node, Edge, Graph
    import numpy as np
    
    # 创建圆形布局
    num_nodes = 12
    radius = 15.0
    custom_nodes_dict = []
    
    print("\n1. Creating custom factory layout...")
    for i in range(num_nodes):
        angle = 2 * np.pi * i / num_nodes
        x = radius * np.cos(angle) + 50  # 中心在(50, 50)
        y = radius * np.sin(angle) + 50
        node_type = 'machine' if i % 3 == 0 else 'waypoint'
        custom_nodes_dict.append({
            'node_id': i,
            'x': float(x),
            'y': float(y),
            'node_type': node_type
        })
    
    # 中心节点
    custom_nodes_dict.append({
        'node_id': num_nodes,
        'x': 50.0,
        'y': 50.0,
        'node_type': 'warehouse'
    })
    
    # 创建边：环形（圆弧）+ 辐射（直线）
    custom_edges_dict = []
    edge_id = 0
    
    for i in range(num_nodes):
        # 环形边（使用圆弧）
        custom_edges_dict.append({
            'edge_id': edge_id,
            'from_node': i,
            'to_node': (i+1) % num_nodes,
            'weight': 1.0,
            'bidirectional': True,
            'path_type': 'arc',
            'curvature': 0.2  # 轻微弯曲
        })
        edge_id += 1
        
        # 辐射边（直线）
        custom_edges_dict.append({
            'edge_id': edge_id,
            'from_node': i,
            'to_node': num_nodes,
            'weight': 1.0,
            'bidirectional': True,
            'path_type': 'straight'
        })
        edge_id += 1
    
    graph_config = GraphConfig(
        layout="custom",
        custom_nodes=custom_nodes_dict,
        custom_edges=custom_edges_dict
    )
    print(f"   ✓ Custom circular layout created")
    print(f"   ✓ {len(custom_nodes_dict)} nodes, {len(custom_edges_dict)} edges")
    print(f"   ✓ Curved paths enabled")
    
    # 机器配置
    machine_config = MachineConfig(
        num_machines=4,
        node_ids=[0, 3, 6, 9],  # 在圆周上均匀分布
        processing_time_range=(5.0, 15.0)
    )
    
    # Job配置
    job_config = JobConfig(
        num_jobs=8,
        num_operations_range=(2, 4),
        processing_time_range=(3.0, 12.0)
    )
    
    # AGV配置 - 使用不同速度
    print("\n2. Configuring AGVs with varied speeds...")
    agv_config = AGVConfig(
        num_agvs=5,
        speed_distribution="uniform",  # 均匀分布
        speed_range=(1.0, 3.0),  # 速度范围 1-3 m/s
        seed=42
    )
    
    print(f"   ✓ 5 AGVs with speeds uniformly distributed in [1.0, 3.0] m/s")
    
    # 创建环境
    print("\n3. Creating PacketFactory environment...")
    env = PacketFactoryEnv(
        graph_config=graph_config,
        machine_config=machine_config,
        job_config=job_config,
        agv_config=agv_config
    )
    
    print(f"   ✓ Environment created")
    print(f"   ✓ Graph: {len(env.graph.nodes)} nodes, {len(env.graph.edges)} edges")
    print(f"   ✓ Machines: {len(env.machines)}")
    print(f"   ✓ AGVs: {len(env.agvs)}")
    print(f"   ✓ Jobs: {len(env.jobs)}")
    
    # 显示AGV速度
    print(f"\n   AGV Speed Distribution:")
    for agv in env.agvs:
        print(f"     - AGV {agv.id}: {agv.speed:.2f} m/s")
    
    # 创建Plotly可视化器
    print("\n4. Creating Plotly visualizer...")
    visualizer = PlotlyFactoryVisualizer(env, save_interval=25)
    print(f"   ✓ Visualizer initialized")
    print(f"   ✓ Output directory: {visualizer.run_dir}")
    
    # 运行仿真
    print("\n5. Running simulation...")
    obs, info = visualizer.reset(seed=42)
    
    for step in range(100):
        actions = {
            'job_actions': {},
            'assign_actions': {},
            'agent_actions': {}
        }
        
        obs, rewards, terminated, truncated, info = visualizer.step(actions)
        
        if step % 20 == 0:
            completed = sum(1 for j in env.jobs if j.is_completed)
            active_agvs = sum(1 for agv in env.agvs if agv.status == "MOVING")
            
            print(f"   Step {step:3d}: Time={env.env_timeline:6.1f}s | "
                  f"Jobs: {completed}/{len(env.jobs)} | "
                  f"AGVs moving: {active_agvs}")
        
        if terminated:
            print(f"   ✓ Simulation completed at step {step}")
            break
    
    # 保存最终报告
    print("\n6. Generating final report...")
    visualizer.save_final_report()
    
    print("\n" + "="*70)
    print("Test Complete!")
    print("="*70)
    print(f"\n🌐 Interactive Visualizations (Open in Browser):")
    print(f"   {visualizer.run_dir}/")
    print(f"\n📁 Generated HTML files:")
    print(f"   - factory_layout_interactive.html  (Main interactive view)")
    print(f"   - snapshot_step_XXXX.html          (Status snapshots)")
    print(f"   - trajectory_animation.html        (AGV animation)")
    print(f"   - statistics.json                  (Performance data)")
    print(f"\n✨ Features:")
    print(f"   ✓ No matplotlib dependency")
    print(f"   ✓ Interactive controls (zoom, pan, hover)")
    print(f"   ✓ AGV speeds color-coded (blue=slow, red=fast)")
    print(f"   ✓ Curved path visualization")
    print(f"   ✓ Real-time statistics")
    print("="*70)
    print(f"\n💡 To view: Open '{visualizer.run_dir}/factory_layout_interactive.html'")
    print(f"   in your web browser (Chrome, Firefox, Edge, etc.)")
    print("="*70)


def test_gaussian_speed_distribution():
    """测试高斯分布速度"""
    print("\n\n" + "="*70)
    print("Test 2: Gaussian Speed Distribution")
    print("="*70)
    
    agv_config = AGVConfig(
        num_agvs=10,
        speed_distribution="gaussian",
        speed_mean=2.0,
        speed_std=0.5,
        seed=123
    )
    
    graph_config = GraphConfig(layout="grid", grid_width=6, grid_height=5)
    machine_config = MachineConfig(num_machines=4)
    job_config = JobConfig(num_jobs=6)
    
    env = PacketFactoryEnv(
        graph_config=graph_config,
        machine_config=machine_config,
        job_config=job_config,
        agv_config=agv_config
    )
    
    print(f"\nAGV Speeds (Gaussian distribution, μ=2.0, σ=0.5):")
    speeds = [agv.speed for agv in env.agvs]
    print(f"  Mean: {np.mean(speeds):.2f} m/s")
    print(f"  Std:  {np.std(speeds):.2f} m/s")
    print(f"  Range: [{min(speeds):.2f}, {max(speeds):.2f}] m/s")
    
    visualizer = PlotlyFactoryVisualizer(env, save_interval=30)
    obs, info = visualizer.reset()
    
    # 简短运行
    for step in range(50):
        obs, rewards, terminated, truncated, info = visualizer.step({
            'job_actions': {}, 'assign_actions': {}, 'agent_actions': {}
        })
    
    visualizer.save_final_report()
    
    print(f"\n✓ Gaussian distribution test complete!")
    print(f"  Output: {visualizer.run_dir}")


if __name__ == "__main__":
    import numpy as np
    
    try:
        # 测试1：曲线路径 + 均匀分布速度
        test_plotly_with_varied_speeds_and_curves()
        
        # 测试2：高斯分布速度
        test_gaussian_speed_distribution()
        
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
