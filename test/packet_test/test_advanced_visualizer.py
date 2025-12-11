"""
测试高级工厂可视化器
展示专业级别的工厂仿真可视化
"""

from sky_executor.packet_factory.factory import (
    PacketFactoryEnv,
    GraphConfig,
    MachineConfig,
    JobConfig,
    AGVConfig,
)
from sky_executor.packet_factory.factory.Metrics.AdvancedFactoryVisualizer import (
    AdvancedFactoryVisualizer,
    VisualizationConfig
)


def test_advanced_visualizer():
    """测试高级可视化器"""
    print("="*70)
    print("Advanced Factory Visualizer Test")
    print("="*70)
    
    # 创建一个中型工厂
    graph_config = GraphConfig(
        layout="grid",
        grid_width=8,
        grid_height=6
    )
    
    machine_config = MachineConfig(
        num_machines=6,
        node_ids=[9, 12, 21, 24, 33, 36],  # 分布在工厂不同位置
        processing_time_range=(5.0, 15.0)
    )
    
    job_config = JobConfig(
        num_jobs=10,
        num_operations_range=(2, 4),
        processing_time_range=(3.0, 12.0)
    )
    
    agv_config = AGVConfig(
        num_agvs=4,
        speed=2.5,
        capacity=1
    )
    
    print("\n1. Creating factory environment...")
    env = PacketFactoryEnv(
        graph_config=graph_config,
        machine_config=machine_config,
        job_config=job_config,
        agv_config=agv_config
    )
    
    print(f"   ✓ Factory size: {len(env.graph.nodes)} nodes, {len(env.graph.edges)} edges")
    print(f"   ✓ Equipment: {len(env.machines)} machines, {len(env.agvs)} AGVs")
    print(f"   ✓ Workload: {len(env.jobs)} jobs")
    
    # 创建可视化配置
    viz_config = VisualizationConfig(
        style="industrial",
        show_shadows=True,
        show_grid=True,
        show_labels=True,
        show_heatmap=True,
        show_trajectories=True,
        use_3d_effect=True,
        color_scheme="factory"
    )
    
    print("\n2. Creating advanced visualizer...")
    visualizer = AdvancedFactoryVisualizer(env, config=viz_config, save_interval=30)
    print(f"   ✓ Visualizer initialized")
    print(f"   ✓ Output directory: {visualizer.run_dir}")
    
    print("\n3. Running simulation...")
    obs, info = visualizer.reset(seed=42)
    
    for step in range(100):
        # 空动作（让环境自行运行）
        actions = {
            'job_actions': {},
            'assign_actions': {},
            'agent_actions': {}
        }
        
        obs, rewards, terminated, truncated, info = visualizer.step(actions)
        
        if step % 20 == 0:
            completed_jobs = sum(1 for j in env.jobs if j.is_completed)
            active_agvs = sum(1 for agv in env.agvs if agv.status == "MOVING")
            busy_machines = sum(1 for m in env.machines if m.current_op is not None)
            
            print(f"   Step {step:3d}: Time={env.env_timeline:6.1f}s | "
                  f"Jobs: {completed_jobs}/{len(env.jobs)} | "
                  f"AGVs moving: {active_agvs} | "
                  f"Machines busy: {busy_machines}")
        
        if terminated:
            print(f"   ✓ Simulation completed at step {step}")
            break
    
    print("\n4. Generating final report...")
    visualizer.save_final_report()
    
    print("\n" + "="*70)
    print("Test Complete!")
    print("="*70)
    print(f"\n📊 Advanced Visualizations saved to:")
    print(f"   {visualizer.run_dir}/")
    print(f"\n📁 Generated files:")
    print(f"   - factory_layout_advanced.png    (Professional 3D layout)")
    print(f"   - snapshot_step_XXXX.png         (Real-time status snapshots)")
    print(f"   - statistics.json                (Performance metrics)")
    print("\n💡 Features:")
    print("   ✓ 3D isometric machine visualization")
    print("   ✓ Real-time status indicators")
    print("   ✓ AGV trajectory tracking")
    print("   ✓ Congestion heatmap overlay")
    print("   ✓ Professional factory grid")
    print("   ✓ Shadow effects and depth")
    print("="*70)


if __name__ == "__main__":
    try:
        test_advanced_visualizer()
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
