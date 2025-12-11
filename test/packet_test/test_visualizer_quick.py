"""
快速测试 PacketFactoryVisualizer
生成一个简单的工厂可视化图
"""

import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from sky_executor.packet_factory.factory import (
    PacketFactoryEnv,
    PacketFactoryVisualizer,
    GraphConfig,
    MachineConfig,
    JobConfig,
    AGVConfig,
)


def quick_test():
    """快速测试可视化器"""
    print("="*60)
    print("PacketFactory Visualizer Quick Test")
    print("="*60)
    
    # 创建小型工厂
    graph_config = GraphConfig(
        layout="grid",
        grid_width=5,
        grid_height=4
    )
    
    machine_config = MachineConfig(
        num_machines=3,
        node_ids=[5, 10, 15],  # 指定机器位置
        processing_time_range=(5.0, 15.0)
    )
    
    job_config = JobConfig(
        num_jobs=5,
        num_operations_range=(2, 3),
        processing_time_range=(3.0, 10.0)
    )
    
    agv_config = AGVConfig(
        num_agvs=2,
        speed=2.0,
        capacity=1
    )
    
    print("\n1. Creating PacketFactory environment...")
    env = PacketFactoryEnv(
        graph_config=graph_config,
        machine_config=machine_config,
        job_config=job_config,
        agv_config=agv_config
    )
    
    print(f"   ✓ Graph: {len(env.graph.nodes)} nodes, {len(env.graph.edges)} edges")
    print(f"   ✓ Machines: {len(env.machines)}")
    print(f"   ✓ AGVs: {len(env.agvs)}")
    print(f"   ✓ Jobs: {len(env.jobs)}")
    
    print("\n2. Wrapping with PacketFactoryVisualizer...")
    visualizer = PacketFactoryVisualizer(env, save_interval=25)
    print(f"   ✓ Visualizer created")
    print(f"   ✓ Save directory: {visualizer.run_dir}")
    
    print("\n3. Running simulation...")
    obs, info = visualizer.reset(seed=42)
    
    for step in range(50):
        # 简单的空动作
        actions = {
            'job_actions': {},
            'assign_actions': {},
            'agent_actions': {}
        }
        
        obs, rewards, terminated, truncated, info = visualizer.step(actions)
        
        if step % 10 == 0:
            completed = sum(1 for j in env.jobs if j.is_completed)
            print(f"   Step {step:3d}: Time={env.env_timeline:6.1f}, "
                  f"Completed={completed}/{len(env.jobs)} jobs")
        
        if terminated:
            print(f"   ✓ Environment terminated at step {step}")
            break
    
    print("\n4. Saving final report...")
    visualizer.save_final_report()
    
    print("\n" + "="*60)
    print("Test Complete!")
    print("="*60)
    print(f"\nVisualization files saved to:")
    print(f"  {visualizer.run_dir}/")
    print(f"\nFiles generated:")
    print(f"  - factory_layout.png         (Factory structure)")
    print(f"  - state_step_0025.png        (State at step 25)")
    print(f"  - final_report.png           (Comprehensive report)")
    print(f"  - statistics.json            (Numerical data)")
    print("\n" + "="*60)


if __name__ == "__main__":
    try:
        quick_test()
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
