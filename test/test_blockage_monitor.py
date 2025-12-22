"""
@Project ：SkyEngine
@File    ：test_blockage_monitor.py
@IDE     ：PyCharm
@Author  ：AI Assistant
@Date    ：2025/12/23

测试BlockageMonitor - 演示如何使用阻塞分析监视器
"""

import sys
import os

# 添加父目录到路径以支持导入
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np


def test_blockage_monitor_with_env():
    """集成测试：使用GridFactoryEnv和BlockageMonitor"""
    
    print("=" * 80)
    print("Test: BlockageMonitor with GridFactoryEnv")
    print("=" * 80)
    
    try:
        from sky_executor.grid_factory.factory.grid_factory_env import GridFactoryEnv
        from sky_executor.grid_factory.factory.Metrics.BlockageMonitor import BlockageMonitor
        from sky_executor.grid_factory.factory.Metrics.MetricsMonitorFactory import MetricsMonitorFactory
        from pogema import GridConfig
        from sky_executor.grid_factory.factory.Utils.structure import (
            MachineConfig,
            JobConfig,
        )
        
        # 创建环境配置
        grid_config = GridConfig(
            num_agents=4,
            size=32,
            density=0.1,
            seed=42,
            max_episode_steps=256,
            obs_radius=5,
            on_target="restart",
        )
        
        machine_config = MachineConfig(
            num_machines=4,
            strategy="random",
            seed=42,
            zones=2,
            grid_spacing=8,
            noise=0.5,
        )
        
        job_config = JobConfig(
            num_jobs=3,
            min_ops_per_job=2,
            max_ops_per_job=3,
            min_proc_time=2,
            max_proc_time=5,
            machine_choices=2,
            total_machines=4,
            seed=42,
        )
        
        # 创建环境
        env = GridFactoryEnv(
            grid_config=grid_config,
            machine_config=machine_config,
            job_config=job_config,
        )
        
        # 使用工厂方法创建BlockageMonitor
        env = MetricsMonitorFactory.create("blockage_monitor", env=env)
        
        print("✅ Environment and BlockageMonitor created successfully")
        print(f"  - Grid Size: {grid_config.size}×{grid_config.size}")
        print(f"  - Number of Agents: {grid_config.num_agents}")
        print(f"  - Number of Machines: {machine_config.num_machines}")
        
        # 重置环境
        print("\n【Running environment to collect blockage data】")
        obs, info = env.reset()
        print(f"  Environment reset")
        
        # 运行若干步
        n_steps = 200
        for step in range(n_steps):
            # 随机动作
            actions = {
                "agent_actions": {i: np.random.randint(0, 4) for i in range(grid_config.num_agents)},
                "job_actions": {},
                "assign_actions": {},
            }
            obs, reward, terminated, truncated, info = env.step(actions)
            
            if step % 50 == 0:
                print(f"  Step {step}/{n_steps}")
            
            if all(terminated) or all(truncated):
                print(f"  Episode ended at step {step}")
                break
        
        # 获取监视器实例
        monitor = env
        while hasattr(monitor, 'env') and not isinstance(monitor, type(env).__bases__[0]):
            if hasattr(monitor, 'monitor_name') and monitor.monitor_name == "BlockageMonitor":
                break
            monitor = monitor.env
        
        # 获取指标
        metrics = monitor.get_metrics()
        
        print("\n【Blockage Statistics】")
        print(f"  Total Blockage Events: {metrics['total_blockages']}")
        print(f"  Total Grid Visits: {metrics['total_visits']}")
        print(f"  Total Wait Time: {metrics['total_wait_time']} steps")
        print(f"  Average Wait Time: {metrics['avg_wait_time']:.2f} steps/visit")
        print(f"  Maximum Wait Time: {metrics['max_wait_time']} steps")
        print(f"  Maximum Occupancy: {metrics['max_occupancy']} AGVs/position")
        
        print("\n【Top Blockage Positions】")
        for i, blockage_info in enumerate(metrics['blockage_positions'][:5], 1):
            pos = blockage_info['position']
            print(f"  {i}. Position {pos}:")
            print(f"      - Blockage Events: {blockage_info['blockages']}")
            print(f"      - Total Visits: {blockage_info['visits']}")
            print(f"      - Wait Time: {blockage_info['wait_time']} steps")
        
        # 生成报告
        print("\n【Generating Blockage Report】")
        report = monitor.get_blockage_report()
        print(report)
        
        # 保存报告
        metrics_file = monitor.metrics_save()
        print(f"\n✅ Metrics saved to: {metrics_file}")
        
        # 绘制热力图
        print("\n【Visualizing Blockage Heatmap】")
        try:
            monitor.visualize_blockage_heatmap()
            print("✅ Heatmap visualization completed")
        except Exception as e:
            print(f"⚠️  Visualization failed: {e}")
        
        env.close()
        print("\n✅ Test completed successfully!")
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        import traceback
        traceback.print_exc()
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()


def test_blockage_monitor_standalone():
    """独立测试：使用模拟数据测试BlockageMonitor"""
    
    print("\n" + "=" * 80)
    print("Test: BlockageMonitor Standalone (Mock Environment)")
    print("=" * 80)
    
    try:
        from sky_executor.grid_factory.factory.Metrics.BlockageMonitor import BlockageMonitor
        
        # 创建一个简单的模拟环境（最小包装）
        class MockGridConfig:
            size = 32
        
        class MockGrid:
            def __init__(self):
                self.positions_xy = [(5, 5), (10, 10), (15, 15), (20, 20)]
            
            def get_obstacles(self):
                obs = np.zeros((32, 32), dtype=np.uint8)
                obs[15:18, 10:25] = 1
                obs[5:25, 15:18] = 1
                return obs
        
        class MockPogemaEnv:
            def __init__(self):
                self.grid = MockGrid()
        
        class MockEnv:
            def __init__(self):
                self.grid_config = MockGridConfig()
                self.pogema_env = MockPogemaEnv()
            
            def reset(self, **kwargs):
                return None, {}
            
            def step(self, action):
                # 模拟AGV运动
                self.pogema_env.grid.positions_xy = [
                    (5 + np.random.randint(-2, 3), 5 + np.random.randint(-2, 3)),
                    (10 + np.random.randint(-2, 3), 10 + np.random.randint(-2, 3)),
                    (15 + np.random.randint(-2, 3), 15 + np.random.randint(-2, 3)),
                    (20 + np.random.randint(-2, 3), 20 + np.random.randint(-2, 3)),
                ]
                return None, None, False, False, {}
        
        # 创建BlockageMonitor
        mock_env = MockEnv()
        monitor = BlockageMonitor(mock_env)
        
        print("✅ BlockageMonitor created with mock environment")
        
        # 运行几步
        print("\n【Simulating AGV movements】")
        monitor.reset()
        
        np.random.seed(42)
        for step in range(100):
            monitor.step(None)
            if step % 20 == 0:
                print(f"  Step {step}")
        
        # 获取统计信息
        metrics = monitor.get_metrics()
        
        print("\n【Blockage Statistics】")
        print(f"  Total Blockage Events: {metrics['total_blockages']}")
        print(f"  Total Grid Visits: {metrics['total_visits']}")
        print(f"  Total Wait Time: {metrics['total_wait_time']} steps")
        print(f"  Average Wait Time: {metrics['avg_wait_time']:.2f} steps")
        print(f"  Maximum Occupancy: {metrics['max_occupancy']}")
        
        # 获取热力图数据
        heatmaps = monitor.get_heatmaps()
        print("\n【Heatmap Data Available】")
        for name, heatmap in heatmaps.items():
            print(f"  - {name}: shape={heatmap.shape}, max={np.max(heatmap)}")
        
        print("\n✅ Standalone test completed!")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("BlockageMonitor Test Suite")
    print("=" * 80)
    
    # 运行独立测试（更稳定）
    test_blockage_monitor_standalone()
    
    # 运行集成测试
    test_blockage_monitor_with_env()
    
    print("\n" + "=" * 80)
    print("All tests completed!")
    print("=" * 80)
