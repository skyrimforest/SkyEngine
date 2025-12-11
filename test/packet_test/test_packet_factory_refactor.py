"""
@Project ：SkyEngine
@File    ：test_packet_factory_refactor.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/12/10

测试重构后的PacketFactory环境
验证基本功能和与grid_factory的兼容性
"""

import sys
sys.path.insert(0, "d:/Project/finalPro/SkyEngine")

import time
from pathlib import Path

def test_1_basic_initialization():
    """测试1：基本初始化"""
    print("\n" + "="*70)
    print("TEST 1: Basic Initialization")
    print("="*70)
    
    from sky_executor.packet_factory.factory import PacketFactoryEnv
    
    try:
        env = PacketFactoryEnv()
        obs, info = env.reset(seed=42)
        
        print("✅ Environment created successfully")
        print(f"   - Nodes: {len(env.graph.nodes)}")
        print(f"   - Edges: {len(env.graph.edges)}")
        print(f"   - Machines: {len(env.machines)}")
        print(f"   - AGVs: {len(env.agvs)}")
        print(f"   - Jobs: {len(env.jobs)}")
        
        # 验证结构
        assert env.graph is not None, "Graph should be initialized"
        assert len(env.machines) > 0, "Should have machines"
        assert len(env.agvs) > 0, "Should have AGVs"
        assert len(env.jobs) > 0, "Should have jobs"
        
        print("✅ All assertions passed")
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_2_custom_config():
    """测试2：自定义配置"""
    print("\n" + "="*70)
    print("TEST 2: Custom Configuration")
    print("="*70)
    
    from sky_executor.packet_factory.factory import (
        PacketFactoryEnv,
        GraphConfig,
        MachineConfig,
        JobConfig,
        AGVConfig,
    )
    
    try:
        graph_config = GraphConfig(num_nodes=16, layout="grid", seed=123)
        machine_config = MachineConfig(num_machines=4, seed=123)
        job_config = JobConfig(num_jobs=5, seed=123)
        agv_config = AGVConfig(num_agvs=2, seed=123)
        
        env = PacketFactoryEnv(
            graph_config=graph_config,
            machine_config=machine_config,
            job_config=job_config,
            agv_config=agv_config
        )
        
        obs, info = env.reset()
        
        assert len(env.machines) == 4, f"Expected 4 machines, got {len(env.machines)}"
        assert len(env.agvs) == 2, f"Expected 2 AGVs, got {len(env.agvs)}"
        assert len(env.jobs) == 5, f"Expected 5 jobs, got {len(env.jobs)}"
        
        print(f"✅ Custom config applied correctly")
        print(f"   - {len(env.machines)} machines")
        print(f"   - {len(env.agvs)} AGVs")
        print(f"   - {len(env.jobs)} jobs")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_3_coordinator_integration():
    """测试3：Coordinator集成"""
    print("\n" + "="*70)
    print("TEST 3: Coordinator Integration")
    print("="*70)
    
    from sky_executor.packet_factory.factory import PacketFactoryEnv
    from sky_executor.packet_factory.factory.Component.packet_coordinator import PacketCoordinator
    
    try:
        env = PacketFactoryEnv()
        obs, info = env.reset(seed=42)
        
        coordinator = PacketCoordinator()
        
        # 测试几步
        for step in range(10):
            actions = coordinator.decide(obs)
            
            # 验证动作结构
            assert isinstance(actions, dict), "Actions should be a dict"
            assert "job_actions" in actions, "Should have job_actions"
            assert "agent_actions" in actions, "Should have agent_actions"
            assert "assign_actions" in actions, "Should have assign_actions"
            
            obs, rewards, terminated, truncated, info = env.step(actions)
            
            if terminated or truncated:
                break
        
        print(f"✅ Coordinator integration successful")
        print(f"   - Ran {step + 1} steps")
        print(f"   - Timeline: {env.env_timeline:.1f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_4_route_solvers():
    """测试4：不同的RouteSolver"""
    print("\n" + "="*70)
    print("TEST 4: Different Route Solvers")
    print("="*70)
    
    from sky_executor.packet_factory.factory import PacketFactoryEnv
    from sky_executor.packet_factory.factory.Component.packet_coordinator import PacketCoordinator
    
    try:
        env = PacketFactoryEnv()
        
        # 测试Dijkstra
        print("\nTesting Dijkstra solver...")
        obs, info = env.reset(seed=42)
        coordinator_dijkstra = PacketCoordinator(route_solver="graph_dijkstra")
        
        for _ in range(5):
            actions = coordinator_dijkstra.decide(obs)
            obs, _, terminated, truncated, _ = env.step(actions)
            if terminated or truncated:
                break
        
        print("✅ Dijkstra solver works")
        
        # 测试A*
        print("\nTesting A* solver...")
        obs, info = env.reset(seed=42)
        coordinator_astar = PacketCoordinator(route_solver="graph_astar")
        
        for _ in range(5):
            actions = coordinator_astar.decide(obs)
            obs, _, terminated, truncated, _ = env.step(actions)
            if terminated or truncated:
                break
        
        print("✅ A* solver works")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_5_metrics_monitoring():
    """测试5：Metrics监控"""
    print("\n" + "="*70)
    print("TEST 5: Metrics Monitoring")
    print("="*70)
    
    from sky_executor.packet_factory.factory import PacketFactoryEnv
    from sky_executor.packet_factory.factory.Component.packet_coordinator import PacketCoordinator
    from sky_executor.grid_factory.factory.Metrics.MetricsMonitorFactory import MetricsMonitorFactory
    
    try:
        env = PacketFactoryEnv()
        
        # 包装监控器
        time_monitor = MetricsMonitorFactory.create("packet_time", env)
        agv_monitor = MetricsMonitorFactory.create("packet_agv", env)
        machine_monitor = MetricsMonitorFactory.create("packet_machine", env)
        
        env = time_monitor
        env = agv_monitor  
        env = machine_monitor
        
        obs, info = env.reset(seed=42)
        coordinator = PacketCoordinator()
        
        # 运行几步
        for _ in range(20):
            actions = coordinator.decide(obs)
            obs, _, terminated, truncated, _ = env.step(actions)
            if terminated or truncated:
                break
        
        # 获取指标
        time_metrics = time_monitor.get_metrics()
        agv_metrics = agv_monitor.get_metrics()
        machine_metrics = machine_monitor.get_metrics()
        
        print(f"✅ Metrics collected successfully")
        print(f"\nTime Metrics:")
        print(f"   - Makespan: {time_metrics['makespan']:.1f}")
        print(f"   - Completed jobs: {time_metrics['num_completed_jobs']}")
        
        print(f"\nAGV Metrics:")
        print(f"   - Total distance: {agv_metrics['total_distance']:.1f}")
        print(f"   - Completed tasks: {agv_metrics['total_completed_tasks']}")
        
        print(f"\nMachine Metrics:")
        print(f"   - Total processed ops: {machine_metrics['total_processed_ops']}")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_6_full_simulation():
    """测试6：完整仿真"""
    print("\n" + "="*70)
    print("TEST 6: Full Simulation")
    print("="*70)
    
    from sky_executor.packet_factory.factory import PacketFactoryEnv
    from sky_executor.packet_factory.factory.Component.packet_coordinator import PacketCoordinator
    
    try:
        env = PacketFactoryEnv()
        obs, info = env.reset(seed=42)
        
        coordinator = PacketCoordinator()
        
        start_time = time.time()
        max_steps = 200
        
        for step in range(max_steps):
            actions = coordinator.decide(obs)
            obs, rewards, terminated, truncated, info = env.step(actions)
            
            if terminated:
                print(f"✅ Simulation completed at step {step}")
                break
            
            if truncated:
                print(f"⚠️  Simulation truncated at step {step}")
                break
        
        end_time = time.time()
        duration = end_time - start_time
        
        print(f"\nSimulation Results:")
        print(f"   - Steps: {step + 1}")
        print(f"   - Duration: {duration:.2f}s")
        print(f"   - Steps/sec: {(step + 1) / duration:.1f}")
        print(f"   - Timeline: {env.env_timeline:.1f}")
        print(f"   - Completed jobs: {info['completed_jobs']}/{len(env.jobs)}")
        
        # 统计
        completed_jobs = [j for j in env.jobs if j.is_completed]
        if completed_jobs:
            avg_completion = sum(j.completion_time for j in completed_jobs) / len(completed_jobs)
            print(f"   - Avg job completion time: {avg_completion:.1f}")
        
        total_distance = sum(agv.total_distance for agv in env.agvs)
        print(f"   - Total AGV distance: {total_distance:.1f}")
        
        avg_utilization = sum(m.total_work_time for m in env.machines) / (len(env.machines) * env.env_timeline) if env.env_timeline > 0 else 0
        print(f"   - Avg machine utilization: {avg_utilization*100:.1f}%")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_7_graph_layouts():
    """测试7：不同的图布局"""
    print("\n" + "="*70)
    print("TEST 7: Different Graph Layouts")
    print("="*70)
    
    from sky_executor.packet_factory.factory import PacketFactoryEnv, GraphConfig
    
    try:
        # Grid布局
        print("\nTesting grid layout...")
        config_grid = GraphConfig(num_nodes=16, layout="grid")
        env_grid = PacketFactoryEnv(graph_config=config_grid)
        obs, _ = env_grid.reset()
        print(f"✅ Grid: {len(env_grid.graph.nodes)} nodes, {len(env_grid.graph.edges)} edges")
        
        # Random布局
        print("\nTesting random layout...")
        config_random = GraphConfig(num_nodes=20, num_edges=30, layout="random")
        env_random = PacketFactoryEnv(graph_config=config_random)
        obs, _ = env_random.reset()
        print(f"✅ Random: {len(env_random.graph.nodes)} nodes, {len(env_random.graph.edges)} edges")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_all_tests():
    """运行所有测试"""
    print("\n" + "="*70)
    print("PACKET FACTORY REFACTOR - TEST SUITE")
    print("="*70)
    
    tests = [
        ("Basic Initialization", test_1_basic_initialization),
        ("Custom Configuration", test_2_custom_config),
        ("Coordinator Integration", test_3_coordinator_integration),
        ("Route Solvers", test_4_route_solvers),
        ("Metrics Monitoring", test_5_metrics_monitoring),
        ("Full Simulation", test_6_full_simulation),
        ("Graph Layouts", test_7_graph_layouts),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"❌ {test_name} crashed: {e}")
            results.append((test_name, False))
        
        time.sleep(0.5)  # 短暂延迟
    
    # 总结
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    
    for test_name, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status} - {test_name}")
    
    passed = sum(1 for _, s in results if s)
    total = len(results)
    
    print(f"\nTotal: {passed}/{total} tests passed ({passed/total*100:.0f}%)")
    
    if passed == total:
        print("\n🎉 All tests passed!")
    else:
        print(f"\n⚠️  {total - passed} test(s) failed")


if __name__ == "__main__":
    run_all_tests()
