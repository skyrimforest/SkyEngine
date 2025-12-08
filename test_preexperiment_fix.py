#!/usr/bin/env python
"""
快速测试脚本，验证 run_preexperiment.py 的修复是否有效
"""

import sys
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

def test_format_normalization():
    """测试数据格式转换"""
    from experiment.pre_experiment.run_preexperiment import normalize_job_solver_output
    
    print("\n" + "="*70)
    print("测试 1: 数据格式转换 (Format Normalization)")
    print("="*70)
    
    # 模拟 best solver 的输出
    best_output = {
        "transfer_requests": [
            {'job_id': 0, 'op_id': 1, 'from': 1, 'to': 2, 'time': 6},
            {'job_id': 3, 'op_id': 1, 'from': 1, 'to': 2, 'time': 15},
        ]
    }
    
    # 模拟 greedy solver 的输出
    greedy_output = {
        "transfer_requests": [
            {'job_id': 0, 'op_id': 0, 'from_machine': 2, 'to_machine': 2, 'ready_time': 0.0},
            {'job_id': 2, 'op_id': 0, 'from_machine': 0, 'to_machine': 0, 'ready_time': 0.0},
        ]
    }
    
    print("\n1. 测试 best solver 格式转换:")
    try:
        result = normalize_job_solver_output(best_output, {})
        print("   ✓ 转换成功")
        print(f"   结果: {result['transfer_requests'][0]}")
    except Exception as e:
        print(f"   ✗ 转换失败: {e}")
        return False
    
    print("\n2. 测试 greedy solver 格式转换:")
    try:
        result = normalize_job_solver_output(greedy_output, {})
        print("   ✓ 转换成功")
        print(f"   结果: {result['transfer_requests'][0]}")
    except Exception as e:
        print(f"   ✗ 转换失败: {e}")
        return False
    
    return True 


def test_imports():
    """测试必要的导入"""
    print("\n" + "="*70)
    print("测试 2: 导入验证 (Import Verification)")
    print("="*70)
    
    try:
        print("\n正在导入 GridFactoryEnv...")
        from sky_executor.grid_factory.factory.grid_factory_env import GridFactoryEnv
        print("   ✓ GridFactoryEnv 导入成功")
        
        print("正在导入 Coordinator...")
        from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator
        print("   ✓ Coordinator 导入成功")
        
        print("正在导入 JobSolverFactory...")
        from sky_executor.grid_factory.factory.Component.JobSolver.job_solver_factory import JobSolverFactory
        print("   ✓ JobSolverFactory 导入成功")
        
        print("正在导入 RouteSolverFactory...")
        from sky_executor.grid_factory.factory.Component.RouteSolver.route_solver_factory import RouteSolverFactory
        print("   ✓ RouteSolverFactory 导入成功")
        
        return True
    except Exception as e:
        print(f"   ✗ 导入失败: {e}")
        return False


def main():
    print("\n" + "="*70)
    print("RUN_PREEXPERIMENT 修复验证")
    print("="*70)
    
    # 测试导入
    if not test_imports():
        print("\n[Error] 导入失败，无法继续")
        return False
    
    # 测试格式转换
    if not test_format_normalization():
        print("\n[Error] 格式转换失败")
        return False
    
    print("\n" + "="*70)
    print("✓ 所有测试通过!")
    print("="*70)
    print("\n现在可以运行 run_preexperiment.py")
    
    return True


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
