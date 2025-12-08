#!/usr/bin/env python
"""
Assigner 策略测试脚本
验证所有 Assigner 的可用性和基本功能

@Author: SkyEngine Team
@Date: 2025/12/06
"""

import sys
sys.path.insert(0, r'd:\Project\finalPro\SkyEngine')

from sky_executor.grid_factory.factory.Component.Assigner.assigner_factory import AssignerFactory
from sky_executor.grid_factory.factory.Utils.structure import AGV, Machine, RoutingTask
from pathlib import Path

def test_assigners():
    """测试所有可用的 Assigner"""
    
    print("=" * 70)
    print("Assigner Strategies Test")
    print("=" * 70)
    
    # 列出所有可用的 Assigner
    available = AssignerFactory.available()
    print(f"\n✓ Available Assigners: {available}\n")
    
    # 创建测试数据
    agents = [
        AGV(id=0, pos=(5, 5), current_task=None, finished_tasks=[]),
        AGV(id=1, pos=(8, 8), current_task=None, finished_tasks=[]),
    ]
    
    machines = [
        Machine(id=0, location=(2, 2)),
        Machine(id=1, location=(10, 10)),
        Machine(id=2, location=(15, 15)),
    ]
    
    transfers = [
        RoutingTask(
            task_id=0, job_id=0, op_id=0,
            source=(0, 0), destination=(1, 0),
            candidate_machines=[1], ready_time=0
        ),
        RoutingTask(
            task_id=1, job_id=1, op_id=0,
            source=(1, 0), destination=(2, 0),
            candidate_machines=[2], ready_time=0
        ),
    ]
    
    obs = {
        "agents": agents,
        "machines": machines,
        "pending_transfers": transfers.copy()
    }
    
    # 测试每个 Assigner
    for assigner_name in available:
        print(f"Testing: {assigner_name.upper()}")
        print("-" * 70)
        
        try:
            assigner = AssignerFactory.create(assigner_name)
            result = assigner.plan(obs.copy())
            
            assignments = result.get("assignments", {})
            remaining = result.get("pending_transfers", [])
            
            print(f"  Assignments: {len(assignments)} AGVs assigned")
            for agv_id, task in assignments.items():
                if task:
                    print(f"    AGV {agv_id} -> Task {task.task_id} (source: {task.source}, dest: {task.destination})")
                else:
                    print(f"    AGV {agv_id} -> None")
            
            print(f"  Remaining tasks: {len(remaining)}")
            print(f"  ✓ {assigner_name} works correctly\n")
            
        except Exception as e:
            print(f"  ✗ {assigner_name} failed: {e}\n")
    
    print("=" * 70)
    print("Test Complete")
    print("=" * 70)

if __name__ == "__main__":
    test_assigners()
