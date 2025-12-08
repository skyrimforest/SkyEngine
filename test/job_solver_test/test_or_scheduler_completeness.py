#!/usr/bin/env python
"""
测试 ORScheduler 的输出完整性
验证 ORScheduler 和 priority_greedy 的 transfers 列表是否一致

Test: ORScheduler Output Completeness
Verify that ORScheduler and priority_greedy generate consistent transfer_requests
"""

import sys
from pathlib import Path

# Add parent directories to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from sky_executor.grid_factory.factory.Utils.structure import (
    Job, Operation, Machine, JobSolverResult
)
from sky_executor.grid_factory.factory.Component.JobSolver.utils.ORScheduler import OptimalORToolsSolver
from sky_executor.grid_factory.factory.Component.JobSolver.utils.op_priority_greedy import priority_greedy


def build_test_case_1():
    """构造测试用例 1：简单的多job调度问题"""
    jobs = []
    
    # Job 0: 2 operations
    ops_0 = [
        Operation(job_id=0, op_id=0, machine_options=[0, 1], proc_time=5),
        Operation(job_id=0, op_id=1, machine_options=[1, 2], proc_time=3),
    ]
    jobs.append(Job(job_id=0, ops=ops_0))
    
    # Job 1: 2 operations
    ops_1 = [
        Operation(job_id=1, op_id=0, machine_options=[1, 2], proc_time=4),
        Operation(job_id=1, op_id=1, machine_options=[2, 3], proc_time=2),
    ]
    jobs.append(Job(job_id=1, ops=ops_1))
    
    # Job 2: 2 operations
    ops_2 = [
        Operation(job_id=2, op_id=0, machine_options=[0, 2], proc_time=3),
        Operation(job_id=2, op_id=1, machine_options=[1, 3], proc_time=4),
    ]
    jobs.append(Job(job_id=2, ops=ops_2))
    
    # 4 machines
    machines = [
        Machine(id=0, location=(0, 0)),
        Machine(id=1, location=(1, 0)),
        Machine(id=2, location=(2, 0)),
        Machine(id=3, location=(3, 0)),
    ]
    
    return jobs, machines


def analyze_transfers(result_name, transfers, jobs):
    """分析 transfers 列表的完整性"""
    print(f"\n{'=' * 70}")
    print(f"Analysis: {result_name}")
    print(f"{'=' * 70}")
    
    # 统计每个 job 的操作数
    total_ops = sum(len(job.ops) for job in jobs)
    num_jobs = len(jobs)
    
    # 统计 transfers 中的操作数
    num_transfers = len(transfers)
    
    print(f"Total Operations: {total_ops}")
    print(f"Total Transfers: {num_transfers}")
    
    # 按 job_id 分组统计
    transfers_by_job = {}
    for t in transfers:
        job_id = t['job_id']
        if job_id not in transfers_by_job:
            transfers_by_job[job_id] = []
        transfers_by_job[job_id].append(t)
    
    print(f"\nTransfers by Job:")
    for job_id in sorted(transfers_by_job.keys()):
        job_transfers = transfers_by_job[job_id]
        job = jobs[job_id]
        print(f"  Job {job_id}: {len(job_transfers)} transfers (expected {len(job.ops)})")
        for t in sorted(job_transfers, key=lambda x: x['op_id']):
            print(f"    Op {t['op_id']}: {t['from_machine']} -> {t['to_machine']} (ready_time={t['ready_time']})")
    
    # 验证完整性
    print(f"\n✓ Completeness Check:")
    if num_transfers == total_ops:
        print(f"  ✓ PASS: All {total_ops} operations have transfer records")
        return True
    else:
        print(f"  ✗ FAIL: Expected {total_ops} transfers, got {num_transfers}")
        print(f"  Missing: {total_ops - num_transfers} transfers")
        return False


def compare_solvers(jobs, machines):
    """比较 ORScheduler 和 priority_greedy 的输出"""
    print("\n" + "=" * 70)
    print("COMPARISON: ORScheduler vs priority_greedy")
    print("=" * 70)
    
    # 运行 ORScheduler
    print("\n[1] Running ORScheduler...")
    try:
        or_solver = OptimalORToolsSolver(jobs, machines)
        or_result = or_solver.solve()
        print("✓ ORScheduler completed successfully")
        or_complete = analyze_transfers("ORScheduler", or_result.transfer_requests, jobs)
    except Exception as e:
        print(f"✗ ORScheduler failed: {e}")
        or_complete = False
        or_result = None
    
    # 运行 priority_greedy
    print("\n[2] Running priority_greedy...")
    try:
        greedy_result = priority_greedy(jobs, machines, priority_rule="SPT", 
                                       transfer_time_estimator=lambda a, b: 0.0)
        print("✓ priority_greedy completed successfully")
        greedy_complete = analyze_transfers("priority_greedy", greedy_result.transfer_requests, jobs)
    except Exception as e:
        print(f"✗ priority_greedy failed: {e}")
        greedy_complete = False
        greedy_result = None
    
    # 对比两者的一致性
    print("\n" + "=" * 70)
    print("CONSISTENCY CHECK")
    print("=" * 70)
    
    if or_result and greedy_result:
        or_transfers = sorted(or_result.transfer_requests, 
                            key=lambda x: (x['job_id'], x['op_id']))
        greedy_transfers = sorted(greedy_result.transfer_requests, 
                                key=lambda x: (x['job_id'], x['op_id']))
        
        # 检查操作数是否相同
        if len(or_transfers) == len(greedy_transfers):
            print(f"✓ Both solvers have {len(or_transfers)} transfers")
        else:
            print(f"✗ Different transfer counts: ORScheduler={len(or_transfers)}, "
                  f"greedy={len(greedy_transfers)}")
        
        # 检查 makespan
        or_makespan = or_result.stats.get('makespan', 0)
        greedy_makespan = greedy_result.stats.get('makespan', 0)
        print(f"\nMakespan comparison:")
        print(f"  ORScheduler: {or_makespan}")
        print(f"  priority_greedy: {greedy_makespan}")
        
        # 检查每个操作的分配
        print(f"\nDetailed Machine Assignment Comparison:")
        all_match = True
        for or_t, greedy_t in zip(or_transfers, greedy_transfers):
            if or_t['job_id'] == greedy_t['job_id'] and or_t['op_id'] == greedy_t['op_id']:
                or_to = or_t['to_machine']
                greedy_to = greedy_t['to_machine']
                match = "✓" if or_to == greedy_to else "✗"
                if or_to != greedy_to:
                    all_match = False
                    print(f"  {match} Job {or_t['job_id']}.Op{or_t['op_id']}: "
                          f"ORScheduler→{or_to}, greedy→{greedy_to}")
        
        if all_match:
            print(f"  ✓ All machine assignments match!")
    
    return or_complete and greedy_complete


if __name__ == '__main__':
    print("\n" + "=" * 70)
    print("TEST: ORScheduler Completeness & Consistency")
    print("=" * 70)
    
    jobs, machines = build_test_case_1()
    
    result = compare_solvers(jobs, machines)
    
    print("\n" + "=" * 70)
    if result:
        print("✓✓✓ ALL TESTS PASSED ✓✓✓")
    else:
        print("✗✗✗ SOME TESTS FAILED ✗✗✗")
    print("=" * 70 + "\n")
