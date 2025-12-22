#!/usr/bin/env python
"""
经典JSSP问题定义
Classic JSSP (Job Shop Scheduling Problem) Benchmark Instances

这些问题不涉及AGV路径规划，纯粹测试调度算法的正确性。
"""

# FT06: Fisher and Thompson 6x6 problem
# 6 jobs, 6 machines
# Optimal makespan: 55
FT06 = {
    "name": "FT06",
    "n_jobs": 6,
    "n_machines": 6,
    "optimal_makespan": 55,
    "jobs": [
        # Job 0: [(machine, processing_time), ...]
        [(2, 1), (0, 3), (1, 6), (3, 7), (5, 3), (4, 6)],
        # Job 1
        [(1, 8), (2, 5), (4, 10), (5, 10), (0, 10), (3, 4)],
        # Job 2
        [(2, 5), (3, 4), (5, 8), (0, 9), (1, 1), (4, 7)],
        # Job 3
        [(1, 5), (0, 5), (2, 5), (3, 3), (4, 8), (5, 9)],
        # Job 4
        [(2, 9), (1, 3), (4, 5), (5, 4), (0, 3), (3, 1)],
        # Job 5
        [(1, 3), (3, 3), (5, 9), (0, 10), (4, 4), (2, 1)],
    ]
}

# LA01: Lawrence 10x5 problem
# 10 jobs, 5 machines
# Optimal makespan: 666
LA01 = {
    "name": "LA01",
    "n_jobs": 10,
    "n_machines": 5,
    "optimal_makespan": 666,
    "jobs": [
        [(0, 21), (1, 53), (2, 95), (3, 55), (4, 34)],
        [(0, 21), (2, 52), (4, 16), (3, 26), (1, 71)],
        [(1, 39), (3, 98), (0, 42), (4, 31), (2, 12)],
        [(1, 77), (0, 55), (4, 79), (2, 66), (3, 77)],
        [(0, 83), (3, 34), (2, 64), (1, 19), (4, 37)],
        [(1, 54), (2, 43), (4, 79), (0, 92), (3, 62)],
        [(3, 69), (4, 77), (1, 87), (2, 87), (0, 93)],
        [(2, 38), (0, 60), (1, 41), (3, 24), (4, 83)],
        [(3, 17), (1, 49), (4, 25), (0, 44), (2, 98)],
        [(4, 77), (3, 79), (2, 43), (1, 75), (0, 96)],
    ]
}

# LA02: Lawrence 10x5 problem (harder)
# 10 jobs, 5 machines
# Optimal makespan: 655
LA02 = {
    "name": "LA02",
    "n_jobs": 10,
    "n_machines": 5,
    "optimal_makespan": 655,
    "jobs": [
        [(0, 20), (3, 87), (1, 31), (4, 76), (2, 17)],
        [(4, 25), (2, 32), (0, 71), (1, 78), (3, 95)],
        [(1, 23), (0, 61), (4, 71), (3, 62), (2, 90)],
        [(3, 30), (1, 91), (0, 16), (2, 14), (4, 42)],
        [(1, 77), (3, 55), (4, 79), (2, 66), (0, 77)],
        [(0, 83), (3, 34), (2, 64), (1, 19), (4, 37)],
        [(1, 54), (2, 43), (4, 79), (0, 92), (3, 62)],
        [(2, 38), (0, 60), (1, 41), (3, 24), (4, 83)],
        [(3, 17), (1, 49), (4, 25), (0, 44), (2, 98)],
        [(4, 77), (3, 79), (2, 43), (1, 75), (0, 96)],
    ]
}

# 简单的3x3问题用于快速测试
SIMPLE_3x3 = {
    "name": "SIMPLE_3x3",
    "n_jobs": 3,
    "n_machines": 3,
    "optimal_makespan": None,  # 未知
    "jobs": [
        [(0, 3), (1, 2), (2, 2)],
        [(0, 2), (2, 1), (1, 4)],
        [(1, 4), (2, 3), (0, 1)],
    ]
}

# 所有测试问题
JSSP_BENCHMARKS = {
    "FT06": FT06,
    "LA01": LA01,
    "LA02": LA02,
    "SIMPLE_3x3": SIMPLE_3x3,
}


def get_benchmark(name: str):
    """获取指定的基准问题"""
    if name not in JSSP_BENCHMARKS:
        raise ValueError(f"Unknown benchmark: {name}. Available: {list(JSSP_BENCHMARKS.keys())}")
    return JSSP_BENCHMARKS[name]


def print_benchmark_info(benchmark: dict):
    """打印基准问题信息"""
    print(f"\n{'='*60}")
    print(f"问题: {benchmark['name']}")
    print(f"{'='*60}")
    print(f"Jobs: {benchmark['n_jobs']}")
    print(f"Machines: {benchmark['n_machines']}")
    if benchmark['optimal_makespan']:
        print(f"已知最优Makespan: {benchmark['optimal_makespan']}")
    else:
        print(f"已知最优Makespan: 未知")
    
    print(f"\n工序详情:")
    for job_id, operations in enumerate(benchmark['jobs']):
        ops_str = " -> ".join([f"M{m}({pt})" for m, pt in operations])
        print(f"  Job {job_id}: {ops_str}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    # 打印所有基准问题
    for name in JSSP_BENCHMARKS:
        benchmark = get_benchmark(name)
        print_benchmark_info(benchmark)
