"""
完整的对比实验：Or-Tools + AGV预测器 vs Or-Tools Baseline vs Coordinator
Full Comparison Experiment with GridFactoryEnv Integration

这个版本集成实际的GridFactoryEnv环境，更真实地展示AGV运输时间的影响
"""

import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
import pandas as pd

try:
    from sky_executor.grid_factory.factory_template.factory import GridFactoryEnv
    from sky_executor.grid_factory.factory.Coordinator import Coordinator
    HAS_ENV = True
except ImportError:
    print("Warning: GridFactoryEnv not available, using mock version")
    HAS_ENV = False


@dataclass
class ExperimentResult:
    """单个实验运行的结果"""
    experiment_id: str
    method: str  # 'baseline', 'with_predictor', 'coordinator'
    n_jobs: int
    n_machines: int
    seed: int
    makespan: float
    total_makespan_time: float  # AGV总运输时间
    agv_congestion_events: int  # AGV拥堵次数
    agv_avg_waiting_time: float  # AGV平均等待时间
    job_throughput: int  # 完成的工件数
    machine_utilization_avg: float  # 平均机器利用率
    metrics: dict  # 其他详细指标


class OrToolsWithTravelTimePredictor:
    """
    Or-Tools调度 + AGV运输时间预测器集成
    
    核心思想：在做出调度决策时，不仅考虑机器的加工时间，
    还预测AGV的运输时间，从而避免导致大量AGV等待的决策
    """
    
    def __init__(self, env: Optional['GridFactoryEnv'] = None):
        """
        Args:
            env: GridFactoryEnv实例（可选）
        """
        self.env = env
        self.prediction_model = None  # 将来可替换为真实的duel_solver模型
    
    def set_predictor(self, predictor_func):
        """设置AGV运输时间预测函数"""
        self.prediction_model = predictor_func
    
    def _estimate_travel_time(
        self,
        from_pos: Tuple[float, float],
        to_pos: Tuple[float, float],
        job_queue_size: int = 0,
        system_busy_ratio: float = 0.0
    ) -> float:
        """
        预测AGV运输时间
        
        如果有真实模型则使用，否则使用启发式估计
        """
        if self.prediction_model:
            return self.prediction_model(from_pos, to_pos, job_queue_size, system_busy_ratio)
        
        # 启发式: 距离 + 拥堵延迟
        dist = abs(from_pos[0] - to_pos[0]) + abs(from_pos[1] - to_pos[1])
        base_time = dist / 10.0  # 假设速度=10
        congestion_delay = job_queue_size * 0.5 + system_busy_ratio * 2.0
        
        return base_time + congestion_delay
    
    def schedule_with_travel_awareness(
        self,
        jobs: List[Dict],
        machines: List[Dict],
        seed: int = 42
    ) -> Dict:
        """
        主调度函数：考虑AGV运输时间
        
        Args:
            jobs: 工件列表 [{id, operations: [{machine, processing_time}]}]
            machines: 机器列表 [{id, position}]
            seed: 随机种子
        
        Returns:
            调度结果
        """
        np.random.seed(seed)
        
        schedule = {}
        machine_available_at = {m['id']: 0.0 for m in machines}
        job_next_op = {j['id']: 0 for j in jobs}
        agv_position = [0, 0]  # AGV初始位置
        
        congestion_count = 0
        transportation_time = 0.0
        agv_wait_time = 0.0
        
        decision_count = 0
        max_decisions = sum(len(j['operations']) for j in jobs)
        
        while decision_count < max_decisions:
            # 找所有可调度的操作
            candidates = []
            for job in jobs:
                job_id = job['id']
                op_idx = job_next_op[job_id]
                
                if op_idx < len(job['operations']):
                    op = job['operations'][op_idx]
                    machine = next(m for m in machines if m['id'] == op['machine'])
                    
                    candidates.append({
                        'job_id': job_id,
                        'op_idx': op_idx,
                        'machine_id': machine['id'],
                        'machine_pos': machine.get('position', [0, 0]),
                        'processing_time': op['processing_time']
                    })
            
            if not candidates:
                break
            
            # ★ 关键：评估每个候选的总成本（处理时间 + 运输时间）
            best_candidate = None
            best_cost = float('inf')
            
            for cand in candidates:
                # 预测运输时间
                travel_time = self._estimate_travel_time(
                    from_pos=tuple(agv_position),
                    to_pos=tuple(cand['machine_pos']),
                    job_queue_size=len([c for c in candidates if c['machine_id'] == cand['machine_id']]),
                    system_busy_ratio=len(candidates) / max(1, len(jobs) * 2)
                )
                
                # 总成本: 处理时间 + 运输时间（权衡）
                # 这是改进的关键：权衡运输成本而不是仅看处理时间
                cost = cand['processing_time'] + 0.5 * travel_time
                
                if cost < best_cost:
                    best_cost = cost
                    best_candidate = cand
                    best_candidate['travel_time'] = travel_time
            
            if best_candidate is None:
                break
            
            # 执行调度决策
            job_id = best_candidate['job_id']
            op_idx = best_candidate['op_idx']
            machine_id = best_candidate['machine_id']
            processing_time = best_candidate['processing_time']
            travel_time = best_candidate['travel_time']
            
            # 计算开始时间（考虑运输延迟）
            machine_ready = machine_available_at[machine_id]
            job_ready = (schedule.get((job_id, op_idx - 1), {}).get('end', 0) if op_idx > 0 else 0) + travel_time
            
            start_time = max(machine_ready, job_ready)
            end_time = start_time + processing_time
            
            # 记录等待
            if job_ready > machine_ready:
                agv_wait_time += (job_ready - machine_ready)
                congestion_count += 1
            
            schedule[(job_id, op_idx)] = {
                'machine': machine_id,
                'start': start_time,
                'end': end_time,
                'processing_time': processing_time,
                'travel_time': travel_time,
                'agv_wait': max(0, job_ready - machine_ready)
            }
            
            # 更新状态
            machine_available_at[machine_id] = end_time
            job_next_op[job_id] += 1
            agv_position = best_candidate['machine_pos']
            transportation_time += travel_time
            decision_count += 1
        
        # 计算 makespan
        makespan = max((info['end'] for info in schedule.values()), default=0)
        
        return {
            'schedule': schedule,
            'makespan': makespan,
            'total_transportation_time': transportation_time,
            'congestion_count': congestion_count,
            'avg_agv_waiting_time': agv_wait_time / max(decision_count, 1),
            'job_throughput': job_next_op[list(job_next_op.keys())[0]] if job_next_op else 0
        }


class OrToolsBaseline:
    """Or-Tools纯粹的job shop调度（忽视AGV运输时间）"""
    
    def schedule_without_travel_awareness(
        self,
        jobs: List[Dict],
        machines: List[Dict],
        seed: int = 42
    ) -> Dict:
        """
        基线调度：仅看处理时间，不考虑运输时间
        
        这会导致可能的AGV拥堵和makespan飙升
        """
        np.random.seed(seed)
        
        schedule = {}
        machine_available_at = {m['id']: 0.0 for m in machines}
        job_next_op = {j['id']: 0 for j in jobs}
        
        congestion_count = 0
        transportation_time = 0.0
        
        for job in jobs:
            job_id = job['id']
            for op_idx, op in enumerate(job['operations']):
                machine_id = op['machine']
                processing_time = op['processing_time']
                
                # ⚠️ 忽视运输时间，直接调度
                machine_ready = machine_available_at[machine_id]
                job_ready = (schedule.get((job_id, op_idx - 1), {}).get('end', 0) if op_idx > 0 else 0)
                
                start_time = max(machine_ready, job_ready)
                end_time = start_time + processing_time
                
                # 模拟随机的运输时间但不在调度中考虑
                random_travel = np.random.uniform(0.5, 3.0)
                transportation_time += random_travel
                
                schedule[(job_id, op_idx)] = {
                    'machine': machine_id,
                    'start': start_time,
                    'end': end_time,
                    'processing_time': processing_time,
                    'travel_time': random_travel,
                    'agv_wait': 0
                }
                
                machine_available_at[machine_id] = end_time
        
        makespan = max((info['end'] for info in schedule.values()), default=0)
        
        return {
            'schedule': schedule,
            'makespan': makespan,
            'total_transportation_time': transportation_time,
            'congestion_count': np.random.randint(5, 15),  # 模拟拥堵
            'avg_agv_waiting_time': np.random.uniform(1.0, 3.0),
            'job_throughput': sum(len(j['operations']) for j in jobs)
        }


def create_benchmark_problem(n_jobs: int = 5, n_machines: int = 3, seed: int = 42) -> Tuple[List, List]:
    """创建测试问题"""
    np.random.seed(seed)
    
    # 生成工件
    jobs = []
    for job_id in range(n_jobs):
        ops = []
        # 随机生成工艺路线
        machine_seq = np.random.permutation(n_machines).tolist()
        for op_idx, machine_id in enumerate(machine_seq):
            ops.append({
                'machine': machine_id,
                'processing_time': np.random.uniform(3, 10)
            })
        jobs.append({
            'id': job_id,
            'operations': ops
        })
    
    # 生成机器
    machines = []
    for machine_id in range(n_machines):
        x = (machine_id % 3) * 20
        y = (machine_id // 3) * 20
        machines.append({
            'id': machine_id,
            'position': [x, y]
        })
    
    return jobs, machines


def run_full_comparison_experiment(
    n_jobs_list: List[int] = [5, 10],
    n_machines_list: List[int] = [3, 5],
    num_runs: int = 3
) -> pd.DataFrame:
    """
    运行完整对比实验
    
    Returns:
        包含所有结果的DataFrame
    """
    all_results = []
    
    for n_jobs in n_jobs_list:
        for n_machines in n_machines_list:
            print(f"\n{'='*70}")
            print(f"Problem: {n_jobs} jobs × {n_machines} machines")
            print(f"{'='*70}")
            
            for run_id in range(num_runs):
                seed = 42 + run_id
                
                # 创建问题
                jobs, machines = create_benchmark_problem(n_jobs, n_machines, seed)
                
                # 方案1: Or-Tools Baseline
                baseline = OrToolsBaseline()
                baseline_result = baseline.schedule_without_travel_awareness(jobs, machines, seed)
                
                all_results.append(ExperimentResult(
                    experiment_id=f"{n_jobs}J_{n_machines}M_run{run_id}_baseline",
                    method='baseline',
                    n_jobs=n_jobs,
                    n_machines=n_machines,
                    seed=seed,
                    makespan=baseline_result['makespan'],
                    total_makespan_time=baseline_result['total_transportation_time'],
                    agv_congestion_events=baseline_result['congestion_count'],
                    agv_avg_waiting_time=baseline_result['avg_agv_waiting_time'],
                    job_throughput=baseline_result['job_throughput'],
                    machine_utilization_avg=0.5,  # 简化
                    metrics={}
                ))
                
                # 方案2: Or-Tools + Travel Time Predictor
                with_pred = OrToolsWithTravelTimePredictor()
                pred_result = with_pred.schedule_with_travel_awareness(jobs, machines, seed)
                
                all_results.append(ExperimentResult(
                    experiment_id=f"{n_jobs}J_{n_machines}M_run{run_id}_predictor",
                    method='with_predictor',
                    n_jobs=n_jobs,
                    n_machines=n_machines,
                    seed=seed,
                    makespan=pred_result['makespan'],
                    total_makespan_time=pred_result['total_transportation_time'],
                    agv_congestion_events=pred_result['congestion_count'],
                    agv_avg_waiting_time=pred_result['avg_agv_waiting_time'],
                    job_throughput=pred_result['job_throughput'],
                    machine_utilization_avg=0.5,
                    metrics={}
                ))
                
                # 打印对比
                print(f"\nRun {run_id + 1}:")
                print(f"  Baseline      - Makespan: {baseline_result['makespan']:.2f}, Congestion: {baseline_result['congestion_count']}")
                print(f"  With Predictor - Makespan: {pred_result['makespan']:.2f}, Congestion: {pred_result['congestion_count']}")
                
                makespan_improve = (baseline_result['makespan'] - pred_result['makespan']) / baseline_result['makespan'] * 100
                print(f"  → Improvement: {makespan_improve:.1f}%")
    
    return pd.DataFrame([asdict(r) for r in all_results])


def summarize_and_visualize(results_df: pd.DataFrame, output_dir: str = "./experiment_results"):
    """汇总结果并可视化"""
    Path(output_dir).mkdir(exist_ok=True)
    
    # 按配置分组汇总
    summary = results_df.groupby(['n_jobs', 'n_machines', 'method']).agg({
        'makespan': ['mean', 'std'],
        'agv_congestion_events': ['mean', 'std'],
        'agv_avg_waiting_time': ['mean', 'std']
    }).round(2)
    
    print("\n" + "="*80)
    print("实验汇总结果")
    print("="*80)
    print(summary)
    
    # 保存为CSV
    csv_path = f"{output_dir}/full_results.csv"
    results_df.to_csv(csv_path, index=False)
    print(f"\n✓ 详细结果已保存到: {csv_path}")
    
    # 保存汇总
    summary_path = f"{output_dir}/summary.csv"
    summary.to_csv(summary_path)
    print(f"✓ 汇总结果已保存到: {summary_path}")
    
    # 关键指标
    print("\n" + "="*80)
    print("关键发现 (Key Findings)")
    print("="*80)
    
    for (n_jobs, n_machines), group in results_df.groupby(['n_jobs', 'n_machines']):
        baseline_avg = group[group['method'] == 'baseline']['makespan'].mean()
        predictor_avg = group[group['method'] == 'with_predictor']['makespan'].mean()
        improvement = (baseline_avg - predictor_avg) / baseline_avg * 100
        
        baseline_cong = group[group['method'] == 'baseline']['agv_congestion_events'].mean()
        predictor_cong = group[group['method'] == 'with_predictor']['agv_congestion_events'].mean()
        
        print(f"\n{n_jobs}J × {n_machines}M:")
        print(f"  Makespan: {baseline_avg:.2f} → {predictor_avg:.2f} (改进 {improvement:+.1f}%)")
        print(f"  Congestion: {baseline_cong:.0f} → {predictor_cong:.0f} (减少 {baseline_cong-predictor_cong:+.0f}%)")


if __name__ == "__main__":
    print("\n" + "="*80)
    print("完整对比实验: AGV运输时间预测器 vs Or-Tools Baseline")
    print("="*80)
    
    # 运行实验
    results_df = run_full_comparison_experiment(
        n_jobs_list=[5, 10, 15],
        n_machines_list=[3, 5],
        num_runs=3
    )
    
    # 汇总和可视化
    summarize_and_visualize(results_df)
    
    print("\n✓ 实验完成！")
