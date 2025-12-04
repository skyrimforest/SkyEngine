"""
预实验: AGV运输时间预测器对or-tools调度的改进效果验证
Pre-Experiment: Validate AGV Travel Time Predictor Improvement over Or-Tools

核心假设 (Hypothesis):
1. Or-Tools baseline: 忽视AGV运输时间，仅按机器加工时间优化 → 可能造成AGV堵车和makespan飙升
2. Or-Tools + Travel Time: 考虑AGV预测的运输时间进行调度 → 减少堵车，降低makespan
3. Coordinator baseline: 启发式动态调度 → 作为参考

目标 (Goal):
展示: makespan(baseline) > makespan(或-Tools+predictor) 或 相当
验证: 考虑travel_time确实能改进调度质量
"""

import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime
import matplotlib.pyplot as plt


@dataclass
class ScheduleMetrics:
    """调度指标"""
    makespan: float  # 完成时间
    avg_agv_waiting_time: float  # AGV平均等待时间
    total_transportation_time: float  # 总运输时间
    agv_utilization: float  # AGV利用率
    machine_utilization: Dict[int, float]  # 各机器利用率
    congestion_count: int  # 拥堵次数
    num_decisions: int  # 调度决策数
    

class OrToolsBaseline:
    """Or-Tools纯粹的job shop调度（忽视AGV运输时间）"""
    
    def __init__(self, n_jobs: int, n_machines: int, seed: int = 42):
        """
        Args:
            n_jobs: 工件数
            n_machines: 机器数
            seed: 随机种子
        """
        self.n_jobs = n_jobs
        self.n_machines = n_machines
        self.seed = seed
        np.random.seed(seed)
        
        # 生成随机的加工时间矩阵 (jobs x machines)
        self.processing_times = np.random.randint(5, 20, size=(n_jobs, n_machines))
        
        # 生成随机的工艺路线 (每个job的机器序列)
        self.routing = self._generate_routing()
    
    def _generate_routing(self) -> List[List[int]]:
        """生成每个工件的工艺路线"""
        routing = []
        for _ in range(self.n_jobs):
            # 随机选择n_machines的排列作为加工顺序
            route = np.random.permutation(self.n_machines).tolist()
            routing.append(route)
        return routing
    
    def schedule_without_travel_time(self) -> Tuple[Dict, ScheduleMetrics]:
        """
        Or-Tools风格的调度：仅考虑加工时间，忽视AGV运输时间
        
        贪心算法: 每个工序分配给最早可用的机器
        
        Returns:
            (schedule, metrics)
        """
        schedule = {}  # {(job, op): (machine, start_time, end_time)}
        machine_available_at = [0.0] * self.n_machines  # 每台机器的可用时间
        job_available_at = [0.0] * self.n_jobs  # 每个工件的可用时间
        
        agv_waiting_time = 0.0
        transportation_time = 0.0
        congestion_count = 0
        
        # 按job和operation顺序调度
        for job_id in range(self.n_jobs):
            for op_idx, op_seq in enumerate(self.routing[job_id]):
                machine_id = op_seq
                processing_time = self.processing_times[job_id][machine_id]
                
                # 决定开始时间：机器可用时间 + 工件完成前一工序的时间
                start_time = max(machine_available_at[machine_id], job_available_at[job_id])
                
                # ⚠️ 关键：这里直接赋值start_time，不考虑AGV运输时间！
                # 现实中可能有等待时间，但or-tools不予考虑
                
                end_time = start_time + processing_time
                
                schedule[(job_id, op_idx)] = {
                    'machine': machine_id,
                    'start': start_time,
                    'end': end_time,
                    'processing_time': processing_time,
                    'agv_wait': 0  # 不考虑AGV延迟
                }
                
                # 更新可用时间
                machine_available_at[machine_id] = end_time
                job_available_at[job_id] = end_time
        
        # 计算指标
        makespan = max(job_available_at)
        
        metrics = self._compute_metrics(schedule, agv_waiting_time, transportation_time, congestion_count)
        
        return schedule, metrics
    
    def schedule_with_travel_time_estimation(self, travel_time_predictor=None) -> Tuple[Dict, ScheduleMetrics]:
        """
        改进的Or-Tools调度：考虑AGV运输时间进行决策
        
        使用travel_time_predictor预测运输时间，在调度时加入考量
        
        Args:
            travel_time_predictor: 函数(from_pos, to_pos) -> estimated_time
        
        Returns:
            (schedule, metrics)
        """
        if travel_time_predictor is None:
            # 简单的启发式: 运输时间 = 曼哈顿距离 / 平均速度
            travel_time_predictor = self._default_travel_estimator
        
        schedule = {}
        machine_available_at = [0.0] * self.n_machines
        job_available_at = [0.0] * self.n_jobs
        machine_positions = [[(i % 4) * 10, (i // 4) * 10] for i in range(self.n_machines)]  # 模拟机器位置
        
        agv_waiting_time = 0.0
        transportation_time = 0.0
        congestion_count = 0
        
        for job_id in range(self.n_jobs):
            current_pos = [0, 0]  # AGV当前位置（出发点）
            
            for op_idx, op_seq in enumerate(self.routing[job_id]):
                machine_id = op_seq
                processing_time = self.processing_times[job_id][machine_id]
                target_pos = machine_positions[machine_id]
                
                # ★ 关键改进：预测运输时间
                predicted_travel_time = travel_time_predictor(
                    from_pos=current_pos,
                    to_pos=target_pos,
                    job_queue_size=self._estimate_queue_size(machine_id, schedule)
                )
                
                # 决定开始时间：需要考虑AGV的运输延迟
                # 机器可用 + AGV运输时间 + 工件前序完成
                earliest_machine_start = machine_available_at[machine_id]
                earliest_job_start = job_available_at[job_id] + predicted_travel_time
                
                start_time = max(earliest_machine_start, earliest_job_start)
                
                # 如果AGV运输导致等待，记录等待时间
                if earliest_job_start > earliest_machine_start:
                    agv_waiting_time += (earliest_job_start - earliest_machine_start)
                    congestion_count += 1
                
                end_time = start_time + processing_time
                
                schedule[(job_id, op_idx)] = {
                    'machine': machine_id,
                    'start': start_time,
                    'end': end_time,
                    'processing_time': processing_time,
                    'travel_time': predicted_travel_time,
                    'agv_wait': max(0, earliest_job_start - earliest_machine_start)
                }
                
                transportation_time += predicted_travel_time
                
                # 更新状态
                machine_available_at[machine_id] = end_time
                job_available_at[job_id] = end_time
                current_pos = target_pos
        
        makespan = max(job_available_at)
        
        metrics = self._compute_metrics(schedule, agv_waiting_time, transportation_time, congestion_count)
        
        return schedule, metrics
    
    def _default_travel_estimator(self, from_pos, to_pos, job_queue_size: int = 0) -> float:
        """
        简单的启发式运输时间估计器
        
        距离 / 速度 + 队列等待
        """
        distance = abs(from_pos[0] - to_pos[0]) + abs(from_pos[1] - to_pos[1])
        base_time = distance / 10.0  # 假设AGV速度=10
        
        # 考虑队列延迟：队列越长等待越久
        queue_delay = job_queue_size * 0.5
        
        return base_time + queue_delay
    
    def _estimate_queue_size(self, machine_id: int, schedule: Dict) -> int:
        """估计机器的等待队列大小"""
        count = 0
        for (job, op), info in schedule.items():
            if info['machine'] == machine_id:
                count += 1
        return min(count, 5)  # 最多计入5个
    
    def _compute_metrics(self, schedule: Dict, agv_wait: float, trans_time: float, congestion: int) -> ScheduleMetrics:
        """计算调度指标"""
        # Makespan
        makespan = 0
        for info in schedule.values():
            makespan = max(makespan, info['end'])
        
        # AGV利用率
        total_ops = len(schedule)
        agv_utilization = trans_time / (makespan + 1) if makespan > 0 else 0
        agv_utilization = min(agv_utilization, 1.0)
        
        # 机器利用率
        machine_utilization = {}
        for machine_id in range(self.n_machines):
            busy_time = 0
            for info in schedule.values():
                if info['machine'] == machine_id:
                    busy_time += info['processing_time']
            machine_utilization[machine_id] = busy_time / (makespan + 1) if makespan > 0 else 0
        
        return ScheduleMetrics(
            makespan=makespan,
            avg_agv_waiting_time=agv_wait / max(total_ops, 1),
            total_transportation_time=trans_time,
            agv_utilization=agv_utilization,
            machine_utilization=machine_utilization,
            congestion_count=congestion,
            num_decisions=total_ops
        )


class CoordinatorBaseline:
    """Coordinator启发式调度作为参考"""
    
    def __init__(self, or_tools_instance: OrToolsBaseline):
        self.or_tools = or_tools_instance
    
    def schedule(self) -> Tuple[Dict, ScheduleMetrics]:
        """
        动态贪心调度：每个决策点选择最短的可用工序
        更接近Coordinator的行为
        """
        schedule = {}
        machine_available_at = [0.0] * self.or_tools.n_machines
        job_next_op = [0] * self.or_tools.n_jobs  # 每个工件的下一个操作
        
        agv_waiting_time = 0.0
        transportation_time = 0.0
        congestion_count = 0
        current_time = 0
        
        while any(op_idx < len(self.or_tools.routing[job]) for job, op_idx in enumerate(job_next_op)):
            # 找所有可调度的操作 (前序完成)
            candidates = []
            for job_id in range(self.or_tools.n_jobs):
                op_idx = job_next_op[job_id]
                if op_idx < len(self.or_tools.routing[job_id]):
                    machine_id = self.or_tools.routing[job_id][op_idx]
                    processing_time = self.or_tools.processing_times[job_id][machine_id]
                    candidates.append((job_id, op_idx, machine_id, processing_time))
            
            if not candidates:
                break
            
            # 选择最短处理时间的操作 (SPT规则)
            job_id, op_idx, machine_id, processing_time = min(candidates, key=lambda x: x[3])
            
            # 简化：不考虑运输时间的具体计算，但记录一些延迟
            estimated_travel = np.random.uniform(0.5, 2.0)  # 模拟随机运输时间
            
            start_time = max(machine_available_at[machine_id], current_time)
            end_time = start_time + processing_time
            
            schedule[(job_id, op_idx)] = {
                'machine': machine_id,
                'start': start_time,
                'end': end_time,
                'processing_time': processing_time,
                'travel_time': estimated_travel,
                'agv_wait': 0
            }
            
            machine_available_at[machine_id] = end_time
            job_next_op[job_id] += 1
            current_time = max(end_time, current_time + estimated_travel)
            transportation_time += estimated_travel
        
        makespan = max((info['end'] for info in schedule.values()), default=0)
        
        metrics = self._compute_metrics(schedule, agv_waiting_time, transportation_time, congestion_count)
        
        return schedule, metrics
    
    def _compute_metrics(self, schedule: Dict, agv_wait: float, trans_time: float, congestion: int) -> ScheduleMetrics:
        """计算指标"""
        makespan = max((info['end'] for info in schedule.values()), default=0)
        total_ops = len(schedule)
        agv_utilization = trans_time / (makespan + 1) if makespan > 0 else 0
        
        machine_utilization = {}
        for machine_id in range(self.or_tools.n_machines):
            busy_time = sum(
                info['processing_time'] for info in schedule.values()
                if info['machine'] == machine_id
            )
            machine_utilization[machine_id] = busy_time / (makespan + 1) if makespan > 0 else 0
        
        return ScheduleMetrics(
            makespan=makespan,
            avg_agv_waiting_time=agv_wait / max(total_ops, 1),
            total_transportation_time=trans_time,
            agv_utilization=agv_utilization,
            machine_utilization=machine_utilization,
            congestion_count=congestion,
            num_decisions=total_ops
        )


def run_comparison_experiment(
    n_jobs_list: List[int] = [5, 10, 15],
    n_machines_list: List[int] = [3, 5],
    num_runs: int = 5
) -> Dict:
    """
    运行对比实验：Or-Tools Baseline vs Or-Tools+Predictor vs Coordinator
    
    Args:
        n_jobs_list: 工件数列表
        n_machines_list: 机器数列表
        num_runs: 每个配置运行次数
    
    Returns:
        结果字典
    """
    results = {
        'baseline': [],
        'with_predictor': [],
        'coordinator': [],
        'configs': []
    }
    
    for n_jobs in n_jobs_list:
        for n_machines in n_machines_list:
            print(f"\n实验配置: {n_jobs} jobs, {n_machines} machines")
            print("=" * 60)
            
            baseline_metrics_list = []
            predictor_metrics_list = []
            coordinator_metrics_list = []
            
            for run_id in range(num_runs):
                seed = 42 + run_id
                
                # 创建Or-Tools实例
                or_tools = OrToolsBaseline(n_jobs, n_machines, seed)
                
                # 方案1: Or-Tools Baseline (忽视运输时间)
                _, baseline_metrics = or_tools.schedule_without_travel_time()
                baseline_metrics_list.append(baseline_metrics)
                
                # 方案2: Or-Tools + Travel Time Predictor
                _, predictor_metrics = or_tools.schedule_with_travel_time_estimation()
                predictor_metrics_list.append(predictor_metrics)
                
                # 方案3: Coordinator Baseline
                coordinator = CoordinatorBaseline(or_tools)
                _, coordinator_metrics = coordinator.schedule()
                coordinator_metrics_list.append(coordinator_metrics)
            
            # 汇总结果
            config = {
                'n_jobs': n_jobs,
                'n_machines': n_machines,
                'num_runs': num_runs
            }
            
            # 计算平均值
            avg_baseline = _average_metrics(baseline_metrics_list)
            avg_predictor = _average_metrics(predictor_metrics_list)
            avg_coordinator = _average_metrics(coordinator_metrics_list)
            
            # 打印结果
            print(f"\n结果摘要:")
            print(f"  Or-Tools Baseline:")
            print(f"    - Makespan: {avg_baseline.makespan:.2f}")
            print(f"    - Congestion: {avg_baseline.congestion_count}")
            print(f"    - AGV Waiting: {avg_baseline.avg_agv_waiting_time:.2f}")
            
            print(f"\n  Or-Tools + Predictor:")
            print(f"    - Makespan: {avg_predictor.makespan:.2f}")
            print(f"    - Congestion: {avg_predictor.congestion_count}")
            print(f"    - AGV Waiting: {avg_predictor.avg_agv_waiting_time:.2f}")
            
            print(f"\n  Coordinator:")
            print(f"    - Makespan: {avg_coordinator.makespan:.2f}")
            print(f"    - Congestion: {avg_coordinator.congestion_count}")
            print(f"    - AGV Waiting: {avg_coordinator.avg_agv_waiting_time:.2f}")
            
            # 计算改进
            makespan_improvement = (avg_baseline.makespan - avg_predictor.makespan) / avg_baseline.makespan * 100
            congestion_reduction = avg_baseline.congestion_count - avg_predictor.congestion_count
            
            print(f"\n  改进指标:")
            print(f"    - Makespan改进: {makespan_improvement:.1f}%")
            print(f"    - 拥堵减少: {congestion_reduction} events")
            
            results['baseline'].append(avg_baseline)
            results['with_predictor'].append(avg_predictor)
            results['coordinator'].append(avg_coordinator)
            results['configs'].append(config)
    
    return results


def _average_metrics(metrics_list: List[ScheduleMetrics]) -> ScheduleMetrics:
    """计算指标列表的平均值"""
    n = len(metrics_list)
    if n == 0:
        return ScheduleMetrics(0, 0, 0, 0, {}, 0, 0)
    
    avg_makespan = sum(m.makespan for m in metrics_list) / n
    avg_agv_wait = sum(m.avg_agv_waiting_time for m in metrics_list) / n
    avg_trans_time = sum(m.total_transportation_time for m in metrics_list) / n
    avg_utilization = sum(m.agv_utilization for m in metrics_list) / n
    avg_congestion = sum(m.congestion_count for m in metrics_list) / n
    
    return ScheduleMetrics(
        makespan=avg_makespan,
        avg_agv_waiting_time=avg_agv_wait,
        total_transportation_time=avg_trans_time,
        agv_utilization=avg_utilization,
        machine_utilization={},
        congestion_count=int(avg_congestion),
        num_decisions=int(sum(m.num_decisions for m in metrics_list) / n)
    )


def visualize_results(results: Dict, output_dir: str = "./experiment_results"):
    """可视化结果"""
    Path(output_dir).mkdir(exist_ok=True)
    
    # 提取数据
    makespan_baseline = [m.makespan for m in results['baseline']]
    makespan_predictor = [m.makespan for m in results['with_predictor']]
    makespan_coordinator = [m.makespan for m in results['coordinator']]
    
    congestion_baseline = [m.congestion_count for m in results['baseline']]
    congestion_predictor = [m.congestion_count for m in results['with_predictor']]
    
    # 创建图表
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Makespan对比
    x = np.arange(len(results['configs']))
    width = 0.25
    
    axes[0].bar(x - width, makespan_baseline, width, label='Or-Tools Baseline', alpha=0.8)
    axes[0].bar(x, makespan_predictor, width, label='Or-Tools + Predictor', alpha=0.8)
    axes[0].bar(x + width, makespan_coordinator, width, label='Coordinator', alpha=0.8)
    axes[0].set_ylabel('Makespan (时间单位)')
    axes[0].set_title('调度完成时间对比')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{c['n_jobs']}J/{c['n_machines']}M" for c in results['configs']])
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 拥堵事件对比
    axes[1].bar(x - width/2, congestion_baseline, width, label='Or-Tools Baseline', alpha=0.8)
    axes[1].bar(x + width/2, congestion_predictor, width, label='Or-Tools + Predictor', alpha=0.8)
    axes[1].set_ylabel('拥堵事件数')
    axes[1].set_title('AGV拥堵事件对比')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{c['n_jobs']}J/{c['n_machines']}M" for c in results['configs']])
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/comparison_results.png", dpi=150)
    print(f"\n✓ 结果图表已保存到 {output_dir}/comparison_results.png")


if __name__ == "__main__":
    print("=" * 70)
    print("预实验: AGV运输时间预测器对Or-Tools调度的改进效果")
    print("=" * 70)
    
    # 运行实验
    results = run_comparison_experiment(
        n_jobs_list=[5, 10, 15],
        n_machines_list=[3, 5],
        num_runs=5
    )
    
    # 可视化
    visualize_results(results)
    
    # 保存结果
    output_file = "./experiment_results/experiment_results.json"
    Path(output_file).parent.mkdir(exist_ok=True)
    
    results_json = {
        'timestamp': datetime.now().isoformat(),
        'configs': results['configs'],
        'results': {
            'baseline': [{'makespan': m.makespan, 'congestion': m.congestion_count} for m in results['baseline']],
            'with_predictor': [{'makespan': m.makespan, 'congestion': m.congestion_count} for m in results['with_predictor']],
            'coordinator': [{'makespan': m.makespan, 'congestion': m.congestion_count} for m in results['coordinator']]
        }
    }
    
    with open(output_file, 'w') as f:
        json.dump(results_json, f, indent=2)
    
    print(f"\n✓ 结果已保存到 {output_file}")
