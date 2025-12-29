'''
@Project ：SkyEngine 
@File    ：job_solver_factory.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/11/4 23:09
'''

from sky_executor.grid_factory.factory.Metrics.BaseMetricsMonitor import BaseMetricsMonitor
import json

class MetricsMonitorFactory:
    """MetricsMonitor 工厂类：支持类注册与装饰器注册"""

    _registry = {}

    # ------------------------------------------------------------
    # ✅ 1. 普通注册接口
    # ------------------------------------------------------------
    @classmethod
    def register(cls, name: str, solver_class):
        """显式注册一个 BaseMetricsMonitor"""
        if not issubclass(solver_class, BaseMetricsMonitor):
            raise TypeError(f"{solver_class} 必须继承  BaseMetricsMonitor")
        cls._registry[name.lower()] = solver_class
        return solver_class

    # ------------------------------------------------------------
    # ✅ 2. 装饰器形式注册接口
    # ------------------------------------------------------------
    @classmethod
    def register_solver(cls, name: str):
        """
        用作装饰器:
        @JobSolverFactory.register_solver("random")
        class RandomJobSolver(BaseJobSolver): ...
        """

        def decorator(solver_class):
            return cls.register(name, solver_class)

        return decorator

    # ------------------------------------------------------------
    # ✅ 3. 实例创建接口
    # ------------------------------------------------------------
    @classmethod
    def create(cls, name: str, **kwargs) -> BaseMetricsMonitor:
        name = name.lower()
        if name not in cls._registry:
            raise ValueError(
                f"未知的 MetricsMonitor 类型: {name}，可选项为: {list(cls._registry.keys())}"
            )
        solver_class = cls._registry[name]
        return solver_class(**kwargs)

    # ------------------------------------------------------------
    # ✅ 4. 类型创建接口
    # ------------------------------------------------------------
    @classmethod
    def raw_create(cls, name: str, **kwargs) -> BaseMetricsMonitor:
        name = name.lower()
        if name not in cls._registry:
            raise ValueError(
                f"未知的 MetricsMonitor 类型: {name}，可选项为: {list(cls._registry.keys())}"
            )
        solver_class = cls._registry[name]
        return solver_class

    @classmethod
    def available(cls):
        return list(cls._registry.keys())

    # ============================================================
    # ✅ 5. 批量加载 Monitor 指标文件的静态方法
    # ============================================================

    @staticmethod
    def load_metrics_from_run(run_dir):
        """
        从单个运行目录加载所有 Monitor 的指标
        
        目录结构（新版本）：
            run_dir/                    # 如：./metrics/20251223_153000
            ├── 0000/                   # 步数 0
            │   ├── JobTimeMonitor_metrics.json
            │   ├── JobLoadMonitor_metrics.json
            │   ├── AGVMetricsMonitor_metrics.json
            │   └── BlockageMonitor_metrics.json
            ├── 0001/                   # 步数 1
            │   ├── JobTimeMonitor_metrics.json
            │   └── ...
            └── ...
        
        Args:
            run_dir: 运行目录路径（如 './metrics/20251223_153000'）
        
        Returns:
            {
                'step_0000': {
                    'JobTimeMonitor': {...},
                    'JobLoadMonitor': {...},
                    'AGVMetricsMonitor': {...},
                    'BlockageMonitor': {...}
                },
                'step_0001': {...},
                ...
            }
        """
        from pathlib import Path
        
        run_path = Path(run_dir)
        if not run_path.exists():
            raise FileNotFoundError(f"Run directory not found: {run_dir}")
        
        result = {}
        
        # 遍历所有步数目录（0000, 0001, ...）
        step_dirs = sorted([d for d in run_path.iterdir() if d.is_dir() and d.name.isdigit()])
        
        for step_dir in step_dirs:
            step_key = f"step_{step_dir.name}"
            step_metrics = {}
            
            # 遍历该步数目录中的所有 json 文件
            for json_file in step_dir.glob("*_metrics.json"):
                try:
                    with open(json_file, 'r', encoding='utf-8') as f:
                        metrics_data = json.load(f)
                    
                    # 提取 Monitor 名称（从文件名中去掉 _metrics.json 后缀）
                    monitor_name = json_file.stem.replace('_metrics', '')
                    step_metrics[monitor_name] = metrics_data
                except Exception as e:
                    print(f"[Warning] Failed to load {json_file}: {e}")
            
            if step_metrics:  # 只有在有数据时才添加
                result[step_key] = step_metrics
        
        return result

    @staticmethod
    def load_all_metrics(base_dir):
        """
        从基础目录加载所有运行的指标（按日期时间命名）
        
        目录结构（新版本）：
            base_dir/                   # 如：./metrics
            ├── 20251223_150000/        # 运行1（日期_时间）
            │   ├── 0000/
            │   │   ├── JobTimeMonitor_metrics.json
            │   │   ├── JobLoadMonitor_metrics.json
            │   │   └── ...
            │   ├── 0001/
            │   │   └── ...
            │   └── ...
            ├── 20251223_160000/        # 运行2
            │   └── ...
            └── ...
        
        Args:
            base_dir: 基础目录（如 './metrics'）
        
        Returns:
            {
                '20251223_150000': {  # run_id = 日期时间
                    'step_0000': {...},
                    'step_0001': {...}
                },
                '20251223_160000': {
                    'step_0000': {...},
                    ...
                },
                ...
            }
        """
        from pathlib import Path
        
        base_path = Path(base_dir)
        if not base_path.exists():
            raise FileNotFoundError(f"Base directory not found: {base_dir}")
        
        result = {}
        
        # 遍历所有运行目录（按日期时间命名）
        run_dirs = sorted([d for d in base_path.iterdir() if d.is_dir()])
        
        for run_dir in run_dirs:
            run_id = run_dir.name  # 使用目录名作为 run_id（YYYYMMDD_HHMMSS 格式）
            try:
                run_metrics = MetricsMonitorFactory.load_metrics_from_run(run_dir)
                if run_metrics:
                    result[run_id] = run_metrics
            except Exception as e:
                print(f"[Warning] Failed to load run {run_id}: {e}")
        
        return result

    @staticmethod
    def get_metrics_timeseries(run_metrics, monitor_name, metric_key):
        """
        从运行指标中提取单个指标的时间序列
        
        Args:
            run_metrics: 从 load_metrics_from_run() 返回的数据
            monitor_name: Monitor 名称（如 'JobTimeMonitor'）
            metric_key: 指标键（如 'makespan'）
        
        Returns:
            [(step_0, value_0), (step_1, value_1), ...]
        """
        timeseries = []
        
        for step_key in sorted(run_metrics.keys()):
            if monitor_name in run_metrics[step_key]:
                metrics = run_metrics[step_key][monitor_name]
                if metric_key in metrics:
                    # 从 step_0000 中提取步数
                    step_num = int(step_key.split('_')[1])
                    value = metrics[metric_key]
                    timeseries.append((step_num, value))
        
        return timeseries

    @staticmethod
    def export_metrics_to_csv(run_metrics, output_path, include_monitors=None):
        """
        将运行指标导出为 CSV 文件
        
        Args:
            run_metrics: 从 load_metrics_from_run() 返回的数据
            output_path: 输出 CSV 文件路径
            include_monitors: 要导出的 Monitor 列表（None = 全部）
        
        Returns:
            保存文件的路径
        """
        try:
            import pandas as pd
        except ImportError:
            raise ImportError("pandas is required for CSV export")
        
        from pathlib import Path
        
        rows = []
        
        for step_key in sorted(run_metrics.keys()):
            step_num = int(step_key.split('_')[1])
            row = {'step': step_num}
            
            for monitor_name, metrics in run_metrics[step_key].items():
                if include_monitors and monitor_name not in include_monitors:
                    continue
                
                # 为每个指标创建列
                for metric_key, metric_value in metrics.items():
                    col_name = f"{monitor_name}_{metric_key}"
                    row[col_name] = metric_value
            
            rows.append(row)
        
        df = pd.DataFrame(rows)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        
        print(f"✓ Metrics exported to: {output_path}")
        return output_path

    @staticmethod
    def print_metrics_summary(run_metrics):
        """
        打印运行指标的汇总统计
        
        Args:
            run_metrics: 从 load_metrics_from_run() 返回的数据
        """
        print("\n" + "=" * 70)
        print("METRICS SUMMARY")
        print("=" * 70)
        
        # 统计每个 Monitor 的数据点
        monitor_counts = {}
        for step_key, step_metrics in run_metrics.items():
            for monitor_name, metrics in step_metrics.items():
                if monitor_name not in monitor_counts:
                    monitor_counts[monitor_name] = 0
                monitor_counts[monitor_name] += 1
        
        print(f"\n📊 Data Points Per Monitor:")
        for monitor_name, count in sorted(monitor_counts.items()):
            print(f"  • {monitor_name}: {count} steps")
        
        print(f"\n📈 Total Steps Recorded: {len(run_metrics)}")
        print("=" * 70 + "\n")
