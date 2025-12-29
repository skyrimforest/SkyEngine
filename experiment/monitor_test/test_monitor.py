"""
@Project ：SkyEngine
@File    ：test_monitor.py
@IDE     ：PyCharm
@Author  ：AI Assistant
@Date    ：2025/12/29

Monitor测试框架 - 支持多个监视器的集成测试和分析可视化
"""

import sys
import os
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional
from datetime import datetime
import json

# 添加父目录到路径以支持导入
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


class MonitorTestFramework:
    """Monitor测试框架 - 管理多个监视器的测试和分析"""
    
    # 定义所有可用的monitor名称
    AVAILABLE_MONITORS = [
        "blockage_monitor",          # 阻塞监视器
        "performance_monitor",        # 性能监视器  
        "throughput_monitor",         # 吞吐量监视器
        "latency_monitor",            # 延迟监视器
        "resource_utilization_monitor",  # 资源利用率监视器
        "conflict_monitor",           # 冲突监视器
        "efficiency_monitor",         # 效率监视器
    ]
    
    def __init__(self, monitors_to_test: Optional[List[str]] = None):
        """
        初始化Monitor测试框架
        
        Args:
            monitors_to_test: 要测试的monitor列表，若为None则测试所有可用的
        """
        if monitors_to_test is None:
            self.monitors_to_test = self.AVAILABLE_MONITORS
        else:
            self.monitors_to_test = [m for m in monitors_to_test if m in self.AVAILABLE_MONITORS]
        
        self.results = {}
        self.metrics_data = {}
        self.test_start_time = None
        self.test_end_time = None
        
    def run_tests(self, num_steps: int = 200, grid_size: int = 32, num_agents: int = 4):
        """
        运行所有选定的Monitor测试
        
        Args:
            num_steps: 环境运行的步数
            grid_size: 网格大小
            num_agents: 代理数量
        """
        print("=" * 100)
        print(f"【Monitor测试框架】- {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 100)
        print(f"\n📋 测试配置:")
        print(f"  - 将测试的Monitor数量: {len(self.monitors_to_test)}")
        print(f"  - Monitor列表: {', '.join(self.monitors_to_test)}")
        print(f"  - 环境参数: grid_size={grid_size}, num_agents={num_agents}, steps={num_steps}")
        print("\n" + "-" * 100)
        
        self.test_start_time = datetime.now()
        
        for monitor_name in self.monitors_to_test:
            try:
                print(f"\n【测试 {monitor_name}】")
                self._run_single_monitor_test(monitor_name, num_steps, grid_size, num_agents)
                print(f"✅ {monitor_name} 测试完成")
            except Exception as e:
                print(f"❌ {monitor_name} 测试失败: {e}")
                self.results[monitor_name] = {
                    "status": "failed",
                    "error": str(e)
                }
        
        self.test_end_time = datetime.now()
        
        print("\n" + "=" * 100)
        print("【测试总结】")
        print("=" * 100)
        self._print_summary()
        
    def _run_single_monitor_test(self, monitor_name: str, num_steps: int, 
                                 grid_size: int, num_agents: int):
        """运行单个Monitor的测试"""
        
        try:
            from sky_executor.grid_factory.factory.grid_factory_env import GridFactoryEnv
            from sky_executor.grid_factory.factory.Metrics.MetricsMonitorFactory import MetricsMonitorFactory
            from pogema import GridConfig
            from sky_executor.grid_factory.factory.Utils.structure import (
                MachineConfig,
                JobConfig,
            )
            
            # 创建环境配置
            grid_config = GridConfig(
                num_agents=num_agents,
                size=grid_size,
                density=0.1,
                seed=42,
                max_episode_steps=num_steps,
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
            
            # 应用Monitor
            print(f"  📊 创建{monitor_name}...")
            env = MetricsMonitorFactory.create(monitor_name, env=env)
            
            # 重置环境
            obs, info = env.reset()
            print(f"  ✓ 环境初始化完成")
            
            # 收集测试数据
            step_metrics = []
            for step in range(num_steps):
                actions = {
                    "agent_actions": {i: np.random.randint(0, 4) for i in range(num_agents)},
                    "job_actions": {},
                    "assign_actions": {},
                }
                obs, reward, terminated, truncated, info = env.step(actions)
                
                # 记录每步指标
                if hasattr(env, 'get_step_metrics'):
                    step_metrics.append(env.get_step_metrics())
                
                if all(terminated) or all(truncated):
                    print(f"  ✓ 环境在第{step}步结束")
                    break
            
            # 获取总体指标
            if hasattr(env, 'get_metrics'):
                metrics = env.get_metrics()
            else:
                metrics = {}
            
            # 存储结果
            self.results[monitor_name] = {
                "status": "success",
                "steps_executed": step + 1,
                "metrics": metrics
            }
            
            self.metrics_data[monitor_name] = {
                "step_metrics": step_metrics,
                "overall_metrics": metrics
            }
            
            # 打印基本信息
            print(f"  📈 执行步数: {step + 1}/{num_steps}")
            print(f"  📊 收集的指标数: {len(step_metrics)}")
            
            # 如果有具体的指标，打印前几个
            if metrics:
                print(f"  📋 主要指标:")
                for key, value in list(metrics.items())[:5]:
                    if isinstance(value, (int, float)):
                        print(f"      - {key}: {value:.2f}" if isinstance(value, float) else f"      - {key}: {value}")
            
            env.close()
            
        except ImportError as e:
            print(f"  ⚠️  导入错误: {e}")
            raise
        except Exception as e:
            print(f"  ⚠️  运行错误: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def _print_summary(self):
        """打印测试总结"""
        success_count = sum(1 for r in self.results.values() if r.get("status") == "success")
        failed_count = len(self.results) - success_count
        
        print(f"\n📊 测试统计:")
        print(f"  - 总monitor数: {len(self.results)}")
        print(f"  - 成功: {success_count}")
        print(f"  - 失败: {failed_count}")
        
        if self.test_start_time and self.test_end_time:
            duration = (self.test_end_time - self.test_start_time).total_seconds()
            print(f"  - 总耗时: {duration:.2f} 秒")
        
        print(f"\n📋 各Monitor状态:")
        for monitor_name, result in self.results.items():
            status_icon = "✅" if result.get("status") == "success" else "❌"
            print(f"  {status_icon} {monitor_name}")
            if result.get("status") == "success":
                print(f"      - 执行步数: {result.get('steps_executed', 'N/A')}")
    
    def analyze_and_visualize(self):
        """分析数据并生成可视化"""
        print("\n" + "=" * 100)
        print("【数据分析与可视化】")
        print("=" * 100)
        
        try:
            import matplotlib.pyplot as plt
            import matplotlib
            matplotlib.use('Agg')  # 使用非交互式后端
            
            # 为每个monitor生成分析报告
            for monitor_name, metrics_data in self.metrics_data.items():
                print(f"\n【分析 {monitor_name}】")
                self._analyze_monitor(monitor_name, metrics_data)
                self._visualize_monitor(monitor_name, metrics_data)
            
            # 生成对比分析
            self._generate_comparison_analysis()
            
        except ImportError:
            print("⚠️  matplotlib未安装，跳过可视化")
        except Exception as e:
            print(f"⚠️  可视化失败: {e}")
    
    def _analyze_monitor(self, monitor_name: str, metrics_data: Dict):
        """分析单个monitor的数据"""
        print(f"  📊 数据统计:")
        
        overall_metrics = metrics_data.get('overall_metrics', {})
        step_metrics = metrics_data.get('step_metrics', [])
        
        if overall_metrics:
            print(f"    - 总体指标数: {len(overall_metrics)}")
            for key, value in list(overall_metrics.items())[:10]:
                if isinstance(value, (int, float)):
                    print(f"      {key}: {value:.4f}" if isinstance(value, float) else f"      {key}: {value}")
        
        if step_metrics:
            print(f"    - 步长指标数: {len(step_metrics)}")
            
            # 统计步长指标
            if len(step_metrics) > 0:
                metrics_keys = list(step_metrics[0].keys()) if isinstance(step_metrics[0], dict) else []
                print(f"    - 追踪的指标: {metrics_keys[:5]}")
    
    def _visualize_monitor(self, monitor_name: str, metrics_data: Dict):
        """生成单个monitor的可视化"""
        import matplotlib.pyplot as plt
        
        step_metrics = metrics_data.get('step_metrics', [])
        
        if not step_metrics:
            print(f"  ⚠️  没有步长数据可视化")
            return
        
        try:
            # 将列表数据转换为可视化格式
            if len(step_metrics) > 0 and isinstance(step_metrics[0], dict):
                df = pd.DataFrame(step_metrics)
                
                # 生成简单的时间序列图
                fig, axes = plt.subplots(2, 2, figsize=(12, 8))
                fig.suptitle(f'{monitor_name} - 时间序列分析', fontsize=14, fontweight='bold')
                
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                for idx, ax in enumerate(axes.flat):
                    if idx < len(numeric_cols):
                        col = numeric_cols[idx]
                        ax.plot(df[col], linewidth=1.5, color='steelblue')
                        ax.set_title(col)
                        ax.set_xlabel('时间步')
                        ax.set_ylabel('值')
                        ax.grid(True, alpha=0.3)
                    else:
                        ax.axis('off')
                
                plt.tight_layout()
                output_path = f"/tmp/{monitor_name}_timeseries.png"
                plt.savefig(output_path, dpi=100, bbox_inches='tight')
                print(f"  ✅ 时间序列图保存到: {output_path}")
                plt.close()
            
        except Exception as e:
            print(f"  ⚠️  可视化生成失败: {e}")
    
    def _generate_comparison_analysis(self):
        """生成Monitor之间的对比分析"""
        print(f"\n【Monitor对比分析】")
        
        try:
            import matplotlib.pyplot as plt
            
            # 生成Monitor状态对比图
            fig, ax = plt.subplots(figsize=(10, 6))
            
            monitor_names = list(self.results.keys())
            statuses = [1 if r.get("status") == "success" else 0 for r in self.results.values()]
            colors = ['green' if s == 1 else 'red' for s in statuses]
            
            bars = ax.bar(monitor_names, statuses, color=colors, alpha=0.7)
            ax.set_ylim([0, 1.2])
            ax.set_ylabel('状态')
            ax.set_title('Monitor测试状态对比')
            ax.set_yticks([0, 1])
            ax.set_yticklabels(['失败', '成功'])
            
            # 旋转x轴标签
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
            
            # 添加数据标签
            for bar, status in zip(bars, statuses):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       '✅' if status == 1 else '❌',
                       ha='center', va='bottom', fontsize=16)
            
            plt.tight_layout()
            output_path = "/tmp/monitor_comparison.png"
            plt.savefig(output_path, dpi=100, bbox_inches='tight')
            print(f"  ✅ 对比分析图保存到: {output_path}")
            plt.close()
            
        except Exception as e:
            print(f"  ⚠️  对比分析生成失败: {e}")
    
    def export_results(self, output_dir: str = "/tmp"):
        """导出测试结果"""
        print("\n" + "=" * 100)
        print("【导出结果】")
        print("=" * 100)
        
        try:
            # 创建输出目录
            os.makedirs(output_dir, exist_ok=True)
            
            # 导出JSON结果
            results_summary = {
                "timestamp": datetime.now().isoformat(),
                "total_monitors": len(self.monitors_to_test),
                "test_results": self.results,
                "execution_summary": {
                    "total_tests": len(self.results),
                    "successful_tests": sum(1 for r in self.results.values() if r.get("status") == "success"),
                    "failed_tests": sum(1 for r in self.results.values() if r.get("status") != "success"),
                }
            }
            
            json_path = os.path.join(output_dir, "monitor_test_results.json")
            with open(json_path, 'w') as f:
                json.dump(results_summary, f, indent=2, default=str)
            print(f"  ✅ 结果已导出到: {json_path}")
            
            # 生成详细报告
            report_path = os.path.join(output_dir, "monitor_test_report.txt")
            self._generate_detailed_report(report_path)
            print(f"  ✅ 详细报告已导出到: {report_path}")
            
        except Exception as e:
            print(f"  ❌ 导出失败: {e}")
    
    def _generate_detailed_report(self, report_path: str):
        """生成详细的文本报告"""
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 100 + "\n")
            f.write(f"Monitor测试详细报告\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 100 + "\n\n")
            
            f.write("【测试配置】\n")
            f.write(f"  - 测试的Monitor数量: {len(self.monitors_to_test)}\n")
            f.write(f"  - Monitor列表: {', '.join(self.monitors_to_test)}\n\n")
            
            f.write("【测试结果】\n")
            for monitor_name, result in self.results.items():
                f.write(f"\n{monitor_name}:\n")
                f.write(f"  - 状态: {result.get('status')}\n")
                if result.get('status') == 'success':
                    f.write(f"  - 执行步数: {result.get('steps_executed')}\n")
                    metrics = result.get('metrics', {})
                    if metrics:
                        f.write(f"  - 指标数: {len(metrics)}\n")
                else:
                    f.write(f"  - 错误信息: {result.get('error')}\n")


def main():
    """主函数 - 运行Monitor测试"""
    
    # 创建测试框架
    framework = MonitorTestFramework()
    
    # 也可以选择特定的monitors
    # framework = MonitorTestFramework(
    #     monitors_to_test=[
    #         "blockage_monitor",
    #         "performance_monitor",
    #         "throughput_monitor",
    #     ]
    # )
    
    # 运行测试
    framework.run_tests(
        num_steps=200,      # 运行200步
        grid_size=32,       # 32x32网格
        num_agents=4        # 4个代理
    )
    
    # 分析和可视化
    framework.analyze_and_visualize()
    
    # 导出结果
    framework.export_results(output_dir="/tmp/monitor_test_results")
    
    print("\n✅ 所有测试完成！\n")


if __name__ == "__main__":
    main()
