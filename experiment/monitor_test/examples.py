"""
@Project ：SkyEngine
@File    ：examples.py
@IDE     ：PyCharm
@Author  ：AI Assistant
@Date    ：2025/12/29

Monitor测试框架使用示例 - 仿照 sky_test_new_env 的实际环境运行方式
"""

import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 添加父目录到路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from sky_executor.grid_factory.factory.grid_factory_env import GridFactoryEnv
from sky_executor.grid_factory.factory.Metrics.MetricsMonitorFactory import (
    MetricsMonitorFactory,
)
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import (
    Coordinator,
)


# ==================== Monitor列表定义 ====================
AVAILABLE_MONITORS = [
    "agv_metrics_monitor",  # AGV指标监视器
    "job_due_monitor",  # 作业期限监视器
    "job_load_monitor_new",  # 作业负载监视器
    "job_time_monitor_new",  # 作业时间监视器
    "map_heat_monitor",  # 地图热力监视器
]


def example_1_basic_environment_run():
    """示例1: 基础用法 - 运行环境并应用Monitor"""
    print("\n" + "=" * 80)
    print("示例1: 基础用法 - 环境运行与Monitor应用")
    print("=" * 80)

    try:
        # 创建环境
        print("  📌 创建GridFactoryEnv环境...")
        env = GridFactoryEnv()

        # 重置环境
        print("  📌 初始化环境...")
        obs, info = env.reset()

        # 选择要应用的Monitor列表
        monitors_to_apply = [
            "agv_metrics_monitor",  # AGV指标监视器
            "job_due_monitor",  # 作业期限监视器
            "job_load_monitor_new",  # 作业负载监视器
            "job_time_monitor_new",  # 作业时间监视器
            "map_heat_monitor",  # 地图热力监视器
        ]

        # 创建并应用Monitor
        print(f"  📌 应用 {len(monitors_to_apply)} 个Monitor...")
        wrappers = [
            MetricsMonitorFactory.raw_create(monitor_name)
            for monitor_name in monitors_to_apply
        ]
        env.add_metrics_wrapper(wrappers)

        # 获取coordinator
        coordinator = Coordinator()

        # 运行环境
        print("  📌 开始运行环境 (30步)...")
        step_count = 0
        for step in range(30):
            actions = coordinator.decide(obs)
            obs, rewards, terminations, truncations, infos = env.step(actions)
            step_count += 1

            # --- 修复代码开始 ---
            # 1. 获取底层环境以检查任务状态
            real_env = env.unwrapped
            
            # 2. 判断任务是否全部完成
            if hasattr(real_env, 'job_all_done') and real_env.job_all_done():
                print(f"  ✓ 所有作业完成，在第 {step} 步结束")
                break
                
            # 3. 仅当确实超时才通过 truncations 退出
            if all(truncations):
                print(f"  ✓ 环境超时")
                break
                
            # ❌ 移除了 if all(terminations): break
            # 因为 AGV 在等红灯或等货时也会 terminated，这不代表实验结束
            # --- 修复代码结束 ---

        print(f"  ✓ 执行了 {step_count} 步")
        print("  ✓ 环境运行完成！\n")

        env.close()
        return True

    except Exception as e:
        print(f"  ❌ 错误: {e}")
        import traceback

        traceback.print_exc()
        return False


def example_2_single_monitor_detailed():
    """示例2: 单个Monitor的详细运行"""
    print("\n" + "=" * 80)
    print("示例2: 单个Monitor的详细运行与分析")
    print("=" * 80)

    try:
        # 创建环境
        print("  📌 创建环境...")
        env = GridFactoryEnv()
        obs, info = env.reset()

        # 只应用一个Monitor做详细分析
        monitor_name = "agv_metrics_monitor"
        print(f"  📌 应用Monitor: {monitor_name}")
        wrapper = MetricsMonitorFactory.raw_create(monitor_name)
        env.add_metrics_wrapper([wrapper])

        coordinator = Coordinator()

        # 运行并收集详细数据
        print(f"  📌 运行 {monitor_name}...")
        metrics_history = []

        for step in range(50):
            actions = coordinator.decide(obs)
            obs, rewards, terminations, truncations, infos = env.step(actions)

            # 记录每步的指标
            if hasattr(env, "get_step_metrics"):
                metrics = env.get_step_metrics()
                metrics_history.append(metrics)

            # --- 修复代码开始 ---
            # 1. 获取底层环境以检查任务状态
            real_env = env.unwrapped
            
            # 2. 判断任务是否全部完成
            if hasattr(real_env, 'job_all_done') and real_env.job_all_done():
                print(f"  ✓ 所有作业完成，在第 {step} 步结束")
                break
                
            # 3. 仅当确实超时才通过 truncations 退出
            if all(truncations):
                print(f"  ✓ 环境超时")
                break
            # --- 修复代码结束 ---

        # 获取总体指标
        overall_metrics = env.get_metrics() if hasattr(env, "get_metrics") else {}

        print(f"  ✓ 收集了 {len(metrics_history)} 步的数据")
        if overall_metrics:
            print(f"  ✓ 总体指标数: {len(overall_metrics)}")

        print("  ✓ 详细运行完成！\n")

        env.close()
        return True

    except Exception as e:
        print(f"  ❌ 错误: {e}")
        import traceback

        traceback.print_exc()
        return False


def example_3_multiple_monitors():
    """示例3: 多个Monitor同时运行"""
    print("\n" + "=" * 80)
    print("示例3: 多个Monitor同时运行")
    print("=" * 80)

    try:
        # 定义要测试的Monitor列表
        monitors_list = [
            "agv_metrics_monitor",
            "congestion_heatmap_monitor",
            "job_due_monitor",
            "job_load_monitor_new",
        ]

        print(f"  📌 将测试 {len(monitors_list)} 个Monitor:")
        for i, m in enumerate(monitors_list, 1):
            print(f"      {i}. {m}")

        # 创建环境
        print("\n  📌 创建环境...")
        env = GridFactoryEnv()
        obs, info = env.reset()

        # 应用所有Monitor
        print(f"  📌 应用Monitor...")
        wrappers = [MetricsMonitorFactory.raw_create(m) for m in monitors_list]
        env.add_metrics_wrapper(wrappers)

        coordinator = Coordinator()

        # 运行环境
        print("  📌 开始运行环境...")
        for step in range(40):
            actions = coordinator.decide(obs)
            obs, rewards, terminations, truncations, infos = env.step(actions)

            if (step + 1) % 10 == 0:
                print(f"      - 执行了 {step + 1} 步")

            # --- 修复代码开始 ---
            # 1. 获取底层环境以检查任务状态
            real_env = env.unwrapped
            
            # 2. 判断任务是否全部完成
            if hasattr(real_env, 'job_all_done') and real_env.job_all_done():
                print(f"  ✓ 所有作业完成，在第 {step} 步结束")
                break
                
            # 3. 仅当确实超时才通过 truncations 退出
            if all(truncations):
                print(f"  ✓ 环境超时")
                break
            # --- 修复代码结束 ---

        print("  ✓ 多Monitor同时运行完成！\n")

        env.close()
        return True

    except Exception as e:
        print(f"  ❌ 错误: {e}")
        import traceback

        traceback.print_exc()
        return False


def example_4_sequential_monitor_test():
    """示例4: 顺序测试不同Monitor"""
    print("\n" + "=" * 80)
    print("示例4: 顺序测试不同Monitor")
    print("=" * 80)

    try:
        # 要顺序测试的Monitor列表
        monitors_to_test = [
            "agv_metrics_monitor",
            "congestion_heatmap_monitor",
            "job_due_monitor",
        ]

        results = {}

        for monitor_name in monitors_to_test:
            print(f"\n  ▶ 测试 {monitor_name}")
            print(f"    {'─'*60}")

            try:
                # 为每个Monitor创建新的环境
                env = GridFactoryEnv()
                obs, info = env.reset()

                # 应用单个Monitor
                wrapper = MetricsMonitorFactory.raw_create(monitor_name)
                env.add_metrics_wrapper([wrapper])

                coordinator = Coordinator()

                # 运行
                step_count = 0
                for step in range(50):
                    actions = coordinator.decide(obs)
                    obs, rewards, terminations, truncations, infos = env.step(actions)
                    step_count += 1

                    # --- 修复代码开始 ---
                    # 1. 获取底层环境以检查任务状态
                    real_env = env.unwrapped
                    
                    # 2. 判断任务是否全部完成
                    if hasattr(real_env, 'job_all_done') and real_env.job_all_done():
                        print(f"  ✓ 所有作业完成，在第 {step} 步结束")
                        break
                        
                    # 3. 仅当确实超时才通过 truncations 退出
                    if all(truncations):
                        print(f"  ✓ 环境超时")
                        break
                    # --- 修复代码结束 ---

                results[monitor_name] = {"status": "✅ 成功", "steps": step_count}

                print(f"    ✓ {monitor_name} - 执行 {step_count} 步")

                env.close()

            except Exception as e:
                results[monitor_name] = {"status": "❌ 失败", "error": str(e)}
                print(f"    ✗ {monitor_name} - 错误: {e}")

        # 打印总结
        print(f"\n  {'─'*60}")
        print("  📊 测试总结:")
        for monitor_name, result in results.items():
            print(f"    {result['status']} - {monitor_name}")

        print("  ✓ 顺序测试完成！\n")

        return True

    except Exception as e:
        print(f"  ❌ 错误: {e}")
        import traceback

        traceback.print_exc()
        return False


def example_5_long_run_with_analysis():
    """示例5: 长时间运行与分析"""
    print("\n" + "=" * 80)
    print("示例5: 长时间运行与分析")
    print("=" * 80)

    try:
        print("  📌 创建环境...")
        env = GridFactoryEnv()
        obs, info = env.reset()

        # 应用关键Monitor
        monitors_list = [
            "agv_metrics_monitor",
            "job_load_monitor_new",
            "job_time_monitor_new",
        ]

        print(f"  📌 应用Monitor...")
        wrappers = [MetricsMonitorFactory.raw_create(m) for m in monitors_list]
        env.add_metrics_wrapper(wrappers)

        coordinator = Coordinator()

        # 长时间运行并收集数据
        print("  📌 开始长时间运行 (100步)...")
        total_steps = 100
        checkpoint_interval = 25
        step_data = []

        for step in range(total_steps):
            actions = coordinator.decide(obs)
            obs, rewards, terminations, truncations, infos = env.step(actions)

            # 收集数据点
            step_data.append(
                {
                    "step": step + 1,
                    "reward": float(np.mean(list(rewards.values()))) if rewards else 0,
                }
            )

            # 定期检查点
            if (step + 1) % checkpoint_interval == 0:
                progress = (step + 1) / total_steps * 100
                print(f"      - 进度: {progress:.0f}% ({step + 1}/{total_steps})")

            # --- 修复代码开始 ---
            # 1. 获取底层环境以检查任务状态
            real_env = env.unwrapped
            
            # 2. 判断任务是否全部完成
            if hasattr(real_env, 'job_all_done') and real_env.job_all_done():
                print(f"  ✓ 所有作业完成，在第 {step} 步结束")
                break
                
            # 3. 仅当确实超时才通过 truncations 退出
            if all(truncations):
                print(f"  ✓ 环境超时")
                break
            # --- 修复代码结束 ---

        print(f"  ✓ 长时间运行完成，收集 {len(step_data)} 个数据点！")
        print("  ✓ 可进行绘图分析\n")

        env.close()
        return True

    except Exception as e:
        print(f"  ❌ 错误: {e}")
        import traceback

        traceback.print_exc()
        return False


def example_6_monitor_comparison():
    """示例6: Monitor对比分析"""
    print("\n" + "=" * 80)
    print("示例6: Monitor对比分析")
    print("=" * 80)

    try:
        # 对比的Monitor分组
        monitor_groups = {
            "AGV监控": ["agv_metrics_monitor", "job_load_monitor_new"],
            "作业监控": ["job_due_monitor", "job_time_monitor_new"],
            "热力图监控": ["congestion_heatmap_monitor", "map_heat_monitor"],
        }

        group_results = {}

        for group_name, monitors in monitor_groups.items():
            print(f"\n  ▶ {group_name}")
            print(f"    {'─'*60}")

            try:
                env = GridFactoryEnv()
                obs, info = env.reset()

                # 应用该组的所有Monitor
                wrappers = [MetricsMonitorFactory.raw_create(m) for m in monitors]
                env.add_metrics_wrapper(wrappers)

                coordinator = Coordinator()

                # 运行
                step_count = 0
                for step in range(40):
                    actions = coordinator.decide(obs)
                    obs, rewards, terminations, truncations, infos = env.step(actions)
                    step_count += 1

                    # --- 修复代码开始 ---
                    # 1. 获取底层环境以检查任务状态
                    real_env = env.unwrapped
                    
                    # 2. 判断任务是否全部完成
                    if hasattr(real_env, 'job_all_done') and real_env.job_all_done():
                        print(f"  ✓ 所有作业完成，在第 {step} 步结束")
                        break
                        
                    # 3. 仅当确实超时才通过 truncations 退出
                    if all(truncations):
                        print(f"  ✓ 环境超时")
                        break
                    # --- 修复代码结束 ---

                group_results[group_name] = {
                    "status": "✅ 成功",
                    "monitors": len(monitors),
                    "steps": step_count,
                }

                print(f"    ✓ Monitor数: {len(monitors)}, 执行步数: {step_count}")

                env.close()

            except Exception as e:
                group_results[group_name] = {"status": "❌ 失败", "error": str(e)}
                print(f"    ✗ 错误: {e}")

        # 打印对比总结
        print(f"\n  {'─'*60}")
        print("  📊 对比总结:")
        for group_name, result in group_results.items():
            print(f"    {result['status']} - {group_name}")

        print("  ✓ 对比分析完成！\n")

        return True

    except Exception as e:
        print(f"  ❌ 错误: {e}")
        import traceback

        traceback.print_exc()
        return False


def example_7_custom_config_test():
    """示例7: 自定义Monitor配置测试"""
    print("\n" + "=" * 80)
    print("示例7: 自定义Monitor配置测试")
    print("=" * 80)

    try:
        # 用户定义的Monitor配置
        custom_configs = {
            "轻量级": ["agv_metrics_monitor"],
            "标准配置": [
                "agv_metrics_monitor",
                "job_load_monitor_new",
                "job_time_monitor_new",
            ],
            "完整配置": AVAILABLE_MONITORS,
        }

        print("\n  📋 可用的预设配置:")
        for i, (config_name, monitors) in enumerate(custom_configs.items(), 1):
            print(f"    {i}. {config_name} - {len(monitors)} 个Monitor")

        # 使用标准配置
        selected_config = "标准配置"
        monitors = custom_configs[selected_config]

        print(f"\n  📌 使用配置: {selected_config}")
        print(f"  📌 Monitor列表:")
        for m in monitors:
            print(f"      - {m}")

        env = GridFactoryEnv()
        obs, info = env.reset()

        wrappers = [MetricsMonitorFactory.raw_create(m) for m in monitors]
        env.add_metrics_wrapper(wrappers)

        coordinator = Coordinator()

        print("\n  📌 开始运行...")
        for step in range(35):
            actions = coordinator.decide(obs)
            obs, rewards, terminations, truncations, infos = env.step(actions)

            if (step + 1) % 10 == 0:
                print(f"      - 执行了 {step + 1} 步")

            # --- 修复代码开始 ---
            # 1. 获取底层环境以检查任务状态
            real_env = env.unwrapped
            
            # 2. 判断任务是否全部完成
            if hasattr(real_env, 'job_all_done') and real_env.job_all_done():
                print(f"  ✓ 所有作业完成，在第 {step} 步结束")
                break
                
            # 3. 仅当确实超时才通过 truncations 退出
            if all(truncations):
                print(f"  ✓ 环境超时")
                break
            # --- 修复代码结束 ---

        print("  ✓ 自定义配置测试完成！\n")

        env.close()
        return True

    except Exception as e:
        print(f"  ❌ 错误: {e}")
        import traceback

        traceback.print_exc()
        return False


def example_8_plot_analysis():
    """示例8: 数据绘图分析"""
    print("\n" + "=" * 80)
    print("示例8: 数据绘图分析")
    print("=" * 80)

    try:
        print("  📌 创建环境与运行...")
        env = GridFactoryEnv()
        obs, info = env.reset()

        # 应用Monitor
        monitors = ["agv_metrics_monitor", "job_load_monitor_new"]
        wrappers = [MetricsMonitorFactory.raw_create(m) for m in monitors]
        env.add_metrics_wrapper(wrappers)

        coordinator = Coordinator()

        # 收集数据
        step_rewards = []
        episode_step = 0

        for step in range(80):
            actions = coordinator.decide(obs)
            obs, rewards, terminations, truncations, infos = env.step(actions)
            episode_step += 1

            avg_reward = float(np.mean(list(rewards.values()))) if rewards else 0
            step_rewards.append(avg_reward)

            if (step + 1) % 20 == 0:
                print(f"      - 执行了 {step + 1} 步")

            # --- 修复代码开始 ---
            # 1. 获取底层环境以检查任务状态
            real_env = env.unwrapped
            
            # 2. 判断任务是否全部完成
            if hasattr(real_env, 'job_all_done') and real_env.job_all_done():
                print(f"  ✓ 所有作业完成，在第 {step} 步结束")
                break
                
            # 3. 仅当确实超时才通过 truncations 退出
            if all(truncations):
                print(f"  ✓ 环境超时")
                break
            # --- 修复代码结束 ---

        # 绘制数据
        print("\n  📌 生成分析图表...")
        try:
            import matplotlib

            matplotlib.use("Agg")

            fig, axes = plt.subplots(1, 2, figsize=(12, 4))

            # 奖励随时间变化
            axes[0].plot(step_rewards, linewidth=2, color="steelblue")
            axes[0].set_title("Reward Over Steps")
            axes[0].set_xlabel("Step")
            axes[0].set_ylabel("Average Reward")
            axes[0].grid(True, alpha=0.3)

            # 奖励分布
            axes[1].hist(step_rewards, bins=20, color="coral", alpha=0.7)
            axes[1].set_title("Reward Distribution")
            axes[1].set_xlabel("Reward Value")
            axes[1].set_ylabel("Frequency")
            axes[1].grid(True, alpha=0.3, axis="y")

            plt.tight_layout()
            output_path = "/tmp/monitor_analysis.png"
            plt.savefig(output_path, dpi=100, bbox_inches="tight")
            plt.close()

            print(f"    ✓ 分析图已保存到: {output_path}")

        except ImportError:
            print("    ⚠️  matplotlib未安装，跳过绘图")

        print("  ✓ 数据绘图分析完成！\n")

        env.close()
        return True

    except Exception as e:
        print(f"  ❌ 错误: {e}")
        import traceback

        traceback.print_exc()
        return False


def main():
    """主函数 - 演示所有示例"""
    print("\n")
    print("╔" + "=" * 78 + "╗")
    print("║" + " " * 78 + "║")
    print("║" + "Monitor 测试框架 - 环境运行示例".center(78) + "║")
    print("║" + " " * 78 + "║")
    print("╚" + "=" * 78 + "╝")

    examples = [
        ("基础环境运行", example_1_basic_environment_run),
        ("单个Monitor详细分析", example_2_single_monitor_detailed),
        ("多Monitor同时运行", example_3_multiple_monitors),
        ("顺序测试不同Monitor", example_4_sequential_monitor_test),
        ("长时间运行与分析", example_5_long_run_with_analysis),
        ("Monitor对比分析", example_6_monitor_comparison),
        ("自定义Monitor配置", example_7_custom_config_test),
        ("数据绘图分析", example_8_plot_analysis),
    ]

    print("\n可用的示例:")
    for i, (name, _) in enumerate(examples, 1):
        print(f"  {i}. {name}")
    print(f"  0. 退出")

    while True:
        try:
            choice = input("\n请选择示例 (0-8): ").strip()

            if choice == "0":
                print("\n再见！\n")
                break

            idx = int(choice) - 1
            if 0 <= idx < len(examples):
                name, func = examples[idx]
                print(f"\n▶ 运行示例: {name}")
                func()
            else:
                print("❌ 无效选项，请输入 0-8\n")

        except ValueError:
            print("❌ 请输入有效的数字\n")
        except KeyboardInterrupt:
            print("\n\n再见！\n")
            break
        except Exception as e:
            print(f"\n❌ 错误: {e}\n")
            import traceback

            traceback.print_exc()


if __name__ == "__main__":
    main()