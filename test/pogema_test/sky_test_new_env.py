# 这里对新的环境与coordinator进行测试

# 这里对machine生成策略进行测试，查看是否成功实现不同的machine生成策略
from sky_executor.grid_factory.factory.grid_factory_env import (
    GridFactoryEnv,
)
from sky_executor.grid_factory.factory.Utils.pic_drawer import (
    draw_svg_with_machines_and_targets,
)
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import (
    Coordinator,
)

from sky_executor.grid_factory.factory.Metrics.MetricsMonitorFactory import (
    MetricsMonitorFactory,
)


def sky_test_new_env():
    """测试网格工厂环境"""
    print("=== 测试新的环境交互方式 ===")
    # 创建环境
    env = GridFactoryEnv()

    # 测试环境重置
    obs, info = env.reset()

    res = draw_svg_with_machines_and_targets(env.pogema_env, env.env_timeline)
    print(f"传入的机器的位置:{env.pogema_env.grid_config.possible_targets_xy}")

    job_time_wrapper = MetricsMonitorFactory.raw_create("job_time_monitor")
    job_load_wrapper = MetricsMonitorFactory.raw_create("job_load_monitor")
    job_due_wrapper = MetricsMonitorFactory.raw_create("job_due_monitor")
    stats_save_wrapper = MetricsMonitorFactory.raw_create("stats_save_monitor")
    env.add_metrics_wrapper(
        [job_time_wrapper, job_load_wrapper, job_due_wrapper, stats_save_wrapper]
    )

    env.show_jobs()

    coordinator = Coordinator()
    # 测试多次步进
    for i in range(30):
        # env.render()
        actions = coordinator.decide(obs)
        # env.show_actions(actions)
        # print(f"{env.pogema_env.grid.finishes_xy}")
        # env.show_jobs()

        obs, rewards, terminations, truncations, infos = env.step(actions)

        res = draw_svg_with_machines_and_targets(env.pogema_env, env.env_timeline)
        with open(f"temp{env.env_timeline}.svg", "w") as f:
            f.write(res)

    print(env.pogema_env.active_transfers)
    print(env.pogema_env.pending_transfers)
    print(env.pogema_env.transfers_to_assign)
    print()
    print(env.pogema_env.agv_current_task)
    print(env.pogema_env.agv_finished_tasks)
    print()
    print(env.pogema_env.activated_machines)
    print("\n=== 测试完成 ===")

    env.show_jobs()

    return True


if __name__ == "__main__":
    try:
        sky_test_new_env()
        print("\n🎉 所有测试通过！")

    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback

        traceback.print_exc()
