

# 测试assign层智能体的基本功能
from sky_executor.grid_factory.factory.grid_factory_env.Component.Assigner.assigner_factory import AssignerFactory

from sky_executor.grid_factory.factory.grid_factory_env.grid_factory_env import (
    GridFactoryEnv,
)
from sky_executor.grid_factory.factory.grid_factory_env.Utils.assign_env import (
    PogemaLifeLongWithAssign,
)   


def test_random_assigner():
    env=GridFactoryEnv()
    assigner = AssignerFactory.create("random")

    pending_transfers_all = [
        
    ]
    
    """
    随机任务分配器
    -------------------
    输入:
        obs: 环境观测信息，包括：
            {
                "pending_transfers": list[RoutingTask],
                "machines": list[Machine],
                "agents": list[AGV],  # 每个AGV对象至少应有 id 或 agv_id 字段
            }

    输出:
        assignments: list[dict]
            [
                {
                    "agv_id": int,
                    "task": RoutingTask 或 None
                },
            ]
        pending_transfers:list[RoutingTask]
    """
    
    for i in range(15):
        print(assigner.plan({
                "jobs": init_jobs,
                "machines": init_machines,
            }))

def test_task_step():
    env=PogemaLifeLongWithAssign()
    env.task_step()


if __name__ == "__main__":
    test_random_assigner()






