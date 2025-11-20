# 测试assign层智能体的基本功能
from sky_executor.grid_factory.factory.grid_factory_env.Component.Assigner.assigner_factory import AssignerFactory
from sky_executor.grid_factory.factory.grid_factory_env.Utils.structure import RoutingTask
from sky_executor.grid_factory.factory.grid_factory_env.grid_factory_env import (
    GridFactoryEnv,
)
from SkyEngine.sky_executor.grid_factory.factory.grid_factory_env.assign_env import (
    PogemaLifeLongWithAssign,
)

env = GridFactoryEnv()
env.reset()
assigner = AssignerFactory.create("random")
machines = env.initialize_machine_env()
jobs = env.initialize_job_env()
available_machines = [m for m in machines if m.current_op is None]

all_tasks = []
pending_transfers_all = [
    [],
    [],
    [
        RoutingTask(task_id=0, job_id=5, op_id=1, source=(1, 0), destination=(5, 0), candidate_machines=[5],
                    ready_time=2.0),
        RoutingTask(task_id=1, job_id=0, op_id=1, source=(4, 0), destination=(2, 0), candidate_machines=[2],
                    ready_time=2.0),
    ],
    [
        RoutingTask(task_id=3, job_id=4, op_id=1, source=(6, 0), destination=(1, 0), candidate_machines=[1],
                    ready_time=3.0),
        RoutingTask(task_id=4, job_id=2, op_id=1, source=(3, 0), destination=(0, 0), candidate_machines=[0],
                    ready_time=3.0),
    ],
    [
        RoutingTask(task_id=2, job_id=5, op_id=2, source=(5, 0), destination=(4, 0), candidate_machines=[4],
                    ready_time=4.0)
    ],
    [], [], [], [], [],
    [
        RoutingTask(task_id=6, job_id=3, op_id=1, source=(6, 0), destination=(4, 0), candidate_machines=[4],
                    ready_time=10.0)
    ],
    [], [], [],
    [
        RoutingTask(task_id=5, job_id=1, op_id=1, source=(1, 0), destination=(0, 0), candidate_machines=[0],
                    ready_time=14.0)
    ],
]
actions = {"assignments": {}, "pending_transfers": []}


def test_random_assigner():
    global actions
    # 如果没有分配，最终会堆积在'pending_transfers'中
    for i in range(15):
        last_step_transfers = actions["pending_transfers"]
        all_new_requests = pending_transfers_all[i]
        candidate_transfers = last_step_transfers + all_new_requests
        actions = assigner.plan({
            "machines": available_machines,
            "agents": env.pogema_env.get_agv_info(),
            "pending_transfers": candidate_transfers
        })
        print(actions)

    assert len(actions["pending_transfers"]) == 7  # 7个任务没有被分配


def test_random_assign_task():
    global actions
    # 如果分配
    for i in range(15):
        last_step_transfers = actions["pending_transfers"]
        all_new_requests = pending_transfers_all[i]
        candidate_transfers = last_step_transfers + all_new_requests
        for agent_idx in range(len(env.pogema_env.agv_current_task)):
            env.pogema_env.agv_current_task[agent_idx] = actions.get("assignments").get(agent_idx) if \
            env.pogema_env.agv_current_task[agent_idx] is None else env.pogema_env.agv_current_task[agent_idx]
        actions = assigner.plan({
            "machines": available_machines,
            "agents": env.pogema_env.get_agv_info(),
            "pending_transfers": candidate_transfers
        })


def test_task_step():
    env = PogemaLifeLongWithAssign()
    env.task_step()


if __name__ == "__main__":
    # test_random_assigner()
    test_random_assign_task()
