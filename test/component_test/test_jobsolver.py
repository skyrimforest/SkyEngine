
# 测试job层智能体的基本功能

from sky_executor.grid_factory.factory.grid_factory_env.Component.JobSolver.job_solver_factory import JobSolverFactory
from sky_executor.grid_factory.factory.grid_factory_env.grid_factory_env import (
    GridFactoryEnv,
)
from SkyEngine.sky_executor.grid_factory.factory.grid_factory_env.assign_env import (
    PogemaLifeLongWithAssign,
)   


def test_greedy_job_solver():
    # 按时序输出运行结果,包括所有的operation
    env=GridFactoryEnv()
    job_solver = JobSolverFactory.create("greedy")
    init_machines = env.initialize_machine_env()
    init_jobs = env.initialize_job_env()

    for i in range(15):
        print(job_solver.plan({
                "jobs": init_jobs,
                "machines": init_machines,
            }))

def test_job_step():
    env=PogemaLifeLongWithAssign()
    env.task_step()

if __name__ == "__main__":
    test_greedy_job_solver()

