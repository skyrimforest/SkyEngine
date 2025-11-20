
# 测试路由层策略的基本功能
from sky_executor.grid_factory.factory.grid_factory_env.Component.RouteSolver.route_solver_factory import \
    RouteSolverFactory
from sky_executor.grid_factory.factory.grid_factory_env.grid_factory_env import (
    GridFactoryEnv,
)
from SkyEngine.sky_executor.grid_factory.factory.grid_factory_env.assign_env import (
    PogemaLifeLongWithAssign,
)   
# 没有实际运行，估计得再调一下，但是暂时应该没问题因为是之前自带的
def test_astar_agv_solver():
    env=GridFactoryEnv()
    route_solver = RouteSolverFactory.create("astar")
    print(route_solver)
    route_decision = route_solver.plan(env.pogema_env.grid.get_obstacles())
    print(route_decision)


def test_step():
    env=PogemaLifeLongWithAssign()
    env.task_step()
    
if __name__ == "__main__":
    test_astar_agv_solver()




