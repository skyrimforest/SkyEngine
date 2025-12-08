## __Assigner Factory (AssignerFactory)__

__注册名称:__

- `greedy` - GreedyNearestAssigner (贪心最近分配器)
- `random` - RandomAssigner (随机分配器)
- `load_balance` - LoadBalanceAssigner (负载均衡分配器)
- `least_congestion` - (最少拥堵分配器)
- `nearest` - (最近分配器)

## __JobSolver Factory (JobSolverFactory)__

__注册名称:__

- `greedy` - GreedyJobSolver (贪心作业调度器)
- `best` - OptimalORToolsJobSolver (最优OR-Tools调度器)
- `priority` - (优先级调度器)
- `duel` - (对决调度器)
- `transformer` - (Transformer调度器)

## __RouteSolver Factory (RouteSolverFactory)__

__注册名称:__

- `astar` - AStarRouteSolver (A*路径规划器)
- `greedy` - GreedyRouteSolver (贪心路径规划器)
- `instant` - (即时路径规划器)

## __Coordinator__

Coordinator类不使用工厂模式注册，而是直接实例化其他三个组件的组合，默认使用：

- JobSolver: "greedy"
- RouteSolver: "astar"
- Assigner: "random"

## __工厂模式特点__

所有三个主要工厂类都采用相同的注册机制：

1. __装饰器注册__: `@Factory.register_solver("name")`
2. __显式注册__: `Factory.register("name", Class)`
3. __统一接口__: 都提供 `create()` 和 `available()` 方法
4. __大小写不敏感__: 注册名称统一转换为小写处理

每个组件都继承自对应的模板基类（TemplateAssigner, JobSolver, RouteSolver），确保接口一致性。
