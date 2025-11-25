'''
@Project ：SkyEngine 
@File    ：job_solver_factory.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/11/4 23:09
'''

from sky_executor.grid_factory.factory.Metrics.BaseMetricsMonitor import BaseMetricsMonitor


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
