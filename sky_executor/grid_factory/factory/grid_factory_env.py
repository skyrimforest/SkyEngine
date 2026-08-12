"""
@Project ：SkyEngine
@File    ：grid_factory_env.py
@IDE     ：PyCharm
@Author  ：Skyrim
@Date    ：2025/1/15 10:00
"""

from typing import Any, Callable, List, Tuple, Optional
from copy import deepcopy
import random

import numpy as np

from pettingzoo import ParallelEnv
from pogema.grid import Grid
from pogema import GridConfig, AnimationMonitor

from sky_executor.grid_factory.factory.Utils.structure import (
    MachineConfig,
    JobConfig,
)

from sky_executor.grid_factory.factory.assign_env import (
    PogemaLifeLongWithAssign,
)
from sky_executor.grid_factory.factory.Utils.machine import (
    generate_machines,
)
from sky_executor.grid_factory.factory.Utils.job import generate_jobs
from sky_executor.grid_factory.factory.Metrics.hub import MetricsHub
from sky_executor.grid_factory.factory.Events import ExceptionInjector
from sky_executor.grid_factory.factory.snapshot import (
    apply_exogenous_tape as _apply_exogenous_tape,
    snapshot_hash as _snapshot_hash,
    validate_snapshot,
)
from sky_logs.logger import LOGGER


class GridFactoryEnv(ParallelEnv):
    """
    基于Pogema的网格工厂环境

    功能特性:
    1. 使用Pogema作为底层网格环境
    2. 支持多智能体路径规划
    3. 集成事件系统和回调机制
    4. 支持工厂任务调度

    注意环境reset之后才能有grid相关结构
    """

    metadata = {"render_modes": ["human"], "name": "grid_factory_env"}
    STATE_SCHEMA_VERSION = "skycausal.counterfactual-state.v1"

    def __init__(
        self,
        grid_config: Optional[GridConfig] = None,
        machine_config: Optional[MachineConfig] = None,
        job_config: Optional[JobConfig] = None,
        random_target=False,
        metrics_mode: str = 'rl',
        exception_config: Optional[dict] = None,
        processing_time_config: Optional[dict] = None,
    ):
        """
        初始化网格工厂环境
        Args:
            grid_config: Pogema网格配置
            agent: 智能体实例
            env_config: 环境配置
        """
        super().__init__()

        # 环境状态
        self.env_timeline = 0  # 离散化的环境时间

        # Pogema环境
        self.pogema_env: PogemaLifeLongWithAssign | None = None
        self.grid_config = grid_config or self._create_default_grid_config()

        # 机器组件 也就是路由的起始点和终止点
        self.machine_config = machine_config or self._create_default_machine_config()

        # 任务组件
        self.job_config = job_config or self._create_default_job_config()
        self.processing_time_config = processing_time_config
        self._random_target = bool(random_target)
        self._metrics_mode = str(metrics_mode)
        self._runtime_snapshot_state: dict = {}

        # 动画保存路径
        self.initialize_pogema_env(random_target)
        self.init_machines = self.initialize_machine_env()
        self.init_jobs = self.initialize_job_env()

        # 统一指标收集器
        self.metrics_hub = MetricsHub(self, mode=metrics_mode)

        # 异常注入器。未提供 exception_config 时默认关闭。
        self.exception_injector = ExceptionInjector.from_env(exception_config)

    def _create_default_grid_config(self) -> GridConfig:
        """创建默认的网格配置"""
        return GridConfig(
            num_agents=4,
            size=8,
            density=0.1,
            seed=42,
            max_episode_steps=256,
            obs_radius=5,
            on_target="restart",
        )

    def _create_default_machine_config(self):
        """创建默认的机器配置"""
        return MachineConfig(
            num_machines=8,
            strategy="random",
            seed=42,
            zones=4,
            grid_spacing=5,
            noise=1.0,
        )

    def _create_default_job_config(self):
        """创建默认的任务配置"""
        return JobConfig(
            num_jobs=6,
            min_ops_per_job=2,
            max_ops_per_job=3,
            min_proc_time=2,
            max_proc_time=7,
            machine_choices=2,
            total_machines=self.machine_config.num_machines,
            seed=42,
        )

    @property
    def machine_possible_positions(self):
        return self.grid_config.possible_targets_xy

    @property
    def current_targets(self):
        return self.pogema_env.grid.finishes_xy

    def initialize_machine_env(self):
        grid: Grid = Grid(grid_config=self.grid_config)
        grid.get_obstacles()
        machines = generate_machines(grid.get_obstacles(), self.machine_config)
        self.grid_config.possible_targets_xy = [m.location for m in machines]
        return machines

    def initialize_pogema_env(self, random_target=False):
        """初始化Pogema环境"""
        # 创建Pogema环境
        self.pogema_env = PogemaLifeLongWithAssign(
            grid_config=self.grid_config,
            random_target=random_target,
            processing_time_config=self.processing_time_config,
        )
        # 添加包装器
        self.pogema_env = AnimationMonitor(self.pogema_env)
        LOGGER.info(
            f"[GridFactoryEnv] Pogema环境初始化成功，智能体数量: {self.grid_config.num_agents}"
        )

    def initialize_job_env(self):
        """
        初始化 Job 层任务系统：
        1. 创建机器和 Job
        2. 调用调度器生成加工计划
        3. 存储初始调度结果
        """
        LOGGER.info("[GridFactoryEnv] 初始化 Job 层任务...")

        # self.job_config = self._create_default_job_config()
        jobs = generate_jobs(self.job_config)

        return jobs

    def set_env_timeline(self, env_timeline: int):
        """设置环境时间线"""
        self.env_timeline = env_timeline

    def show_actions(self, actions):
        from sky_executor.grid_factory.factory.Utils.pic_drawer import pretty_print_step

        pretty_print_step(self.env_timeline, actions)

    def show_jobs(
        self,
    ):
        from sky_executor.grid_factory.factory.Utils.pic_drawer import pretty_print_jobs

        pretty_print_jobs(self.pogema_env.jobs)

    def step(self, actions=None):
        self.env_timeline += 1

        (
            job_actions,
            task_actions,
            agent_actions,
        ) = self.unpack_input(actions)

        with self.exception_injector.step_context(self, agent_actions) as patched_agent_actions:
            j_obs, j_reward, j_terminated, j_truncated, j_info = self.pogema_env.job_step(
                job_actions
            )
            t_obs, t_reward, t_terminated, t_truncated, t_info = self.pogema_env.task_step(
                task_actions
            )
            a_obs, a_reward, a_terminated, a_truncated, a_info = self.pogema_env.step(
                patched_agent_actions
            )

        # task_step runs before physical movement, so refresh all position- and
        # event-sensitive task fields after the agent step. Without this,
        # assigners and liveness fallbacks plan from one-frame-old AGV positions.
        if isinstance(t_obs, dict):
            t_obs["agents"] = self.pogema_env.get_agv_info()
            t_obs["machines"] = self.pogema_env.machines
            t_obs["pending_transfers"] = self.pogema_env.transfers_to_assign
            t_obs["buffered_tasks"] = self.pogema_env.buffered_tasks
            t_obs["transfers_to_assign"] = (
                self.pogema_env.transfers_to_assign
            )
            t_obs["active_transfers"] = self.pogema_env.active_transfers
            t_obs["env_timeline"] = self.pogema_env.env_timeline
            t_obs["machine_process_time"] = dict(
                self.pogema_env.machine_process_time
            )
            t_obs["obstacle_grid"] = self.pogema_env.grid.obstacles
            self.exception_injector.enrich_task_observation(
                t_obs,
                self.pogema_env,
            )

        # 合并输出
        observations, rewards, terminations, truncated, info = self.pack_output(
            [j_obs, j_reward, j_terminated, j_truncated, j_info],
            [t_obs, t_reward, t_terminated, t_truncated, t_info],
            [a_obs, a_reward, a_terminated, a_truncated, a_info],
        )

        # 统一指标收集 + reward 注入
        observations, rewards, terminations, truncated, info = \
            self.metrics_hub.on_step_end(observations, rewards, terminations, truncated, info)

        return observations, rewards, terminations, truncated, info

    def reset(self, seed=None):
        LOGGER.info("[GridFactoryEnv] 重置环境")

        self.set_env_timeline(0)
        self.metrics_hub.on_episode_start()
        # --- 重置 Pogema 相关 ---
        a_observations, a_infos = self.pogema_env.reset(seed=seed)

        # --- 重置任务相关，使用可能位置 ---
        t_observations, t_infos = self.pogema_env.machine_reset(self.init_machines)

        # --- 重置任务相关，使用任务列表 ---
        j_observations, j_infos = self.pogema_env.job_reset(self.init_jobs)

        self.exception_injector.reset(self)

        # --- 打包输出 ---
        _obs, _rwd, _term, _trunc, info = self.pack_output(
            [j_observations, j_infos],
            [t_observations, t_infos],
            [a_observations, a_infos],
        )

        # reset and step must expose the same task-observation schema.
        return self.observe(), info

    def render(self):
        """渲染环境"""
        self.pogema_env.render()

    # ---------- 获取器方法 ----------
    def get_jobs(self) -> List:
        """获取作业列表"""
        return self.pogema_env.jobs

    def job_all_done(self):
        return self.pogema_env.job_all_done()

    def get_machines(self) -> List:
        """获取机器列表"""
        return self.pogema_env.machines

    def get_agents(self) -> List:
        """获取AGV列表"""
        return self.agents

    def get_agent_positions(self) -> List[Tuple[int, int]]:
        """获取智能体位置"""
        return self.pogema_env.grid.get_agents_xy()

    def get_agent_targets(self) -> List[Tuple[int, int]]:
        """获取智能体目标"""
        return self.pogema_env.grid.finishes_xy

    def observe(self) -> dict:
        """Rebuild the public observation without advancing the environment."""
        penv = self.pogema_env
        job_observation = {
            "jobs": penv.jobs,
            "machines": penv.machines,
        }
        task_observation = {
            "machines": penv.machines,
            "pending_transfers": penv.transfers_to_assign,
            "buffered_tasks": penv.buffered_tasks,
            "transfers_to_assign": penv.transfers_to_assign,
            "active_transfers": penv.active_transfers,
            "agents": penv.get_agv_info(),
            "env_timeline": penv.env_timeline,
            "machine_process_time": dict(penv.machine_process_time),
            "obstacle_grid": penv.grid.obstacles,
            "grid_height": penv.grid.obstacles.shape[0],
            "grid_width": penv.grid.obstacles.shape[1],
        }
        previous_metrics = self.metrics_hub.get_latest()
        if previous_metrics:
            task_observation["prev_metrics"] = previous_metrics
        self.exception_injector.enrich_task_observation(
            task_observation,
            penv,
        )
        observation_source = penv
        while hasattr(observation_source, "env"):
            observation_source = observation_source.env
        agent_observation = object.__getattribute__(
            observation_source,
            "_obs",
        )()
        return {
            "job_observation": job_observation,
            "task_observation": task_observation,
            "agent_observation": agent_observation,
        }

    def get_state(self, coordinator=None) -> dict:
        """Capture a complete branch point for paired counterfactual rollout."""
        state = {
            "schema_version": self.STATE_SCHEMA_VERSION,
            "env_timeline": self.env_timeline,
            "pogema_env": self.pogema_env.get_state(),
            "exception_injector": self.exception_injector.get_state(),
            "metrics_hub": self.metrics_hub.get_state(),
            "python_random_state": random.getstate(),
            "numpy_random_state": np.random.get_state(),
            "animation_history": deepcopy(
                getattr(self.pogema_env, "history", None)
            ),
            "coordinator": (
                coordinator.get_state()
                if coordinator is not None
                else None
            ),
            "runtime_state": deepcopy(self._runtime_snapshot_state),
        }
        return deepcopy(state)

    def set_state(self, state: dict, coordinator=None) -> None:
        """Restore a state captured by :meth:`get_state`."""
        if state.get("schema_version") != self.STATE_SCHEMA_VERSION:
            raise ValueError(
                "Unsupported environment state schema: "
                f"{state.get('schema_version')!r}"
            )
        restored = deepcopy(state)
        self.env_timeline = int(restored["env_timeline"])
        self.pogema_env.set_state(restored["pogema_env"])
        self.exception_injector.set_state(
            restored["exception_injector"],
            self.pogema_env,
        )
        self.metrics_hub.set_state(restored["metrics_hub"])
        self._runtime_snapshot_state = deepcopy(
            restored.get("runtime_state", {})
        )
        if (
            coordinator is not None
            and restored.get("coordinator") is not None
        ):
            coordinator.set_state(restored["coordinator"])
        if restored.get("animation_history") is not None:
            self.pogema_env.history = restored["animation_history"]
        random.setstate(restored["python_random_state"])
        np.random.set_state(restored["numpy_random_state"])

    def export_snapshot(
        self,
        coordinator=None,
        *,
        runtime_state: Optional[dict] = None,
    ) -> dict:
        """Export a validated branch point without advancing physical time."""
        snapshot = self.get_state(coordinator=coordinator)
        if runtime_state is not None:
            snapshot["runtime_state"] = deepcopy(runtime_state)
        validate_snapshot(snapshot)
        return snapshot

    def import_snapshot(self, snapshot: dict, coordinator=None) -> dict:
        """Restore a snapshot and return the observation at that exact state."""
        validate_snapshot(snapshot)
        self.set_state(snapshot, coordinator=coordinator)
        return self.observe()

    def snapshot_hash(
        self,
        snapshot: Optional[dict] = None,
        coordinator=None,
    ) -> str:
        target = (
            snapshot
            if snapshot is not None
            else self.export_snapshot(coordinator=coordinator)
        )
        return _snapshot_hash(target)

    def apply_exogenous_tape(self, tape):
        """Install an action-independent future event and duration tape."""
        return _apply_exogenous_tape(self, tape)

    def clone_from_snapshot(self, snapshot: dict, coordinator=None):
        """Create a separate environment instance at the supplied branch point.

        ``coordinator`` is an independently constructed target coordinator.
        Its component state is restored when the snapshot contains one.
        """
        validate_snapshot(snapshot)
        clone = type(self)(
            grid_config=deepcopy(self.grid_config),
            machine_config=deepcopy(self.machine_config),
            job_config=deepcopy(self.job_config),
            random_target=self._random_target,
            metrics_mode=self._metrics_mode,
            exception_config=deepcopy(self.exception_injector.config),
            processing_time_config=deepcopy(self.processing_time_config),
        )
        clone.reset()
        clone.import_snapshot(snapshot, coordinator=coordinator)
        return clone

    def set_exogenous_seed(self, seed: int) -> None:
        """Reset only future disruption and processing-time random streams."""
        self.exception_injector.set_exogenous_seed(int(seed))
        self.pogema_env.processing_time_sampler.set_exogenous_seed(
            int(seed) + 1
        )

    def fork(
        self,
        state: dict,
        intervention: Optional[dict | Callable] = None,
        exogenous_seed: Optional[int] = None,
        exogenous_tape=None,
        coordinator=None,
    ) -> tuple[dict, dict]:
        """Restore a branch point and optionally apply one intervention.

        Branches are executed sequentially on the same environment instance.
        Calling ``fork`` again with the same state removes all effects of the
        previous branch.
        """
        if exogenous_seed is not None and exogenous_tape is not None:
            raise ValueError(
                "exogenous_seed and exogenous_tape are mutually exclusive"
            )
        self.import_snapshot(state, coordinator=coordinator)
        if exogenous_seed is not None:
            self.set_exogenous_seed(exogenous_seed)
        normalized_tape = None
        if exogenous_tape is not None:
            normalized_tape = self.apply_exogenous_tape(exogenous_tape)

        intervention_result: Any = None
        if callable(intervention):
            intervention_result = intervention(self, coordinator)
        elif intervention is not None:
            if not isinstance(intervention, dict):
                raise TypeError("intervention must be a dict, callable, or None")
            intervention_result = self.exception_injector.inject_manual(
                self.pogema_env,
                self.env_timeline,
                intervention,
            )
        return self.observe(), {
            "state_schema_version": self.STATE_SCHEMA_VERSION,
            "exogenous_seed": exogenous_seed,
            "exogenous_tape_hash": (
                normalized_tape.digest
                if normalized_tape is not None
                else None
            ),
            "intervention_result": intervention_result,
        }

    def unpack_input(self, actions):
        """将输入的 actions 拆分为机器与智能体两部分"""
        # 假设 self.input_actions 是外部传入的总动作字典
        job_actions = actions.get("job_actions", {})
        task_actions = actions.get("assign_actions", {})
        agent_actions = actions.get("agent_actions", {})
        return (
            job_actions,
            task_actions,
            agent_actions,
        )

    def pack_output(self, job_info, task_info, agent_info):
        """动态合并 job 和 agent 输出"""

        def unpack(info):
            """支持 (obs, reward, term, trunc, info) 或 (obs, info)"""
            if len(info) == 5:
                obs, reward, term, trunc, inf = info
            elif len(info) == 2:
                obs, inf = info
                reward, term, trunc = {}, {}, {}
            else:
                raise ValueError(f"Unexpected tuple length: {len(info)}")
            return obs, reward, term, trunc, inf

        j_obs, j_reward, j_term, j_trunc, j_info = unpack(job_info)
        t_obs, t_reward, t_term, t_trunc, t_info = unpack(task_info)
        a_obs, a_reward, a_term, a_trunc, a_info = unpack(agent_info)

        # 提取 job_done 布尔值 — job_step 返回 {"job_done": bool}，需要解包
        job_done = j_term.get("job_done", False) if isinstance(j_term, dict) else j_term

        # 合并为标准输出结构
        observations = {
            "job_observation": j_obs,
            "task_observation": t_obs,
            "agent_observation": a_obs,
        }

        # 将上一步 Metrics 注入 task_observation，供 FeatureExtractor 使用
        prev_metrics = self.metrics_hub.get_latest()
        if prev_metrics and isinstance(t_obs, dict):
            t_obs["prev_metrics"] = prev_metrics

        if isinstance(t_obs, dict):
            self.exception_injector.enrich_task_observation(t_obs, self.pogema_env)

        rewards = {
            "job_reward": j_reward,
            "task_reward": t_reward,
            "agent_reward": a_reward,
        }
        terminations = {
            "job_done": job_done,
            "task_done": t_term,
            "agent_done": a_term,
        }
        truncations = {
            "job_truncated": j_trunc,
            "task_truncated": t_trunc,
            "agent_truncated": a_trunc,
        }
        infos = {
            "job_info": j_info,
            "task_info": t_info,
            "agent_info": a_info,
        }
        infos["events"] = self.exception_injector.get_step_events()
        infos["event_metrics"] = self.exception_injector.get_metrics()
        infos.update(self.exception_injector.get_epochs(self.pogema_env))

        return observations, rewards, terminations, truncations, infos
