"""
@Project ：SkyEngine
@File    ：GridFactory.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/1/19 11:28
"""

import asyncio
import json
from typing import Optional, List
from pydantic import BaseModel

# Import base proxy class and ProxyFactory
from application.backend.core.BaseFactoryProxy import BaseFactoryProxy, ExecutionStatus
from application.backend.core.ProxyFactory import ProxyFactory

# Import factory components
from sky_executor.grid_factory.factory.grid_factory_env import GridFactoryEnv
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import (
    Coordinator,
)
from sky_executor.grid_factory.factory.Utils.structure import (
    MachineConfig,
    JobConfig,
)
from sky_executor.grid_factory.factory.Metrics.MetricsMonitorFactory import (
    MetricsMonitorFactory,
)
from sky_logs.logger import LOGGER


class FactoryConfig(BaseModel):
    """Factory configuration loaded from config file"""

    # Grid Configuration
    num_agents: int = 4
    grid_size: int = 8
    density: float = 0.1
    seed: int = 42
    max_episode_steps: int = 256
    obs_radius: int = 5
    on_target: str = "restart"
    random_target: bool = False

    # Machine Configuration
    num_machines: int = 8
    machine_strategy: str = "random"
    machine_zones: int = 4
    grid_spacing: int = 5
    noise: float = 1.0

    # Job Configuration
    num_jobs: int = 6
    min_ops_per_job: int = 2
    max_ops_per_job: int = 3
    min_proc_time: int = 2
    max_proc_time: int = 7
    machine_choices: int = 2

    # Solver Configuration
    job_solver: str = "greedy"
    route_solver: str = "astar"
    assigner: str = "random"

    # Execution Configuration
    step_interval: float = 1.5  # seconds between steps

    class Config:
        extra = "allow"


@ProxyFactory.register_proxy("grid_factory")
class GridFactoryProxy(BaseFactoryProxy):
    """
    Proxy service layer for managing GridFactory instances.

    Manages a single factory instance with async execution capability,
    providing control operations and real-time data streaming.
    """

    def __init__(self):
        # Configuration
        self.config: Optional[FactoryConfig] = None

        # Factory Components
        self.env: Optional[GridFactoryEnv] = None
        self.coordinator: Optional[Coordinator] = None

        # Execution State
        self._status: ExecutionStatus = ExecutionStatus.IDLE
        self._execution_task: Optional[asyncio.Task] = None
        self._stop_event: Optional[asyncio.Event] = None
        self._pause_event: Optional[asyncio.Event] = None
        self._current_step: int = 0

        # Data Streaming
        self._state_queue: Optional[asyncio.Queue] = None
        self._metrics_queue: Optional[asyncio.Queue] = None
        self._control_queue: Optional[asyncio.Queue] = None

        # Metrics (reserved interfaces)
        self._metrics_monitors: List = []
        self._metrics_output_dir: Optional[str] = None

        super().__init__()
        LOGGER.info("[GridFactoryProxy] Proxy initialized")

    # ==================== Configuration Methods ====================

    def set_config(self, config: FactoryConfig | dict | str):
        """
        Set factory configuration.

        Args:
            config: FactoryConfig object or dict
        """
        if isinstance(config, dict):
            # Load from dict
            self.config = FactoryConfig(**config)
        elif isinstance(config, FactoryConfig):
            # Direct assignment
            self.config = config
        else:
            raise ValueError(f"Invalid config type: {type(config)}")

        LOGGER.info(f"[GridFactoryProxy] Configuration set: {self.config}")

    # ==================== Lifecycle Methods ====================

    async def initialize(self):
        """Initialize factory environment and components"""
        if self.config is None:
            raise ValueError("Configuration not set. Call set_config() first.")

        LOGGER.info("[GridFactoryProxy] Initializing factory...")

        try:
            # Create GridConfig from config
            from pogema import GridConfig

            grid_config = GridConfig(
                num_agents=self.config.num_agents,
                size=self.config.grid_size,
                density=self.config.density,
                seed=self.config.seed,
                max_episode_steps=self.config.max_episode_steps,
                obs_radius=self.config.obs_radius,
                on_target=self.config.on_target,
            )

            # Create MachineConfig
            machine_config = MachineConfig(
                num_machines=self.config.num_machines,
                strategy=self.config.machine_strategy,
                seed=self.config.seed,
                zones=self.config.machine_zones,
                grid_spacing=self.config.grid_spacing,
                noise=self.config.noise,
            )

            # Create JobConfig
            job_config = JobConfig(
                num_jobs=self.config.num_jobs,
                min_ops_per_job=self.config.min_ops_per_job,
                max_ops_per_job=self.config.max_ops_per_job,
                min_proc_time=self.config.min_proc_time,
                max_proc_time=self.config.max_proc_time,
                machine_choices=self.config.machine_choices,
                total_machines=self.config.num_machines,
                seed=self.config.seed,
            )

            # Initialize factory environment
            self.env = GridFactoryEnv(
                grid_config=grid_config,
                machine_config=machine_config,
                job_config=job_config,
                random_target=self.config.random_target,
            )

            # Initialize coordinator with solvers
            self.coordinator = Coordinator(
                job_solver=self.config.job_solver,
                route_solver=self.config.route_solver,
                assigner=self.config.assigner,
            )

            # Initialize queues
            self._state_queue = asyncio.Queue(maxsize=100)
            self._metrics_queue = asyncio.Queue(maxsize=100)
            self._control_queue = asyncio.Queue(maxsize=100)

            # Initialize events
            self._stop_event = asyncio.Event()
            self._pause_event = asyncio.Event()
            self._pause_event.set()  # Initially not paused

            # Reset environment
            obs, info = self.env.reset(seed=self.config.seed)
            self._current_step = 0

            # Setup metrics monitors (reserved)
            self._setup_metrics_monitors()

            # Add metrics wrappers to environment
            if self._metrics_monitors:
                self.env.add_metrics_wrapper(self._metrics_monitors)

            self._status = ExecutionStatus.IDLE
            LOGGER.info("[GridFactoryProxy] Factory initialized successfully")

        except Exception as e:
            LOGGER.error(f"[GridFactoryProxy] Initialization failed: {e}")
            self._status = ExecutionStatus.ERROR
            raise

    async def cleanup(self):
        """Cleanup factory resources and stop execution"""
        LOGGER.info("[GridFactoryProxy] Cleaning up factory...")

        # Stop execution if running
        if self._status == ExecutionStatus.RUNNING:
            await self.stop()

        # Close queues
        if self._state_queue:
            while not self._state_queue.empty():
                try:
                    self._state_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break

        if self._metrics_queue:
            while not self._metrics_queue.empty():
                try:
                    self._metrics_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break

        if self._control_queue:
            while not self._control_queue.empty():
                try:
                    self._control_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break

        # Clear references
        self.env = None
        self.coordinator = None
        self._metrics_monitors = []

        self._status = ExecutionStatus.STOPPED
        LOGGER.info("[GridFactoryProxy] Factory cleaned up")

    # ==================== Control Methods ====================

    async def start(self):
        """Start/resume factory execution"""
        if self._status == ExecutionStatus.RUNNING:
            LOGGER.warning("[GridFactoryProxy] Factory already running")
            return

        if self.env is None:
            raise ValueError("Factory not initialized. Call initialize() first.")

        LOGGER.info("[GridFactoryProxy] Starting factory execution...")

        self._status = ExecutionStatus.RUNNING
        self._pause_event.set()

        # Start execution task
        if self._execution_task is None or self._execution_task.done():
            self._execution_task = asyncio.create_task(self._run_factory())

        # Push control status
        await self._push_control_status()
        LOGGER.info("[GridFactoryProxy] Factory execution started")

    async def pause(self):
        """Pause factory execution"""
        if self._status != ExecutionStatus.RUNNING:
            LOGGER.warning(
                f"[GridFactoryProxy] Cannot pause, current status: {self._status}"
            )
            return

        LOGGER.info("[GridFactoryProxy] Pausing factory execution...")
        self._status = ExecutionStatus.PAUSED
        self._pause_event.clear()

        # Push control status
        await self._push_control_status()
        LOGGER.info("[GridFactoryProxy] Factory execution paused")

    async def reset(self):
        """Reset factory to initial state"""
        LOGGER.info("[GridFactoryProxy] Resetting factory...")

        # Stop current execution
        if self._status == ExecutionStatus.RUNNING:
            await self.stop()

        # Reset environment
        if self.env:
            obs, info = self.env.reset(seed=self.config.seed)
            self._current_step = 0

        # Reset events
        if self._stop_event:
            self._stop_event.clear()
        if self._pause_event:
            self._pause_event.set()

        # Clear queues
        if self._state_queue:
            while not self._state_queue.empty():
                try:
                    self._state_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break

        self._status = ExecutionStatus.IDLE

        # Push control status
        await self._push_control_status()
        LOGGER.info("[GridFactoryProxy] Factory reset completed")

    async def stop(self):
        """Stop factory execution completely"""
        if self._status == ExecutionStatus.STOPPED:
            LOGGER.warning("[GridFactoryProxy] Factory already stopped")
            return

        LOGGER.info("[GridFactoryProxy] Stopping factory execution...")

        # Signal stop
        if self._stop_event:
            self._stop_event.set()

        # Wait for execution task to complete
        if self._execution_task and not self._execution_task.done():
            try:
                await asyncio.wait_for(self._execution_task, timeout=5.0)
            except asyncio.TimeoutError:
                LOGGER.warning("[GridFactoryProxy] Execution task timeout")
                self._execution_task.cancel()
                try:
                    await self._execution_task
                except asyncio.CancelledError:
                    pass

        self._status = ExecutionStatus.STOPPED
        self._execution_task = None

        # Push control status
        await self._push_control_status()
        LOGGER.info("[GridFactoryProxy] Factory execution stopped")

    # ==================== Execution Methods ====================

    async def _run_factory(self):
        """Main async factory execution loop"""
        LOGGER.info("[GridFactoryProxy] Factory execution loop started")

        try:
            while not self._stop_event.is_set():
                # Wait if paused
                if not self._pause_event.is_set():
                    LOGGER.info("[GridFactoryProxy] Waiting for resume...")
                    await self._pause_event.wait()

                if self._stop_event.is_set():
                    break

                # Execute single step
                await self._step_factory()

                # Wait for step interval
                try:
                    await asyncio.wait_for(
                        asyncio.sleep(self.config.step_interval),
                        timeout=self.config.step_interval,
                    )
                except asyncio.CancelledError:
                    break

        except asyncio.CancelledError:
            LOGGER.info("[GridFactoryProxy] Execution loop cancelled")
        except Exception as e:
            LOGGER.error(f"[GridFactoryProxy] Execution loop error: {e}")
            self._status = ExecutionStatus.ERROR
        finally:
            LOGGER.info("[GridFactoryProxy] Factory execution loop ended")

    async def _step_factory(self):
        """Execute single factory step"""
        if self.env is None or self.coordinator is None:
            LOGGER.warning("[GridFactoryProxy] Factory not initialized")
            return

        try:
            # Get current observation
            obs = {
                "job_observation": self.env.pogema_env.jobs,
                "task_observation": {
                    "pending_transfers": self.env.pogema_env.transfers_to_assign,
                    "machines": self.env.pogema_env.machines,
                    "agents": self.env.pogema_env.get_agv_info(),
                },
                "agent_observation": self.env.pogema_env,
            }

            # Get actions from coordinator
            actions = self.coordinator.decide(obs)

            # Step the environment
            observations, rewards, terminations, truncated, info = self.env.step(
                actions
            )

            # Update step counter
            self._current_step += 1

            # Collect metrics (reserved)
            self._collect_metrics()

            # Push state snapshot
            await self._push_state_snapshot(observations)

            # Check termination
            if all(terminations.values()) or all(truncated.values()):
                LOGGER.info(
                    f"[GridFactoryProxy] Factory completed at step {self._current_step}"
                )
                await self.stop()

        except Exception as e:
            LOGGER.error(f"[GridFactoryProxy] Step execution error: {e}")
            self._status = ExecutionStatus.ERROR
            await self._push_control_status()

    # ==================== Streaming Methods ====================

    async def get_state_events(self) -> list:
        """
        Get state events for SSE stream.
        
        Returns:
            List of tuples: [(event_type, data), ...]
            Returns 'grid_state' event with real-time factory state
        """
        snapshot = await self.get_state_snapshot()
        return [("grid_state", snapshot)]

    async def get_metrics_events(self) -> list:
        """
        Get metrics events for SSE stream.
        
        Returns:
            List of tuples: [(event_type, data), ...]
            Returns 'grid_metrics' event with real-time metrics
        """
        metrics = await self.get_metrics_snapshot()
        return [("grid_metrics", metrics)]

    async def get_control_events(self) -> list:
        """
        Get control events for SSE stream.
        
        Returns:
            List of tuples: [(event_type, data), ...]
            Returns 'command_response' event with control status
        """
        status = await self.get_control_status()
        return [("command_response", status)]

    async def get_state_snapshot(self) -> dict:
        """
        Get current factory state for SSE stream.
        优先从队列消费数据（保证不跳步），队列空时实时查询兜底

        Returns:
            Dictionary containing factory state
        """
        if self.env is None:
            return {"status": "no_factory"}

        # 策略：优先从队列取（FIFO顺序，不跳步）
        if self._state_queue and not self._state_queue.empty():
            try:
                # 从队列取出已推送的状态快照
                cached_snapshot = self._state_queue.get_nowait()
                return cached_snapshot
            except asyncio.QueueEmpty:
                pass  # 队列空，fallback到实时查询

        # Fallback：队列空时实时查询最新状态
        try:
            # 实时查询环境状态
            positions_xy = self.env.get_agent_positions()
            is_active = self.env.pogema_env.grid.is_active.tolist()

            # Get machines
            machines = []
            for m in self.env.pogema_env.machines:
                machines.append(
                    {
                        "id": m.id,
                        "location": m.location,
                        "status": "WORKING" if m.current_op else "IDLE",
                        "load": 100 if m.current_op else 0,
                    }
                )

            # Get active transfers
            active_transfers = []
            for task in self.env.pogema_env.active_transfers:
                active_transfers.append(
                    {
                        "job_id": task.job_id,
                        "op_id": task.op_id,
                        "source": task.source,
                        "destination": task.destination,
                    }
                )

            # Get jobs
            jobs = []
            for job in self.env.pogema_env.jobs:
                jobs.append(
                    {
                        "job_id": job.job_id,
                        "is_completed": job.is_completed,
                        "ops": [
                            {
                                "op_id": op.op_id,
                                "status": op.status,
                                "assigned_machine": op.assigned_machine,
                            }
                            for op in job.ops
                        ],
                    }
                )

            # Get AGVs
            agents = []
            for agv in self.env.pogema_env.get_agv_info():
                agents.append(
                    {
                        "id": agv.id,
                        "pos": agv.pos,
                        "current_task": (
                            {
                                "job_id": agv.current_task.job_id,
                                "op_id": agv.current_task.op_id,
                            }
                            if agv.current_task
                            else None
                        ),
                        "total_distance": agv.total_distance,
                    }
                )

            return {
                "timestamp": f"T+{self._current_step}",
                "grid_state": {
                    "positions_xy": positions_xy,
                    "is_active": is_active,
                },
                "machines": machines,
                "active_transfers": active_transfers,
                "jobs": jobs,
                "agents": agents,
            }
        except Exception as e:
            LOGGER.error(f"[GridFactoryProxy] Get state snapshot error: {e}")
            return {"status": "error", "message": str(e)}

    async def get_metrics_snapshot(self) -> dict:
        """
        Get current metrics for SSE stream (reserved).

        Returns:
            Dictionary containing factory metrics
        """
        if self.env is None:
            return {"status": "no_factory"}

        # Reserved interface for metrics collection
        # TODO: Integrate with MetricsMonitorFactory
        return {
            "step": self._current_step,
            "status": "reserved",
        }

    async def get_control_status(self) -> dict:
        """
        Get current control status.

        Returns:
            Dictionary containing control status
        """
        return {
            "status": self._status.value,
            "current_step": self._current_step,
            "total_steps": self.config.max_episode_steps if self.config else 0,
            "config": self.config.dict() if self.config else {},
        }

    async def _push_state_snapshot(self, observations: dict):
        """Push state snapshot to queue"""
        if self._state_queue:
            try:
                # 直接构建状态快照（避免递归调用 get_state_snapshot）
                state = await self._build_state_snapshot_direct()
                if not self._state_queue.full():
                    self._state_queue.put_nowait(state)
                else:
                    # 队列满时，丢弃最旧的数据
                    try:
                        self._state_queue.get_nowait()
                        self._state_queue.put_nowait(state)
                    except asyncio.QueueEmpty:
                        pass
            except Exception as e:
                LOGGER.error(f"[GridFactoryProxy] Failed to push state: {e}")

    async def _build_state_snapshot_direct(self) -> dict:
        """直接构建状态快照（不经过队列），供_push_state_snapshot使用"""
        # 实时查询环境状态
        positions_xy = self.env.get_agent_positions()
        is_active = self.env.pogema_env.grid.is_active.tolist()

        # Get machines
        machines = []
        for m in self.env.pogema_env.machines:
            machines.append(
                {
                    "id": m.id,
                    "location": m.location,
                    "status": "WORKING" if m.current_op else "IDLE",
                    "load": 100 if m.current_op else 0,
                }
            )

        # Get active transfers
        active_transfers = []
        for task in self.env.pogema_env.active_transfers:
            active_transfers.append(
                {
                    "job_id": task.job_id,
                    "op_id": task.op_id,
                    "source": task.source,
                    "destination": task.destination,
                }
            )

        # Get jobs
        jobs = []
        for job in self.env.pogema_env.jobs:
            jobs.append(
                {
                    "job_id": job.job_id,
                    "is_completed": job.is_completed,
                    "ops": [
                        {
                            "op_id": op.op_id,
                            "status": op.status,
                            "assigned_machine": op.assigned_machine,
                        }
                        for op in job.ops
                    ],
                }
            )

        # Get AGVs
        agents = []
        for agv in self.env.pogema_env.get_agv_info():
            agents.append(
                {
                    "id": agv.id,
                    "pos": agv.pos,
                    "current_task": (
                        {
                            "job_id": agv.current_task.job_id,
                            "op_id": agv.current_task.op_id,
                        }
                        if agv.current_task
                        else None
                    ),
                    "total_distance": agv.total_distance,
                }
            )

        return {
            "timestamp": f"T+{self._current_step}",
            "grid_state": {
                "positions_xy": positions_xy,
                "is_active": is_active,
            },
            "machines": machines,
            "active_transfers": active_transfers,
            "jobs": jobs,
            "agents": agents,
        }

    async def _push_control_status(self):
        """Push control status to queue"""
        if self._control_queue:
            try:
                status = await self.get_control_status()
                if not self._control_queue.full():
                    self._control_queue.put_nowait(status)
            except asyncio.QueueFull:
                # Drop oldest
                try:
                    self._control_queue.get_nowait()
                    self._control_queue.put_nowait(status)
                except asyncio.QueueEmpty:
                    pass

    # ==================== Metrics Interface (Reserved) ====================

    def _setup_metrics_monitors(self):
        """Setup metrics monitors (reserved for future implementation)"""
        # Integrate with MetricsMonitorFactory
        try:
            # Create metrics monitors using raw_create to avoid wrapper issues
            job_time_monitor = MetricsMonitorFactory.raw_create("job_time_monitor_new")
            job_load_monitor = MetricsMonitorFactory.raw_create("job_load_monitor_new")
            map_heat_monitor = MetricsMonitorFactory.raw_create("map_heat_monitor")

            self._metrics_monitors = [
                job_time_monitor,
                job_load_monitor,
                map_heat_monitor,
            ]

            LOGGER.info(
                f"[GridFactoryProxy] Setup {len(self._metrics_monitors)} metrics monitors"
            )
        except Exception as e:
            LOGGER.warning(f"[GridFactoryProxy] Failed to setup metrics monitors: {e}")
            self._metrics_monitors = []

    def _collect_metrics(self):
        """Collect metrics from factory (reserved)"""
        # Metrics are automatically collected by wrappers during env.step()
        # The monitors store data internally and can be accessed later
        pass

    def get_metrics_monitors(self) -> List:
        """Get metrics monitors for external access"""
        return self._metrics_monitors

    def set_metrics_output_dir(self, output_dir: str):
        """Set output directory for metrics visualization"""
        self._metrics_output_dir = output_dir

    # ==================== Utility Methods ====================

    @property
    def status(self) -> ExecutionStatus:
        """Get current execution status"""
        return self._status

    @property
    def current_step(self) -> int:
        """Get current step number"""
        return self._current_step

    def is_running(self) -> bool:
        """Check if factory is running"""
        return self._status == ExecutionStatus.RUNNING

    def is_paused(self) -> bool:
        """Check if factory is paused"""
        return self._status == ExecutionStatus.PAUSED

    def is_idle(self) -> bool:
        """Check if factory is idle"""
        return self._status == ExecutionStatus.IDLE


if __name__ == "__main__":
    # Simple test for GridFactoryProxy
    print("=== GridFactoryProxy Test ===")

    async def test():
        # Create proxy
        proxy = GridFactoryProxy()
        print(f"Created GridFactoryProxy, status: {proxy.status}")

        # Set config
        config = FactoryConfig(
            num_agents=4,
            grid_size=8,
            num_machines=4,
            num_jobs=3,
            step_interval=0.5,
        )
        proxy.set_config(config)
        print(f"Config set: {proxy.config}")

        # Initialize
        await proxy.initialize()
        print(f"Initialized, status: {proxy.status}")

        # Get state snapshot
        state = await proxy.get_state_snapshot()
        print(f"State snapshot keys: {list(state.keys())}")

        # Cleanup
        await proxy.cleanup()
        print(f"Cleaned up, status: {proxy.status}")
        print("GridFactoryProxy test passed!")

    asyncio.run(test())
