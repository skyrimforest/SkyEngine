"""
@Project ：SkyEngine
@File    ：PacketFactoryProxy.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/1/20 10:00
"""

import asyncio
import json
from typing import Optional, List
from pydantic import BaseModel

# Import base proxy class and ProxyFactory
from application.backend.core.BaseFactoryProxy import BaseFactoryProxy, ExecutionStatus
from application.backend.core.ProxyFactory import ProxyFactory

# Import factory components
from sky_logs.logger import LOGGER


class PacketFactoryConfig(BaseModel):
    """Factory configuration for PacketFactory"""

    # Packet Configuration
    num_packets: int = 10
    packet_size: int = 100
    packet_timeout: float = 30.0
    max_retries: int = 3

    # Processing Configuration
    num_processors: int = 4
    processing_strategy: str = "fifo"
    queue_size: int = 50

    # Execution Configuration
    step_interval: float = 0.5  # seconds between steps

    class Config:
        extra = "allow"


@ProxyFactory.register_proxy("packet_factory")
class PacketFactoryProxy(BaseFactoryProxy):
    """
    Proxy service layer for managing PacketFactory instances.

    Manages a single factory instance with async execution capability,
    providing control operations and real-time data streaming.
    """

    def __init__(self):
        # Configuration
        self.config: Optional[PacketFactoryConfig] = None

        # Factory Components
        self.factory: Optional[object] = None
        self.processor: Optional[object] = None

        # Execution State
        self._status: ExecutionStatus = ExecutionStatus.IDLE
        self._execution_task: Optional[asyncio.Task] = None
        self._stop_event: Optional[asyncio.Event] = None
        self._pause_event: Optional[asyncio.Event] = None
        self._current_step: int = 0
        self._total_steps: int = 0

        # Data Streaming
        self._state_queue: Optional[asyncio.Queue] = None
        self._metrics_queue: Optional[asyncio.Queue] = None
        self._control_queue: Optional[asyncio.Queue] = None

        # Metrics (reserved interfaces)
        self._metrics_monitors: List = []
        self._metrics_output_dir: Optional[str] = None

        super().__init__()
        LOGGER.info("[PacketFactoryProxy] Proxy initialized")

    # ==================== Configuration Methods ====================

    def set_config(self, config: PacketFactoryConfig | dict | str):
        """
        Set factory configuration.

        Args:
            config: PacketFactoryConfig object, dict, or path to config file
        """
        if isinstance(config, str):
            # Load from file
            self.config = self._load_config_from_file(config)
        elif isinstance(config, dict):
            # Load from dict
            self.config = PacketFactoryConfig(**config)
        elif isinstance(config, PacketFactoryConfig):
            # Direct assignment
            self.config = config
        else:
            raise ValueError(f"Invalid config type: {type(config)}")

        LOGGER.info(f"[PacketFactoryProxy] Configuration set: {self.config}")

    @staticmethod
    def _load_config_from_file(config_path: str) -> PacketFactoryConfig:
        """
        Load factory configuration from YAML/JSON file.

        Args:
            config_path: Path to configuration file

        Returns:
            PacketFactoryConfig object
        """
        from pathlib import Path

        file_path = Path(config_path)
        if not file_path.exists():
            # Try relative to project root
            project_root = Path(__file__).parent.parent.parent.parent
            file_path = project_root / config_path

        if not file_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        file_ext = file_path.suffix.lower()

        if file_ext in [".yaml", ".yml"]:
            import yaml

            with open(file_path, "r", encoding="utf-8") as f:
                config_dict = yaml.safe_load(f)
        elif file_ext == ".json":
            with open(file_path, "r", encoding="utf-8") as f:
                config_dict = json.load(f)
        else:
            raise ValueError(f"Unsupported config file format: {file_ext}")

        LOGGER.info(f"[PacketFactoryProxy] Loaded config from {file_path}")
        return PacketFactoryConfig(**config_dict)

    # ==================== Lifecycle Methods ====================

    async def initialize(self):
        """Initialize factory environment and components"""
        if self.config is None:
            raise ValueError("Configuration not set. Call set_config() first.")

        LOGGER.info("[PacketFactoryProxy] Initializing factory...")

        try:
            # Initialize factory components
            # TODO: Initialize PacketFactory instance

            # Initialize queues
            self._state_queue = asyncio.Queue(maxsize=100)
            self._metrics_queue = asyncio.Queue(maxsize=100)
            self._control_queue = asyncio.Queue(maxsize=100)

            # Initialize events
            self._stop_event = asyncio.Event()
            self._pause_event = asyncio.Event()
            self._pause_event.set()  # Initially not paused

            # Reset state
            self._current_step = 0
            self._total_steps = 0

            # Setup metrics monitors (reserved)
            self._setup_metrics_monitors()

            self._status = ExecutionStatus.IDLE
            LOGGER.info("[PacketFactoryProxy] Factory initialized successfully")

        except Exception as e:
            self._status = ExecutionStatus.ERROR
            LOGGER.error(f"[PacketFactoryProxy] Initialization failed: {e}")
            raise

    async def cleanup(self):
        """Cleanup factory resources and stop execution"""
        LOGGER.info("[PacketFactoryProxy] Cleaning up factory...")

        try:
            # Stop execution if running
            if self._status in [ExecutionStatus.RUNNING, ExecutionStatus.PAUSED]:
                await self.stop()

            # Clean up factory components
            # TODO: Cleanup factory instance

            # Close queues
            if self._state_queue:
                self._state_queue = None
            if self._metrics_queue:
                self._metrics_queue = None
            if self._control_queue:
                self._control_queue = None

            self._status = ExecutionStatus.IDLE
            LOGGER.info("[PacketFactoryProxy] Factory cleanup completed")

        except Exception as e:
            LOGGER.error(f"[PacketFactoryProxy] Cleanup failed: {e}")
            raise

    # ==================== Control Methods ====================

    async def start(self):
        """Start/resume factory execution"""
        if self._status == ExecutionStatus.RUNNING:
            LOGGER.warning("[PacketFactoryProxy] Factory already running")
            return

        LOGGER.info("[PacketFactoryProxy] Starting factory execution...")

        try:
            self._stop_event.clear()
            self._pause_event.set()
            self._status = ExecutionStatus.RUNNING

            # Create execution task
            self._execution_task = asyncio.create_task(self._execute_loop())

            LOGGER.info("[PacketFactoryProxy] Factory execution started")

        except Exception as e:
            self._status = ExecutionStatus.ERROR
            LOGGER.error(f"[PacketFactoryProxy] Start failed: {e}")
            raise

    async def pause(self):
        """Pause factory execution"""
        if self._status != ExecutionStatus.RUNNING:
            LOGGER.warning("[PacketFactoryProxy] Factory not running")
            return

        LOGGER.info("[PacketFactoryProxy] Pausing factory execution...")

        self._status = ExecutionStatus.PAUSED
        self._pause_event.clear()

        LOGGER.info("[PacketFactoryProxy] Factory paused")

    async def resume(self):
        """Resume paused factory execution"""
        if self._status != ExecutionStatus.PAUSED:
            LOGGER.warning("[PacketFactoryProxy] Factory not paused")
            return

        LOGGER.info("[PacketFactoryProxy] Resuming factory execution...")

        self._status = ExecutionStatus.RUNNING
        self._pause_event.set()

        LOGGER.info("[PacketFactoryProxy] Factory resumed")

    async def reset(self):
        """Reset factory to initial state"""
        LOGGER.info("[PacketFactoryProxy] Resetting factory...")

        try:
            # Stop execution if running
            if self._status in [ExecutionStatus.RUNNING, ExecutionStatus.PAUSED]:
                await self.stop()

            # Reset state
            self._current_step = 0
            self._total_steps = 0

            # TODO: Reset factory components

            self._status = ExecutionStatus.IDLE
            LOGGER.info("[PacketFactoryProxy] Factory reset completed")

        except Exception as e:
            self._status = ExecutionStatus.ERROR
            LOGGER.error(f"[PacketFactoryProxy] Reset failed: {e}")
            raise

    async def stop(self):
        """Stop factory execution completely"""
        if self._status == ExecutionStatus.IDLE:
            LOGGER.warning("[PacketFactoryProxy] Factory not running")
            return

        LOGGER.info("[PacketFactoryProxy] Stopping factory execution...")

        try:
            self._stop_event.set()
            self._pause_event.set()

            # Wait for execution task to complete
            if self._execution_task and not self._execution_task.done():
                await self._execution_task

            self._status = ExecutionStatus.IDLE
            LOGGER.info("[PacketFactoryProxy] Factory stopped")

        except Exception as e:
            self._status = ExecutionStatus.ERROR
            LOGGER.error(f"[PacketFactoryProxy] Stop failed: {e}")
            raise

    # ==================== Execution Loop ====================

    async def _execute_loop(self):
        """Main execution loop for factory processing"""
        LOGGER.info("[PacketFactoryProxy] Execution loop started")

        try:
            while not self._stop_event.is_set():
                # Handle pause
                await self._pause_event.wait()

                # Execute one step
                # TODO: Implement factory step execution
                await asyncio.sleep(self.config.step_interval if self.config else 0.5)
                self._current_step += 1

                # Stream state data
                await self._stream_state_data()

                # Stream metrics data
                await self._stream_metrics_data()

                # Check for control commands
                await self._process_control_commands()

        except asyncio.CancelledError:
            LOGGER.info("[PacketFactoryProxy] Execution loop cancelled")
        except Exception as e:
            self._status = ExecutionStatus.ERROR
            LOGGER.error(f"[PacketFactoryProxy] Execution loop error: {e}")
            raise
        finally:
            LOGGER.info("[PacketFactoryProxy] Execution loop ended")

    async def _stream_state_data(self):
        """Stream factory state data to state queue"""
        try:
            if self._state_queue and not self._state_queue.full():
                state_data = {
                    "step": self._current_step,
                    "status": self._status.value,
                    # TODO: Add actual state data
                }
                await self._state_queue.put(state_data)
        except Exception as e:
            LOGGER.error(f"[PacketFactoryProxy] Failed to stream state data: {e}")

    async def _stream_metrics_data(self):
        """Stream metrics data to metrics queue"""
        try:
            if self._metrics_queue and not self._metrics_queue.full():
                metrics_data = {
                    "step": self._current_step,
                    "timestamp": asyncio.get_event_loop().time(),
                    # TODO: Add actual metrics data
                }
                await self._metrics_queue.put(metrics_data)
        except Exception as e:
            LOGGER.error(f"[PacketFactoryProxy] Failed to stream metrics data: {e}")

    async def _process_control_commands(self):
        """Process control commands from control queue"""
        try:
            if self._control_queue and not self._control_queue.empty():
                command = self._control_queue.get_nowait()
                LOGGER.debug(f"[PacketFactoryProxy] Processing command: {command}")
                # TODO: Implement command processing
        except asyncio.QueueEmpty:
            pass
        except Exception as e:
            LOGGER.error(f"[PacketFactoryProxy] Failed to process control command: {e}")

    # ==================== Metrics Methods ====================

    def _setup_metrics_monitors(self):
        """Setup metrics monitors for factory"""
        LOGGER.info("[PacketFactoryProxy] Setting up metrics monitors...")
        # TODO: Initialize metrics monitors
        pass

    # ==================== Status Query Methods ====================

    def get_status(self) -> dict:
        """Get current factory status"""
        return {
            "status": self._status.value,
            "current_step": self._current_step,
            "total_steps": self._total_steps,
            "config": self.config.dict() if self.config else None,
        }

    def get_state_queue(self) -> Optional[asyncio.Queue]:
        """Get state data queue"""
        return self._state_queue

    def get_metrics_queue(self) -> Optional[asyncio.Queue]:
        """Get metrics data queue"""
        return self._metrics_queue

    def get_control_queue(self) -> Optional[asyncio.Queue]:
        """Get control command queue"""
        return self._control_queue
