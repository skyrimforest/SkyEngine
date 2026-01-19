"""
@Project ：SkyEngine
@File    ：StaticFactoryProxy.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/1/19 14:50
"""

import asyncio
from typing import Optional, Dict, Any
from enum import Enum


class ExecutionStatus(str, Enum):
    """Factory execution status"""

    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPED = "stopped"
    ERROR = "error"


class StaticFactoryProxy:
    """
    Static factory proxy that uses mock simulation data.

    Provides the same interface as GridFactoryProxy but uses
    FactorySimulator for mock data generation, matching the
    frontend's expected format.
    """

    def __init__(self):
        # Execution State
        self._status: ExecutionStatus = ExecutionStatus.IDLE
        self._current_step: int = 0
        self._total_steps: int = 55  # Default total steps for mock

        # Data Streaming
        self._state_queue: Optional[asyncio.Queue] = None
        self._metrics_queue: Optional[asyncio.Queue] = None
        self._control_queue: Optional[asyncio.Queue] = None

    # ==================== Configuration Methods ====================

    def set_config(self, config: dict):
        """Set factory configuration (not used for static proxy)"""
        # Static proxy doesn't need configuration
        pass

    async def initialize(self):
        """Initialize factory proxy"""
        super().initialize()

    async def cleanup(self):
        """Cleanup factory resources"""
        super().cleanup()

    # ==================== Control Methods ====================

    async def start(self):
        """Start/resume factory execution"""
        super().start()

    async def pause(self):
        """Pause factory execution"""
        super().pause()

    async def reset(self):
        """Reset factory to initial state"""
        super().reset()

    async def stop(self):
        """Stop factory execution completely"""
        super().stop()

    # ==================== Streaming Methods ====================

    async def get_state_snapshot(self) -> dict:
        """
        Get current factory state for SSE stream.

        Returns:
            Dictionary containing factory state (matching frontend format)
        """
        # Generate mock data based on current step
        agv_data = FactorySimulator.generate_agv_data(self._current_step)
        machine_data = FactorySimulator.generate_machine_states(self._current_step)
        event_data = FactorySimulator.get_events(self._current_step)

        # Build environment snapshot (matching frontend format)
        snapshot = {
            "timestamp": f"T+{self._current_step}s",
            "grid_state": {
                "positions_xy": [[agv["x"], agv["y"]] for agv in agv_data],
                "is_active": [agv["active"] for agv in agv_data],
            },
            "machines": machine_data,
            "active_transfers": [],
            "event": event_data,
        }

        return snapshot

    async def get_metrics_snapshot(self) -> dict:
        """
        Get current metrics for SSE stream.

        Returns:
            Dictionary containing factory metrics (matching frontend format)
        """
        # Generate mock metrics data based on current step
        metrics = FactorySimulator.generate_metrics_data(self._current_step)

        return metrics

    async def get_control_status(self) -> dict:
        """
        Get current control status.

        Returns:
            Dictionary containing control status
        """
        return {
            "status": self._status.value,
            "current_step": self._current_step,
            "total_steps": self._total_steps,
            "config": {},  # Static proxy doesn't use config
        }

    async def _push_state_snapshot(self):
        """Push state snapshot to queue"""
        if self._state_queue:
            try:
                state = await self.get_state_snapshot()
                if not self._state_queue.full():
                    self._state_queue.put_nowait(state)
            except asyncio.QueueFull:
                # Drop oldest
                try:
                    self._state_queue.get_nowait()
                    self._state_queue.put_nowait(state)
                except asyncio.QueueEmpty:
                    pass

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
