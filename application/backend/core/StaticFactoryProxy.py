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
import random

# Import base proxy class and ProxyFactory
from .BaseFactoryProxy import BaseFactoryProxy, ExecutionStatus
from .ProxyFactory import ProxyFactory


class FactorySimulator:
    """Mock factory simulator for generating test data"""

    @staticmethod
    def generate_agv_data(step: int) -> list:
        """Generate mock AGV data"""
        agvs = []
        for i in range(4):
            x = (step + i * 3) % 8
            y = (step + i * 5) % 8
            agvs.append(
                {
                    "id": i,
                    "x": x,
                    "y": y,
                    "active": True,
                }
            )
        return agvs

    @staticmethod
    def generate_machine_states(step: int) -> list:
        """Generate mock machine states"""
        machines = []
        for i in range(8):
            status = "WORKING" if (step + i) % 3 == 0 else "IDLE"
            machines.append(
                {
                    "id": i,
                    "location": [i % 4, i // 4],
                    "status": status,
                    "load": 80 if status == "WORKING" else 0,
                }
            )
        return machines

    @staticmethod
    def get_events(step: int) -> list:
        """Generate mock events"""
        events = []
        if step % 10 == 0:
            events.append(
                {
                    "type": "job_completed",
                    "job_id": step // 10,
                    "message": f"Job {step // 10} completed",
                }
            )
        return events

    @staticmethod
    def generate_metrics_data(step: int) -> dict:
        """Generate mock metrics data"""
        return {
            "step": step,
            "total_jobs": 6,
            "completed_jobs": min(step // 10, 6),
            "total_distance": step * 15.5,
            "avg_waiting_time": 2.5 + random.random(),
        }


@ProxyFactory.register_proxy("static_factory")
@ProxyFactory.register_proxy("northeast_center")
class StaticFactoryProxy(BaseFactoryProxy):
    """
    Static factory proxy that uses mock simulation data.

    Provides the same interface as GridFactoryProxy but uses
    FactorySimulator for mock data generation, matching the
    frontend's expected format.
    """

    def __init__(self):
        # Call parent init
        super().__init__()

        # Execution State
        self._current_step: int = 0
        self._total_steps: int = 55  # Default total steps for mock

    # ==================== Configuration Methods ====================

    def set_config(self, config: dict):
        """Set factory configuration (not used for static proxy)"""
        # Static proxy doesn't need configuration
        pass

    async def initialize(self):
        """Initialize factory proxy"""
        # Initialize queues
        self._state_queue = asyncio.Queue(maxsize=100)
        self._metrics_queue = asyncio.Queue(maxsize=100)
        self._control_queue = asyncio.Queue(maxsize=100)
        self._current_step = 0
        self._status = ExecutionStatus.IDLE

    async def cleanup(self):
        """Cleanup factory resources"""
        # Stop if running
        if self._status == ExecutionStatus.RUNNING:
            await self.stop()

        # Clear queues
        if self._state_queue:
            while not self._state_queue.empty():
                try:
                    self._state_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break

        self._status = ExecutionStatus.STOPPED

    # ==================== Control Methods ====================

    async def start(self):
        """Start/resume factory execution"""
        if self._status == ExecutionStatus.RUNNING:
            return

        self._status = ExecutionStatus.RUNNING
        # Simple execution loop for testing
        asyncio.create_task(self._run_mock())

    async def _run_mock(self):
        """Simple mock execution loop"""
        while self._status == ExecutionStatus.RUNNING:
            await asyncio.sleep(0.5)
            self._current_step += 1
            if self._current_step >= self._total_steps:
                await self.stop()
                break

    async def pause(self):
        """Pause factory execution"""
        if self._status == ExecutionStatus.RUNNING:
            self._status = ExecutionStatus.PAUSED

    async def reset(self):
        """Reset factory to initial state"""
        if self._status == ExecutionStatus.RUNNING:
            await self.stop()

        self._current_step = 0
        self._status = ExecutionStatus.IDLE

    async def stop(self):
        """Stop factory execution completely"""
        self._status = ExecutionStatus.STOPPED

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


if __name__ == "__main__":
    # Simple test for StaticFactoryProxy
    print("=== StaticFactoryProxy Test ===")

    async def test():
        # Create proxy
        proxy = StaticFactoryProxy()
        print(f"Created StaticFactoryProxy, status: {proxy.status}")

        # Initialize
        await proxy.initialize()
        print(f"Initialized, status: {proxy.status}, step: {proxy.current_step}")

        # Get state snapshot
        state = await proxy.get_state_snapshot()
        print(f"State snapshot keys: {list(state.keys())}")
        print(f"Timestamp: {state.get('timestamp')}")

        # Get metrics snapshot
        metrics = await proxy.get_metrics_snapshot()
        print(f"Metrics: {metrics}")

        # Start and run briefly
        await proxy.start()
        print(f"Started, status: {proxy.status}")
        await asyncio.sleep(1.5)  # Run for a bit
        print(f"After 1.5s, step: {proxy.current_step}")

        # Pause
        await proxy.pause()
        print(f"Paused, status: {proxy.status}")

        # Reset
        await proxy.reset()
        print(f"Reset, status: {proxy.status}, step: {proxy.current_step}")

        # Cleanup
        await proxy.cleanup()
        print(f"Cleaned up, status: {proxy.status}")
        print("StaticFactoryProxy test passed!")

    asyncio.run(test())
