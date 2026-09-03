"""Liveness supervisor for independent local A* routing."""

from __future__ import annotations

from copy import deepcopy

from sky_executor.grid_factory.factory.Component.RouteSolver.astart_solver.astar_solver import (
    AStarRouteSolver,
)
from sky_executor.grid_factory.factory.Component.RouteSolver.reservation_astar_solver import (
    ReservationAStarRouteSolver,
)
from sky_executor.grid_factory.factory.Component.RouteSolver.route_solver_factory import (
    RouteSolverFactory,
)
from sky_executor.grid_factory.factory.Component.RouteSolver.template_solver.route_solver import (
    RouteSolver,
)


@RouteSolverFactory.register_solver("liveness_guard")
class LivenessGuardRouteSolver(RouteSolver):
    """Run local A* normally and escalate stalled transports to global routing.

    The fallback first attempts prioritized space-time A*. If that planner has
    no solution under its order/horizon budget, it uses its PIBT-style priority
    inheritance stepper until the task makes progress or changes phase.
    """

    def __init__(
        self,
        random_seed: int = 42,
        random_rate: float = 0.2,
        stall_threshold: int = 12,
        recovery_window: int = 32,
        fallback_max_time: int = 128,
        fallback_max_priority_orders: int = 4,
        **kwargs,
    ):
        super().__init__()
        self.primary = AStarRouteSolver(
            random_seed=random_seed,
            random_rate=random_rate,
        )
        self.fallback = ReservationAStarRouteSolver(
            seed=random_seed,
            max_time=fallback_max_time,
            forbid_follow=False,
        )
        self.fallback.max_priority_orders = max(
            1,
            int(fallback_max_priority_orders),
        )
        self.stall_threshold = max(1, int(stall_threshold))
        self.recovery_window = max(1, int(recovery_window))
        self._task_context = None
        self._progress = {}
        self._fallback_remaining = 0
        self._fallback_reason = None
        self.fallback_activation_count = 0
        self.fallback_step_count = 0
        self.forced_down_wait_count = 0
        self.progress_events = []

    def set_context(self, task_observation):
        self._task_context = task_observation
        self.fallback.set_context(task_observation)

    @staticmethod
    def _manhattan(start, goal):
        return abs(start[0] - goal[0]) + abs(start[1] - goal[1])

    def _update_progress(self):
        context = self._task_context or {}
        agents = context.get("agents", [])
        live_ids = set()
        max_stall = 0
        stalled_agent = None
        for agent in agents:
            agent_id = int(agent.id)
            task = getattr(agent, "current_task", None)
            status = getattr(agent, "status", "OK")
            goal = getattr(task, "current_goal", None) if task is not None else None
            if task is None or goal is None or status != "OK":
                self._progress.pop(agent_id, None)
                continue
            live_ids.add(agent_id)
            position = tuple(agent.pos)
            goal = tuple(goal)
            signature = int(task.task_id), goal
            distance = self._manhattan(position, goal)
            previous = self._progress.get(agent_id)
            if previous is None or previous["signature"] != signature:
                stall_steps = 0
                best_distance = distance
            elif distance < previous["best_distance"]:
                stall_steps = 0
                best_distance = distance
            else:
                stall_steps = int(previous["stall_steps"]) + 1
                best_distance = int(previous["best_distance"])
            self._progress[agent_id] = {
                "signature": signature,
                "position": position,
                "goal": goal,
                "best_distance": best_distance,
                "stall_steps": stall_steps,
            }
            if stall_steps > max_stall:
                max_stall = stall_steps
                stalled_agent = agent_id
        for agent_id in list(self._progress):
            if agent_id not in live_ids:
                del self._progress[agent_id]
        return max_stall, stalled_agent

    def _global_observation(self):
        context = self._task_context
        if not isinstance(context, dict):
            raise RuntimeError("liveness_guard requires task observation context")
        obstacles = context.get("obstacle_grid")
        agents = context.get("agents", [])
        if obstacles is None or not agents:
            raise RuntimeError(
                "liveness_guard context lacks obstacle_grid or agents"
            )
        observations = []
        for agent in agents:
            position = tuple(agent.pos)
            task = getattr(agent, "current_task", None)
            goal = (
                tuple(task.current_goal)
                if task is not None and task.current_goal is not None
                else position
            )
            observations.append(
                {
                    "global_obstacles": obstacles,
                    "global_xy": position,
                    "global_target_xy": goal,
                }
            )
        return observations

    def _force_down_agents_to_wait(self, actions):
        normalized = list(actions)
        context = self._task_context
        if not isinstance(context, dict):
            return normalized
        agents = context.get("agents", [])
        for index, agent in enumerate(agents):
            agent_id = int(getattr(agent, "id", index))
            if (
                0 <= agent_id < len(normalized)
                and getattr(agent, "status", "OK") != "OK"
                and normalized[agent_id] != 0
            ):
                normalized[agent_id] = 0
                self.forced_down_wait_count += 1
        return normalized

    def plan(self, obs) -> list:
        max_stall, stalled_agent = self._update_progress()
        if (
            self._fallback_remaining <= 0
            and max_stall >= self.stall_threshold
        ):
            self._fallback_remaining = self.recovery_window
            self._fallback_reason = {
                "agent_id": stalled_agent,
                "stall_steps": max_stall,
                "timeline": (
                    self._task_context.get("env_timeline")
                    if isinstance(self._task_context, dict)
                    else None
                ),
            }
            self.fallback_activation_count += 1
            self.progress_events.append(
                {"type": "fallback_activated", **self._fallback_reason}
            )
            self.fallback._goal_signature = None

        if self._fallback_remaining > 0:
            actions = self.fallback.plan(self._global_observation())
            self._fallback_remaining -= 1
            self.fallback_step_count += 1
            if not self._progress:
                self._fallback_remaining = 0
            if self._fallback_remaining == 0:
                self.progress_events.append(
                    {
                        "type": "fallback_released",
                        "timeline": (
                            self._task_context.get("env_timeline")
                            if isinstance(self._task_context, dict)
                            else None
                        ),
                    }
                )
                self._fallback_reason = None
            return self._force_down_agents_to_wait(actions)
        return self._force_down_agents_to_wait(
            self.primary.plan(obs)
        )

    def get_diagnostics(self) -> dict:
        return {
            "fallback_activation_count": self.fallback_activation_count,
            "fallback_step_count": self.fallback_step_count,
            "forced_down_wait_count": self.forced_down_wait_count,
            "fallback_active": self._fallback_remaining > 0,
            "fallback_reason": deepcopy(self._fallback_reason),
            "reservation_planning_failure_count": (
                self.fallback.planning_failure_count
            ),
            "pibt_fallback_count": self.fallback.pibt_fallback_count,
            "pibt_step_count": self.fallback.pibt_step_count,
            "progress_events": deepcopy(self.progress_events),
        }

    def get_state(self):
        primary_attributes = deepcopy(vars(self.primary))
        return {
            "schema_version": "skycausal.liveness-guard-state.v1",
            "primary_attributes": primary_attributes,
            "fallback": self.fallback.get_state(),
            "attributes": {
                key: deepcopy(value)
                for key, value in vars(self).items()
                if key not in {"primary", "fallback", "_task_context"}
            },
        }

    def set_state(self, state):
        vars(self.primary).clear()
        vars(self.primary).update(
            deepcopy(state.get("primary_attributes", {}))
        )
        self.fallback.set_state(state["fallback"])
        attributes = deepcopy(state.get("attributes", {}))
        for key in list(vars(self)):
            if key not in {"primary", "fallback"}:
                delattr(self, key)
        vars(self).update(attributes)
        self._task_context = None
