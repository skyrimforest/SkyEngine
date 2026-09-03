"""In-process prioritized space-time A* for reproducible MAPF screening."""

from __future__ import annotations

from copy import deepcopy
from collections import deque
import hashlib
from heapq import heappop, heappush
from itertools import permutations

from sky_executor.grid_factory.factory.Component.RouteSolver.http_solver.http_route_solver import (
    RollingMAPFHTTPRouteSolver,
)
from sky_executor.grid_factory.factory.Component.RouteSolver.route_solver_factory import (
    RouteSolverFactory,
)


@RouteSolverFactory.register_solver("reservation_astar")
class ReservationAStarRouteSolver(RollingMAPFHTTPRouteSolver):
    """Plan collision-free paths with prioritized time-expanded reservations.

    This is a deterministic engineering baseline, not a claimed state-of-the-art
    MAPF method. It avoids the independent local A* deadlocks that invalidate
    disruption screening while keeping all planning in the experiment process.
    """

    MOVES = {
        0: (0, 0),
        1: (-1, 0),
        2: (1, 0),
        3: (0, -1),
        4: (0, 1),
    }
    ACTIONS = {move: action for action, move in MOVES.items()}

    def __init__(self, seed: int = 42, max_time: int = 0, **kwargs):
        super().__init__(
            service_url="http://unused",
            seed=seed,
            max_init_retries=0,
            **kwargs,
        )
        # This in-process solver never opens a remote session. Do not let the
        # inherited random UUID make otherwise identical runtime snapshots
        # differ across counterfactual branches.
        self._remote_session_id = f"local-reservation-{int(seed)}"
        self._remote_session_initialized = False
        self.max_time = int(max_time)
        self.max_priority_orders = 24
        self._paths = None
        self._assigned_goals = None
        self._active_mask = None
        self._obstacle_signature = None
        self._replan_serial = 0
        self._pibt_signature = None
        self._pibt_priorities = []
        self.pibt_fallback_count = 0
        self.pibt_step_count = 0
        self.planning_failure_count = 0
        self.fallback_events = []

    @staticmethod
    def _obstacles_signature(obstacles):
        digest = hashlib.sha256()
        digest.update(str(tuple(obstacles.shape)).encode("ascii"))
        digest.update(str(obstacles.dtype).encode("ascii"))
        digest.update(obstacles.tobytes())
        return digest.hexdigest()

    def _task_aware_goals(self, starts, observation_goals):
        goals, active_mask = super()._task_aware_goals(
            starts,
            observation_goals,
        )
        if not isinstance(self._task_context, dict):
            return goals, active_mask
        agents = self._task_context.get("agents", [])
        agents_by_id = {
            getattr(agent, "id", index): agent
            for index, agent in enumerate(agents)
        }
        for agent_idx, start in enumerate(starts):
            agent = agents_by_id.get(agent_idx)
            if agent is not None and getattr(agent, "status", "OK") != "OK":
                goals[agent_idx] = start
                active_mask[agent_idx] = False
        return goals, active_mask

    @classmethod
    def _space_time_astar(
        cls,
        obstacles,
        start,
        goal,
        vertex_reservations,
        edge_reservations,
        horizon,
    ):
        queue = []
        serial = 0
        start_state = (tuple(start), 0)
        heappush(
            queue,
            (
                cls._manhattan(start, goal),
                0,
                serial,
                start_state,
            ),
        )
        parents = {start_state: None}
        best_goal = None
        height, width = obstacles.shape
        while queue:
            _priority, cost, _serial, state = heappop(queue)
            cell, time_step = state
            goal_is_safe = all(
                cell not in vertex_reservations.get(future_time, set())
                for future_time in range(time_step, horizon + 1)
            )
            if cell == tuple(goal) and goal_is_safe:
                best_goal = state
                break
            if time_step >= horizon:
                continue
            for action in (1, 2, 3, 4, 0):
                d_row, d_col = cls.MOVES[action]
                nxt = cell[0] + d_row, cell[1] + d_col
                next_time = time_step + 1
                next_state = (nxt, next_time)
                if not (
                    0 <= nxt[0] < height
                    and 0 <= nxt[1] < width
                    and int(obstacles[nxt]) == 0
                ):
                    continue
                if nxt in vertex_reservations.get(next_time, set()):
                    continue
                if (nxt, cell) in edge_reservations.get(next_time, set()):
                    continue
                if next_state in parents:
                    continue
                parents[next_state] = state
                serial += 1
                heuristic = cls._manhattan(nxt, goal)
                heappush(
                    queue,
                    (
                        next_time + heuristic,
                        cost + 1,
                        serial,
                        next_state,
                    ),
                )
        if best_goal is None:
            return None
        path = []
        state = best_goal
        while state is not None:
            path.append(state[0])
            state = parents[state]
        return list(reversed(path))

    @staticmethod
    def _reserve_path(
        path,
        vertex_reservations,
        edge_reservations,
        horizon,
    ):
        for time_step, cell in enumerate(path):
            vertex_reservations.setdefault(time_step, set()).add(cell)
            if time_step > 0:
                edge_reservations.setdefault(time_step, set()).add(
                    (path[time_step - 1], cell)
                )
        goal = path[-1]
        for time_step in range(len(path), horizon + 1):
            vertex_reservations.setdefault(time_step, set()).add(goal)
            edge_reservations.setdefault(time_step, set()).add((goal, goal))

    def _candidate_orders(self, starts, goals, active_mask):
        agents = list(range(len(starts)))
        base = sorted(
            agents,
            key=lambda idx: (
                not active_mask[idx],
                -self._manhattan(starts[idx], goals[idx]),
                idx,
            ),
        )
        yield tuple(base)
        if len(agents) <= 6:
            emitted = 1
            for order in permutations(agents):
                if order != tuple(base):
                    yield order
                    emitted += 1
                    if emitted >= self.max_priority_orders:
                        break
        else:
            for offset in range(1, len(base)):
                yield tuple(base[offset:] + base[:offset])

    def _build_paths(self, obstacles, starts, goals, active_mask):
        horizon = (
            self.max_time
            if self.max_time > 0
            else max(
                64,
                min(
                    256,
                    int(obstacles.shape[0] * obstacles.shape[1]),
                ),
            )
        )
        for order in self._candidate_orders(starts, goals, active_mask):
            vertex_reservations = {}
            edge_reservations = {}
            paths = {}
            failed = False
            for agent_idx in order:
                path = self._space_time_astar(
                    obstacles,
                    starts[agent_idx],
                    goals[agent_idx],
                    vertex_reservations,
                    edge_reservations,
                    horizon,
                )
                if path is None:
                    failed = True
                    break
                paths[agent_idx] = path
                self._reserve_path(
                    path,
                    vertex_reservations,
                    edge_reservations,
                    horizon,
                )
            if not failed:
                return [paths[idx] for idx in range(len(starts))]
        raise RuntimeError("reservation_astar could not find a prioritized plan")

    @staticmethod
    def _distance_map(obstacles, goal):
        goal = tuple(goal)
        distances = {goal: 0}
        queue = deque([goal])
        height, width = obstacles.shape
        while queue:
            row, col = queue.popleft()
            for d_row, d_col in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nxt = row + d_row, col + d_col
                if (
                    0 <= nxt[0] < height
                    and 0 <= nxt[1] < width
                    and int(obstacles[nxt]) == 0
                    and nxt not in distances
                ):
                    distances[nxt] = distances[(row, col)] + 1
                    queue.append(nxt)
        return distances

    def _pibt_actions(self, obstacles, starts, goals, active_mask):
        """Return one conflict-free PIBT-style step with priority inheritance."""
        agent_count = len(starts)
        if len(self._pibt_priorities) != agent_count:
            self._pibt_priorities = [float(index) / max(agent_count, 1)
                                     for index in range(agent_count)]
        for agent_idx in range(agent_count):
            if active_mask[agent_idx] and starts[agent_idx] != goals[agent_idx]:
                self._pibt_priorities[agent_idx] += 1.0
            else:
                self._pibt_priorities[agent_idx] = (
                    float(agent_idx) / max(agent_count, 1)
                )

        distance_maps = [
            self._distance_map(obstacles, goal)
            for goal in goals
        ]
        occupied = {tuple(cell): idx for idx, cell in enumerate(starts)}
        decisions = {}
        reserved = set()
        visiting = set()
        unreachable = int(obstacles.shape[0] * obstacles.shape[1]) + 1

        def candidates(agent_idx):
            start = tuple(starts[agent_idx])
            cells = []
            for action, (d_row, d_col) in self.MOVES.items():
                cell = start[0] + d_row, start[1] + d_col
                if (
                    0 <= cell[0] < obstacles.shape[0]
                    and 0 <= cell[1] < obstacles.shape[1]
                    and int(obstacles[cell]) == 0
                ):
                    cells.append((cell, action))
            cells.sort(
                key=lambda item: (
                    distance_maps[agent_idx].get(item[0], unreachable),
                    item[1] == 0,
                    item[0],
                )
            )
            return cells

        def assign(agent_idx, parent=None, must_vacate=False):
            if agent_idx in decisions:
                return decisions[agent_idx] != tuple(starts[agent_idx])
            if agent_idx in visiting:
                return False
            visiting.add(agent_idx)
            start = tuple(starts[agent_idx])
            for cell, _action in candidates(agent_idx):
                if must_vacate and cell == start:
                    continue
                if parent is not None and cell == tuple(starts[parent]):
                    continue
                if cell in reserved:
                    continue
                blocker = occupied.get(cell)
                if blocker is not None and blocker != agent_idx:
                    if blocker in decisions:
                        if decisions[blocker] in {cell, start}:
                            continue
                    elif not assign(
                        blocker,
                        parent=agent_idx,
                        must_vacate=True,
                    ):
                        continue
                    if decisions.get(blocker) == cell:
                        continue
                decisions[agent_idx] = cell
                reserved.add(cell)
                visiting.remove(agent_idx)
                return True

            if not must_vacate and start not in reserved:
                decisions[agent_idx] = start
                reserved.add(start)
                visiting.remove(agent_idx)
                return True
            visiting.remove(agent_idx)
            return False

        order = sorted(
            range(agent_count),
            key=lambda idx: (
                not active_mask[idx],
                -self._pibt_priorities[idx],
                idx,
            ),
        )
        for agent_idx in order:
            assign(agent_idx)
        for agent_idx, start in enumerate(starts):
            decisions.setdefault(agent_idx, tuple(start))

        next_positions = [decisions[idx] for idx in range(agent_count)]
        if len(set(next_positions)) != agent_count:
            raise RuntimeError("PIBT fallback produced a vertex conflict")
        actions = [
            self.ACTIONS[
                (
                    next_positions[idx][0] - starts[idx][0],
                    next_positions[idx][1] - starts[idx][1],
                )
            ]
            for idx in range(agent_count)
        ]
        self._expected_positions = next_positions
        self.pibt_step_count += 1
        return actions

    def plan(self, obs) -> list:
        obstacles, starts, observation_goals = self._extract_global_state(obs)
        desired_goals, active_mask = self._task_aware_goals(
            starts,
            observation_goals,
        )
        goal_signature = self._task_goal_signature(
            desired_goals,
            active_mask,
        )
        obstacle_signature = self._obstacles_signature(obstacles)
        fallback_signature = goal_signature, obstacle_signature
        if self._pibt_signature == fallback_signature:
            assigned_goals = self._make_goals_unique(
                obstacles,
                starts,
                desired_goals,
                active_mask=active_mask,
            )
            self._assigned_goals = assigned_goals
            self._active_mask = list(active_mask)
            return self._pibt_actions(
                obstacles,
                starts,
                assigned_goals,
                active_mask,
            )
        execution_diverged = (
            self._expected_positions is not None
            and tuple(starts) != tuple(self._expected_positions)
        )
        needs_replan = (
            self._paths is None
            or goal_signature != self._goal_signature
            or execution_diverged
            or any(
                is_active and len(path) <= 1
                for is_active, path in zip(
                    self._active_mask or [],
                    self._paths or [],
                )
            )
        )
        if needs_replan:
            assigned_goals = self._make_goals_unique(
                obstacles,
                starts,
                desired_goals,
                active_mask=active_mask,
            )
            try:
                self._paths = self._build_paths(
                    obstacles,
                    starts,
                    assigned_goals,
                    active_mask,
                )
                self._pibt_signature = None
            except RuntimeError as exc:
                self._paths = None
                self._pibt_signature = fallback_signature
                self.planning_failure_count += 1
                self.pibt_fallback_count += 1
                self.fallback_events.append(
                    {
                        "replan_serial": self._replan_serial,
                        "reason": str(exc),
                        "starts": [list(cell) for cell in starts],
                        "goals": [list(cell) for cell in assigned_goals],
                    }
                )
                self._assigned_goals = assigned_goals
                self._active_mask = list(active_mask)
                self._goal_signature = goal_signature
                self._obstacle_signature = obstacle_signature
                self._replan_serial += 1
                self.query_count += 1
                return self._pibt_actions(
                    obstacles,
                    starts,
                    assigned_goals,
                    active_mask,
                )
            self._assigned_goals = assigned_goals
            self._active_mask = list(active_mask)
            self._goal_signature = goal_signature
            self._obstacle_signature = obstacle_signature
            self._replan_serial += 1
            self.query_count += 1

        actions = []
        expected = []
        for start, path in zip(starts, self._paths):
            nxt = path[1] if len(path) > 1 else path[0]
            delta = nxt[0] - start[0], nxt[1] - start[1]
            actions.append(self.ACTIONS[delta])
            expected.append(nxt)
        self._paths = [
            path[1:] if len(path) > 1 else path
            for path in self._paths
        ]
        self._expected_positions = expected
        return actions

    def get_diagnostics(self):
        return {
            "reservation_replan_count": self.query_count,
            "planning_failure_count": self.planning_failure_count,
            "pibt_fallback_count": self.pibt_fallback_count,
            "pibt_step_count": self.pibt_step_count,
            "fallback_events": deepcopy(self.fallback_events),
        }

    def get_state(self):
        attributes = {
            key: value
            for key, value in vars(self).items()
            if key != "_task_context"
        }
        return {
            "schema_version": "skycausal.reservation-astar-state.v1",
            "attributes": deepcopy(attributes),
        }

    def set_state(self, state):
        attributes = deepcopy(state.get("attributes", {}))
        vars(self).clear()
        vars(self).update(attributes)
        self._task_context = None
