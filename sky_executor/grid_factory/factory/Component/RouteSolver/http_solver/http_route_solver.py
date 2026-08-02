"""
HTTP RouteSolver — 通过 HTTP 调用 MAPF 微服务

Online 模式：适配 A*、MAPF-GPT 等逐帧决策算法。
直接序列化 env 返回的 obs 并转发给 MAPF 服务，由 GridConfig 的 observation_type 控制格式。
"""

from collections import defaultdict
from collections import deque
from copy import deepcopy
from time import perf_counter

import numpy as np
import requests
import os

from sky_executor.grid_factory.factory.Component.RouteSolver.route_solver_factory import (
    RouteSolverFactory,
)
from sky_executor.grid_factory.factory.Component.RouteSolver.template_solver.route_solver import (
    RouteSolver,
)


class MAPFPlanningError(RuntimeError):
    """All attempts to initialize a rolling MAPF plan failed."""

    def __init__(self, attempts: list[dict]):
        self.attempts = attempts
        last = attempts[-1] if attempts else {}
        detail = last.get("response_error") or last.get("exception")
        failure_type = last.get("failure_type", "request_error")
        super().__init__(f"MAPF initialization failed: {failure_type}: {detail}")


@RouteSolverFactory.register_solver("http")
class HTTPRouteSolver(RouteSolver):
    """通过 HTTP 调用 MAPF 服务的在线路由求解器"""

    def __init__(
        self,
        service_url: str = os.getenv("MAPF_SERVICE_URL", "http://localhost:8001"),
        timeout: float = float(os.getenv("HTTP_TIMEOUT", "6")),
        **kwargs,
    ):
        """
        Args:
            service_url: MAPF 服务地址
            timeout: HTTP 请求超时秒数
        """
        super().__init__()
        self.service_url = service_url.rstrip("/")
        self.timeout = timeout

    @staticmethod
    def _serialize_obs(obs):
        """递归序列化 obs 为 JSON 兼容结构（支持 numpy / dict / list / tuple）"""
        if isinstance(obs, np.ndarray):
            return obs.tolist()
        if isinstance(obs, dict):
            return {k: HTTPRouteSolver._serialize_obs(v) for k, v in obs.items()}
        if isinstance(obs, (list, tuple)):
            return [HTTPRouteSolver._serialize_obs(o) for o in obs]
        if isinstance(obs, (int, float, bool)):
            return obs
        return obs

    def plan(self, obs) -> list:
        payload = {"obs": self._serialize_obs(obs)}
        resp = requests.post(
            f"{self.service_url}/plan",
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()["actions"]


@RouteSolverFactory.register_solver("rolling_mapf_http")
class RollingMAPFHTTPRouteSolver(HTTPRouteSolver):
    """Use a trajectory-producing MAPF service in a rolling-horizon loop.

    LaCAM/PIBT require unique terminal vertices, while several transports can
    target the same machine. Duplicate goals are therefore assigned distinct
    nearby waiting cells. The closest agent keeps the real machine goal; the
    others are reconsidered after the next delivery changes the target state.
    """

    def __init__(
        self,
        service_url: str = os.getenv("MAPF_SERVICE_URL", "http://localhost:8001"),
        timeout: float = float(os.getenv("HTTP_TIMEOUT", "6")),
        time_limit_ms: int = 1000,
        flg_star: bool = False,
        forbid_follow: bool = True,
        seed: int = 42,
        max_init_retries: int = 2,
        refine_plan_threshold: int = 0,
        refine_time_limit_ms: int = 200,
        probe_refinement_rate: float = 0.0,
        probe_time_limit_ms: int = 200,
        suboptimality: float = 1.2,
        planning_horizon: int = 0,
        execution_window: int = 0,
        lg_window: int = 20,
        lns_neighbor_size: int = 8,
        lns_init_algo: str = "EECBS",
        lns_replan_algo: str = "PP",
        eecbs_sipp: bool = False,
        lns_sipp: bool = False,
        cbsh2_sipp: bool = False,
        **kwargs,
    ):
        super().__init__(service_url=service_url, timeout=timeout)
        self.time_limit_ms = int(time_limit_ms)
        self.flg_star = bool(flg_star)
        self.forbid_follow = bool(forbid_follow)
        self.seed = int(seed)
        self.max_init_retries = int(max_init_retries)
        self.refine_plan_threshold = int(refine_plan_threshold)
        self.refine_time_limit_ms = int(refine_time_limit_ms)
        self.probe_refinement_rate = float(probe_refinement_rate)
        self.probe_time_limit_ms = int(probe_time_limit_ms)
        self.suboptimality = float(suboptimality)
        self.planning_horizon = int(planning_horizon)
        self.execution_window = int(execution_window)
        self.lg_window = int(lg_window)
        self.lns_neighbor_size = int(lns_neighbor_size)
        self.lns_init_algo = str(lns_init_algo)
        self.lns_replan_algo = str(lns_replan_algo)
        self.eecbs_sipp = bool(eecbs_sipp)
        self.lns_sipp = bool(lns_sipp)
        self.cbsh2_sipp = bool(cbsh2_sipp)
        self._probe_rng = np.random.RandomState(self.seed + 991)
        self._solver_seed_count = 0
        self._steps_since_replan = 0
        self._goal_signature = None
        self._expected_positions = None
        self._task_context = None
        self.query_count = 0
        self.query_time_seconds = 0.0
        self.failure_count = 0
        self.plan_count = 0
        self.plan_length_total = 0
        self.max_plan_length = 0
        self.last_plan_length = 0
        self.refinement_count = 0
        self.refinement_improved_count = 0
        self.probe_count = 0
        self.probe_success_count = 0
        self.solver_runtime_ms_total = 0.0
        self.path_sum_of_costs_total = 0
        self.last_solver_name = None
        self.last_native_objective = None
        self.failure_type_counts = defaultdict(int)
        self.query_events = []
        self._remote_init_payload = None
        self._remote_steps_consumed = 0
        self._remote_consumed_actions = []

    def set_context(self, task_observation):
        self._task_context = task_observation

    @staticmethod
    def _extract_global_state(obs):
        if not isinstance(obs, list) or not obs:
            raise ValueError("rolling_mapf_http expects a non-empty list of MAPF observations")

        required = {"global_obstacles", "global_xy", "global_target_xy"}
        for idx, agent_obs in enumerate(obs):
            if not isinstance(agent_obs, dict) or not required.issubset(agent_obs):
                missing = required.difference(agent_obs if isinstance(agent_obs, dict) else {})
                raise ValueError(f"agent {idx} is missing global MAPF fields: {sorted(missing)}")

        obstacles = np.asarray(obs[0]["global_obstacles"], dtype=np.int8)
        starts = [tuple(int(v) for v in agent_obs["global_xy"]) for agent_obs in obs]
        observation_goals = [
            tuple(int(v) for v in agent_obs["global_target_xy"]) for agent_obs in obs
        ]
        return obstacles, starts, observation_goals

    def _task_aware_goals(self, starts, observation_goals):
        if not isinstance(self._task_context, dict):
            return observation_goals, [True] * len(starts)

        agents = self._task_context.get("agents", [])
        agents_by_id = {getattr(agent, "id", idx): agent for idx, agent in enumerate(agents)}
        goals = []
        active_mask = []
        for agent_idx, start in enumerate(starts):
            agent = agents_by_id.get(agent_idx)
            task = getattr(agent, "current_task", None) if agent is not None else None
            current_goal = (
                getattr(task, "current_goal", None)
                if task is not None
                else None
            )
            if current_goal is not None:
                goals.append(tuple(int(v) for v in current_goal))
                active_mask.append(True)
            else:
                # An idle AGV should release its previous machine dock.
                goals.append(start)
                active_mask.append(False)
        return goals, active_mask

    @staticmethod
    def _task_goal_signature(desired_goals, active_mask):
        """Ignore moving idle hold positions when deciding whether to replan."""
        return tuple(
            (agent_idx, tuple(desired_goals[agent_idx]))
            for agent_idx, is_active in enumerate(active_mask)
            if is_active
        )

    @staticmethod
    def _manhattan(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    @staticmethod
    def _reachable_cells(obstacles, start):
        height, width = obstacles.shape
        reached = {start}
        queue = deque([start])
        while queue:
            row, col = queue.popleft()
            for d_row, d_col in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nxt = row + d_row, col + d_col
                if (
                    0 <= nxt[0] < height
                    and 0 <= nxt[1] < width
                    and obstacles[nxt] == 0
                    and nxt not in reached
                ):
                    reached.add(nxt)
                    queue.append(nxt)
        return reached

    @staticmethod
    def _free_degree(obstacles, cell):
        height, width = obstacles.shape
        row, col = cell
        return sum(
            0 <= row + d_row < height
            and 0 <= col + d_col < width
            and obstacles[row + d_row, col + d_col] == 0
            for d_row, d_col in ((-1, 0), (1, 0), (0, -1), (0, 1))
        )

    @staticmethod
    def _shortest_distance(obstacles, start, goal):
        if start == goal:
            return 0
        height, width = obstacles.shape
        queue = deque([(start, 0)])
        reached = {start}
        while queue:
            (row, col), distance = queue.popleft()
            for d_row, d_col in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nxt = row + d_row, col + d_col
                if (
                    0 <= nxt[0] < height
                    and 0 <= nxt[1] < width
                    and obstacles[nxt] == 0
                    and nxt not in reached
                ):
                    if nxt == goal:
                        return distance + 1
                    reached.add(nxt)
                    queue.append((nxt, distance + 1))
        return height * width

    @classmethod
    def _query_features(
        cls,
        obstacles,
        starts,
        desired_goals,
        assigned_goals,
        active_mask,
    ):
        manhattan = [
            cls._manhattan(start, goal)
            for start, goal in zip(starts, assigned_goals)
        ]
        shortest = [
            cls._shortest_distance(obstacles, start, goal)
            for start, goal in zip(starts, assigned_goals)
        ]
        active_goals = [
            goal for idx, goal in enumerate(desired_goals) if active_mask[idx]
        ]
        idle_near_dock = sum(
            not active_mask[idx]
            and any(
                cls._manhattan(starts[idx], goal) <= 2 for goal in active_goals
            )
            for idx in range(len(starts))
        )
        return {
            "grid_height": int(obstacles.shape[0]),
            "grid_width": int(obstacles.shape[1]),
            "obstacle_density": float(np.mean(obstacles != 0)),
            "num_agents": len(starts),
            "active_agents": int(sum(active_mask)),
            "duplicate_goal_count": len(desired_goals) - len(set(desired_goals)),
            "relocated_goal_count": sum(
                desired != assigned
                for desired, assigned in zip(desired_goals, assigned_goals)
            ),
            "idle_near_active_dock": int(idle_near_dock),
            "mean_manhattan_distance": float(np.mean(manhattan)),
            "max_manhattan_distance": int(max(manhattan, default=0)),
            "mean_shortest_distance": float(np.mean(shortest)),
            "max_shortest_distance": int(max(shortest, default=0)),
            "start_junction_fraction": float(
                np.mean([cls._free_degree(obstacles, cell) >= 3 for cell in starts])
            ),
            "goal_junction_fraction": float(
                np.mean(
                    [
                        cls._free_degree(obstacles, cell) >= 3
                        for cell in assigned_goals
                    ]
                )
            ),
        }

    @classmethod
    def _make_goals_unique(cls, obstacles, starts, desired_goals, active_mask=None):
        if active_mask is None:
            active_mask = [True] * len(starts)
        groups = defaultdict(list)
        for agent_idx, goal in enumerate(desired_goals):
            groups[goal].append(agent_idx)

        reserved = set(desired_goals)
        occupied = set(starts)
        assigned = [None] * len(desired_goals)
        free_cells = [
            (int(y), int(x))
            for y, x in np.argwhere(obstacles == 0)
        ]

        for goal in sorted(groups):
            agent_indices = groups[goal]
            winner = min(
                agent_indices,
                key=lambda idx: (
                    not active_mask[idx],
                    cls._manhattan(starts[idx], goal),
                    idx,
                ),
            )
            assigned[winner] = goal
            used = {cell for cell in assigned if cell is not None}

            for agent_idx in sorted(idx for idx in agent_indices if idx != winner):
                reachable = cls._reachable_cells(obstacles, starts[agent_idx])
                candidates = [
                    cell for cell in free_cells
                    if cell not in reserved and cell not in used and cell not in occupied
                    and cell in reachable
                ]
                if not candidates:
                    raise RuntimeError(f"no unique waiting cell available around goal {goal}")
                junctions = [
                    cell for cell in candidates if cls._free_degree(obstacles, cell) >= 3
                ]
                non_dead_ends = [
                    cell for cell in candidates if cls._free_degree(obstacles, cell) >= 2
                ]
                if junctions:
                    candidates = junctions
                elif non_dead_ends:
                    candidates = non_dead_ends
                wait_cell = min(
                    candidates,
                    key=lambda cell: (
                        cls._manhattan(cell, goal),
                        cls._manhattan(starts[agent_idx], cell),
                        cell,
                    ),
                )
                assigned[agent_idx] = wait_cell
                used.add(wait_cell)

        active_goals = [
            goal for idx, goal in enumerate(desired_goals) if active_mask[idx]
        ]
        used = set(assigned)
        for agent_idx, is_active in enumerate(active_mask):
            current_goal = assigned[agent_idx]
            blocks_dock_approach = any(
                cls._manhattan(current_goal, goal) <= 2 for goal in active_goals
            )
            if (
                is_active
                or not blocks_dock_approach
                or cls._free_degree(obstacles, current_goal) >= 3
            ):
                continue

            reachable = cls._reachable_cells(obstacles, starts[agent_idx])
            parking_cells = [
                cell
                for cell in free_cells
                if cell in reachable
                and cell not in reserved
                and cell not in used
                and cell not in occupied
                and cls._free_degree(obstacles, cell) >= 3
            ]
            if parking_cells:
                used.remove(current_goal)
                parking = min(
                    parking_cells,
                    key=lambda cell: (
                        cls._manhattan(starts[agent_idx], cell),
                        cell,
                    ),
                )
                assigned[agent_idx] = parking
                used.add(parking)

        return assigned

    @staticmethod
    def _apply_actions(starts, actions):
        moves = {
            0: (0, 0),
            1: (-1, 0),
            2: (1, 0),
            3: (0, -1),
            4: (0, 1),
        }
        return [
            (pos[0] + moves[int(action)][0], pos[1] + moves[int(action)][1])
            for pos, action in zip(starts, actions)
        ]

    def _initialize_plan(self, obstacles, starts, desired_goals, active_mask):
        goals = self._make_goals_unique(
            obstacles, starts, desired_goals, active_mask=active_mask
        )
        event = self._query_features(
            obstacles, starts, desired_goals, goals, active_mask
        )
        base_query_started = self.query_time_seconds
        failures_before = self.failure_count
        payload = {
            "grid": obstacles.tolist(),
            "starts": [list(pos) for pos in starts],
            "goals": [list(pos) for pos in goals],
            "config": {
                "grid_encoding": "obstacle",
                "time_limit_ms": self.time_limit_ms,
                "flg_star": self.flg_star,
                "forbid_follow": self.forbid_follow,
                "seed": self.seed + self._solver_seed_count,
                "suboptimality": self.suboptimality,
                "planning_horizon": self.planning_horizon,
                "lg_window": self.lg_window,
                "lns_neighbor_size": self.lns_neighbor_size,
                "lns_init_algo": self.lns_init_algo,
                "lns_replan_algo": self.lns_replan_algo,
                "eecbs_sipp": self.eecbs_sipp,
                "lns_sipp": self.lns_sipp,
                "cbsh2_sipp": self.cbsh2_sipp,
            },
        }
        last_error = None
        failure_attempts = []
        successful_seed = None
        for attempt in range(self.max_init_retries + 1):
            payload["config"]["seed"] = self.seed + self._solver_seed_count
            payload["config"]["time_limit_ms"] = self.time_limit_ms * (attempt + 1)
            started = perf_counter()
            resp = None
            try:
                resp = requests.post(
                    f"{self.service_url}/init",
                    json=payload,
                    timeout=max(
                        self.timeout,
                        payload["config"]["time_limit_ms"] / 1000.0 + 1.0,
                    ),
                )
                resp.raise_for_status()
                response_data = resp.json()
                successful_seed = payload["config"]["seed"]
                last_error = None
                break
            except Exception as exc:
                self.failure_count += 1
                last_error = exc
                response_data_failure = {}
                if resp is not None:
                    try:
                        response_data_failure = resp.json()
                    except Exception:
                        response_data_failure = {}
                failure_type = response_data_failure.get(
                    "failure_type",
                    "http_error" if resp is not None else "request_error",
                )
                self.failure_type_counts[failure_type] += 1
                failure_attempts.append(
                    {
                        "attempt": attempt,
                        "seed": payload["config"]["seed"],
                        "time_limit_ms": payload["config"]["time_limit_ms"],
                        "http_status": getattr(resp, "status_code", None),
                        "response_status": response_data_failure.get("status"),
                        "failure_type": failure_type,
                        "response_error": response_data_failure.get("error"),
                        "exception": f"{type(exc).__name__}: {exc}",
                    }
                )
            finally:
                self._solver_seed_count += 1
                self.query_count += 1
                self.query_time_seconds += perf_counter() - started
        if last_error is not None:
            event.update(
                {
                    "query_succeeded": False,
                    "base_query_seconds": (
                        self.query_time_seconds - base_query_started
                    ),
                    "base_failure_count": (
                        self.failure_count - failures_before
                    ),
                    "grid": obstacles.tolist(),
                    "starts": [list(position) for position in starts],
                    "desired_goals": [
                        list(position) for position in desired_goals
                    ],
                    "assigned_goals": [list(position) for position in goals],
                    "active_mask": [bool(value) for value in active_mask],
                    "failure_attempts": failure_attempts,
                }
            )
            self.query_events.append(event)
            raise MAPFPlanningError(failure_attempts) from last_error

        initial_plan_length = int(response_data.get("total_timesteps", 0))
        base_solver_runtime_ms = float(response_data.get("runtime_ms", 0.0))
        self.solver_runtime_ms_total += base_solver_runtime_ms
        self.path_sum_of_costs_total += int(response_data.get("sum_of_costs", 0))
        self.last_solver_name = response_data.get("solver", self.last_solver_name)
        self.last_native_objective = response_data.get(
            "native_objective", self.last_native_objective
        )
        base_query_seconds = self.query_time_seconds - base_query_started
        base_failure_count = self.failure_count - failures_before
        selected_init_payload = deepcopy(payload)
        refinement_query_seconds = 0.0
        refined_length = None
        refinement_succeeded = False
        should_refine = (
            self.refine_plan_threshold > 0
            and initial_plan_length > self.refine_plan_threshold
        )
        should_probe = (
            not should_refine
            and self.probe_refinement_rate > 0
            and self._probe_rng.random_sample() < self.probe_refinement_rate
        )
        if should_refine or should_probe:
            query_time_limit_ms = (
                self.refine_time_limit_ms if should_refine else self.probe_time_limit_ms
            )
            endpoint = "init" if should_refine else "probe"
            if should_refine:
                self.refinement_count += 1
            else:
                self.probe_count += 1
            refine_payload = dict(payload)
            refine_payload["config"] = {
                **payload["config"],
                "seed": successful_seed,
                "flg_star": True,
                "time_limit_ms": query_time_limit_ms,
                "keep_shorter_cached_plan": should_refine,
            }
            started = perf_counter()
            try:
                refine_resp = requests.post(
                    f"{self.service_url}/{endpoint}",
                    json=refine_payload,
                    timeout=max(
                        self.timeout,
                        query_time_limit_ms / 1000.0 + 1.0,
                    ),
                )
                refine_resp.raise_for_status()
                refined_data = refine_resp.json()
                refined_length = int(
                    refined_data.get(
                        "candidate_total_timesteps",
                        refined_data.get("total_timesteps", 0),
                    )
                )
                refinement_succeeded = True
                if should_refine:
                    response_data = refined_data
                    if bool(
                        refined_data.get("refinement_accepted", True)
                    ):
                        selected_init_payload = deepcopy(refine_payload)
                else:
                    self.probe_success_count += 1
                self.solver_runtime_ms_total += float(
                    refined_data.get("runtime_ms", 0.0)
                )
                if should_refine and 0 < refined_length < initial_plan_length:
                    self.refinement_improved_count += 1
            except Exception:
                self.failure_count += 1
            finally:
                if should_refine:
                    self._solver_seed_count += 1
                self.query_count += 1
                refinement_query_seconds = perf_counter() - started
                self.query_time_seconds += refinement_query_seconds

        self.last_plan_length = int(response_data.get("total_timesteps", 0))
        self.plan_count += 1
        self.plan_length_total += self.last_plan_length
        self.max_plan_length = max(self.max_plan_length, self.last_plan_length)
        event.update(
            {
                "query_succeeded": True,
                "initial_plan_length": initial_plan_length,
                "selected_plan_length": self.last_plan_length,
                "base_query_seconds": base_query_seconds,
                "base_failure_count": base_failure_count,
                "solver": response_data.get("solver"),
                "native_objective": response_data.get("native_objective"),
                "solver_runtime_ms": response_data.get("runtime_ms"),
                "path_makespan": response_data.get("path_makespan"),
                "sum_of_costs": response_data.get("sum_of_costs"),
                "suboptimality_bound": response_data.get("suboptimality_bound"),
                "planning_horizon": response_data.get("planning_horizon"),
                "starts": [list(position) for position in starts],
                "desired_goals": [
                    list(position) for position in desired_goals
                ],
                "assigned_goals": [list(position) for position in goals],
                "active_mask": [bool(value) for value in active_mask],
                "refinement_invoked": should_refine,
                "probe_invoked": should_probe,
                "outcome_observed": refinement_succeeded,
                "refinement_succeeded": refinement_succeeded,
                "refined_plan_length": refined_length,
                "refinement_benefit_steps": (
                    initial_plan_length - refined_length
                    if refinement_succeeded
                    else None
                ),
                "refinement_query_seconds": refinement_query_seconds,
            }
        )
        self.query_events.append(event)
        self._goal_signature = self._task_goal_signature(
            desired_goals,
            active_mask,
        )
        self._expected_positions = list(starts)
        self._steps_since_replan = 0
        self._remote_init_payload = selected_init_payload
        self._remote_steps_consumed = 0
        self._remote_consumed_actions = []

    def plan(self, obs) -> list:
        obstacles, starts, observation_goals = self._extract_global_state(obs)
        desired_goals, active_mask = self._task_aware_goals(starts, observation_goals)
        current_signature = self._task_goal_signature(
            desired_goals,
            active_mask,
        )
        goals_changed = current_signature != self._goal_signature
        execution_diverged = (
            self._expected_positions is not None
            and tuple(starts) != tuple(self._expected_positions)
        )
        window_expired = (
            self.execution_window > 0
            and self._steps_since_replan >= self.execution_window
        )
        if (
            self._goal_signature is None
            or goals_changed
            or execution_diverged
            or window_expired
        ):
            self._initialize_plan(obstacles, starts, desired_goals, active_mask)

        resp = requests.post(
            f"{self.service_url}/plan",
            json={},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        actions = [int(action) for action in resp.json()["actions"]]
        if len(actions) != len(starts):
            raise RuntimeError(
                f"MAPF service returned {len(actions)} actions for {len(starts)} agents"
            )
        self._expected_positions = self._apply_actions(starts, actions)
        if self.query_events:
            self.query_events[-1].setdefault(
                "execution_attempts",
                [],
            ).append(
                {
                    "starts": [list(position) for position in starts],
                    "actions": actions,
                    "expected_positions": [
                        list(position)
                        for position in self._expected_positions
                    ],
                }
            )
        self._steps_since_replan += 1
        self._remote_steps_consumed += 1
        self._remote_consumed_actions.append(list(actions))
        return actions

    def get_state(self):
        attributes = {
            key: value
            for key, value in vars(self).items()
            if key != "_task_context"
        }
        return {
            "schema_version": "skycausal.rolling-mapf-state.v1",
            "attributes": deepcopy(attributes),
        }

    def set_state(self, state):
        attributes = deepcopy(state.get("attributes", {}))
        vars(self).clear()
        vars(self).update(attributes)
        self._task_context = None
        self.failure_type_counts = defaultdict(
            int,
            dict(self.failure_type_counts),
        )
        self._restore_remote_plan()

    def _restore_remote_plan(self):
        """Deterministically rebuild and seek the stateful MAPF HTTP cache."""
        if self._remote_init_payload is None:
            return
        payload = deepcopy(self._remote_init_payload)
        payload.setdefault("config", {})[
            "keep_shorter_cached_plan"
        ] = False
        response = requests.post(
            f"{self.service_url}/init",
            json=payload,
            timeout=max(
                self.timeout,
                float(payload["config"].get("time_limit_ms", 0)) / 1000.0
                + 1.0,
            ),
        )
        response.raise_for_status()
        expected_actions = list(self._remote_consumed_actions)
        for step in range(self._remote_steps_consumed):
            seek_response = requests.post(
                f"{self.service_url}/plan",
                json={},
                timeout=self.timeout,
            )
            seek_response.raise_for_status()
            restored_actions = [
                int(action)
                for action in seek_response.json()["actions"]
            ]
            if (
                step < len(expected_actions)
                and restored_actions != expected_actions[step]
            ):
                raise RuntimeError(
                    "MAPF cache replay diverged while restoring step "
                    f"{step}: {restored_actions} != {expected_actions[step]}"
                )

    def get_stats(self):
        return {
            "query_count": self.query_count,
            "query_time_seconds": self.query_time_seconds,
            "failure_count": self.failure_count,
            "plan_count": self.plan_count,
            "plan_length_total": self.plan_length_total,
            "max_plan_length": self.max_plan_length,
            "last_plan_length": self.last_plan_length,
            "refinement_count": self.refinement_count,
            "refinement_improved_count": self.refinement_improved_count,
            "probe_count": self.probe_count,
            "probe_success_count": self.probe_success_count,
            "solver_runtime_ms_total": self.solver_runtime_ms_total,
            "path_sum_of_costs_total": self.path_sum_of_costs_total,
            "last_solver_name": self.last_solver_name,
            "last_native_objective": self.last_native_objective,
            "failure_type_counts": dict(self.failure_type_counts),
        }

    def get_query_events(self):
        return list(self.query_events)
