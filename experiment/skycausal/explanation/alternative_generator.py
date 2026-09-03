"""Bounded generators for legal local counterfactual alternatives."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from typing import Any

from experiment.skycausal.counterfactual_evaluation import (
    RolloutConfig,
    preserve_process_rng,
)
from experiment.skycausal.explanation.intervention import (
    AssignmentIntervention,
    RouteIntervention,
)
from experiment.skycausal.explanation.paired_execution import (
    PairedBranchExecutor,
)
from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.sequential.sequential_admission import (
    SequentialAdmissionPolicy,
)
from experiment.skycausal.solver_recipe import SolverRecipe


class CounterfactualAlternativeGenerator:
    """Generate a small canonical set of executable alternatives."""

    def __init__(
        self,
        *,
        env_template,
        catalog,
        external_gates: dict[str, Any] | None = None,
        max_assignment_alternatives: int = 3,
        max_route_alternatives: int = 3,
    ):
        self.env_template = env_template
        self.catalog = catalog
        self.max_assignment_alternatives = max(
            1,
            int(max_assignment_alternatives),
        )
        self.max_route_alternatives = max(
            1,
            int(max_route_alternatives),
        )
        self.executor = PairedBranchExecutor(
            env_template=env_template,
            catalog=catalog,
        )
        self.admission = SequentialAdmissionPolicy(
            catalog=catalog,
            env_template=env_template,
            external_gates=external_gates,
        )

    def solver_alternatives(
        self,
        node_state: SearchNodeState,
        candidate_recipes: Sequence[SolverRecipe],
        *,
        actual_action: OrchestrationAction,
        terminal_max_steps: int = 256,
    ) -> tuple[OrchestrationAction, ...]:
        actions = self.admission.actions(
            node_state,
            candidate_recipes,
            rollout_config=RolloutConfig.terminal(
                max_steps=terminal_max_steps
            ),
        )
        actual_id = actual_action.canonicalize(
            node_state.active_recipe
        ).action_id
        return tuple(
            sorted(
                (
                    action
                    for action in actions
                    if action.action_id != actual_id
                ),
                key=lambda item: item.action_id,
            )
        )

    def assignment_alternatives(
        self,
        node_state: SearchNodeState,
    ) -> tuple[AssignmentIntervention, ...]:
        actions = self.executor.probe_actions(node_state)
        assignments = actions["assign_actions"]["assignments"]
        with preserve_process_rng():
            branch = self.env_template.clone_from_snapshot(
                node_state.env_snapshot
            )
            agents = {
                int(agent.id): agent
                for agent in branch.observe()[
                    "task_observation"
                ]["agents"]
            }
        idle_unassigned = [
            agent_id
            for agent_id, agent in sorted(agents.items())
            if (
                str(getattr(agent, "status", "OK")) == "OK"
                and getattr(agent, "current_task", None) is None
                and assignments.get(agent_id) is None
            )
        ]
        alternatives = []
        for actual_agent_id, task in sorted(
            assignments.items(),
            key=lambda item: int(item[0]),
        ):
            if task is None:
                continue
            for alternative_agent_id in idle_unassigned:
                if int(actual_agent_id) == alternative_agent_id:
                    continue
                alternatives.append(
                    AssignmentIntervention(
                        task_id=int(task.task_id),
                        actual_agv_id=int(actual_agent_id),
                        alternative_agv_id=alternative_agent_id,
                    )
                )
        alternatives.sort(key=lambda item: item.intervention_id)
        return tuple(
            alternatives[: self.max_assignment_alternatives]
        )

    def route_alternatives(
        self,
        node_state: SearchNodeState,
        *,
        max_override_steps: int = 50,
        agent_id: int | None = None,
    ) -> tuple[RouteIntervention, ...]:
        with preserve_process_rng():
            branch = self.env_template.clone_from_snapshot(
                node_state.env_snapshot
            )
            penv = branch.pogema_env
            candidates = []
            for current_agent_id, task in enumerate(
                penv.agv_current_task
            ):
                if task is None or task.current_goal is None:
                    continue
                if (
                    agent_id is not None
                    and current_agent_id != int(agent_id)
                ):
                    continue
                if str(penv.agv_status[current_agent_id]) != "OK":
                    continue
                start = tuple(penv.grid.positions_xy[current_agent_id])
                goal = tuple(task.current_goal)
                paths = self._k_shortest_simple_paths(
                    penv.grid.obstacles,
                    start,
                    goal,
                    self.max_route_alternatives,
                )
                for index, path in enumerate(paths):
                    candidates.append(
                        RouteIntervention(
                            agent_id=current_agent_id,
                            task_id=int(task.task_id),
                            path=path,
                            max_override_steps=max_override_steps,
                            label=(
                                "shortest"
                                if index == 0
                                else f"alternative-{index + 1}"
                            ),
                        )
                    )
        candidates.sort(key=lambda item: item.intervention_id)
        return tuple(candidates[: self.max_route_alternatives])

    @staticmethod
    def _k_shortest_simple_paths(
        obstacles,
        start: tuple[int, int],
        goal: tuple[int, int],
        count: int,
        *,
        max_expansions: int = 30000,
        detour_limit: int = 8,
    ) -> tuple[tuple[tuple[int, int], ...], ...]:
        start = tuple(start)
        goal = tuple(goal)
        if start == goal:
            return ()
        height, width = obstacles.shape
        queue = deque([(start,)])
        results: list[tuple[tuple[int, int], ...]] = []
        shortest_length: int | None = None
        expansions = 0
        while queue and len(results) < int(count):
            path = queue.popleft()
            current = path[-1]
            if current == goal:
                length = len(path) - 1
                if shortest_length is None:
                    shortest_length = length
                results.append(path)
                continue
            if (
                shortest_length is not None
                and len(path) - 1 >= shortest_length + detour_limit
            ):
                continue
            for delta in ((-1, 0), (0, -1), (0, 1), (1, 0)):
                nxt = current[0] + delta[0], current[1] + delta[1]
                if (
                    not 0 <= nxt[0] < height
                    or not 0 <= nxt[1] < width
                    or int(obstacles[nxt]) != 0
                    or nxt in path
                ):
                    continue
                queue.append(path + (nxt,))
                expansions += 1
                if expansions >= max_expansions:
                    return tuple(results)
        return tuple(results)
