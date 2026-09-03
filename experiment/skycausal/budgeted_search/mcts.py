"""Classic UCT allocation over the frozen Depth-2 action tree."""

from __future__ import annotations

import math
import random
from time import perf_counter

from experiment.skycausal.budgeted_search.mcts_node import MCTSNode
from experiment.skycausal.budgeted_search.search_interface import (
    BackendSearchMixin,
    SearchAccumulator,
    make_result,
    wall_clock_exhausted,
)
from experiment.skycausal.budgeted_search.search_tree_artifact import (
    SearchTreeArtifact,
    SearchTreeNodeArtifact,
    node_id,
)


class MCTSSearch(BackendSearchMixin):
    method = "mcts"

    def __init__(
        self,
        *,
        exploration_constant: float = 1.0,
        root_selection_policy: str = "visit_count",
    ):
        constant = float(exploration_constant)
        if constant < 0 or not math.isfinite(constant):
            raise ValueError(
                "exploration_constant must be finite and non-negative"
            )
        if root_selection_policy not in {"visit_count", "mean_value"}:
            raise ValueError(
                "root_selection_policy must be visit_count or mean_value"
            )
        self.exploration_constant = constant
        self.root_selection_policy = root_selection_policy

    def uct_score(self, *, parent_visits: int, child: MCTSNode) -> float:
        if child.visits <= 0:
            return math.inf
        exploitation = float(child.mean_value)
        exploration = self.exploration_constant * math.sqrt(
            math.log(max(1, int(parent_visits))) / child.visits
        )
        return exploitation + exploration

    @staticmethod
    def _choose_with_rng(rng, values):
        ordered = tuple(sorted(values))
        return ordered[rng.randrange(len(ordered))]

    def _select_first_action(
        self,
        *,
        rng,
        root: MCTSNode,
        first_nodes: dict[str, MCTSNode],
        remaining: dict[str, list[str]],
    ) -> str:
        available = [
            action_id for action_id, paths in remaining.items() if paths
        ]
        unvisited = [
            action_id
            for action_id in available
            if action_id not in first_nodes
            or first_nodes[action_id].visits == 0
        ]
        if unvisited:
            return self._choose_with_rng(rng, unvisited)
        return max(
            available,
            key=lambda action_id: (
                self.uct_score(
                    parent_visits=root.visits,
                    child=first_nodes[action_id],
                ),
                action_id,
            ),
        )

    def _final_first_action(
        self,
        first_nodes: dict[str, MCTSNode],
    ) -> str:
        if self.root_selection_policy == "visit_count":
            return max(
                first_nodes,
                key=lambda action_id: (
                    first_nodes[action_id].visits,
                    float(first_nodes[action_id].mean_value),
                    action_id,
                ),
            )
        return max(
            first_nodes,
            key=lambda action_id: (
                float(first_nodes[action_id].mean_value),
                first_nodes[action_id].visits,
                action_id,
            ),
        )

    def search_backend(self, backend, *, budget, seed):
        started = perf_counter()
        rng = random.Random(int(seed))
        root_id = node_id(
            root_state_hash=backend.root_state_hash,
            parent_id=None,
            action_id=None,
        )
        root = MCTSNode(
            node_id=root_id,
            state_hash=backend.root_state_hash,
            parent_id=None,
            incoming_action_id=None,
            depth=0,
        )
        remaining = {
            action_id: [
                path.path_id
                for path in backend.paths_for_first_action(action_id)
            ]
            for action_id in backend.root_action_ids()
        }
        first_nodes: dict[str, MCTSNode] = {}
        leaf_nodes: dict[str, MCTSNode] = {}
        leaf_paths = {}
        rollout_order = []
        accumulator = SearchAccumulator()

        while any(remaining.values()):
            if wall_clock_exhausted(budget, started):
                break
            action_id = self._select_first_action(
                rng=rng,
                root=root,
                first_nodes=first_nodes,
                remaining=remaining,
            )
            action_paths = remaining[action_id]
            path_id = self._choose_with_rng(rng, action_paths)
            path = backend.evaluate(path_id)
            if not accumulator.evaluate(
                backend,
                path,
                budget=budget,
            ):
                break
            action_paths.remove(path_id)
            rollout_order.append(path_id)

            first = first_nodes.get(action_id)
            if first is None:
                first_id = node_id(
                    root_state_hash=backend.root_state_hash,
                    parent_id=root_id,
                    action_id=action_id,
                )
                first = MCTSNode(
                    node_id=first_id,
                    state_hash=path.first_child_state_hash,
                    parent_id=root_id,
                    incoming_action_id=action_id,
                    depth=1,
                )
                first_nodes[action_id] = first
                root.children[action_id] = first_id

            second_action_id = (
                path.actions[1].action_id
                if len(path.actions) > 1
                else None
            )
            leaf_id = node_id(
                root_state_hash=backend.root_state_hash,
                parent_id=first.node_id,
                action_id=second_action_id,
                path_id=path.path_id,
            )
            leaf = MCTSNode(
                node_id=leaf_id,
                state_hash=path.leaf_state_hash,
                parent_id=first.node_id,
                incoming_action_id=second_action_id,
                depth=2,
            )
            first.children[path.path_id] = leaf_id
            leaf_nodes[path.path_id] = leaf
            leaf_paths[path.path_id] = path

            reward = -float(path.evaluation_cost)
            root.backup(reward)
            first.backup(reward)
            leaf.backup(reward)

        if not accumulator.evaluated:
            raise ValueError("MCTS budget cannot evaluate one complete path")
        exact_converged = accumulator.rollout_count == backend.path_count
        if exact_converged:
            selected_first = min(
                accumulator.evaluated,
                key=lambda item: (
                    item.evaluation_cost,
                    item.switch_count,
                    item.path_id,
                ),
            ).first_action_id
        else:
            selected_first = self._final_first_action(first_nodes)

        artifact_nodes = [
            SearchTreeNodeArtifact(
                node_id=root.node_id,
                state_hash=root.state_hash,
                parent_id=None,
                incoming_action_id=None,
                depth=0,
                visit_count=root.visits,
                value_sum=root.value_sum,
                mean_value=root.mean_value,
            )
        ]
        for action_id, first in sorted(first_nodes.items()):
            artifact_nodes.append(
                SearchTreeNodeArtifact(
                    node_id=first.node_id,
                    state_hash=first.state_hash,
                    parent_id=first.parent_id,
                    incoming_action_id=action_id,
                    depth=1,
                    visit_count=first.visits,
                    value_sum=first.value_sum,
                    mean_value=first.mean_value,
                )
            )
        for path_id, leaf in sorted(leaf_nodes.items()):
            path = leaf_paths[path_id]
            artifact_nodes.append(
                SearchTreeNodeArtifact(
                    node_id=leaf.node_id,
                    state_hash=leaf.state_hash,
                    parent_id=leaf.parent_id,
                    incoming_action_id=leaf.incoming_action_id,
                    depth=2,
                    visit_count=leaf.visits,
                    value_sum=leaf.value_sum,
                    mean_value=leaf.mean_value,
                    terminal_evaluations=(
                        {
                            "path_id": path.path_id,
                            "terminal_status": path.terminal_status,
                            "predicted_cost": path.evaluation_cost,
                            "terminal_cost": path.terminal_cost,
                        },
                    ),
                )
            )
        artifact = SearchTreeArtifact(
            method=self.method,
            root_state_hash=backend.root_state_hash,
            seed=seed,
            exploration_constant=self.exploration_constant,
            nodes=tuple(artifact_nodes),
            evaluated_path_ids=tuple(rollout_order),
        )
        result = make_result(
            method=self.method,
            backend=backend,
            accumulator=accumulator,
            artifact=artifact,
            started=started,
            selected_first_action_id=selected_first,
            diagnostics={
                "reward_convention": "reward=-cost",
                "root_selection_policy": self.root_selection_policy,
                "exploration_constant": self.exploration_constant,
                "unique_leaf_evaluations": True,
                "search_rng": "random.Random",
            },
        )
        return result, artifact
