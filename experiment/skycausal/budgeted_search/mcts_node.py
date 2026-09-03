"""Mutable UCT statistics kept separate from SearchNodeState identity."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class MCTSNode:
    node_id: str
    state_hash: str
    parent_id: str | None
    incoming_action_id: str | None
    depth: int
    visits: int = 0
    value_sum: float = 0.0
    children: dict[str, str] = field(default_factory=dict)
    unexpanded_path_ids: list[str] = field(default_factory=list)

    @property
    def mean_value(self) -> float | None:
        if self.visits <= 0:
            return None
        return self.value_sum / self.visits

    def backup(self, reward: float) -> None:
        self.visits += 1
        self.value_sum += float(reward)
