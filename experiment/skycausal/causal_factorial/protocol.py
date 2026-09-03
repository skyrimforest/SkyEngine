"""Frozen protocol identity and scale gates for Phase 5D."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from experiment.skycausal.causal_factorial.factorial_recipe import (
    FactorialConfiguration,
)
from experiment.skycausal.solver_recipe import canonical_hash
from sky_executor.grid_factory.factory.snapshot import ExogenousTape


FACTORIAL_PROTOCOL_SCHEMA_VERSION = "skycausal.factorial-protocol.v1"


@dataclass(frozen=True)
class FactorialStateSpec:
    state_id: str
    state_hash: str
    runtime_hash: str | None
    workload_id: str
    workload_family: str
    map_topology_hash: str
    source_split: str
    state_stratum: str
    failure_class: str
    source_policy: str
    source_episode_id: str
    source_step: int
    feature_vector: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "state_id": self.state_id,
            "state_hash": self.state_hash,
            "runtime_hash": self.runtime_hash,
            "workload_id": self.workload_id,
            "workload_family": self.workload_family,
            "map_topology_hash": self.map_topology_hash,
            "source_split": self.source_split,
            "state_stratum": self.state_stratum,
            "failure_class": self.failure_class,
            "source_policy": self.source_policy,
            "source_episode_id": self.source_episode_id,
            "source_step": self.source_step,
            "feature_vector": deepcopy(dict(self.feature_vector)),
        }


@dataclass(frozen=True)
class FactorialProtocol:
    run_kind: str
    states: tuple[FactorialStateSpec, ...]
    tapes_by_state: Mapping[
        str,
        tuple[tuple[str, ExogenousTape], ...],
    ]
    configurations: tuple[FactorialConfiguration, ...]
    source_hashes: Mapping[str, str] = field(default_factory=dict)
    intervention_horizon: int = 50
    continuation_policy: str = "KEEP_TO_TERMINAL"
    outcome: str = "terminal_makespan"
    schema_version: str = FACTORIAL_PROTOCOL_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != FACTORIAL_PROTOCOL_SCHEMA_VERSION:
            raise ValueError("unsupported factorial protocol schema")
        if self.run_kind not in {"feasibility", "pilot", "formal"}:
            raise ValueError("run_kind must be feasibility, pilot or formal")
        if int(self.intervention_horizon) != 50:
            raise ValueError("Phase 5D intervention horizon is frozen at 50")
        if self.continuation_policy != "KEEP_TO_TERMINAL":
            raise ValueError("Phase 5D continuation policy is frozen")
        if self.outcome != "terminal_makespan":
            raise ValueError("Phase 5D primary outcome is frozen")
        if (
            not self.states
            or not self.tapes_by_state
            or not self.configurations
        ):
            raise ValueError("states, tapes and configurations are required")
        state_ids = {state.state_id for state in self.states}
        if len(state_ids) != len(self.states):
            raise ValueError("state_id values must be unique")
        if set(self.tapes_by_state) != state_ids:
            raise ValueError(
                "tapes_by_state keys must exactly match protocol states"
            )
        tape_id_sequences = []
        for state_id in sorted(state_ids):
            tapes = self.tapes_by_state[state_id]
            tape_ids = tuple(tape_id for tape_id, _tape in tapes)
            if not tape_ids:
                raise ValueError(f"{state_id} has no ExogenousTapes")
            if len(tape_ids) != len(set(tape_ids)):
                raise ValueError(
                    f"{state_id} tape_id values must be unique"
                )
            tape_id_sequences.append(tape_ids)
        if len(set(tape_id_sequences)) != 1:
            raise ValueError(
                "all states must use the same preregistered Tape IDs"
            )
        tape_count = len(tape_id_sequences[0])
        if self.run_kind == "pilot":
            if len(self.states) < 12 or tape_count < 10:
                raise ValueError("pilot requires >=12 states and >=10 Tapes")
        if self.run_kind == "formal":
            if len(self.states) < 24 or tape_count < 20:
                raise ValueError("formal requires >=24 states and >=20 Tapes")
            if any(
                state.source_split != "formal_test"
                for state in self.states
            ):
                raise ValueError(
                    "formal protocol may contain only formal_test states"
                )
            no_failure = sum(
                state.failure_class == "no_failure"
                for state in self.states
            )
            if no_failure * 2 < len(self.states):
                raise ValueError(
                    "formal protocol requires at least 50% no-failure states"
                )

    @property
    def fingerprint(self) -> str:
        return canonical_hash(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_kind": self.run_kind,
            "intervention_horizon": self.intervention_horizon,
            "continuation_policy": self.continuation_policy,
            "outcome": self.outcome,
            "causal_scope": "simulator_conditional",
            "initialization_semantics": "uniform_cold",
            "state_count": len(self.states),
            "tape_count": len(
                next(iter(self.tapes_by_state.values()))
            ),
            "configuration_count": len(self.configurations),
            "states": [state.to_dict() for state in self.states],
            "tapes_by_state": {
                state_id: [
                    {
                        "tape_id": tape_id,
                        "tape_hash": tape.digest,
                        "tape": tape.to_dict(),
                    }
                    for tape_id, tape in tapes
                ]
                for state_id, tapes in sorted(
                    self.tapes_by_state.items()
                )
            },
            "configurations": [
                configuration.to_dict()
                for configuration in self.configurations
            ],
            "source_hashes": dict(sorted(self.source_hashes.items())),
            "forbidden_work": [
                "causal_uct",
                "mcts_tree_policy_modification",
                "learned_policy_or_value",
                "phase7_benchmark",
            ],
        }

    @classmethod
    def verify_fingerprint(
        cls,
        payload: Mapping[str, Any],
        *,
        expected: str,
    ) -> None:
        if canonical_hash(payload) != expected:
            raise ValueError("factorial protocol fingerprint mismatch")


def paired_tape_identity(
    tapes: Sequence[tuple[str, ExogenousTape]],
) -> tuple[dict[str, str], ...]:
    return tuple(
        {
            "tape_id": str(tape_id),
            "tape_hash": tape.digest,
        }
        for tape_id, tape in tapes
    )
