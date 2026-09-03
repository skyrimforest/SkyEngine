"""Uniform-cold and warm-continuity factorial branch execution."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from experiment.skycausal.causal_factorial.dataset import (
    FactorialCausalRecord,
)
from experiment.skycausal.causal_factorial.factorial_recipe import (
    FactorialConfiguration,
)
from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.sequential.transition import (
    TransitionEngine,
    TransitionResult,
    TransitionStatus,
)
from experiment.skycausal.solver_recipe import canonical_hash
from sky_executor.grid_factory.factory.snapshot import (
    ExogenousTape,
    normalize_exogenous_tape,
)


@dataclass(frozen=True)
class FactorialStateMetadata:
    state_id: str
    workload_id: str
    workload_family: str
    map_topology_hash: str
    source_split: str
    state_stratum: str
    feature_vector: Mapping[str, Any] = field(default_factory=dict)


class FactorialBranchExecutor:
    """Execute first-action-aligned outcomes without mutating the root."""

    def __init__(
        self,
        *,
        env_template,
        catalog,
        intervention_horizon: int = 50,
    ):
        if int(intervention_horizon) <= 0:
            raise ValueError("intervention_horizon must be positive")
        self.env_template = env_template
        self.catalog = catalog
        self.intervention_horizon = int(intervention_horizon)
        self.transition_engine = TransitionEngine(
            env_template=env_template,
            catalog=catalog,
        )

    @staticmethod
    def cold_root(
        source_root: SearchNodeState,
        tape: ExogenousTape | Mapping[str, Any],
    ) -> SearchNodeState:
        normalized = normalize_exogenous_tape(tape)
        return SearchNodeState(
            env_snapshot=source_root.env_snapshot,
            active_recipe=None,
            runtime_snapshot=None,
            tape_hash=normalized.digest,
            tape_offset=0,
            physical_step=source_root.physical_step,
            search_depth=0,
        )

    @staticmethod
    def warm_root(
        source_root: SearchNodeState,
        tape: ExogenousTape | Mapping[str, Any],
    ) -> SearchNodeState:
        if (
            source_root.active_recipe is None
            or source_root.runtime_snapshot is None
        ):
            raise ValueError("warm continuity requires an active runtime")
        normalized = normalize_exogenous_tape(tape)
        return SearchNodeState(
            env_snapshot=source_root.env_snapshot,
            active_recipe=source_root.active_recipe,
            runtime_snapshot=source_root.runtime_snapshot,
            tape_hash=normalized.digest,
            tape_offset=0,
            physical_step=source_root.physical_step,
            search_depth=0,
        )

    def _execute(
        self,
        *,
        source_root: SearchNodeState,
        execution_root: SearchNodeState,
        first_action: OrchestrationAction,
        tape: ExogenousTape,
        configuration: FactorialConfiguration,
        metadata: FactorialStateMetadata,
        tape_id: str,
        terminal_max_steps: int,
        initialization_mode: str,
    ) -> FactorialCausalRecord:
        if int(terminal_max_steps) <= 0:
            raise ValueError("terminal_max_steps must be positive")
        template_before = self.env_template.snapshot_hash()
        source_before = source_root.search_state_hash
        transitions: list[TransitionResult] = []
        first_steps = min(
            self.intervention_horizon,
            int(terminal_max_steps),
        )
        first = self.transition_engine.transition(
            execution_root,
            first_action,
            execution_steps=first_steps,
            exogenous_tape=tape,
        )
        transitions.append(first)
        current = first.child_state
        remaining = int(terminal_max_steps) - first.executed_steps
        if (
            first.status is TransitionStatus.SUCCESS
            and current is not None
            and remaining > 0
        ):
            continuation = self.transition_engine.transition(
                current,
                OrchestrationAction.keep(),
                execution_steps=remaining,
                exogenous_tape=tape,
            )
            transitions.append(continuation)

        final = transitions[-1]
        terminal = final.status is TransitionStatus.TERMINAL
        terminal_makespan = (
            float(final.metrics["completed_makespan"])
            if terminal
            else None
        )
        root_unchanged = (
            self.env_template.snapshot_hash() == template_before
            and source_root.search_state_hash == source_before
        )
        if not root_unchanged:
            raise RuntimeError("factorial execution mutated the root")
        status = (
            "TERMINAL"
            if terminal
            else (
                "MAX_STEPS"
                if final.status is TransitionStatus.SUCCESS
                else final.status.value
            )
        )
        return FactorialCausalRecord(
            state_id=metadata.state_id,
            state_hash=source_root.env_snapshot_hash,
            runtime_hash=(
                source_root.runtime_snapshot.digest
                if source_root.runtime_snapshot is not None
                else None
            ),
            workload_id=metadata.workload_id,
            workload_family=metadata.workload_family,
            map_topology_hash=metadata.map_topology_hash,
            source_split=metadata.source_split,
            state_stratum=metadata.state_stratum,
            tape_id=str(tape_id),
            tape_hash=tape.digest,
            recipe_id=configuration.recipe.recipe_id,
            recipe_hash=configuration.recipe.recipe_hash,
            fjsp_level=configuration.fjsp_level,
            assigner_level=configuration.assigner_level,
            mapf_level=configuration.mapf_level,
            initialization_mode=initialization_mode,
            terminal_makespan=terminal_makespan,
            transition_count=len(transitions),
            simulated_steps=sum(
                transition.executed_steps for transition in transitions
            ),
            fallback_count=sum(
                int(transition.fallback_used)
                for transition in transitions
            ),
            terminal_status=status,
            root_unchanged=root_unchanged,
            trajectory_hash=canonical_hash(
                [
                    transition.diagnostics.get("trajectory_hash")
                    for transition in transitions
                ]
            ),
            feature_vector=metadata.feature_vector,
        )

    def execute_cold(
        self,
        *,
        source_root: SearchNodeState,
        tape: ExogenousTape | Mapping[str, Any],
        configuration: FactorialConfiguration,
        metadata: FactorialStateMetadata,
        tape_id: str,
        terminal_max_steps: int,
    ) -> FactorialCausalRecord:
        normalized = normalize_exogenous_tape(tape)
        root = self.cold_root(source_root, normalized)
        return self._execute(
            source_root=source_root,
            execution_root=root,
            first_action=OrchestrationAction.initialize(
                configuration.recipe
            ),
            tape=normalized,
            configuration=configuration,
            metadata=metadata,
            tape_id=tape_id,
            terminal_max_steps=terminal_max_steps,
            initialization_mode="uniform_cold",
        )

    def execute_warm_keep(
        self,
        *,
        source_root: SearchNodeState,
        tape: ExogenousTape | Mapping[str, Any],
        configuration: FactorialConfiguration,
        metadata: FactorialStateMetadata,
        tape_id: str,
        terminal_max_steps: int,
    ) -> FactorialCausalRecord:
        if (
            source_root.active_recipe is None
            or source_root.active_recipe.recipe_hash
            != configuration.recipe.recipe_hash
        ):
            raise ValueError(
                "warm continuity configuration must match active recipe"
            )
        normalized = normalize_exogenous_tape(tape)
        root = self.warm_root(source_root, normalized)
        return self._execute(
            source_root=source_root,
            execution_root=root,
            first_action=OrchestrationAction.keep(),
            tape=normalized,
            configuration=configuration,
            metadata=metadata,
            tape_id=tape_id,
            terminal_max_steps=terminal_max_steps,
            initialization_mode="warm_keep",
        )

    def execute_factorial(
        self,
        *,
        source_root: SearchNodeState,
        tapes: Sequence[tuple[str, ExogenousTape]],
        configurations: Sequence[FactorialConfiguration],
        metadata: FactorialStateMetadata,
        terminal_max_steps: int,
    ) -> tuple[FactorialCausalRecord, ...]:
        records = []
        for tape_id, tape in tapes:
            for configuration in configurations:
                records.append(
                    self.execute_cold(
                        source_root=source_root,
                        tape=tape,
                        configuration=configuration,
                        metadata=metadata,
                        tape_id=tape_id,
                        terminal_max_steps=terminal_max_steps,
                    )
                )
        return tuple(records)
