"""Fail-closed feasibility audit for the preregistered factor space."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from experiment.skycausal.causal_factorial.branch_executor import (
    FactorialBranchExecutor,
    FactorialStateMetadata,
)
from experiment.skycausal.causal_factorial.factorial_recipe import (
    ASSIGNER_LEVELS,
    FJSP_LEVELS,
    MAPF_LEVELS,
    FactorialConfiguration,
)
from experiment.skycausal.counterfactual_evaluation import (
    RecipeRuntime,
    RolloutConfig,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.sequential.sequential_admission import (
    SequentialAdmissionPolicy,
)
from experiment.skycausal.solver_recipe import canonical_hash
from sky_executor.grid_factory.factory.snapshot import ExogenousTape


FACTOR_SPACE_AUDIT_SCHEMA_VERSION = "skycausal.factor-space-audit.v1"


@dataclass(frozen=True)
class FactorCellAudit:
    cell_id: str
    recipe_id: str
    recipe_hash: str
    analysis_only: bool
    constructible: bool
    admission_passed: bool
    admission_reasons: tuple[str, ...]
    catalog_deterministic: bool
    same_state_cold_init_passed: bool
    replay_deterministic: bool
    order_invariant: bool
    terminal_rollout_succeeded: bool
    root_unchanged: bool
    tape_hash_matched: bool
    terminal_makespan: float | None
    trajectory_hash: str | None

    @property
    def passed(self) -> bool:
        return all(
            (
                self.constructible,
                self.admission_passed,
                self.same_state_cold_init_passed,
                self.replay_deterministic,
                self.order_invariant,
                self.terminal_rollout_succeeded,
                self.root_unchanged,
                self.tape_hash_matched,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_id": self.cell_id,
            "recipe_id": self.recipe_id,
            "recipe_hash": self.recipe_hash,
            "analysis_only": self.analysis_only,
            "constructible": self.constructible,
            "admission_passed": self.admission_passed,
            "admission_reasons": list(self.admission_reasons),
            "catalog_deterministic": self.catalog_deterministic,
            "same_state_cold_init_passed": (
                self.same_state_cold_init_passed
            ),
            "replay_deterministic": self.replay_deterministic,
            "order_invariant": self.order_invariant,
            "terminal_rollout_succeeded": (
                self.terminal_rollout_succeeded
            ),
            "root_unchanged": self.root_unchanged,
            "tape_hash_matched": self.tape_hash_matched,
            "terminal_makespan": self.terminal_makespan,
            "trajectory_hash": self.trajectory_hash,
            "passed": self.passed,
        }


@dataclass(frozen=True)
class FactorSpaceAudit:
    state_id: str
    state_hash: str
    tape_hash: str
    cells: tuple[FactorCellAudit, ...]
    fjsp_gate: dict[str, Any]
    active_dynamic_domains: tuple[str, ...]
    schema_version: str = FACTOR_SPACE_AUDIT_SCHEMA_VERSION

    @property
    def complete_assigner_mapf_product(self) -> bool:
        return (
            len(self.cells) == len(ASSIGNER_LEVELS) * len(MAPF_LEVELS)
            and all(cell.passed for cell in self.cells)
        )

    @property
    def digest(self) -> str:
        return canonical_hash(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "state_id": self.state_id,
            "state_hash": self.state_hash,
            "tape_hash": self.tape_hash,
            "factor_levels": {
                "fjsp": list(FJSP_LEVELS),
                "assigner": list(ASSIGNER_LEVELS),
                "mapf": list(MAPF_LEVELS),
            },
            "fjsp_gate": self.fjsp_gate,
            "active_dynamic_domains": list(self.active_dynamic_domains),
            "cells": [cell.to_dict() for cell in self.cells],
            "complete_assigner_mapf_product": (
                self.complete_assigner_mapf_product
            ),
        }


class FactorSpaceAuditor:
    def __init__(
        self,
        *,
        env_template,
        catalog,
        intervention_horizon: int = 50,
    ):
        self.env_template = env_template
        self.catalog = catalog
        self.executor = FactorialBranchExecutor(
            env_template=env_template,
            catalog=catalog,
            intervention_horizon=intervention_horizon,
        )

    def audit(
        self,
        *,
        source_root: SearchNodeState,
        tape: ExogenousTape,
        configurations: tuple[FactorialConfiguration, ...],
        metadata: FactorialStateMetadata,
        tape_id: str,
        terminal_max_steps: int,
    ) -> FactorSpaceAudit:
        cold_root = self.executor.cold_root(source_root, tape)
        rollout = RolloutConfig.terminal(max_steps=terminal_max_steps)
        admission = SequentialAdmissionPolicy(
            catalog=self.catalog,
            env_template=self.env_template,
        )
        admission.actions(
            cold_root,
            [configuration.recipe for configuration in configurations],
            rollout_config=rollout,
        )
        admissions = {
            result.action.target_recipe.recipe_id: result
            for result in admission.last_results
            if result.action.target_recipe is not None
        }
        physical = admission._state_context(cold_root)
        constructible = {}
        for configuration in configurations:
            try:
                runtime = RecipeRuntime(
                    configuration.recipe,
                    catalog=self.catalog,
                )
                runtime.verify_state_roundtrip()
                constructible[configuration.recipe.recipe_id] = True
            except Exception:
                constructible[configuration.recipe.recipe_id] = False

        first_pass = {}
        second_pass = {}
        for configuration in configurations:
            recipe_id = configuration.recipe.recipe_id
            admission_result = admissions.get(recipe_id)
            if not (
                constructible[recipe_id]
                and admission_result is not None
                and admission_result.admitted
            ):
                continue
            first_pass[configuration.recipe.recipe_id] = (
                self.executor.execute_cold(
                    source_root=source_root,
                    tape=tape,
                    configuration=configuration,
                    metadata=metadata,
                    tape_id=tape_id,
                    terminal_max_steps=terminal_max_steps,
                )
            )
        for configuration in reversed(configurations):
            recipe_id = configuration.recipe.recipe_id
            admission_result = admissions.get(recipe_id)
            if not (
                constructible[recipe_id]
                and admission_result is not None
                and admission_result.admitted
            ):
                continue
            second_pass[configuration.recipe.recipe_id] = (
                self.executor.execute_cold(
                    source_root=source_root,
                    tape=tape,
                    configuration=configuration,
                    metadata=metadata,
                    tape_id=tape_id,
                    terminal_max_steps=terminal_max_steps,
                )
            )

        cells = []
        for configuration in configurations:
            recipe_id = configuration.recipe.recipe_id
            admission_result = admissions.get(recipe_id)
            catalog_deterministic = all(
                self.catalog.capability(solver_id).deterministic
                for solver_id in configuration.recipe.solver_ids
            )
            if recipe_id not in first_pass:
                cells.append(
                    FactorCellAudit(
                        cell_id=configuration.cell_id,
                        recipe_id=recipe_id,
                        recipe_hash=configuration.recipe.recipe_hash,
                        analysis_only=configuration.analysis_only,
                        constructible=constructible[recipe_id],
                        admission_passed=False,
                        admission_reasons=tuple(
                            admission_result.reasons
                            if admission_result is not None
                            else ("missing fail-closed admission result",)
                        ),
                        catalog_deterministic=catalog_deterministic,
                        same_state_cold_init_passed=False,
                        replay_deterministic=False,
                        order_invariant=False,
                        terminal_rollout_succeeded=False,
                        root_unchanged=True,
                        tape_hash_matched=False,
                        terminal_makespan=None,
                        trajectory_hash=None,
                    )
                )
                continue
            first = first_pass[recipe_id]
            second = second_pass[recipe_id]
            same_outcome = (
                first.terminal_status == second.terminal_status
                and first.terminal_makespan == second.terminal_makespan
                and first.trajectory_hash == second.trajectory_hash
                and first.simulated_steps == second.simulated_steps
            )
            cells.append(
                FactorCellAudit(
                    cell_id=configuration.cell_id,
                    recipe_id=recipe_id,
                    recipe_hash=configuration.recipe.recipe_hash,
                    analysis_only=configuration.analysis_only,
                    constructible=constructible[recipe_id],
                    admission_passed=bool(
                        admission_result
                        and admission_result.admitted
                    ),
                    admission_reasons=tuple(
                        admission_result.reasons
                        if admission_result is not None
                        else ("missing fail-closed admission result",)
                    ),
                    catalog_deterministic=catalog_deterministic,
                    same_state_cold_init_passed=(
                        first.state_hash == source_root.env_snapshot_hash
                        and second.state_hash
                        == source_root.env_snapshot_hash
                    ),
                    replay_deterministic=same_outcome,
                    order_invariant=same_outcome,
                    terminal_rollout_succeeded=(
                        first.valid_terminal and second.valid_terminal
                    ),
                    root_unchanged=(
                        first.root_unchanged and second.root_unchanged
                    ),
                    tape_hash_matched=(
                        first.tape_hash == tape.digest
                        and second.tape_hash == tape.digest
                    ),
                    terminal_makespan=first.terminal_makespan,
                    trajectory_hash=first.trajectory_hash,
                )
            )
        return FactorSpaceAudit(
            state_id=metadata.state_id,
            state_hash=source_root.env_snapshot_hash,
            tape_hash=tape.digest,
            cells=tuple(cells),
            fjsp_gate={
                "status": "GATED",
                "admitted_levels": ["greedy"],
                "second_level_available": False,
                "rejected_candidate": "fjsp.online_fjsp",
                "reason": (
                    "dynamic online CP-SAT remains a Safety/execution "
                    "recipe with an external isolation gate; it is not an "
                    "equal-status deterministic optimization level"
                ),
            },
            active_dynamic_domains=tuple(
                sorted(domain.value for domain in physical.active_dynamic_domains)
            ),
        )
