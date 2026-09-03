"""Catalog-driven admission and generation for Phase 3 root candidates."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from experiment.skycausal.runtime_solver_catalog import RuntimeSolverEntry
from experiment.skycausal.solver_manifest import SolverManifest
from experiment.skycausal.solver_recipe import (
    ResearchCandidateAllowlist,
    SolverRecipe,
)
from sky_executor.grid_factory.factory.Component.solver_protocol import (
    SolverDomain,
)


ADMISSION_SCHEMA_VERSION = "skycausal.candidate-admission.v1"

DEFAULT_EXCLUSIONS = MappingProxyType(
    {
        "fjsp.http": "remote shared solver state has no branch isolation",
        "mapf.http": "remote session and snapshot contract are incomplete",
        "assigner.nn": "model artifact, dependency and RNG contract incomplete",
        "fjsp.drl": "DRL model and service snapshot contract not admitted",
        "mapf.gpt": "model artifact and remote session contract incomplete",
        "mapf.python_lacam": "legacy server lacks per-branch session isolation",
        "mapf.python_pibt": "legacy server lacks per-branch session isolation",
        "fjsp.utility_sa": "utility solver uses global RNG without lifecycle",
        "fjsp.utility_ga": "utility solver uses global RNG without lifecycle",
        "fjsp.utility_local_search": (
            "utility solver has no snapshot or budget contract"
        ),
    }
)


@dataclass(frozen=True)
class ExternalSolverGate:
    artifact_digest: str | None = None
    request_id_supported: bool = False
    session_id_supported: bool = False
    explicit_seed: bool = False
    hard_deadline: bool = False
    structured_failure: bool = False
    branch_isolated: bool = False
    snapshot_reconstruction: bool = False
    same_input_replay_validated: bool = False
    quiescent_snapshot_required: bool = False

    @property
    def admitted(self) -> bool:
        return bool(
            self.artifact_digest
            and self.request_id_supported
            and self.session_id_supported
            and self.explicit_seed
            and self.hard_deadline
            and self.structured_failure
            and self.branch_isolated
            and self.snapshot_reconstruction
            and self.same_input_replay_validated
            and self.quiescent_snapshot_required
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_digest": self.artifact_digest,
            "request_id_supported": self.request_id_supported,
            "session_id_supported": self.session_id_supported,
            "explicit_seed": self.explicit_seed,
            "hard_deadline": self.hard_deadline,
            "structured_failure": self.structured_failure,
            "branch_isolated": self.branch_isolated,
            "snapshot_reconstruction": self.snapshot_reconstruction,
            "same_input_replay_validated": (
                self.same_input_replay_validated
            ),
            "quiescent_snapshot_required": (
                self.quiescent_snapshot_required
            ),
            "admitted": self.admitted,
        }


@dataclass(frozen=True)
class CandidateStateContext:
    root_step: int
    active_dynamic_domains: frozenset[SolverDomain] = field(
        default_factory=frozenset
    )
    process_isolated_solver_ids: frozenset[str] = field(
        default_factory=frozenset
    )
    external_gates: Mapping[str, ExternalSolverGate] = field(
        default_factory=dict
    )
    experiment_mode: str = "counterfactual_root"

    def __post_init__(self) -> None:
        if int(self.root_step) < 0:
            raise ValueError("root_step must not be negative")
        object.__setattr__(self, "root_step", int(self.root_step))
        object.__setattr__(
            self,
            "active_dynamic_domains",
            frozenset(SolverDomain(item) for item in self.active_dynamic_domains),
        )
        object.__setattr__(
            self,
            "process_isolated_solver_ids",
            frozenset(
                str(item) for item in self.process_isolated_solver_ids
            ),
        )
        gates = {}
        for solver_id, gate in self.external_gates.items():
            if not isinstance(gate, ExternalSolverGate):
                raise TypeError(
                    "external_gates values must be ExternalSolverGate"
                )
            gates[str(solver_id)] = gate
        object.__setattr__(
            self,
            "external_gates",
            MappingProxyType(dict(sorted(gates.items()))),
        )

    @classmethod
    def from_env(cls, env) -> "CandidateStateContext":
        penv = env.pogema_env
        dynamic_domains: set[SolverDomain] = set()
        if any(
            str(getattr(machine, "status", "OK")).upper() != "OK"
            for machine in penv.machines
        ):
            dynamic_domains.update(
                {SolverDomain.FJSP, SolverDomain.ASSIGNER}
            )
        if any(
            str(status).upper() != "OK"
            for status in getattr(penv, "agv_status", [])
        ):
            dynamic_domains.update(
                {SolverDomain.ASSIGNER, SolverDomain.MAPF}
            )
        blocked_cells = getattr(
            env.exception_injector,
            "_active_obstacles",
            {},
        )
        if blocked_cells:
            dynamic_domains.add(SolverDomain.MAPF)
        return cls(
            root_step=int(env.env_timeline),
            active_dynamic_domains=frozenset(dynamic_domains),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "root_step": self.root_step,
            "active_dynamic_domains": sorted(
                domain.value for domain in self.active_dynamic_domains
            ),
            "process_isolated_solver_ids": sorted(
                self.process_isolated_solver_ids
            ),
            "external_gates": {
                solver_id: gate.to_dict()
                for solver_id, gate in self.external_gates.items()
            },
            "experiment_mode": self.experiment_mode,
        }


@dataclass
class AdmissionResult:
    recipe_id: str
    admitted: bool
    reasons: list[str]
    diagnostics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": ADMISSION_SCHEMA_VERSION,
            "recipe_id": self.recipe_id,
            "admitted": self.admitted,
            "reasons": list(self.reasons),
            "diagnostics": deepcopy(self.diagnostics),
        }


class CandidateAdmissionPolicy:
    """Fail-closed admission based on catalog facts and root state."""

    def __init__(
        self,
        *,
        exclusions: Mapping[str, str] | None = None,
        allowed_experiment_modes: tuple[str, ...] = (
            "counterfactual_root",
        ),
    ):
        self.exclusions = MappingProxyType(
            dict(DEFAULT_EXCLUSIONS if exclusions is None else exclusions)
        )
        self.allowed_experiment_modes = frozenset(
            str(item) for item in allowed_experiment_modes
        )

    @staticmethod
    def _runtime_available(entry: Any) -> tuple[bool, str | None]:
        if isinstance(entry, RuntimeSolverEntry):
            return entry.runtime_available, entry.unavailable_reason
        return True, None

    def check(
        self,
        recipe: SolverRecipe,
        *,
        state_context: CandidateStateContext,
        rollout_config: Any,
        catalog,
    ) -> AdmissionResult:
        reasons: list[str] = []
        diagnostics: dict[str, Any] = {
            "state_context": state_context.to_dict(),
            "recipe_hash": recipe.recipe_hash,
            "solvers": {},
        }
        if state_context.experiment_mode not in self.allowed_experiment_modes:
            reasons.append(
                "experiment mode is not admitted: "
                f"{state_context.experiment_mode}"
            )

        expected_domains = (
            (recipe.fjsp_solver_id, SolverDomain.FJSP),
            (recipe.assigner_solver_id, SolverDomain.ASSIGNER),
            (recipe.mapf_solver_id, SolverDomain.MAPF),
        )
        for solver_id, expected_domain in expected_domains:
            excluded_reason = self.exclusions.get(solver_id)
            if excluded_reason is not None:
                reasons.append(f"{solver_id}: excluded: {excluded_reason}")
            try:
                entry = catalog.get(solver_id)
                capability = catalog.capability(solver_id)
            except (KeyError, ValueError) as exc:
                reasons.append(f"{solver_id}: catalog lookup failed: {exc}")
                continue

            available, unavailable_reason = self._runtime_available(entry)
            solver_diagnostics = {
                "entry_type": (
                    "runtime"
                    if isinstance(entry, RuntimeSolverEntry)
                    else "external_manifest"
                ),
                "runtime_available": available,
                "unavailable_reason": unavailable_reason,
                "capability": capability.to_dict(),
            }
            diagnostics["solvers"][solver_id] = solver_diagnostics

            if capability.domain is not expected_domain:
                reasons.append(
                    f"{solver_id}: expected domain "
                    f"{expected_domain.value}, got {capability.domain.value}"
                )
            if not available:
                reasons.append(
                    f"{solver_id}: runtime unavailable: "
                    f"{unavailable_reason or 'unknown reason'}"
                )
            if not capability.online:
                reasons.append(f"{solver_id}: online capability is required")
            if not capability.snapshot_compatible:
                reasons.append(
                    f"{solver_id}: snapshot compatibility is required"
                )
            if capability.mutates_observation:
                reasons.append(
                    f"{solver_id}: observation mutation is not branch-safe"
                )
            if (
                capability.uses_global_rng
                and solver_id
                not in state_context.process_isolated_solver_ids
            ):
                reasons.append(
                    f"{solver_id}: global RNG requires process isolation"
                )
            if (
                expected_domain in state_context.active_dynamic_domains
                and not capability.supports_dynamic_failure
            ):
                reasons.append(
                    f"{solver_id}: active {expected_domain.value} "
                    "dynamic condition is unsupported"
                )

            requires_external_gate = (
                isinstance(entry, SolverManifest)
                or solver_id in {
                    "fjsp.online_fjsp",
                    "mapf.rolling_mapf_http",
                }
            )
            if requires_external_gate:
                gate = state_context.external_gates.get(solver_id)
                solver_diagnostics["external_gate"] = (
                    gate.to_dict() if gate is not None else None
                )
                if gate is None or not gate.admitted:
                    reasons.append(
                        f"{solver_id}: external solver remains shadow; "
                        "isolation gate is incomplete"
                    )

        diagnostics["rollout"] = {
            "until_terminal": bool(
                getattr(rollout_config, "until_terminal", False)
            ),
            "horizon_steps": getattr(
                rollout_config,
                "horizon_steps",
                None,
            ),
            "max_steps": getattr(rollout_config, "max_steps", None),
        }
        return AdmissionResult(
            recipe_id=recipe.recipe_id,
            admitted=not reasons,
            reasons=reasons,
            diagnostics=diagnostics,
        )


class CandidateGenerator:
    """Filter a fixed research allowlist; never execute candidates."""

    def __init__(
        self,
        allowlist: ResearchCandidateAllowlist | None = None,
    ):
        self.allowlist = (
            allowlist
            if allowlist is not None
            else ResearchCandidateAllowlist.phase3_default()
        )
        self.last_results: tuple[AdmissionResult, ...] = ()

    def generate(
        self,
        state_context: CandidateStateContext,
        *,
        catalog,
        policy: CandidateAdmissionPolicy,
        rollout_config: Any,
    ) -> list[SolverRecipe]:
        results = tuple(
            policy.check(
                recipe,
                state_context=state_context,
                rollout_config=rollout_config,
                catalog=catalog,
            )
            for recipe in self.allowlist.recipes
        )
        self.last_results = results
        return [
            recipe
            for recipe, result in zip(self.allowlist.recipes, results)
            if result.admitted
        ]
