"""Real FJSP gray-box probes backed by orchestration adapters."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import hashlib
import math
import re
from typing import Any, Callable

from experiment.skycausal.fjsp_orchestration_adapter import (
    StatelessFJSPOrchestrationAdapter,
)
from experiment.skycausal.portfolio_sampling import (
    OptionProbeResult,
    SolverOption,
)
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_orchestration_contract import (
    AdapterCapability,
)
from experiment.skycausal.two_stage_instrumentation import (
    LiveCutoffPolicy,
    OrchestrationBudget,
    TwoStageInstrumentationRunner,
)
from sky_executor.grid_factory.factory.Component.JobSolver.http_solver.online_fjsp_gateway import (
    OnlineFJSPGateway,
)
from sky_executor.grid_factory.factory.Component.JobSolver.plan_revision import (
    ResidualFJSPProblem,
)


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_LIVE_PROBE_CAPABILITIES = (
    AdapterCapability.START.value,
    AdapterCapability.START_RUN.value,
    AdapterCapability.AWAIT_RUN.value,
    AdapterCapability.LIVE_OBSERVE.value,
    AdapterCapability.REQUEST_STOP.value,
    AdapterCapability.EXPORT_INCUMBENT.value,
    AdapterCapability.CLEANUP.value,
    AdapterCapability.AUDIT.value,
)


def _digest_label(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256(value: Any, name: str) -> str:
    normalized = str(value).strip().lower()
    if normalized.startswith("sha256:"):
        normalized = normalized.removeprefix("sha256:")
    if not _SHA256_RE.fullmatch(normalized):
        raise ValueError(f"{name} must be a SHA256 digest")
    return normalized


def _improvement_rate(bundle) -> float | None:
    trace = bundle.metadata.get("solver_progress_trace_audit")
    if not isinstance(trace, Mapping):
        return None
    try:
        initial = float(trace["initial_objective"])
        terminal = float(trace["terminal_objective"])
        elapsed_ms = float(trace["terminal_elapsed_ms"])
    except (KeyError, TypeError, ValueError):
        return None
    if (
        not all(
            math.isfinite(item)
            for item in (initial, terminal, elapsed_ms)
        )
        or elapsed_ms <= 0
    ):
        return None
    return max(0.0, initial - terminal) / elapsed_ms


def _probe_failure_status(result) -> str:
    if bool(result.budget_audit.get("deadline_overrun")):
        return "infrastructure_failure"
    if any(
        audit.operation == AdapterCapability.CLEANUP.value
        and audit.status != "completed"
        for audit in result.operation_audits
    ):
        return "infrastructure_failure"
    statuses = {
        audit.status for audit in result.operation_audits
    }
    if "hard_deadline" in statuses:
        return "hard_deadline"
    if "cancelled" in statuses:
        return "cancelled"
    if (
        result.failure is not None
        and result.failure.get("outcome_class")
        == "algorithmic_failure"
    ):
        return "solver_failure"
    if "no_incumbent_at_guard" in str(result.status):
        return "solver_failure"
    return "infrastructure_failure"


class FJSPOrchestrationProbeEvaluator:
    """Execute one shadow FJSP option within its admitted probe budget."""

    def __init__(
        self,
        *,
        catalog: SolverCatalog,
        problem: ResidualFJSPProblem | Mapping[str, Any],
        snapshot_hash: str,
        scope_hash: str,
        experiment_id: str,
        cluster_id: str,
        gateway_factory: Callable[..., Any] = OnlineFJSPGateway,
        runner_factory: Callable[..., TwoStageInstrumentationRunner] = (
            TwoStageInstrumentationRunner
        ),
    ):
        if not isinstance(catalog, SolverCatalog):
            raise TypeError("catalog must be a SolverCatalog")
        residual = (
            problem
            if isinstance(problem, ResidualFJSPProblem)
            else ResidualFJSPProblem.from_dict(dict(problem))
        )
        self.catalog = catalog
        self.problem = residual
        self.problem_payload = residual.to_dict()
        self.snapshot_hash = _sha256(
            snapshot_hash,
            "snapshot_hash",
        )
        self.scope_hash = _sha256(scope_hash, "scope_hash")
        self.experiment_id = str(experiment_id).strip()
        self.cluster_id = str(cluster_id).strip()
        if not self.experiment_id or not self.cluster_id:
            raise ValueError(
                "experiment_id and cluster_id must not be empty"
            )
        self.gateway_factory = gateway_factory
        self.runner_factory = runner_factory

    def _request_prefix(
        self,
        *,
        option: SolverOption,
        planning_seed: int,
        probe_index: int,
    ) -> str:
        identity = (
            f"{self.experiment_id}|{self.cluster_id}|"
            f"{option.option_hash}|{planning_seed}|{probe_index}"
        )
        return f"portfolio-probe-{_digest_label(identity)[:20]}"

    def _build_adapter(
        self,
        *,
        option: SolverOption,
        probe_budget_ms: int,
        planning_seed: int,
        probe_index: int,
    ) -> tuple[StatelessFJSPOrchestrationAdapter, dict, Any]:
        manifest = self.catalog.resolve_option(option)
        if manifest.domain != "fjsp":
            raise ValueError(
                "FJSP probe evaluator accepts FJSP options only"
            )
        missing = sorted(
            set(_LIVE_PROBE_CAPABILITIES)
            - set(manifest.capabilities)
        )
        if missing:
            raise ValueError(
                f"{manifest.solver_id} cannot run live probes: {missing}"
            )
        config = manifest.execution_config(
            option.config,
            budget_ms=probe_budget_ms,
            planning_seed=planning_seed,
        )
        runtime = manifest.runtime
        timeout_grace_ms = int(
            runtime.get("timeout_grace_ms", 2000)
        )
        gateway = self.gateway_factory(
            service_url=manifest.service_url,
            config=config,
            timeout=max(
                1.0,
                (probe_budget_ms + timeout_grace_ms) / 1000.0,
            ),
            budget_ms=probe_budget_ms,
            cancellation_grace_ms=int(
                runtime.get("cancellation_grace_ms", 50)
            ),
            cancel_ack_timeout_ms=int(
                runtime.get("cancel_ack_timeout_ms", 250)
            ),
            request_id_prefix=self._request_prefix(
                option=option,
                planning_seed=planning_seed,
                probe_index=probe_index,
            ),
        )
        capabilities = set(manifest.capabilities)
        adapter = StatelessFJSPOrchestrationAdapter(
            solver_id=manifest.solver_id,
            solver_version=manifest.solver_version,
            algorithm=manifest.algorithm,
            gateway=gateway,
            supports_warm_start=(
                AdapterCapability.IMPORT_WARM_START.value
                in capabilities
            ),
            require_solver_progress_trace=bool(
                runtime.get(
                    "require_solver_progress_trace",
                    True,
                )
            ),
            supports_live_observe=True,
            supports_cooperative_stop=True,
            safe_switch_boundary=(
                manifest.safe_switch_boundaries[0]
                if manifest.safe_switch_boundaries
                else "no_loaded_transport"
            ),
        )
        missing_adapter = adapter.descriptor.missing_capabilities(
            _LIVE_PROBE_CAPABILITIES
        )
        if missing_adapter:
            raise ValueError(
                "manifest capabilities exceed adapter implementation: "
                f"{list(missing_adapter)}"
            )
        return adapter, config, manifest

    def __call__(
        self,
        candidate,
        probe_budget_ms: int,
        planning_seed: int,
        probe_index: int,
    ) -> OptionProbeResult:
        if not isinstance(candidate, SolverOption):
            raise TypeError(
                "FJSP probe evaluator requires an atomic SolverOption"
            )
        budget_ms = int(probe_budget_ms)
        probe_number = int(probe_index)
        if budget_ms <= 0 or budget_ms > candidate.budget_ms:
            raise ValueError(
                "probe budget must be positive and cannot exceed "
                "the SolverOption budget"
            )
        if probe_number < 0:
            raise ValueError("probe_index must not be negative")
        adapter, execution_config, manifest = self._build_adapter(
            option=candidate,
            probe_budget_ms=budget_ms,
            planning_seed=int(planning_seed),
            probe_index=probe_number,
        )
        finalize_reserve_ms = int(
            manifest.runtime.get(
                "cooperative_finalize_reserve_ms",
                250,
            )
        )
        poll_interval_ms = int(
            manifest.runtime.get("poll_interval_ms", 10)
        )
        if budget_ms <= finalize_reserve_ms:
            raise ValueError(
                "probe budget must exceed cooperative finalize reserve"
            )

        runner = self.runner_factory(
            OrchestrationBudget(
                total_wall_ms=budget_ms,
                commit_reserve_ms=0,
                stage1_budget_ms=budget_ms,
            ),
            live_cutoff_policy=LiveCutoffPolicy(
                cooperative_finalize_reserve_ms=(
                    finalize_reserve_ms
                ),
                poll_interval_ms=poll_interval_ms,
            ),
        )
        result = runner.run_live_single(
            adapter=adapter,
            problem=self.problem_payload,
            budget_context={
                "snapshot_hash": self.snapshot_hash,
                "scope_hash": self.scope_hash,
            },
            experiment_id=self.experiment_id,
            cluster_id=self.cluster_id,
            alternative_id=(
                f"{candidate.option_id}/probe-{probe_number}"
            ),
        )
        elapsed_ms = float(
            result.budget_audit.get("end_to_end_wall_ms", 0.0)
        )
        result_payload = result.to_dict()
        metadata = {
            "catalog_hash": self.catalog.catalog_hash,
            "manifest_hash": manifest.manifest_hash,
            "option_hash": candidate.option_hash,
            "problem_hash": self.problem.input_hash,
            "snapshot_hash": self.snapshot_hash,
            "scope_hash": self.scope_hash,
            "planning_seed": int(planning_seed),
            "probe_index": probe_number,
            "probe_semantics": "fresh_stateless_restart",
            "execution_config": deepcopy(execution_config),
            "instrumentation": result_payload,
        }
        if not result.commit_ready or result.final_bundle is None:
            return OptionProbeResult(
                status=_probe_failure_status(result),
                feasible=False,
                elapsed_ms=elapsed_ms,
                metadata=metadata,
            )

        bundle = result.final_bundle
        return OptionProbeResult(
            status="completed",
            feasible=True,
            elapsed_ms=elapsed_ms,
            objective_value=bundle.objective_value,
            lower_bound=bundle.lower_bound,
            optimality_gap=bundle.optimality_gap,
            improvement_rate=_improvement_rate(bundle),
            metadata={
                **metadata,
                "bundle_hash": bundle.bundle_hash,
                "incumbent_id": bundle.incumbent_id,
                "feasibility_certificate": deepcopy(
                    dict(bundle.feasibility_certificate)
                ),
            },
        )
