"""Auditable state-conditioned execution-value prediction for solver plans."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from experiment.skycausal.portfolio_sampling import (
    OptionProbeResult,
    SolverOption,
)
from experiment.skycausal.solver_orchestration_contract import (
    PortableIncumbentBundle,
)
from sky_executor.grid_factory.factory.Component.JobSolver.plan_revision import (
    ResidualFJSPProblem,
)


EXECUTION_VALUE_FEATURE_SCHEMA_VERSION = (
    "skycausal.execution-value-features.v1"
)
EXECUTION_VALUE_MODEL_SCHEMA_VERSION = (
    "skycausal.execution-value-model.v1"
)
EXECUTION_VALUE_PREDICTION_SCHEMA_VERSION = (
    "skycausal.execution-value-prediction.v1"
)
EXECUTION_VALUE_OUTCOME_SCHEMA_VERSION = (
    "skycausal.execution-value-outcome.v3"
)

_PREDICTION_STATUSES = {
    "features_only",
    "predicted",
    "abstained",
    "prediction_failure",
}


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(
        value,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _finite(value: Any, name: str) -> float:
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(normalized):
        raise ValueError(f"{name} must be finite")
    return normalized


def _finite_mapping(value: Mapping[str, Any], name: str) -> dict[str, float]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return {
        str(key): _finite(item, f"{name}.{key}")
        for key, item in value.items()
    }


def _number_or_default(value: Any, default: float) -> float:
    if value is None:
        return float(default)
    try:
        normalized = float(value)
    except (TypeError, ValueError):
        return float(default)
    return normalized if math.isfinite(normalized) else float(default)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _standard_deviation(values: list[float]) -> float:
    if not values:
        return 0.0
    mean = _mean(values)
    return math.sqrt(
        sum((value - mean) ** 2 for value in values) / len(values)
    )


def _manhattan(source: Any, destination: Any) -> float:
    if source is None or destination is None:
        return 0.0
    if len(source) != 2 or len(destination) != 2:
        return 0.0
    return float(
        abs(int(source[0]) - int(destination[0]))
        + abs(int(source[1]) - int(destination[1]))
    )


def _operation_specs(problem: ResidualFJSPProblem) -> list[dict]:
    return [
        dict(operation)
        for job in problem.jobs
        for operation in job.get("operations", [])
    ]


def _state_features(
    state_context: Mapping[str, Any],
    problem: ResidualFJSPProblem,
) -> dict[str, float]:
    machines = list(state_context.get("machines", []))
    agent_tasks = list(state_context.get("agent_tasks", []))
    operations = _operation_specs(problem)
    reschedulable = set(problem.reschedulable_operations)
    remaining_minimums = []
    job_work = {}
    for job in problem.jobs:
        total = 0.0
        for operation in job.get("operations", []):
            if operation.get("operation") not in reschedulable:
                continue
            alternatives = operation.get("alternatives", [])
            if alternatives:
                duration = min(
                    float(item["processing_time"])
                    for item in alternatives
                )
                remaining_minimums.append(duration)
                total += duration
        job_work[str(job.get("job_id"))] = total
    machine_count = max(1, len(problem.machines))
    processing_sum = sum(remaining_minimums)
    job_chain_lb = max(job_work.values(), default=0.0)
    load_lb = processing_sum / machine_count
    queue_lengths = [
        float(len(machine.get("queue", []))) for machine in machines
    ]
    repairs = [
        float(machine.get("repair_remaining", 0.0))
        for machine in machines
    ]
    active_transports = [
        transport
        for transport in problem.transports
        if str(transport.get("status", "")).upper()
        not in {"FINISHED", "COMPLETED", "CANCELLED"}
    ]
    return {
        "state.current_time": float(problem.current_time),
        "state.job_count": float(len(problem.jobs)),
        "state.machine_count": float(len(problem.machines)),
        "state.operation_count": float(len(operations)),
        "state.reschedulable_operation_count": float(
            len(problem.reschedulable_operations)
        ),
        "state.frozen_operation_count": float(
            len(problem.frozen_operations)
        ),
        "state.down_machine_count": float(
            sum(
                str(machine.get("status", "")).upper() != "OK"
                for machine in machines
            )
        ),
        "state.queue_total": sum(queue_lengths),
        "state.queue_max": max(queue_lengths, default=0.0),
        "state.repair_remaining_total": sum(repairs),
        "state.repair_remaining_max": max(repairs, default=0.0),
        "state.agent_count": float(len(agent_tasks)),
        "state.loaded_agent_count": float(
            sum(
                bool(task and task.get("loaded"))
                for task in agent_tasks
            )
        ),
        "state.active_transport_count": float(len(active_transports)),
        "state.processing_work_sum_lb": processing_sum,
        "state.job_chain_lb": job_chain_lb,
        "state.machine_load_lb": load_lb,
        "state.undercooked_completion_lb": max(job_chain_lb, load_lb),
    }


def _plan_features(
    bundle: PortableIncumbentBundle,
    problem: ResidualFJSPProblem,
) -> dict[str, float]:
    schedule = list(bundle.payload.get("schedule", []))
    transfers = list(bundle.payload.get("transfer_requests", []))
    durations = [
        float(item["expected_end"]) - float(item["start_time"])
        for item in schedule
    ]
    machine_loads = {
        int(machine["machine_id"]): 0.0 for machine in problem.machines
    }
    machine_operations = {
        int(machine["machine_id"]): 0 for machine in problem.machines
    }
    for action, duration in zip(schedule, durations):
        machine_id = int(action["machine_id"])
        machine_loads[machine_id] = (
            machine_loads.get(machine_id, 0.0) + duration
        )
        machine_operations[machine_id] = (
            machine_operations.get(machine_id, 0) + 1
        )
    loads = list(machine_loads.values())
    operation_counts = [
        float(value) for value in machine_operations.values()
    ]
    distances = [
        _manhattan(item.get("source"), item.get("destination"))
        for item in transfers
    ]
    destination_counts = {}
    for item in transfers:
        destination = item.get("destination")
        key = None if destination is None else tuple(destination)
        destination_counts[key] = destination_counts.get(key, 0) + 1
    starts = [
        float(action["start_time"]) for action in schedule
    ]
    ends = [
        float(action["expected_end"]) for action in schedule
    ]
    return {
        "plan.objective_value": float(bundle.objective_value),
        "plan.operation_count": float(len(schedule)),
        "plan.processing_duration_sum": sum(durations),
        "plan.processing_duration_max": max(durations, default=0.0),
        "plan.start_delay": max(
            0.0,
            min(starts, default=float(problem.current_time))
            - float(problem.current_time),
        ),
        "plan.planned_span": (
            max(ends, default=float(problem.current_time))
            - float(problem.current_time)
        ),
        "plan.machine_load_max": max(loads, default=0.0),
        "plan.machine_load_std": _standard_deviation(loads),
        "plan.machine_operation_max": max(
            operation_counts,
            default=0.0,
        ),
        "plan.transfer_count": float(len(transfers)),
        "plan.transfer_distance_total": sum(distances),
        "plan.transfer_distance_max": max(distances, default=0.0),
        "plan.zero_distance_transfer_count": float(
            sum(math.isclose(distance, 0.0) for distance in distances)
        ),
        "plan.destination_concentration_max": float(
            max(destination_counts.values(), default=0)
        ),
    }


def _progress_features(
    *,
    bundle: PortableIncumbentBundle,
    probe_budget_ms: int,
    elapsed_ms: float,
) -> dict[str, float]:
    trace = bundle.metadata.get("solver_progress_trace_audit", {})
    terminal_elapsed = _number_or_default(
        trace.get("terminal_elapsed_ms"),
        elapsed_ms,
    )
    last_improvement = _number_or_default(
        trace.get("last_improvement_elapsed_ms"),
        terminal_elapsed,
    )
    initial_objective = _number_or_default(
        trace.get("initial_objective"),
        bundle.objective_value,
    )
    terminal_objective = _number_or_default(
        trace.get("terminal_objective"),
        bundle.objective_value,
    )
    lower_bound = (
        float(bundle.lower_bound)
        if bundle.lower_bound is not None
        else float(bundle.objective_value)
    )
    gap = (
        float(bundle.optimality_gap)
        if bundle.optimality_gap is not None
        else max(0.0, float(bundle.objective_value) - lower_bound)
    )
    return {
        "progress.probe_budget_ms": float(probe_budget_ms),
        "progress.elapsed_ms": float(elapsed_ms),
        "progress.elapsed_budget_ratio": (
            float(elapsed_ms) / max(1.0, float(probe_budget_ms))
        ),
        "progress.initial_objective": initial_objective,
        "progress.terminal_objective": terminal_objective,
        "progress.objective_improvement": max(
            0.0,
            initial_objective - terminal_objective,
        ),
        "progress.lower_bound": lower_bound,
        "progress.optimality_gap": gap,
        "progress.stagnation_ms": max(
            0.0,
            terminal_elapsed - last_improvement,
        ),
        "progress.trace_event_count": float(
            _number_or_default(trace.get("event_count"), 0)
        ),
        "progress.trace_improvement_count": float(
            _number_or_default(trace.get("improvement_count"), 0)
        ),
    }


def extract_execution_value_features(
    *,
    state_context: Mapping[str, Any],
    problem: ResidualFJSPProblem,
    option: SolverOption,
    bundle: PortableIncumbentBundle,
    probe_budget_ms: int,
    elapsed_ms: float,
) -> dict:
    """Build stable scalar features for Q(state, option, progress, plan)."""
    features = {
        **_state_features(state_context, problem),
        **_plan_features(bundle, problem),
        **_progress_features(
            bundle=bundle,
            probe_budget_ms=probe_budget_ms,
            elapsed_ms=elapsed_ms,
        ),
        "option.configured_budget_ms": float(option.budget_ms),
        "option.prior_score": float(option.prior_score),
    }
    payload = {
        "schema_version": EXECUTION_VALUE_FEATURE_SCHEMA_VERSION,
        "state_snapshot_hash": str(
            state_context.get("snapshot_hash", bundle.snapshot_hash)
        ),
        "problem_hash": problem.input_hash,
        "option_id": option.option_id,
        "option_hash": option.option_hash,
        "solver_id": option.solver_id,
        "bundle_hash": bundle.bundle_hash,
        "features": dict(sorted(features.items())),
    }
    payload["feature_hash"] = _canonical_hash(payload)
    return payload


@dataclass(frozen=True)
class ExecutionValuePrediction:
    status: str
    reason: str
    feature_record: Mapping[str, Any]
    model_id: str | None = None
    model_hash: str | None = None
    predicted_remaining_timeline: float | None = None
    uncertainty: float | None = None
    selection_cost: float | None = None
    selection_authorized: bool = False

    def __post_init__(self) -> None:
        if self.status not in _PREDICTION_STATUSES:
            raise ValueError("unknown execution-value prediction status")
        for name in (
            "predicted_remaining_timeline",
            "uncertainty",
            "selection_cost",
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _finite(value, name))
        if self.selection_authorized and self.selection_cost is None:
            raise ValueError(
                "authorized prediction requires selection_cost"
            )

    def to_dict(self) -> dict:
        payload = {
            "schema_version": EXECUTION_VALUE_PREDICTION_SCHEMA_VERSION,
            "status": self.status,
            "reason": self.reason,
            "model_id": self.model_id,
            "model_hash": self.model_hash,
            "predicted_remaining_timeline": (
                self.predicted_remaining_timeline
            ),
            "uncertainty": self.uncertainty,
            "selection_cost": self.selection_cost,
            "selection_authorized": self.selection_authorized,
            "feature_record": deepcopy(dict(self.feature_record)),
        }
        payload["prediction_hash"] = _canonical_hash(payload)
        return payload


class ExecutionValueFeatureCollector:
    """Record Q inputs without claiming a learned value prediction."""

    def predict(self, **kwargs) -> ExecutionValuePrediction:
        features = extract_execution_value_features(**kwargs)
        return ExecutionValuePrediction(
            status="features_only",
            reason="no execution-value model loaded",
            feature_record=features,
            selection_authorized=False,
        )


class LinearExecutionValuePredictor:
    """Versioned ridge-style model with uncertainty and a fail-closed gate."""

    def __init__(
        self,
        model: Mapping[str, Any],
        *,
        allow_online_selection: bool = False,
    ):
        payload = deepcopy(dict(model))
        if (
            payload.get("schema_version")
            != EXECUTION_VALUE_MODEL_SCHEMA_VERSION
        ):
            raise ValueError("unsupported execution-value model schema")
        self.model_id = str(payload["model_id"]).strip()
        if not self.model_id:
            raise ValueError("model_id must not be empty")
        if (
            payload.get("feature_schema_version")
            != EXECUTION_VALUE_FEATURE_SCHEMA_VERSION
        ):
            raise ValueError("execution-value feature schema mismatch")
        if payload.get("target") != "remaining_episode_timeline":
            raise ValueError("unsupported execution-value target")
        self.intercept = _finite(payload["intercept"], "intercept")
        self.coefficients = _finite_mapping(
            payload["coefficients"],
            "coefficients",
        )
        self.feature_means = _finite_mapping(
            payload.get("feature_means", {}),
            "feature_means",
        )
        self.feature_scales = _finite_mapping(
            payload.get("feature_scales", {}),
            "feature_scales",
        )
        self.solver_bias = _finite_mapping(
            payload.get("solver_bias", {}),
            "solver_bias",
        )
        self.residual_std = _finite(
            payload["residual_std"],
            "residual_std",
        )
        if self.residual_std < 0:
            raise ValueError("residual_std must not be negative")
        self.risk_beta = _finite(
            payload.get("risk_beta", 1.0),
            "risk_beta",
        )
        if self.risk_beta < 0:
            raise ValueError("risk_beta must not be negative")
        authorization = payload.get("authorization", {})
        gates = payload.get("heldout_gates", {})
        self.selection_authorized = bool(
            allow_online_selection
            and authorization.get("online_selection") is True
            and gates.get("passed") is True
            and payload.get("development_only") is False
        )
        unsigned = {
            key: value
            for key, value in payload.items()
            if key != "model_hash"
        }
        computed_hash = _canonical_hash(unsigned)
        declared_hash = payload.get("model_hash")
        if declared_hash is not None and declared_hash != computed_hash:
            raise ValueError("execution-value model hash mismatch")
        self.model_hash = computed_hash

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        allow_online_selection: bool = False,
    ) -> "LinearExecutionValuePredictor":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            payload,
            allow_online_selection=allow_online_selection,
        )

    def predict(self, **kwargs) -> ExecutionValuePrediction:
        record = extract_execution_value_features(**kwargs)
        solver_id = str(record["solver_id"])
        if self.solver_bias and solver_id not in self.solver_bias:
            return ExecutionValuePrediction(
                status="abstained",
                reason=f"unsupported solver_id: {solver_id}",
                feature_record=record,
                model_id=self.model_id,
                model_hash=self.model_hash,
                selection_authorized=False,
            )
        features = record["features"]
        missing = sorted(set(self.coefficients) - set(features))
        if missing:
            return ExecutionValuePrediction(
                status="abstained",
                reason=f"missing model features: {missing}",
                feature_record=record,
                model_id=self.model_id,
                model_hash=self.model_hash,
                selection_authorized=False,
            )
        prediction = self.intercept + self.solver_bias.get(
            solver_id,
            0.0,
        )
        novelty = 0.0
        for name, coefficient in self.coefficients.items():
            scale = self.feature_scales.get(name, 1.0)
            if scale <= 0:
                raise ValueError(f"feature scale must be positive: {name}")
            standardized = (
                float(features[name]) - self.feature_means.get(name, 0.0)
            ) / scale
            prediction += coefficient * standardized
            novelty += standardized * standardized
        uncertainty = self.residual_std * math.sqrt(
            1.0 + novelty / max(1, len(self.coefficients))
        )
        predicted = max(0.0, prediction)
        selection_cost = predicted + self.risk_beta * uncertainty
        return ExecutionValuePrediction(
            status="predicted",
            reason=(
                "heldout gate authorized"
                if self.selection_authorized
                else "shadow prediction; online selection not authorized"
            ),
            feature_record=record,
            model_id=self.model_id,
            model_hash=self.model_hash,
            predicted_remaining_timeline=predicted,
            uncertainty=uncertainty,
            selection_cost=selection_cost,
            selection_authorized=self.selection_authorized,
        )


def safe_execution_value_prediction(
    predictor,
    **kwargs,
) -> dict:
    """Prediction failures are recorded but never fail a solver probe."""
    try:
        prediction = predictor.predict(**kwargs)
        if not isinstance(prediction, ExecutionValuePrediction):
            raise TypeError(
                "execution-value predictor returned an invalid result"
            )
        return prediction.to_dict()
    except Exception as exc:
        feature_record = {}
        try:
            feature_record = extract_execution_value_features(**kwargs)
        except Exception:
            pass
        return ExecutionValuePrediction(
            status="prediction_failure",
            reason=f"{type(exc).__name__}: {exc}",
            feature_record=feature_record,
            selection_authorized=False,
        ).to_dict()


class ExecutionValueProbeDecorator:
    """Attach Q evidence while preserving the frozen probe evaluator."""

    def __init__(
        self,
        evaluator,
        *,
        predictor,
        state_context: Mapping[str, Any],
        problem: ResidualFJSPProblem,
    ):
        self.evaluator = evaluator
        self.predictor = predictor
        self.state_context = deepcopy(dict(state_context))
        self.problem = problem

    def __call__(
        self,
        candidate,
        probe_budget_ms: int,
        planning_seed: int,
        probe_index: int,
    ) -> OptionProbeResult:
        result = self.evaluator(
            candidate,
            probe_budget_ms,
            planning_seed,
            probe_index,
        )
        if not result.feasible:
            return result
        instrumentation = result.metadata.get("instrumentation", {})
        raw_bundle = instrumentation.get("final_bundle")
        if not isinstance(raw_bundle, Mapping):
            metadata = deepcopy(dict(result.metadata))
            metadata["execution_value_prediction"] = (
                ExecutionValuePrediction(
                    status="prediction_failure",
                    reason="certified probe did not expose final_bundle",
                    feature_record={},
                    selection_authorized=False,
                ).to_dict()
            )
            return OptionProbeResult(
                status=result.status,
                feasible=result.feasible,
                elapsed_ms=result.elapsed_ms,
                objective_value=result.objective_value,
                lower_bound=result.lower_bound,
                optimality_gap=result.optimality_gap,
                improvement_rate=result.improvement_rate,
                metadata=metadata,
            )
        try:
            bundle = PortableIncumbentBundle.from_dict(raw_bundle)
        except Exception as exc:
            metadata = deepcopy(dict(result.metadata))
            metadata["execution_value_prediction"] = (
                ExecutionValuePrediction(
                    status="prediction_failure",
                    reason=f"invalid final_bundle: {type(exc).__name__}",
                    feature_record={},
                    selection_authorized=False,
                ).to_dict()
            )
            return OptionProbeResult(
                status=result.status,
                feasible=result.feasible,
                elapsed_ms=result.elapsed_ms,
                objective_value=result.objective_value,
                lower_bound=result.lower_bound,
                optimality_gap=result.optimality_gap,
                improvement_rate=result.improvement_rate,
                metadata=metadata,
            )
        prediction = safe_execution_value_prediction(
            self.predictor,
            state_context=self.state_context,
            problem=self.problem,
            option=candidate,
            bundle=bundle,
            probe_budget_ms=probe_budget_ms,
            elapsed_ms=result.elapsed_ms,
        )
        metadata = deepcopy(dict(result.metadata))
        metadata["execution_value_prediction"] = prediction
        raw_objective = float(result.objective_value)
        metadata["backup_cost_audit"] = {
            "source": "probe_objective",
            "execution_value_used": False,
            "execution_value_selection_deferred": True,
            "prediction_selection_authorized": (
                prediction.get("selection_authorized") is True
            ),
            "raw_probe_objective_value": raw_objective,
            "backed_up_cost": raw_objective,
            "prediction_hash": prediction.get("prediction_hash"),
            "reason": (
                "Root allocation uses probe progress only; execution "
                "value may rank candidates after latest-state "
                "freshness/rebase"
            ),
        }
        return OptionProbeResult(
            status=result.status,
            feasible=result.feasible,
            elapsed_ms=result.elapsed_ms,
            objective_value=raw_objective,
            lower_bound=result.lower_bound,
            optimality_gap=result.optimality_gap,
            improvement_rate=result.improvement_rate,
            metadata=metadata,
        )


def build_execution_value_outcome(
    *,
    decision: Mapping[str, Any] | None,
    event_timeline: int | None,
    terminal_timeline: int | None,
    episode_done: bool,
    selection_policy: str,
) -> dict:
    selected_action_id = None
    selected_action_kind = None
    selected_action_hash = None
    selected_option_id = None
    selected_feature_hash = None
    selected_prediction_hash = None
    selected_bundle_hash = None
    explicit_action_present = False
    decision_status = None
    decision_reason = None
    rebase_passed = None
    if decision is not None:
        decision_status = decision.get("status")
        decision_reason = decision.get("reason")
        freshness = decision.get("freshness") or {}
        rebase = freshness.get("rebase") or {}
        if "passed" in rebase:
            rebase_passed = bool(rebase["passed"])
        selected_bundle_hash = decision.get("selected_bundle_hash")
        selection = freshness.get("selection") or {}
        sampling = decision.get("sampling_decision") or {}
        sampling_selected = sampling.get("selected_option") or {}
        explicit_action = (
            decision.get("selected_action")
            or selection.get("selected_action")
        )
        if isinstance(explicit_action, Mapping):
            explicit_action_present = True
            selected_action_id = explicit_action.get("action_id")
            selected_action_kind = explicit_action.get("action_kind")
            selected_action_hash = explicit_action.get("action_hash")
            if selected_action_kind == "solver_option":
                selected_option_id = explicit_action.get("option_id")
            else:
                selected_bundle_hash = None
        else:
            selected_option_id = (
                decision.get("selected_option_id")
                or selection.get("selected_option_id")
                or sampling_selected.get("option_id")
            )
            if decision_status == "kept_current_plan" or (
                decision_status is not None
                and str(decision_status).startswith("fallback")
            ):
                selected_action_id = "keep_current"
                selected_action_kind = "keep_current"
            elif selected_option_id is not None:
                selected_action_id = str(selected_option_id)
                selected_action_kind = "solver_option"
        commit_prediction = (
            selection.get("selected_execution_value_prediction")
            or {}
        )
        if commit_prediction:
            feature = commit_prediction.get("feature_record") or {}
            selected_feature_hash = feature.get("feature_hash")
            selected_prediction_hash = commit_prediction.get(
                "prediction_hash"
            )
        attempts = list(sampling.get("attempts", []))
        if (
            selected_bundle_hash is None
            and selected_option_id is not None
            and (
                selected_action_kind != "keep_current"
                or not explicit_action_present
            )
        ):
            eligible = []
            for attempt in attempts:
                if (
                    attempt.get("option_id") != selected_option_id
                    or not attempt.get("accepted_for_backup")
                ):
                    continue
                result = attempt.get("result") or {}
                if not result.get("feasible"):
                    continue
                metadata = result.get("metadata") or {}
                instrumentation = metadata.get("instrumentation") or {}
                bundle = instrumentation.get("final_bundle") or {}
                bundle_hash = metadata.get("bundle_hash")
                objective = bundle.get("objective_value")
                if bundle_hash is None or objective is None:
                    continue
                eligible.append(
                    (float(objective), str(bundle_hash), metadata)
                )
            if eligible:
                _objective, selected_bundle_hash, _metadata = min(
                    eligible,
                    key=lambda item: (item[0], item[1]),
                )
        for attempt in attempts:
            if selected_feature_hash is not None:
                break
            result = attempt.get("result") or {}
            metadata = result.get("metadata") or {}
            if metadata.get("bundle_hash") != selected_bundle_hash:
                continue
            prediction = metadata.get("execution_value_prediction") or {}
            feature = prediction.get("feature_record") or {}
            selected_feature_hash = feature.get("feature_hash")
            selected_prediction_hash = prediction.get("prediction_hash")
            break
    observed = (
        event_timeline is not None
        and terminal_timeline is not None
        and episode_done
    )
    payload = {
        "schema_version": EXECUTION_VALUE_OUTCOME_SCHEMA_VERSION,
        "target": "remaining_episode_timeline",
        "target_value": (
            float(terminal_timeline - event_timeline)
            if observed
            else None
        ),
        "censored": not observed,
        "event_timeline": event_timeline,
        "terminal_timeline": terminal_timeline,
        "episode_done": bool(episode_done),
        "selection_policy": str(selection_policy),
        "decision_status": decision_status,
        "decision_reason": decision_reason,
        "plan_activated": bool(
            decision_status is not None
            and str(decision_status).startswith("activated")
        ),
        "fallback": bool(
            decision_status is not None
            and str(decision_status).startswith("fallback")
        ),
        "kept_current_plan": (
            selected_action_kind == "keep_current"
            or decision_status == "kept_current_plan"
        ),
        "rebase_passed": rebase_passed,
        "selected_action_id": selected_action_id,
        "selected_action_kind": selected_action_kind,
        "selected_action_hash": selected_action_hash,
        "selected_option_id": selected_option_id,
        "selected_bundle_hash": selected_bundle_hash,
        "selected_feature_hash": selected_feature_hash,
        "selected_prediction_hash": selected_prediction_hash,
        "counterfactual_complete": False,
    }
    payload["outcome_hash"] = _canonical_hash(payload)
    return payload
