"""Formal Phase 5B contrastive scheduling explanation benchmark."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from statistics import mean
from typing import Any

from experiment.skycausal.explanation import (
    CounterfactualAlternativeGenerator,
    CounterfactualExplanationDataset,
    CounterfactualExplainer,
    PairedBranchExecutor,
)
from experiment.skycausal.explanation.explanation_report import (
    render_explanation_markdown,
)
from experiment.skycausal.monitoring.trigger_benchmark import (
    OnlineTriggerBenchmark,
)
from experiment.skycausal.phase5a.workloads import (
    Phase5WorkloadSpec,
    phase5_workloads,
)
from experiment.skycausal.run_phase5a_trigger_generalization import (
    ACTIVE_RECIPE_ID,
    REPO_ROOT,
    _env,
    _processing_tape,
    _recipes,
    _root,
)
from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.sequential.transition import (
    TransitionEngine,
    TransitionStatus,
)
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import canonical_hash


DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiment/skycausal/results/phase5b_explanation_20260814"
)
PHASE5A_ROOT = (
    REPO_ROOT
    / "experiment/skycausal/results/phase5a_trigger_20260814"
)
PHASE4E_ROOT = (
    REPO_ROOT
    / "experiment/skycausal/results/phase4e_trigger_20260813"
)
IMPLEMENTATION_FILES = (
    "experiment/skycausal/run_phase5_counterfactual_explanations.py",
    "experiment/skycausal/explanation/intervention.py",
    "experiment/skycausal/explanation/alternative_generator.py",
    "experiment/skycausal/explanation/paired_execution.py",
    "experiment/skycausal/explanation/mechanism_trace.py",
    "experiment/skycausal/explanation/counterfactual_explainer.py",
    "experiment/skycausal/explanation/explanation_dataset.py",
    "experiment/skycausal/explanation/explanation_report.py",
    "experiment/skycausal/counterfactual_evaluation.py",
    "experiment/skycausal/sequential/transition.py",
)


@dataclass(frozen=True)
class ExplanationCaseSpec:
    case_id: str
    explanation_type: str
    workload_id: str
    tape_id: str
    state_category: str
    target_step: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "explanation_type": self.explanation_type,
            "workload_id": self.workload_id,
            "tape_id": self.tape_id,
            "state_category": self.state_category,
            "target_step": self.target_step,
        }


CASE_SPECS = (
    ExplanationCaseSpec(
        "solver-small-normal",
        "solver",
        "workload-small-sparse",
        "no_failure",
        "normal",
        20,
    ),
    ExplanationCaseSpec(
        "solver-medium-queue",
        "solver",
        "workload-medium-balanced",
        "no_failure",
        "queue_imbalance",
        20,
    ),
    ExplanationCaseSpec(
        "solver-large-congestion",
        "solver",
        "workload-large-corridor-pilot",
        "no_failure",
        "route_congestion_transport_backlog",
        20,
    ),
    ExplanationCaseSpec(
        "solver-large-agv-failure",
        "solver",
        "workload-large-corridor-pilot",
        "single_agv_early",
        "agv_failure",
        30,
    ),
    ExplanationCaseSpec(
        "assignment-small-normal",
        "assignment",
        "workload-small-sparse",
        "no_failure",
        "normal",
    ),
    ExplanationCaseSpec(
        "assignment-small-future-failure",
        "assignment",
        "workload-small-sparse",
        "single_agv_early",
        "agv_failure_future",
    ),
    ExplanationCaseSpec(
        "routing-small-normal",
        "routing",
        "workload-small-sparse",
        "no_failure",
        "normal",
    ),
    ExplanationCaseSpec(
        "routing-medium-balanced",
        "routing",
        "workload-medium-balanced",
        "no_failure",
        "machine_starvation",
    ),
    ExplanationCaseSpec(
        "routing-large-congestion",
        "routing",
        "workload-large-corridor-pilot",
        "no_failure",
        "route_congestion_progress_degradation",
    ),
    ExplanationCaseSpec(
        "routing-large-agv-failure",
        "routing",
        "workload-large-corridor-pilot",
        "single_agv_early",
        "agv_failure",
        30,
    ),
)


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            payload,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _source_hashes() -> dict[str, str]:
    return {
        path: hashlib.sha256(
            (REPO_ROOT / path).read_bytes()
        ).hexdigest()
        for path in IMPLEMENTATION_FILES
    }


def _tape_for(env, tape_id: str):
    events = ()
    if tape_id == "single_agv_early":
        events = (
            {
                "type": "agv_breakdown",
                "step_offset": 25,
                "agv_id": 0,
                "duration_steps": 5,
            },
        )
    elif tape_id != "no_failure":
        raise ValueError(f"unsupported explanation Tape: {tape_id}")
    return _processing_tape(env, exception_events=events)


def _advance(
    *,
    env,
    catalog,
    node: SearchNodeState,
    tape,
    steps: int,
) -> SearchNodeState:
    transition = TransitionEngine(
        env_template=env,
        catalog=catalog,
    ).transition(
        node,
        OrchestrationAction.keep(),
        execution_steps=int(steps),
        exogenous_tape=tape,
    )
    if (
        transition.child_state is None
        or transition.status
        not in {TransitionStatus.SUCCESS, TransitionStatus.TERMINAL}
    ):
        raise RuntimeError(
            "failed to construct explanation state: "
            f"{transition.status.value} {transition.failure_reason}"
        )
    return transition.child_state


def _discover_local_node(
    *,
    env,
    catalog,
    root: SearchNodeState,
    tape,
    explanation_type: str,
    minimum_step: int = 0,
    limit: int = 100,
) -> tuple[SearchNodeState, tuple[Any, ...]]:
    generator = CounterfactualAlternativeGenerator(
        env_template=env,
        catalog=catalog,
    )
    node = root
    for _ in range(int(limit)):
        if node.physical_step >= int(minimum_step):
            alternatives = (
                generator.assignment_alternatives(node)
                if explanation_type == "assignment"
                else generator.route_alternatives(
                    node,
                    max_override_steps=40,
                )
            )
            if explanation_type == "routing" and alternatives:
                active_tasks = node.env_snapshot["pogema_env"][
                    "agv_current_task"
                ]
                alternatives = tuple(
                    item
                    for item in alternatives
                    if (
                        active_tasks[item.agent_id] is not None
                        and bool(active_tasks[item.agent_id].is_loaded)
                    )
                )
            if alternatives:
                return node, alternatives
        node = _advance(
            env=env,
            catalog=catalog,
            node=node,
            tape=tape,
            steps=1,
        )
    raise RuntimeError(
        f"no legal {explanation_type} alternative found"
    )


def _depth1_search(
    *,
    env,
    catalog,
    recipes,
    node,
    tape,
    terminal_max_steps: int,
):
    benchmark = OnlineTriggerBenchmark(
        env_template=env,
        catalog=catalog,
        candidate_recipes=recipes,
        external_gates={},
        monitoring_window_steps=10,
        decision_interval_steps=10,
        periodic_steps=20,
        terminal_max_steps=terminal_max_steps,
    )
    return benchmark.depth1.search(
        node,
        candidate_recipes=recipes,
        exogenous_tape=tape,
    )


def _execute_case(
    *,
    spec: ExplanationCaseSpec,
    workload: Phase5WorkloadSpec,
    catalog,
    recipes,
):
    env = _env(workload)
    tape = _tape_for(env, spec.tape_id)
    active_recipe = next(
        item for item in recipes if item.recipe_id == ACTIVE_RECIPE_ID
    )
    root = _root(
        env=env,
        tape=tape,
        recipe=active_recipe,
        catalog=catalog,
    )
    generator = CounterfactualAlternativeGenerator(
        env_template=env,
        catalog=catalog,
    )
    executor = PairedBranchExecutor(
        env_template=env,
        catalog=catalog,
        mechanism_interval_steps=10,
        terminal_max_steps=workload.terminal_max_steps,
    )
    explainer = CounterfactualExplainer(executor=executor)

    if spec.explanation_type == "solver":
        assert spec.target_step is not None
        node = _advance(
            env=env,
            catalog=catalog,
            node=root,
            tape=tape,
            steps=spec.target_step,
        )
        search = _depth1_search(
            env=env,
            catalog=catalog,
            recipes=recipes,
            node=node,
            tape=tape,
            terminal_max_steps=workload.terminal_max_steps,
        )
        if search.winner is None:
            raise RuntimeError("solver explanation oracle has no winner")
        actual_action = search.winner.action
        alternatives = generator.solver_alternatives(
            node,
            recipes,
            actual_action=actual_action,
            terminal_max_steps=workload.terminal_max_steps,
        )
        result = explainer.explain_solver(
            context_id=spec.case_id,
            node_state=node,
            exogenous_tape=tape,
            actual_action=actual_action,
            alternatives=alternatives[:3],
            max_steps=workload.terminal_max_steps,
        )
        extra = {
            "oracle_best_action": search.best_action_id,
            "oracle_gain": search.oracle_gain,
            "oracle_deterministic_signature": (
                search.deterministic_signature()
            ),
        }
    elif spec.explanation_type == "assignment":
        node, alternatives = _discover_local_node(
            env=env,
            catalog=catalog,
            root=root,
            tape=tape,
            explanation_type="assignment",
            minimum_step=spec.target_step or 0,
        )
        first = alternatives[0]
        same_decision = tuple(
            item
            for item in alternatives
            if (
                item.task_id == first.task_id
                and item.actual_agv_id == first.actual_agv_id
            )
        )
        result = explainer.explain_assignment(
            context_id=spec.case_id,
            node_state=node,
            exogenous_tape=tape,
            alternatives=same_decision[:3],
            max_steps=workload.terminal_max_steps,
        )
        extra = {"decision_step": node.physical_step}
    elif spec.explanation_type == "routing":
        node, alternatives = _discover_local_node(
            env=env,
            catalog=catalog,
            root=root,
            tape=tape,
            explanation_type="routing",
            minimum_step=spec.target_step or 0,
        )
        first = alternatives[0]
        same_decision = tuple(
            item
            for item in alternatives
            if (
                item.agent_id == first.agent_id
                and item.task_id == first.task_id
            )
        )
        result = explainer.explain_routing(
            context_id=spec.case_id,
            node_state=node,
            exogenous_tape=tape,
            alternatives=same_decision[:3],
            max_steps=workload.terminal_max_steps,
        )
        extra = {"decision_step": node.physical_step}
    else:
        raise ValueError("unsupported explanation type")
    return result, {
        **extra,
        "workload": workload.identity_dict(),
        "tape_id": spec.tape_id,
        "state_category": spec.state_category,
        "failure_case": spec.tape_id != "no_failure",
    }


def _result_from_case(payload: dict[str, Any]):
    dataset = CounterfactualExplanationDataset.from_dict(
        {
            "schema_version": (
                "skycausal.counterfactual-explanation-dataset.v1"
            ),
            "records": [payload["result"]],
            "metadata": {},
        }
    )
    return dataset.records[0]


def _case(
    *,
    output: Path,
    fingerprint: str,
    spec: ExplanationCaseSpec,
    workload: Phase5WorkloadSpec,
    catalog,
    recipes,
):
    path = output / "cases" / f"{spec.case_id}.json"
    if path.exists():
        payload = _load(path)
        if payload.get("experiment_fingerprint") != fingerprint:
            raise ValueError(f"stale explanation artifact: {path}")
        return _result_from_case(payload), payload["case_metadata"]
    result, metadata = _execute_case(
        spec=spec,
        workload=workload,
        catalog=catalog,
        recipes=recipes,
    )
    payload = {
        "schema_version": "skycausal.phase5b-case.v1",
        "experiment_fingerprint": fingerprint,
        "case_spec": spec.to_dict(),
        "case_metadata": metadata,
        "explanation_hash": result.digest,
        "result": result.to_dict(),
    }
    _atomic_json(path, payload)
    _atomic_text(
        output / "reports" / f"{spec.case_id}.md",
        render_explanation_markdown(result),
    )
    print(
        f"[explanation] {spec.case_id} "
        f"actual={result.actual_outcome} "
        f"advantage={result.actual_advantage} "
        f"regret={result.decision_regret}",
        flush=True,
    )
    return result, metadata


def _mechanism_coverage(records) -> dict[str, Any]:
    names = sorted(
        {
            trace.metric_name
            for record in records
            for trace in record.mechanism_traces
        }
    )
    return {
        "metric_count": len(names),
        "metrics": names,
        "nonzero_trace_count": sum(
            abs(trace.delta) > 1e-12
            for record in records
            for trace in record.mechanism_traces
        ),
        "trace_count": sum(
            len(record.mechanism_traces) for record in records
        ),
        "temporal_checkpoint_count": sum(
            len(record.temporal_differences) for record in records
        ),
    }


def _machine_failure_evidence() -> dict[str, Any]:
    path = PHASE4E_ROOT / "safety_machine_failure.json"
    payload = _load(path)
    return {
        "source_path": str(path.relative_to(REPO_ROOT)),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "context_id": payload["context_id"],
        "state_category": payload["state_category"],
        "active_recipe_before": payload["active_recipe_before"],
        "selected_action": payload["safety_decision"][
            "search_best_action"
        ],
        "terminal_status": payload["terminal_status"],
        "terminal_makespan": payload["terminal_makespan"],
        "root_unchanged": payload["root_unchanged"],
        "scope": (
            "supplemental solver-level safety evidence; no low-level "
            "assignment or route explanation is claimed"
        ),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    case_specs = CASE_SPECS
    if args.case:
        selected = set(args.case)
        case_specs = tuple(
            item for item in CASE_SPECS if item.case_id in selected
        )
        if len(case_specs) != len(selected):
            known = {item.case_id for item in CASE_SPECS}
            raise ValueError(
                f"unknown explanation cases: {sorted(selected - known)}"
            )
    workloads = {
        item.workload_id: item for item in phase5_workloads(REPO_ROOT)
    }
    source_hashes = _source_hashes()
    phase5a_report = _load(PHASE5A_ROOT / "phase5a_report.json")
    protocol = {
        "schema_version": "skycausal.phase5b-protocol.v1",
        "case_specs": [item.to_dict() for item in case_specs],
        "workloads": [
            item.identity_dict() for item in workloads.values()
        ],
        "candidate_recipe_ids": [
            item.recipe_id for item in _recipes()
        ],
        "mechanism_interval_steps": 10,
        "max_assignment_alternatives": 3,
        "max_route_alternatives": 3,
        "phase5a_fingerprint": phase5a_report[
            "experiment_fingerprint"
        ],
        "phase5a_dataset_hash": phase5a_report["dataset"][
            "dataset_hash"
        ],
        "source_hashes": source_hashes,
        "mcts_used": False,
    }
    fingerprint = canonical_hash(protocol)
    _atomic_json(
        output / "phase5b_protocol.json",
        {
            **protocol,
            "experiment_fingerprint": fingerprint,
        },
    )
    catalog = SolverCatalog.from_runtime_factories()
    recipes = _recipes()
    records = []
    case_metadata = {}
    for spec in case_specs:
        result, metadata = _case(
            output=output,
            fingerprint=fingerprint,
            spec=spec,
            workload=workloads[spec.workload_id],
            catalog=catalog,
            recipes=recipes,
        )
        records.append(result)
        case_metadata[result.explanation_id] = metadata

    machine_evidence = _machine_failure_evidence()
    dataset = CounterfactualExplanationDataset(
        records=tuple(records),
        metadata={
            "experiment_fingerprint": fingerprint,
            "expected_record_count": len(case_specs),
            "case_metadata": case_metadata,
            "supplemental_machine_failure_evidence": machine_evidence,
            "same_state_route_analysis": {
                "phase5a_fingerprint": phase5a_report[
                    "experiment_fingerprint"
                ],
                "pair_count": phase5a_report["route_preference"][
                    "pair_count"
                ],
                "nonidentical_edge_pairs": phase5a_report[
                    "route_preference"
                ]["nonidentical_edge_pairs"],
            },
        },
    )
    _atomic_json(output / "explanation_dataset.json", dataset.to_dict())

    terminal_records = [
        record
        for record in records
        if record.actual_outcome is not None
        and record.best_alternative_id is not None
        and record.alternative_outcomes[
            record.best_alternative_id
        ]
        is not None
    ]
    type_counts = {
        explanation_type: sum(
            record.explanation_type == explanation_type
            for record in records
        )
        for explanation_type in ("solver", "assignment", "routing")
    }
    report = {
        "schema_version": "skycausal.phase5b-report.v1",
        "experiment_fingerprint": fingerprint,
        "implementation_hashes": source_hashes,
        "dataset_hash": dataset.dataset_hash,
        "record_count": len(records),
        "type_counts": type_counts,
        "terminal_comparison_count": len(terminal_records),
        "nonfailure_case_count": sum(
            not case_metadata[record.explanation_id]["failure_case"]
            for record in records
        ),
        "failure_case_count": sum(
            case_metadata[record.explanation_id]["failure_case"]
            for record in records
        ),
        "actual_not_best_count": sum(
            (record.decision_regret or 0.0) > 0
            for record in terminal_records
        ),
        "mean_decision_regret": (
            mean(record.decision_regret or 0.0 for record in terminal_records)
            if terminal_records
            else None
        ),
        "first_divergence_available_count": sum(
            record.first_divergence_step is not None
            for record in records
        ),
        "mechanism_coverage": _mechanism_coverage(records),
        "compute": {
            "rollout_count": sum(
                int(record.provenance["rollout_count"])
                for record in records
            ),
            "simulated_physical_steps": sum(
                int(record.provenance["simulated_physical_steps"])
                for record in records
            ),
            "runtime_ms": sum(
                float(record.provenance["explanation_runtime_ms"])
                for record in records
            ),
            "mean_alternative_count": mean(
                int(record.provenance["alternative_count"])
                for record in records
            ),
        },
        "all_roots_unchanged": all(
            bool(record.provenance["root_unchanged"])
            for record in records
        ),
        "same_tape_all_cases": all(
            bool(record.provenance["same_exogenous_tape"])
            for record in records
        ),
        "same_state_route_analysis": dataset.metadata[
            "same_state_route_analysis"
        ],
        "machine_failure_evidence": machine_evidence,
        "causal_scope": (
            "controlled simulator counterfactuals under paired state and "
            "ExogenousTape; no observational identification or mediation"
        ),
        "mcts_used": False,
    }
    _atomic_json(output / "phase5b_report.json", report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--case", action="append")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
