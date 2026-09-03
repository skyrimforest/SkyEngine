"""Run Phase 5D feasibility, pilot, or formal factorial analysis."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import pickle
import random
from typing import Any

from experiment.skycausal.causal_factorial.analysis import (
    analyze_factorial_dataset,
)
from experiment.skycausal.causal_factorial.branch_executor import (
    FactorialBranchExecutor,
    FactorialStateMetadata,
)
from experiment.skycausal.causal_factorial.continuity_effect import (
    estimate_continuity_effect,
)
from experiment.skycausal.causal_factorial.dataset import (
    FactorialCausalDataset,
)
from experiment.skycausal.causal_factorial.factor_space import (
    FactorSpaceAuditor,
)
from experiment.skycausal.causal_factorial.factorial_recipe import (
    analysis_factorial_configurations,
)
from experiment.skycausal.causal_factorial.protocol import (
    FactorialProtocol,
    FactorialStateSpec,
)
from experiment.skycausal.counterfactual_evaluation import (
    preserve_process_rng,
)
from experiment.skycausal.phase6.benchmark.protocol import (
    formal_episodes,
    materialize_episode,
    optimization_recipes,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import canonical_hash
from sky_executor.grid_factory.factory.snapshot import ExogenousTape


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PHASE6_RESULTS = (
    REPO_ROOT
    / "experiment/skycausal/results/phase6_end_to_end_20260814"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiment/skycausal/results/"
    "phase5d_factorial_causal_20260814"
)
DEFAULT_FEASIBILITY_STATE = (
    "phase6-small-nf_baseline:never:20",
)
DEVELOPMENT_PILOT_STATES = (
    "phase6-small-nf_baseline:never:20",
    "phase6-small-nf_machine1_slow:periodic30_mcts_b8:20",
    "phase6-small-failure_agv_early:never:40",
    "phase6-medium-nf_baseline:never:20",
    "phase6-medium-nf_machine0_slow:periodic30_mcts_b8:30",
    "phase6-medium-failure_machine_early:never:50",
    "phase6-large_pilot-nf_baseline:never:20",
    "phase6-large_pilot-nf_machine1_slow:never:60",
    "phase6-large_pilot-nf_job_mix:periodic30_mcts_b8:40",
    "phase6-large_pilot-nf_machine0_slow:periodic30_mcts_b8:70",
    "phase6-large_pilot-failure_agv_late:never:60",
    "phase6-large_pilot-failure_combined_late:periodic30_mcts_b8:70",
)


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_hashes() -> dict[str, str]:
    causal_sources = sorted(
        (
            REPO_ROOT
            / "experiment/skycausal/causal_factorial"
        ).glob("*.py")
    )
    contract_sources = [
        Path(__file__).resolve(),
        REPO_ROOT / "experiment/skycausal/counterfactual_evaluation.py",
        REPO_ROOT / "experiment/skycausal/solver_recipe.py",
        REPO_ROOT / "experiment/skycausal/runtime_solver_catalog.py",
        REPO_ROOT / "experiment/skycausal/sequential/search_state.py",
        REPO_ROOT / "experiment/skycausal/sequential/transition.py",
        REPO_ROOT / "sky_executor/grid_factory/factory/snapshot.py",
    ]
    return {
        str(path.relative_to(REPO_ROOT)): _sha256(path)
        for path in sorted(set(causal_sources + contract_sources))
    }


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _restore_state(path: Path) -> SearchNodeState:
    artifact = pickle.loads(path.read_bytes())
    relaxed = dict(artifact)
    while True:
        try:
            return SearchNodeState.from_artifact(relaxed)
        except ValueError as exc:
            key = {
                "runtime snapshot artifact hash mismatch":
                    "runtime_artifact_hash",
                "environment snapshot artifact hash mismatch":
                    "env_artifact_hash",
            }.get(str(exc))
            if key is None or key not in relaxed:
                raise
            relaxed.pop(key)


def _parse_selection(value: str) -> tuple[str, str, int]:
    try:
        episode_id, policy_id, step = value.rsplit(":", 2)
    except ValueError as exc:
        raise ValueError(
            "state selection must be EPISODE:POLICY:STEP"
        ) from exc
    return episode_id, policy_id, int(step)


def _state_stratum(
    features: dict[str, Any],
    *,
    episode_identity: dict[str, Any],
    step: int,
) -> str:
    for event in episode_identity.get("exception_events") or ():
        start = int(event["step_offset"])
        end = start + int(event.get("duration_steps", 1))
        event_type = str(event["type"])
        if start <= step < end:
            return (
                "machine_failure"
                if event_type == "machine_breakdown"
                else "agv_failure"
            )
        if end <= step < end + 20:
            return "post_recovery"
    production = features.get("production") or {}
    traffic = features.get("traffic") or {}
    transport = features.get("transport") or {}
    progress = features.get("progress") or {}
    remaining = float(production.get("remaining_operations", 0.0))
    edge_hhi = float(traffic.get("edge_hhi", 0.0))
    blocked_wait = float(
        traffic.get("wait_due_to_blocking_ratio", 0.0)
    )
    if remaining <= 2:
        return "late_stage"
    if float(progress.get("operation_progress_drop", 0.0)) > 0:
        return "progress_degradation"
    if edge_hhi >= 0.15 and blocked_wait < 0.25:
        return "route_concentrated_efficient"
    if edge_hhi >= 0.15 and blocked_wait >= 0.4:
        return "route_concentrated_harmful"
    if float(transport.get("pending_transfer_count", 0.0)) >= 3:
        return "transport_backlog"
    if float(production.get("machine_blocked_ratio", 0.0)) >= 0.3:
        return "machine_blocking"
    if float(production.get("machine_starvation_ratio", 0.0)) >= 0.6:
        return "machine_starvation"
    if float(production.get("machine_queue_cv", 0.0)) >= 1.0:
        return "queue_imbalance"
    if blocked_wait >= 0.45:
        return "transport_congestion"
    if float(production.get("machine_utilization_mean", 0.0)) >= 0.7:
        return "high_machine_utilization"
    return "normal_balanced"


def _load_development_state(
    *,
    phase6_results: Path,
    selection: str,
    catalog,
    specs,
):
    episode_id, policy_id, step = _parse_selection(selection)
    if episode_id not in specs:
        raise ValueError(f"unknown Phase 6 episode: {episode_id}")
    run_dir = phase6_results / "episodes" / episode_id / policy_id
    episode = _load_json(run_dir / "episode.json")
    decision_log = _load_json(run_dir / "decision_log.json")
    matches = [
        row
        for row in decision_log["rows"]
        if int(row["physical_step"]) == step
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected one decision root at {selection}, got {len(matches)}"
        )
    decision = matches[0]
    root_path = run_dir / decision["root_snapshot_path"]
    if _sha256(root_path) != decision["root_snapshot_sha256"]:
        raise ValueError(f"state artifact SHA mismatch: {root_path}")
    root = _restore_state(root_path)
    if root.search_state_hash != decision["state_hash"]:
        raise ValueError(f"state semantic hash mismatch: {selection}")

    spec = specs[episode_id]
    active = next(
        recipe
        for recipe in optimization_recipes()
        if recipe.recipe_id == "recipe.greedy_nearest_liveness"
    )
    env, _base_tape, _initial_root, _identity = materialize_episode(
        spec,
        catalog=catalog,
        active_recipe=active,
    )
    identity = episode["episode_identity"]
    features = deepcopy(decision["features"])
    state_id = (
        f"development:{episode_id}:{policy_id}:step{step}"
    )
    state_spec = FactorialStateSpec(
        state_id=state_id,
        state_hash=root.env_snapshot_hash,
        runtime_hash=(
            root.runtime_snapshot.digest
            if root.runtime_snapshot is not None
            else None
        ),
        workload_id=identity["workload"]["workload_id"],
        workload_family=identity["workload"]["family"],
        map_topology_hash=identity["map_topology_hash"],
        source_split="development_only",
        state_stratum=_state_stratum(
            features,
            episode_identity=identity,
            step=step,
        ),
        failure_class=identity["failure_class"],
        source_policy=policy_id,
        source_episode_id=episode_id,
        source_step=step,
        feature_vector=features,
    )
    return root, env, spec, state_spec


def _state_tapes(
    *,
    env_template,
    root: SearchNodeState,
    state_id: str,
    count: int,
) -> tuple[tuple[str, ExogenousTape], ...]:
    branch = env_template.clone_from_snapshot(root.env_snapshot)
    base_entries = []
    for job in branch.pogema_env.jobs:
        for operation in job.ops:
            options = operation.machine_options_with_time or [
                (machine_id, operation.proc_time)
                for machine_id in operation.machine_options
            ]
            for machine_id, value in options:
                base_entries.append(
                    (
                        int(job.job_id),
                        int(operation.op_id),
                        int(machine_id),
                        float(value),
                    )
                )
    tapes = []
    for index in range(int(count)):
        tape_id = f"tape-{index:02d}"
        seed = int(
            canonical_hash(
                {
                    "state_id": state_id,
                    "tape_index": index,
                    "family": "phase5d-processing-perturbation-v1",
                }
            )[:16],
            16,
        )
        rng = random.Random(seed)
        processing_times = []
        for job_id, op_id, machine_id, base_value in base_entries:
            factor = 1.0 if index == 0 else rng.uniform(0.85, 1.15)
            processing_times.append(
                {
                    "job_id": job_id,
                    "op_id": op_id,
                    "machine_id": machine_id,
                    "value": base_value * factor,
                }
            )
        tapes.append(
            (
                tape_id,
                ExogenousTape(
                    processing_times=tuple(processing_times),
                    strict_processing_times=True,
                ),
            )
        )
    return tuple(tapes)


def _metadata(state: FactorialStateSpec) -> FactorialStateMetadata:
    return FactorialStateMetadata(
        state_id=state.state_id,
        workload_id=state.workload_id,
        workload_family=state.workload_family,
        map_topology_hash=state.map_topology_hash,
        source_split=state.source_split,
        state_stratum=state.state_stratum,
        feature_vector=state.feature_vector,
    )


def _write_dataset(
    output: Path,
    records,
    *,
    protocol_hash: str,
    run_kind: str,
) -> FactorialCausalDataset:
    dataset = FactorialCausalDataset.from_records(
        records,
        protocol_hash=protocol_hash,
        metadata={
            "run_kind": run_kind,
            "causal_scope": "simulator_conditional",
            "phase6_states_are_development_only": True,
        },
    )
    _atomic_json(output / "raw_outcomes.json", dataset.to_dict())
    return dataset


def run(args) -> dict[str, Any]:
    if args.run_kind == "formal":
        raise ValueError(
            "formal runner requires a new held-out state provider; "
            "Phase 6 artifacts are development-only"
        )
    selections = tuple(
        args.states
        or (
            DEVELOPMENT_PILOT_STATES
            if args.run_kind == "pilot"
            else DEFAULT_FEASIBILITY_STATE
        )
    )
    catalog = SolverCatalog.from_runtime_factories()
    specs = {
        spec.episode_id: spec
        for spec in formal_episodes(REPO_ROOT)
    }
    loaded = [
        _load_development_state(
            phase6_results=args.phase6_results.resolve(),
            selection=selection,
            catalog=catalog,
            specs=specs,
        )
        for selection in selections
    ]
    configurations = analysis_factorial_configurations()
    tapes_by_state = {
        state.state_id: _state_tapes(
            env_template=env,
            root=root,
            state_id=state.state_id,
            count=args.tapes,
        )
        for root, env, _spec, state in loaded
    }
    protocol = FactorialProtocol(
        run_kind=args.run_kind,
        states=tuple(state for _root, _env, _spec, state in loaded),
        tapes_by_state=tapes_by_state,
        configurations=configurations,
        source_hashes=_source_hashes(),
    )
    protocol_body = protocol.to_dict()
    protocol_hash = protocol.fingerprint
    protocol_payload = {
        **protocol_body,
        "experiment_fingerprint": protocol_hash,
    }
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        existing = _load_json(protocol_path)
        if existing.get("experiment_fingerprint") != protocol_hash:
            raise ValueError("output contains a different protocol")
    else:
        _atomic_json(protocol_path, protocol_payload)

    existing_records = []
    raw_path = output / "raw_outcomes.json"
    if raw_path.exists():
        existing_dataset = FactorialCausalDataset.from_dict(
            _load_json(raw_path)
        )
        if existing_dataset.protocol_hash != protocol_hash:
            raise ValueError("stale raw outcomes protocol hash")
        existing_records = list(existing_dataset.records)
    records_by_id = {
        record.identity: record for record in existing_records
    }
    audits = []
    continuity_payload = []
    for root, env, spec, state in loaded:
        tapes = tapes_by_state[state.state_id]
        remaining_steps = max(
            1,
            int(spec.workload.terminal_max_steps) - root.physical_step,
        )
        executor = FactorialBranchExecutor(
            env_template=env,
            catalog=catalog,
            intervention_horizon=50,
        )
        auditor = FactorSpaceAuditor(
            env_template=env,
            catalog=catalog,
            intervention_horizon=50,
        )
        audit = auditor.audit(
            source_root=root,
            tape=tapes[0][1],
            configurations=configurations,
            metadata=_metadata(state),
            tape_id=tapes[0][0],
            terminal_max_steps=remaining_steps,
        )
        audits.append(audit.to_dict())
        print(
            "[phase5d] factor-space "
            f"{state.state_id}: "
            f"{audit.complete_assigner_mapf_product}",
            flush=True,
        )
        if not audit.complete_assigner_mapf_product:
            _atomic_json(
                output / "factor_space_audit.json",
                {
                    "schema_version": (
                        "skycausal.factor-space-audit-set.v1"
                    ),
                    "protocol_hash": protocol_hash,
                    "audits": audits,
                    "all_states_complete": False,
                },
            )
            raise RuntimeError(
                "factor-space gate failed closed for "
                f"{state.state_id}; no factorial outcomes were executed"
            )
        for tape_id, tape in tapes:
            for configuration in configurations:
                identity = (
                    state.state_id,
                    tape_id,
                    configuration.recipe.recipe_id,
                )
                if identity in records_by_id:
                    continue
                record = executor.execute_cold(
                    source_root=root,
                    tape=tape,
                    configuration=configuration,
                    metadata=_metadata(state),
                    tape_id=tape_id,
                    terminal_max_steps=remaining_steps,
                )
                records_by_id[identity] = record
                print(
                    "[phase5d] "
                    f"{state.state_id}/{tape_id}/"
                    f"{configuration.recipe.recipe_id}: "
                    f"{record.terminal_status} "
                    f"{record.terminal_makespan}",
                    flush=True,
                )
            _write_dataset(
                output,
                records_by_id.values(),
                protocol_hash=protocol_hash,
                run_kind=args.run_kind,
            )

        matching = next(
            (
                configuration
                for configuration in configurations
                if root.active_recipe is not None
                and configuration.recipe.recipe_hash
                == root.active_recipe.recipe_hash
            ),
            None,
        )
        if matching is not None:
            continuity_records = []
            for tape_id, tape in tapes:
                continuity_records.append(
                    records_by_id[
                        (
                            state.state_id,
                            tape_id,
                            matching.recipe.recipe_id,
                        )
                    ]
                )
                continuity_records.append(
                    executor.execute_warm_keep(
                        source_root=root,
                        tape=tape,
                        configuration=matching,
                        metadata=_metadata(state),
                        tape_id=tape_id,
                        terminal_max_steps=remaining_steps,
                    )
                )
            estimate = estimate_continuity_effect(
                continuity_records,
                state_id=state.state_id,
                recipe_id=matching.recipe.recipe_id,
            )
            continuity_payload.append(
                {
                    "state_id": state.state_id,
                    "recipe_id": matching.recipe.recipe_id,
                    "estimand": (
                        "cold_same_recipe_minus_warm_keep"
                    ),
                    **estimate.to_dict(),
                }
            )

    dataset = _write_dataset(
        output,
        records_by_id.values(),
        protocol_hash=protocol_hash,
        run_kind=args.run_kind,
    )
    analysis = analyze_factorial_dataset(dataset)
    effect_rows = analysis.get("paired_effects", [])
    interaction_rows = [
        row
        for row in effect_rows
        if row["effect_type"] == "interaction"
    ]
    _atomic_json(
        output / "factor_space_audit.json",
        {
            "schema_version": "skycausal.factor-space-audit-set.v1",
            "protocol_hash": protocol_hash,
            "audits": audits,
            "all_states_complete": all(
                row["complete_assigner_mapf_product"]
                for row in audits
            ),
        },
    )
    _atomic_json(
        output / "paired_effects.json",
        {"records": effect_rows},
    )
    _atomic_json(
        output / "interactions.json",
        {
            "records": interaction_rows,
            "utility": analysis.get("interaction_utility"),
        },
    )
    _atomic_json(
        output / "heterogeneity.json",
        {
            "state_aware_oracle": analysis.get("state_aware_oracle"),
            "sign_reversals": analysis.get("sign_reversals"),
            "state_stratum_effects": analysis.get(
                "state_stratum_effects"
            ),
        },
    )
    _atomic_json(
        output / "continuity_effects.json",
        {"records": continuity_payload},
    )
    _atomic_json(
        output / "tape_efficiency.json",
        {"rows": analysis.get("tape_recovery", [])},
    )
    _atomic_json(
        output / "prior_predictability.json",
        analysis.get("prior_predictability", {}),
    )
    _atomic_json(output / "analysis.json", analysis)
    report = {
        "schema_version": "skycausal.phase5d-report.v1",
        "experiment_fingerprint": protocol_hash,
        "dataset_semantic_hash": dataset.semantic_hash,
        "run_kind": args.run_kind,
        "state_count": len(loaded),
        "tape_count": args.tapes,
        "configuration_count": len(configurations),
        "record_count": len(dataset.records),
        "factor_space_all_states_complete": all(
            row["complete_assigner_mapf_product"]
            for row in audits
        ),
        "analysis_gate_status": analysis["gate_status"],
        "formal_claim": False,
        "causal_uct_implemented": False,
    }
    report["report_hash"] = canonical_hash(report)
    _atomic_json(output / "report.json", report)
    return report


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase6-results",
        type=Path,
        default=DEFAULT_PHASE6_RESULTS,
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--run-kind",
        choices=("feasibility", "pilot", "formal"),
        default="feasibility",
    )
    parser.add_argument(
        "--state",
        dest="states",
        action="append",
        help="Phase 6 development state EPISODE:POLICY:STEP",
    )
    parser.add_argument("--tapes", type=int, default=1)
    return parser.parse_args()


if __name__ == "__main__":
    with preserve_process_rng():
        summary = run(parse_args())
    print(json.dumps(summary, indent=2, sort_keys=True))
