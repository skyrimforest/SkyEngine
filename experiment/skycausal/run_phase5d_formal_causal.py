"""Run Phase 5D-Formal held-out factorial causal generalization."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stdout
import fcntl
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable

from experiment.skycausal.causal_factorial.branch_executor import (
    FactorialBranchExecutor,
    FactorialStateMetadata,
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
from experiment.skycausal.causal_factorial.formal_analysis import (
    analyze_formal_dataset,
)
from experiment.skycausal.causal_factorial.formal_integrity import (
    audit_formal_manifests,
    audit_formal_outcomes,
    forbidden_development_identity,
)
from experiment.skycausal.causal_factorial.formal_protocol import (
    CONTINUITY_STATE_COUNT,
    FormalCausalProtocol,
)
from experiment.skycausal.causal_factorial.formal_provider import (
    FORMAL_TERMINAL_MAX_STEPS,
    FormalCausalStateProvider,
)
from experiment.skycausal.causal_factorial.formal_tape_family import (
    FormalTapeRecord,
    formal_tape_manifest,
    state_formal_tapes,
)
from experiment.skycausal.causal_factorial.protocol import FactorialProtocol
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import canonical_hash


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PILOT_RESULTS = (
    REPO_ROOT
    / "experiment/skycausal/results/"
    "phase5d_factorial_causal_pilot_20260814"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiment/skycausal/results/"
    "phase5d_factorial_causal_formal_20260814"
)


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


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_hashes() -> dict[str, str]:
    causal_sources = sorted(
        (
            REPO_ROOT / "experiment/skycausal/causal_factorial"
        ).glob("*.py")
    )
    contracts = [
        Path(__file__).resolve(),
        REPO_ROOT / "experiment/skycausal/counterfactual_evaluation.py",
        REPO_ROOT / "experiment/skycausal/solver_recipe.py",
        REPO_ROOT / "experiment/skycausal/runtime_solver_catalog.py",
        REPO_ROOT / "experiment/skycausal/sequential/search_state.py",
        REPO_ROOT / "experiment/skycausal/sequential/transition.py",
        REPO_ROOT / "sky_executor/grid_factory/factory/snapshot.py",
        REPO_ROOT
        / "sky_executor/grid_factory/factory/Events/exception_injector.py",
    ]
    return {
        str(path.relative_to(REPO_ROOT)): _sha256(path)
        for path in sorted(set(causal_sources + contracts))
    }


@contextmanager
def _single_writer(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / ".formal_runner.lock"
    with lock_path.open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                f"another formal runner is writing {output}"
            ) from exc
        handle.seek(0)
        handle.truncate()
        handle.write(f"pid={os.getpid()}\n")
        handle.flush()
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@contextmanager
def _solver_output(enabled: bool):
    if enabled:
        yield
        return
    with open(os.devnull, "w", encoding="utf-8") as sink:
        with redirect_stdout(sink):
            yield


def _metadata(state) -> FactorialStateMetadata:
    spec = state.state_spec
    return FactorialStateMetadata(
        state_id=spec.state_id,
        workload_id=spec.workload_id,
        workload_family=spec.workload_family,
        map_topology_hash=spec.map_topology_hash,
        source_split=spec.source_split,
        state_stratum=spec.state_stratum,
        feature_vector=spec.feature_vector,
    )


def _write_dataset(
    path: Path,
    records: Iterable,
    *,
    protocol_hash: str,
    dataset_kind: str,
) -> FactorialCausalDataset:
    dataset = FactorialCausalDataset.from_records(
        tuple(records),
        protocol_hash=protocol_hash,
        metadata={
            "run_kind": "formal",
            "dataset_kind": dataset_kind,
            "causal_scope": "simulator_conditional",
            "held_out_provider": True,
            "wall_clock_excluded_from_semantic_identity": True,
        },
    )
    _atomic_json(path, dataset.to_dict())
    return dataset


def _existing_dataset(
    path: Path,
    *,
    protocol_hash: str,
) -> FactorialCausalDataset | None:
    if not path.exists():
        return None
    dataset = FactorialCausalDataset.from_dict(_load_json(path))
    if dataset.protocol_hash != protocol_hash:
        raise ValueError(f"stale dataset protocol hash: {path}")
    return dataset


def _active_configuration(configurations):
    matches = [
        configuration
        for configuration in configurations
        if configuration.assigner_level == "nearest"
        and configuration.mapf_level == "liveness_guard"
    ]
    if len(matches) != 1:
        raise RuntimeError("formal active configuration is not unique")
    return matches[0]


def _build_protocol(
    *,
    args,
    catalog,
):
    configurations = analysis_factorial_configurations()
    active = _active_configuration(configurations)
    provider = FormalCausalStateProvider(
        catalog=catalog,
        active_recipe=active.recipe,
    )
    with _solver_output(args.verbose_solvers):
        states = provider.materialize_all()
    state_manifest = provider.manifest(states)
    tapes_by_state = {}
    tape_records: list[FormalTapeRecord] = []
    for state in states:
        tapes, records = state_formal_tapes(state)
        tapes_by_state[state.definition.state_id] = tapes
        tape_records.extend(records)
    tape_manifest = formal_tape_manifest(
        states,
        tapes_by_state,
        tuple(tape_records),
    )
    pilot_protocol = _load_json(
        args.pilot_results / "protocol.json"
    )
    pilot_dataset = _load_json(
        args.pilot_results / "raw_outcomes.json"
    )
    forbidden = forbidden_development_identity(
        pilot_protocol,
        pilot_dataset,
    )
    integrity = audit_formal_manifests(
        state_manifest=state_manifest,
        tape_manifest=tape_manifest,
        forbidden=forbidden,
    )
    if not integrity.passed:
        raise RuntimeError(
            "formal manifest integrity failed closed: "
            + ", ".join(
                name
                for name, passed in integrity.checks.items()
                if not passed
            )
        )
    sources = _source_hashes()
    factorial = FactorialProtocol(
        run_kind="formal",
        states=tuple(state.state_spec for state in states),
        tapes_by_state=tapes_by_state,
        configurations=configurations,
        source_hashes=sources,
    )
    formal = FormalCausalProtocol(
        factorial_protocol=factorial,
        state_manifest=state_manifest,
        tape_manifest=tape_manifest,
        forbidden_development=forbidden,
        source_hashes=sources,
    )
    return (
        formal,
        states,
        tapes_by_state,
        configurations,
        integrity,
    )


def _write_protocol_artifacts(
    output: Path,
    *,
    protocol: FormalCausalProtocol,
    integrity,
) -> None:
    protocol_payload = {
        **protocol.to_dict(),
        "formal_fingerprint": protocol.fingerprint,
    }
    protocol_path = output / "formal_protocol.json"
    if protocol_path.exists():
        existing = _load_json(protocol_path)
        if existing.get("formal_fingerprint") != protocol.fingerprint:
            raise ValueError("output contains a different formal protocol")
    else:
        _atomic_json(protocol_path, protocol_payload)
    _atomic_json(
        output / "formal_state_manifest.json",
        protocol.state_manifest,
    )
    _atomic_json(
        output / "formal_tape_manifest.json",
        protocol.tape_manifest,
    )
    _atomic_json(
        output / "formal_integrity.json",
        integrity.to_dict(),
    )


def _factor_space_audits(
    output: Path,
    *,
    protocol: FormalCausalProtocol,
    states,
    tapes_by_state,
    configurations,
    catalog,
    verbose_solvers: bool,
) -> list[dict[str, Any]]:
    path = output / "factor_space_audit.json"
    existing = _load_json(path) if path.exists() else {}
    if existing and existing.get("protocol_hash") != protocol.fingerprint:
        raise ValueError("stale formal factor-space audit")
    audits_by_state = {
        str(audit["state_id"]): audit
        for audit in existing.get("audits") or ()
    }
    for state in states:
        state_id = state.definition.state_id
        if state_id in audits_by_state:
            continue
        auditor = FactorSpaceAuditor(
            env_template=state.env_template,
            catalog=catalog,
            intervention_horizon=50,
        )
        tape_id, tape = tapes_by_state[state_id][0]
        with _solver_output(verbose_solvers):
            audit = auditor.audit(
                source_root=state.root,
                tape=tape,
                configurations=configurations,
                metadata=_metadata(state),
                tape_id=tape_id,
                terminal_max_steps=(
                    FORMAL_TERMINAL_MAX_STEPS
                    - state.root.physical_step
                ),
            )
        audits_by_state[state_id] = audit.to_dict()
        payload = {
            "schema_version": "skycausal.factor-space-audit-set.v1",
            "protocol_hash": protocol.fingerprint,
            "audits": [
                audits_by_state[key]
                for key in sorted(audits_by_state)
            ],
            "all_states_complete": (
                len(audits_by_state) == len(states)
                and all(
                    row["complete_assigner_mapf_product"]
                    for row in audits_by_state.values()
                )
            ),
        }
        _atomic_json(path, payload)
        print(
            f"[phase5d-formal] factor-space {state_id}: "
            f"{audit.complete_assigner_mapf_product}",
            flush=True,
        )
        if not audit.complete_assigner_mapf_product:
            raise RuntimeError(
                f"formal factor-space gate failed: {state_id}"
            )
    return [
        audits_by_state[key] for key in sorted(audits_by_state)
    ]


def _run_factorial(
    output: Path,
    *,
    protocol: FormalCausalProtocol,
    states,
    tapes_by_state,
    configurations,
    catalog,
    reverse_order: bool,
    verbose_solvers: bool,
) -> FactorialCausalDataset:
    path = output / "raw_outcomes.json"
    existing = _existing_dataset(
        path,
        protocol_hash=protocol.fingerprint,
    )
    records_by_id = {
        record.identity: record
        for record in (existing.records if existing is not None else ())
    }
    state_order = tuple(reversed(states)) if reverse_order else states
    configuration_order = (
        tuple(reversed(configurations))
        if reverse_order
        else configurations
    )
    for state in state_order:
        state_id = state.definition.state_id
        executor = FactorialBranchExecutor(
            env_template=state.env_template,
            catalog=catalog,
            intervention_horizon=50,
        )
        tapes = tapes_by_state[state_id]
        tape_order = tuple(reversed(tapes)) if reverse_order else tapes
        for tape_id, tape in tape_order:
            expected_identities = {
                (
                    state_id,
                    tape_id,
                    configuration.recipe.recipe_id,
                )
                for configuration in configurations
            }
            present_identities = (
                expected_identities & records_by_id.keys()
            )
            if present_identities:
                if present_identities != expected_identities:
                    raise ValueError(
                        "incomplete formal Tape checkpoint: "
                        f"{state_id}/{tape_id}"
                    )
                continue
            staged_records = {}
            for configuration in configuration_order:
                identity = (
                    state_id,
                    tape_id,
                    configuration.recipe.recipe_id,
                )
                with _solver_output(verbose_solvers):
                    record = executor.execute_cold(
                        source_root=state.root,
                        tape=tape,
                        configuration=configuration,
                        metadata=_metadata(state),
                        tape_id=tape_id,
                        terminal_max_steps=(
                            FORMAL_TERMINAL_MAX_STEPS
                            - state.root.physical_step
                        ),
                    )
                if not record.valid_terminal:
                    _atomic_json(
                        output / "failed_branch.json",
                        {
                            "schema_version":
                                "skycausal.formal-failure.v1",
                            "protocol_hash": protocol.fingerprint,
                            "completed_record_count":
                                len(records_by_id),
                            "failed_record": record.to_dict(),
                        },
                    )
                    raise RuntimeError(
                        "formal branch failed closed: "
                        f"{state_id}/{tape_id}/"
                        f"{configuration.recipe.recipe_id}: "
                        f"{record.terminal_status}"
                    )
                staged_records[identity] = record
            records_by_id.update(staged_records)
            _write_dataset(
                path,
                records_by_id.values(),
                protocol_hash=protocol.fingerprint,
                dataset_kind="formal_factorial_outcomes",
            )
            print(
                f"[phase5d-formal] {state_id}/{tape_id}: "
                f"{len(records_by_id)}/2880",
                flush=True,
            )
    return _write_dataset(
        path,
        records_by_id.values(),
        protocol_hash=protocol.fingerprint,
        dataset_kind="formal_factorial_outcomes",
    )


def _run_continuity(
    output: Path,
    *,
    protocol: FormalCausalProtocol,
    states,
    tapes_by_state,
    configurations,
    catalog,
    reverse_order: bool,
    verbose_solvers: bool,
) -> FactorialCausalDataset:
    path = output / "continuity_warm_outcomes.json"
    existing = _existing_dataset(
        path,
        protocol_hash=protocol.fingerprint,
    )
    records_by_id = {
        record.identity: record
        for record in (existing.records if existing is not None else ())
    }
    continuity_ids = {
        state.definition.state_id
        for state in sorted(
            states,
            key=lambda item: item.definition.state_index,
        )[:CONTINUITY_STATE_COUNT]
    }
    selected_states = tuple(
        state
        for state in states
        if state.definition.state_id in continuity_ids
    )
    if reverse_order:
        selected_states = tuple(reversed(selected_states))
    for state in selected_states:
        matching = [
            configuration
            for configuration in configurations
            if (
                state.root.active_recipe is not None
                and configuration.recipe.recipe_hash
                == state.root.active_recipe.recipe_hash
            )
        ]
        if len(matching) != 1:
            raise RuntimeError("formal continuity recipe is not unique")
        configuration = matching[0]
        executor = FactorialBranchExecutor(
            env_template=state.env_template,
            catalog=catalog,
            intervention_horizon=50,
        )
        tapes = tapes_by_state[state.definition.state_id]
        tape_order = tuple(reversed(tapes)) if reverse_order else tapes
        for tape_id, tape in tape_order:
            identity = (
                state.definition.state_id,
                tape_id,
                configuration.recipe.recipe_id,
            )
            if identity in records_by_id:
                continue
            with _solver_output(verbose_solvers):
                record = executor.execute_warm_keep(
                    source_root=state.root,
                    tape=tape,
                    configuration=configuration,
                    metadata=_metadata(state),
                    tape_id=tape_id,
                    terminal_max_steps=(
                        FORMAL_TERMINAL_MAX_STEPS
                        - state.root.physical_step
                    ),
                )
            if not record.valid_terminal:
                raise RuntimeError(
                    "formal continuity branch failed: "
                    f"{state.definition.state_id}/{tape_id}"
                )
            records_by_id[identity] = record
            _write_dataset(
                path,
                records_by_id.values(),
                protocol_hash=protocol.fingerprint,
                dataset_kind="formal_warm_keep_outcomes",
            )
        print(
            "[phase5d-formal] continuity "
            f"{state.definition.state_id}: "
            f"{len(records_by_id)}/{CONTINUITY_STATE_COUNT * 20}",
            flush=True,
        )
    return _write_dataset(
        path,
        records_by_id.values(),
        protocol_hash=protocol.fingerprint,
        dataset_kind="formal_warm_keep_outcomes",
    )


def run(args) -> dict[str, Any]:
    output = args.output.resolve()
    pilot_results = args.pilot_results.resolve()
    args.pilot_results = pilot_results
    if not (pilot_results / "protocol.json").exists():
        raise FileNotFoundError("frozen pilot protocol is required")
    if not (pilot_results / "raw_outcomes.json").exists():
        raise FileNotFoundError("frozen pilot outcomes are required")
    with _single_writer(output):
        catalog = SolverCatalog.from_runtime_factories()
        (
            protocol,
            states,
            tapes_by_state,
            configurations,
            manifest_integrity,
        ) = _build_protocol(args=args, catalog=catalog)
        _write_protocol_artifacts(
            output,
            protocol=protocol,
            integrity=manifest_integrity,
        )
        audits = _factor_space_audits(
            output,
            protocol=protocol,
            states=states,
            tapes_by_state=tapes_by_state,
            configurations=configurations,
            catalog=catalog,
            verbose_solvers=args.verbose_solvers,
        )
        dataset = _run_factorial(
            output,
            protocol=protocol,
            states=states,
            tapes_by_state=tapes_by_state,
            configurations=configurations,
            catalog=catalog,
            reverse_order=args.reverse_order,
            verbose_solvers=args.verbose_solvers,
        )
        outcome_integrity = audit_formal_outcomes(
            dataset,
            protocol=protocol.factorial_protocol,
        )
        _atomic_json(
            output / "formal_outcome_integrity.json",
            outcome_integrity.to_dict(),
        )
        if not outcome_integrity.passed:
            raise RuntimeError("formal outcome integrity failed closed")
        warm_dataset = _run_continuity(
            output,
            protocol=protocol,
            states=states,
            tapes_by_state=tapes_by_state,
            configurations=configurations,
            catalog=catalog,
            reverse_order=args.reverse_order,
            verbose_solvers=args.verbose_solvers,
        )
        analyses = analyze_formal_dataset(
            dataset,
            warm_dataset=warm_dataset,
            protocol=protocol,
        )
        artifact_names = {
            "paired_effects": "paired_effects.json",
            "tape_family_effects": "tape_family_effects.json",
            "state_aware_advantage": "state_aware_advantage.json",
            "interaction_utility": "interaction_utility.json",
            "tape_efficiency": "tape_efficiency.json",
            "probe_cell_ablation": "probe_cell_ablation.json",
            "probe_gate": "probe_gate.json",
            "continuity_effects": "continuity_effects.json",
            "offline_predictability": "offline_predictability.json",
            "formal_analysis": "formal_analysis.json",
            "formal_report": "formal_report.json",
        }
        for key, filename in artifact_names.items():
            _atomic_json(output / filename, analyses[key])
        result = {
            "formal_fingerprint": protocol.fingerprint,
            "state_manifest_hash": protocol.state_manifest[
                "manifest_hash"
            ],
            "tape_manifest_hash": protocol.tape_manifest[
                "manifest_hash"
            ],
            "dataset_semantic_hash": dataset.semantic_hash,
            "warm_dataset_semantic_hash": warm_dataset.semantic_hash,
            "factor_space_audit_count": len(audits),
            "report_hash": analyses["formal_report"]["report_hash"],
            "scientific_verdict": analyses["formal_report"][
                "scientific_verdict"
            ],
            "reverse_order": bool(args.reverse_order),
        }
        result["run_summary_hash"] = canonical_hash(result)
        _atomic_json(output / "run_summary.json", result)
        return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run held-out Phase 5D-Formal causal generalization"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )
    parser.add_argument(
        "--pilot-results",
        type=Path,
        default=DEFAULT_PILOT_RESULTS,
    )
    parser.add_argument(
        "--reverse-order",
        action="store_true",
        help="execute states, Tapes, and cells in reverse order",
    )
    parser.add_argument(
        "--verbose-solvers",
        action="store_true",
        help="do not suppress low-level solver output",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    result = run(parse_args(argv))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
