"""Freeze and materialize zero-transition Phase 7.6B manifests."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import pickle
from typing import Any

from experiment.skycausal.phase7.integrity import atomic_json
from experiment.skycausal.phase7.protocol import (
    CURRENT_RECIPE_ID,
    optimization_recipes,
    phase7_workloads,
)
from experiment.skycausal.phase76.contexts import phase76_pilot_contexts
from experiment.skycausal.phase76b.contexts import (
    materialize_context,
    phase76b_contexts,
    root_for_tape,
)
from experiment.skycausal.phase76b.features import (
    extract_phase76b_features,
    feature_schema_payload,
)
from experiment.skycausal.phase76b.futures import (
    family_assignments,
    future_distribution_payload,
    materialize_future,
)
from experiment.skycausal.phase76b.protocol import (
    FUTURE_FAMILY_WEIGHTS,
    PHASE76B_CONFIRMATION_ROOT_COUNT,
    PHASE76B_DEFAULT_OUTPUT,
    PHASE76B_DEVELOPMENT_ROOT_COUNT,
    PHASE76B_K_DEV,
    PHASE76B_K_EVAL,
    PHASE76B_ROOT_COUNT,
    PHASE76B_ROOTS_PER_CELL,
    protocol_payload,
)
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import canonical_hash


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _atomic_pickle(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(pickle.dumps(payload, protocol=4))
    temporary.replace(path)


def _quota_counts(total: int) -> dict[str, int]:
    return {
        family: round(total * weight)
        for family, weight in FUTURE_FAMILY_WEIGHTS.items()
    }


def freeze_protocol(output: Path) -> dict[str, Any]:
    expected = protocol_payload()
    path = output / "phase76b_protocol.json"
    if path.exists():
        existing = _load_json(path)
        if existing != expected:
            if list((output / "outcomes").glob("*.json")):
                raise ValueError(
                    "Phase 7.6B protocol drifted after outcome commit"
                )
            atomic_json(path, expected)
    else:
        atomic_json(path, expected)
    return expected


def _feature_complete(
    features: dict[str, Any],
    schema: dict[str, Any],
) -> bool:
    for group, names in schema["groups"].items():
        values = features[group]
        if sorted(values) != sorted(names):
            return False
    return True


def run_stage0(
    output: Path = PHASE76B_DEFAULT_OUTPUT,
) -> dict[str, Any]:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    protocol = freeze_protocol(output)
    feature_schema = feature_schema_payload()
    future_distribution = future_distribution_payload()
    atomic_json(
        output / "phase76b_feature_schema.json",
        feature_schema,
    )
    atomic_json(
        output / "phase76b_future_distribution.json",
        future_distribution,
    )

    contexts = phase76b_contexts()
    assignments = family_assignments(contexts)
    recipes = optimization_recipes()
    recipe_by_id = {item.recipe_id: item for item in recipes}
    active_recipe = recipe_by_id[CURRENT_RECIPE_ID]
    catalog = SolverCatalog.from_runtime_factories()
    previous_phase7_hashes = {
        item.structure_hash for item in phase7_workloads()
    }
    previous_phase76_hashes = {
        item.workload.structure_hash for item in phase76_pilot_contexts()
    }

    root_rows = []
    future_rows = []
    for context in contexts:
        env, env_snapshot, runtime_snapshot, config = materialize_context(
            context,
            catalog=catalog,
            active_recipe=active_recipe,
        )
        features = extract_phase76b_features(
            context.workload,
            context.topology,
        )
        if not _feature_complete(features, feature_schema):
            raise RuntimeError(
                f"Phase 7.6B feature schema drift: {context.context_id}"
            )
        marker_tape_hash = canonical_hash(
            {
                "namespace": "phase76b-root-no-future-marker",
                "context_id": context.context_id,
            }
        )
        root_state = root_for_tape(
            env_snapshot=env_snapshot,
            active_recipe=active_recipe,
            runtime_snapshot=runtime_snapshot,
            tape_hash=marker_tape_hash,
        )
        artifact = {
            "schema_version": "skycausal.phase76b-root-artifact.v1",
            "context_identity": context.identity(),
            "config": deepcopy(config),
            "root_state": root_state.to_artifact(),
            "marker_tape_hash": marker_tape_hash,
            "features": features,
        }
        root_path = output / "roots" / f"{context.context_id}.pkl"
        _atomic_pickle(root_path, artifact)
        root_rows.append(
            {
                **context.identity(),
                "root_artifact_path": str(root_path.relative_to(output)),
                "root_artifact_sha256": _sha256(root_path),
                "physical_snapshot_hash": root_state.env_snapshot_hash,
                "physical_snapshot_artifact_hash": (
                    root_state.env_artifact_hash
                ),
                "runtime_snapshot_hash": runtime_snapshot.digest,
                "runtime_snapshot_artifact_hash": (
                    runtime_snapshot.artifact_digest
                ),
                "active_recipe_id": active_recipe.recipe_id,
                "active_recipe_hash": active_recipe.recipe_hash,
                "candidate_recipe_ids": [
                    item.recipe_id for item in recipes
                ],
                "feature_schema_hash": feature_schema["schema_hash"],
                "feature_hash": features["feature_hash"],
                "features": features,
                "future_observables_in_feature_vector": False,
            }
        )
        for split, count in (
            ("development", PHASE76B_K_DEV),
            ("evaluation", PHASE76B_K_EVAL),
        ):
            for index in range(count):
                family = assignments[
                    (context.context_id, split, index)
                ]
                _tape, future = materialize_future(
                    env,
                    context_id=context.context_id,
                    split=split,
                    future_index=index,
                    family=family,
                )
                future_rows.append(
                    {
                        **future,
                        "population_split": context.population_split,
                        "context_slot": context.context_slot,
                        "physical_snapshot_hash": (
                            root_state.env_snapshot_hash
                        ),
                        "runtime_snapshot_hash": runtime_snapshot.digest,
                        "feature_hash": features["feature_hash"],
                    }
                )

    root_rows.sort(key=lambda item: int(item["context_index"]))
    future_rows.sort(
        key=lambda item: (
            item["population_split"],
            item["context_id"],
            item["split"],
            int(item["future_index"]),
        )
    )
    structure_hashes = {
        item["workload_structure_hash"] for item in root_rows
    }
    cell_counts = Counter(
        (item["workload_family"], item["topology_family"])
        for item in root_rows
    )
    split_counts = Counter(
        item["population_split"] for item in root_rows
    )
    root_manifest = {
        "schema_version": "skycausal.phase76b-root-manifest.v1",
        "protocol_fingerprint": protocol["protocol_fingerprint"],
        "root_count": len(root_rows),
        "cell_count": len(cell_counts),
        "roots_per_cell_counts": sorted(set(cell_counts.values())),
        "population_split_counts": dict(sorted(split_counts.items())),
        "unique_root_identity_count": len(
            {item["context_id"] for item in root_rows}
        ),
        "unique_workload_structure_count": len(structure_hashes),
        "unique_physical_snapshot_count": len(
            {item["physical_snapshot_hash"] for item in root_rows}
        ),
        "phase7_phase75_workload_overlap_count": len(
            structure_hashes & previous_phase7_hashes
        ),
        "phase76_pilot_workload_overlap_count": len(
            structure_hashes & previous_phase76_hashes
        ),
        "feature_schema_complete_count": len(root_rows),
        "confirmation_outcomes_opened": False,
        "rows": root_rows,
    }
    root_manifest["manifest_hash"] = canonical_hash(root_manifest)

    quota_audit = {}
    for population, root_count in (
        ("development", PHASE76B_DEVELOPMENT_ROOT_COUNT),
        ("confirmation", PHASE76B_CONFIRMATION_ROOT_COUNT),
    ):
        for split, count in (
            ("development", PHASE76B_K_DEV),
            ("evaluation", PHASE76B_K_EVAL),
        ):
            observed = Counter(
                item["tape_family"]
                for item in future_rows
                if item["population_split"] == population
                and item["split"] == split
            )
            expected = _quota_counts(root_count * count)
            if dict(observed) != expected:
                raise RuntimeError(
                    f"Phase 7.6B future quota drift: "
                    f"{population}/{split}: {dict(observed)} != {expected}"
                )
            quota_audit[f"{population}:{split}"] = dict(
                sorted(observed.items())
            )
    tape_hashes = [item["tape_hash"] for item in future_rows]
    if len(tape_hashes) != len(set(tape_hashes)):
        raise RuntimeError("Phase 7.6B future Tapes are not unique")
    future_manifest = {
        "schema_version": "skycausal.phase76b-future-manifest.v1",
        "protocol_fingerprint": protocol["protocol_fingerprint"],
        "future_count": len(future_rows),
        "development_future_count": (
            PHASE76B_ROOT_COUNT * PHASE76B_K_DEV
        ),
        "evaluation_future_count": (
            PHASE76B_ROOT_COUNT * PHASE76B_K_EVAL
        ),
        "unique_tape_hash_count": len(set(tape_hashes)),
        "split_seed_namespaces_disjoint": True,
        "population_split_quota_counts": quota_audit,
        "confirmation_outcomes_opened": False,
        "rows": future_rows,
    }
    future_manifest["manifest_hash"] = canonical_hash(future_manifest)
    atomic_json(output / "phase76b_root_manifest.json", root_manifest)
    atomic_json(output / "phase76b_future_manifest.json", future_manifest)

    checks = {
        "root_count_216": root_manifest["root_count"] == 216,
        "cell_count_36": root_manifest["cell_count"] == 36,
        "six_roots_per_cell": (
            root_manifest["roots_per_cell_counts"]
            == [PHASE76B_ROOTS_PER_CELL]
        ),
        "development_confirmation_split": (
            split_counts["development"] == 180
            and split_counts["confirmation"] == 36
        ),
        "unique_root_identities": (
            root_manifest["unique_root_identity_count"] == 216
        ),
        "unique_workload_structures": (
            root_manifest["unique_workload_structure_count"] == 216
        ),
        "unique_physical_snapshots": (
            root_manifest["unique_physical_snapshot_count"] == 216
        ),
        "phase7_phase75_overlap_zero": (
            root_manifest[
                "phase7_phase75_workload_overlap_count"
            ]
            == 0
        ),
        "phase76_overlap_zero": (
            root_manifest["phase76_pilot_workload_overlap_count"] == 0
        ),
        "feature_schema_complete": (
            root_manifest["feature_schema_complete_count"] == 216
        ),
        "future_count_2592": len(future_rows) == 2592,
        "unique_future_tapes": len(set(tape_hashes)) == 2592,
        "confirmation_outcomes_closed": not list(
            (output / "outcomes" / "confirmation").glob("*.json")
        ),
    }
    report = {
        "schema_version": "skycausal.phase76b-stage0-report.v1",
        "simulator_transition_calls": 0,
        "protocol_fingerprint": protocol["protocol_fingerprint"],
        "root_manifest_hash": root_manifest["manifest_hash"],
        "future_manifest_hash": future_manifest["manifest_hash"],
        "feature_schema_hash": feature_schema["schema_hash"],
        "future_distribution_hash": future_distribution[
            "distribution_hash"
        ],
        "checks": checks,
        "passed": all(checks.values()),
    }
    report["semantic_hash"] = canonical_hash(report)
    atomic_json(output / "phase76b_stage0_report.json", report)
    return report
