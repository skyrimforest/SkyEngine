"""Freeze and materialize the zero-simulation Phase 7.6 pilot manifests."""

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
from experiment.skycausal.phase76.contexts import (
    materialize_context,
    phase76_pilot_contexts,
    root_for_tape,
)
from experiment.skycausal.phase76.features import (
    extract_root_features,
    feature_schema_payload,
)
from experiment.skycausal.phase76.futures import (
    family_assignments,
    future_distribution_payload,
    materialize_future,
)
from experiment.skycausal.phase76.protocol import (
    FUTURE_FAMILY_WEIGHTS,
    PHASE76_DEFAULT_OUTPUT,
    PHASE76_DEV_K_OPTIONS,
    PHASE76_HELD_FUTURES,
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


def freeze_protocol(output: Path) -> dict[str, Any]:
    output = Path(output)
    expected = protocol_payload()
    path = output / "phase76_protocol.json"
    if path.exists():
        existing = _load_json(path)
        if existing != expected:
            if list((output / "outcomes").glob("*.json")):
                raise ValueError(
                    "Phase 7.6 protocol drifted after outcome commit"
                )
            atomic_json(path, expected)
    else:
        atomic_json(path, expected)
    return expected


def model_manifest_payload() -> dict[str, Any]:
    payload = {
        "schema_version": "skycausal.phase76-model-manifest.v1",
        "pilot_training_authorized": False,
        "full_development_training_requires_pilot_go": True,
        "baselines": [
            {
                "id": "global_best",
                "features": [],
                "selection": "minimum development expected cost",
            },
            {
                "id": "context_best",
                "features": ["workload_family"],
                "selection": (
                    "minimum development expected cost within workload"
                ),
            },
            {
                "id": "workload_topology_lookup",
                "features": ["workload_family", "topology_family"],
                "selection": (
                    "minimum development expected cost within cell"
                ),
            },
            {
                "id": "linear_relative_cost",
                "features": "frozen feature ablation groups",
                "target": "Q(action)-Q(context_best_action)",
            },
        ],
        "model_families_in_order": [
            {
                "id": "ridge_relative_cost",
                "kind": "cost_regression",
                "alpha_grid": [0.0, 0.0001, 0.001, 0.01, 0.1, 1.0],
            },
            {
                "id": "logistic_pairwise",
                "kind": "pairwise_ranking",
                "c_grid": [0.1, 1.0, 10.0],
            },
            {
                "id": "multinomial_logistic",
                "kind": "direct_classification_baseline",
                "c_grid": [0.1, 1.0, 10.0],
            },
            {
                "id": "gbdt_relative_cost",
                "kind": "cost_regression",
                "max_depth_grid": [2, 3, 4],
                "estimators_grid": [50, 100, 200],
                "learning_rate_grid": [0.03, 0.1],
            },
            {
                "id": "small_mlp_relative_cost",
                "kind": "cost_regression",
                "hidden_width_grid": [16, 32],
                "hidden_layer_count": [1, 2],
            },
        ],
        "cross_validation": {
            "method": "grouped_5_fold",
            "group": "root_context",
            "stratify": ["workload_family", "topology_family"],
            "future_split_across_folds": False,
        },
        "primary_model_metric_order": [
            "held_future_closed_loop_cost",
            "decision_regret",
            "worst_case_regression",
            "complexity",
        ],
        "simplicity_rule": (
            "if mean cost differs by less than 0.5%, select simpler model"
        ),
        "forbidden_first_round": [
            "transformer",
            "gnn",
            "rl",
            "neural_mcts",
            "foundation_model",
        ],
    }
    payload["manifest_hash"] = canonical_hash(payload)
    return payload


def _quota_counts(total: int) -> dict[str, int]:
    return {
        family: round(total * weight)
        for family, weight in FUTURE_FAMILY_WEIGHTS.items()
    }


def run_stage0(
    output: Path = PHASE76_DEFAULT_OUTPUT,
) -> dict[str, Any]:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    protocol = freeze_protocol(output)
    feature_schema = feature_schema_payload()
    future_distribution = future_distribution_payload()
    model_manifest = model_manifest_payload()
    atomic_json(output / "phase76_feature_schema.json", feature_schema)
    atomic_json(
        output / "phase76_future_distribution.json",
        future_distribution,
    )
    atomic_json(output / "phase76_model_manifest.json", model_manifest)

    contexts = phase76_pilot_contexts()
    assignments = family_assignments(contexts)
    recipes = optimization_recipes()
    recipe_by_id = {item.recipe_id: item for item in recipes}
    active_recipe = recipe_by_id[CURRENT_RECIPE_ID]
    catalog = SolverCatalog.from_runtime_factories()
    phase7_workload_hashes = {
        item.structure_hash for item in phase7_workloads()
    }

    root_rows = []
    future_rows = []
    for context in contexts:
        env, env_snapshot, runtime_snapshot, config = materialize_context(
            context,
            catalog=catalog,
            active_recipe=active_recipe,
        )
        features = extract_root_features(
            context.workload,
            context.topology,
        )
        marker_tape_hash = canonical_hash(
            {
                "namespace": "phase76-root-no-future-marker",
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
            "schema_version": "skycausal.phase76-root-artifact.v1",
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
                "feature_schema_hash": feature_schema["schema_hash"],
                "feature_hash": features["feature_hash"],
                "features": features,
                "future_observables_in_feature_vector": False,
            }
        )
        for split, count in (
            ("development", max(PHASE76_DEV_K_OPTIONS)),
            ("held", PHASE76_HELD_FUTURES),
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
                        "physical_snapshot_hash": (
                            root_state.env_snapshot_hash
                        ),
                        "runtime_snapshot_hash": (
                            runtime_snapshot.digest
                        ),
                        "feature_hash": features["feature_hash"],
                    }
                )

    root_rows.sort(key=lambda item: item["context_index"])
    future_rows.sort(
        key=lambda item: (
            item["context_id"],
            item["split"],
            item["future_index"],
        )
    )
    workload_hashes = {
        item["workload_structure_hash"] for item in root_rows
    }
    root_manifest = {
        "schema_version": "skycausal.phase76-root-manifest.v1",
        "protocol_fingerprint": protocol["protocol_fingerprint"],
        "root_count": len(root_rows),
        "cell_count": len(
            {
                (item["workload_family"], item["topology_family"])
                for item in root_rows
            }
        ),
        "unique_workload_structure_count": len(workload_hashes),
        "phase7_workload_hash_overlap_count": len(
            workload_hashes & phase7_workload_hashes
        ),
        "unique_physical_snapshot_count": len(
            {item["physical_snapshot_hash"] for item in root_rows}
        ),
        "rows": root_rows,
    }
    root_manifest["manifest_hash"] = canonical_hash(root_manifest)

    prefix_counts = {}
    for count in PHASE76_DEV_K_OPTIONS:
        counts = Counter(
            item["tape_family"]
            for item in future_rows
            if item["split"] == "development"
            and item["future_index"] < count
        )
        expected = _quota_counts(len(contexts) * count)
        if dict(counts) != expected:
            raise RuntimeError(
                f"development K={count} future quota drift: "
                f"{dict(counts)} != {expected}"
            )
        prefix_counts[str(count)] = dict(sorted(counts.items()))
    held_counts = Counter(
        item["tape_family"]
        for item in future_rows
        if item["split"] == "held"
    )
    expected_held = _quota_counts(
        len(contexts) * PHASE76_HELD_FUTURES
    )
    if dict(held_counts) != expected_held:
        raise RuntimeError("held future quota drift")
    tape_hashes = [item["tape_hash"] for item in future_rows]
    if len(tape_hashes) != len(set(tape_hashes)):
        raise RuntimeError("Phase 7.6 concrete future Tapes are not unique")
    future_manifest = {
        "schema_version": "skycausal.phase76-future-manifest.v1",
        "protocol_fingerprint": protocol["protocol_fingerprint"],
        "future_count": len(future_rows),
        "development_future_count": len(contexts)
        * max(PHASE76_DEV_K_OPTIONS),
        "held_future_count": len(contexts) * PHASE76_HELD_FUTURES,
        "development_prefix_family_counts": prefix_counts,
        "held_family_counts": dict(sorted(held_counts.items())),
        "unique_tape_hash_count": len(set(tape_hashes)),
        "split_seed_namespaces_disjoint": True,
        "rows": future_rows,
    }
    future_manifest["manifest_hash"] = canonical_hash(future_manifest)
    atomic_json(output / "phase76_root_manifest.json", root_manifest)
    atomic_json(output / "phase76_future_manifest.json", future_manifest)

    report = {
        "schema_version": "skycausal.phase76-stage0-report.v1",
        "simulator_transition_calls": 0,
        "protocol_fingerprint": protocol["protocol_fingerprint"],
        "root_count": root_manifest["root_count"],
        "cell_count": root_manifest["cell_count"],
        "unique_workload_structure_count": root_manifest[
            "unique_workload_structure_count"
        ],
        "phase7_workload_hash_overlap_count": root_manifest[
            "phase7_workload_hash_overlap_count"
        ],
        "future_count": future_manifest["future_count"],
        "feature_schema_hash": feature_schema["schema_hash"],
        "future_distribution_hash": future_distribution[
            "distribution_hash"
        ],
        "model_manifest_hash": model_manifest["manifest_hash"],
        "root_manifest_hash": root_manifest["manifest_hash"],
        "future_manifest_hash": future_manifest["manifest_hash"],
        "passed": all(
            (
                root_manifest["root_count"] == 36,
                root_manifest["cell_count"] == 36,
                root_manifest["unique_workload_structure_count"] == 36,
                root_manifest["phase7_workload_hash_overlap_count"] == 0,
                root_manifest["unique_physical_snapshot_count"] == 36,
                future_manifest["future_count"] == 360,
                future_manifest["unique_tape_hash_count"] == 360,
            )
        ),
    }
    atomic_json(output / "phase76_stage0_report.json", report)
    return report
