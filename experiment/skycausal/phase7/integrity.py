"""Pre-run freeze artifacts and integrity gates for Phase 7."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from experiment.skycausal.phase7.protocol import (
    CURRENT_RECIPE_ID,
    PHASE7_EPISODE_COUNT,
    PHASE7_POLICY_COUNT,
    PHASE7_PROPOSED_POLICY_ID,
    development_baseline_selection,
    initial_recipe_id,
    materialize_episode,
    optimization_recipes,
    phase7_episode_specs,
    phase7_policy_matrix,
    protocol_core,
)
from experiment.skycausal.solver_recipe import canonical_hash


REPO_ROOT = Path(__file__).resolve().parents[3]
PHASE7_SPEC = Path(
    "/Users/bytedance/Library/Application Support/Trae CN/User/"
    "workspaceStorage/a93fe614dc86096e2612229416159715/long-text/"
    "6a7edb596f79a4019e42568f/mstqup7a-3vuu/# Phase 7....txt"
)
PHASE7_SPEC_SHA256 = (
    "eb314cd47db924cd04a38d0d9fd90b0baa4f6ee4439a34d9b1d752bf8013835b"
)
IMPLEMENTATION_FILES = (
    ".dockerignore",
    "online.dockerfile",
    "sim_server.py",
    "experiment/skycausal/phase7/__init__.py",
    "experiment/skycausal/phase7/protocol.py",
    "experiment/skycausal/phase7/integrity.py",
    "experiment/skycausal/phase7/search.py",
    "experiment/skycausal/phase7/controller.py",
    "experiment/skycausal/phase7/analysis.py",
    "experiment/skycausal/run_phase7_paper_grade.py",
    "experiment/skycausal/analyze_phase7_results.py",
    "experiment/skycausal/plot_phase7_paper_grade.py",
    "experiment/skycausal/verify_phase7_replay.py",
    "experiment/skycausal/phase6/controller/online_controller.py",
    "experiment/skycausal/phase6/controller/invocation_policy.py",
    "experiment/skycausal/phase6/controller/safety_controller.py",
    "experiment/skycausal/phase6/search/live_budgeted_backend.py",
    "experiment/skycausal/phase6/benchmark/protocol.py",
    "experiment/skycausal/budgeted_search/budget.py",
    "experiment/skycausal/budgeted_search/result.py",
    "experiment/skycausal/budgeted_search/search_tree_artifact.py",
    "experiment/skycausal/causal_factorial/formal_provider.py",
    "experiment/skycausal/counterfactual_evaluation.py",
    "experiment/skycausal/monitoring/state_monitor.py",
    "experiment/skycausal/monitoring/feature_extractor.py",
    "experiment/skycausal/sequential/orchestration_action.py",
    "experiment/skycausal/sequential/search_state.py",
    "experiment/skycausal/sequential/sequential_admission.py",
    "experiment/skycausal/sequential/transition.py",
    "experiment/skycausal/solver_catalog.py",
    "experiment/skycausal/solver_recipe.py",
    "sky_executor/grid_factory/factory/snapshot.py",
    "test/skycausal/test_phase7_paper_grade.py",
)
FROZEN_ARTIFACT_NAMES = (
    "phase7_protocol.json",
    "phase7_episode_manifest.json",
    "phase7_method_manifest.json",
    "phase7_baseline_manifest.json",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def phase7_spec_sha256() -> str:
    if PHASE7_SPEC.is_file():
        observed = sha256(PHASE7_SPEC)
        if observed != PHASE7_SPEC_SHA256:
            raise ValueError(
                "the independently authorized Phase 7 spec drifted"
            )
    return PHASE7_SPEC_SHA256


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            value,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def semantic_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            key: semantic_value(item)
            for key, item in value.items()
            if (
                key not in {
                    "runtime_ms",
                    "wall_clock_ms",
                    "decision_latencies_ms",
                }
                and not str(key).endswith("_runtime_ms")
                and not str(key).endswith("_latency_ms")
            )
        }
    if isinstance(value, (list, tuple)):
        return [semantic_value(item) for item in value]
    return deepcopy(value)


def _with_hash(payload: dict[str, Any], field: str) -> dict[str, Any]:
    result = deepcopy(payload)
    result[field] = canonical_hash(payload)
    return result


def source_hashes() -> dict[str, str]:
    missing = [
        relative
        for relative in IMPLEMENTATION_FILES
        if not (REPO_ROOT / relative).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"Phase 7 fingerprint sources are missing: {missing!r}"
        )
    return {
        relative: sha256(REPO_ROOT / relative)
        for relative in IMPLEMENTATION_FILES
    }


def build_frozen_artifacts(*, catalog) -> dict[str, dict[str, Any]]:
    recipes = optimization_recipes()
    recipe_by_id = {recipe.recipe_id: recipe for recipe in recipes}
    current_recipe = recipe_by_id[CURRENT_RECIPE_ID]
    baseline = development_baseline_selection()
    episode_rows = []
    for spec in phase7_episode_specs():
        _env, _tape, _root, identity = materialize_episode(
            spec,
            catalog=catalog,
            active_recipe=current_recipe,
        )
        episode_rows.append(identity)
    episode_manifest = _with_hash(
        {
            "schema_version": "skycausal.phase7-episode-manifest.v1",
            "source_split": "phase7_formal_test",
            "development_records_used": False,
            "canonical_initial_recipe_id": CURRENT_RECIPE_ID,
            "episode_count": len(episode_rows),
            "episodes": episode_rows,
        },
        "manifest_hash",
    )
    policies = phase7_policy_matrix()
    method_manifest = _with_hash(
        {
            "schema_version": "skycausal.phase7-method-manifest.v1",
            "formal_outcomes_used": False,
            "proposed_policy_id": PHASE7_PROPOSED_POLICY_ID,
            "candidate_recipes": [
                {
                    "recipe_id": recipe.recipe_id,
                    "recipe_hash": recipe.recipe_hash,
                    "recipe": recipe.to_dict(),
                }
                for recipe in recipes
            ],
            "policy_count": len(policies),
            "policies": [policy.to_dict() for policy in policies],
        },
        "manifest_hash",
    )
    baseline_manifest = _with_hash(
        {
            "schema_version": "skycausal.phase7-baseline-manifest.v1",
            "selection": baseline,
            "formal_outcomes_used": False,
            "initial_recipe_by_policy_and_episode": {
                policy.policy_id: {
                    spec.episode_id: initial_recipe_id(
                        policy,
                        spec,
                        baseline,
                    )
                    for spec in phase7_episode_specs()
                }
                for policy in policies
            },
        },
        "manifest_hash",
    )
    core = protocol_core()
    protocol_payload = {
        **core,
        "phase7_spec_path": str(PHASE7_SPEC),
        "phase7_spec_sha256": phase7_spec_sha256(),
        "source_hashes": source_hashes(),
        "artifact_semantic_hashes": {
            "phase7_episode_manifest.json": (
                episode_manifest["manifest_hash"]
            ),
            "phase7_method_manifest.json": (
                method_manifest["manifest_hash"]
            ),
            "phase7_baseline_manifest.json": (
                baseline_manifest["manifest_hash"]
            ),
        },
    }
    protocol_payload["experiment_fingerprint"] = canonical_hash(
        protocol_payload
    )
    artifacts = {
        "phase7_protocol.json": protocol_payload,
        "phase7_episode_manifest.json": episode_manifest,
        "phase7_method_manifest.json": method_manifest,
        "phase7_baseline_manifest.json": baseline_manifest,
    }
    validate_frozen_artifacts(artifacts)
    return artifacts


def validate_frozen_artifacts(
    artifacts: Mapping[str, Mapping[str, Any]],
) -> None:
    missing = set(FROZEN_ARTIFACT_NAMES) - set(artifacts)
    if missing:
        raise ValueError(f"missing Phase 7 freeze artifacts: {missing!r}")
    protocol = artifacts["phase7_protocol.json"]
    episodes = artifacts["phase7_episode_manifest.json"]
    methods = artifacts["phase7_method_manifest.json"]
    baselines = artifacts["phase7_baseline_manifest.json"]
    if int(protocol["episode_count"]) != PHASE7_EPISODE_COUNT:
        raise ValueError("Phase 7 episode count drifted")
    if int(protocol["policy_count"]) != PHASE7_POLICY_COUNT:
        raise ValueError("Phase 7 policy count drifted")
    if len(episodes["episodes"]) != PHASE7_EPISODE_COUNT:
        raise ValueError("episode manifest is incomplete")
    if len(methods["policies"]) != PHASE7_POLICY_COUNT:
        raise ValueError("method manifest is incomplete")
    if any(
        row["source_split"] != "phase7_formal_test"
        for row in episodes["episodes"]
    ):
        raise ValueError("episode manifest contains development data")
    episode_ids = [row["episode_id"] for row in episodes["episodes"]]
    if len(episode_ids) != len(set(episode_ids)):
        raise ValueError("episode manifest contains duplicate identities")
    if baselines["formal_outcomes_used"]:
        raise ValueError("baseline manifest used formal outcomes")
    selection = baselines["selection"]
    if (
        selection["selection_split"] != "development_only"
        or selection["formal_outcomes_used"]
        or selection["online_state_features_used"]
    ):
        raise ValueError("fixed baseline selection leaked formal state")
    if methods["proposed_policy_id"] != PHASE7_PROPOSED_POLICY_ID:
        raise ValueError("proposed method identifier drifted")
    proposed = next(
        policy
        for policy in methods["policies"]
        if policy["policy_id"] == PHASE7_PROPOSED_POLICY_ID
    )
    required = {
        "invocation": "periodic",
        "search_method": "mcts",
        "rollout_budget": 8,
        "periodic_steps": 30,
        "search_depth": 2,
        "runtime_semantics": "warm_keep_cold_switch",
    }
    if any(proposed[key] != value for key, value in required.items()):
        raise ValueError("the frozen Phase 7 proposed method drifted")
    counts = Counter(
        row["tape_profile"]["failure_class"]
        for row in episodes["episodes"]
    )
    if counts["no_failure"] < 0.60 * PHASE7_EPISODE_COUNT:
        raise ValueError("Phase 7 no-failure coverage is below 60%")
    expected_hashes = {
        "phase7_episode_manifest.json": episodes["manifest_hash"],
        "phase7_method_manifest.json": methods["manifest_hash"],
        "phase7_baseline_manifest.json": baselines["manifest_hash"],
    }
    if protocol["artifact_semantic_hashes"] != expected_hashes:
        raise ValueError("protocol-to-manifest hash binding failed")
    for name, payload in (
        ("episode", episodes),
        ("method", methods),
        ("baseline", baselines),
    ):
        unhashed = {
            key: deepcopy(value)
            for key, value in payload.items()
            if key != "manifest_hash"
        }
        if canonical_hash(unhashed) != payload["manifest_hash"]:
            raise ValueError(f"{name} manifest hash mismatch")
    protocol_unhashed = {
        key: deepcopy(value)
        for key, value in protocol.items()
        if key != "experiment_fingerprint"
    }
    if (
        canonical_hash(protocol_unhashed)
        != protocol["experiment_fingerprint"]
    ):
        raise ValueError("Phase 7 experiment fingerprint mismatch")


def freeze_protocol(output: Path, *, catalog) -> dict[str, Any]:
    output = Path(output).resolve()
    expected = build_frozen_artifacts(catalog=catalog)
    existing = [
        output / name
        for name in FROZEN_ARTIFACT_NAMES
        if (output / name).exists()
    ]
    if existing and len(existing) != len(FROZEN_ARTIFACT_NAMES):
        raise ValueError("Phase 7 freeze artifacts are only partially present")
    if existing:
        loaded = {
            name: json.loads(
                (output / name).read_text(encoding="utf-8")
            )
            for name in FROZEN_ARTIFACT_NAMES
        }
        validate_frozen_artifacts(loaded)
        if loaded != expected:
            raise ValueError(
                "stale Phase 7 protocol: use a new output directory"
            )
        return loaded["phase7_protocol.json"]
    output.mkdir(parents=True, exist_ok=True)
    for name in FROZEN_ARTIFACT_NAMES:
        atomic_json(output / name, expected[name])
    return expected["phase7_protocol.json"]


def audit_result_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_episode_ids: Sequence[str],
    expected_policy_ids: Sequence[str],
) -> dict[str, Any]:
    expected_pairs = {
        (episode_id, policy_id)
        for episode_id in expected_episode_ids
        for policy_id in expected_policy_ids
    }
    pairs = [
        (str(row["episode_id"]), str(row["policy"]["policy_id"]))
        for row in rows
    ]
    duplicate_pairs = sorted(
        pair for pair, count in Counter(pairs).items() if count != 1
    )
    missing_pairs = sorted(expected_pairs - set(pairs))
    unexpected_pairs = sorted(set(pairs) - expected_pairs)
    nonterminal = sorted(
        pair
        for pair, row in zip(pairs, rows)
        if row["terminal_status"] != "TERMINAL"
    )
    invalid_outcomes = []
    terminal_count = 0
    status_counts = Counter()
    for pair, row in zip(pairs, rows):
        status = str(row["terminal_status"])
        status_counts[status] += 1
        terminal_makespan = row.get("terminal_makespan")
        evaluation_makespan = row.get("evaluation_makespan")
        evaluation_valid = (
            not isinstance(evaluation_makespan, bool)
            and isinstance(evaluation_makespan, (int, float))
            and math.isfinite(float(evaluation_makespan))
        )
        if status == "TERMINAL":
            terminal_count += 1
            terminal_valid = (
                not isinstance(terminal_makespan, bool)
                and isinstance(terminal_makespan, (int, float))
                and math.isfinite(float(terminal_makespan))
            )
            coherent = (
                terminal_valid
                and evaluation_valid
                and math.isclose(
                    float(terminal_makespan),
                    float(evaluation_makespan),
                )
            )
        else:
            coherent = terminal_makespan is None and evaluation_valid
        if not coherent:
            invalid_outcomes.append(
                {
                    "pair": list(pair),
                    "terminal_status": status,
                    "terminal_makespan": terminal_makespan,
                    "evaluation_makespan": evaluation_makespan,
                }
            )
    root_mutations = sorted(
        pair
        for pair, row in zip(pairs, rows)
        if not row["root_unchanged"]
    )
    search_errors = []
    for pair, row in zip(pairs, rows):
        for decision in row.get("decision_log") or ():
            if decision.get("search_error"):
                search_errors.append(
                    {
                        "pair": list(pair),
                        "error": decision["search_error"],
                    }
                )
    passed = not (
        duplicate_pairs
        or missing_pairs
        or unexpected_pairs
        or invalid_outcomes
        or root_mutations
        or search_errors
    )
    return {
        "passed": passed,
        "row_count": len(rows),
        "expected_row_count": len(expected_pairs),
        "terminal_count": terminal_count,
        "nonterminal_count": len(nonterminal),
        "completion_rate": (
            terminal_count / len(rows) if rows else None
        ),
        "terminal_status_counts": dict(sorted(status_counts.items())),
        "duplicate_pairs": [list(item) for item in duplicate_pairs],
        "missing_pairs": [list(item) for item in missing_pairs],
        "unexpected_pairs": [list(item) for item in unexpected_pairs],
        "nonterminal_pairs": [list(item) for item in nonterminal],
        "invalid_outcomes": invalid_outcomes,
        "root_mutation_pairs": [list(item) for item in root_mutations],
        "search_errors": search_errors,
        "semantic_result_hash": canonical_hash(
            semantic_value(list(rows))
        ),
    }
