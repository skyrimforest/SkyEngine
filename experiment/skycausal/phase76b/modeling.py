"""Cost-sensitive model development and selector freeze for Phase 7.6B."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import itertools
import json
from pathlib import Path
from statistics import mean, median
from typing import Any, Mapping, Sequence

import numpy as np

from experiment.skycausal.phase7.integrity import atomic_json, semantic_value
from experiment.skycausal.phase76b.analysis import (
    evaluate_policy_actions,
    load_population_outcomes,
)
from experiment.skycausal.phase76b.model_core import (
    encode,
    fit_encoder,
    fit_model,
    model_semantic_hash,
    predict_model,
)
from experiment.skycausal.phase76b.protocol import (
    PHASE76B_DEFAULT_OUTPUT,
    PHASE76B_FEATURE_SETS,
    PHASE76B_PRIMARY_PRACTICAL_TIE_FRACTION,
    protocol_payload,
)
from experiment.skycausal.solver_recipe import canonical_hash


_TOLERANCE = 1e-9
_MODEL_COMPLEXITY = {
    "workload_topology_lookup": 0,
    "ridge": 1,
    "pairwise": 2,
    "gbdt": 3,
    "mlp": 4,
}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _hashed(payload: Mapping[str, Any]) -> dict[str, Any]:
    value = deepcopy(dict(payload))
    value["semantic_hash"] = canonical_hash(semantic_value(value))
    return value


def _root_manifest(output: Path):
    manifest = _load_json(output / "phase76b_root_manifest.json")
    return {
        row["context_id"]: row
        for row in manifest["rows"]
        if row["population_split"] == "development"
    }


def _q_rows(expected_q: Mapping[str, Any]):
    return {row["context_id"]: row for row in expected_q["rows"]}


def _q_map(row: Mapping[str, Any]) -> dict[str, float]:
    return {
        action["action_id"]: float(action["mean_q"])
        for action in row["actions"]
    }


def _fit_lookup(
    expected_q: Mapping[str, Any],
    train_ids: set[str],
    *,
    level: str,
) -> dict[str, str]:
    grouped: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in expected_q["rows"]:
        if row["context_id"] not in train_ids:
            continue
        if level == "global":
            key = "global"
        elif level == "workload":
            key = str(row["workload_family"])
        elif level == "cell":
            key = (
                f"{row['workload_family']}|{row['topology_family']}"
            )
        else:
            raise ValueError(f"unknown lookup level: {level}")
        for action in row["actions"]:
            grouped[key][action["action_id"]].append(
                float(action["mean_q"])
            )
    return {
        key: min(
            costs,
            key=lambda action_id: (
                mean(costs[action_id]),
                action_id,
            ),
        )
        for key, costs in sorted(grouped.items())
    }


def _lookup_action(
    mapping: Mapping[str, str],
    row: Mapping[str, Any],
    *,
    level: str,
) -> str:
    if level == "global":
        return mapping["global"]
    if level == "workload":
        return mapping[row["workload_family"]]
    return mapping[
        f"{row['workload_family']}|{row['topology_family']}"
    ]


def _fold_ids(expected_q: Mapping[str, Any], fold: int):
    validation = {
        row["context_id"]
        for row in expected_q["rows"]
        if int(row["context_slot"]) == fold
    }
    training = {
        row["context_id"]
        for row in expected_q["rows"]
        if int(row["context_slot"]) != fold
    }
    if len(validation) != 36 or len(training) != 144:
        raise ValueError("Phase 7.6B five-fold cell split drift")
    return training, validation


def _training_matrix(
    *,
    expected_q: Mapping[str, Any],
    root_by_id: Mapping[str, Mapping[str, Any]],
    context_ids: set[str],
    encoder: Mapping[str, Any],
    workload_mapping: Mapping[str, str],
    action_ids: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    row_by_id = _q_rows(expected_q)
    x_rows = []
    y_rows = []
    pairs = []
    for context_id in sorted(context_ids):
        row = row_by_id[context_id]
        q = _q_map(row)
        baseline = q[workload_mapping[row["workload_family"]]]
        encoded = {
            action_id: encode(
                encoder,
                root_by_id[context_id],
                action_id=action_id,
            )
            for action_id in action_ids
        }
        for action_id in action_ids:
            x_rows.append(encoded[action_id])
            y_rows.append(q[action_id] - baseline)
        for left_index, left in enumerate(action_ids):
            for right in action_ids[left_index + 1 :]:
                lower = min(q[left], q[right])
                if (
                    abs(q[left] - q[right])
                    < PHASE76B_PRIMARY_PRACTICAL_TIE_FRACTION * lower
                    + _TOLERANCE
                ):
                    continue
                cheaper, expensive = (
                    (left, right) if q[left] < q[right] else (right, left)
                )
                pairs.append(encoded[expensive] - encoded[cheaper])
    return (
        np.vstack(x_rows),
        np.asarray(y_rows, dtype=float),
        np.vstack(pairs),
    )


def _fit_fold_model(
    *,
    kind: str,
    config: Mapping[str, Any],
    feature_set: str,
    fold: int,
    expected_q: Mapping[str, Any],
    root_by_id: Mapping[str, Mapping[str, Any]],
    action_ids: Sequence[str],
) -> tuple[dict[str, str], dict[str, Any]]:
    train_ids, validation_ids = _fold_ids(expected_q, fold)
    workload_mapping = _fit_lookup(
        expected_q,
        train_ids,
        level="workload",
    )
    encoder = fit_encoder(
        root_by_id,
        sorted(train_ids),
        action_ids=action_ids,
        feature_set=feature_set,
    )
    x, y, pairs = _training_matrix(
        expected_q=expected_q,
        root_by_id=root_by_id,
        context_ids=train_ids,
        encoder=encoder,
        workload_mapping=workload_mapping,
        action_ids=action_ids,
    )
    target_center = float(y.mean())
    target_scale = float(y.std())
    if target_scale < 1e-9:
        target_scale = 1.0
    normalized_y = (y - target_center) / target_scale
    seed = int(
        canonical_hash(
            {
                "phase": "phase76b",
                "kind": kind,
                "config": dict(config),
                "feature_set": feature_set,
                "fold": fold,
            }
        )[:16],
        16,
    ) % (2**31 - 1)
    model = fit_model(
        kind=kind,
        x=x,
        y=normalized_y,
        config=config,
        pair_differences=pairs,
        seed=seed,
    )
    predictions = {}
    rankings = {}
    for context_id in sorted(validation_ids):
        matrix = np.vstack(
            [
                encode(
                    encoder,
                    root_by_id[context_id],
                    action_id=action_id,
                )
                for action_id in action_ids
            ]
        )
        scores = predict_model(model, matrix)
        ranking = [
            action_id
            for action_id, _score in sorted(
                zip(action_ids, scores),
                key=lambda item: (float(item[1]), item[0]),
            )
        ]
        rankings[context_id] = ranking
        predictions[context_id] = ranking[0]
    return predictions, {
        "encoder": encoder,
        "model": model,
        "target_center": target_center,
        "target_scale": target_scale,
        "workload_mapping": workload_mapping,
        "validation_rankings": rankings,
    }


def _decision_metrics(
    expected_q: Mapping[str, Any],
    actions: Mapping[str, str],
    rankings: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    rows = _q_rows(expected_q)
    regrets = []
    exact = 0
    practical_1 = 0
    practical_3 = 0
    ranks = []
    worst = 0
    top2 = 0
    pairwise_correct = 0
    pairwise_total = 0
    spearman = []
    kendall = []
    for context_id, action_id in actions.items():
        q = _q_map(rows[context_id])
        ordered = sorted(q, key=lambda item: (q[item], item))
        best = q[ordered[0]]
        selected = q[action_id]
        regrets.append(selected - best)
        exact += action_id == ordered[0]
        practical_1 += selected <= 1.01 * best + _TOLERANCE
        practical_3 += selected <= 1.03 * best + _TOLERANCE
        rank = ordered.index(action_id) + 1
        ranks.append(rank)
        worst += rank == len(ordered)
        if rankings is not None:
            predicted = list(rankings[context_id])
            top2 += ordered[0] in predicted[:2]
            true_rank = {
                candidate: index for index, candidate in enumerate(ordered)
            }
            predicted_rank = {
                candidate: index
                for index, candidate in enumerate(predicted)
            }
            squared = sum(
                (true_rank[candidate] - predicted_rank[candidate]) ** 2
                for candidate in ordered
            )
            count = len(ordered)
            spearman.append(
                1.0 - 6.0 * squared / (count * (count * count - 1))
            )
            concordant = 0
            discordant = 0
            for left_index, left in enumerate(ordered):
                for right in ordered[left_index + 1 :]:
                    pairwise_total += 1
                    if predicted_rank[left] < predicted_rank[right]:
                        pairwise_correct += 1
                        concordant += 1
                    else:
                        discordant += 1
            kendall.append(
                (concordant - discordant)
                / max(1, concordant + discordant)
            )
    result = {
        "root_count": len(actions),
        "mean_expected_q_regret": mean(regrets),
        "median_expected_q_regret": median(regrets),
        "p90_expected_q_regret": float(np.quantile(regrets, 0.90)),
        "p95_expected_q_regret": float(np.quantile(regrets, 0.95)),
        "maximum_expected_q_regret": max(regrets),
        "exact_top1_rate": exact / len(actions),
        "practical_optimal_rate_1pct": practical_1 / len(actions),
        "practical_optimal_rate_3pct": practical_3 / len(actions),
        "mean_solver_rank": mean(ranks),
        "worst_solver_selection_rate": worst / len(actions),
    }
    result.update(
        {
            "top2_accuracy": (
                top2 / len(actions) if rankings is not None else None
            ),
            "pairwise_accuracy": (
                pairwise_correct / pairwise_total
                if rankings is not None and pairwise_total
                else None
            ),
            "mean_spearman_rank_correlation": (
                mean(spearman) if spearman else None
            ),
            "mean_kendall_rank_correlation": (
                mean(kendall) if kendall else None
            ),
        }
    )
    return result


def _configs() -> dict[str, list[dict[str, Any]]]:
    models = protocol_payload()["models"]
    return {
        "ridge": [
            {"alpha": item} for item in models["ridge_alpha_grid"]
        ],
        "gbdt": [
            {
                "max_depth": depth,
                "estimators": estimators,
                "learning_rate": rate,
                "min_leaf": leaf,
            }
            for depth, estimators, rate, leaf in itertools.product(
                models["gbdt_grid"]["max_depth"],
                models["gbdt_grid"]["estimators"],
                models["gbdt_grid"]["learning_rate"],
                models["gbdt_grid"]["min_leaf"],
            )
        ],
        "pairwise": [
            {"l2": item} for item in models["pairwise_l2_grid"]
        ],
        "mlp": [
            {
                "hidden_width": width,
                "learning_rate": rate,
                "hidden_layers": layers,
                "epochs": epochs,
                "l2": l2,
            }
            for width, rate, layers, epochs, l2 in itertools.product(
                models["mlp_grid"]["hidden_width"],
                models["mlp_grid"]["learning_rate"],
                models["mlp_grid"]["hidden_layers"],
                models["mlp_grid"]["epochs"],
                models["mlp_grid"]["l2"],
            )
        ],
    }


def _tune_model(
    *,
    kind: str,
    feature_set: str,
    expected_q: Mapping[str, Any],
    root_by_id: Mapping[str, Mapping[str, Any]],
    action_ids: Sequence[str],
    configs: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    candidates = list(configs or _configs()[kind])
    reports = []
    actions_by_config = []
    for config_index, config in enumerate(candidates):
        actions = {}
        rankings = {}
        for fold in range(5):
            predictions, artifact = _fit_fold_model(
                kind=kind,
                config=config,
                feature_set=feature_set,
                fold=fold,
                expected_q=expected_q,
                root_by_id=root_by_id,
                action_ids=action_ids,
            )
            actions.update(predictions)
            rankings.update(artifact["validation_rankings"])
        metrics = _decision_metrics(expected_q, actions, rankings)
        reports.append(
            {
                "config_index": config_index,
                "config": dict(config),
                "metrics": metrics,
            }
        )
        actions_by_config.append(actions)
        print(
            "[phase76b model CV] "
            f"{kind}/{feature_set} {config_index + 1}/"
            f"{len(candidates)} regret="
            f"{metrics['mean_expected_q_regret']:.4f}",
            flush=True,
        )
    selected = min(
        reports,
        key=lambda item: (
            item["metrics"]["mean_expected_q_regret"],
            item["metrics"]["p95_expected_q_regret"],
            item["config_index"],
        ),
    )
    return {
        "kind": kind,
        "feature_set": feature_set,
        "selection_metric": "mean_expected_q_regret",
        "selected_config_index": selected["config_index"],
        "selected_config": selected["config"],
        "selected_metrics": selected["metrics"],
        "config_reports": reports,
    }, actions_by_config[selected["config_index"]]


def _baseline_oof(
    expected_q: Mapping[str, Any],
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    rows = _q_rows(expected_q)
    policies = {
        "global_best": {},
        "context_best": {},
        "workload_topology_lookup": {},
    }
    context_best_by_context = {}
    for fold in range(5):
        train_ids, validation_ids = _fold_ids(expected_q, fold)
        mappings = {
            "global_best": _fit_lookup(
                expected_q,
                train_ids,
                level="global",
            ),
            "context_best": _fit_lookup(
                expected_q,
                train_ids,
                level="workload",
            ),
            "workload_topology_lookup": _fit_lookup(
                expected_q,
                train_ids,
                level="cell",
            ),
        }
        levels = {
            "global_best": "global",
            "context_best": "workload",
            "workload_topology_lookup": "cell",
        }
        for context_id in validation_ids:
            for policy_id, mapping in mappings.items():
                policies[policy_id][context_id] = _lookup_action(
                    mapping,
                    rows[context_id],
                    level=levels[policy_id],
                )
            context_best_by_context[context_id] = policies[
                "context_best"
            ][context_id]
    return policies, context_best_by_context


def _evaluate_policies(
    *,
    expected_q: Mapping[str, Any],
    evaluation: Sequence[Mapping[str, Any]],
    policies: Mapping[str, Mapping[str, str]],
    context_best_by_context: Mapping[str, str],
) -> dict[str, Any]:
    return {
        policy_id: evaluate_policy_actions(
            label=policy_id,
            expected_q=expected_q,
            evaluation=evaluation,
            policy_actions=actions,
            context_best_actions=context_best_by_context,
        )
        for policy_id, actions in policies.items()
    }


def _eligible(result: Mapping[str, Any]) -> bool:
    capture = result["headroom_capture"]
    return all(
        (
            result["relative_gain"]["mean"] > 0.0,
            result["completion_regression_count"] == 0,
            capture is not None and capture >= 0.50,
            result["relative_gain"]["bootstrap_95_ci"][0] >= -0.01,
        )
    )


def _fit_final_model(
    *,
    kind: str,
    config: Mapping[str, Any],
    feature_set: str,
    expected_q: Mapping[str, Any],
    root_by_id: Mapping[str, Mapping[str, Any]],
    action_ids: Sequence[str],
) -> dict[str, Any]:
    all_ids = {row["context_id"] for row in expected_q["rows"]}
    workload_mapping = _fit_lookup(
        expected_q,
        all_ids,
        level="workload",
    )
    encoder = fit_encoder(
        root_by_id,
        sorted(all_ids),
        action_ids=action_ids,
        feature_set=feature_set,
    )
    x, y, pairs = _training_matrix(
        expected_q=expected_q,
        root_by_id=root_by_id,
        context_ids=all_ids,
        encoder=encoder,
        workload_mapping=workload_mapping,
        action_ids=action_ids,
    )
    target_center = float(y.mean())
    target_scale = max(float(y.std()), 1e-9)
    seed = int(
        canonical_hash(
            {
                "phase": "phase76b-final",
                "kind": kind,
                "config": dict(config),
                "feature_set": feature_set,
            }
        )[:16],
        16,
    ) % (2**31 - 1)
    model = fit_model(
        kind=kind,
        x=x,
        y=(y - target_center) / target_scale,
        config=config,
        pair_differences=pairs,
        seed=seed,
    )
    return {
        "kind": kind,
        "config": dict(config),
        "feature_set": feature_set,
        "encoder": encoder,
        "model": model,
        "model_semantic_hash": model_semantic_hash(model),
        "target_center": target_center,
        "target_scale": target_scale,
    }


def predict_frozen_selector(
    selector: Mapping[str, Any],
    root_row: Mapping[str, Any],
) -> str:
    policy = selector["selected_policy_id"]
    if policy == "workload_topology_lookup":
        key = (
            f"{root_row['workload_family']}|"
            f"{root_row['topology_family']}"
        )
        return selector["frozen_policy"]["mapping"][key]
    artifact = selector["frozen_policy"]
    action_ids = artifact["encoder"]["action_ids"]
    matrix = np.vstack(
        [
            encode(
                artifact["encoder"],
                root_row,
                action_id=action_id,
            )
            for action_id in action_ids
        ]
    )
    scores = predict_model(artifact["model"], matrix)
    return min(
        zip(action_ids, scores),
        key=lambda item: (float(item[1]), item[0]),
    )[0]


def run_model_development(
    output: Path = PHASE76B_DEFAULT_OUTPUT,
) -> dict[str, Any]:
    output = Path(output)
    diagnostics = _load_json(
        output / "phase76b_development_diagnostics.json"
    )
    if not diagnostics["stable_headroom_replicated"]:
        raise RuntimeError(
            "Phase 7.6B stable headroom did not replicate; stop models"
        )
    expected_q = _load_json(output / "phase76b_expected_q_table.json")
    _development, evaluation = load_population_outcomes(
        output,
        population_split="development",
    )
    root_by_id = _root_manifest(output)
    action_ids = sorted(
        item["action_id"] for item in expected_q["rows"][0]["actions"]
    )
    baselines, context_best_by_context = _baseline_oof(expected_q)
    baseline_metrics = {
        policy_id: _decision_metrics(expected_q, actions)
        for policy_id, actions in baselines.items()
    }
    baseline_evaluation = _evaluate_policies(
        expected_q=expected_q,
        evaluation=evaluation,
        policies=baselines,
        context_best_by_context=context_best_by_context,
    )

    cv_reports = {}
    model_actions = {}
    for kind in ("ridge", "gbdt", "pairwise", "mlp"):
        report, actions = _tune_model(
            kind=kind,
            feature_set="F4",
            expected_q=expected_q,
            root_by_id=root_by_id,
            action_ids=action_ids,
        )
        cv_reports[kind] = report
        model_actions[kind] = actions
    model_evaluation = _evaluate_policies(
        expected_q=expected_q,
        evaluation=evaluation,
        policies=model_actions,
        context_best_by_context=context_best_by_context,
    )

    selected_gbdt_config = cv_reports["gbdt"]["selected_config"]
    ablation_actions = {}
    ablation_cv = {}
    for feature_set in PHASE76B_FEATURE_SETS:
        report, actions = _tune_model(
            kind="gbdt",
            feature_set=feature_set,
            expected_q=expected_q,
            root_by_id=root_by_id,
            action_ids=action_ids,
            configs=[selected_gbdt_config],
        )
        ablation_cv[feature_set] = report["selected_metrics"]
        ablation_actions[feature_set] = actions
    ablation_evaluation = _evaluate_policies(
        expected_q=expected_q,
        evaluation=evaluation,
        policies={
            f"gbdt_{feature_set}": actions
            for feature_set, actions in ablation_actions.items()
        },
        context_best_by_context=context_best_by_context,
    )

    all_results = {
        **baseline_evaluation,
        **model_evaluation,
    }
    lookup = all_results["workload_topology_lookup"]
    gbdt = all_results["gbdt"]
    lookup_gbdt_simple = (
        lookup["headroom_capture"] is not None
        and gbdt["headroom_capture"] is not None
        and abs(
            lookup["headroom_capture"] - gbdt["headroom_capture"]
        )
        < 0.10
        and abs(
            lookup["relative_gain"]["mean"]
            - gbdt["relative_gain"]["mean"]
        )
        < 0.005
    )
    eligible = [
        policy_id
        for policy_id in (
            "workload_topology_lookup",
            "ridge",
            "gbdt",
            "pairwise",
            "mlp",
        )
        if _eligible(all_results[policy_id])
    ]
    if (
        lookup_gbdt_simple
        and "workload_topology_lookup" in eligible
        and "gbdt" in eligible
    ):
        selected_policy = "workload_topology_lookup"
        selection_reason = "simplicity_gate"
    else:
        candidate_pool = eligible or [
            "workload_topology_lookup",
            "ridge",
            "gbdt",
            "pairwise",
            "mlp",
        ]
        selected_policy = min(
            candidate_pool,
            key=lambda policy_id: (
                -all_results[policy_id]["relative_gain"]["mean"],
                all_results[policy_id]["decision_regret"]["mean"],
                _MODEL_COMPLEXITY[policy_id],
            ),
        )
        selection_reason = (
            "best_eligible_development_policy"
            if eligible
            else "best_available_no_policy_passed"
        )

    all_ids = {row["context_id"] for row in expected_q["rows"]}
    if selected_policy == "workload_topology_lookup":
        frozen_policy = {
            "kind": "lookup",
            "level": "workload_topology",
            "mapping": _fit_lookup(
                expected_q,
                all_ids,
                level="cell",
            ),
        }
    else:
        frozen_policy = _fit_final_model(
            kind=selected_policy,
            config=cv_reports[selected_policy]["selected_config"],
            feature_set="F4",
            expected_q=expected_q,
            root_by_id=root_by_id,
            action_ids=action_ids,
        )

    final_context_best = _fit_lookup(
        expected_q,
        all_ids,
        level="workload",
    )
    final_global = _fit_lookup(
        expected_q,
        all_ids,
        level="global",
    )
    final_lookup = _fit_lookup(
        expected_q,
        all_ids,
        level="cell",
    )
    selected_result = all_results[selected_policy]
    selector = _hashed(
        {
            "schema_version": "skycausal.phase76b-frozen-selector.v1",
            "protocol_fingerprint": protocol_payload()[
                "protocol_fingerprint"
            ],
            "selected_policy_id": selected_policy,
            "selection_reason": selection_reason,
            "development_success_gate_passed": _eligible(
                selected_result
            ),
            "selected_development_result": {
                "relative_gain": selected_result["relative_gain"],
                "decision_regret": selected_result["decision_regret"],
                "headroom_capture": selected_result[
                    "headroom_capture"
                ],
                "completion_regression_count": selected_result[
                    "completion_regression_count"
                ],
            },
            "context_best_mapping": final_context_best,
            "global_best_mapping": final_global,
            "workload_topology_mapping": final_lookup,
            "frozen_policy": frozen_policy,
            "confirmation_outcomes_authorized": True,
            "model_changes_after_commit_forbidden": True,
        }
    )

    fine_grained_signal = any(
        (
            model_evaluation[kind]["relative_gain"]["mean"]
            > lookup["relative_gain"]["mean"]
            and model_evaluation[kind]["decision_regret"]["mean"]
            < lookup["decision_regret"]["mean"]
            and model_evaluation[kind]["headroom_capture"] is not None
            and model_evaluation[kind]["headroom_capture"]
            >= (lookup["headroom_capture"] or 0.0) + 0.10
        )
        for kind in ("gbdt", "mlp")
    )
    baseline_report = _hashed(
        {
            "schema_version": "skycausal.phase76b-baseline-results.v1",
            "decision_metrics": baseline_metrics,
            "evaluation_results": baseline_evaluation,
        }
    )
    cv_report = _hashed(
        {
            "schema_version": "skycausal.phase76b-cv-results.v1",
            "fold_contract": "context_slot 0..4",
            "evaluation_futures_used_for_tuning": False,
            "models": cv_reports,
        }
    )
    model_report = _hashed(
        {
            "schema_version": "skycausal.phase76b-model-results.v1",
            "evaluation_results": model_evaluation,
            "eligible_policy_ids": eligible,
            "selected_policy_id": selected_policy,
            "selection_reason": selection_reason,
            "simplicity_gate_triggered": (
                selection_reason == "simplicity_gate"
            ),
            "fine_grained_context_signal": (
                "GO" if fine_grained_signal else "WEAK"
            ),
        }
    )
    ablation_report = _hashed(
        {
            "schema_version": "skycausal.phase76b-feature-ablation.v1",
            "model": "gbdt",
            "fixed_config": selected_gbdt_config,
            "cv_expected_q_metrics": ablation_cv,
            "evaluation_results": ablation_evaluation,
        }
    )
    decision_regret = _hashed(
        {
            "schema_version": "skycausal.phase76b-decision-regret.v1",
            "policies": {
                policy_id: result["decision_regret"]
                for policy_id, result in all_results.items()
            },
        }
    )
    capture_report = _hashed(
        {
            "schema_version": "skycausal.phase76b-headroom-capture.v1",
            "policies": {
                policy_id: result["headroom_capture"]
                for policy_id, result in all_results.items()
            },
        }
    )
    atomic_json(output / "phase76b_baseline_results.json", baseline_report)
    atomic_json(output / "phase76b_cv_results.json", cv_report)
    atomic_json(output / "phase76b_model_results.json", model_report)
    atomic_json(
        output / "phase76b_feature_ablation.json",
        ablation_report,
    )
    atomic_json(
        output / "phase76b_decision_regret.json",
        decision_regret,
    )
    atomic_json(
        output / "phase76b_headroom_capture.json",
        capture_report,
    )
    atomic_json(output / "phase76b_frozen_selector.json", selector)
    return {
        "selected_policy_id": selected_policy,
        "selection_reason": selection_reason,
        "development_success_gate_passed": selector[
            "development_success_gate_passed"
        ],
        "fine_grained_context_signal": model_report[
            "fine_grained_context_signal"
        ],
        "confirmation_outcomes_authorized": True,
        "selector_semantic_hash": selector["semantic_hash"],
    }
