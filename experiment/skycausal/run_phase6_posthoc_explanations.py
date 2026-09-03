"""Generate selected Phase 6 explanations without affecting online control."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from experiment.skycausal.explanation import (
    CounterfactualAlternativeGenerator,
    CounterfactualExplainer,
    PairedBranchExecutor,
)
from experiment.skycausal.phase6.benchmark.protocol import (
    formal_episodes,
    materialize_episode,
    optimization_recipes,
)
from experiment.skycausal.phase6.runners.run_phase6_formal import (
    _episode_online_recipe,
    _initial_recipe,
    _service_health,
)
from experiment.skycausal.run_phase6_oracle_subset import (
    DEFAULT_RESULTS,
    REPO_ROOT,
    _atomic_json,
    _first_action_costs,
    _load,
    _restore_state_artifact,
    _sha256,
    _validate_protocol,
)
from experiment.skycausal.sequential.dynamic_fjsp import (
    phase4_online_fjsp_gate,
)
from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
)
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import (
    SolverRecipe,
    canonical_hash,
)


PRACTICAL_POLICIES = (
    "periodic10_mcts_b8",
    "periodic20_mcts_b8",
    "periodic30_mcts_b8",
    "periodic40_mcts_b8",
    "rule_trigger_mcts_b8",
)


def _action(payload):
    target = payload["target_recipe"]
    action_type = payload["action_type"]
    if action_type == "KEEP":
        return OrchestrationAction.keep()
    recipe = SolverRecipe.from_dict(target)
    if action_type == "SWITCH":
        return OrchestrationAction.switch(recipe)
    return OrchestrationAction.initialize(recipe)


def _state(path):
    return _restore_state_artifact(path)


def _components(env, catalog, online_recipe, terminal_max_steps):
    gates = {"fjsp.online_fjsp": phase4_online_fjsp_gate()}
    generator = CounterfactualAlternativeGenerator(
        env_template=env,
        catalog=catalog,
        external_gates=gates,
    )
    executor = PairedBranchExecutor(
        env_template=env,
        catalog=catalog,
        mechanism_interval_steps=10,
        terminal_max_steps=terminal_max_steps,
    )
    return generator, CounterfactualExplainer(executor=executor)


def _source(path):
    return {
        "path": str(path),
        "sha256": _sha256(path),
    }


def _sources(paths):
    return [_source(path) for path in paths]


def _semantic(value):
    if isinstance(value, dict):
        return {
            key: _semantic(item)
            for key, item in value.items()
            if (
                key not in {"runtime_ms", "service_health"}
                and not str(key).endswith("_runtime_ms")
            )
        }
    if isinstance(value, list):
        return [_semantic(item) for item in value]
    return value


def _switch_candidate(results):
    candidates = []
    for episode_path in sorted(
        (results / "episodes").glob("*/*/episode.json")
    ):
        episode = _load(episode_path)
        result = episode["result"]
        policy_id = result["policy"]["policy_id"]
        if (
            result["failure_class"] != "no_failure"
            or policy_id not in PRACTICAL_POLICIES
        ):
            continue
        run_dir = episode_path.parent
        for reference in episode["search_calls"]:
            call_path = run_dir / reference["path"]
            call = _load(call_path)
            selected = call["result"]["selected_action"]
            if selected["action_type"] != "SWITCH":
                continue
            _tree, costs, _minimum, _optimal = _first_action_costs(
                call["tree"]
            )
            selected_id = selected["action_id"]
            if "KEEP" not in costs or selected_id not in costs:
                continue
            gain = float(costs["KEEP"]) - float(costs[selected_id])
            candidates.append(
                (
                    gain > 0,
                    gain,
                    result["episode_id"],
                    policy_id,
                    int(call["step"]),
                    call_path,
                    call,
                )
            )
    if not candidates:
        return None
    candidates.sort(
        key=lambda row: (
            not row[0],
            -row[1],
            row[2],
            row[3],
            row[4],
        )
    )
    return candidates[0]


def _episode_context(
    spec,
    *,
    catalog,
    recipes,
    service_url,
    expected_identity,
):
    online_recipe = _episode_online_recipe(
        spec,
        service_url=service_url,
    )
    local_recipe = next(
        recipe
        for recipe in recipes
        if recipe.recipe_id == "recipe.greedy_nearest_liveness"
    )
    initial_recipe = _initial_recipe(
        spec,
        local_recipe=local_recipe,
        online_recipe=online_recipe,
    )
    env, tape, _root, identity = materialize_episode(
        spec,
        catalog=catalog,
        active_recipe=initial_recipe,
    )
    if identity != expected_identity:
        raise ValueError(f"episode identity drift: {spec.episode_id}")
    generator, explainer = _components(
        env,
        catalog,
        online_recipe,
        spec.workload.terminal_max_steps,
    )
    return tape, generator, explainer


def _write_explanation(
    results,
    *,
    fingerprint,
    case_name,
    metadata,
    result,
    source_paths,
    source_before,
):
    before = source_before
    payload = {
        "schema_version": "skycausal.phase6-posthoc-explanation-case.v1",
        "experiment_fingerprint": fingerprint,
        "case_name": case_name,
        "metadata": metadata,
        "source_artifacts": before,
        "result": result.to_dict(),
        "deterministic_hash": result.digest,
    }
    path = results / "posthoc_explanations" / f"{case_name}.json"
    _atomic_json(path, payload)
    after = _sources(source_paths)
    if before != after:
        raise RuntimeError(
            f"post-hoc explanation changed online artifacts: {case_name}"
        )
    return {
        "case_name": case_name,
        "artifact": str(path.relative_to(results)),
        "artifact_sha256": _sha256(path),
        "explanation_id": result.explanation_id,
        "explanation_type": result.explanation_type,
        "actual_outcome": result.actual_outcome,
        "best_alternative_id": result.best_alternative_id,
        "actual_advantage": result.actual_advantage,
        "decision_regret": result.decision_regret,
        "first_divergence_step": result.first_divergence_step,
        "root_unchanged": result.provenance["root_unchanged"],
        "same_exogenous_tape": result.provenance[
            "same_exogenous_tape"
        ],
        "rollout_count": result.provenance["rollout_count"],
        "simulated_physical_steps": result.provenance[
            "simulated_physical_steps"
        ],
        "runtime_ms": result.provenance["explanation_runtime_ms"],
        **metadata,
    }


def run(args):
    results = args.results.resolve()
    protocol, fingerprint = _validate_protocol(results)
    service_health = _service_health(args.service_url)
    catalog = SolverCatalog.from_runtime_factories()
    recipes = optimization_recipes()
    specs = {
        spec.episode_id: spec
        for spec in formal_episodes(REPO_ROOT)
    }
    identities = {
        row["episode_id"]: row
        for row in protocol["episode_identities"]
    }
    cases = []

    switch = _switch_candidate(results)
    if switch is not None:
        (
            positive_tree_gain,
            tree_gain,
            episode_id,
            policy_id,
            step,
            call_path,
            call,
        ) = switch
        spec = specs[episode_id]
        tape, generator, explainer = _episode_context(
            spec,
            catalog=catalog,
            recipes=recipes,
            service_url=args.service_url,
            expected_identity=identities[episode_id],
        )
        root_path = call_path.parents[1] / call["root_snapshot_path"]
        node = _state(root_path)
        actual = _action(call["result"]["selected_action"])
        alternatives = generator.solver_alternatives(
            node,
            recipes,
            actual_action=actual,
            terminal_max_steps=spec.workload.terminal_max_steps,
        )
        source_paths = (call_path, root_path)
        source_before = _sources(source_paths)
        explanation = explainer.explain_solver(
            context_id=f"phase6-switch:{episode_id}:{step}",
            node_state=node,
            exogenous_tape=tape,
            actual_action=actual,
            alternatives=alternatives[:3],
            max_steps=spec.workload.terminal_max_steps,
        )
        cases.append(
            _write_explanation(
                results,
                fingerprint=fingerprint,
                case_name="beneficial_switch",
                metadata={
                    "episode_id": episode_id,
                    "policy_id": policy_id,
                    "physical_step": step,
                    "online_selected_action_id": actual.action_id,
                    "tree_gain_over_keep": tree_gain,
                    "positive_tree_gain": positive_tree_gain,
                    "included_in_online_compute": False,
                },
                result=explanation,
                source_paths=source_paths,
                source_before=source_before,
            )
        )

    analysis_path = results / "phase6_analysis.json"
    analysis = _load(analysis_path) if analysis_path.exists() else None
    shadow_path = results / "phase6_shadow_oracle.json"
    shadow = _load(shadow_path) if shadow_path.exists() else None
    missed = (
        analysis["case_studies"]["rule_trigger_miss"]
        if analysis is not None
        else None
    )
    if missed is not None:
        episode_id = missed["episode_id"]
        step = int(missed["physical_step"])
        spec = specs[episode_id]
        tape, generator, explainer = _episode_context(
            spec,
            catalog=catalog,
            recipes=recipes,
            service_url=args.service_url,
            expected_identity=identities[episode_id],
        )
        run_dir = (
            results
            / "episodes"
            / episode_id
            / "rule_trigger_mcts_b8"
        )
        decision_path = run_dir / "decision_log.json"
        decision = next(
            row
            for row in _load(decision_path)["rows"]
            if int(row["physical_step"]) == step
        )
        root_path = run_dir / decision["root_snapshot_path"]
        node = _state(root_path)
        actual = OrchestrationAction.keep()
        alternatives = generator.solver_alternatives(
            node,
            recipes,
            actual_action=actual,
            terminal_max_steps=spec.workload.terminal_max_steps,
        )
        source_paths = (decision_path, root_path)
        source_before = _sources(source_paths)
        explanation = explainer.explain_solver(
            context_id=f"phase6-trigger-miss:{episode_id}:{step}",
            node_state=node,
            exogenous_tape=tape,
            actual_action=actual,
            alternatives=alternatives[:3],
            max_steps=spec.workload.terminal_max_steps,
        )
        cases.append(
            _write_explanation(
                results,
                fingerprint=fingerprint,
                case_name="rule_trigger_missed_keep",
                metadata={
                    "episode_id": episode_id,
                    "policy_id": "rule_trigger_mcts_b8",
                    "physical_step": step,
                    "online_selected_action_id": "KEEP",
                    "shadow_source": missed["source"],
                    "oracle_optimal_first_action_ids": missed.get(
                        "oracle_optimal_first_action_ids"
                    ),
                    "included_in_online_compute": False,
                },
                result=explanation,
                source_paths=source_paths,
                source_before=source_before,
            )
        )

    if shadow is not None:
        zero_gain = [
            row
            for row in shadow["rows"]
            if not row["missed_search_opportunity"]
        ]
        zero_gain.sort(
            key=lambda row: (
                row["episode_id"],
                int(row["physical_step"]),
            )
        )
        if zero_gain:
            kept = zero_gain[0]
            episode_id = kept["episode_id"]
            step = int(kept["physical_step"])
            spec = specs[episode_id]
            tape, generator, explainer = _episode_context(
                spec,
                catalog=catalog,
                recipes=recipes,
                service_url=args.service_url,
                expected_identity=identities[episode_id],
            )
            run_dir = (
                results
                / "episodes"
                / episode_id
                / "rule_trigger_mcts_b8"
            )
            decision_path = run_dir / "decision_log.json"
            decision = next(
                row
                for row in _load(decision_path)["rows"]
                if int(row["physical_step"]) == step
            )
            root_path = run_dir / decision["root_snapshot_path"]
            node = _state(root_path)
            actual = OrchestrationAction.keep()
            alternatives = generator.solver_alternatives(
                node,
                recipes,
                actual_action=actual,
                terminal_max_steps=spec.workload.terminal_max_steps,
            )
            source_paths = (decision_path, root_path)
            source_before = _sources(source_paths)
            explanation = explainer.explain_solver(
                context_id=f"phase6-no-gain-keep:{episode_id}:{step}",
                node_state=node,
                exogenous_tape=tape,
                actual_action=actual,
                alternatives=alternatives[:3],
                max_steps=spec.workload.terminal_max_steps,
            )
            cases.append(
                _write_explanation(
                    results,
                    fingerprint=fingerprint,
                    case_name="no_gain_keep",
                    metadata={
                        "episode_id": episode_id,
                        "policy_id": "rule_trigger_mcts_b8",
                        "physical_step": step,
                        "online_selected_action_id": "KEEP",
                        "shadow_oracle_gain_over_keep": kept[
                            "posthoc_oracle_gain_over_keep"
                        ],
                        "included_in_online_compute": False,
                    },
                    result=explanation,
                    source_paths=source_paths,
                    source_before=source_before,
                )
            )

    if analysis is not None:
        congestion = analysis["case_studies"][
            "non_failure_congestion"
        ]
        if congestion is not None:
            episode_id = congestion["episode_id"]
            policy_id = congestion["policy_id"]
            spec = specs[episode_id]
            tape, generator, explainer = _episode_context(
                spec,
                catalog=catalog,
                recipes=recipes,
                service_url=args.service_url,
                expected_identity=identities[episode_id],
            )
            run_dir = results / "episodes" / episode_id / policy_id
            decision_path = run_dir / "decision_log.json"
            decision_rows = _load(decision_path)["rows"]
            for decision in decision_rows:
                root_path = run_dir / decision["root_snapshot_path"]
                node = _state(root_path)
                alternatives = generator.route_alternatives(node)
                if not alternatives:
                    continue
                source_paths = (decision_path, root_path)
                source_before = _sources(source_paths)
                explanation = None
                rejected = []
                selected_alternative = None
                for alternative in alternatives:
                    try:
                        explanation = explainer.explain_routing(
                            context_id=(
                                f"phase6-congestion-route:{episode_id}:"
                                f"{decision['physical_step']}"
                            ),
                            node_state=node,
                            exogenous_tape=tape,
                            alternatives=(alternative,),
                            max_steps=(
                                spec.workload.terminal_max_steps
                            ),
                        )
                    except ValueError as exc:
                        if (
                            str(exc)
                            != "AGV deviated from explicit route "
                            "intervention"
                        ):
                            raise
                        rejected.append(alternative.intervention_id)
                        continue
                    selected_alternative = alternative
                    break
                if explanation is None:
                    continue
                assert selected_alternative is not None
                cases.append(
                    _write_explanation(
                        results,
                        fingerprint=fingerprint,
                        case_name="congestion_route",
                        metadata={
                            "episode_id": episode_id,
                            "policy_id": policy_id,
                            "physical_step": int(
                                decision["physical_step"]
                            ),
                            "route_candidate_count": len(alternatives),
                            "route_rejected_count": len(rejected),
                            "selected_route_intervention_id": (
                                selected_alternative.intervention_id
                            ),
                            "included_in_online_compute": False,
                        },
                        result=explanation,
                        source_paths=source_paths,
                        source_before=source_before,
                    )
                )
                break

    report = {
        "schema_version": "skycausal.phase6-posthoc-explanations.v1",
        "experiment_fingerprint": fingerprint,
        "service_health": service_health,
        "case_count": len(cases),
        "cases": cases,
        "compute": {
            "rollout_count": sum(
                int(case["rollout_count"]) for case in cases
            ),
            "simulated_physical_steps": sum(
                int(case["simulated_physical_steps"])
                for case in cases
            ),
            "runtime_ms": sum(
                float(case["runtime_ms"]) for case in cases
            ),
            "included_in_online_compute": False,
        },
        "all_roots_unchanged": all(
            case["root_unchanged"] for case in cases
        ),
        "same_tape_all_cases": all(
            case["same_exogenous_tape"] for case in cases
        ),
    }
    report["semantic_hash"] = canonical_hash(_semantic(report))
    _atomic_json(results / "phase6_posthoc_explanation.json", report)
    return report


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument(
        "--service-url",
        default="http://127.0.0.1:18120",
    )
    return parser.parse_args()


if __name__ == "__main__":
    value = run(parse_args())
    print(
        json.dumps(
            {
                "experiment_fingerprint": value[
                    "experiment_fingerprint"
                ],
                "case_count": value["case_count"],
                "compute": value["compute"],
                "all_roots_unchanged": value["all_roots_unchanged"],
                "same_tape_all_cases": value["same_tape_all_cases"],
                "cases": value["cases"],
            },
            indent=2,
            sort_keys=True,
        )
    )
