"""Bounded Phase 7.5 pilot execution and artifact aggregation."""

from __future__ import annotations

from collections import defaultdict
from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import pickle
import random
from statistics import mean, median
from typing import Any, Iterable, Mapping, Sequence

from experiment.skycausal.budgeted_search.budget import SearchBudget
from experiment.skycausal.counterfactual_evaluation import RolloutConfig
from experiment.skycausal.phase6.search.live_budgeted_backend import (
    LiveExactSearch,
)
from experiment.skycausal.phase7.integrity import (
    atomic_json,
    semantic_value,
)
from experiment.skycausal.phase7.protocol import (
    development_baseline_selection,
    initial_recipe_id,
    materialize_episode,
    optimization_recipes,
    phase7_episode_specs,
)
from experiment.skycausal.phase7.search import LiveDepth1Search
from experiment.skycausal.phase75.controller import (
    Phase75OnlineOrchestrationController,
)
from experiment.skycausal.phase75.protocol import (
    PHASE7_RESULT_ROOT,
    PHASE75_DEFAULT_OUTPUT,
    PHASE75_PILOT_ARTIFACT_BYTES,
    PHASE75_PILOT_HASH_SEED,
    PHASE75_PILOT_SIMULATED_STEPS,
    PHASE75_REPLAY_CONTROL_PAIRS,
    PHASE75_REPLAY_DEPTH2_ROOTS,
    PHASE75_REPLAY_HASH_SEED,
    PHASE75_REPLAY_OPPORTUNITY_ROOTS,
    PHASE75_SEARCH_HORIZON_STEPS,
    PHASE75_TERMINAL_MAX_STEPS,
    Phase75PolicyConfig,
    phase75_pilot_episode_ids,
    phase75_pilot_policies,
    protocol_payload,
)
from experiment.skycausal.run_phase7_paper_grade import (
    _episode_semantic_payload,
    _load_episode,
    _write_episode,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import canonical_hash


ROOT_MANIFEST_NAME = "phase75_root_manifest.json"
OPPORTUNITY_DIR = Path("outcomes/opportunity")
DEPTH2_DIR = Path("outcomes/depth2")
REPLAY_DIR = Path("replay_seed29")
STAGE_STATUS_DIR = Path("stage_status")

DEPTH1_ROOT_MAX_SIMULATED_STEPS = 4 * (
    PHASE75_SEARCH_HORIZON_STEPS + PHASE75_TERMINAL_MAX_STEPS
)
DEPTH2_ROOT_MAX_SIMULATED_STEPS = (
    4 * PHASE75_SEARCH_HORIZON_STEPS
    + 16 * (
        PHASE75_SEARCH_HORIZON_STEPS
        + PHASE75_TERMINAL_MAX_STEPS
    )
)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _artifact_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(
        item.stat().st_size
        for item in path.rglob("*")
        if item.is_file()
    )


def _unit_id(row: Mapping[str, Any]) -> str:
    return canonical_hash(
        {
            "episode_id": row["episode_id"],
            "physical_step": int(row["physical_step"]),
            "root_path": row["root_path"],
            "root_file_sha256": row["root_file_sha256"],
        }
    )[:24]


def _semantic_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    return semantic_value(
        {
            key: deepcopy(value)
            for key, value in payload.items()
            if key not in {"semantic_hash", "run_hash_seed"}
        }
    )


def _write_hashed(path: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    value = deepcopy(dict(payload))
    value["run_hash_seed"] = os.environ.get("PYTHONHASHSEED")
    value["semantic_hash"] = canonical_hash(_semantic_payload(value))
    atomic_json(path, value)
    return value


def _load_hashed(path: Path) -> dict[str, Any]:
    value = _load_json(path)
    if canonical_hash(_semantic_payload(value)) != value["semantic_hash"]:
        raise ValueError(f"semantic hash mismatch: {path}")
    return value


def _manifest(output: Path) -> dict[str, Any]:
    value = _load_json(output / ROOT_MANIFEST_NAME)
    unhashed = {
        key: deepcopy(item)
        for key, item in value.items()
        if key != "manifest_hash"
    }
    if canonical_hash(unhashed) != value["manifest_hash"]:
        raise ValueError("Phase 7.5 root manifest hash mismatch")
    return value


def _episode_spec(episode_id: str):
    return next(
        item
        for item in phase7_episode_specs()
        if item.episode_id == episode_id
    )


def _root_context(
    row: Mapping[str, Any],
    *,
    phase7_root: Path = PHASE7_RESULT_ROOT,
):
    root_path = phase7_root / str(row["root_path"])
    if _sha256(root_path) != row["root_file_sha256"]:
        raise ValueError(f"root artifact SHA mismatch: {root_path}")
    root = SearchNodeState.from_artifact(
        pickle.loads(root_path.read_bytes())
    )
    if root.search_state_hash != row.get(
        "search_state_hash",
        root.search_state_hash,
    ):
        raise ValueError("root search-state hash mismatch")
    if root.physical_step != int(row["physical_step"]):
        raise ValueError("root physical step mismatch")
    if root.active_recipe is None or root.runtime_snapshot is None:
        raise ValueError("pilot root lacks warm runtime state")

    catalog = SolverCatalog.from_runtime_factories()
    recipes = optimization_recipes()
    recipe_by_id = {recipe.recipe_id: recipe for recipe in recipes}
    active_recipe = recipe_by_id[root.active_recipe.recipe_id]
    if active_recipe.recipe_hash != root.active_recipe.recipe_hash:
        raise ValueError("root recipe differs from frozen candidate recipe")
    spec = _episode_spec(str(row["episode_id"]))
    env, tape, _initial, identity = materialize_episode(
        spec,
        catalog=catalog,
        active_recipe=active_recipe,
    )
    if tape.digest != root.tape_hash:
        raise ValueError("reconstructed Tape differs from pilot root")
    if row.get("tape_hash") not in {None, tape.digest}:
        raise ValueError("manifest Tape differs from reconstructed Tape")
    if row.get("tape_offset") not in {None, root.tape_offset}:
        raise ValueError("manifest Tape offset differs from pilot root")
    controller = Phase75OnlineOrchestrationController(
        env_template=env,
        catalog=catalog,
        optimization_recipes=recipes,
        safety_recipes=recipes,
        monitor_window_steps=10,
        decision_interval_steps=10,
        search_horizon_steps=PHASE75_SEARCH_HORIZON_STEPS,
        terminal_max_steps=PHASE75_TERMINAL_MAX_STEPS,
    )
    return root, tape, controller, recipes, identity


def _opportunity_row(
    root_row: Mapping[str, Any],
    *,
    phase7_root: Path = PHASE7_RESULT_ROOT,
) -> dict[str, Any]:
    root, tape, controller, recipes, _identity = _root_context(
        root_row,
        phase7_root=phase7_root,
    )
    admitted = tuple(
        sorted(
            controller.admission_policy.actions(
                root,
                recipes,
                rollout_config=RolloutConfig.truncated(
                    PHASE75_SEARCH_HORIZON_STEPS
                ),
            ),
            key=lambda item: item.action_id,
        )
    )
    if len(admitted) != 4:
        raise ValueError(
            f"frozen opportunity root has {len(admitted)} actions, not 4"
        )
    seed = int(
        canonical_hash(
            {
                "phase": "phase75-opportunity",
                "root_state_hash": root.search_state_hash,
            }
        )[:16],
        16,
    )
    with redirect_stdout(io.StringIO()):
        outcome = LiveDepth1Search().search(
            root,
            transition_engine=controller.transition_engine,
            candidate_policy=controller.admission_policy,
            candidate_recipes=recipes,
            exogenous_tape=tape,
            budget=SearchBudget(max_rollouts=8),
            seed=seed,
            decision_interval_steps=PHASE75_SEARCH_HORIZON_STEPS,
            terminal_max_steps=PHASE75_TERMINAL_MAX_STEPS,
        )
    result = outcome.result
    if not result.diagnostics["exact_converged"]:
        raise RuntimeError("Depth-1 opportunity enumeration did not converge")
    if not result.diagnostics["root_unchanged"]:
        raise RuntimeError("Depth-1 opportunity branch mutated its root")
    evaluations = tuple(
        sorted(
            outcome.evaluations,
            key=lambda item: item.path_id,
        )
    )
    if tuple(item.first_action_id for item in evaluations) != tuple(
        item.action_id for item in admitted
    ):
        raise RuntimeError("Depth-1 deterministic action ordering drifted")
    keep = next(
        item for item in evaluations if item.first_action_id == "KEEP"
    )
    ranked = sorted(
        evaluations,
        key=lambda item: (
            item.evaluation_cost,
            item.switch_count,
            item.path_id,
        ),
    )
    best_cost = float(ranked[0].evaluation_cost)
    keep_cost = float(keep.evaluation_cost)
    optimum_ids = [
        item.first_action_id
        for item in ranked
        if math.isclose(
            float(item.evaluation_cost),
            best_cost,
            rel_tol=0.0,
            abs_tol=1e-9,
        )
    ]
    delta = keep_cost - best_cost
    return {
        "schema_version": "skycausal.phase75-opportunity-root.v1",
        "unit_id": _unit_id(root_row),
        "episode_id": root_row["episode_id"],
        "physical_step": int(root_row["physical_step"]),
        "root_path": root_row["root_path"],
        "root_file_sha256": root_row["root_file_sha256"],
        "root_state_hash": root.search_state_hash,
        "physical_snapshot_hash": root.env_snapshot_hash,
        "runtime_snapshot_hash": root.runtime_snapshot.digest,
        "active_recipe": root.active_recipe.recipe_id,
        "tape_hash": tape.digest,
        "tape_offset": root.tape_offset,
        "candidate_action_ids": [
            item.action_id for item in admitted
        ],
        "candidate_admission_hash": canonical_hash(
            [item.to_dict() for item in admitted]
        ),
        "evaluations": [
            item.deterministic_signature() for item in evaluations
        ],
        "q_by_action": {
            item.first_action_id: float(item.evaluation_cost)
            for item in evaluations
        },
        "keep_cost": keep_cost,
        "best_cost": best_cost,
        "delta": delta,
        "relative_delta": (
            delta / keep_cost if keep_cost > 0 else 0.0
        ),
        "best_action_id": ranked[0].first_action_id,
        "optimal_action_ids": optimum_ids,
        "keep_rank": 1
        + sum(
            float(item.evaluation_cost) < keep_cost
            for item in evaluations
        ),
        "winner_margin": (
            float(ranked[1].evaluation_cost) - best_cost
            if len(ranked) > 1
            else 0.0
        ),
        "selected_action_id": result.selected_action.action_id,
        "search_regret": (
            float(result.predicted_terminal_cost) - best_cost
        ),
        "exact_converged": True,
        "root_unchanged": True,
        "simulated_steps": int(result.simulated_steps),
        "transition_count": int(result.transition_count),
        "result": result.to_dict(),
        "tree": outcome.tree.to_dict(),
    }


def _opportunity_roots(output: Path) -> list[dict[str, Any]]:
    pilot_ids = set(phase75_pilot_episode_ids())
    episode_order = {
        episode_id: index
        for index, episode_id in enumerate(phase75_pilot_episode_ids())
    }
    rows = [
        row
        for row in _manifest(output)["rows"]
        if (
            row["category"] == "context_best_p30_aligned"
            and row["episode_id"] in pilot_ids
        )
    ]
    rows.sort(
        key=lambda row: (
            episode_order[row["episode_id"]],
            int(row["physical_step"]),
        )
    )
    if len(rows) != 38:
        raise ValueError(
            f"expected 38 Context-Best pilot roots, got {len(rows)}"
        )
    return rows


def _control_policy(policy_id: str) -> Phase75PolicyConfig:
    return next(
        item
        for item in phase75_pilot_policies()
        if item.policy_id == policy_id
    )


def _control_episode_path(
    destination: Path,
    episode_id: str,
    policy_id: str,
) -> Path:
    return (
        destination
        / "episodes"
        / episode_id
        / policy_id
        / "episode.json"
    )


def _control_run(
    *,
    destination: Path,
    fingerprint: str,
    episode_id: str,
    policy_id: str,
) -> dict[str, Any]:
    episode_path = _control_episode_path(
        destination,
        episode_id,
        policy_id,
    )
    existing = _load_episode(
        episode_path,
        fingerprint=fingerprint,
    )
    if existing is not None:
        return existing

    spec = _episode_spec(episode_id)
    policy = _control_policy(policy_id)
    catalog = SolverCatalog.from_runtime_factories()
    recipes = optimization_recipes()
    recipe_by_id = {recipe.recipe_id: recipe for recipe in recipes}
    baseline = development_baseline_selection()
    active_recipe = recipe_by_id[
        initial_recipe_id(policy, spec, baseline)
    ]
    env, tape, root, identity = materialize_episode(
        spec,
        catalog=catalog,
        active_recipe=active_recipe,
    )
    controller = Phase75OnlineOrchestrationController(
        env_template=env,
        catalog=catalog,
        optimization_recipes=recipes,
        safety_recipes=recipes,
        monitor_window_steps=10,
        decision_interval_steps=10,
        search_horizon_steps=PHASE75_SEARCH_HORIZON_STEPS,
        terminal_max_steps=PHASE75_TERMINAL_MAX_STEPS,
    )
    with redirect_stdout(io.StringIO()):
        run = controller.run(
            episode_id=episode_id,
            state_category=spec.state_category,
            failure_class=spec.tape_profile.failure_class,
            root_state=root,
            exogenous_tape=tape,
            policy=policy,
            max_execution_steps=PHASE75_TERMINAL_MAX_STEPS,
        )
    errors = [
        row["search_error"]
        for row in run.result.decision_log
        if row.get("search_error")
    ]
    if errors:
        raise RuntimeError(
            f"Phase 7.5 control search failed: {errors[0]}"
        )
    for call in run.search_calls:
        if not call["result"]["diagnostics"]["exact_converged"]:
            raise RuntimeError("control Depth-1 search was not exact")
        if not call["result"]["diagnostics"]["root_unchanged"]:
            raise RuntimeError("control search mutated its root")
    payload = _write_episode(
        destination,
        fingerprint=fingerprint,
        episode_identity=identity,
        run=run,
    )
    payload["schema_version"] = "skycausal.phase75-control-episode.v1"
    payload["episode_semantic_hash"] = canonical_hash(
        _episode_semantic_payload(payload)
    )
    atomic_json(episode_path, payload)
    return payload


def _path_groups(
    paths: Sequence[Mapping[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for raw in paths:
        row = deepcopy(dict(raw))
        first_id = str(row["actions"][0]["action_id"])
        grouped[first_id].append(row)
    return {
        key: sorted(values, key=lambda item: item["path_id"])
        for key, values in sorted(grouped.items())
    }


def _path_key(path: Mapping[str, Any]):
    return (
        float(path["evaluation_cost"]),
        int(path["switch_count"]),
        str(path["path_id"]),
    )


def replay_depth2_allocation(
    paths: Sequence[Mapping[str, Any]],
    *,
    method: str,
    budget: int,
    seed: int,
    exploration_constant: float = 4.0,
) -> dict[str, Any]:
    """Replay B=8 allocation from one exact same-root outcome table."""

    if method not in {"mcts", "uniform"}:
        raise ValueError("allocation method must be mcts or uniform")
    pending = _path_groups(paths)
    if not pending:
        raise ValueError("allocation replay has no exact paths")
    sampled: list[dict[str, Any]] = []
    visits = {action_id: 0 for action_id in pending}
    value_sum = {action_id: 0.0 for action_id in pending}
    rng = random.Random(int(seed))

    def take(action_id: str, *, randomized: bool) -> None:
        candidates = pending[action_id]
        index = rng.randrange(len(candidates)) if randomized else 0
        path = candidates.pop(index)
        sampled.append(path)
        visits[action_id] += 1
        value_sum[action_id] -= float(path["evaluation_cost"])

    while any(pending.values()) and len(sampled) < int(budget):
        if method == "uniform":
            progressed = False
            for action_id in sorted(pending):
                if not pending[action_id]:
                    continue
                take(action_id, randomized=False)
                progressed = True
                if len(sampled) >= int(budget):
                    break
            if not progressed:
                break
            continue

        available = [
            action_id
            for action_id in sorted(pending)
            if pending[action_id]
        ]
        unvisited = [
            action_id
            for action_id in available
            if visits[action_id] == 0
        ]
        if unvisited:
            action_id = unvisited[rng.randrange(len(unvisited))]
        else:
            parent_visits = len(sampled)

            def uct(candidate: str) -> float:
                exploit = value_sum[candidate] / visits[candidate]
                explore = exploration_constant * math.sqrt(
                    math.log(max(1, parent_visits))
                    / visits[candidate]
                )
                return exploit + explore

            action_id = max(
                available,
                key=lambda item: (uct(item), item),
            )
        take(action_id, randomized=True)

    exact_converged = not any(pending.values())
    if method == "uniform" or exact_converged:
        selected = min(sampled, key=_path_key)
        selected_first = str(selected["actions"][0]["action_id"])
    else:
        selected_first = max(
            (
                action_id
                for action_id in visits
                if visits[action_id] > 0
            ),
            key=lambda item: (
                value_sum[item] / visits[item],
                visits[item],
                item,
            ),
        )
        selected = min(
            (
                path
                for path in sampled
                if path["actions"][0]["action_id"] == selected_first
            ),
            key=_path_key,
        )
    best_sampled = min(sampled, key=_path_key)
    return {
        "method": method,
        "budget": int(budget),
        "seed": int(seed),
        "sampled_path_ids": [row["path_id"] for row in sampled],
        "selected_first_action_id": selected_first,
        "selected_path_id": selected["path_id"],
        "selected_cost": float(selected["evaluation_cost"]),
        "best_sampled_path_id": best_sampled["path_id"],
        "best_sampled_cost": float(best_sampled["evaluation_cost"]),
        "visit_count_by_first_action": dict(sorted(visits.items())),
        "exact_converged": exact_converged,
    }


def _depth2_row(
    root_row: Mapping[str, Any],
    *,
    phase7_root: Path = PHASE7_RESULT_ROOT,
) -> dict[str, Any]:
    root, tape, controller, recipes, _identity = _root_context(
        root_row,
        phase7_root=phase7_root,
    )
    with redirect_stdout(io.StringIO()):
        outcome = LiveExactSearch().search(
            root,
            transition_engine=controller.transition_engine,
            candidate_policy=controller.admission_policy,
            candidate_recipes=recipes,
            exogenous_tape=tape,
            seed=0,
            decision_interval_steps=PHASE75_SEARCH_HORIZON_STEPS,
            terminal_max_steps=PHASE75_TERMINAL_MAX_STEPS,
        )
    result = outcome.result
    if not result.diagnostics["exact_converged"]:
        raise RuntimeError("Depth-2 exact attribution did not converge")
    if not result.diagnostics["root_unchanged"]:
        raise RuntimeError("Depth-2 attribution mutated its root")
    paths = [
        item.deterministic_signature()
        for item in sorted(
            outcome.evaluations,
            key=lambda item: item.path_id,
        )
    ]
    if not 1 <= len(paths) <= 16:
        raise RuntimeError("Depth-2 path count is outside [1, 16]")
    exact = min(paths, key=_path_key)
    exact_cost = float(exact["evaluation_cost"])
    exact_by_first = {
        action_id: min(
            float(item["evaluation_cost"]) for item in values
        )
        for action_id, values in _path_groups(paths).items()
    }

    source_path = phase7_root / str(root_row["source_call_path"])
    source = _load_json(source_path)
    if source["result"]["result_digest"] != root_row[
        "source_result_digest"
    ]:
        raise ValueError("source MCTS result digest mismatch")
    source_seed = int(source["tree"]["seed"])
    mcts = replay_depth2_allocation(
        paths,
        method="mcts",
        budget=8,
        seed=source_seed,
        exploration_constant=4.0,
    )
    if mcts["sampled_path_ids"] != source["tree"][
        "evaluated_path_ids"
    ]:
        raise RuntimeError(
            "exact-table MCTS allocation differs from canonical source"
        )
    if mcts["selected_path_id"] != source["result"][
        "selected_path_id"
    ]:
        raise RuntimeError(
            "exact-table MCTS selection differs from canonical source"
        )
    uniform = replay_depth2_allocation(
        paths,
        method="uniform",
        budget=8,
        seed=0,
    )
    for allocation in (mcts, uniform):
        first_id = allocation["selected_first_action_id"]
        allocation["path_regret"] = (
            float(allocation["selected_cost"]) - exact_cost
        )
        allocation["best_sampled_path_regret"] = (
            float(allocation["best_sampled_cost"]) - exact_cost
        )
        allocation["first_action_regret"] = (
            exact_by_first[first_id] - exact_cost
        )
    return {
        "schema_version": "skycausal.phase75-depth2-root.v1",
        "unit_id": _unit_id(root_row),
        "episode_id": root_row["episode_id"],
        "physical_step": int(root_row["physical_step"]),
        "selection_stratum": root_row["selection_stratum"],
        "proxy_opportunity": float(root_row["proxy_opportunity"]),
        "root_path": root_row["root_path"],
        "root_file_sha256": root_row["root_file_sha256"],
        "root_state_hash": root.search_state_hash,
        "physical_snapshot_hash": root.env_snapshot_hash,
        "runtime_snapshot_hash": root.runtime_snapshot.digest,
        "tape_hash": tape.digest,
        "tape_offset": root.tape_offset,
        "path_count": len(paths),
        "paths": paths,
        "exact_oracle": {
            "path_id": exact["path_id"],
            "first_action_id": exact["actions"][0]["action_id"],
            "cost": exact_cost,
            "cost_by_first_action": dict(sorted(exact_by_first.items())),
        },
        "mcts_b8": mcts,
        "uniform_b8": uniform,
        "source_mcts_result_digest": source["result"]["result_digest"],
        "source_mcts_tree_digest": source["tree"]["tree_digest"],
        "source_mcts_validated": True,
        "exact_converged": True,
        "root_unchanged": True,
        "simulated_steps": int(result.simulated_steps),
        "transition_count": int(result.transition_count),
        "exact_result": result.to_dict(),
        "exact_tree": outcome.tree.to_dict(),
    }


def _depth2_roots(output: Path) -> list[dict[str, Any]]:
    rows = deepcopy(_manifest(output)["selected_depth2_roots"])
    if len(rows) > 12:
        raise ValueError("Depth-2 pilot exceeds the 12-root cap")
    return rows


def _control_tasks() -> list[tuple[str, str]]:
    return [
        (episode_id, policy.policy_id)
        for episode_id in phase75_pilot_episode_ids()
        for policy in phase75_pilot_policies()
    ]


def _control_worst_case(policy_id: str) -> int:
    schedule = _control_policy(policy_id).schedule
    searches = {
        "never": 0,
        "root_once": 1,
        "step30_once": 1,
        "root_plus_p30": (
            1 + PHASE75_TERMINAL_MAX_STEPS // 30
        ),
        "p30": PHASE75_TERMINAL_MAX_STEPS // 30,
    }[schedule]
    return searches * DEPTH1_ROOT_MAX_SIMULATED_STEPS


def committed_simulated_steps(output: Path) -> int:
    total = 0
    for base in (output, output / REPLAY_DIR):
        for path in (base / OPPORTUNITY_DIR).glob("*.json"):
            total += int(_load_hashed(path)["simulated_steps"])
        for path in (base / DEPTH2_DIR).glob("*.json"):
            total += int(_load_hashed(path)["simulated_steps"])
        for path in (base / "episodes").glob(
            "*/phase75_*/episode.json"
        ):
            total += int(_load_json(path)["result"]["simulated_steps"])
    return total


def _budget_allows(
    output: Path,
    *,
    worst_case_simulated_steps: int,
    artifact_reserve_bytes: int,
) -> tuple[bool, str | None]:
    used_steps = committed_simulated_steps(output)
    if (
        used_steps + int(worst_case_simulated_steps)
        > PHASE75_PILOT_SIMULATED_STEPS
    ):
        return False, "simulated_steps_preflight"
    used_bytes = _artifact_bytes(output)
    if (
        used_bytes + int(artifact_reserve_bytes)
        > PHASE75_PILOT_ARTIFACT_BYTES
    ):
        return False, "artifact_bytes_preflight"
    return True, None


def _stage_status(
    output: Path,
    *,
    stage: str,
    expected: int,
    completed: int,
    stop_reason: str | None,
) -> dict[str, Any]:
    value = {
        "schema_version": "skycausal.phase75-stage-status.v1",
        "stage": stage,
        "expected_units": int(expected),
        "completed_units": int(completed),
        "complete": completed == expected and stop_reason is None,
        "stop_reason": stop_reason,
        "committed_simulated_steps": committed_simulated_steps(output),
        "artifact_bytes": _artifact_bytes(output),
    }
    atomic_json(output / STAGE_STATUS_DIR / f"{stage}.json", value)
    return value


def run_opportunity_stage(
    output: Path = PHASE75_DEFAULT_OUTPUT,
    *,
    destination: Path | None = None,
    rows: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    output = Path(output)
    destination = Path(destination or output)
    selected = list(rows or _opportunity_roots(output))
    completed = 0
    stop_reason = None
    for row in selected:
        path = destination / OPPORTUNITY_DIR / f"{_unit_id(row)}.json"
        if path.exists():
            _load_hashed(path)
            completed += 1
            continue
        allowed, reason = _budget_allows(
            output,
            worst_case_simulated_steps=(
                DEPTH1_ROOT_MAX_SIMULATED_STEPS
            ),
            artifact_reserve_bytes=2_000_000,
        )
        if not allowed:
            stop_reason = reason
            break
        payload = _opportunity_row(row)
        _write_hashed(path, payload)
        completed += 1
        print(
            "[phase75 opportunity] "
            f"{completed}/{len(selected)} "
            f"{row['episode_id']}@{row['physical_step']} "
            f"delta={payload['delta']:.3f} "
            f"sim_steps={payload['simulated_steps']}",
            flush=True,
        )
    return _stage_status(
        output,
        stage=(
            "replay_opportunity"
            if destination != output
            else "opportunity"
        ),
        expected=len(selected),
        completed=completed,
        stop_reason=stop_reason,
    )


def run_control_stage(
    output: Path = PHASE75_DEFAULT_OUTPUT,
    *,
    destination: Path | None = None,
    tasks: Sequence[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    output = Path(output)
    destination = Path(destination or output)
    fingerprint = protocol_payload()["protocol_fingerprint"]
    selected = list(tasks or _control_tasks())
    completed = 0
    stop_reason = None
    for episode_id, policy_id in selected:
        path = _control_episode_path(
            destination,
            episode_id,
            policy_id,
        )
        if path.exists():
            _load_episode(path, fingerprint=fingerprint)
            completed += 1
            continue
        allowed, reason = _budget_allows(
            output,
            worst_case_simulated_steps=_control_worst_case(
                policy_id
            ),
            artifact_reserve_bytes=10_000_000,
        )
        if not allowed:
            stop_reason = reason
            break
        payload = _control_run(
            destination=destination,
            fingerprint=fingerprint,
            episode_id=episode_id,
            policy_id=policy_id,
        )
        completed += 1
        result = payload["result"]
        print(
            "[phase75 control] "
            f"{completed}/{len(selected)} "
            f"{episode_id}/{policy_id} "
            f"cost={result['evaluation_makespan']} "
            f"sim_steps={result['simulated_steps']}",
            flush=True,
        )
    return _stage_status(
        output,
        stage=(
            "replay_control"
            if destination != output
            else "control"
        ),
        expected=len(selected),
        completed=completed,
        stop_reason=stop_reason,
    )


def run_depth2_stage(
    output: Path = PHASE75_DEFAULT_OUTPUT,
    *,
    destination: Path | None = None,
    rows: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    output = Path(output)
    destination = Path(destination or output)
    selected = list(rows or _depth2_roots(output))
    completed = 0
    stop_reason = None
    for row in selected:
        path = destination / DEPTH2_DIR / f"{_unit_id(row)}.json"
        if path.exists():
            _load_hashed(path)
            completed += 1
            continue
        allowed, reason = _budget_allows(
            output,
            worst_case_simulated_steps=(
                DEPTH2_ROOT_MAX_SIMULATED_STEPS
            ),
            artifact_reserve_bytes=5_000_000,
        )
        if not allowed:
            stop_reason = reason
            break
        payload = _depth2_row(row)
        _write_hashed(path, payload)
        completed += 1
        print(
            "[phase75 depth2] "
            f"{completed}/{len(selected)} "
            f"{row['episode_id']}@{row['physical_step']} "
            f"paths={payload['path_count']} "
            f"mcts_regret={payload['mcts_b8']['path_regret']:.3f} "
            f"sim_steps={payload['simulated_steps']}",
            flush=True,
        )
    return _stage_status(
        output,
        stage=(
            "replay_depth2"
            if destination != output
            else "depth2"
        ),
        expected=len(selected),
        completed=completed,
        stop_reason=stop_reason,
    )


def run_replay_stage(
    output: Path = PHASE75_DEFAULT_OUTPUT,
) -> dict[str, Any]:
    if os.environ.get("PYTHONHASHSEED") != str(
        PHASE75_REPLAY_HASH_SEED
    ):
        raise RuntimeError("Phase 7.5 replay requires PYTHONHASHSEED=29")
    output = Path(output)
    destination = output / REPLAY_DIR
    opportunity_rows = list(
        reversed(
            _opportunity_roots(output)[
                :PHASE75_REPLAY_OPPORTUNITY_ROOTS
            ]
        )
    )
    depth2_rows = list(
        reversed(
            _depth2_roots(output)[:PHASE75_REPLAY_DEPTH2_ROOTS]
        )
    )
    control_tasks = list(reversed(PHASE75_REPLAY_CONTROL_PAIRS))
    statuses = [
        run_opportunity_stage(
            output,
            destination=destination,
            rows=opportunity_rows,
        ),
        run_control_stage(
            output,
            destination=destination,
            tasks=control_tasks,
        ),
        run_depth2_stage(
            output,
            destination=destination,
            rows=depth2_rows,
        ),
    ]
    return {
        "schema_version": "skycausal.phase75-replay-stage.v1",
        "complete": all(item["complete"] for item in statuses),
        "statuses": statuses,
    }


def _quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(float(item) for item in values)
    if not ordered:
        raise ValueError("quantile requires values")
    position = (len(ordered) - 1) * float(probability)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _gain_concentration(deltas: Sequence[float]) -> dict[str, Any]:
    ordered = sorted((max(0.0, float(item)) for item in deltas), reverse=True)
    total = sum(ordered)
    top_count = max(1, math.ceil(0.30 * len(ordered)))
    top_share = sum(ordered[:top_count]) / total if total else 0.0
    running = 0.0
    count_to_70 = 0
    if total:
        for count_to_70, value in enumerate(ordered, start=1):
            running += value
            if running >= 0.70 * total:
                break
    return {
        "positive_gain_total": total,
        "top_30pct_state_count": top_count,
        "top_30pct_gain_share": top_share,
        "state_count_to_70pct_gain": count_to_70,
        "state_fraction_to_70pct_gain": (
            count_to_70 / len(ordered) if ordered else 0.0
        ),
    }


def aggregate_opportunity(
    output: Path = PHASE75_DEFAULT_OUTPUT,
) -> tuple[dict[str, Any], dict[str, Any]]:
    output = Path(output)
    rows = [
        _load_hashed(path)
        for path in sorted((output / OPPORTUNITY_DIR).glob("*.json"))
    ]
    expected = len(_opportunity_roots(output))
    rows.sort(
        key=lambda row: (
            phase75_pilot_episode_ids().index(row["episode_id"]),
            int(row["physical_step"]),
        )
    )
    outcomes = {
        "schema_version": "skycausal.phase75-opportunity-outcomes.v1",
        "expected_root_count": expected,
        "completed_root_count": len(rows),
        "complete": len(rows) == expected,
        "rows": rows,
    }
    outcomes["semantic_hash"] = canonical_hash(
        semantic_value(outcomes)
    )
    atomic_json(output / "phase75_opportunity_outcomes.json", outcomes)

    deltas = [float(row["delta"]) for row in rows]
    relative = [float(row["relative_delta"]) for row in rows]
    distribution = {
        "schema_version": (
            "skycausal.phase75-opportunity-distribution.v1"
        ),
        "root_count": len(rows),
        "episode_count": len({row["episode_id"] for row in rows}),
        "delta": {
            "mean": mean(deltas) if deltas else None,
            "median": median(deltas) if deltas else None,
            "p75": _quantile(deltas, 0.75) if deltas else None,
            "p90": _quantile(deltas, 0.90) if deltas else None,
            "p95": _quantile(deltas, 0.95) if deltas else None,
            "max": max(deltas) if deltas else None,
            "positive_count": sum(item > 0 for item in deltas),
        },
        "relative_thresholds": {
            str(threshold): {
                "count": sum(item >= threshold for item in relative),
                "rate": (
                    sum(item >= threshold for item in relative)
                    / len(relative)
                    if relative
                    else None
                ),
            }
            for threshold in (0.01, 0.03, 0.05, 0.10)
        },
        "gain_concentration": _gain_concentration(deltas),
    }
    distribution["semantic_hash"] = canonical_hash(
        semantic_value(distribution)
    )
    atomic_json(
        output / "phase75_opportunity_distribution.json",
        distribution,
    )
    return outcomes, distribution


def _control_rows(
    output: Path,
    *,
    destination: Path | None = None,
) -> list[dict[str, Any]]:
    destination = Path(destination or output)
    fingerprint = protocol_payload()["protocol_fingerprint"]
    rows = []
    for episode_id, policy_id in _control_tasks():
        path = _control_episode_path(
            destination,
            episode_id,
            policy_id,
        )
        if not path.exists():
            continue
        payload = _load_episode(path, fingerprint=fingerprint)
        if payload is None:
            continue
        run_dir = path.parent
        decisions = _load_json(run_dir / "decision_log.json")["rows"]
        result = deepcopy(payload["result"])
        switch_steps = [
            int(row["physical_step"])
            for row in decisions
            if row["selected_first_action"]["action_type"]
            in {"SWITCH", "RESTART"}
        ]
        selected_actions = [
            row["selected_first_action"]["action_id"]
            for row in decisions
            if (row.get("optimization_invocation_decision") or {}).get(
                "invoke",
                False,
            )
        ]
        reversals = sum(
            selected_actions[index] == selected_actions[index - 2]
            and selected_actions[index] != selected_actions[index - 1]
            for index in range(2, len(selected_actions))
        )
        rows.append(
            {
                "episode_id": episode_id,
                "policy_id": policy_id,
                "evaluation_makespan": float(
                    result["evaluation_makespan"]
                ),
                "terminal_status": result["terminal_status"],
                "terminal_makespan": result["terminal_makespan"],
                "final_step": int(result["final_step"]),
                "optimization_search_count": int(
                    result["optimization_search_count"]
                ),
                "simulated_steps": int(result["simulated_steps"]),
                "switch_count": int(result["switch_count"]),
                "restart_count": int(result["restart_count"]),
                "switch_steps": switch_steps,
                "dwell_times": [
                    right - left
                    for left, right in zip(
                        switch_steps,
                        switch_steps[1:],
                    )
                ],
                "action_reversal_count": reversals,
                "selected_search_actions": selected_actions,
                "episode_semantic_hash": payload[
                    "episode_semantic_hash"
                ],
                "run_dir": str(run_dir.relative_to(destination)),
            }
        )
    return rows


def aggregate_control(
    output: Path = PHASE75_DEFAULT_OUTPUT,
) -> dict[str, Any]:
    output = Path(output)
    rows = _control_rows(output)
    by_policy: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_pair = {}
    for row in rows:
        by_policy[row["policy_id"]].append(row)
        by_pair[(row["episode_id"], row["policy_id"])] = row
    policy_summary = {
        policy_id: {
            "episode_count": len(values),
            "mean_cost": mean(
                float(item["evaluation_makespan"])
                for item in values
            ),
            "mean_switch_count": mean(
                int(item["switch_count"]) for item in values
            ),
            "mean_search_count": mean(
                int(item["optimization_search_count"])
                for item in values
            ),
            "simulated_steps": sum(
                int(item["simulated_steps"]) for item in values
            ),
        }
        for policy_id, values in sorted(by_policy.items())
    }
    contrast_defs = {
        "root_timing": (
            "phase75_root_once_exact_d1",
            "phase75_step30_once_exact_d1",
        ),
        "repetition_after_root": (
            "phase75_root_plus_p30_exact_d1",
            "phase75_root_once_exact_d1",
        ),
        "repetition_after_step30": (
            "phase75_p30_exact_d1",
            "phase75_step30_once_exact_d1",
        ),
    }
    contrasts = {}
    for name, (left, right) in contrast_defs.items():
        episode_rows = []
        for episode_id in phase75_pilot_episode_ids():
            left_row = by_pair.get((episode_id, left))
            right_row = by_pair.get((episode_id, right))
            if left_row is None or right_row is None:
                continue
            episode_rows.append(
                {
                    "episode_id": episode_id,
                    "left_policy_id": left,
                    "right_policy_id": right,
                    "difference": (
                        float(left_row["evaluation_makespan"])
                        - float(right_row["evaluation_makespan"])
                    ),
                }
            )
        contrasts[name] = {
            "definition": f"{left} - {right}",
            "episode_count": len(episode_rows),
            "mean_difference": (
                mean(row["difference"] for row in episode_rows)
                if episode_rows
                else None
            ),
            "median_difference": (
                median(row["difference"] for row in episode_rows)
                if episode_rows
                else None
            ),
            "rows": episode_rows,
        }
    payload = {
        "schema_version": "skycausal.phase75-control-factorial.v1",
        "expected_row_count": 60,
        "completed_row_count": len(rows),
        "complete": len(rows) == 60,
        "policy_summary": policy_summary,
        "contrasts": contrasts,
        "rows": rows,
    }
    payload["semantic_hash"] = canonical_hash(semantic_value(payload))
    atomic_json(output / "phase75_control_factorial.json", payload)
    return payload


def _tree_costs(tree: Mapping[str, Any]) -> dict[str, float]:
    values = {}
    for node in tree["nodes"]:
        for item in node.get("terminal_evaluations") or ():
            values[str(item["path_id"])] = float(
                item["terminal_cost"]
            )
    return values


def aggregate_realization_gap(
    output: Path = PHASE75_DEFAULT_OUTPUT,
) -> dict[str, Any]:
    output = Path(output)
    controls = _control_rows(output)
    rows = []
    for control in controls:
        run_dir = output / control["run_dir"]
        episode = _load_json(run_dir / "episode.json")
        for index, call_ref in enumerate(episode["search_calls"]):
            call = _load_json(run_dir / call_ref["path"])
            costs = _tree_costs(call["tree"])
            if "KEEP" not in costs:
                raise ValueError("Depth-1 control call lacks KEEP")
            selected_id = str(call["result"]["selected_path_id"])
            selected_cost = costs[selected_id]
            best_cost = min(costs.values())
            keep_cost = costs["KEEP"]
            closed_loop = float(control["evaluation_makespan"])
            rows.append(
                {
                    "episode_id": control["episode_id"],
                    "policy_id": control["policy_id"],
                    "invocation_index": index + 1,
                    "physical_step": int(call["step"]),
                    "root_state_hash": call["root_state_hash"],
                    "selected_action_id": call["result"][
                        "selected_action"
                    ]["action_id"],
                    "q_keep": keep_cost,
                    "q_selected": selected_cost,
                    "q_best": best_cost,
                    "predicted_local_gain": keep_cost - selected_cost,
                    "closed_loop_cost": closed_loop,
                    "realized_terminal_gain": keep_cost - closed_loop,
                    "realization_gap": closed_loop - selected_cost,
                    "search_regret": selected_cost - best_cost,
                }
            )
    payload = {
        "schema_version": "skycausal.phase75-realization-gap.v1",
        "row_count": len(rows),
        "mean_realization_gap": (
            mean(row["realization_gap"] for row in rows)
            if rows
            else None
        ),
        "median_realization_gap": (
            median(row["realization_gap"] for row in rows)
            if rows
            else None
        ),
        "positive_gap_rate": (
            sum(row["realization_gap"] > 0 for row in rows) / len(rows)
            if rows
            else None
        ),
        "predicted_positive_realized_negative_count": sum(
            row["predicted_local_gain"] > 0
            and row["realized_terminal_gain"] < 0
            for row in rows
        ),
        "rows": rows,
    }
    payload["semantic_hash"] = canonical_hash(semantic_value(payload))
    atomic_json(output / "phase75_realization_gap.json", payload)
    return payload


def aggregate_search_regret(
    output: Path = PHASE75_DEFAULT_OUTPUT,
) -> dict[str, Any]:
    output = Path(output)
    opportunity = [
        _load_hashed(path)
        for path in sorted((output / OPPORTUNITY_DIR).glob("*.json"))
    ]
    realization_path = output / "phase75_realization_gap.json"
    realization = (
        _load_json(realization_path)
        if realization_path.exists()
        else {"rows": []}
    )
    depth2 = [
        _load_hashed(path)
        for path in sorted((output / DEPTH2_DIR).glob("*.json"))
    ]
    depth1_rows = [
        {
            "source": "context_best_opportunity",
            "episode_id": row["episode_id"],
            "physical_step": row["physical_step"],
            "search_regret": float(row["search_regret"]),
        }
        for row in opportunity
    ] + [
        {
            "source": "control_factorial",
            "episode_id": row["episode_id"],
            "policy_id": row["policy_id"],
            "physical_step": row["physical_step"],
            "search_regret": float(row["search_regret"]),
        }
        for row in realization["rows"]
    ]
    depth2_rows = [
        {
            "episode_id": row["episode_id"],
            "physical_step": row["physical_step"],
            "path_count": row["path_count"],
            "mcts_path_regret": row["mcts_b8"]["path_regret"],
            "mcts_first_action_regret": row["mcts_b8"][
                "first_action_regret"
            ],
            "mcts_best_sampled_path_regret": row["mcts_b8"][
                "best_sampled_path_regret"
            ],
            "uniform_path_regret": row["uniform_b8"]["path_regret"],
            "uniform_first_action_regret": row["uniform_b8"][
                "first_action_regret"
            ],
            "uniform_best_sampled_path_regret": row["uniform_b8"][
                "best_sampled_path_regret"
            ],
        }
        for row in depth2
    ]
    payload = {
        "schema_version": "skycausal.phase75-search-regret.v1",
        "depth1": {
            "row_count": len(depth1_rows),
            "nonzero_count": sum(
                not math.isclose(
                    row["search_regret"],
                    0.0,
                    rel_tol=0.0,
                    abs_tol=1e-9,
                )
                for row in depth1_rows
            ),
            "mean_regret": (
                mean(row["search_regret"] for row in depth1_rows)
                if depth1_rows
                else None
            ),
            "rows": depth1_rows,
        },
        "depth2": {
            "root_count": len(depth2_rows),
            "mean_mcts_path_regret": (
                mean(row["mcts_path_regret"] for row in depth2_rows)
                if depth2_rows
                else None
            ),
            "mean_mcts_first_action_regret": (
                mean(
                    row["mcts_first_action_regret"]
                    for row in depth2_rows
                )
                if depth2_rows
                else None
            ),
            "mean_uniform_path_regret": (
                mean(row["uniform_path_regret"] for row in depth2_rows)
                if depth2_rows
                else None
            ),
            "mean_uniform_first_action_regret": (
                mean(
                    row["uniform_first_action_regret"]
                    for row in depth2_rows
                )
                if depth2_rows
                else None
            ),
            "rows": depth2_rows,
        },
    }
    payload["semantic_hash"] = canonical_hash(semantic_value(payload))
    atomic_json(output / "phase75_search_regret.json", payload)
    return payload


def aggregate_replay(
    output: Path = PHASE75_DEFAULT_OUTPUT,
) -> dict[str, Any]:
    output = Path(output)
    replay = output / REPLAY_DIR
    comparisons = []
    for row in _opportunity_roots(output)[:PHASE75_REPLAY_OPPORTUNITY_ROOTS]:
        unit = f"{_unit_id(row)}.json"
        canonical_path = output / OPPORTUNITY_DIR / unit
        replay_path = replay / OPPORTUNITY_DIR / unit
        if not canonical_path.exists() or not replay_path.exists():
            continue
        left = _load_hashed(canonical_path)
        right = _load_hashed(replay_path)
        comparisons.append(
            {
                "kind": "opportunity",
                "unit_id": left["unit_id"],
                "canonical_semantic_hash": left["semantic_hash"],
                "replay_semantic_hash": right["semantic_hash"],
                "match": left["semantic_hash"] == right["semantic_hash"],
            }
        )
    for episode_id, policy_id in PHASE75_REPLAY_CONTROL_PAIRS:
        canonical_path = _control_episode_path(
            output,
            episode_id,
            policy_id,
        )
        replay_path = _control_episode_path(
            replay,
            episode_id,
            policy_id,
        )
        if not canonical_path.exists() or not replay_path.exists():
            continue
        left = _load_json(canonical_path)
        right = _load_json(replay_path)
        comparisons.append(
            {
                "kind": "control",
                "unit_id": f"{episode_id}/{policy_id}",
                "canonical_semantic_hash": left[
                    "episode_semantic_hash"
                ],
                "replay_semantic_hash": right[
                    "episode_semantic_hash"
                ],
                "match": (
                    left["episode_semantic_hash"]
                    == right["episode_semantic_hash"]
                ),
            }
        )
    for row in _depth2_roots(output)[:PHASE75_REPLAY_DEPTH2_ROOTS]:
        unit = f"{_unit_id(row)}.json"
        canonical_path = output / DEPTH2_DIR / unit
        replay_path = replay / DEPTH2_DIR / unit
        if not canonical_path.exists() or not replay_path.exists():
            continue
        left = _load_hashed(canonical_path)
        right = _load_hashed(replay_path)
        comparisons.append(
            {
                "kind": "depth2",
                "unit_id": left["unit_id"],
                "canonical_semantic_hash": left["semantic_hash"],
                "replay_semantic_hash": right["semantic_hash"],
                "match": left["semantic_hash"] == right["semantic_hash"],
            }
        )
    expected = (
        PHASE75_REPLAY_OPPORTUNITY_ROOTS
        + len(PHASE75_REPLAY_CONTROL_PAIRS)
        + PHASE75_REPLAY_DEPTH2_ROOTS
    )
    payload = {
        "schema_version": "skycausal.phase75-replay-report.v1",
        "canonical_hash_seed": PHASE75_PILOT_HASH_SEED,
        "replay_hash_seed": PHASE75_REPLAY_HASH_SEED,
        "reverse_execution_order": True,
        "expected_comparisons": expected,
        "completed_comparisons": len(comparisons),
        "matching_comparisons": sum(
            item["match"] for item in comparisons
        ),
        "passed": (
            len(comparisons) == expected
            and all(item["match"] for item in comparisons)
        ),
        "comparisons": comparisons,
    }
    payload["semantic_hash"] = canonical_hash(semantic_value(payload))
    atomic_json(output / "phase75_replay_report.json", payload)
    return payload


def cost_report(
    output: Path = PHASE75_DEFAULT_OUTPUT,
    *,
    active_wall_seconds: float,
    stop_reason: str | None,
) -> dict[str, Any]:
    output = Path(output)
    canonical_steps = 0
    replay_steps = 0
    for path in (output / OPPORTUNITY_DIR).glob("*.json"):
        canonical_steps += int(_load_hashed(path)["simulated_steps"])
    for path in (output / DEPTH2_DIR).glob("*.json"):
        canonical_steps += int(_load_hashed(path)["simulated_steps"])
    for path in (output / "episodes").glob(
        "*/phase75_*/episode.json"
    ):
        canonical_steps += int(
            _load_json(path)["result"]["simulated_steps"]
        )
    if (output / REPLAY_DIR).exists():
        replay_steps = committed_simulated_steps(output) - canonical_steps
    payload = {
        "schema_version": "skycausal.phase75-cost-report.v1",
        "active_wall_seconds": float(active_wall_seconds),
        "canonical_simulated_steps": canonical_steps,
        "replay_simulated_steps": replay_steps,
        "total_simulated_steps": canonical_steps + replay_steps,
        "artifact_bytes": _artifact_bytes(output),
        "workers": 1,
        "hard_limits": protocol_payload()["hard_limits"],
        "stop_reason": stop_reason,
        "within_limits": {
            "wall_seconds": active_wall_seconds <= (
                protocol_payload()["hard_limits"]["wall_seconds"]
            ),
            "simulated_steps": (
                canonical_steps + replay_steps
                <= PHASE75_PILOT_SIMULATED_STEPS
            ),
            "artifact_bytes": (
                _artifact_bytes(output)
                <= PHASE75_PILOT_ARTIFACT_BYTES
            ),
            "workers": True,
        },
    }
    payload["passed"] = all(payload["within_limits"].values())
    atomic_json(output / "phase75_cost_report.json", payload)
    return payload


def aggregate_all(
    output: Path = PHASE75_DEFAULT_OUTPUT,
    *,
    active_wall_seconds: float,
    stop_reason: str | None,
) -> dict[str, Any]:
    opportunity, distribution = aggregate_opportunity(output)
    control = aggregate_control(output)
    realization = aggregate_realization_gap(output)
    regret = aggregate_search_regret(output)
    replay = aggregate_replay(output)
    costs = cost_report(
        output,
        active_wall_seconds=active_wall_seconds,
        stop_reason=stop_reason,
    )
    return {
        "opportunity": opportunity,
        "distribution": distribution,
        "control": control,
        "realization": realization,
        "regret": regret,
        "replay": replay,
        "costs": costs,
    }


def stage_complete(output: Path, stage: str) -> bool:
    path = Path(output) / STAGE_STATUS_DIR / f"{stage}.json"
    return path.exists() and bool(_load_json(path)["complete"])


def incomplete_reason(output: Path) -> str | None:
    for stage in (
        "opportunity",
        "control",
        "depth2",
        "replay_opportunity",
        "replay_control",
        "replay_depth2",
    ):
        path = Path(output) / STAGE_STATUS_DIR / f"{stage}.json"
        if not path.exists():
            return f"stage_not_run:{stage}"
        status = _load_json(path)
        if not status["complete"]:
            return str(status.get("stop_reason") or f"incomplete:{stage}")
    return None
