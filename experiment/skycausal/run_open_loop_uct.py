#!/usr/bin/env python3
"""Run one real two-event open-loop UCT decision."""

from __future__ import annotations

import argparse
import json
import time
from copy import deepcopy
from pathlib import Path

from experiment.skycausal.analyze_joint_profile_headroom import (
    _fjsp_deadline_accounted,
    _mapf_deadline_accounted,
)
from experiment.skycausal.decision_backend import (
    DecisionAction,
    DecisionBudget,
    DecisionState,
    FixedDecisionBackend,
    SolverPortfolio,
)
from experiment.skycausal.machine_response import (
    AFFECTED_JOB_PARTIAL_RESCHEDULING,
)
from experiment.skycausal.open_loop_uct import OpenLoopUCTBackend
from experiment.skycausal.run_fjsp_profile_headroom import (
    _snapshot_hash,
)
from experiment.skycausal.run_joint_profile_headroom import (
    _health_check,
    _load_profile_config,
)
from experiment.skycausal.run_root_monte_carlo import (
    WarmProfilePoolEvaluator,
    _atomic_write_json,
    _load_or_capture_snapshot,
    _snapshot_state_key,
)


RUN_SCHEMA_VERSION = "skycausal.open-loop-uct-run.v1"


def _arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", default="j10")
    parser.add_argument("--fjsp-path", required=True)
    parser.add_argument("--topology", required=True)
    parser.add_argument("--map-spec", required=True)
    parser.add_argument("--profile-config", type=Path, required=True)
    parser.add_argument(
        "--snapshot-artifact",
        type=Path,
        required=True,
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--planning-seed-base", type=int, required=True)
    parser.add_argument("--severity", default="high")
    parser.add_argument("--num-agv", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--due-factor", type=float, default=1.10)
    parser.add_argument(
        "--processing-time-preset",
        default="moderate_variance",
    )
    parser.add_argument(
        "--default-continuation-profile",
        required=True,
    )
    parser.add_argument(
        "--followup-completed-operations",
        type=int,
        default=5,
    )
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument(
        "--exploration-constant",
        type=float,
        default=2**0.5,
    )
    parser.add_argument(
        "--progressive-widening-constant",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--progressive-widening-exponent",
        type=float,
        default=0.5,
    )
    parser.add_argument("--search-budget-ms", type=int, default=20000)
    parser.add_argument(
        "--per-simulation-cap-ms",
        type=int,
        default=5000,
    )
    parser.add_argument("--simulation-limit", type=int, default=10)
    parser.add_argument("--commit-reserve-ms", type=int, default=100)
    parser.add_argument(
        "--cancellation-grace-ms",
        type=int,
        default=100,
    )
    parser.add_argument("--termination-grace-ms", type=int, default=100)
    parser.add_argument(
        "--warmup-timeout-seconds",
        type=float,
        default=30.0,
    )
    parser.add_argument("--mapf-image-digest-override")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _fjsp_row_accounted(row: dict) -> bool:
    event_audits = row.get("event_audits") or []
    request_audits = row.get("fjsp_request_audits") or []
    if len(event_audits) != len(request_audits):
        return False
    return all(
        _fjsp_deadline_accounted(
            {
                "fjsp_request_audit": request_audit,
                "fjsp_fallback_used": (
                    event_audit["response"].get("status")
                    == "fallback_used"
                ),
            }
        )
        for event_audit, request_audit in zip(
            event_audits,
            request_audits,
        )
    )


def _selected_profile_sequence(
    decision,
    *,
    default_continuation_profile: str,
) -> list[str]:
    root_action = decision.selected_action.action_id
    tree = decision.backend_config.get("tree")
    if tree is None:
        return [root_action, default_continuation_profile]
    root_node = next(
        child
        for child in tree["children"]
        if child["action_sequence"] == [root_action]
    )
    if not root_node["children"]:
        return [root_action, default_continuation_profile]
    continuation = max(
        root_node["children"],
        key=lambda child: (
            child["visits"],
            -float(child["mean_cost"]),
            child["action_sequence"][-1],
        ),
    )
    return list(continuation["action_sequence"])


def main() -> None:
    args = _arguments()
    baseline_name, profiles = _load_profile_config(
        args.profile_config
    )
    if (
        args.default_continuation_profile
        not in profiles
    ):
        raise ValueError(
            "default continuation profile is not declared"
        )
    state_key = _snapshot_state_key(
        family=args.family,
        fjsp_path=args.fjsp_path,
        topology=args.topology,
        mapf_spec=args.map_spec,
        profile_config=args.profile_config,
        baseline_name=baseline_name,
        seed=args.seed,
        num_agv=args.num_agv,
        max_steps=args.max_steps,
        due_factor=args.due_factor,
        processing_time_preset=args.processing_time_preset,
    )
    snapshot, target, state_build = _load_or_capture_snapshot(
        args.snapshot_artifact,
        state_key=state_key,
        fjsp_path=args.fjsp_path,
        mapf_spec=args.map_spec,
        seed=args.seed,
        baseline_profile=profiles[baseline_name],
        num_agv=args.num_agv,
        max_steps=args.max_steps,
        due_factor=args.due_factor,
        processing_time_preset=args.processing_time_preset,
    )
    if args.mapf_image_digest_override:
        profiles = deepcopy(profiles)
        for profile in profiles.values():
            profile["mapf"]["image_digest"] = (
                args.mapf_image_digest_override
            )
    health_before = _health_check(profiles)
    evaluator = WarmProfilePoolEvaluator(
        profiles=profiles,
        baseline_profile=profiles[baseline_name],
        snapshot=snapshot,
        target=target,
        family=args.family,
        fjsp_path=args.fjsp_path,
        topology=args.topology,
        mapf_spec=args.map_spec,
        solver_seed=args.seed,
        severity=args.severity,
        num_agv=args.num_agv,
        max_steps=args.max_steps,
        termination_grace_ms=args.termination_grace_ms,
        processing_time_preset=args.processing_time_preset,
        rollout_horizon=None,
        warmup_timeout_seconds=args.warmup_timeout_seconds,
        multi_event_config={
            "default_continuation_profile": (
                args.default_continuation_profile
            ),
            "followup_completed_operations": (
                args.followup_completed_operations
            ),
        },
    )
    actions = tuple(
        DecisionAction(
            action_id=name,
            recovery_operator=(
                AFFECTED_JOB_PARTIAL_RESCHEDULING
            ),
            rank=index,
            metadata={
                "fjsp_algorithm": spec["fjsp"]["algorithm"],
                "mapf_algorithm": spec["mapf"]["algorithm"],
            },
        )
        for index, (name, spec) in enumerate(profiles.items())
    )
    budget = DecisionBudget(
        wall_time_ms=args.search_budget_ms,
        simulation_limit=args.simulation_limit,
        commit_reserve_ms=args.commit_reserve_ms,
        cancellation_grace_ms=args.cancellation_grace_ms,
        per_simulation_cap_ms=args.per_simulation_cap_ms,
    )
    backend = OpenLoopUCTBackend(
        evaluator,
        FixedDecisionBackend(baseline_name),
        planning_seed_base=args.planning_seed_base,
        max_depth=args.max_depth,
        exploration_constant=args.exploration_constant,
        progressive_widening_constant=(
            args.progressive_widening_constant
        ),
        progressive_widening_exponent=(
            args.progressive_widening_exponent
        ),
        default_per_simulation_cap_ms=(
            args.per_simulation_cap_ms
        ),
    )
    decision_state = DecisionState(
        event_type="machine_breakdown",
        features=target,
        context={
            "family": args.family,
            "topology": args.topology,
            "seed": args.seed,
            "snapshot_hash": _snapshot_hash(snapshot),
            "snapshot_artifact_sha256": state_build[
                "snapshot_artifact"
            ]["sha256"],
            "rollout_protocol": (
                "two_safe_machine_breakdown_events"
            ),
        },
    )
    started = time.monotonic()
    try:
        decision = backend.decide(
            decision_state,
            actions,
            SolverPortfolio(),
            budget,
        )
        search_wall_time_seconds = time.monotonic() - started
    finally:
        evaluator.close()
    health_after = _health_check(profiles)

    evaluations = {
        item["action_id"]: item for item in decision.evaluations
    }
    root_costs = {}
    for action in actions:
        root_attempts = [
            attempt
            for attempt in evaluations[action.action_id][
                "simulation_attempts"
            ]
            if len(attempt["action_sequence"]) == 1
            and attempt["accepted_for_backup"]
        ]
        if root_attempts:
            root_costs[action.action_id] = float(
                root_attempts[0]["cumulative_cost"]
            )
    flat_root_selected = (
        min(
            actions,
            key=lambda action: (
                root_costs[action.action_id],
                action.rank,
                action.action_id,
            ),
        ).action_id
        if len(root_costs) == len(actions)
        else None
    )
    all_attempts = [
        attempt
        for evaluation in decision.evaluations
        for attempt in evaluation["simulation_attempts"]
    ]
    accepted_depth_two = [
        attempt
        for attempt in all_attempts
        if len(attempt["action_sequence"]) == 2
        and attempt["accepted_for_backup"]
    ]
    uct_profile_sequence = _selected_profile_sequence(
        decision,
        default_continuation_profile=(
            args.default_continuation_profile
        ),
    )
    flat_root_profile_sequence = (
        [
            flat_root_selected,
            args.default_continuation_profile,
        ]
        if flat_root_selected is not None
        else None
    )
    session_cleanup_complete = all(
        cleanup.get("status") != "delete_failed"
        for audit in evaluator.worker_shutdown_audits
        for cleanup in (audit.get("session_cleanup") or [])
    )
    checks = {
        "complete_paired_root_coverage": (
            len(root_costs) == len(actions)
            and all(
                evaluation["root_coverage_rounds"] >= 1
                for evaluation in decision.evaluations
            )
        ),
        "depth_two_simulation_completed": bool(
            accepted_depth_two
        ),
        "partial_backup_count_zero": all(
            evaluation["partial_backup_count"] == 0
            for evaluation in decision.evaluations
        ),
        "search_within_wall_budget": (
            search_wall_time_seconds * 1000
            <= args.search_budget_ms
        ),
        "all_branches_error_free": all(
            row.get("error") is None for row in evaluator.rows
        ),
        "all_physical_invariants_passed": all(
            not row.get("failed_immediate_invariants")
            for row in evaluator.rows
        ),
        "all_fjsp_deadlines_accounted": all(
            _fjsp_row_accounted(row) for row in evaluator.rows
        ),
        "all_mapf_deadlines_accounted": all(
            _mapf_deadline_accounted(row)
            for row in evaluator.rows
        ),
        "worker_pool_warmup_complete": (
            len(evaluator.warmup_audits) == len(actions)
            and all(
                audit["status"] == "ready"
                for audit in evaluator.warmup_audits
            )
        ),
        "worker_session_cleanup_complete": (
            len(evaluator.worker_shutdown_audits)
            == len(actions)
            and session_cleanup_complete
        ),
        "all_services_quiescent": all(
            payload.get("active_request_count", 0) == 0
            for component in health_after.values()
            for payload in component.values()
        ),
        "all_mapf_sessions_released": all(
            payload.get("session_count", 0) == 0
            for payload in health_after["mapf"].values()
        ),
    }
    result = {
        "schema_version": RUN_SCHEMA_VERSION,
        "family": args.family,
        "topology": args.topology,
        "seed": args.seed,
        "planning_seed_base": args.planning_seed_base,
        "decision_state": decision_state.to_dict(),
        "budget": budget.to_dict(),
        "protocol": {
            "event_count": 2,
            "event_type": "machine_breakdown",
            "followup_completed_operations": (
                args.followup_completed_operations
            ),
            "safe_switch_boundary": "no_loaded_transport",
            "default_continuation_profile": (
                args.default_continuation_profile
            ),
        },
        "decision": decision.to_dict(),
        "flat_root_monte_carlo": {
            "selected_action": flat_root_selected,
            "selected_profile_sequence": (
                flat_root_profile_sequence
            ),
            "paired_root_costs": root_costs,
        },
        "uct_selected_profile_sequence": uct_profile_sequence,
        "search_wall_time_seconds": search_wall_time_seconds,
        "worker_warmup_wall_time_seconds": (
            evaluator.warmup_wall_time_seconds
        ),
        "rows": evaluator.rows,
        "process_audits": evaluator.process_audits,
        "worker_warmup_audits": evaluator.warmup_audits,
        "worker_shutdown_audits": (
            evaluator.worker_shutdown_audits
        ),
        "health_before": health_before,
        "health_after": health_after,
        "snapshot_artifact": state_build["snapshot_artifact"],
        "gate_checks": checks,
        "gate_passed": all(checks.values()),
    }
    _atomic_write_json(args.output, result)
    print(
        json.dumps(
            {
                "gate_passed": result["gate_passed"],
                "search_wall_time_seconds": (
                    search_wall_time_seconds
                ),
                "simulation_count": len(all_attempts),
                "depth_two_completed": len(accepted_depth_two),
                "flat_root_selected": flat_root_selected,
                "uct_selected": (
                    decision.selected_action.action_id
                ),
                "uct_selected_profile_sequence": (
                    uct_profile_sequence
                ),
            },
            sort_keys=True,
        )
    )
    print(f"WROTE {args.output}")
    if not result["gate_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
