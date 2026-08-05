#!/usr/bin/env python3
"""Execute planned open-loop sequences on an independent seed."""

from __future__ import annotations

import argparse
import json
import time
from copy import deepcopy
from pathlib import Path

from experiment.skycausal.decision_backend import (
    DecisionAction,
    DecisionState,
)
from experiment.skycausal.root_monte_carlo import Deadline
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
from experiment.skycausal.reproducibility import sha256_file


SCHEMA_VERSION = "skycausal.open-loop-heldout.v1"
PLANNING_SCHEMA_VERSION = "skycausal.open-loop-uct-run.v1"


def _arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--planning-result", type=Path, required=True)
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
    parser.add_argument("--execution-seed", type=int, required=True)
    parser.add_argument("--severity", default="high")
    parser.add_argument("--num-agv", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--due-factor", type=float, default=1.10)
    parser.add_argument(
        "--processing-time-preset",
        default="moderate_variance",
    )
    parser.add_argument(
        "--per-sequence-cap-ms",
        type=int,
        default=5000,
    )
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


def main() -> None:
    args = _arguments()
    planning = json.loads(
        args.planning_result.read_text(encoding="utf-8")
    )
    if planning.get("schema_version") != PLANNING_SCHEMA_VERSION:
        raise ValueError("unsupported UCT planning result schema")
    planning_seeds = {
        int(attempt["planning_seed"])
        for evaluation in planning["decision"]["evaluations"]
        for attempt in evaluation["simulation_attempts"]
    }
    if args.execution_seed in planning_seeds:
        raise ValueError(
            "execution seed must be independent of planning seeds"
        )
    sequences = {
        "uct": planning["uct_selected_profile_sequence"],
        "flat_root_monte_carlo": planning[
            "flat_root_monte_carlo"
        ]["selected_profile_sequence"],
    }
    if any(sequence is None for sequence in sequences.values()):
        raise ValueError("planning result has an incomplete sequence")

    baseline_name, profiles = _load_profile_config(
        args.profile_config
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
    protocol = planning["protocol"]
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
            "default_continuation_profile": protocol[
                "default_continuation_profile"
            ],
            "followup_completed_operations": protocol[
                "followup_completed_operations"
            ],
        },
    )
    action_by_id = {
        profile_name: DecisionAction(
            action_id=profile_name,
            recovery_operator="affected_job_partial_rescheduling",
            rank=index,
        )
        for index, profile_name in enumerate(profiles)
    }
    state = DecisionState(
        event_type="machine_breakdown",
        features=target,
        context={
            "topology": args.topology,
            "seed": args.seed,
            "execution_seed": args.execution_seed,
        },
    )
    results = {}
    cached = {}
    try:
        for policy_name, sequence in sequences.items():
            sequence_key = tuple(sequence)
            if sequence_key not in cached:
                started_at_ns = time.monotonic_ns()
                deadline = Deadline(
                    started_at_ns=started_at_ns,
                    soft_deadline_ns=(
                        started_at_ns
                        + (
                            args.per_sequence_cap_ms
                            - args.cancellation_grace_ms
                        )
                        * 1_000_000
                    ),
                    hard_deadline_ns=(
                        started_at_ns
                        + args.per_sequence_cap_ms * 1_000_000
                    ),
                    cancellation_grace_ms=(
                        args.cancellation_grace_ms
                    ),
                )
                cached[sequence_key] = evaluator.evaluate_sequence(
                    state,
                    tuple(
                        action_by_id[action_id]
                        for action_id in sequence
                    ),
                    args.execution_seed,
                    deadline,
                )
            simulation = cached[sequence_key]
            results[policy_name] = {
                "profile_sequence": list(sequence),
                "simulation": simulation.to_dict(),
                "heldout_cost": simulation.cumulative_cost,
            }
    finally:
        evaluator.close()
    health_after = _health_check(profiles)
    all_complete = all(
        result["simulation"]["status"] == "completed"
        for result in results.values()
    )
    checks = {
        "planning_gate_passed": planning.get("gate_passed") is True,
        "execution_seed_held_out": (
            args.execution_seed not in planning_seeds
        ),
        "all_sequences_completed": all_complete,
        "all_physical_invariants_passed": all(
            not row.get("failed_immediate_invariants")
            for row in evaluator.rows
        ),
        "worker_session_cleanup_complete": all(
            cleanup.get("status") != "delete_failed"
            for audit in evaluator.worker_shutdown_audits
            for cleanup in (audit.get("session_cleanup") or [])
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
    uct_cost = results["uct"]["heldout_cost"]
    flat_cost = results["flat_root_monte_carlo"]["heldout_cost"]
    result = {
        "schema_version": SCHEMA_VERSION,
        "planning_result": {
            "path": str(args.planning_result.resolve()),
            "sha256": sha256_file(args.planning_result),
        },
        "snapshot_artifact": state_build["snapshot_artifact"],
        "environment_seed": args.seed,
        "execution_seed": args.execution_seed,
        "planning_seeds": sorted(planning_seeds),
        "results": results,
        "uct_improvement_vs_flat_root": (
            float(flat_cost) - float(uct_cost)
            if all_complete
            else None
        ),
        "rows": evaluator.rows,
        "process_audits": evaluator.process_audits,
        "worker_warmup_audits": evaluator.warmup_audits,
        "worker_shutdown_audits": (
            evaluator.worker_shutdown_audits
        ),
        "health_after": health_after,
        "gate_checks": checks,
        "gate_passed": all(checks.values()),
    }
    _atomic_write_json(args.output, result)
    print(
        json.dumps(
            {
                "gate_passed": result["gate_passed"],
                "execution_seed": args.execution_seed,
                "uct_cost": uct_cost,
                "flat_root_cost": flat_cost,
                "uct_improvement": result[
                    "uct_improvement_vs_flat_root"
                ],
            },
            sort_keys=True,
        )
    )
    print(f"WROTE {args.output}")
    if not result["gate_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
