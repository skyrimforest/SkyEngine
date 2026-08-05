"""Physical two-event rollouts for open-loop profile sequences."""

from __future__ import annotations

import time
from copy import deepcopy
from typing import Sequence

from experiment.skycausal.rollout_horizon import (
    capture_repair_operation_milestone,
    repair_operation_milestone_reached,
    repair_operation_milestone_status,
)
from experiment.skycausal.run_joint_profile_headroom import (
    _compact_mapf_events,
    _controller,
)
from experiment.skycausal.run_machine_response_value import _event
from experiment.skycausal.run_partial_repair_value import (
    _candidate_for_machine,
    _canonical_hash,
    _commitment_snapshot,
    _compact_revisions,
    _decide,
    _immediate_invariants,
    _operation_lookup,
    _physical_outcome,
    _step_row,
    _transport_audit,
)
from experiment.skycausal.r1_recovery import summarize_trajectory
from experiment.skycausal.solver_profile_activation import (
    _loaded_transports,
)
from sky_executor.grid_factory.factory.Component.JobSolver.http_solver.online_fjsp_gateway import (
    encode_cp_sat_request,
)
from sky_executor.grid_factory.factory.Component.JobSolver.plan_revision import (
    build_residual_problem,
)


PROTOCOL_SCHEMA_VERSION = "skycausal.two-machine-event-rollout.v1"


def _validate_profile_sequence(
    profile_sequence: Sequence[str],
    profiles: dict[str, dict],
    default_continuation_profile: str,
) -> tuple[str, ...]:
    sequence = tuple(str(value) for value in profile_sequence)
    if len(sequence) not in {1, 2}:
        raise ValueError(
            "two-event rollout requires one or two profile actions"
        )
    unknown = [
        profile for profile in sequence if profile not in profiles
    ]
    if unknown:
        raise ValueError(f"unknown profile actions: {unknown}")
    if default_continuation_profile not in profiles:
        raise ValueError("unknown default continuation profile")
    return sequence


def _followup_target(
    env,
    coordinator,
    obs: dict,
    *,
    excluded_machine_id: int,
) -> dict | None:
    if _loaded_transports(env):
        return None
    candidates = []
    for machine in sorted(
        env.pogema_env.machines,
        key=lambda item: (
            int(item.id) == int(excluded_machine_id),
            int(item.id),
        ),
    ):
        if machine.status != "OK" or machine.current_op is None:
            continue
        candidate = _candidate_for_machine(
            env,
            coordinator,
            obs,
            machine,
            set(),
        )
        if candidate is not None:
            candidates.append(candidate)
    if candidates:
        target = candidates[0]
    else:
        solver = coordinator.job_solver
        solver.set_context(obs["task_observation"])
        assignments = solver.get_schedule_audit().get(
            "machine_assignments",
            {},
        )
        operations = _operation_lookup(env.pogema_env)
        target = None
        for machine in sorted(
            env.pogema_env.machines,
            key=lambda item: (
                int(item.id) == int(excluded_machine_id),
                int(item.id),
            ),
        ):
            if machine.status != "OK":
                continue
            scope, frozen = solver._partial_repair_scope(
                obs["job_observation"],
                int(machine.id),
            )
            planned_on_failed = [
                key
                for key in scope
                if assignments.get(key) is not None
                and int(assignments[key]) == int(machine.id)
            ]
            alternatives = []
            for key in planned_on_failed:
                operation = operations[key]
                has_healthy_alternative = any(
                    int(candidate_id) != int(machine.id)
                    and env.pogema_env.machines[
                        int(candidate_id)
                    ].status
                    == "OK"
                    for candidate_id, _ in (
                        operation.machine_options_with_time or []
                    )
                )
                if has_healthy_alternative:
                    alternatives.append(key)
            if not alternatives:
                continue
            problem = build_residual_problem(
                obs["job_observation"],
                obs["task_observation"],
                frozen_operations=frozen,
            )
            _payload, adapter = encode_cp_sat_request(
                problem,
                solver.solver_config,
            )
            if adapter["unresolved_commitments"]:
                continue
            current_operation = (
                f"{int(machine.current_op.job_id)}:"
                f"{int(machine.current_op.op_id)}"
                if machine.current_op is not None
                else alternatives[0]
            )
            target = {
                "type": "machine_breakdown",
                "machine_id": int(machine.id),
                "current_operation": current_operation,
                "machine_was_processing": (
                    machine.current_op is not None
                ),
                "current_operation_on_critical_path": False,
                "repair_scope": scope,
                "frozen_operations": frozen,
                "planned_on_failed_machine": planned_on_failed,
                "alternative_operations": alternatives,
                "affected_operations": [
                    [
                        int(value)
                        for value in alternatives[0].split(":")
                    ]
                ],
            }
            break
        if target is None:
            return None
    target["branch_step"] = int(env.env_timeline)
    target["safe_switch_loaded_transport_count"] = 0
    target["followup_excluded_machine_id"] = int(
        excluded_machine_id
    )
    return target


def _apply_profile_event(
    env,
    coordinator,
    *,
    target: dict,
    severity: str,
    profile_name: str,
    profile_spec: dict,
    solver_seed: int,
) -> dict:
    controller = _controller(
        profile_name,
        profile_spec,
        solver_seed,
    )
    event = _event(target, severity)
    before = _commitment_snapshot(env.pogema_env)
    mapf_query_start_index = len(
        coordinator.route_solver.get_query_events()
    )
    injection = env.exception_injector.inject_manual(
        env.pogema_env,
        env.env_timeline,
        event,
    )
    response = controller.apply(env, coordinator, event)
    request_audits = getattr(
        coordinator.job_solver.gateway,
        "request_audits",
        [],
    )
    fjsp_request_audit = (
        deepcopy(request_audits[-1]) if request_audits else None
    )
    after = _commitment_snapshot(env.pogema_env)
    immediate_invariants = _immediate_invariants(before, after)
    if response.get("status") not in {"applied", "fallback_used"}:
        raise RuntimeError(
            f"profile {profile_name!r} was not applied: {response}"
        )
    if (
        response.get("status") == "applied"
        and (
            fjsp_request_audit is None
            or (fjsp_request_audit.get("deadline_audit") or {}).get(
                "status"
            )
            != "completed"
        )
    ):
        raise RuntimeError(
            f"profile {profile_name!r} has no completed FJSP "
            "deadline audit"
        )
    failed_invariants = sorted(
        name
        for name, passed in immediate_invariants.items()
        if passed is not True
    )
    if failed_invariants:
        raise RuntimeError(
            "profile event failed immediate invariants: "
            + ", ".join(failed_invariants)
        )
    return {
        "profile": profile_name,
        "profile_spec": deepcopy(profile_spec),
        "target": deepcopy(target),
        "event": event,
        "injection": injection,
        "response": response,
        "immediate_invariants": immediate_invariants,
        "fjsp_request_audit": fjsp_request_audit,
        "mapf_query_start_index": mapf_query_start_index,
    }


def _mapf_segment_audit(
    all_events: list[dict],
    event_audits: Sequence[dict],
) -> list[dict]:
    segments = []
    for index, event_audit in enumerate(event_audits):
        start = event_audit["mapf_query_start_index"]
        end = (
            event_audits[index + 1]["mapf_query_start_index"]
            if index + 1 < len(event_audits)
            else len(all_events)
        )
        compact = _compact_mapf_events(all_events[start:end])
        successful = [
            item
            for item in compact
            if item.get("query_succeeded") is True
        ]
        fallback = [
            item
            for item in compact
            if item.get("fallback_used") is True
        ]
        expected = event_audit["profile_spec"]["mapf"][
            "algorithm"
        ]
        observed = {
            str(item.get("solver"))
            for item in successful
            if item.get("solver") is not None
        }
        if observed and observed != {expected}:
            raise RuntimeError(
                f"profile {event_audit['profile']!r} used MAPF "
                f"solvers {sorted(observed)}, expected {expected!r}"
            )
        if not successful and not fallback:
            raise RuntimeError(
                f"profile {event_audit['profile']!r} made no "
                "completed or fallback MAPF query"
            )
        runtimes = [
            float(item["solver_runtime_ms"])
            for item in successful
            if item.get("solver_runtime_ms") is not None
        ]
        budget_ms = event_audit["profile_spec"]["mapf"][
            "budget_ms"
        ]
        if runtimes and max(runtimes) > budget_ms:
            raise RuntimeError(
                f"profile {event_audit['profile']!r} exceeded "
                f"MAPF budget"
            )
        segments.append(
            {
                "event_index": index,
                "profile": event_audit["profile"],
                "expected_solver": expected,
                "observed_solvers": sorted(observed),
                "query_count": len(compact),
                "fallback_count": len(fallback),
                "max_solver_runtime_ms": max(
                    runtimes,
                    default=0.0,
                ),
                "events": compact,
            }
        )
    return segments


def run_two_event_profile_sequence(
    env,
    coordinator,
    snapshot: dict,
    root_target: dict,
    *,
    profile_sequence: Sequence[str],
    profiles: dict[str, dict],
    default_continuation_profile: str,
    severity: str,
    solver_seed: int,
    exogenous_seed: int,
    max_steps: int,
    followup_completed_operations: int = 5,
) -> dict:
    """Run one root action and one safe follow-up event to terminal."""

    sequence = _validate_profile_sequence(
        profile_sequence,
        profiles,
        default_continuation_profile,
    )
    if followup_completed_operations <= 0:
        raise ValueError(
            "followup_completed_operations must be positive"
        )
    executed_sequence = (
        sequence[0],
        sequence[1]
        if len(sequence) == 2
        else default_continuation_profile,
    )
    event_audits = []

    def root_intervention(branch_env, branch_coordinator):
        audit = _apply_profile_event(
            branch_env,
            branch_coordinator,
            target=root_target,
            severity=severity,
            profile_name=executed_sequence[0],
            profile_spec=profiles[executed_sequence[0]],
            solver_seed=solver_seed,
        )
        event_audits.append(audit)
        return audit

    obs, fork_info = env.fork(
        snapshot,
        intervention=root_intervention,
        exogenous_seed=exogenous_seed,
        coordinator=coordinator,
    )
    milestone = capture_repair_operation_milestone(
        env,
        target_machine_id=int(root_target["machine_id"]),
        required_new_finished_operations=(
            followup_completed_operations
        ),
    )
    rows = []
    started = time.perf_counter()
    while env.env_timeline < max_steps and not env.job_all_done():
        actions = _decide(coordinator, obs)
        obs, _rewards, terminations, _truncated, _info = env.step(
            actions
        )
        rows.append(_step_row(env))
        if terminations.get("job_done", False):
            break
        if (
            len(event_audits) == 1
            and repair_operation_milestone_reached(env, milestone)
        ):
            followup_target = _followup_target(
                env,
                coordinator,
                obs,
                excluded_machine_id=int(
                    root_target["machine_id"]
                ),
            )
            if followup_target is not None:
                audit = _apply_profile_event(
                    env,
                    coordinator,
                    target=followup_target,
                    severity=severity,
                    profile_name=executed_sequence[1],
                    profile_spec=profiles[
                        executed_sequence[1]
                    ],
                    solver_seed=solver_seed,
                )
                event_audits.append(audit)
                obs = env.observe()

    wall_time = time.perf_counter() - started
    if len(event_audits) != 2:
        raise RuntimeError(
            "no safe follow-up machine-breakdown decision epoch"
        )
    root_response = event_audits[0]["response"]
    outcome = summarize_trajectory(env, rows, root_response)
    outcome["capped_makespan"] = (
        float(outcome["makespan"])
        if outcome["done"]
        else float(max_steps)
    )
    outcome["rollout_wall_time"] = wall_time
    outcome["rollout_stop_reason"] = (
        "job_done" if outcome["done"] else "episode_cap"
    )
    outcome["rollout_step_count"] = len(rows)
    outcome["schedule_nervousness"] = (
        coordinator.get_schedule_nervousness()
    )
    outcome["plan_revisions"] = _compact_revisions(coordinator)
    active = (
        coordinator.job_solver.plan_revision_ledger.latest_activated()
    )
    activation = active.activation if active is not None else None
    outcome["transport_audit"] = _transport_audit(
        env.pogema_env,
        activation,
    )
    outcome["immediate_invariants"] = {
        f"event_{event_index}:{name}": passed
        for event_index, event_audit in enumerate(event_audits)
        for name, passed in event_audit[
            "immediate_invariants"
        ].items()
    }
    outcome["physical_outcome_hash"] = _canonical_hash(
        _physical_outcome(outcome)
    )

    mapf_events = coordinator.route_solver.get_query_events()
    mapf_segments = _mapf_segment_audit(
        mapf_events,
        event_audits,
    )
    compact_mapf_events = [
        event
        for segment in mapf_segments
        for event in segment["events"]
    ]
    fjsp_fallback_used = any(
        event_audit["response"].get("status")
        == "fallback_used"
        for event_audit in event_audits
    )
    failed_invariants = sorted(
        name
        for name, passed in outcome[
            "immediate_invariants"
        ].items()
        if passed is not True
    )
    milestone_status = repair_operation_milestone_status(
        env,
        milestone,
    )
    return {
        "schema_version": PROTOCOL_SCHEMA_VERSION,
        "solver": sequence[0],
        "seed": solver_seed,
        "severity": severity,
        "done": bool(outcome["done"]),
        "capped_makespan": float(outcome["capped_makespan"]),
        "rollout_value": float(outcome["capped_makespan"]),
        "rollout_horizon": {
            "type": "terminal_two_event",
            "completed": True,
            "stop_reason": outcome["rollout_stop_reason"],
            "requested_action_depth": len(sequence),
            "executed_action_depth": len(executed_sequence),
            "followup_milestone": milestone_status,
        },
        "leaf_lower_bound": None,
        "episode_cap": int(max_steps),
        "rollout_wall_time_seconds": float(
            outcome["rollout_wall_time"]
        ),
        "physical_outcome_hash": outcome[
            "physical_outcome_hash"
        ],
        "failed_immediate_invariants": failed_invariants,
        "error": (
            "failed_immediate_invariants"
            if failed_invariants
            else None
        ),
        "fjsp_fallback_used": fjsp_fallback_used,
        "fjsp_fallback_count": sum(
            event_audit["response"].get("status")
            == "fallback_used"
            for event_audit in event_audits
        ),
        "fjsp_request_audits": [
            event_audit["fjsp_request_audit"]
            for event_audit in event_audits
        ],
        "mapf_fallback_count": sum(
            segment["fallback_count"]
            for segment in mapf_segments
        ),
        "mapf_query_count": len(compact_mapf_events),
        "mapf_query_events": compact_mapf_events,
        "mapf_segments": mapf_segments,
        "requested_profile_sequence": list(sequence),
        "executed_profile_sequence": list(executed_sequence),
        "default_continuation_profile": (
            default_continuation_profile
        ),
        "event_audits": [
            {
                key: value
                for key, value in event_audit.items()
                if key != "profile_spec"
            }
            for event_audit in event_audits
        ],
        "plan_revisions": outcome["plan_revisions"],
        "fork": {
            "state_schema_version": fork_info[
                "state_schema_version"
            ],
            "exogenous_seed": fork_info["exogenous_seed"],
        },
    }
