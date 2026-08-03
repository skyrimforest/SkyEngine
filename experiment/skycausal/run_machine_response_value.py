#!/usr/bin/env python3
"""Run machine-breakdown-specific response eligibility and value branches."""

from __future__ import annotations

import argparse
import json
import os
import random
import traceback
from pathlib import Path

import numpy as np
import requests

from experiment.skycausal.machine_response import (
    AFFECTED_JOB_PARTIAL_RESCHEDULING,
    MACHINE_BREAKDOWN,
    MACHINE_RESPONSE_ACTIONS,
    SINGLE_OPERATION_REASSIGNMENT,
    machine_response_controller,
)
from experiment.skycausal.r1_recovery import (
    reference_due_dates,
)
from experiment.skycausal.reproducibility import (
    build_run_manifest,
    write_run_manifest,
)
from experiment.skycausal.run_partial_repair_value import (
    SEVERITY_DURATION,
    _capture_target_snapshot,
    _commitment_snapshot,
    _immediate_invariants,
    _make_coordinator,
    _make_env,
    _rollout,
    _run_clean_reference,
    _run_no_event_twin,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
RESULT_SCHEMA_VERSION = "skycausal.machine-response-value.v1"


def _parse_named(values: list[str], option: str) -> dict[str, str]:
    parsed = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"{option} must use NAME=VALUE: {value}")
        name, raw = value.split("=", 1)
        if not name or not raw:
            raise ValueError(f"{option} must use NAME=VALUE: {value}")
        parsed[name] = raw
    return parsed


def _event(target: dict, severity: str) -> dict:
    duration = int(SEVERITY_DURATION[severity])
    return {
        "type": MACHINE_BREAKDOWN,
        "machine_id": int(target["machine_id"]),
        "duration_steps": duration,
        "reason": f"machine_response_value_{severity}",
        "intensity": {
            "severity": severity,
            "duration_steps": duration,
            "repair_scope_size": len(target.get("repair_scope", [])),
            "alternative_operation_count": len(
                target.get("alternative_operations", [])
            ),
        },
    }


def _run_response_branch(
    env,
    coordinator,
    snapshot: dict,
    target: dict,
    severity: str,
    response_action: str,
    exogenous_seed: int,
    max_steps: int,
    eligibility_only: bool = False,
) -> dict:
    controller = machine_response_controller(response_action)
    event = _event(target, severity)

    def intervention(branch_env, branch_coordinator):
        before = _commitment_snapshot(branch_env.pogema_env)
        injection = branch_env.exception_injector.inject_manual(
            branch_env.pogema_env,
            branch_env.env_timeline,
            event,
        )
        response = controller.apply(
            branch_env,
            branch_coordinator,
            event,
        )
        after = _commitment_snapshot(branch_env.pogema_env)
        return {
            "injection": injection,
            "response": response,
            "immediate_invariants": _immediate_invariants(before, after),
        }

    obs, fork_info = env.fork(
        snapshot,
        intervention=intervention,
        exogenous_seed=exogenous_seed,
        coordinator=coordinator,
    )
    intervention_result = fork_info["intervention_result"]
    response = intervention_result["response"]
    record = {
        "severity": severity,
        "event_type": MACHINE_BREAKDOWN,
        "response_action": response_action,
        "response_rank_within_event": response[
            "response_rank_within_event"
        ],
        "eligible": bool(response["eligible"]),
        "ineligible_reasons": list(response["ineligible_reasons"]),
        "response_scope": list(response["response_scope"]),
        "event": event,
        "event_applied": (
            intervention_result["injection"].get("status") == "ok"
        ),
        "response_audit": response,
        "immediate_invariants": intervention_result[
            "immediate_invariants"
        ],
        "fork": {
            "state_schema_version": fork_info["state_schema_version"],
            "exogenous_seed": fork_info["exogenous_seed"],
        },
        "outcome": None,
    }
    if response["status"] != "applied" or eligibility_only:
        return record
    record["outcome"] = _rollout(
        env,
        coordinator,
        obs,
        max_steps,
        response,
        record["immediate_invariants"],
    )
    return record


def run_case(
    family: str,
    fjsp_path: str,
    topology: str,
    mapf_spec: str,
    seed: int,
    args,
) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    env = _make_env(
        fjsp_path,
        mapf_spec,
        seed,
        args.num_agv,
        args.max_steps,
    )
    coordinator = _make_coordinator(
        args.fjsp_service_url,
        seed,
        args.cp_time_limit,
    )
    clean = _run_clean_reference(env, coordinator, seed, args.max_steps)
    if not clean["done"]:
        raise RuntimeError("clean reference did not complete")
    due_dates = reference_due_dates(
        clean["completion_times"],
        args.due_factor,
    )

    env = _make_env(
        fjsp_path,
        mapf_spec,
        seed,
        args.num_agv,
        args.max_steps,
    )
    coordinator = _make_coordinator(
        args.fjsp_service_url,
        seed,
        args.cp_time_limit,
    )
    snapshot, target = _capture_target_snapshot(
        env,
        coordinator,
        seed,
        args.max_steps,
        due_dates,
        clean["makespan"],
        set(clean["critical_path"]),
    )
    case = {
        "family": family,
        "fjsp_path": str(Path(fjsp_path).resolve()),
        "topology": topology,
        "mapf_spec": mapf_spec,
        "seed": seed,
        "clean_reference": clean,
        "due_dates": due_dates,
        "target": target,
        "target_found": target is not None,
        "no_event_twin": None,
        "experiments": [],
    }
    if snapshot is None or target is None:
        return case

    exogenous_seed = (
        args.exogenous_seed_base
        + seed
        + 1000 * sorted(args.fjsp_cases).index(family)
        + 100 * sorted(args.map_cases).index(topology)
    )
    if not args.eligibility_only:
        case["no_event_twin"] = _run_no_event_twin(
            env,
            coordinator,
            snapshot,
            exogenous_seed,
            args.max_steps,
        )
    for severity in args.severities:
        for response_action in args.response_actions:
            branch_env = _make_env(
                fjsp_path,
                mapf_spec,
                seed,
                args.num_agv,
                args.max_steps,
            )
            branch_coordinator = _make_coordinator(
                args.fjsp_service_url,
                seed,
                args.cp_time_limit,
            )
            branch_env.reset(seed=seed)
            case["experiments"].append(
                _run_response_branch(
                    branch_env,
                    branch_coordinator,
                    snapshot,
                    target,
                    severity,
                    response_action,
                    exogenous_seed,
                    args.max_steps,
                    eligibility_only=args.eligibility_only,
                )
            )
    return case


def _eligibility_summary(cases: list[dict]) -> dict:
    summary = {
        action: {
            "attempted": 0,
            "eligible": 0,
            "not_applicable": 0,
            "reasons": {},
        }
        for action in MACHINE_RESPONSE_ACTIONS
    }
    intersections = {
        "all_actions": 0,
        "single_reassignment_and_partial_rescheduling": 0,
    }
    units = {}
    for case in cases:
        for experiment in case.get("experiments", []):
            action = experiment["response_action"]
            row = summary[action]
            row["attempted"] += 1
            if experiment["eligible"]:
                row["eligible"] += 1
            else:
                row["not_applicable"] += 1
                for reason in experiment["ineligible_reasons"]:
                    row["reasons"][reason] = (
                        row["reasons"].get(reason, 0) + 1
                    )
            unit_key = (
                case["family"],
                case["topology"],
                int(case["seed"]),
                experiment["severity"],
            )
            units.setdefault(unit_key, {})[action] = bool(
                experiment["eligible"]
            )
    for eligibility in units.values():
        if all(
            eligibility.get(action, False)
            for action in MACHINE_RESPONSE_ACTIONS
        ):
            intersections["all_actions"] += 1
        if (
            eligibility.get(SINGLE_OPERATION_REASSIGNMENT, False)
            and eligibility.get(
                AFFECTED_JOB_PARTIAL_RESCHEDULING,
                False,
            )
        ):
            intersections[
                "single_reassignment_and_partial_rescheduling"
            ] += 1
    return {
        "by_action": summary,
        "intersection_units": intersections,
        "paired_unit_count": len(units),
    }


def _case_key(row: dict) -> tuple[str, str, int]:
    return (
        str(row["family"]),
        str(row["topology"]),
        int(row["seed"]),
    )


def _write_checkpoint(output: Path, results: dict) -> None:
    results["eligibility"] = _eligibility_summary(results["cases"])
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    temporary.write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, output)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fjsp",
        action="append",
        required=True,
        help="NAME=/absolute/path/to/instance.json",
    )
    parser.add_argument(
        "--map",
        action="append",
        required=True,
        help="NAME=INSTANCE@/absolute/path/to/maps.yaml",
    )
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--severities", default="low,medium,high")
    parser.add_argument(
        "--response-actions",
        default=",".join(MACHINE_RESPONSE_ACTIONS),
    )
    parser.add_argument("--num-agv", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=1500)
    parser.add_argument("--due-factor", type=float, default=1.10)
    parser.add_argument("--exogenous-seed-base", type=int, default=64000)
    parser.add_argument("--cp-time-limit", type=int, default=5)
    parser.add_argument(
        "--fjsp-service-url",
        default="http://localhost:18120",
    )
    parser.add_argument("--fjsp-image-digest")
    parser.add_argument("--eligibility-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.seeds = [
        int(value) for value in args.seeds.split(",") if value.strip()
    ]
    args.severities = [
        value.strip()
        for value in args.severities.split(",")
        if value.strip()
    ]
    args.response_actions = [
        value.strip()
        for value in args.response_actions.split(",")
        if value.strip()
    ]
    unknown = sorted(
        set(args.response_actions) - set(MACHINE_RESPONSE_ACTIONS)
    )
    if unknown:
        raise ValueError(f"unknown machine response actions: {unknown}")
    args.fjsp_cases = _parse_named(args.fjsp, "--fjsp")
    args.map_cases = _parse_named(args.map, "--map")
    return args


def main() -> None:
    args = _arguments()
    if args.fjsp_image_digest:
        os.environ["FJSP_IMAGE_DIGEST"] = args.fjsp_image_digest
    health_before = requests.get(
        f"{args.fjsp_service_url.rstrip('/')}/health",
        timeout=10,
    ).json()
    config = {
        "fjsp": args.fjsp_cases,
        "maps": args.map_cases,
        "seeds": args.seeds,
        "severities": args.severities,
        "response_actions": args.response_actions,
        "num_agv": args.num_agv,
        "max_steps": args.max_steps,
        "due_factor": args.due_factor,
        "exogenous_seed_base": args.exogenous_seed_base,
        "route_solver": "liveness_guard",
        "assigner": "nearest",
        "fjsp_solver": "online_fjsp_cp_sat",
        "fjsp_service_url": args.fjsp_service_url,
        "fjsp_image_digest": args.fjsp_image_digest,
        "cp_time_limit": args.cp_time_limit,
        "cp_num_workers": 1,
        "eligibility_only": args.eligibility_only,
        "branch_isolation": "fresh_environment_and_coordinator",
    }
    results = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "config": config,
        "health_before": health_before,
        "cases": [],
        "errors": [],
    }
    if args.resume and args.output.exists():
        restored = json.loads(args.output.read_text(encoding="utf-8"))
        if restored.get("schema_version") != RESULT_SCHEMA_VERSION:
            raise ValueError("resume output uses an incompatible schema")
        if restored.get("config") != config:
            raise ValueError("resume output configuration does not match")
        results = restored
        results.pop("health_after", None)
    completed_keys = {
        _case_key(case) for case in results.get("cases", [])
    } | {
        _case_key(error) for error in results.get("errors", [])
    }
    total = (
        len(args.fjsp_cases)
        * len(args.map_cases)
        * len(args.seeds)
    )
    completed = len(completed_keys)
    _write_checkpoint(args.output, results)
    for family, fjsp_path in args.fjsp_cases.items():
        for topology, mapf_spec in args.map_cases.items():
            for seed in args.seeds:
                key = (family, topology, int(seed))
                if key in completed_keys:
                    continue
                label = f"{family}/{topology}/seed-{seed}"
                try:
                    case = run_case(
                        family,
                        fjsp_path,
                        topology,
                        mapf_spec,
                        seed,
                        args,
                    )
                    results["cases"].append(case)
                    completed_keys.add(key)
                    completed += 1
                    _write_checkpoint(args.output, results)
                    print(
                        f"[{completed}/{total}] {label}: "
                        f"target={case['target_found']}, "
                        f"branches={len(case['experiments'])}",
                        flush=True,
                    )
                except Exception as exc:
                    results["errors"].append(
                        {
                            "family": family,
                            "topology": topology,
                            "seed": seed,
                            "type": type(exc).__name__,
                            "message": str(exc),
                            "traceback": traceback.format_exc(),
                        }
                    )
                    completed_keys.add(key)
                    _write_checkpoint(args.output, results)
                    print(f"[ERROR] {label}: {exc}", flush=True)
                    if args.fail_fast:
                        raise
    results["health_after"] = requests.get(
        f"{args.fjsp_service_url.rstrip('/')}/health",
        timeout=10,
    ).json()

    _write_checkpoint(args.output, results)
    manifest_path = args.output.with_name(
        f"{args.output.stem}_manifest.json"
    )
    input_files = [
        Path(path) for path in args.fjsp_cases.values()
    ] + [
        Path(spec.split("@", 1)[1])
        for spec in args.map_cases.values()
        if "@" in spec
    ]
    manifest = build_run_manifest(
        REPO_ROOT,
        results["config"],
        input_files,
        [args.output],
    )
    write_run_manifest(manifest_path, manifest)
    print(f"WROTE {args.output}")
    print(f"WROTE {manifest_path}")
    if results["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
