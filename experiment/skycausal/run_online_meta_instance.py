"""Run one paired-ready online meta-search episode on a real FJSP instance."""

from __future__ import annotations

import argparse
from dataclasses import replace
from copy import deepcopy
import json
from pathlib import Path
import time

from experiment.skycausal.online_meta_controller import (
    ONLINE_META_DECISION_SCHEMA_VERSION,
    OnlineFJSPMetaController,
    OnlineMetaBudget,
    _problem_for_machine_failure,
    physical_state_signature,
)
from experiment.skycausal.meta_action import (
    PortfolioMetaAction,
    build_portfolio_meta_actions,
)
from experiment.skycausal.portfolio_allocators import (
    CalibratedBudgetPortfolioMCTS,
    FixedBudgetPortfolioSampler,
    SuccessiveHalvingPortfolioSampler,
)
from experiment.skycausal.run_online_meta_episode import (
    _compact_revisions,
    _health,
    _make_coordinator,
    _parse_assignments,
    _transport_audit,
)
from experiment.skycausal.run_partial_repair_value import (
    _candidate_for_machine,
    _make_env,
)
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.state_execution_value import (
    ExecutionValueFeatureCollector,
    LinearExecutionValuePredictor,
    build_execution_value_outcome,
)
from experiment.skycausal.portfolio_sampling import (
    ProgressiveWideningPortfolioMCTS,
)
from sky_executor.grid_factory.factory.Component.JobSolver.plan_revision import (
    payload_sha256,
)


RESULT_SCHEMA_VERSION = "skycausal.online-meta-instance.v2"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CATALOG_DIR = (
    REPO_ROOT / "experiment/skycausal/manifests/fjsp"
)


def _probe_schedule(value: str) -> tuple[int, ...]:
    schedule = tuple(
        int(item.strip())
        for item in str(value).split(",")
        if item.strip()
    )
    if not schedule:
        raise ValueError("probe schedule must not be empty")
    return schedule


def _resolve_map_spec(value: str) -> str:
    name, separator, path = str(value).partition("@")
    if separator:
        return f"{name}@{Path(path).resolve()}"
    return str(Path(value).resolve())


def _eligible_target(env, coordinator, observation) -> dict | None:
    candidates = []
    for machine in sorted(
        env.pogema_env.machines,
        key=lambda item: int(item.id),
    ):
        if machine.status != "OK" or machine.current_op is None:
            continue
        candidate = _candidate_for_machine(
            env,
            coordinator,
            observation,
            machine,
            set(),
        )
        if candidate is not None:
            candidates.append(candidate)
    if not candidates:
        return None
    candidates.sort(
        key=lambda item: (
            -len(item["repair_scope"]),
            -len(item["planned_on_failed_machine"]),
            int(item["machine_id"]),
        )
    )
    return candidates[0]


def _allocator_config(
    allocator: str,
    fixed_solver_id: str | None,
    probe_schedule_ms: tuple[int, ...],
    max_probes: int | None,
    total_wall_ms: int,
    commit_reserve_ms: int,
) -> tuple[type, tuple[str, ...] | None, tuple[int, ...], int]:
    if allocator == "mcts":
        return (
            ProgressiveWideningPortfolioMCTS,
            None,
            probe_schedule_ms,
            int(max_probes or 5),
        )
    if allocator == "mcts_calibrated":
        return (
            CalibratedBudgetPortfolioMCTS,
            None,
            probe_schedule_ms,
            int(max_probes or 5),
        )
    if allocator == "successive_halving":
        return (
            SuccessiveHalvingPortfolioSampler,
            None,
            probe_schedule_ms,
            int(max_probes or 5),
        )
    if allocator == "fixed":
        if not fixed_solver_id:
            raise ValueError(
                "fixed allocator requires --fixed-solver-id"
            )
        full_budget_ms = total_wall_ms - commit_reserve_ms
        return (
            FixedBudgetPortfolioSampler,
            (fixed_solver_id,),
            (full_budget_ms,),
            1,
        )
    raise ValueError(f"unsupported allocator: {allocator}")


def _keep_current_decision(
    *,
    env,
    coordinator,
    event: dict,
    available_actions: tuple[PortfolioMetaAction, ...],
) -> dict:
    started_at_ns = time.monotonic_ns()
    failed_machine_id = int(event["machine_id"])
    _observation, problem, scope = _problem_for_machine_failure(
        env,
        coordinator,
        failed_machine_id,
    )
    signature = physical_state_signature(env, problem)
    snapshot_hash = payload_sha256(signature)
    scope_hash = payload_sha256(
        {
            "problem_hash": problem.input_hash,
            "reschedulable_operations": list(scope),
            "failed_machine_id": failed_machine_id,
        }
    )
    completed_at_ns = time.monotonic_ns()
    selected_action = next(
        action
        for action in available_actions
        if action.action_kind == "keep_current"
    )
    return {
        "schema_version": ONLINE_META_DECISION_SCHEMA_VERSION,
        "status": "kept_current_plan",
        "reason": "explicit no-replanning baseline",
        "event": deepcopy(event),
        "event_state": {
            "timeline": int(env.env_timeline),
            "snapshot_hash": snapshot_hash,
            "problem_hash": problem.input_hash,
            "scope_hash": scope_hash,
            "repair_scope": list(scope),
        },
        "sampling_decision": None,
        "physical_clock": {
            "advanced_steps": 0,
            "reason": "no shadow search executed",
        },
        "freshness": {
            "event_timeline": int(env.env_timeline),
            "commit_timeline": int(env.env_timeline),
            "advanced_steps": 0,
            "snapshot_changed": False,
        },
        "activation": None,
        "available_actions": [
            action.to_dict() for action in available_actions
        ],
        "selected_action": selected_action.to_dict(),
        "selected_action_id": selected_action.action_id,
        "selected_action_kind": selected_action.action_kind,
        "selected_solver_id": None,
        "selected_option_id": None,
        "selected_option_hash": None,
        "selected_bundle_hash": None,
        "fallback_preserved_current_plan": True,
        "started_at_ns": started_at_ns,
        "completed_at_ns": completed_at_ns,
        "end_to_end_wall_ms": (
            completed_at_ns - started_at_ns
        )
        / 1_000_000.0,
        "budget": None,
    }


def run_instance_episode(
    *,
    catalog: SolverCatalog,
    endpoints: dict[str, str],
    fjsp_path: str,
    map_spec: str,
    seed: int,
    num_agv: int,
    max_steps: int,
    min_event_step: int,
    event_duration_steps: int,
    processing_time_preset: str,
    allocator: str,
    fixed_solver_id: str | None,
    total_wall_ms: int,
    probe_schedule_ms: tuple[int, ...],
    commit_reserve_ms: int,
    physical_step_ms: float,
    max_probes: int | None,
    minimum_informative_probe_ms: dict[str, int] | None = None,
    initial_fjsp_time_limit_seconds: float = 5.0,
    initial_fjsp_max_deterministic_time: float = 0.1,
    execution_value_predictor=None,
) -> dict:
    if initial_fjsp_time_limit_seconds <= 0:
        raise ValueError(
            "initial FJSP time limit must be positive"
        )
    if initial_fjsp_max_deterministic_time <= 0:
        raise ValueError(
            "initial FJSP deterministic time must be positive"
        )
    resolved_fjsp_path = str(Path(fjsp_path).resolve())
    resolved_map_spec = _resolve_map_spec(map_spec)
    env = _make_env(
        resolved_fjsp_path,
        resolved_map_spec,
        seed,
        num_agv,
        max_steps,
        processing_time_preset=processing_time_preset,
    )
    coordinator = _make_coordinator(
        endpoints["fjsp.cp_sat"],
        seed,
        time_limit_seconds=initial_fjsp_time_limit_seconds,
        max_deterministic_time=(
            initial_fjsp_max_deterministic_time
        ),
    )
    observation, _info = env.reset(seed=seed)
    target = None
    while env.env_timeline < max_steps and not env.job_all_done():
        actions = coordinator.decide(observation)
        (
            observation,
            _rewards,
            terminations,
            _truncated,
            _step_info,
        ) = env.step(actions)
        if env.env_timeline >= min_event_step:
            target = _eligible_target(
                env,
                coordinator,
                observation,
            )
            if target is not None:
                target["branch_step"] = int(env.env_timeline)
                break
        if terminations.get("job_done", False):
            break

    result = {
        "seed": seed,
        "fjsp_path": resolved_fjsp_path,
        "map_spec": resolved_map_spec,
        "allocator": allocator,
        "fixed_solver_id": fixed_solver_id,
        "initial_state_policy": {
            "solver_id": "fjsp.cp_sat",
            "time_limit_seconds": (
                initial_fjsp_time_limit_seconds
            ),
            "max_deterministic_time": (
                initial_fjsp_max_deterministic_time
            ),
            "num_workers": 1,
            "action_independent": True,
        },
        "target": deepcopy(target),
        "target_found": target is not None,
        "decision": None,
        "episode": None,
    }
    if target is None:
        result["status"] = "NO_ELIGIBLE_TARGET"
        result["result_hash"] = payload_sha256(result)
        return result

    event = {
        "type": "machine_breakdown",
        "machine_id": int(target["machine_id"]),
        "duration_steps": int(event_duration_steps),
        "reason": "online_meta_instance_development",
    }
    injection = env.exception_injector.inject_manual(
        env.pogema_env,
        env.env_timeline,
        event,
    )
    if injection.get("status") != "ok":
        raise RuntimeError(f"event injection failed: {injection}")

    if allocator == "keep_current":
        if fixed_solver_id is not None:
            raise ValueError(
                "keep_current does not accept fixed_solver_id"
            )
        option_budget_ms = max(probe_schedule_ms)
        keep_current_options = tuple(
            catalog.create_option(
                solver_id,
                budget_ms=option_budget_ms,
                metadata={
                    "role": "online_shadow_probe",
                    "experiment_id": (
                        f"online-instance-{allocator}-seed-{seed}"
                    ),
                },
            )
            for solver_id in catalog.solver_ids
        )
        available_actions = build_portfolio_meta_actions(
            keep_current_options,
            probe_schedule_ms,
        )
        decision = _keep_current_decision(
            env=env,
            coordinator=coordinator,
            event=event,
            available_actions=available_actions,
        )
    else:
        (
            sampler_factory,
            solver_ids,
            effective_schedule,
            effective_max_probes,
        ) = _allocator_config(
            allocator,
            fixed_solver_id,
            probe_schedule_ms,
            max_probes,
            total_wall_ms,
            commit_reserve_ms,
        )
        budget = OnlineMetaBudget(
            total_wall_ms=total_wall_ms,
            probe_budget_schedule_ms=effective_schedule,
            commit_reserve_ms=commit_reserve_ms,
            physical_step_period_ms=physical_step_ms,
            max_probes=effective_max_probes,
        )
        controller = OnlineFJSPMetaController(
            catalog=catalog,
            budget=budget,
            fallback_solver_id=(
                str(fixed_solver_id)
                if allocator == "fixed"
                else "fjsp.cp_sat"
            ),
            failure_cost=float(max_steps * 10),
            experiment_id=(
                f"online-instance-{allocator}-seed-{seed}"
            ),
            solver_ids=solver_ids,
            planning_seed_base=92_000_000 + seed * 100,
            sampler_factory=sampler_factory,
            minimum_informative_probe_ms=(
                minimum_informative_probe_ms
            ),
            execution_value_predictor=execution_value_predictor,
        )
        decision = controller.decide_and_commit(
            env=env,
            coordinator=coordinator,
            event=event,
        )

    observation = env.observe()
    while env.env_timeline < max_steps and not env.job_all_done():
        actions = coordinator.decide(observation)
        (
            observation,
            _rewards,
            terminations,
            _truncated,
            _step_info,
        ) = env.step(actions)
        if terminations.get("job_done", False):
            break

    completion_times = {
        str(int(job.job_id)): float(job.completion_time)
        for job in env.pogema_env.jobs
    }
    result.update(
        {
            "status": (
                "PASS"
                if (
                    decision["status"]
                    in {"activated", "kept_current_plan"}
                    and env.job_all_done()
                )
                else "FAIL"
            ),
            "event": event,
            "injection": injection,
            "decision": decision,
            "episode": {
                "done": bool(env.job_all_done()),
                "terminal_timeline": int(env.env_timeline),
                "completion_times": completion_times,
                "transport_audit": _transport_audit(
                    env,
                    coordinator,
                ),
                "plan_revisions": _compact_revisions(
                    coordinator
                ),
                "schedule_nervousness": (
                    coordinator.get_schedule_nervousness()
                ),
            },
        }
    )
    result["execution_value_outcome"] = build_execution_value_outcome(
        decision=decision,
        event_timeline=int(target["branch_step"]),
        terminal_timeline=int(env.env_timeline),
        episode_done=bool(env.job_all_done()),
        selection_policy=allocator,
    )
    result["result_hash"] = payload_sha256(result)
    return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run an online allocator on one dynamic FJSP instance"
        )
    )
    parser.add_argument("--fjsp-path", required=True)
    parser.add_argument("--map-spec", required=True)
    parser.add_argument(
        "--catalog-dir",
        type=Path,
        default=DEFAULT_CATALOG_DIR,
    )
    parser.add_argument(
        "--endpoint",
        action="append",
        required=True,
    )
    parser.add_argument(
        "--image-digest",
        action="append",
        required=True,
    )
    parser.add_argument(
        "--allocator",
        choices=(
            "fixed",
            "successive_halving",
            "mcts",
            "mcts_calibrated",
            "keep_current",
        ),
        required=True,
    )
    parser.add_argument("--fixed-solver-id")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--num-agv", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--min-event-step", type=int, default=100)
    parser.add_argument(
        "--event-duration-steps",
        type=int,
        default=30,
    )
    parser.add_argument(
        "--processing-time-preset",
        default="moderate_variance",
    )
    parser.add_argument(
        "--initial-fjsp-time-limit-seconds",
        type=float,
        default=5.0,
    )
    parser.add_argument(
        "--initial-fjsp-max-deterministic-time",
        type=float,
        default=0.1,
    )
    parser.add_argument("--total-wall-ms", type=int, default=4000)
    parser.add_argument(
        "--probe-schedule-ms",
        default="500,1000",
    )
    parser.add_argument("--max-probes", type=int)
    parser.add_argument("--commit-reserve-ms", type=int, default=500)
    parser.add_argument(
        "--physical-step-ms",
        type=float,
        default=1000.0,
    )
    parser.add_argument(
        "--minimum-informative-probe-ms",
        action="append",
        default=[],
    )
    parser.add_argument(
        "--execution-value-mode",
        choices=("off", "shadow", "active"),
        default="shadow",
    )
    parser.add_argument(
        "--execution-value-model",
        type=Path,
    )
    parser.add_argument("--require-pass", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    endpoints = _parse_assignments(args.endpoint, "endpoint")
    images = _parse_assignments(
        args.image_digest,
        "image-digest",
    )
    base_catalog = SolverCatalog.load_directory(
        args.catalog_dir,
        domain="fjsp",
    )
    if set(endpoints) != set(base_catalog.solver_ids):
        raise ValueError(
            "endpoints must exactly cover the FJSP catalog"
        )
    expected_images = {
        manifest.solver_id: manifest.image_digest
        for manifest in base_catalog.manifests
    }
    normalized_images = {
        solver_id: (
            value
            if value.startswith("sha256:")
            else f"sha256:{value}"
        )
        for solver_id, value in images.items()
    }
    if normalized_images != expected_images:
        raise ValueError(
            "runtime image digests do not match manifests"
        )
    catalog = SolverCatalog(
        replace(
            manifest,
            service_url=endpoints[manifest.solver_id].rstrip("/"),
        )
        for manifest in base_catalog.manifests
    )
    health_before = {
        solver_id: _health(endpoint)
        for solver_id, endpoint in endpoints.items()
    }
    if not all(item["passed"] for item in health_before.values()):
        raise RuntimeError("solver services are not quiescent")
    if args.execution_value_mode == "off":
        execution_value_predictor = None
    elif args.execution_value_model is None:
        if args.execution_value_mode == "active":
            raise ValueError(
                "active execution value requires a model"
            )
        execution_value_predictor = ExecutionValueFeatureCollector()
    else:
        execution_value_predictor = LinearExecutionValuePredictor.load(
            args.execution_value_model,
            allow_online_selection=(
                args.execution_value_mode == "active"
            ),
        )
        if (
            args.execution_value_mode == "active"
            and not execution_value_predictor.selection_authorized
        ):
            raise ValueError(
                "execution-value model is not authorized for active "
                "online selection"
            )

    started_at_ns = time.time_ns()
    minimum_informative_probe_ms = {
        solver_id: int(value)
        for solver_id, value in _parse_assignments(
            args.minimum_informative_probe_ms,
            "minimum-informative-probe-ms",
        ).items()
    }
    episode = run_instance_episode(
        catalog=catalog,
        endpoints=endpoints,
        fjsp_path=args.fjsp_path,
        map_spec=args.map_spec,
        seed=args.seed,
        num_agv=args.num_agv,
        max_steps=args.max_steps,
        min_event_step=args.min_event_step,
        event_duration_steps=args.event_duration_steps,
        processing_time_preset=args.processing_time_preset,
        allocator=args.allocator,
        fixed_solver_id=args.fixed_solver_id,
        total_wall_ms=args.total_wall_ms,
        probe_schedule_ms=_probe_schedule(
            args.probe_schedule_ms
        ),
        commit_reserve_ms=args.commit_reserve_ms,
        physical_step_ms=args.physical_step_ms,
        max_probes=args.max_probes,
        minimum_informative_probe_ms=(
            minimum_informative_probe_ms
        ),
        initial_fjsp_time_limit_seconds=(
            args.initial_fjsp_time_limit_seconds
        ),
        initial_fjsp_max_deterministic_time=(
            args.initial_fjsp_max_deterministic_time
        ),
        execution_value_predictor=execution_value_predictor,
    )
    health_after = {
        solver_id: _health(endpoint)
        for solver_id, endpoint in endpoints.items()
    }
    payload = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "status": (
            "PASS"
            if (
                episode["status"] == "PASS"
                and all(
                    item["passed"]
                    for item in health_after.values()
                )
            )
            else episode["status"]
        ),
        "development_only": True,
        "quality_claim_authorized": False,
        "execution_value": {
            "mode": args.execution_value_mode,
            "model_path": (
                None
                if args.execution_value_model is None
                else str(args.execution_value_model.resolve())
            ),
            "selection_authorized": bool(
                getattr(
                    execution_value_predictor,
                    "selection_authorized",
                    False,
                )
            ),
        },
        "base_catalog_hash": base_catalog.catalog_hash,
        "execution_catalog_hash": catalog.catalog_hash,
        "image_digests": normalized_images,
        "endpoints": endpoints,
        "started_at_unix_ns": started_at_ns,
        "completed_at_unix_ns": time.time_ns(),
        "health_before": health_before,
        "health_after": health_after,
        "episode": episode,
    }
    payload["artifact_hash"] = payload_sha256(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    summary = {
        "status": payload["status"],
        "allocator": args.allocator,
        "seed": args.seed,
        "target_found": episode["target_found"],
        "decision_status": (
            None
            if episode["decision"] is None
            else episode["decision"]["status"]
        ),
        "selected_solver_id": (
            None
            if episode["decision"] is None
            else episode["decision"].get("selected_solver_id")
        ),
        "selected_action_id": (
            None
            if episode["decision"] is None
            else episode["decision"].get("selected_action_id")
        ),
        "terminal_timeline": (
            None
            if episode["episode"] is None
            else episode["episode"]["terminal_timeline"]
        ),
        "artifact_hash": payload["artifact_hash"],
        "output": str(args.output.resolve()),
    }
    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    if args.require_pass and payload["status"] != "PASS":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
