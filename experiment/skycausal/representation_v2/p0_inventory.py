"""P0 raw-state inventory and contradiction-case audit."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
import pickle
from statistics import mean
from typing import Any, Mapping, Sequence

import numpy as np

from experiment.skycausal.phase7.integrity import atomic_json, semantic_value
from experiment.skycausal.phase76b.protocol import PHASE76B_DEFAULT_OUTPUT
from experiment.skycausal.phase77.protocol import PHASE77_DEFAULT_OUTPUT
from experiment.skycausal.representation_v2.protocol import (
    REPRESENTATION_V2_P0_CASE_COUNT,
    REPRESENTATION_V2_P0_OUTPUT,
    protocol_payload,
)
from experiment.skycausal.sequential.search_state import (
    RecipeRuntimeSnapshot,
)
from experiment.skycausal.solver_recipe import canonical_hash


ROOT_MANIFEST = PHASE76B_DEFAULT_OUTPUT / "phase76b_root_manifest.json"
PHASE77_NN = (
    PHASE77_DEFAULT_OUTPUT / "phase77_nearest_neighbor_analysis.json"
)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _hashed(payload: Mapping[str, Any]) -> dict[str, Any]:
    value = deepcopy(dict(payload))
    value["semantic_hash"] = canonical_hash(semantic_value(value))
    return value


def _entry(
    field_pattern: str,
    meaning: str,
    *,
    domain: str,
    source_object: str,
    source_time: str = "current_root",
    r0_use: str = "not_used",
    monitoring_use: str = "not_used",
    v2_destination: str,
    online_available: bool = True,
    uses_future: bool = False,
    status: str = "candidate_input",
    source_ref: str,
    observed: bool = True,
) -> dict[str, Any]:
    return {
        "field_pattern": field_pattern,
        "meaning": meaning,
        "domain": domain,
        "source_object": source_object,
        "source_time": source_time,
        "phase76b_r0_use": r0_use,
        "monitoring_state_feature_use": monitoring_use,
        "v2_destination": v2_destination,
        "online_available": online_available,
        "uses_future": uses_future,
        "derivation": (
            "counterfactual future or label derivation"
            if uses_future
            else (
                "deterministic current-state derivation"
                if field_pattern.startswith("derived ")
                else "direct snapshot/config field"
            )
        ),
        "input_status": status,
        "source_ref": source_ref,
        "observed_in_phase76b_root_artifact": observed,
    }


def inventory_rows() -> list[dict[str, Any]]:
    structure_ref = (
        "sky_executor/grid_factory/factory/Utils/structure.py"
    )
    assign_ref = "sky_executor/grid_factory/factory/assign_env.py"
    env_ref = (
        "sky_executor/grid_factory/factory/grid_factory_env.py"
    )
    runtime_ref = (
        "experiment/skycausal/sequential/search_state.py"
    )
    rows = [
        _entry(
            "env_snapshot.env_timeline",
            "Discrete physical simulation time.",
            domain="global",
            source_object="GridFactoryEnv",
            r0_use="not_used",
            monitoring_use="step/window boundary",
            v2_destination="global_context.timestamp_sim",
            source_ref=env_ref,
        ),
        _entry(
            "config.jobs.job_list[].{job_id,arrival_time,due_time,priority,name}",
            "Authoritative configured job identity, release, due, and priority metadata.",
            domain="production",
            source_object="Phase76B root config",
            source_time="static_instance",
            r0_use="aggregated release/due/priority distributions",
            v2_destination="production_graph.job_context",
            source_ref="experiment/skycausal/phase76b/contexts.py",
        ),
        _entry(
            "pogema_env.jobs[].{job_id,release,due,priority,request_id,name}",
            "Execution-layer job metadata; Phase 7.6B roots retain defaults rather than the configured values.",
            domain="production",
            source_object="Job",
            r0_use="not_used",
            v2_destination=(
                "source_consistency_validation; production_graph.job_context "
                "only after propagation is fixed"
            ),
            status="blocked_source_contract",
            source_ref=structure_ref,
        ),
        _entry(
            "pogema_env.jobs[].completion_time",
            "Observed completion timestamp for an already completed job.",
            domain="production",
            source_object="Job",
            r0_use="not_used",
            monitoring_use="jobs_completed/progress aggregate",
            v2_destination="production_graph.job_context",
            source_ref=structure_ref,
        ),
        _entry(
            "pogema_env.jobs[].ops[].{job_id,op_id}",
            "Operation identity within a job.",
            domain="production",
            source_object="Operation",
            r0_use="counts only",
            v2_destination="production_graph.operation_node.identity",
            source_ref=structure_ref,
        ),
        _entry(
            "pogema_env.jobs[].ops[].machine_options",
            "Eligible machine IDs for an operation.",
            domain="production",
            source_object="Operation",
            r0_use="compatibility aggregates",
            v2_destination="production_graph.operation_machine_edges",
            source_ref=structure_ref,
        ),
        _entry(
            "pogema_env.jobs[].ops[].machine_options_with_time",
            "Eligible machine and observable baseline processing-time pairs.",
            domain="production",
            source_object="Operation",
            r0_use="processing/load/compatibility aggregates",
            v2_destination=(
                "production_graph.operation_machine_edges.processing_time"
            ),
            source_ref=structure_ref,
        ),
        _entry(
            "pogema_env.jobs[].ops[].{release,due,priority,request_id}",
            "Execution-layer operation metadata; frozen initialization roots contain defaults.",
            domain="production",
            source_object="Operation",
            r0_use="not_used; R0 reads FormalWorkload job metadata",
            v2_destination=(
                "source_consistency_validation; operation metadata only "
                "after propagation is fixed"
            ),
            status="blocked_source_contract",
            source_ref=structure_ref,
        ),
        _entry(
            "pogema_env.jobs[].ops[].status",
            "Current PENDING/PROCESSING/FINISHED state.",
            domain="production",
            source_object="Operation",
            r0_use="not_used",
            monitoring_use="completed-operation count",
            v2_destination="production_graph.operation_node.status",
            source_ref=structure_ref,
        ),
        _entry(
            "pogema_env.jobs[].ops[].{assigned_machine,assigned_robot,assigned_node}",
            "Current operation assignment decisions.",
            domain="production",
            source_object="Operation",
            r0_use="not_used",
            v2_destination="production_graph.assignment_edges",
            source_ref=structure_ref,
        ),
        _entry(
            "pogema_env.jobs[].ops[].{proc_time,nominal_proc_time,sampled_proc_time}",
            "Current, nominal, and already sampled processing duration.",
            domain="production",
            source_object="Operation",
            r0_use="baseline option durations only",
            monitoring_use="remaining-work aggregate",
            v2_destination="production_graph.operation_node.duration_state",
            source_ref=structure_ref,
        ),
        _entry(
            "pogema_env.jobs[].ops[].processing_time_config",
            "Known processing-time distribution configuration.",
            domain="production",
            source_object="Operation",
            r0_use="not_used",
            v2_destination="production_graph.operation_node.known_uncertainty",
            source_ref=structure_ref,
        ),
        _entry(
            "pogema_env.jobs[].ops[].processing_time_distribution",
            "Distribution descriptor already selected by current execution.",
            domain="production",
            source_object="Operation",
            r0_use="not_used",
            v2_destination="production_graph.operation_node.known_uncertainty",
            source_ref=structure_ref,
        ),
        _entry(
            "pogema_env.jobs[].ops[].{created_at,arrive_machine_at,start_process_at,finish_process_at}",
            "Past/current operation event timestamps.",
            domain="production",
            source_object="Operation",
            r0_use="not_used",
            v2_destination="production_graph.operation_node.temporal_state",
            source_ref=structure_ref,
        ),
        _entry(
            "pogema_env.jobs[].ops[].{wait_for_machine_time,remaining_proc_time,accumulated_process_time,preemption_count}",
            "Current queueing, residual work, and preemption state.",
            domain="production",
            source_object="Operation",
            r0_use="not_used",
            monitoring_use="remaining-load aggregate only",
            v2_destination="production_graph.operation_node.execution_state",
            source_ref=structure_ref,
        ),
        _entry(
            "derived jobs[].ops[i] -> jobs[].ops[i+1]",
            "Direct within-job precedence relation.",
            domain="production",
            source_object="Job.ops ordering",
            r0_use="DAG depth/width/density aggregates",
            v2_destination="production_graph.precedence_edges",
            source_ref=structure_ref,
        ),
        _entry(
            "pogema_env.machines[].{id,location}",
            "Machine identity and physical access location.",
            domain="machine",
            source_object="Machine",
            r0_use="count and topology-distance aggregates",
            v2_destination="production_graph.machine_node",
            source_ref=structure_ref,
        ),
        _entry(
            "pogema_env.machines[].{status,repair_remaining,down_reason}",
            "Current machine availability and repair state.",
            domain="machine",
            source_object="Machine",
            r0_use="not_used",
            monitoring_use="healthy/idle ratios",
            v2_destination="production_graph.machine_node.availability",
            source_ref=structure_ref,
        ),
        _entry(
            "pogema_env.machines[].current_op",
            "Operation currently executing on the machine.",
            domain="machine",
            source_object="Machine",
            r0_use="not_used",
            monitoring_use="current remaining load aggregate",
            v2_destination="production_graph.current_assignment_edge",
            source_ref=structure_ref,
        ),
        _entry(
            "pogema_env.machines[].input_queue[]",
            "Ordered operation queue at each machine.",
            domain="machine",
            source_object="Machine",
            r0_use="not_used",
            monitoring_use="queue length/work aggregate",
            v2_destination="production_graph.machine_queue_edges",
            source_ref=structure_ref,
        ),
        _entry(
            "pogema_env.machines[].{suspended_ops,urgent_reservations}",
            "Paused operations and urgent operation reservations.",
            domain="machine",
            source_object="Machine",
            r0_use="not_used",
            v2_destination="production_graph.machine_node.control_state",
            source_ref=structure_ref,
        ),
        _entry(
            "pogema_env.machines[].{total_work_time,processed_ops_count,history_ops}",
            "Past machine activity counters and execution history.",
            domain="machine",
            source_object="Machine",
            r0_use="not_used",
            monitoring_use="utilization/progress aggregates",
            v2_destination="temporal_context.machine_history",
            source_ref=structure_ref,
        ),
        _entry(
            "pogema_env.machine_process_time[machine_id]",
            "Elapsed processing time for each active machine.",
            domain="machine",
            source_object="PogemaLifeLongWithAssign",
            r0_use="not_used",
            monitoring_use="current remaining work aggregate",
            v2_destination="production_graph.machine_node.remaining_busy_time",
            source_ref=assign_ref,
        ),
        _entry(
            "pogema_env.{pending_transfers,buffered_tasks,transfers_to_assign,active_transfers}[]",
            "Current transfer-task populations at each lifecycle stage.",
            domain="transport",
            source_object="PogemaLifeLongWithAssign",
            r0_use="estimated demand aggregate from static workload only",
            monitoring_use="population counts",
            v2_destination="transport_graph.transfer_task_nodes",
            source_ref=assign_ref,
        ),
        _entry(
            "RoutingTask.{task_id,job_id,op_id}",
            "Transfer identity and production-operation link.",
            domain="transport",
            source_object="RoutingTask",
            r0_use="not_used",
            v2_destination="transport_graph.task_operation_edges",
            source_ref=structure_ref,
        ),
        _entry(
            "RoutingTask.{source,destination,candidate_machines,current_goal}",
            "Current origin, target, candidates, and active pickup/dropoff goal.",
            domain="transport",
            source_object="RoutingTask",
            r0_use="static source-destination distance aggregates only",
            v2_destination="transport_graph.task_machine_edges",
            source_ref=structure_ref,
        ),
        _entry(
            "RoutingTask.{ready_time,priority,request_id}",
            "Known task release and priority metadata.",
            domain="transport",
            source_object="RoutingTask",
            r0_use="not_used",
            v2_destination="transport_graph.transfer_task_node",
            source_ref=structure_ref,
        ),
        _entry(
            "RoutingTask.{create_time,assign_time,pickup_time,finish_time}",
            "Past/current transfer lifecycle timestamps.",
            domain="transport",
            source_object="RoutingTask",
            r0_use="not_used",
            monitoring_use="latency aggregates",
            v2_destination="transport_graph.transfer_task_node.temporal_state",
            source_ref=structure_ref,
        ),
        _entry(
            "RoutingTask.{assigned_from,assigned_agent_id,pickup_at,is_loaded}",
            "Current AGV assignment, pickup location, and load state.",
            domain="transport",
            source_object="RoutingTask",
            r0_use="not_used",
            v2_destination="transport_graph.task_agv_edges",
            source_ref=structure_ref,
        ),
        _entry(
            "pogema_env.grid_state.positions_xy[]",
            "Current physical AGV positions.",
            domain="agv_mapf",
            source_object="Pogema Grid",
            r0_use="not_used",
            monitoring_use="movement/utilization aggregates",
            v2_destination="agv_nodes.current_vertex",
            source_ref=assign_ref,
        ),
        _entry(
            "pogema_env.grid_state.finishes_xy[]",
            "Current observation-layer AGV target positions.",
            domain="agv_mapf",
            source_object="Pogema Grid",
            r0_use="not_used",
            v2_destination="agv_nodes.observation_goal_vertex",
            source_ref=assign_ref,
        ),
        _entry(
            "pogema_env.grid_state.{is_active,was_on_goal}",
            "Current active-mask and previous goal occupancy state.",
            domain="agv_mapf",
            source_object="PogemaLifeLongWithAssign",
            r0_use="not_used",
            v2_destination="agv_nodes.activity_state",
            source_ref=assign_ref,
        ),
        _entry(
            "pogema_env.{agv_current_task,agv_finished_tasks}",
            "Current and completed transfer tasks per AGV.",
            domain="agv_mapf",
            source_object="PogemaLifeLongWithAssign",
            r0_use="not_used",
            monitoring_use="task/load flag and completed-transfer aggregates",
            v2_destination="transport_graph.task_agv_edges",
            source_ref=assign_ref,
        ),
        _entry(
            "pogema_env.{agv_status,agv_repair_remaining,agv_down_reason}",
            "Current AGV availability and repair state.",
            domain="agv_mapf",
            source_object="PogemaLifeLongWithAssign",
            r0_use="not_used",
            monitoring_use="agent status",
            v2_destination="agv_nodes.availability",
            source_ref=assign_ref,
        ),
        _entry(
            "pogema_env.agv_stats[agent_id].{dist,loaded,empty,idle}",
            "Past AGV movement/load/idle counters.",
            domain="agv_mapf",
            source_object="PogemaLifeLongWithAssign",
            r0_use="not_used",
            monitoring_use="movement/utilization aggregates",
            v2_destination="temporal_context.agv_history",
            source_ref=assign_ref,
        ),
        _entry(
            "pogema_env.grid_state.obstacles",
            "Current traversability grid including current obstacle state.",
            domain="map",
            source_object="Pogema Grid",
            r0_use="static topology aggregates",
            v2_destination="map_graph.adjacency_and_current_blocks",
            source_ref=assign_ref,
        ),
        _entry(
            "config.topology.{gridWidth,gridHeight,zones,machines,waypoints}",
            "Static map and machine-placement configuration.",
            domain="map",
            source_object="Phase76B root config",
            source_time="static_instance",
            r0_use="topology and transport aggregates",
            v2_destination="map_graph.static_cache",
            source_ref="experiment/skycausal/phase76b/contexts.py",
        ),
        _entry(
            "derived map vertex degree/cut_vertex/dead_end/corridor_id",
            "Deterministic topology descriptors from the current static map.",
            domain="map",
            source_object="obstacle grid",
            source_time="derived_current",
            r0_use="density/corridor/betweenness aggregates only",
            v2_destination="map_graph.vertex_features",
            source_ref="experiment/skycausal/phase76/features.py",
            observed=False,
        ),
        _entry(
            "runtime_snapshot.mapf_state...{_paths,_assigned_goals,_active_mask,_expected_positions}",
            "Current stateful MAPF plan, assigned goals, mask, and expected positions.",
            domain="mapf_runtime",
            source_object="RecipeRuntimeSnapshot.mapf_state",
            r0_use="not_used",
            v2_destination="agv_nodes.current_plan_context",
            source_ref=(
                "sky_executor/grid_factory/factory/Component/"
                "RouteSolver/reservation_astar_solver.py"
            ),
        ),
        _entry(
            "derived deterministic shortest paths(current_position,current_goal,current_map)",
            "Current-state reference paths without realized future information.",
            domain="mapf_runtime",
            source_object="current snapshot",
            source_time="derived_current",
            r0_use="not_used",
            v2_destination="agv_nodes.reference_path_tokens",
            source_ref=(
                "sky_executor/grid_factory/factory/Component/"
                "RouteSolver/http_solver/http_route_solver.py"
            ),
            observed=False,
        ),
        _entry(
            "derived conflict/following edges from current reference paths",
            "Current potential overlap, conflict, and following relations.",
            domain="mapf_runtime",
            source_object="current reference paths",
            source_time="derived_current",
            r0_use="not_used",
            v2_destination="mapf_interaction_graph.edges",
            source_ref="Representation V2 specification",
            observed=False,
        ),
        _entry(
            "runtime_snapshot.{recipe_id,recipe_hash}",
            "Current active solver recipe identity.",
            domain="control",
            source_object="RecipeRuntimeSnapshot",
            r0_use="not_used",
            monitoring_use="not part of Phase76B R0",
            v2_destination="control_context.current_solver",
            source_ref=runtime_ref,
        ),
        _entry(
            "runtime_snapshot.fjsp_state.solver_state.{initialized,fixed_plan,transfer_requests,time_stamp,task_idx,plan_revision_ledger}",
            "Warm FJSP solver plan and revision state.",
            domain="control",
            source_object="RecipeRuntimeSnapshot.fjsp_state",
            r0_use="not_used",
            v2_destination="control_context.fjsp_runtime",
            source_ref=runtime_ref,
        ),
        _entry(
            "runtime_snapshot.mapf_state...{query_count,failure_count,plan_count,last_plan_length,_steps_since_replan}",
            "Stateful MAPF replan, failure, plan, and continuity counters.",
            domain="control",
            source_object="RecipeRuntimeSnapshot.mapf_state",
            r0_use="not_used",
            monitoring_use="windowed solver aggregates in separate monitor path",
            v2_destination="control_context.mapf_runtime",
            source_ref=runtime_ref,
        ),
        _entry(
            "runtime_snapshot.mapf_state...{fallback_count,planning_failure_count,no_path_count,last_no_path_agents}",
            "Current fallback/failure/liveness state.",
            domain="control",
            source_object="RecipeRuntimeSnapshot.mapf_state",
            r0_use="not_used",
            monitoring_use="fallback/failure aggregates",
            v2_destination="control_context.failure_state",
            source_ref=runtime_ref,
        ),
        _entry(
            "env_snapshot.metrics_hub.{step,prev_positions,history,ideal_makespan}",
            "Past and current metrics history available at the decision point.",
            domain="history",
            source_object="MetricsHub",
            source_time="past_and_current",
            r0_use="not_used",
            monitoring_use="progress/congestion window aggregates",
            v2_destination="temporal_context.metrics_history",
            source_ref=env_ref,
        ),
        _entry(
            "env_snapshot.animation_history",
            "Past rendered agent states retained by the environment.",
            domain="history",
            source_object="AnimationMonitor",
            source_time="past_and_current",
            r0_use="not_used",
            v2_destination="temporal_context.positions_if_semantically_validated",
            source_ref=env_ref,
        ),
        _entry(
            "pogema_env.{last_events,event_metrics,active_exception_obstacles}",
            "Events already observed and currently active disruptions.",
            domain="events",
            source_object="PogemaLifeLongWithAssign",
            source_time="past_and_current",
            r0_use="not_used",
            monitoring_use="event-window aggregates",
            v2_destination="global_context.current_event_state",
            source_ref=assign_ref,
        ),
        _entry(
            "env_snapshot.{python_random_state,numpy_random_state}",
            "Replay RNG state, not a physical semantic variable.",
            domain="infrastructure",
            source_object="snapshot infrastructure",
            r0_use="not_used",
            v2_destination="none",
            online_available=False,
            status="forbidden_infrastructure",
            source_ref=env_ref,
        ),
        _entry(
            "pogema_env.grid_state.{grid_rng_state,random_generator_states,action_sampler_rng_state}",
            "Replay RNG state, not a physical semantic variable.",
            domain="infrastructure",
            source_object="snapshot infrastructure",
            r0_use="not_used",
            v2_destination="none",
            online_available=False,
            status="forbidden_infrastructure",
            source_ref=assign_ref,
        ),
        _entry(
            "runtime telemetry {query_time_seconds,solver_runtime_ms_total,wall_time,perf_counter}",
            "Machine/OS-dependent compute telemetry.",
            domain="telemetry",
            source_object="solver runtime",
            r0_use="not_used",
            v2_destination="cost_telemetry_only",
            status="forbidden_telemetry",
            source_ref=runtime_ref,
        ),
        _entry(
            "ExogenousTape.{exception_events,processing_times}",
            "Counterfactual future disturbances and realized future durations.",
            domain="future_label",
            source_object="ExogenousTape",
            source_time="future",
            r0_use="forbidden",
            v2_destination="label_evaluation_only",
            online_available=False,
            uses_future=True,
            status="forbidden_future",
            source_ref=(
                "sky_executor/grid_factory/factory/snapshot.py"
            ),
            observed=False,
        ),
        _entry(
            "action_outcomes[].{evaluation_cost,terminal_status,simulated_steps}",
            "Counterfactual branch outcome used to define Q labels.",
            domain="future_label",
            source_object="Phase76B outcomes",
            source_time="future",
            r0_use="label_side_only",
            v2_destination="label_side_only",
            online_available=False,
            uses_future=True,
            status="forbidden_future",
            source_ref="experiment/skycausal/phase76b/runner.py",
            observed=False,
        ),
        _entry(
            "{expected_q_action,oracle_headroom,practical_optimal_set}",
            "Derived oracle labels and opportunity diagnostics.",
            domain="future_label",
            source_object="Phase76B/77 analysis",
            source_time="future",
            r0_use="label_side_only",
            v2_destination="label_side_only",
            online_available=False,
            uses_future=True,
            status="forbidden_future",
            source_ref="experiment/skycausal/phase77/analysis.py",
            observed=False,
        ),
    ]
    return rows


def _root_rows() -> list[dict[str, Any]]:
    manifest = _load_json(ROOT_MANIFEST)
    rows = [
        row
        for row in manifest["rows"]
        if row["population_split"] == "development"
    ]
    rows.sort(key=lambda row: int(row["context_index"]))
    if len(rows) != 180:
        raise ValueError("Representation V2 P0 requires 180 development roots")
    return rows


def _root_artifact(row: Mapping[str, Any]) -> dict[str, Any]:
    path = PHASE76B_DEFAULT_OUTPUT / str(row["root_artifact_path"])
    if _sha256(path) != row["root_artifact_sha256"]:
        raise ValueError(f"root artifact SHA drift: {path}")
    value = pickle.loads(path.read_bytes())
    if value["context_identity"]["context_id"] != row["context_id"]:
        raise ValueError(f"root identity mismatch: {path}")
    return value


def _is_active_values(value: Any) -> list[bool]:
    if isinstance(value, Mapping):
        return [bool(item) for _, item in sorted(value.items())]
    return [bool(item) for item in value]


def _recursive_nonempty_key(value: Any, keys: set[str]) -> int:
    if isinstance(value, Mapping):
        total = 0
        for key, item in value.items():
            if str(key) in keys and item:
                total += 1
            total += _recursive_nonempty_key(item, keys)
        return total
    if isinstance(value, (list, tuple)):
        return sum(_recursive_nonempty_key(item, keys) for item in value)
    if hasattr(value, "__dict__"):
        return _recursive_nonempty_key(vars(value), keys)
    return 0


def _operation_rows(pogema: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for job in sorted(pogema["jobs"], key=lambda item: int(item.job_id)):
        for operation in sorted(job.ops, key=lambda item: int(item.op_id)):
            options = sorted(
                (
                    int(machine_id),
                    float(processing_time),
                )
                for machine_id, processing_time in (
                    operation.machine_options_with_time or ()
                )
            )
            rows.append(
                {
                    "job_id": int(operation.job_id),
                    "op_id": int(operation.op_id),
                    "status": str(operation.status),
                    "machine_options_with_time": [
                        [machine_id, processing_time]
                        for machine_id, processing_time in options
                    ],
                    "assigned_machine": operation.assigned_machine,
                    "assigned_robot": operation.assigned_robot,
                    "remaining_proc_time": operation.remaining_proc_time,
                    "preemption_count": int(operation.preemption_count),
                }
            )
    return rows


def _config_job_rows(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for job in sorted(
        config["jobs"]["job_list"],
        key=lambda item: int(item["job_id"]),
    ):
        rows.append(
            {
                "job_id": int(job["job_id"]),
                "release": float(job.get("arrival_time", 0.0)),
                "due": (
                    float(job["due_time"])
                    if job.get("due_time") is not None
                    else None
                ),
                "priority": int(job.get("priority", 0)),
                "operation_count": len(job["operations"]),
            }
        )
    return rows


def _config_operation_rows(
    config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    for job in sorted(
        config["jobs"]["job_list"],
        key=lambda item: int(item["job_id"]),
    ):
        for op_id, operation in enumerate(job["operations"]):
            options = sorted(
                (
                    int(machine_id),
                    float(processing_time),
                )
                for machine_id, processing_time in operation[
                    "machine_options_with_time"
                ]
            )
            rows.append(
                {
                    "job_id": int(job["job_id"]),
                    "op_id": int(op_id),
                    "machine_options_with_time": [
                        [machine_id, processing_time]
                        for machine_id, processing_time in options
                    ],
                }
            )
    return rows


def _configured_production_summary(
    config: Mapping[str, Any],
) -> dict[str, Any]:
    jobs = _config_job_rows(config)
    operations = _config_operation_rows(config)
    precedence = [
        [job["job_id"], op_id, op_id + 1]
        for job in jobs
        for op_id in range(job["operation_count"] - 1)
    ]
    eligibility = [
        [row["job_id"], row["op_id"], machine_id]
        for row in operations
        for machine_id, _ in row["machine_options_with_time"]
    ]
    processing = [
        [row["job_id"], row["op_id"], machine_id, processing_time]
        for row in operations
        for machine_id, processing_time in row[
            "machine_options_with_time"
        ]
    ]
    return {
        "job_count": len(jobs),
        "operation_count": len(operations),
        "jobs": jobs,
        "precedence_edge_count": len(precedence),
        "precedence_edges_hash": canonical_hash(precedence),
        "eligibility_edge_count": len(eligibility),
        "eligibility_edges_hash": canonical_hash(eligibility),
        "processing_edge_count": len(processing),
        "processing_values_hash": canonical_hash(processing),
        "processing_time_mean": mean(item[3] for item in processing),
        "processing_time_min": min(item[3] for item in processing),
        "processing_time_max": max(item[3] for item in processing),
    }


def _config_runtime_metadata_consistency(
    config: Mapping[str, Any],
    pogema: Mapping[str, Any],
) -> dict[str, Any]:
    configured = {
        item["job_id"]: item for item in _config_job_rows(config)
    }
    runtime = {
        int(job.job_id): {
            "release": float(job.release),
            "due": float(job.due) if job.due is not None else None,
            "priority": int(job.priority),
        }
        for job in pogema["jobs"]
    }
    mismatch_counts = {"release": 0, "due": 0, "priority": 0}
    for job_id, expected in configured.items():
        observed = runtime[job_id]
        for field in mismatch_counts:
            mismatch_counts[field] += expected[field] != observed[field]
    return {
        "job_count_match": set(configured) == set(runtime),
        "job_field_mismatch_counts": mismatch_counts,
        "any_job_metadata_mismatch": any(mismatch_counts.values()),
    }


def _static_production_summary(
    pogema: Mapping[str, Any],
) -> dict[str, Any]:
    operations = _operation_rows(pogema)
    jobs = []
    for job in sorted(pogema["jobs"], key=lambda item: int(item.job_id)):
        jobs.append(
            {
                "job_id": int(job.job_id),
                "release": float(job.release),
                "due": float(job.due) if job.due is not None else None,
                "priority": int(job.priority),
                "operation_count": len(job.ops),
            }
        )
    precedence = [
        [int(job.job_id), int(left.op_id), int(right.op_id)]
        for job in sorted(pogema["jobs"], key=lambda item: int(item.job_id))
        for left, right in zip(job.ops, job.ops[1:])
    ]
    eligibility = [
        [row["job_id"], row["op_id"], machine_id]
        for row in operations
        for machine_id, _ in row["machine_options_with_time"]
    ]
    processing = [
        [
            row["job_id"],
            row["op_id"],
            machine_id,
            processing_time,
        ]
        for row in operations
        for machine_id, processing_time in row[
            "machine_options_with_time"
        ]
    ]
    return {
        "job_count": len(jobs),
        "operation_count": len(operations),
        "jobs": jobs,
        "precedence_edge_count": len(precedence),
        "precedence_edges_hash": canonical_hash(precedence),
        "eligibility_edge_count": len(eligibility),
        "eligibility_edges_hash": canonical_hash(eligibility),
        "processing_edge_count": len(processing),
        "processing_values_hash": canonical_hash(processing),
        "processing_time_mean": mean(item[3] for item in processing),
        "processing_time_min": min(item[3] for item in processing),
        "processing_time_max": max(item[3] for item in processing),
        "operation_status_counts": dict(
            sorted(Counter(row["status"] for row in operations).items())
        ),
    }


def _dynamic_summary(
    artifact: Mapping[str, Any],
) -> dict[str, Any]:
    root_state = artifact["root_state"]
    env = root_state["env_snapshot"]
    pogema = env["pogema_env"]
    grid = pogema["grid_state"]
    runtime = RecipeRuntimeSnapshot.from_artifact(
        root_state["runtime_snapshot"]
    )
    machine_rows = [
        {
            "machine_id": int(machine.id),
            "status": str(machine.status),
            "current_operation": (
                [int(machine.current_op.job_id), int(machine.current_op.op_id)]
                if machine.current_op is not None
                else None
            ),
            "queue_length": len(machine.input_queue),
            "suspended_count": len(machine.suspended_ops),
            "repair_remaining": int(machine.repair_remaining),
        }
        for machine in sorted(
            pogema["machines"],
            key=lambda item: int(item.id),
        )
    ]
    return {
        "env_timeline": int(env["env_timeline"]),
        "machine_state_hash": canonical_hash(machine_rows),
        "active_machine_count": len(pogema["activated_machines"]),
        "pending_transfer_count": len(pogema["pending_transfers"]),
        "buffered_transfer_count": len(pogema["buffered_tasks"]),
        "unassigned_transfer_count": len(pogema["transfers_to_assign"]),
        "active_transfer_count": len(pogema["active_transfers"]),
        "agv_current_task_count": sum(
            item is not None for item in pogema["agv_current_task"]
        ),
        "agv_positions": [
            [int(position[0]), int(position[1])]
            for position in grid["positions_xy"]
        ],
        "agv_goals": [
            [int(position[0]), int(position[1])]
            for position in grid["finishes_xy"]
        ],
        "active_agent_count": sum(_is_active_values(grid["is_active"])),
        "agv_status": list(pogema["agv_status"]),
        "obstacle_hash": canonical_hash(
            np.asarray(grid["obstacles"], dtype=int).tolist()
        ),
        "obstacle_count": int(
            np.count_nonzero(np.asarray(grid["obstacles"]))
        ),
        "current_path_container_count": _recursive_nonempty_key(
            root_state["runtime_snapshot"],
            {"_paths", "current_paths"},
        ),
        "runtime_semantic_hash": runtime.digest,
        "active_recipe_id": runtime.recipe_id,
    }


def _root_summary(
    row: Mapping[str, Any],
    artifact: Mapping[str, Any],
) -> dict[str, Any]:
    pogema = artifact["root_state"]["env_snapshot"]["pogema_env"]
    configured = _configured_production_summary(artifact["config"])
    runtime_production = _static_production_summary(pogema)
    dynamic = _dynamic_summary(artifact)
    machine_positions = [
        [int(machine.location[0]), int(machine.location[1])]
        for machine in sorted(
            pogema["machines"],
            key=lambda item: int(item.id),
        )
    ]
    return {
        "root_id": row["context_id"],
        "workload_family": row["workload_family"],
        "topology_family": row["topology_family"],
        "workload_structure_hash": row["workload_structure_hash"],
        "topology_hash": row["topology_hash"],
        "feature_hash": row["feature_hash"],
        "physical_snapshot_hash": row["physical_snapshot_hash"],
        "machine_positions": machine_positions,
        "configured_production": configured,
        "runtime_production": runtime_production,
        "source_consistency": _config_runtime_metadata_consistency(
            artifact["config"],
            pogema,
        ),
        "dynamic_state": dynamic,
    }


def _inventory_facts(
    roots: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    timelines = Counter(
        item["dynamic_state"]["env_timeline"] for item in roots
    )
    return {
        "root_count": len(roots),
        "unique_workload_structure_count": len(
            {item["workload_structure_hash"] for item in roots}
        ),
        "unique_physical_snapshot_count": len(
            {item["physical_snapshot_hash"] for item in roots}
        ),
        "unique_feature_hash_count": len(
            {item["feature_hash"] for item in roots}
        ),
        "unique_topology_count": len(
            {item["topology_hash"] for item in roots}
        ),
        "unique_obstacle_grid_count": len(
            {
                item["dynamic_state"]["obstacle_hash"]
                for item in roots
            }
        ),
        "unique_initial_agv_layout_count": len(
            {
                canonical_hash(
                    item["dynamic_state"]["agv_positions"]
                )
                for item in roots
            }
        ),
        "unique_runtime_semantic_state_count": len(
            {
                item["dynamic_state"]["runtime_semantic_hash"]
                for item in roots
            }
        ),
        "timeline_counts": {
            str(key): value for key, value in sorted(timelines.items())
        },
        "all_machines_idle": all(
            item["dynamic_state"]["active_machine_count"] == 0
            for item in roots
        ),
        "all_operations_pending": all(
            item["runtime_production"]["operation_status_counts"]
            == {"PENDING": item["runtime_production"]["operation_count"]}
            for item in roots
        ),
        "all_transfer_sets_empty": all(
            sum(
                item["dynamic_state"][key]
                for key in (
                    "pending_transfer_count",
                    "buffered_transfer_count",
                    "unassigned_transfer_count",
                    "active_transfer_count",
                )
            )
            == 0
            for item in roots
        ),
        "all_agvs_taskless": all(
            item["dynamic_state"]["agv_current_task_count"] == 0
            for item in roots
        ),
        "all_current_paths_absent": all(
            item["dynamic_state"]["current_path_container_count"] == 0
            for item in roots
        ),
        "root_count_with_config_runtime_job_metadata_mismatch": sum(
            item["source_consistency"]["any_job_metadata_mismatch"]
            for item in roots
        ),
        "config_runtime_job_field_mismatch_counts": {
            field: sum(
                item["source_consistency"]["job_field_mismatch_counts"][
                    field
                ]
                for item in roots
            )
            for field in ("release", "due", "priority")
        },
        "configured_runtime_processing_matrix_match_count": sum(
            item["configured_production"]["processing_values_hash"]
            == item["runtime_production"]["processing_values_hash"]
            for item in roots
        ),
    }


def build_state_inventory() -> dict[str, Any]:
    root_rows = _root_rows()
    root_summaries = [
        _root_summary(row, _root_artifact(row)) for row in root_rows
    ]
    rows = inventory_rows()
    forbidden_future = [
        item for item in rows if item["uses_future"]
    ]
    admitted = [
        item
        for item in rows
        if item["input_status"] == "candidate_input"
    ]
    if any(item["uses_future"] for item in admitted):
        raise ValueError("future field entered the candidate input inventory")
    facts = _inventory_facts(root_summaries)
    return _hashed(
        {
            "schema_version": "skycausal.representation-v2-state-inventory.v1",
            "protocol_fingerprint": protocol_payload()[
                "protocol_fingerprint"
            ],
            "source_population": "Phase 7.6B development roots only",
            "simulator_transition_calls": 0,
            "field_pattern_count": len(rows),
            "candidate_input_pattern_count": len(admitted),
            "forbidden_future_pattern_count": len(forbidden_future),
            "facts": facts,
            "critical_boundary": {
                "phase76b_r0_is_static": True,
                "phase76b_r0_source": (
                    "FormalWorkload + FormalTopology, not env snapshot"
                ),
                "monitoring_state_feature_is_distinct": True,
                "roots_are_episode_initialization": (
                    facts["timeline_counts"] == {"0": len(root_summaries)}
                ),
                "path_interaction_observable_in_existing_roots": False,
                "temporal_aliasing_observable_in_existing_roots": False,
                "configured_job_metadata_is_authoritative": True,
                "runtime_job_metadata_propagation_complete": (
                    facts[
                        "root_count_with_config_runtime_job_metadata_mismatch"
                    ]
                    == 0
                ),
                "p1_requires_metadata_source_reconciliation": (
                    facts[
                        "root_count_with_config_runtime_job_metadata_mismatch"
                    ]
                    > 0
                ),
            },
            "rows": rows,
        }
    )


def build_feature_manifest() -> dict[str, Any]:
    rows = inventory_rows()
    candidate = [
        item for item in rows if item["input_status"] == "candidate_input"
    ]
    blocked = [
        item
        for item in rows
        if item["input_status"] == "blocked_source_contract"
    ]
    forbidden = [
        item
        for item in rows
        if item["input_status"].startswith("forbidden_")
    ]
    violations = [
        item["field_pattern"]
        for item in candidate
        if item["uses_future"] or not item["online_available"]
    ]
    if violations:
        raise ValueError(f"future firewall violations: {violations}")
    return _hashed(
        {
            "schema_version": (
                "skycausal.representation-v2-feature-manifest.v1"
            ),
            "protocol_fingerprint": protocol_payload()[
                "protocol_fingerprint"
            ],
            "principle": "future_may_define_label_but_may_not_define_input",
            "candidate_input_pattern_count": len(candidate),
            "blocked_source_contract_pattern_count": len(blocked),
            "forbidden_pattern_count": len(forbidden),
            "firewall_violation_count": 0,
            "candidate_inputs": candidate,
            "blocked_source_contract": blocked,
            "forbidden_inputs": forbidden,
            "label_side_only": [
                item
                for item in forbidden
                if item["input_status"] == "forbidden_future"
            ],
        }
    )


def _canonical_contradiction_pair(
    row: Mapping[str, Any],
) -> dict[str, Any]:
    anchor = str(row["anchor_root_id"])
    neighbor = str(row["neighbor_root_id"])
    if anchor < neighbor:
        left_id, right_id = anchor, neighbor
        left_action = row["anchor_action"]
        right_action = row["neighbor_action"]
        left_regret = row["cross_policy_regret"]
        right_regret = row["reverse_cross_policy_regret"]
    else:
        left_id, right_id = neighbor, anchor
        left_action = row["neighbor_action"]
        right_action = row["anchor_action"]
        left_regret = row["reverse_cross_policy_regret"]
        right_regret = row["cross_policy_regret"]
    return {
        "left_root_id": left_id,
        "right_root_id": right_id,
        "feature_distance": float(row["feature_distance"]),
        "left_action": str(left_action),
        "right_action": str(right_action),
        "left_cross_policy_regret": float(left_regret),
        "right_cross_policy_regret": float(right_regret),
        "bidirectional_cross_policy_regret": float(
            left_regret + right_regret
        ),
        "contradiction_1pct": True,
        "contradiction_3pct": bool(row["contradiction"]["0.03"]),
    }


def _select_contradiction_pairs(
    nearest_neighbor_report: Mapping[str, Any],
    *,
    count: int = REPRESENTATION_V2_P0_CASE_COUNT,
) -> list[dict[str, Any]]:
    unique: dict[tuple[str, str], dict[str, Any]] = {}
    for row in nearest_neighbor_report["pairs"]:
        if not row["contradiction"]["0.01"]:
            continue
        candidate = _canonical_contradiction_pair(row)
        key = (
            candidate["left_root_id"],
            candidate["right_root_id"],
        )
        previous = unique.get(key)
        if previous is not None:
            stable_fields = (
                "feature_distance",
                "left_cross_policy_regret",
                "right_cross_policy_regret",
            )
            if any(
                not math.isclose(
                    float(previous[field]),
                    float(candidate[field]),
                    rel_tol=0.0,
                    abs_tol=1e-12,
                )
                for field in stable_fields
            ):
                raise ValueError(f"directed pair disagreement: {key}")
            continue
        unique[key] = candidate
    selected = sorted(
        unique.values(),
        key=lambda item: (
            item["feature_distance"],
            -item["bidirectional_cross_policy_regret"],
            item["left_root_id"],
            item["right_root_id"],
        ),
    )[:count]
    if len(selected) != count:
        raise ValueError(
            f"expected {count} contradiction pairs, found {len(selected)}"
        )
    return selected


def _processing_map(
    artifact: Mapping[str, Any],
) -> dict[tuple[int, int, int], float]:
    return {
        (row["job_id"], row["op_id"], machine_id): processing_time
        for row in _config_operation_rows(artifact["config"])
        for machine_id, processing_time in row[
            "machine_options_with_time"
        ]
    }


def _job_metadata_map(
    artifact: Mapping[str, Any],
) -> dict[int, dict[str, Any]]:
    return {
        row["job_id"]: {
            key: row[key] for key in ("release", "due", "priority")
        }
        for row in _config_job_rows(artifact["config"])
    }


def _pair_case(
    pair: Mapping[str, Any],
    root_rows: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    left_row = root_rows[pair["left_root_id"]]
    right_row = root_rows[pair["right_root_id"]]
    left_artifact = _root_artifact(left_row)
    right_artifact = _root_artifact(right_row)
    left = _root_summary(left_row, left_artifact)
    right = _root_summary(right_row, right_artifact)

    left_processing = _processing_map(left_artifact)
    right_processing = _processing_map(right_artifact)
    processing_keys = sorted(set(left_processing) | set(right_processing))
    processing_deltas = []
    for key in processing_keys:
        left_value = left_processing.get(key)
        right_value = right_processing.get(key)
        if left_value == right_value:
            continue
        processing_deltas.append(
            {
                "job_id": key[0],
                "op_id": key[1],
                "machine_id": key[2],
                "left": left_value,
                "right": right_value,
                "delta_right_minus_left": (
                    None
                    if left_value is None or right_value is None
                    else right_value - left_value
                ),
            }
        )

    left_jobs = _job_metadata_map(left_artifact)
    right_jobs = _job_metadata_map(right_artifact)
    metadata_deltas = []
    for job_id in sorted(set(left_jobs) | set(right_jobs)):
        left_metadata = left_jobs.get(job_id, {})
        right_metadata = right_jobs.get(job_id, {})
        changed = {
            field: {
                "left": left_metadata.get(field),
                "right": right_metadata.get(field),
            }
            for field in ("release", "due", "priority")
            if left_metadata.get(field) != right_metadata.get(field)
        }
        if changed:
            metadata_deltas.append(
                {"job_id": job_id, "changed_fields": changed}
            )

    left_dynamic = left["dynamic_state"]
    right_dynamic = right["dynamic_state"]
    dynamic_physical_fields = (
        "env_timeline",
        "machine_state_hash",
        "active_machine_count",
        "pending_transfer_count",
        "buffered_transfer_count",
        "unassigned_transfer_count",
        "active_transfer_count",
        "agv_current_task_count",
        "agv_positions",
        "agv_goals",
        "active_agent_count",
        "agv_status",
        "obstacle_hash",
        "obstacle_count",
        "current_path_container_count",
    )
    dynamic_physical_match = all(
        left_dynamic[field] == right_dynamic[field]
        for field in dynamic_physical_fields
    )
    production_left = left["configured_production"]
    production_right = right["configured_production"]
    return {
        **dict(pair),
        "workload_family": left["workload_family"],
        "topology_family": left["topology_family"],
        "raw_state_comparison": {
            "operation_count_match": (
                production_left["operation_count"]
                == production_right["operation_count"]
            ),
            "precedence_structure_match": (
                production_left["precedence_edges_hash"]
                == production_right["precedence_edges_hash"]
            ),
            "machine_eligibility_structure_match": (
                production_left["eligibility_edges_hash"]
                == production_right["eligibility_edges_hash"]
            ),
            "processing_matrix_match": (
                production_left["processing_values_hash"]
                == production_right["processing_values_hash"]
            ),
            "changed_processing_edge_count": len(processing_deltas),
            "processing_edge_deltas": processing_deltas,
            "job_metadata_match": not metadata_deltas,
            "job_metadata_deltas": metadata_deltas,
            "topology_hash_match": (
                left["topology_hash"] == right["topology_hash"]
            ),
            "machine_positions_match": (
                left["machine_positions"] == right["machine_positions"]
            ),
            "obstacle_grid_match": (
                left_dynamic["obstacle_hash"]
                == right_dynamic["obstacle_hash"]
            ),
            "initial_agv_positions_match": (
                left_dynamic["agv_positions"]
                == right_dynamic["agv_positions"]
            ),
            "initial_agv_goals_match": (
                left_dynamic["agv_goals"] == right_dynamic["agv_goals"]
            ),
            "initial_dynamic_physical_state_match": dynamic_physical_match,
            "solver_runtime_semantic_state_match": (
                left_dynamic["runtime_semantic_hash"]
                == right_dynamic["runtime_semantic_hash"]
            ),
        },
        "identifiability": {
            "static_production_structure": True,
            "static_map_and_initial_agv_state": True,
            "running_transfer_interactions": False,
            "current_reference_path_conflicts": False,
            "following_relations": False,
            "temporal_aliasing": False,
            "reason": (
                "both roots are t=0 with idle machines, empty transfer "
                "sets, taskless AGVs, and no current runtime paths"
            ),
        },
    }


def build_aliasing_case_studies() -> dict[str, Any]:
    nearest = _load_json(PHASE77_NN)
    selected = _select_contradiction_pairs(nearest)
    roots = {row["context_id"]: row for row in _root_rows()}
    selected_ids = {
        root_id
        for pair in selected
        for root_id in (pair["left_root_id"], pair["right_root_id"])
    }
    unknown = selected_ids - set(roots)
    if unknown:
        raise ValueError(f"non-development roots selected: {sorted(unknown)}")
    cases = [_pair_case(pair, roots) for pair in selected]
    summary = {
        "case_count": len(cases),
        "unique_root_count": len(selected_ids),
        "unique_phase77_contradiction_pair_count": len(
            {
                tuple(
                    sorted(
                        (
                            row["anchor_root_id"],
                            row["neighbor_root_id"],
                        )
                    )
                )
                for row in nearest["pairs"]
                if row["contradiction"]["0.01"]
            }
        ),
        "processing_matrix_diff_case_count": sum(
            not case["raw_state_comparison"]["processing_matrix_match"]
            for case in cases
        ),
        "job_metadata_diff_case_count": sum(
            not case["raw_state_comparison"]["job_metadata_match"]
            for case in cases
        ),
        "same_topology_case_count": sum(
            case["raw_state_comparison"]["topology_hash_match"]
            for case in cases
        ),
        "same_initial_agv_positions_case_count": sum(
            case["raw_state_comparison"]["initial_agv_positions_match"]
            for case in cases
        ),
        "same_solver_runtime_case_count": sum(
            case["raw_state_comparison"][
                "solver_runtime_semantic_state_match"
            ]
            for case in cases
        ),
        "path_or_temporal_case_count": 0,
    }
    return _hashed(
        {
            "schema_version": (
                "skycausal.representation-v2-aliasing-cases.v1"
            ),
            "protocol_fingerprint": protocol_payload()[
                "protocol_fingerprint"
            ],
            "selection_rule": protocol_payload()["case_study"][
                "selection"
            ],
            "source_nearest_neighbor_sha256": _sha256(PHASE77_NN),
            "shared_root_manifest_index_read": True,
            "confirmation_root_payloads_read": False,
            "confirmation_outcomes_read": False,
            "simulator_transition_calls": 0,
            "summary": summary,
            "inference": {
                "supported": (
                    "For these t=0 contradictions, entity-level "
                    "operation-machine processing assignments and configured "
                    "job metadata are candidate information lost by R0 "
                    "aggregation."
                ),
                "not_supported": (
                    "The frozen roots cannot attribute contradictions to "
                    "running MAPF conflict/following relations, transfer-task "
                    "interactions, or temporal history."
                ),
                "causal_claim": False,
            },
            "cases": cases,
        }
    )


def _markdown_cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def render_state_inventory(inventory: Mapping[str, Any]) -> str:
    facts = inventory["facts"]
    rows = [
        "# Structured State Representation V2: P0 State Inventory",
        "",
        "## Scope",
        "",
        "```text",
        "Source population:              Phase 7.6B development roots",
        f"Roots inspected:                {facts['root_count']} / 180",
        "Confirmation root payloads:     NOT READ",
        "Confirmation outcomes:          NOT READ",
        "Shared root manifest index:      READ FOR SPLIT FILTER ONLY",
        "Simulator transitions:          0",
        "StructuredStateExporter built:  NO",
        "```",
        "",
        "The actual Phase 7.6B R0 input was a static aggregate vector "
        "derived from `FormalWorkload + FormalTopology`. It was not the "
        "dynamic monitoring `StateFeatureVector`.",
        "",
        "## Population Facts",
        "",
        "```text",
        f"Timeline counts:                {facts['timeline_counts']}",
        f"All machines idle:              {facts['all_machines_idle']}",
        f"All operations pending:         {facts['all_operations_pending']}",
        f"All transfer sets empty:        {facts['all_transfer_sets_empty']}",
        f"All AGVs taskless:              {facts['all_agvs_taskless']}",
        f"All current paths absent:       {facts['all_current_paths_absent']}",
        "```",
        "",
        "These initialization roots can audit static operation-machine "
        "structure, configured job metadata, map topology, initial AGV "
        "layout, and initial solver runtime. They cannot identify running "
        "path conflicts, following relations, transfer interactions, or "
        "temporal aliasing.",
        "",
        "## Source Consistency Finding",
        "",
        "```text",
        "Roots with config/runtime job metadata mismatch: "
        f"{facts['root_count_with_config_runtime_job_metadata_mismatch']}",
        "Configured/runtime processing matrix matches:    "
        f"{facts['configured_runtime_processing_matrix_match_count']} / 180",
        "Job field mismatch counts:                        "
        f"{facts['config_runtime_job_field_mismatch_counts']}",
        "```",
        "",
        "Configured release/due/priority values are retained in "
        "`config.jobs.job_list`, while the frozen execution-layer "
        "`Job/Operation` objects contain defaults. P1 must reconcile this "
        "source contract before exporting production metadata.",
        "",
        "## Field Mapping",
        "",
        "| Domain | Raw field pattern | Phase 7.6B R0 use | V2 destination "
        "| Input status | Future? |",
        "|---|---|---|---|---|---|",
    ]
    for item in inventory["rows"]:
        rows.append(
            "| "
            + " | ".join(
                _markdown_cell(value)
                for value in (
                    item["domain"],
                    f"`{item['field_pattern']}`",
                    item["phase76b_r0_use"],
                    item["v2_destination"],
                    item["input_status"],
                    "YES" if item["uses_future"] else "NO",
                )
            )
            + " |"
        )
    rows.extend(
        [
            "",
            "## Boundary",
            "",
            "Future Tapes, future processing/failure realizations, branch "
            "outcomes, Q values, oracle labels, terminal results, RNG state, "
            "and wall-clock telemetry are not V2 model inputs.",
            "",
        ]
    )
    return "\n".join(rows)


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value.rstrip() + "\n", encoding="utf-8")
    temporary.replace(path)


def _evidence_rows(output: Path) -> list[dict[str, str]]:
    paths = (
        ROOT_MANIFEST,
        PHASE77_NN,
        output / "representation_v2_p0_protocol.json",
        output / "state_inventory.json",
        output / "state_inventory.md",
        output / "feature_manifest.json",
        output / "aliasing_case_studies.json",
    )
    return [
        {
            "path": (
                str(path.relative_to(output))
                if path.is_relative_to(output)
                else str(path)
            ),
            "sha256": _sha256(path),
        }
        for path in paths
    ]


def render_p0_audit(
    inventory: Mapping[str, Any],
    manifest: Mapping[str, Any],
    cases: Mapping[str, Any],
    evidence: Sequence[Mapping[str, str]],
) -> str:
    facts = inventory["facts"]
    case_summary = cases["summary"]
    evidence_table = "\n".join(
        f"| `{item['path']}` | `{item['sha256']}` |"
        for item in evidence
    )
    inventory_summary = (
        f"The inventory contains {inventory['field_pattern_count']} semantic "
        f"field patterns; {inventory['candidate_input_pattern_count']} are "
        "candidate current-state inputs and "
        f"{manifest['blocked_source_contract_pattern_count']} are blocked "
        "pending source-contract repair. The future firewall has "
        f"{manifest['firewall_violation_count']} violations."
    )
    return f"""# Structured State Representation V2 P0 Audit

## 1. Status

```text
Phase:                              P0_RAW_STATE_INVENTORY
Specification SHA-256:              {protocol_payload()["spec_sha256"]}
Protocol fingerprint:               {protocol_payload()["protocol_fingerprint"]}
Development roots inspected:        {facts["root_count"]} / 180
Contradiction pairs audited:         {case_summary["case_count"]} / 15
Confirmation root payloads read:     NO
Confirmation outcomes read:          NO
Shared root manifest index read:     YES, split filtering only
Simulator transitions:               0
New outcomes / roots / futures:      0 / 0 / 0
StructuredStateExporter implemented: NO
P1 automatically authorized:         NO
Verdict:                             P0_COMPLETE_STOP_AND_REVIEW
```

## 2. Representation Boundary

Phase 7.6B R0 used static aggregate features derived from
`FormalWorkload + FormalTopology`. The dynamic monitoring
`StateFeatureVector` was a separate subsystem and was not the failed
selector's input.

{inventory_summary}

## 3. Frozen-root Observability

```text
All roots at t=0:                    {facts["timeline_counts"] == {"0": 180}}
All machines idle:                  {facts["all_machines_idle"]}
All operations pending:             {facts["all_operations_pending"]}
All transfer sets empty:            {facts["all_transfer_sets_empty"]}
All AGVs taskless:                  {facts["all_agvs_taskless"]}
All current paths absent:           {facts["all_current_paths_absent"]}
```

The roots identify static operation-machine structure, configured
release/due/priority metadata, static topology, initial AGV layout, and
initial solver state. They do not identify running MAPF path interactions,
transfer-task interactions, or temporal history.

## 4. Source-contract Defect

```text
Roots with job metadata mismatch:    {facts["root_count_with_config_runtime_job_metadata_mismatch"]} / 180
Release mismatches:                  {facts["config_runtime_job_field_mismatch_counts"]["release"]}
Due mismatches:                      {facts["config_runtime_job_field_mismatch_counts"]["due"]}
Priority mismatches:                 {facts["config_runtime_job_field_mismatch_counts"]["priority"]}
Processing matrices preserved:       {facts["configured_runtime_processing_matrix_match_count"]} / 180
```

The configured job time/priority metadata is present in each root artifact,
but it was not propagated into execution-layer `Job/Operation` objects.
P1 must fix or explicitly reconcile this source contract before the
exporter is implemented. Reading the runtime defaults as semantic values
would silently corrupt the representation.

## 5. Contradiction Cases

The deterministic selection deduplicated the Phase 7.7 directed nearest
neighbors and selected the 15 lowest-distance unique 1% contradictions,
breaking ties by larger bidirectional cross-regret and root IDs.

```text
Unique 1% contradiction pairs:      {case_summary["unique_phase77_contradiction_pair_count"]}
Audited pairs:                       {case_summary["case_count"]}
Processing matrix differs:          {case_summary["processing_matrix_diff_case_count"]} / 15
Configured job metadata differs:    {case_summary["job_metadata_diff_case_count"]} / 15
Same topology:                       {case_summary["same_topology_case_count"]} / 15
Same initial AGV positions:          {case_summary["same_initial_agv_positions_case_count"]} / 15
Same initial solver runtime:         {case_summary["same_solver_runtime_case_count"]} / 15
Path/temporal cases identifiable:    {case_summary["path_or_temporal_case_count"]} / 15
```

The cases support entity-level operation-machine processing assignments
and configured job metadata as candidate information hidden by R0
aggregation. This is not a causal sufficiency claim. The existing roots
cannot test path-conflict, following, transport-interaction, or temporal
hypotheses.

## 6. P1 Entry Conditions

Before `StructuredStateExporter` implementation:

1. Freeze the authoritative source for configured and dynamically inserted
   job/operation metadata, and add config-to-runtime propagation tests.
2. Keep physical semantic state, solver runtime state, replay RNG state,
   future labels, and wall-clock telemetry in separate schema domains.
3. Define deterministic entity ordering and permutation-invariance tests.
4. Mark reference-path/conflict/history fields unavailable at `t=0`; do
   not synthesize evidence absent from the snapshot.
5. Obtain explicit review approval. Do not start R1-R5 or Phase 8.

## 7. Evidence

| Artifact | SHA-256 |
|---|---|
{evidence_table}

## 8. Stop

```text
P0 inventory:                       COMPLETE
Future-information firewall:        PASS
Contradiction-case audit:            COMPLETE
StructuredStateExporter:            NOT IMPLEMENTED
Training / simulator execution:      NOT STARTED
STOP AND REVIEW:                     YES
```
"""


def run_p0(
    output: Path = REPRESENTATION_V2_P0_OUTPUT,
) -> dict[str, Any]:
    output = Path(output)
    protocol = protocol_payload()
    inventory = build_state_inventory()
    manifest = build_feature_manifest()
    cases = build_aliasing_case_studies()

    atomic_json(output / "representation_v2_p0_protocol.json", protocol)
    atomic_json(output / "state_inventory.json", inventory)
    _atomic_text(
        output / "state_inventory.md",
        render_state_inventory(inventory),
    )
    atomic_json(output / "feature_manifest.json", manifest)
    atomic_json(output / "aliasing_case_studies.json", cases)
    evidence = _evidence_rows(output)
    audit = render_p0_audit(inventory, manifest, cases, evidence)
    audit_path = output / "REPRESENTATION_V2_P0_AUDIT.md"
    _atomic_text(audit_path, audit)
    return {
        "output": str(output),
        "verdict": "P0_COMPLETE_STOP_AND_REVIEW",
        "root_count": inventory["facts"]["root_count"],
        "case_count": cases["summary"]["case_count"],
        "firewall_violation_count": manifest["firewall_violation_count"],
        "audit_path": str(audit_path),
        "audit_sha256": _sha256(audit_path),
    }
