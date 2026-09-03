"""Frozen deployable root-feature contract for Phase 7.6B."""

from __future__ import annotations

from typing import Any

from experiment.skycausal.causal_factorial.formal_provider import (
    FormalTopology,
    FormalWorkload,
)
from experiment.skycausal.phase76.features import extract_root_features
from experiment.skycausal.solver_recipe import canonical_hash


PHASE76B_FEATURE_SCHEMA_VERSION = "skycausal.phase76b-root-features.v1"


def feature_schema_payload() -> dict[str, Any]:
    groups = {
        "A_workload": [
            "job_count",
            "operation_count",
            "operations_per_job_mean",
            "operations_per_job_std",
            "operations_per_job_max",
            "processing_time_mean",
            "processing_time_std",
            "processing_time_p50",
            "processing_time_p90",
            "processing_time_max",
            "processing_time_cv",
            "priority_mean",
            "priority_std",
            "priority_min",
            "priority_max",
            "release_time_mean",
            "release_time_std",
            "release_time_min",
            "release_time_max",
        ],
        "B_precedence": [
            "dag_depth",
            "dag_width",
            "critical_path_length",
            "normalized_critical_path_length",
            "precedence_edges",
            "precedence_density",
            "parallelism_ratio",
            "branching_factor_mean",
            "branching_factor_max",
        ],
        "C_machine": [
            "machine_count",
            "machine_type_count",
            "compatibility_density",
            "compatibility_entropy",
            "estimated_machine_load_mean",
            "estimated_machine_load_std",
            "estimated_machine_load_max",
            "machine_load_imbalance",
            "bottleneck_machine_fraction",
        ],
        "D_transport": [
            "agv_count",
            "transport_required_ratio",
            "mean_transport_distance",
            "p90_transport_distance",
            "max_transport_distance",
            "transport_demand",
            "transport_demand_per_agv",
            "processing_transport_ratio",
        ],
        "E_topology": [
            "node_count",
            "edge_count",
            "graph_density",
            "diameter",
            "mean_shortest_path",
            "mean_machine_pair_distance",
            "p90_machine_pair_distance",
            "betweenness_concentration",
            "centrality_concentration",
            "corridor_score",
            "bottleneck_score",
        ],
        "F_interaction": [
            "transport_pressure",
            "critical_path_transport_ratio",
            "parallelism_per_agv",
            "load_imbalance_x_topology_bottleneck",
            "transport_demand_x_mean_path_length",
            "machine_dispersion_x_transport_demand",
        ],
        "categorical": ["workload_family", "topology_family"],
    }
    payload = {
        "schema_version": PHASE76B_FEATURE_SCHEMA_VERSION,
        "availability_time": "root_before_solver_action_and_future_tape",
        "groups": groups,
        "feature_ablation": {
            "F0": ["categorical.workload_family", "A_workload"],
            "F1": [
                "categorical.workload_family",
                "categorical.topology_family",
                "A_workload",
                "B_precedence",
                "E_topology",
            ],
            "F2": [
                "categorical.workload_family",
                "categorical.topology_family",
                "A_workload",
                "B_precedence",
                "C_machine",
                "E_topology",
            ],
            "F3": [
                "categorical.workload_family",
                "categorical.topology_family",
                "A_workload",
                "B_precedence",
                "C_machine",
                "D_transport",
                "E_topology",
            ],
            "F4": [
                "categorical.workload_family",
                "categorical.topology_family",
                "A_workload",
                "B_precedence",
                "C_machine",
                "D_transport",
                "E_topology",
                "F_interaction",
            ],
        },
        "interaction_formulas": {
            "transport_pressure": (
                "transport_demand_per_agv * mean_shortest_path"
            ),
            "critical_path_transport_ratio": (
                "mean_transport_distance * dag_depth / "
                "critical_path_length"
            ),
            "parallelism_per_agv": "parallelism_ratio / agv_count",
            "load_imbalance_x_topology_bottleneck": (
                "machine_load_imbalance * bottleneck_score"
            ),
            "transport_demand_x_mean_path_length": (
                "transport_demand * mean_shortest_path"
            ),
            "machine_dispersion_x_transport_demand": (
                "mean_machine_pair_distance * transport_demand"
            ),
        },
        "leakage_blacklist": [
            "tape_id",
            "tape_family",
            "future_failure",
            "future_obstacle",
            "future_recovery",
            "future_processing_realization",
            "expected_q_outcome",
            "clairvoyant_oracle_action",
            "evaluation_future_cost",
            "counterfactual_rollout_statistic",
            "terminal_result",
            "future_completion_information",
        ],
    }
    payload["schema_hash"] = canonical_hash(payload)
    return payload


def extract_phase76b_features(
    workload: FormalWorkload,
    topology: FormalTopology,
) -> dict[str, Any]:
    source = extract_root_features(workload, topology)
    a = source["A_workload"]
    b = source["B_precedence"]
    c = source["C_machine"]
    d = source["D_transport"]
    e = source["E_topology"]
    workload_features = {
        "job_count": a["number_of_jobs"],
        "operation_count": a["number_of_operations"],
        "operations_per_job_mean": a["operations_per_job_mean"],
        "operations_per_job_std": a["operations_per_job_std"],
        "operations_per_job_max": a["operations_per_job_max"],
        "processing_time_mean": a["processing_time_mean"],
        "processing_time_std": a["processing_time_std"],
        "processing_time_p50": a["processing_time_p50"],
        "processing_time_p90": a["processing_time_p90"],
        "processing_time_max": a["processing_time_max"],
        "processing_time_cv": (
            a["processing_time_coefficient_of_variation"]
        ),
        "priority_mean": a["priority_mean"],
        "priority_std": a["priority_std"],
        "priority_min": a["priority_min"],
        "priority_max": a["priority_max"],
        "release_time_mean": a["release_time_mean"],
        "release_time_std": a["release_time_std"],
        "release_time_min": a["release_time_min"],
        "release_time_max": a["release_time_max"],
    }
    precedence_features = {
        "dag_depth": b["dag_depth"],
        "dag_width": b["dag_width"],
        "critical_path_length": b["critical_path_length"],
        "normalized_critical_path_length": (
            b["normalized_critical_path_length"]
        ),
        "precedence_edges": b["precedence_edge_count"],
        "precedence_density": b["precedence_density"],
        "parallelism_ratio": b["parallelism_ratio"],
        "branching_factor_mean": b["mean_branching_factor"],
        "branching_factor_max": b["max_branching_factor"],
    }
    machine_features = {
        key: c[key]
        for key in (
            "machine_count",
            "machine_type_count",
            "compatibility_density",
            "compatibility_entropy",
            "estimated_machine_load_mean",
            "estimated_machine_load_std",
            "estimated_machine_load_max",
            "machine_load_imbalance",
            "bottleneck_machine_fraction",
        )
    }
    transport_features = {
        "agv_count": d["agv_count"],
        "transport_required_ratio": (
            d["transport_required_operation_fraction"]
        ),
        "mean_transport_distance": d[
            "mean_source_destination_distance"
        ],
        "p90_transport_distance": d[
            "p90_source_destination_distance"
        ],
        "max_transport_distance": d[
            "max_source_destination_distance"
        ],
        "transport_demand": d["estimated_agv_demand"],
        "transport_demand_per_agv": d["agv_demand_per_vehicle"],
        "processing_transport_ratio": (
            d["processing_to_transport_ratio"]
        ),
    }
    topology_features = {
        key: e[key]
        for key in (
            "node_count",
            "edge_count",
            "graph_density",
            "diameter",
            "mean_shortest_path",
            "mean_machine_pair_distance",
            "p90_machine_pair_distance",
            "betweenness_concentration",
            "centrality_concentration",
            "corridor_score",
            "bottleneck_score",
        )
    }
    agv_count = transport_features["agv_count"]
    critical_path = precedence_features["critical_path_length"]
    interaction_features = {
        "transport_pressure": (
            transport_features["transport_demand_per_agv"]
            * topology_features["mean_shortest_path"]
        ),
        "critical_path_transport_ratio": (
            transport_features["mean_transport_distance"]
            * precedence_features["dag_depth"]
            / critical_path
            if critical_path > 0
            else 0.0
        ),
        "parallelism_per_agv": (
            precedence_features["parallelism_ratio"] / agv_count
            if agv_count > 0
            else 0.0
        ),
        "load_imbalance_x_topology_bottleneck": (
            machine_features["machine_load_imbalance"]
            * topology_features["bottleneck_score"]
        ),
        "transport_demand_x_mean_path_length": (
            transport_features["transport_demand"]
            * topology_features["mean_shortest_path"]
        ),
        "machine_dispersion_x_transport_demand": (
            topology_features["mean_machine_pair_distance"]
            * transport_features["transport_demand"]
        ),
    }
    features = {
        "schema_version": PHASE76B_FEATURE_SCHEMA_VERSION,
        "categorical": {
            "workload_family": workload.family,
            "topology_family": topology.family,
        },
        "A_workload": workload_features,
        "B_precedence": precedence_features,
        "C_machine": machine_features,
        "D_transport": transport_features,
        "E_topology": topology_features,
        "F_interaction": interaction_features,
    }
    features["feature_hash"] = canonical_hash(features)
    return features
