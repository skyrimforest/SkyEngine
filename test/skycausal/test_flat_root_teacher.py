import copy
import json
import tempfile
import unittest
from pathlib import Path

from trainer.decision_backend import (
    FLAT_ROOT_ACTION_VOCABULARY,
    FLAT_ROOT_MODEL_FEATURES,
    FlatRootTeacherBranch,
    build_flat_root_model_features,
    canonical_sha256,
    flat_root_teacher_group_from_run,
    flat_root_teacher_group_to_transitions,
    sha256_file,
    validate_flat_root_teacher_directory,
    validate_flat_root_teacher_group,
    write_flat_root_teacher_group,
)
from trainer.decision_backend.contracts import read_json


SCHEMA_DIR = Path("trainer/decision_backend/schemas")
ACTION_SCHEMA_PATH = SCHEMA_DIR / "flat_root_action_schema_v1.json"
FEATURE_SCHEMA_PATH = SCHEMA_DIR / "flat_root_feature_schema_v1.json"


def _digest(value):
    return canonical_sha256({"value": value})


def _image(value):
    return f"sha256:{_digest(value)}"


def _profile_algorithms(action_id):
    fjsp_name, mapf_name = action_id.split("+", 1)
    return (
        {
            "CP-SAT": "cp_sat",
            "DE": "de",
            "PSO": "pso",
        }[fjsp_name],
        {
            "EECBS": "eecbs",
            "LG-LaCAM": "lg_lacam",
            "MAPF-LNS2": "mapf_lns2",
        }[mapf_name],
    )


def _fixture():
    state_seed = 130
    planning_seed = 2010130
    snapshot_hash = _digest("snapshot-state")
    snapshot_artifact_hash = _digest("snapshot-artifact")
    features = {
        "type": "machine_breakdown",
        "branch_step": 172,
        "earliest_allowed_step": 115,
        "machine_id": 0,
        "current_operation": "9:1",
        "current_operation_on_critical_path": False,
        "affected_operations": [[9, 1]],
        "alternative_operations": [
            "0:4",
            "1:3",
            "2:3",
            "4:2",
            "8:3",
        ],
        "frozen_operations": [
            "3:1",
            "3:2",
            "3:3",
            "3:4",
        ],
        "planned_on_failed_machine": [
            "0:4",
            "1:3",
            "2:3",
            "4:2",
            "8:3",
        ],
        "repair_scope": [
            "0:3",
            "0:4",
            "1:2",
            "1:3",
            "1:4",
            "2:1",
        ],
        "safe_switch_loaded_transport_count": 0,
    }
    decision_state = {
        "event_type": "machine_breakdown",
        "features": features,
        "context": {
            "family": "j10",
            "topology": "maze",
            "seed": state_seed,
            "state_seed": state_seed,
            "snapshot_hash": snapshot_hash,
            "snapshot_artifact_sha256": snapshot_artifact_hash,
        },
    }
    costs = {
        "CP-SAT+EECBS": 500.0,
        "CP-SAT+LG-LaCAM": 510.0,
        "DE+EECBS": 490.0,
        "DE+LG-LaCAM": 490.0,
        "PSO+LG-LaCAM": 520.0,
        "PSO+MAPF-LNS2": 530.0,
    }
    profiles = {}
    evaluations = []
    rows = []
    for rank, action_id in enumerate(FLAT_ROOT_ACTION_VOCABULARY):
        fjsp_algorithm, mapf_algorithm = _profile_algorithms(action_id)
        profiles[action_id] = {
            "decision_budget_ms": 1500,
            "fjsp": {
                "algorithm": fjsp_algorithm,
                "budget_ms": 1000,
                "config": {"seed": state_seed},
                "image_digest": _image(f"fjsp-{fjsp_algorithm}"),
            },
            "mapf": {
                "algorithm": mapf_algorithm,
                "budget_ms": 500,
                "config": {"seed": state_seed},
                "image_digest": _image("mapf"),
            },
        }
        attempt = {
            "action_id": action_id,
            "planning_seed": planning_seed,
            "status": "completed",
            "horizon_completed": True,
            "cumulative_cost": costs[action_id],
            "started_at_ns": 1000,
            "completed_at_ns": 1500,
            "elapsed_ms": 0.0005,
            "deadline": {
                "started_at_ns": 1000,
                "soft_deadline_ns": 1900,
                "hard_deadline_ns": 2000,
                "cancellation_grace_ms": 100,
            },
            "accepted_for_backup": True,
            "evaluator_error": None,
            "metadata": {
                "physical_outcome_hash": _digest(
                    f"physical-{action_id}"
                ),
                "process_audit": {
                    "schema_version": (
                        "skycausal.root-simulation-process-audit.v1"
                    ),
                    "status": "completed",
                    "profile": action_id,
                    "planning_seed": planning_seed,
                },
                "rollout_horizon": {
                    "type": "terminal",
                    "completed": True,
                    "stop_reason": "job_done",
                },
            },
        }
        evaluations.append(
            {
                "action_id": action_id,
                "selected": action_id == "DE+EECBS",
                "completed_simulations": 1,
                "mean_cost": costs[action_id],
                "planning_seeds": [planning_seed],
                "costs": [costs[action_id]],
                "simulation_attempts": [attempt],
                "search_status": (
                    "simulation_limit_before_next_stratum"
                ),
                "paired_round_count": 1,
                "partial_backup_count": 0,
            }
        )
        rows.append(
            {
                "solver": action_id,
                "seed": state_seed,
                "target": copy.deepcopy(features),
                "snapshot_hash": snapshot_hash,
                "fork": {
                    "state_schema_version": (
                        "skycausal.counterfactual-state.v1"
                    ),
                    "exogenous_seed": planning_seed,
                },
                "done": True,
                "terminal_raw_makespan": costs[action_id],
                "capped_makespan": costs[action_id],
                "rollout_value": costs[action_id],
                "rollout_step_count": 200 + rank,
                "rollout_horizon": {
                    "type": "terminal",
                    "completed": True,
                    "stop_reason": "job_done",
                },
                "episode_cap": 1000,
                "physical_outcome_hash": _digest(
                    f"physical-{action_id}"
                ),
                "physical_invariants": {
                    "machine_capacity": True,
                    "transport_semantics_valid": True,
                    "terminal_transport_count_valid": True,
                    "no_duplicate_operation_delivery": True,
                    "no_duplicate_finished_task_id": True,
                    "no_cancelled_task_executed": True,
                },
                "failed_physical_invariants": [],
                "failed_immediate_invariants": [],
                "error": None,
                "fjsp_algorithm": fjsp_algorithm,
                "mapf_algorithm": mapf_algorithm,
                "fjsp_fallback_used": False,
                "mapf_fallback_count": 0,
                "fjsp_request_audit": {
                    "deadline_audit": {
                        "schema_version": (
                            "skyengine.fjsp-deadline-audit.v1"
                        ),
                        "status": "completed",
                    }
                },
                "mapf_query_events": [
                    {
                        "query_succeeded": True,
                        "deadline_audit": {
                            "schema_version": (
                                "skyengine.process-deadline-audit.v1"
                            ),
                            "status": "completed",
                        },
                    }
                ],
                "profile_activation": {
                    "schema_version": (
                        "skycausal.solver-profile-activation.v1"
                    ),
                    "status": "applied",
                    "solver_profile": action_id,
                },
            }
        )

    run = {
        "schema_version": "skycausal.root-monte-carlo-run.v1",
        "config": {
            "family": "j10",
            "fjsp_path": "/dataset/fjsp/J10P5M6.json",
            "topology": "maze",
            "map_spec": (
                "medium-mazes-seed-0000@"
                "/dataset/mapf/medium_maps.yaml"
            ),
            "profile_config": (
                "experiment/skycausal/protocols/"
                "joint_profiles_deadline_v2.json"
            ),
            "snapshot_artifact": (
                "experiment/skycausal/results/teacher_smoke/"
                "snapshot_maze_seed130.pkl"
            ),
            "baseline_profile": "CP-SAT+LG-LaCAM",
            "profiles": profiles,
            "seed": state_seed,
            "planning_seed_base": planning_seed,
            "severity": "high",
            "num_agv": 4,
            "max_steps": 1000,
            "due_factor": 1.1,
            "processing_time_preset": "moderate_variance",
            "rollout_horizon": {
                "type": "terminal",
                "milestone_operations": None,
            },
            "mapf_image_digest_override": None,
            "budget": {
                "wall_time_ms": 12000,
                "simulation_limit": 6,
                "commit_reserve_ms": 100,
                "cancellation_grace_ms": 100,
                "per_simulation_cap_ms": 10000,
            },
        },
        "decision_state": decision_state,
        "decision": {
            "schema_version": "skycausal.decision.v1",
            "backend_type": "stratified_root_monte_carlo",
            "selected_action": {
                "action_id": "DE+EECBS",
            },
            "backend_config": {
                "type": "stratified_root_monte_carlo",
                "minimum_paired_rounds": 1,
            },
            "evaluations": evaluations,
        },
        # Deliberately reverse completion order.
        "simulation_rows": list(reversed(rows)),
        "gate_checks": {
            "root_coverage_complete": True,
            "partial_backup_count_zero": True,
            "all_process_deadlines_accounted": True,
            "all_branches_error_free": True,
            "all_physical_invariants_passed": True,
            "all_fjsp_deadlines_accounted": True,
            "all_mapf_deadlines_accounted": True,
            "all_rollout_horizons_completed": True,
            "selected_lowest_mean_cost": True,
            "search_within_wall_budget": True,
            "worker_pool_warmup_complete": True,
            "worker_session_cleanup_complete": True,
            "all_services_quiescent": True,
            "all_mapf_sessions_released": True,
        },
        "gate_passed": True,
    }
    input_records = [
        {
            "path": "/dataset/fjsp/J10P5M6.json",
            "exists": True,
            "sha256": _digest("fjsp-input"),
        },
        {
            "path": "/dataset/mapf/medium_maps.yaml",
            "exists": True,
            "sha256": _digest("mapf-input"),
        },
        {
            "path": (
                "/app/experiment/skycausal/protocols/"
                "joint_profiles_deadline_v2.json"
            ),
            "exists": True,
            "sha256": _digest("profile-config"),
        },
        {
            "path": (
                "/app/experiment/skycausal/results/teacher_smoke/"
                "snapshot_maze_seed130.pkl"
            ),
            "exists": True,
            "sha256": snapshot_artifact_hash,
        },
    ]
    manifest = {
        "manifest_schema_version": "skycausal.run-manifest.v1",
        "git": {
            "commit": "a" * 40,
            "branch": "teacher-v1",
            "dirty": False,
        },
        "images": {
            "skyengine": _image("skyengine"),
            "fjsp": _image("fjsp-manifest"),
            "mapf": _image("mapf-manifest"),
        },
        "source_commits": {
            "mapf": "b" * 40,
            "fjsp": "c" * 40,
        },
        "inputs": input_records,
    }
    return run, manifest


def _convert(run=None, manifest=None):
    fixture_run, fixture_manifest = _fixture()
    return flat_root_teacher_group_from_run(
        run or fixture_run,
        manifest or fixture_manifest,
        protocol_sha256=_digest("teacher-protocol"),
        feature_schema=read_json(FEATURE_SCHEMA_PATH),
        feature_schema_sha256=sha256_file(FEATURE_SCHEMA_PATH),
        action_schema=read_json(ACTION_SCHEMA_PATH),
        action_schema_sha256=sha256_file(ACTION_SCHEMA_PATH),
        instance_descriptors={
            "num_jobs": 10,
            "num_machines": 6,
            "num_agv": 4,
            "total_operation_count": 50,
            "episode_cap": 1000,
        },
        reserved_execution_seed=3010130,
        mapf_commit="b" * 40,
        fjsp_commit="c" * 40,
        source_run_sha256=_digest("source-run"),
        source_manifest_sha256=_digest("source-manifest"),
    )


class FlatRootTeacherContractTest(unittest.TestCase):
    def test_adapter_orders_complete_group_and_derives_labels(self):
        branches, group = _convert()

        self.assertEqual(
            tuple(branch.action_id for branch in branches),
            FLAT_ROOT_ACTION_VOCABULARY,
        )
        self.assertEqual(
            group.ordered_action_costs,
            (500.0, 510.0, 490.0, 490.0, 520.0, 530.0),
        )
        self.assertEqual(
            group.optimal_action_ids,
            ("DE+EECBS", "DE+LG-LaCAM"),
        )
        self.assertEqual(group.teacher_selected_action_id, "DE+EECBS")
        self.assertEqual(group.top2_margin, 0.0)
        self.assertEqual(
            group.tie_aware_policy_target,
            (0.0, 0.0, 0.5, 0.5, 0.0, 0.0),
        )
        self.assertAlmostEqual(sum(group.soft_policy_target_tau10), 1.0)

        transitions = flat_root_teacher_group_to_transitions(branches)
        self.assertEqual(len(transitions), 6)
        self.assertEqual(transitions[2].duration_steps, 202)
        self.assertIsNone(transitions[2].behavior_propensity)
        self.assertEqual(
            transitions[2].metadata["seed_role"],
            "teacher_planning",
        )
        self.assertEqual(
            transitions[2].cumulative_cost["oracle_regret"],
            0.0,
        )

    def test_branch_round_trip_is_strict(self):
        branches, _ = _convert()
        restored = FlatRootTeacherBranch.from_dict(
            branches[0].to_dict()
        )
        self.assertEqual(restored.record_hash, branches[0].record_hash)

        payload = branches[0].to_dict()
        payload["silent_override"] = True
        with self.assertRaisesRegex(
            ValueError,
            "unknown Flat Root Teacher branch",
        ):
            FlatRootTeacherBranch.from_dict(payload)

    def test_feature_projection_excludes_identifiers(self):
        run, _ = _fixture()
        state = run["decision_state"]
        projected = build_flat_root_model_features(
            state,
            {
                "num_jobs": 10,
                "num_machines": 6,
                "num_agv": 4,
                "total_operation_count": 50,
                "episode_cap": 1000,
            },
        )
        self.assertEqual(tuple(projected), FLAT_ROOT_MODEL_FEATURES)
        self.assertNotIn("machine_id", projected)
        self.assertNotIn("current_operation", projected)
        self.assertNotIn("state_seed", projected)
        self.assertEqual(projected["branch_progress"], 0.172)
        self.assertEqual(projected["repair_scope_ratio"], 0.12)

    def test_missing_action_rejects_entire_group(self):
        branches, _ = _convert()
        with self.assertRaisesRegex(
            ValueError,
            "exactly six branches",
        ):
            validate_flat_root_teacher_group(branches[:-1])

        run, manifest = _fixture()
        run["simulation_rows"].pop()
        with self.assertRaisesRegex(
            ValueError,
            "all six actions",
        ):
            _convert(run, manifest)

    def test_duplicate_action_rejects_entire_group(self):
        branches, _ = _convert()
        duplicated = branches[:-1] + (branches[0],)
        with self.assertRaisesRegex(ValueError, "duplicate action"):
            validate_flat_root_teacher_group(duplicated)

    def test_branch_seed_mismatch_is_rejected(self):
        run, manifest = _fixture()
        run["simulation_rows"][0]["fork"]["exogenous_seed"] += 1
        with self.assertRaisesRegex(ValueError, "rollout seed mismatch"):
            _convert(run, manifest)

    def test_late_completion_is_rejected(self):
        run, manifest = _fixture()
        attempt = run["decision"]["evaluations"][0][
            "simulation_attempts"
        ][0]
        attempt["completed_at_ns"] = (
            attempt["deadline"]["hard_deadline_ns"] + 1
        )
        with self.assertRaisesRegex(ValueError, "completed late"):
            _convert(run, manifest)

    def test_missing_duration_is_rejected_instead_of_inferred(self):
        run, manifest = _fixture()
        del run["simulation_rows"][0]["rollout_step_count"]
        with self.assertRaisesRegex(ValueError, "rollout_step_count"):
            _convert(run, manifest)

    def test_failed_physical_invariant_is_rejected(self):
        run, manifest = _fixture()
        row = run["simulation_rows"][0]
        row["physical_invariants"][
            "transport_semantics_valid"
        ] = False
        row["failed_physical_invariants"] = [
            "transport_semantics_valid"
        ]
        with self.assertRaisesRegex(
            ValueError,
            "physical invariants must pass",
        ):
            _convert(run, manifest)

    def test_dirty_source_provenance_is_rejected(self):
        run, manifest = _fixture()
        manifest["git"]["dirty"] = True
        with self.assertRaisesRegex(ValueError, "clean worktree"):
            _convert(run, manifest)

    def test_external_commit_must_match_source_manifest(self):
        run, manifest = _fixture()
        manifest["source_commits"]["mapf"] = "d" * 40
        with self.assertRaisesRegex(ValueError, "MAPF commit"):
            _convert(run, manifest)

    def test_directory_is_immutable_and_detects_tampering(self):
        branches, group = _convert()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "teacher"
            written = write_flat_root_teacher_group(path, branches)
            loaded_branches, loaded_group, transitions = (
                validate_flat_root_teacher_directory(path)
            )
            self.assertEqual(len(loaded_branches), 6)
            self.assertEqual(len(transitions), 6)
            self.assertEqual(loaded_group.group_hash, group.group_hash)
            self.assertEqual(written.group_hash, group.group_hash)

            with self.assertRaisesRegex(
                FileExistsError,
                "refusing to overwrite",
            ):
                write_flat_root_teacher_group(path, branches)

            branch_path = path / "teacher_branches.jsonl"
            rows = branch_path.read_text(encoding="utf-8").splitlines()
            payload = json.loads(rows[0])
            payload["terminal_capped_makespan"] = 999.0
            rows[0] = json.dumps(payload, sort_keys=True)
            branch_path.write_text(
                "\n".join(rows) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                ValueError,
                "invalid Teacher JSONL",
            ):
                validate_flat_root_teacher_directory(path)


if __name__ == "__main__":
    unittest.main()
