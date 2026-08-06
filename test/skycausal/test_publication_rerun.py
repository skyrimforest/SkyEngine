import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiment.skycausal.publication_rerun import (
    ACTION_ORDER,
    RUNTIME_FALLBACK,
    analyze_publication_pairs,
    heldout_profile_costs,
    load_publication_config,
    planning_selection,
    publication_candidates,
    publication_seed,
)
from experiment.skycausal.run_publication_rerun import (
    _capture_repeatability,
    _root_arguments,
    _root_manifest_provenance,
    _runtime_provenance,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = (
    ROOT
    / "experiment"
    / "skycausal"
    / "protocols"
    / "publication_rerun_v1.json"
)


def _root_run(
    *,
    topology,
    topology_code,
    state_seed,
    role,
    planning_costs,
    complete=True,
    failed_profile=None,
):
    base = 4_000_000 if role == "planning" else 5_000_000
    rollout_seed = base + topology_code * 10_000 + state_seed
    snapshot_sha256 = f"{topology_code * 1000 + state_seed:064x}"
    attempts = []
    rows = []
    for profile in ACTION_ORDER:
        failed = profile == failed_profile
        cost = float(planning_costs[profile])
        attempts.append(
            {
                "action_id": profile,
                "simulation_attempts": [
                    {
                        "action_id": profile,
                        "status": (
                            "hard_deadline" if failed else "completed"
                        ),
                        "horizon_completed": not failed,
                        "evaluator_error": None,
                        "cumulative_cost": None if failed else cost,
                        "accepted_for_backup": (
                            complete and not failed
                        ),
                        "metadata": {
                            "process_audit": {
                                "status": (
                                    "hard_deadline_exceeded"
                                    if failed
                                    else "completed"
                                )
                            }
                        },
                    }
                ],
            }
        )
        if not failed:
            rows.append(
                {
                    "solver": profile,
                    "done": True,
                    "error": None,
                    "failed_immediate_invariants": [],
                    "failed_physical_invariants": [],
                    "capped_makespan": cost,
                }
            )
    selected = (
        min(
            ACTION_ORDER,
            key=lambda profile: (
                planning_costs[profile],
                ACTION_ORDER.index(profile),
            ),
        )
        if complete
        else RUNTIME_FALLBACK
    )
    return {
        "schema_version": "skycausal.root-monte-carlo-run.v1",
        "config": {
            "planning_seed_base": rollout_seed,
        },
        "state_build": {
            "semantic_signature": "9" * 64,
            "snapshot_artifact": {
                "sha256": snapshot_sha256,
                "state_key": {
                    "family": "j10",
                    "topology": topology,
                    "seed": state_seed,
                    "capture_policy": {
                        "fjsp_time_limit_seconds": 5.0,
                        "fjsp_max_deterministic_time": 0.1,
                        "fjsp_num_workers": 1,
                    },
                },
            }
        },
        "decision_state": {
            "event_type": "machine_breakdown",
            "context": {
                "topology": topology,
                "seed": state_seed,
                "snapshot_artifact_sha256": snapshot_sha256,
            },
            "features": {
                "type": "machine_breakdown",
                "safe_switch_loaded_transport_count": 0,
                "machine_id": 1,
                "current_operation": "1:1",
                "repair_scope": ["1:2"],
                "branch_step": 10,
            },
        },
        "decision": {
            "selected_action": {"action_id": selected},
            "evaluations": attempts,
        },
        "gate_checks": {
            "root_coverage_complete": complete,
            "partial_backup_count_zero": True,
            "all_physical_invariants_passed": True,
            "all_process_deadlines_accounted": True,
            "all_fjsp_deadlines_accounted": True,
            "all_mapf_deadlines_accounted": True,
            "all_rollout_horizons_completed": True,
            "search_within_wall_budget": True,
            "worker_pool_warmup_complete": True,
            "all_mapf_sessions_released": True,
            "all_services_quiescent": True,
            "worker_session_cleanup_complete": True,
        },
        "simulation_rows": rows,
        "search_wall_time_seconds": 2.5,
    }


def _costs(preferred, preferred_cost, default_cost):
    return {
        profile: (
            float(preferred_cost)
            if profile == preferred
            else float(default_cost + ACTION_ORDER.index(profile))
        )
        for profile in ACTION_ORDER
    }


class PublicationRerunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_publication_config(CONFIG_PATH)

    def test_candidate_grid_and_seed_roles_are_locked(self):
        candidates = publication_candidates(self.config)

        self.assertEqual(len(candidates), 80)
        self.assertEqual(
            candidates[0],
            {
                "family": "j10",
                "topology": "maze",
                "topology_code": 1,
                "map_spec": (
                    "medium-mazes-seed-0000@"
                    "/dataset/mapf/medium_maps.yaml"
                ),
                "state_seed": 200,
                "planning_seed": 4_010_200,
                "heldout_seed": 5_010_200,
            },
        )
        self.assertEqual(candidates[-1]["topology"], "maze-b")
        self.assertEqual(candidates[-1]["state_seed"], 239)
        self.assertEqual(candidates[-1]["planning_seed"], 4_020_239)
        self.assertEqual(
            publication_seed(
                self.config,
                role="heldout",
                topology_code=2,
                state_seed=239,
            ),
            5_020_239,
        )

    def test_formal_load_rejects_implementation_gate(self):
        with self.assertRaisesRegex(ValueError, "not frozen"):
            load_publication_config(
                CONFIG_PATH,
                require_frozen=True,
            )

    def test_complete_planning_selects_lowest_cost(self):
        costs = _costs("DE+LG-LaCAM", 10, 30)
        run = _root_run(
            topology="maze",
            topology_code=1,
            state_seed=200,
            role="planning",
            planning_costs=costs,
        )

        result = planning_selection(run, episode_cap=1000)

        self.assertFalse(result["used_fallback"])
        self.assertTrue(result["root_complete"])
        self.assertEqual(
            result["selected_profile"],
            "DE+LG-LaCAM",
        )

    def test_incomplete_planning_uses_fallback(self):
        costs = _costs("DE+LG-LaCAM", 10, 30)
        run = _root_run(
            topology="maze",
            topology_code=1,
            state_seed=200,
            role="planning",
            planning_costs=costs,
            complete=False,
            failed_profile="DE+EECBS",
        )

        result = planning_selection(run, episode_cap=1000)

        self.assertTrue(result["used_fallback"])
        self.assertFalse(result["root_complete"])
        self.assertEqual(
            result["selected_profile"],
            RUNTIME_FALLBACK,
        )

    def test_incomplete_planning_rejects_partial_backup(self):
        costs = _costs("DE+LG-LaCAM", 10, 30)
        run = _root_run(
            topology="maze",
            topology_code=1,
            state_seed=200,
            role="planning",
            planning_costs=costs,
            complete=False,
            failed_profile="DE+EECBS",
        )
        run["decision"]["evaluations"][0]["simulation_attempts"][0][
            "accepted_for_backup"
        ] = True

        with self.assertRaisesRegex(ValueError, "partial"):
            planning_selection(run, episode_cap=1000)

    def test_heldout_deadline_is_scored_at_episode_cap(self):
        costs = _costs("DE+LG-LaCAM", 10, 30)
        run = _root_run(
            topology="maze",
            topology_code=1,
            state_seed=200,
            role="heldout",
            planning_costs=costs,
            complete=False,
            failed_profile="DE+EECBS",
        )

        result = heldout_profile_costs(run, episode_cap=1000)

        self.assertEqual(result["costs"]["DE+EECBS"], 1000)
        self.assertEqual(result["failure_count"], 1)
        self.assertEqual(
            result["costs"]["DE+LG-LaCAM"],
            10,
        )

    def test_analysis_keeps_fallback_and_failed_heldout_branch(self):
        pairs = []
        fixtures = (
            ("maze", 1, 200, "DE+LG-LaCAM"),
            ("maze", 1, 201, "PSO+LG-LaCAM"),
            ("maze-b", 2, 200, "DE+EECBS"),
            ("maze-b", 2, 201, "PSO+MAPF-LNS2"),
        )
        for index, (
            topology,
            topology_code,
            state_seed,
            preferred,
        ) in enumerate(fixtures):
            planning_costs = _costs(preferred, 10, 30)
            heldout_costs = _costs(preferred, 10, 40)
            incomplete = index == 0
            planning = _root_run(
                topology=topology,
                topology_code=topology_code,
                state_seed=state_seed,
                role="planning",
                planning_costs=planning_costs,
                complete=not incomplete,
                failed_profile=(
                    "DE+EECBS" if incomplete else None
                ),
            )
            heldout = _root_run(
                topology=topology,
                topology_code=topology_code,
                state_seed=state_seed,
                role="heldout",
                planning_costs=heldout_costs,
                complete=index != 1,
                failed_profile=(
                    "CP-SAT+EECBS" if index == 1 else None
                ),
            )
            pairs.append(
                {
                    "topology": topology,
                    "state_seed": state_seed,
                    "planning": planning,
                    "heldout": heldout,
                    "provenance_valid": True,
                }
            )

        analysis = analyze_publication_pairs(
            pairs,
            self.config,
            minimum_cluster_count=4,
            bootstrap_samples=200,
        )

        self.assertEqual(analysis["cluster_count"], 4)
        self.assertEqual(analysis["root"]["fallback_count"], 1)
        self.assertEqual(
            analysis["clusters"][1]["heldout_costs"][
                "CP-SAT+EECBS"
            ],
            1000,
        )
        self.assertTrue(
            analysis["cohort_gate_checks"][
                "minimum_cluster_count"
            ]
        )
        self.assertEqual(
            sum(
                row["heldout_failure_count"]
                for row in analysis["clusters"]
            ),
            1,
        )

    def test_snapshot_or_seed_tamper_is_rejected(self):
        planning_costs = _costs("DE+LG-LaCAM", 10, 30)
        planning = _root_run(
            topology="maze",
            topology_code=1,
            state_seed=200,
            role="planning",
            planning_costs=planning_costs,
        )
        heldout = _root_run(
            topology="maze",
            topology_code=1,
            state_seed=200,
            role="heldout",
            planning_costs=planning_costs,
        )
        heldout["config"]["planning_seed_base"] += 1
        pair = {
            "topology": "maze",
            "state_seed": 200,
            "planning": planning,
            "heldout": heldout,
            "provenance_valid": True,
        }

        with self.assertRaisesRegex(ValueError, "seed role"):
            analyze_publication_pairs(
                [pair, copy.deepcopy(pair), copy.deepcopy(pair)],
                self.config,
                minimum_cluster_count=3,
                bootstrap_samples=10,
            )

    def test_config_file_is_canonical_json(self):
        payload = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

        self.assertEqual(
            payload["schema_version"],
            "skycausal.publication-rerun-config.v1",
        )

    def test_root_arguments_are_derived_from_contract(self):
        candidate = publication_candidates(self.config)[0]
        arguments = _root_arguments(
            self.config,
            candidate,
            snapshot_path=Path("/artifact/snapshot.pkl"),
            rollout_seed=candidate["planning_seed"],
            capture_only=True,
        )

        self.assertIn("--capture-only", arguments)
        self.assertNotIn("--output", arguments)
        self.assertEqual(
            arguments[arguments.index("--search-budget-ms") + 1],
            "12000",
        )
        self.assertEqual(
            arguments[arguments.index("--planning-seed-base") + 1],
            "4010200",
        )
        self.assertEqual(
            arguments[
                arguments.index(
                    "--capture-fjsp-max-deterministic-time"
                )
                + 1
            ],
            "0.1",
        )

    def test_capture_repeatability_requires_equal_signatures(self):
        stable = [
            {
                "attempt_index": 1,
                "eligible": True,
                "reasons": [],
                "semantic_signature": "1" * 64,
            },
            {
                "attempt_index": 2,
                "eligible": True,
                "reasons": [],
                "semantic_signature": "1" * 64,
            },
        ]
        self.assertTrue(
            _capture_repeatability(stable)["eligible"]
        )

        unstable = copy.deepcopy(stable)
        unstable[1]["semantic_signature"] = "2" * 64
        result = _capture_repeatability(unstable)
        self.assertFalse(result["eligible"])
        self.assertEqual(
            result["reasons"],
            ["semantic_signature_mismatch"],
        )

        ineligible = copy.deepcopy(stable)
        ineligible[1].update(
            {
                "eligible": False,
                "reasons": ["no_safe_machine_breakdown_snapshot"],
                "semantic_signature": None,
            }
        )
        result = _capture_repeatability(ineligible)
        self.assertFalse(result["eligible"])
        self.assertIn(
            "capture_repetition_ineligible",
            result["reasons"],
        )

    def test_root_manifest_provenance_binds_inputs_and_images(self):
        run_sha256 = "1" * 64
        snapshot_sha256 = "2" * 64
        profile_sha256 = self.config["profile_config"]["sha256"]
        manifest = {
            "manifest_schema_version": "skycausal.run-manifest.v1",
            "git": {
                "dirty": False,
                "commit": "a" * 40,
            },
            "source_commits": {
                "fjsp": "b" * 40,
                "mapf": "c" * 40,
            },
            "images": {
                "skyengine": "sha256:" + "d" * 64,
                "fjsp": "sha256:" + "e" * 64,
                "mapf": "sha256:" + "f" * 64,
            },
            "inputs": [
                {"sha256": snapshot_sha256},
                {"sha256": profile_sha256},
            ],
            "outputs": [{"sha256": run_sha256}],
        }
        expected_provenance = {
            "commits": {
                "skyengine": "a" * 40,
                "fjsp": "b" * 40,
                "mapf": "c" * 40,
            },
            "images": manifest["images"],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")

            audit = _root_manifest_provenance(
                path,
                run_sha256=run_sha256,
                snapshot_sha256=snapshot_sha256,
                profile_sha256=profile_sha256,
                expected_provenance=expected_provenance,
            )
            self.assertTrue(audit["valid"])

            manifest["git"]["dirty"] = True
            path.write_text(json.dumps(manifest), encoding="utf-8")
            audit = _root_manifest_provenance(
                path,
                run_sha256=run_sha256,
                snapshot_sha256=snapshot_sha256,
                profile_sha256=profile_sha256,
                expected_provenance=expected_provenance,
            )
            self.assertFalse(audit["valid"])
            self.assertFalse(audit["checks"]["git_clean"])

    def test_runtime_provenance_requires_full_locked_values(self):
        environment = {
            "SKYENGINE_CODE_COMMIT": "a" * 40,
            "FJSP_CODE_COMMIT": "b" * 40,
            "MAPF_CODE_COMMIT": "c" * 40,
            "SKYENGINE_IMAGE_DIGEST": "sha256:" + "d" * 64,
            "FJSP_IMAGE_DIGEST": "sha256:" + "e" * 64,
            "MAPF_IMAGE_DIGEST": "sha256:" + "f" * 64,
        }
        with patch.dict("os.environ", environment, clear=True):
            provenance = _runtime_provenance()
        self.assertEqual(
            provenance["commits"]["skyengine"],
            "a" * 40,
        )

        environment["FJSP_IMAGE_DIGEST"] = "latest"
        with patch.dict("os.environ", environment, clear=True):
            with self.assertRaisesRegex(
                ValueError,
                "FJSP_IMAGE_DIGEST",
            ):
                _runtime_provenance()


if __name__ == "__main__":
    unittest.main()
