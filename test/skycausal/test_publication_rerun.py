import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiment.skycausal.publication_rerun import (
    ACTION_ORDER,
    PAIR_MANIFEST_SCHEMA_VERSION,
    RUNTIME_FALLBACK,
    _load_pair_manifest,
    analyze_publication_pairs,
    heldout_profile_costs,
    load_publication_config,
    planning_selection,
    publication_candidates,
    publication_seed,
)
from experiment.skycausal.run_publication_rerun import (
    ROOT_STRESS_MANIFEST_SCHEMA_VERSION,
    STRESS_MANIFEST_SCHEMA_VERSION,
    _canonical_json,
    _capture_repeatability,
    _file_record,
    _load_root_stress_manifest,
    _load_stress_manifest,
    _root_arguments,
    _root_stress_run_checks,
    _root_manifest_provenance,
    _runtime_provenance,
    _sha256_file,
    _sha256_text,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = (
    ROOT
    / "experiment"
    / "skycausal"
    / "protocols"
    / "publication_rerun_v1.json"
)
CONFIRMATION_CONFIG_PATH = (
    ROOT
    / "experiment"
    / "skycausal"
    / "protocols"
    / "publication_confirmation_v2.json"
)
CONFIRMATION_REVISION_CONFIG_PATH = (
    ROOT
    / "experiment"
    / "skycausal"
    / "protocols"
    / "publication_confirmation_v2_1.json"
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
            "worker_remote_request_cleanup_complete": True,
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

    def test_confirmation_candidate_grid_is_independent_and_locked(self):
        config = load_publication_config(CONFIRMATION_CONFIG_PATH)
        candidates = publication_candidates(config)
        revision = load_publication_config(
            CONFIRMATION_REVISION_CONFIG_PATH,
            require_frozen=True,
        )

        self.assertEqual(len(candidates), 100)
        self.assertEqual(publication_candidates(revision), candidates)
        self.assertEqual(candidates[0]["state_seed"], 300)
        self.assertEqual(candidates[0]["planning_seed"], 6_010_300)
        self.assertEqual(candidates[0]["heldout_seed"], 7_010_300)
        self.assertEqual(candidates[-1]["state_seed"], 349)
        self.assertEqual(candidates[-1]["planning_seed"], 6_020_349)
        self.assertEqual(
            config["root_infrastructure_stress"][
                "forced_deadline_per_simulation_cap_ms"
            ],
            200,
        )

        tampered = copy.deepcopy(config)
        tampered["cohort"]["candidate_seed_start"] = 299
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tampered.json"
            path.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError,
                "candidate_seed_start",
            ):
                load_publication_config(path)

    def test_formal_load_rejects_implementation_gate(self):
        frozen = copy.deepcopy(self.config)
        frozen["status"] = "frozen_for_execution"
        implementation = copy.deepcopy(self.config)
        implementation["status"] = "implementation_gate"
        with tempfile.TemporaryDirectory() as directory:
            frozen_path = Path(directory) / "frozen.json"
            frozen_path.write_text(
                json.dumps(frozen),
                encoding="utf-8",
            )
            loaded = load_publication_config(
                frozen_path,
                require_frozen=True,
            )
            self.assertEqual(
                loaded["status"],
                "frozen_for_execution",
            )
            implementation_path = (
                Path(directory) / "implementation.json"
            )
            implementation_path.write_text(
                json.dumps(implementation),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "not frozen"):
                load_publication_config(
                    implementation_path,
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
        self.assertTrue(result["reported_selection_matches"])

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

    def test_complete_stratum_with_failed_audit_uses_fallback(self):
        costs = _costs("DE+LG-LaCAM", 10, 30)
        run = _root_run(
            topology="maze",
            topology_code=1,
            state_seed=200,
            role="planning",
            planning_costs=costs,
        )
        run["gate_checks"]["all_mapf_deadlines_accounted"] = False

        result = planning_selection(run, episode_cap=1000)

        self.assertFalse(result["root_complete"])
        self.assertTrue(result["used_fallback"])
        self.assertEqual(
            result["selected_profile"],
            RUNTIME_FALLBACK,
        )
        self.assertTrue(result["reported_selection_matches"])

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
        self.assertEqual(
            [
                row["root_coverage_count"]
                for row in analysis["budget_curve"]["rows"]
            ],
            [0, 3, 3, 3],
        )
        self.assertTrue(
            analysis["budget_curve"]["gate_passed"]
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
                "fjsp_cp_sat": "sha256:" + "e" * 64,
                "fjsp_de": "sha256:" + "1" * 64,
                "fjsp_pso": "sha256:" + "2" * 64,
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
            "FJSP_CP_SAT_IMAGE_DIGEST": "sha256:" + "e" * 64,
            "FJSP_DE_IMAGE_DIGEST": "sha256:" + "1" * 64,
            "FJSP_PSO_IMAGE_DIGEST": "sha256:" + "2" * 64,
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
        environment.update(
            {
                "FJSP_IMAGE_DIGEST": (
                    "sha256:"
                    "0cec9b5f10da492b799143205ae01e05"
                    "ad14815fb0bb1359b4b72fd5fd11a660"
                ),
                "FJSP_CP_SAT_IMAGE_DIGEST": (
                    "sha256:"
                    "0cec9b5f10da492b799143205ae01e05"
                    "ad14815fb0bb1359b4b72fd5fd11a660"
                ),
                "FJSP_DE_IMAGE_DIGEST": (
                    "sha256:"
                    "1a9504077db33b6b5536c94e34b9a15"
                    "acccf0aa5f2c9b880c8ef363096ddc6e8"
                ),
                "FJSP_PSO_IMAGE_DIGEST": (
                    "sha256:"
                    "08f48c437010490c598b5e9646500078"
                    "3589dceb4857b78ad41c453d51a54bfb"
                ),
                "MAPF_IMAGE_DIGEST": (
                    "sha256:"
                    "35a1600badd25ec60dd592819afc692ec"
                    "e3b6259c22dc1de417c308c51ae5c24"
                ),
            }
        )
        with patch.dict("os.environ", environment, clear=True):
            provenance = _runtime_provenance(self.config)
        self.assertTrue(provenance["profile_images_locked"])

        environment["FJSP_DE_IMAGE_DIGEST"] = (
            environment["FJSP_CP_SAT_IMAGE_DIGEST"]
        )
        with patch.dict("os.environ", environment, clear=True):
            with self.assertRaisesRegex(
                ValueError,
                "do not match profile",
            ):
                _runtime_provenance(self.config)

    def test_stress_manifest_binds_600_requests_and_artifacts(self):
        protocol_sha256 = "a" * 64
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stress_dir = root / "stress"
            log_dir = root / "logs" / "stress"
            stress_dir.mkdir(parents=True)
            log_dir.mkdir(parents=True)
            output = stress_dir / "deadline_stress.json"
            run_manifest = (
                stress_dir / "deadline_stress_manifest.json"
            )
            log = log_dir / "deadline_stress.log"
            output.write_text("{}\n", encoding="utf-8")
            run_manifest.write_text("{}\n", encoding="utf-8")
            log.write_text("passed\n", encoding="utf-8")
            payload = {
                "schema_version": STRESS_MANIFEST_SCHEMA_VERSION,
                "phase": "deadline-stress",
                "protocol_sha256": protocol_sha256,
                "config_sha256": _sha256_file(CONFIG_PATH),
                "request_count": 600,
                "checks": {"exact_request_count": True},
                "gate_passed": True,
                "runtime_provenance_lock": {
                    "profile_images_locked": True,
                },
                "provenance": {"valid": True},
                "pre_barrier": {"passed": True},
                "post_barrier": {"passed": True},
                "stress_output": _file_record(output, root),
                "run_manifest": _file_record(run_manifest, root),
                "log": _file_record(log, root),
                "elapsed_ms": 1.0,
                "command": ["fixture"],
            }
            payload["manifest_hash"] = _sha256_text(
                _canonical_json(payload)
            )
            manifest_path = root / "stress_manifest.json"
            manifest_path.write_text(
                _canonical_json(payload) + "\n",
                encoding="utf-8",
            )

            loaded = _load_stress_manifest(
                root,
                config_path=CONFIG_PATH,
                protocol_sha256=protocol_sha256,
            )
            self.assertTrue(loaded["gate_passed"])
            pair_payload = {
                "schema_version": PAIR_MANIFEST_SCHEMA_VERSION,
                "protocol_sha256": protocol_sha256,
                "config": {
                    "sha256": _sha256_file(CONFIG_PATH),
                },
                "runtime_provenance_lock": {
                    "profile_images_locked": True,
                },
                "deadline_stress_manifest": _file_record(
                    manifest_path,
                    root,
                ),
                "pairs": [],
            }
            pair_payload["manifest_hash"] = _sha256_text(
                _canonical_json(pair_payload)
            )
            pair_path = root / "pair_manifest.json"
            pair_path.write_text(
                _canonical_json(pair_payload) + "\n",
                encoding="utf-8",
            )
            _, pairs = _load_pair_manifest(
                pair_path,
                expected_protocol_sha256=protocol_sha256,
            )
            self.assertEqual(pairs, [])

            output.write_text('{"tampered":true}\n', encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError,
                "SHA256 mismatch",
            ):
                _load_stress_manifest(
                    root,
                    config_path=CONFIG_PATH,
                    protocol_sha256=protocol_sha256,
                )
            with self.assertRaisesRegex(
                ValueError,
                "stress_output SHA256 mismatch",
            ):
                _load_pair_manifest(
                    pair_path,
                    expected_protocol_sha256=protocol_sha256,
                )

    def test_root_stress_checks_distinguish_normal_and_deadline(self):
        normal = _root_run(
            topology="maze",
            topology_code=1,
            state_seed=140,
            role="planning",
            planning_costs=_costs("DE+EECBS", 10, 30),
        )
        normal["gate_passed"] = True
        normal["process_audits"] = [
            {"status": "completed"} for _ in ACTION_ORDER
        ]
        normal_checks = _root_stress_run_checks(
            normal,
            mode="normal",
            returncode=0,
        )
        self.assertTrue(all(normal_checks.values()))

        degraded = copy.deepcopy(normal)
        degraded["gate_passed"] = False
        degraded["gate_checks"]["root_coverage_complete"] = False
        degraded["decision"]["selected_action"]["action_id"] = (
            RUNTIME_FALLBACK
        )
        for evaluation in degraded["decision"]["evaluations"]:
            evaluation["simulation_attempts"][0][
                "accepted_for_backup"
            ] = False
        failed_attempt = degraded["decision"]["evaluations"][2][
            "simulation_attempts"
        ][0]
        failed_attempt["status"] = "failed"
        failed_attempt["metadata"]["failure_type"] = (
            "mapf_solver_fallback"
        )
        degraded_checks = _root_stress_run_checks(
            degraded,
            mode="normal",
            returncode=1,
        )
        self.assertTrue(all(degraded_checks.values()))
        failed_attempt["metadata"]["failure_type"] = "unexpected_error"
        invalid_checks = _root_stress_run_checks(
            degraded,
            mode="normal",
            returncode=1,
        )
        self.assertFalse(invalid_checks["normal_outcome_allowed"])

        forced = copy.deepcopy(normal)
        forced["gate_passed"] = False
        forced["gate_checks"]["root_coverage_complete"] = False
        forced["decision"]["selected_action"]["action_id"] = (
            RUNTIME_FALLBACK
        )
        forced["process_audits"] = [
            {"status": "hard_deadline_exceeded"}
            for _ in ACTION_ORDER
        ]
        for evaluation in forced["decision"]["evaluations"]:
            attempt = evaluation["simulation_attempts"][0]
            attempt["status"] = "hard_deadline"
            attempt["accepted_for_backup"] = False
            attempt["metadata"]["process_audit"]["status"] = (
                "hard_deadline_exceeded"
            )
        normal_deadline_checks = _root_stress_run_checks(
            forced,
            mode="normal",
            returncode=1,
        )
        self.assertTrue(all(normal_deadline_checks.values()))
        forced_checks = _root_stress_run_checks(
            forced,
            mode="forced_deadline",
            returncode=1,
        )
        self.assertTrue(all(forced_checks.values()))

        forced["gate_checks"]["all_services_quiescent"] = False
        failed_checks = _root_stress_run_checks(
            forced,
            mode="forced_deadline",
            returncode=1,
        )
        self.assertFalse(failed_checks["safety_gates_passed"])

    def test_root_stress_manifest_rejects_incomplete_schedule(self):
        protocol_sha256 = "b" * 64
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = {
                "schema_version": (
                    ROOT_STRESS_MANIFEST_SCHEMA_VERSION
                ),
                "phase": "root-infrastructure-stress",
                "protocol_sha256": protocol_sha256,
                "config_sha256": _sha256_file(
                    CONFIRMATION_CONFIG_PATH
                ),
                "expected_mode_counts": {
                    "normal": 25,
                    "forced_deadline": 25,
                },
                "observed_mode_counts": {
                    "normal": 25,
                    "forced_deadline": 24,
                },
                "record_count": 49,
                "checks": {"exact_mode_counts": False},
                "gate_passed": True,
                "runtime_provenance_lock": {
                    "profile_images_locked": True,
                },
                "records": [],
                "final_barrier": {"passed": True},
            }
            payload["manifest_hash"] = _sha256_text(
                _canonical_json(payload)
            )
            path = root / "root_stress_manifest.json"
            path.write_text(
                _canonical_json(payload) + "\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ValueError,
                "gate did not pass",
            ):
                _load_root_stress_manifest(
                    root,
                    config_path=CONFIRMATION_CONFIG_PATH,
                    protocol_sha256=protocol_sha256,
                )

            payload["record_count"] = 50
            path.write_text(
                _canonical_json(payload) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                ValueError,
                "manifest hash mismatch",
            ):
                _load_root_stress_manifest(
                    root,
                    config_path=CONFIRMATION_CONFIG_PATH,
                    protocol_sha256=protocol_sha256,
                )


if __name__ == "__main__":
    unittest.main()
