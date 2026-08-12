import json
import unittest
from pathlib import Path


class TwoStagePilotProtocolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2]
        path = (
            root
            / "experiment"
            / "skycausal"
            / "protocols"
            / "fjsp_two_stage_pilot_v0.json"
        )
        cls.protocol = json.loads(path.read_text())

    def test_execution_remains_blocked(self):
        self.assertEqual(
            self.protocol["status"],
            "SPEC_FROZEN_EXECUTION_BLOCKED",
        )
        self.assertGreater(
            len(self.protocol["pilot_arm_execution_blockers"]),
            0,
        )
        self.assertIn(
            "publication confirmation",
            self.protocol["claim_scope"]["forbidden"],
        )
        self.assertNotIn(
            "live cutoff runner with cooperative finalization reserve is not implemented",
            self.protocol["pilot_arm_execution_blockers"],
        )
        self.assertIn(
            "native checkpoint-resume control remains unsupported",
            self.protocol["confirmation_blockers"],
        )
        self.assertNotIn(
            "native checkpoint-resume control remains unsupported",
            self.protocol["pilot_arm_execution_blockers"],
        )
        runner = self.protocol["implementation_evidence"][
            "live_cutoff_runner"
        ]
        self.assertEqual(runner["status"], "DEVELOPMENT_VERIFIED")
        self.assertFalse(
            runner["synthetic_real_service_smoke"][
                "quality_claim_authorized"
            ]
        )

    def test_required_controls_cannot_be_substituted(self):
        controls = {
            item["id"]: item
            for item in self.protocol["controls"]
        }
        self.assertEqual(
            set(controls),
            {
                "a_uninterrupted",
                "a_native_checkpoint_resume",
                "b_full_budget",
                "a_to_b_cold",
                "a_to_b_warm",
            },
        )
        checkpoint = controls["a_native_checkpoint_resume"]
        self.assertEqual(checkpoint["availability"], "unsupported")
        self.assertEqual(
            checkpoint["substitution_forbidden"],
            "cold restart",
        )

    def test_budget_grid_is_exact_and_reserve_is_sealed(self):
        budget = self.protocol["budget"]
        reserve = budget["commit_reserve_ms"]
        fractions = budget["t1_fraction_grid"]
        for total in budget["total_wall_ms_grid"]:
            selection = total - reserve
            expected = [
                int(selection * fraction)
                for fraction in fractions
            ]
            self.assertEqual(
                budget["exact_t1_grid_ms"][str(total)],
                expected,
            )
            self.assertTrue(
                all(
                    value
                    + budget["cooperative_finalize_reserve_ms"]
                    < selection
                    for value in expected
                )
            )
        self.assertTrue(budget["reserve_borrowing_forbidden"])

    def test_pilot_and_confirmation_namespaces_are_disjoint(self):
        cohorts = self.protocol["cohorts"]
        pilot = cohorts["pilot"]
        confirmation = cohorts["confirmation_reservation"]
        pilot_states = set(
            range(
                pilot["candidate_state_seed_start"],
                pilot["candidate_state_seed_stop"] + 1,
            )
        )
        confirmation_states = set(
            range(
                confirmation["candidate_state_seed_start"],
                confirmation["candidate_state_seed_stop"] + 1,
            )
        )
        self.assertTrue(pilot_states.isdisjoint(confirmation_states))
        self.assertEqual(
            confirmation["access_policy"],
            "do_not_capture_or inspect during pilot",
        )

        seeds = self.protocol["seeds"]
        self.assertNotEqual(
            seeds["pilot_solver_base"],
            seeds["confirmation_solver_base"],
        )
        generated = set()
        for base in (
            seeds["pilot_solver_base"],
            seeds["confirmation_solver_base"],
        ):
            for topology in (1, 2):
                for state in sorted(
                    pilot_states | confirmation_states
                ):
                    for replicate in seeds["replicate_indices"]:
                        for solver_code in seeds[
                            "solver_codes"
                        ].values():
                            value = (
                                base
                                + topology
                                * seeds["topology_stride"]
                                + state * seeds["state_stride"]
                                + replicate
                                * seeds["replicate_stride"]
                                + solver_code
                            )
                            self.assertNotIn(value, generated)
                            generated.add(value)

    def test_workload_and_selection_rule_are_pre_registered(self):
        workload = self.protocol["expected_workload"]
        expected_sequences = (
            workload["snapshot_clusters"]
            * workload["replicates_per_cluster"]
            * workload["budget_points"]
            * workload[
                "unique_sequence_arms_per_budget_and_replicate"
            ]
        )
        self.assertEqual(
            workload["maximum_sequence_runs"],
            expected_sequences,
        )
        self.assertEqual(
            workload["maximum_solver_requests"],
            1944,
        )

        analysis = self.protocol["analysis"]
        self.assertEqual(
            len(analysis["primary_pilot_contrasts"]),
            3,
        )
        self.assertEqual(
            analysis["selection_rule"]["no_positive_cell"],
            "stop after pilot and do not authorize confirmation",
        )
        confirmation = analysis["future_confirmation"]
        self.assertEqual(
            confirmation["multiple_comparison_correction"],
            "Holm",
        )
        self.assertTrue(confirmation["paired_test_required"])
        self.assertTrue(
            confirmation["cluster_confidence_interval_required"]
        )

    def test_preflight_runtime_is_fully_frozen(self):
        preflight = self.protocol["preflight"]

        self.assertEqual(
            preflight["schema_version"],
            "skycausal.fjsp-cooperative-preflight.v1",
        )
        self.assertEqual(
            preflight["residual_problem_hash"],
            "da6425ed05ef48a1f0499735c0ad202298e26d891bb2e2869faad489850d302e",
        )
        self.assertEqual(
            preflight["execution_order"],
            "round_robin_de_pso_cp_sat_by_repetition",
        )
        self.assertEqual(
            (
                preflight["solver_budget_ms"],
                preflight["incumbent_wait_limit_ms"],
                preflight["poll_interval_ms"],
                preflight["finalization_timeout_ms"],
            ),
            (5000, 4500, 10, 250),
        )
        self.assertEqual(
            preflight["percentile_method"],
            "R7_linear",
        )
        self.assertEqual(
            preflight["solver_config_overrides"]["de"]["maxgen"],
            10000,
        )
        self.assertEqual(
            preflight["solver_config_overrides"]["pso"]["maxgen"],
            10000,
        )
        self.assertTrue(
            preflight["cooperative_stop_required_for_every_record"]
        )
        self.assertTrue(preflight["fail_fast"])


if __name__ == "__main__":
    unittest.main()
