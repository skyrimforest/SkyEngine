from dataclasses import replace
from pathlib import Path
import unittest

from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_manifest import SolverManifest


MANIFEST_DIR = (
    Path(__file__).resolve().parents[2]
    / "experiment"
    / "skycausal"
    / "manifests"
    / "fjsp"
)


class SolverManifestTest(unittest.TestCase):
    def setUp(self):
        self.catalog = SolverCatalog.load_directory(MANIFEST_DIR)

    def test_frozen_fjsp_manifests_load(self):
        self.assertEqual(
            self.catalog.solver_ids,
            ("fjsp.cp_sat", "fjsp.de", "fjsp.pso"),
        )
        self.assertEqual(len(self.catalog.catalog_hash), 64)
        self.assertTrue(
            all(
                manifest.admission_tier == "shadow"
                for manifest in self.catalog.manifests
            )
        )

    def test_manifest_hash_detects_tampering(self):
        record = self.catalog.get("fjsp.de").to_dict()
        record["default_config"]["popsize"] = 31

        with self.assertRaisesRegex(
            ValueError,
            "manifest hash mismatch",
        ):
            SolverManifest.from_dict(record)

    def test_unknown_config_key_is_rejected(self):
        manifest = self.catalog.get("fjsp.cp_sat")

        with self.assertRaisesRegex(ValueError, "unknown keys"):
            manifest.option_config({"unknown": 1})

    def test_out_of_range_config_is_rejected(self):
        manifest = self.catalog.get("fjsp.de")

        with self.assertRaisesRegex(ValueError, "must be <="):
            manifest.option_config({"Cr": 1.5})

    def test_runtime_seed_and_budget_binding_are_manifest_driven(self):
        manifest = self.catalog.get("fjsp.cp_sat")
        option = manifest.create_option(
            budget_ms=2000,
            required_capabilities=(
                "start_run",
                "live_observe",
                "request_stop",
            ),
        )

        config = manifest.execution_config(
            option.config,
            budget_ms=2000,
            planning_seed=1234,
        )

        self.assertEqual(config["seed"], 1234)
        self.assertEqual(config["time_limit"], 2.0)
        self.assertEqual(config["num_workers"], 1)

    def test_missing_capability_is_rejected_before_option_creation(self):
        manifest = self.catalog.get("fjsp.de")

        with self.assertRaisesRegex(
            ValueError,
            "lacks capabilities",
        ):
            manifest.create_option(
                budget_ms=1000,
                required_capabilities=("import_warm_start",),
            )

    def test_new_manifest_changes_catalog_without_controller_schema(self):
        cp_sat = self.catalog.get("fjsp.cp_sat")
        new_solver = replace(
            cp_sat,
            solver_id="fjsp.new_solver",
            service_url="http://new-solver:8002",
        )

        extended = SolverCatalog(
            (*self.catalog.manifests, new_solver)
        )
        option = extended.create_option(
            "fjsp.new_solver",
            budget_ms=1000,
        )

        self.assertIn("fjsp.new_solver", extended.solver_ids)
        self.assertEqual(option.solver_id, "fjsp.new_solver")
        self.assertNotEqual(
            extended.catalog_hash,
            self.catalog.catalog_hash,
        )

    def test_option_is_bound_to_catalog_manifest_hash(self):
        option = self.catalog.create_option(
            "fjsp.pso",
            budget_ms=1000,
        )
        changed = replace(
            self.catalog.get("fjsp.pso"),
            metadata={"revision": "changed"},
        )
        changed_catalog = SolverCatalog(
            (
                self.catalog.get("fjsp.cp_sat"),
                self.catalog.get("fjsp.de"),
                changed,
            )
        )

        with self.assertRaisesRegex(
            ValueError,
            "manifest hash does not match",
        ):
            changed_catalog.resolve_option(option)


if __name__ == "__main__":
    unittest.main()
