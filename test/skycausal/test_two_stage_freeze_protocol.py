import hashlib
import json
import unittest
from pathlib import Path


class TwoStageFreezeProtocolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2]
        path = (
            root
            / "experiment"
            / "skycausal"
            / "protocols"
            / "fjsp_two_stage_freeze_spec_v0.json"
        )
        cls.spec = json.loads(path.read_text())
        cls.spec_path = path
        result_path = path.with_name(
            "fjsp_two_stage_freeze_result_v0.json"
        )
        cls.result = json.loads(result_path.read_text())

    def test_commits_and_images_are_exactly_bound(self):
        code = self.spec["code"]
        images = self.spec["images"]

        self.assertEqual(
            images["skyengine"]["oci_revision"],
            code["skyengine"]["freeze_commit"],
        )
        for solver_id in ("de", "pso", "cp_sat"):
            self.assertEqual(
                images[solver_id]["oci_revision"],
                code["fjsp"]["freeze_commit"],
            )
        for image in images.values():
            self.assertRegex(image["id"], r"^sha256:[0-9a-f]{64}$")

    def test_validation_is_frozen_before_execution(self):
        validation = self.spec["validation"]

        self.assertEqual(
            self.spec["status"],
            "FROZEN_VALIDATION_PENDING",
        )
        self.assertEqual(validation["repetitions_per_solver"], 50)
        self.assertEqual(validation["total_request_count"], 150)
        self.assertEqual(validation["percentile_method"], "R7_linear")
        self.assertEqual(validation["finalization_p99_ms_max"], 200)
        self.assertEqual(validation["finalization_max_ms_max"], 250)
        self.assertEqual(validation["failure_count_max"], 0)
        self.assertTrue(validation["fail_fast"])

    def test_no_execution_or_claim_is_authorized(self):
        authorization = self.spec["authorization"]

        self.assertFalse(authorization["exact_image_validation"])
        self.assertFalse(authorization["pilot_snapshot_capture"])
        self.assertFalse(authorization["pilot_arm_execution"])
        self.assertFalse(authorization["confirmation_access"])
        self.assertFalse(authorization["quality_claim"])

    def test_result_is_signed_and_bound_to_spec(self):
        unsigned_result = dict(self.result)
        expected_result_hash = unsigned_result.pop("result_hash")
        actual_result_hash = hashlib.sha256(
            json.dumps(
                unsigned_result,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        spec_hash = hashlib.sha256(
            self.spec_path.read_bytes()
        ).hexdigest()

        self.assertEqual(self.result["status"], "PASS")
        self.assertEqual(actual_result_hash, expected_result_hash)
        self.assertEqual(self.result["spec"]["sha256"], spec_hash)
        self.assertEqual(
            self.result["artifact"]["record_count"],
            150,
        )
        self.assertTrue(
            self.result["verification"]["manifest_chain_valid"]
        )

    def test_result_authorizes_capture_only(self):
        authorization = self.result["authorization"]

        self.assertTrue(authorization["exact_image_validation"])
        self.assertTrue(authorization["pilot_snapshot_capture"])
        self.assertFalse(
            authorization["pilot_snapshot_capture_performed"]
        )
        self.assertFalse(authorization["pilot_arm_execution"])
        self.assertFalse(authorization["confirmation_access"])
        self.assertFalse(authorization["quality_claim"])


if __name__ == "__main__":
    unittest.main()
