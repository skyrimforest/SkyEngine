import hashlib
import json
import unittest

from experiment.skycausal.solver_orchestration_contract import (
    AdapterCapability,
    AdapterOperationAudit,
    NATIVE_CHECKPOINT_SCHEMA_VERSION,
    PORTABLE_INCUMBENT_SCHEMA_VERSION,
    NativeSolverCheckpoint,
    OperationStatus,
    PortableIncumbentBundle,
    SolverAdapterDescriptor,
    SolverCompatibilityMatrix,
    SolverDomain,
    SolverTransferRule,
    TransitionMode,
)
from sky_executor.grid_factory.factory.Component.JobSolver.http_solver.online_fjsp_gateway import (
    OnlineFJSPGatewayError,
    encode_cp_sat_request,
)
from sky_executor.grid_factory.factory.Component.JobSolver.plan_revision import (
    ResidualFJSPProblem,
)


def _digest(label):
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _base_capabilities():
    return frozenset(
        {
            AdapterCapability.START,
            AdapterCapability.OBSERVE,
            AdapterCapability.CONTINUE_RUN,
            AdapterCapability.STOP,
            AdapterCapability.CLEANUP,
            AdapterCapability.AUDIT,
        }
    )


def _descriptor(
    solver_id,
    *,
    domain=SolverDomain.FJSP,
    capabilities=(),
):
    return SolverAdapterDescriptor(
        solver_id=solver_id,
        solver_version="1.0",
        domain=domain,
        config_hash=_digest(f"{solver_id}-config"),
        capabilities=frozenset(capabilities),
        portable_bundle_schema_versions=(
            PORTABLE_INCUMBENT_SCHEMA_VERSION,
        ),
        native_checkpoint_schema_versions=(
            NATIVE_CHECKPOINT_SCHEMA_VERSION,
        ),
        safe_switch_boundaries=("no_loaded_transport",),
    )


class PortableIncumbentBundleTest(unittest.TestCase):
    def _bundle(self):
        certificate = {
            "checker": "fjsp-feasibility-v1",
            "passed": True,
        }
        return PortableIncumbentBundle(
            domain=SolverDomain.FJSP,
            problem_hash=_digest("problem"),
            snapshot_hash=_digest("snapshot"),
            scope_hash=_digest("scope"),
            incumbent_id="incumbent-1",
            payload={
                "schedule": {
                    "0:0": {"machine": 1, "start": 0, "end": 3}
                }
            },
            objective_name="makespan",
            objective_value=10,
            lower_bound=8,
            bound_scope="remaining_fjsp",
            bound_source="cp_sat",
            bound_assumption_hash=_digest("bound-assumptions"),
            optimality_gap=0.2,
            feasibility_status="certified",
            feasibility_certificate=certificate,
            certificate_scope="fjsp",
            certificate_hash=_digest(
                '{"checker":"fjsp-feasibility-v1","passed":true}'
            ),
            producer_solver="cp_sat",
            producer_config_hash=_digest("cp-sat-config"),
            created_at_monotonic_ns=100,
        )

    def test_bundle_round_trip_preserves_hash(self):
        bundle = self._bundle()

        restored = PortableIncumbentBundle.from_dict(
            bundle.to_dict()
        )

        self.assertEqual(restored.bundle_hash, bundle.bundle_hash)
        self.assertEqual(restored.to_dict(), bundle.to_dict())

    def test_bundle_hash_rejects_tampered_objective(self):
        record = self._bundle().to_dict()
        record["objective_value"] = 9

        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            PortableIncumbentBundle.from_dict(record)

    def test_lower_bound_requires_auditable_scope(self):
        with self.assertRaisesRegex(ValueError, "bound_scope"):
            PortableIncumbentBundle(
                domain="fjsp",
                problem_hash=_digest("problem"),
                snapshot_hash=_digest("snapshot"),
                scope_hash=_digest("scope"),
                incumbent_id="incumbent-1",
                payload={"schedule": {"0:0": {}}},
                objective_name="makespan",
                objective_value=10,
                lower_bound=8,
                producer_solver="cp_sat",
                producer_config_hash=_digest("config"),
                created_at_monotonic_ns=100,
            )

    def test_certificate_hash_must_cover_certificate(self):
        with self.assertRaisesRegex(
            ValueError,
            "certificate_hash does not match",
        ):
            PortableIncumbentBundle(
                domain="fjsp",
                problem_hash=_digest("problem"),
                snapshot_hash=_digest("snapshot"),
                scope_hash=_digest("scope"),
                incumbent_id="incumbent-1",
                payload={"schedule": {"0:0": {}}},
                objective_name="makespan",
                objective_value=10,
                feasibility_status="certified",
                feasibility_certificate={"passed": True},
                certificate_scope="fjsp",
                certificate_hash=_digest("unrelated"),
                producer_solver="cp_sat",
                producer_config_hash=_digest("config"),
                created_at_monotonic_ns=100,
            )


class FJSPWarmStartEncodingTest(unittest.TestCase):
    @staticmethod
    def _problem():
        return ResidualFJSPProblem(
            current_time=10,
            jobs=[
                {
                    "job_id": 7,
                    "release": 0,
                    "operations": [
                        {
                            "operation": "7:0",
                            "op_id": 0,
                            "predecessor": None,
                            "status": "FINISHED",
                            "commitment": "completed",
                            "assigned_machine": 0,
                            "alternatives": [
                                {
                                    "machine_id": 0,
                                    "processing_time": 2,
                                }
                            ],
                        },
                        {
                            "operation": "7:1",
                            "op_id": 1,
                            "predecessor": "7:0",
                            "status": "PENDING",
                            "commitment": "none",
                            "assigned_machine": None,
                            "alternatives": [
                                {
                                    "machine_id": 0,
                                    "processing_time": 3,
                                },
                                {
                                    "machine_id": 1,
                                    "processing_time": 2,
                                },
                            ],
                        },
                    ],
                }
            ],
            machines=[
                {
                    "machine_id": 0,
                    "location": [0, 0],
                    "available_at": 10,
                    "current_operation": None,
                },
                {
                    "machine_id": 1,
                    "location": [1, 0],
                    "available_at": 10,
                    "current_operation": None,
                },
            ],
            transports=[],
            frozen_operations=["7:0"],
            reschedulable_operations=["7:1"],
        )

    @classmethod
    def _bundle(cls, problem=None):
        problem = problem or cls._problem()
        certificate = {"checker": "fixture", "passed": True}
        return PortableIncumbentBundle(
            domain="fjsp",
            problem_hash=problem.input_hash,
            snapshot_hash=_digest("snapshot"),
            scope_hash=_digest("scope"),
            incumbent_id="de-incumbent",
            payload={
                "schedule": [
                    {
                        "job_id": 7,
                        "op_id": 1,
                        "machine_id": 1,
                        "start_time": 12,
                        "expected_end": 14,
                    }
                ]
            },
            objective_name="makespan",
            objective_value=4,
            feasibility_status="certified",
            feasibility_certificate=certificate,
            certificate_scope="fjsp",
            certificate_hash=_digest(
                '{"checker":"fixture","passed":true}'
            ),
            producer_solver="de",
            producer_config_hash=_digest("de-config"),
            created_at_monotonic_ns=100,
        )

    def test_bundle_maps_original_operation_to_residual_id(self):
        problem = self._problem()

        payload, adapter = encode_cp_sat_request(
            problem,
            {"time_limit": 1, "num_workers": 1, "seed": 7},
            warm_start_bundle=self._bundle(problem).to_dict(),
        )

        self.assertEqual(adapter["expected_operation_count"], 1)
        self.assertEqual(
            payload["warm_start"]["machine_actions"],
            [
                {
                    "job_id": 0,
                    "op_id": 0,
                    "machine_id": 1,
                    "start_time": 2,
                }
            ],
        )
        self.assertEqual(
            payload["warm_start"]["source_incumbent_id"],
            "de-incumbent",
        )

    def test_bundle_problem_mismatch_is_rejected(self):
        problem = self._problem()
        bundle = self._bundle(problem).to_dict()
        bundle["problem_hash"] = _digest("other-problem")
        unsigned = {
            key: value
            for key, value in bundle.items()
            if key != "bundle_hash"
        }
        bundle["bundle_hash"] = hashlib.sha256(
            json.dumps(
                unsigned,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()

        with self.assertRaisesRegex(
            OnlineFJSPGatewayError,
            "problem hash mismatch",
        ):
            encode_cp_sat_request(
                problem,
                {"time_limit": 1},
                warm_start_bundle=bundle,
            )


class NativeSolverCheckpointTest(unittest.TestCase):
    def test_checkpoint_round_trip_is_solver_specific(self):
        checkpoint = NativeSolverCheckpoint(
            domain="fjsp",
            solver_id="de",
            solver_version="1.2",
            config_hash=_digest("de-config"),
            problem_hash=_digest("problem"),
            snapshot_hash=_digest("snapshot"),
            checkpoint_uri="file:///tmp/de-checkpoint.json",
            checkpoint_sha256=_digest("checkpoint-bytes"),
            created_at_monotonic_ns=200,
        )

        restored = NativeSolverCheckpoint.from_dict(
            checkpoint.to_dict()
        )

        self.assertEqual(restored.solver_id, "de")
        self.assertEqual(
            restored.checkpoint_record_hash,
            checkpoint.checkpoint_record_hash,
        )


class AdapterOperationAuditTest(unittest.TestCase):
    def test_unsupported_operation_must_be_explicit(self):
        audit = AdapterOperationAudit(
            solver_id="de",
            operation=AdapterCapability.NATIVE_CHECKPOINT,
            supported=False,
            status=OperationStatus.UNSUPPORTED,
            started_at_monotonic_ns=10,
            completed_at_monotonic_ns=10,
        )

        self.assertEqual(audit.wall_time_ms, 0)
        self.assertFalse(audit.to_dict()["supported"])

    def test_supported_operation_cannot_claim_unsupported(self):
        with self.assertRaisesRegex(
            ValueError,
            "supported operation cannot",
        ):
            AdapterOperationAudit(
                solver_id="de",
                operation="observe",
                supported=True,
                status="unsupported",
                started_at_monotonic_ns=10,
                completed_at_monotonic_ns=10,
            )


class SolverCompatibilityMatrixTest(unittest.TestCase):
    def test_unknown_pair_is_denied_by_default(self):
        matrix = SolverCompatibilityMatrix(
            version="v1",
            descriptors=(
                _descriptor(
                    "de",
                    capabilities=_base_capabilities(),
                ),
                _descriptor(
                    "cp_sat",
                    capabilities=_base_capabilities(),
                ),
            ),
            rules=(),
        )

        decision = matrix.evaluate(
            "de",
            "cp_sat",
            TransitionMode.COLD_SWITCH,
        )

        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reasons, ("rule_not_registered",))

    def test_valid_warm_pair_requires_full_lifecycle(self):
        source_capabilities = _base_capabilities() | {
            AdapterCapability.EXPORT_INCUMBENT
        }
        target_capabilities = _base_capabilities() | {
            AdapterCapability.IMPORT_WARM_START
        }
        rule = SolverTransferRule(
            source_solver="de",
            target_solver="cp_sat",
            transition_mode=TransitionMode.WARM_SWITCH,
            allowed=True,
            portable_schema_version=(
                PORTABLE_INCUMBENT_SCHEMA_VERSION
            ),
            safe_switch_boundary="no_loaded_transport",
        )
        matrix = SolverCompatibilityMatrix(
            version="v1",
            descriptors=(
                _descriptor(
                    "de",
                    capabilities=source_capabilities,
                ),
                _descriptor(
                    "cp_sat",
                    capabilities=target_capabilities,
                ),
            ),
            rules=(rule,),
        )

        decision = matrix.evaluate(
            "de",
            "cp_sat",
            "warm_switch",
        )

        self.assertTrue(decision.allowed)
        self.assertEqual(decision.reasons, ())
        self.assertEqual(len(matrix.to_dict()["matrix_hash"]), 64)

        restored = SolverCompatibilityMatrix.from_dict(
            matrix.to_dict()
        )
        self.assertTrue(
            restored.evaluate(
                "de",
                "cp_sat",
                "warm_switch",
            ).allowed
        )
        self.assertEqual(restored.to_dict(), matrix.to_dict())

    def test_matrix_hash_rejects_tampered_rule(self):
        source_capabilities = _base_capabilities() | {
            AdapterCapability.EXPORT_INCUMBENT
        }
        target_capabilities = _base_capabilities() | {
            AdapterCapability.IMPORT_WARM_START
        }
        matrix = SolverCompatibilityMatrix(
            version="v1",
            descriptors=(
                _descriptor(
                    "de",
                    capabilities=source_capabilities,
                ),
                _descriptor(
                    "cp_sat",
                    capabilities=target_capabilities,
                ),
            ),
            rules=(
                SolverTransferRule(
                    source_solver="de",
                    target_solver="cp_sat",
                    transition_mode="warm_switch",
                    allowed=True,
                    portable_schema_version=(
                        PORTABLE_INCUMBENT_SCHEMA_VERSION
                    ),
                    safe_switch_boundary="no_loaded_transport",
                ),
            ),
        )
        record = matrix.to_dict()
        record["version"] = "tampered"

        with self.assertRaisesRegex(ValueError, "matrix hash mismatch"):
            SolverCompatibilityMatrix.from_dict(record)

    def test_allowed_warm_pair_rejects_missing_import(self):
        with self.assertRaisesRegex(
            ValueError,
            "target_missing:import_warm_start",
        ):
            SolverCompatibilityMatrix(
                version="v1",
                descriptors=(
                    _descriptor(
                        "de",
                        capabilities=(
                            _base_capabilities()
                            | {
                                AdapterCapability.EXPORT_INCUMBENT
                            }
                        ),
                    ),
                    _descriptor(
                        "cp_sat",
                        capabilities=_base_capabilities(),
                    ),
                ),
                rules=(
                    SolverTransferRule(
                        source_solver="de",
                        target_solver="cp_sat",
                        transition_mode="warm_switch",
                        allowed=True,
                        portable_schema_version=(
                            PORTABLE_INCUMBENT_SCHEMA_VERSION
                        ),
                        safe_switch_boundary=(
                            "no_loaded_transport"
                        ),
                    ),
                ),
            )

    def test_same_domain_rule_rejects_fjsp_to_mapf_switch(self):
        with self.assertRaisesRegex(
            ValueError,
            "same_domain_required",
        ):
            SolverCompatibilityMatrix(
                version="v1",
                descriptors=(
                    _descriptor(
                        "de",
                        capabilities=_base_capabilities(),
                    ),
                    _descriptor(
                        "eecbs",
                        domain=SolverDomain.MAPF,
                        capabilities=_base_capabilities(),
                    ),
                ),
                rules=(
                    SolverTransferRule(
                        source_solver="de",
                        target_solver="eecbs",
                        transition_mode="cold_switch",
                        allowed=True,
                    ),
                ),
            )

    def test_native_resume_requires_same_solver_and_capabilities(self):
        capabilities = _base_capabilities() | {
            AdapterCapability.NATIVE_CHECKPOINT,
            AdapterCapability.NATIVE_RESUME,
        }
        matrix = SolverCompatibilityMatrix(
            version="v1",
            descriptors=(
                _descriptor("de", capabilities=capabilities),
            ),
            rules=(
                SolverTransferRule(
                    source_solver="de",
                    target_solver="de",
                    transition_mode="native_checkpoint_resume",
                    allowed=True,
                ),
            ),
        )

        self.assertTrue(
            matrix.evaluate(
                "de",
                "de",
                "native_checkpoint_resume",
            ).allowed
        )


if __name__ == "__main__":
    unittest.main()
