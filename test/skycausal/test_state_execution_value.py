from dataclasses import replace
import unittest

from experiment.skycausal.portfolio_sampling import (
    OptionProbeResult,
    SolverOption,
)
from experiment.skycausal.state_execution_value import (
    EXECUTION_VALUE_FEATURE_SCHEMA_VERSION,
    EXECUTION_VALUE_MODEL_SCHEMA_VERSION,
    ExecutionValueFeatureCollector,
    ExecutionValueProbeDecorator,
    LinearExecutionValuePredictor,
    build_execution_value_outcome,
    extract_execution_value_features,
    safe_execution_value_prediction,
)
from experiment.skycausal.solver_orchestration_contract import (
    PortableIncumbentBundle,
)
from sky_executor.grid_factory.factory.Component.JobSolver.plan_revision import (
    ResidualFJSPProblem,
    payload_sha256,
)


def _problem():
    return ResidualFJSPProblem(
        current_time=10,
        jobs=[
            {
                "job_id": 0,
                "release": 0,
                "operations": [
                    {
                        "operation": "0:0",
                        "op_id": 0,
                        "predecessor": None,
                        "status": "PENDING",
                        "commitment": "none",
                        "assigned_machine": None,
                        "release": 0,
                        "alternatives": [
                            {
                                "machine_id": 0,
                                "processing_time": 5,
                            },
                            {
                                "machine_id": 1,
                                "processing_time": 3,
                            },
                        ],
                    }
                ],
            }
        ],
        machines=[
            {
                "machine_id": 0,
                "location": [0, 0],
                "status": "DOWN",
                "repair_remaining": 10,
                "available_at": 20,
                "input_queue": [],
            },
            {
                "machine_id": 1,
                "location": [4, 4],
                "status": "OK",
                "repair_remaining": 0,
                "available_at": 10,
                "input_queue": [],
            },
        ],
        transports=[],
        frozen_operations=[],
        reschedulable_operations=["0:0"],
    )


def _option():
    return SolverOption(
        option_id="de",
        solver_id="fjsp.de",
        solver_version="v1",
        domain="fjsp",
        config={},
        budget_ms=1000,
    )


def _bundle(problem):
    certificate = {"passed": True}
    return PortableIncumbentBundle(
        domain="fjsp",
        problem_hash=problem.input_hash,
        snapshot_hash="1" * 64,
        scope_hash="2" * 64,
        incumbent_id="incumbent",
        payload={
            "schedule": [
                {
                    "job_id": 0,
                    "op_id": 0,
                    "machine_id": 1,
                    "start_time": 10,
                    "expected_end": 13,
                }
            ],
            "machine_assignments": {"0:0": 1},
            "transfer_requests": [
                {
                    "job_id": 0,
                    "op_id": 0,
                    "source": [0, 0],
                    "destination": [4, 4],
                    "ready_time": 10,
                }
            ],
        },
        objective_name="makespan",
        objective_value=3,
        producer_solver="fjsp.de",
        producer_config_hash="3" * 64,
        created_at_monotonic_ns=1,
        feasibility_status="certified",
        feasibility_certificate=certificate,
        certificate_scope="residual_fjsp",
        certificate_hash=payload_sha256(certificate),
        metadata={
            "solver_progress_trace_audit": {
                "event_count": 3,
                "improvement_count": 1,
                "initial_objective": 4,
                "terminal_objective": 3,
                "terminal_elapsed_ms": 400,
                "last_improvement_elapsed_ms": 300,
            }
        },
    )


def _state():
    return {
        "snapshot_hash": "1" * 64,
        "machines": [
            {
                "machine_id": 0,
                "status": "DOWN",
                "repair_remaining": 10,
                "current_operation": None,
                "queue": [],
            },
            {
                "machine_id": 1,
                "status": "OK",
                "repair_remaining": 0,
                "current_operation": None,
                "queue": ["0:0"],
            },
        ],
        "agent_tasks": [
            {
                "task_id": 1,
                "operation": "0:0",
                "loaded": True,
                "source": [0, 0],
                "destination": [4, 4],
            }
        ],
    }


def _model(*, authorized, development_only=False):
    return {
        "schema_version": EXECUTION_VALUE_MODEL_SCHEMA_VERSION,
        "model_id": "fixture-ridge-v1",
        "feature_schema_version": EXECUTION_VALUE_FEATURE_SCHEMA_VERSION,
        "target": "remaining_episode_timeline",
        "intercept": 100,
        "coefficients": {
            "plan.transfer_distance_total": 2,
            "state.reschedulable_operation_count": 3,
        },
        "feature_means": {
            "plan.transfer_distance_total": 0,
            "state.reschedulable_operation_count": 0,
        },
        "feature_scales": {
            "plan.transfer_distance_total": 1,
            "state.reschedulable_operation_count": 1,
        },
        "solver_bias": {"fjsp.de": 5},
        "residual_std": 4,
        "risk_beta": 1,
        "authorization": {"online_selection": authorized},
        "heldout_gates": {"passed": authorized},
        "development_only": development_only,
    }


def _prediction_kwargs():
    problem = _problem()
    return {
        "state_context": _state(),
        "problem": problem,
        "option": _option(),
        "bundle": _bundle(problem),
        "probe_budget_ms": 500,
        "elapsed_ms": 400,
    }


class ExecutionValueFeatureTest(unittest.TestCase):
    def test_features_cover_state_progress_and_plan(self):
        record = extract_execution_value_features(
            **_prediction_kwargs()
        )

        self.assertEqual(
            record["schema_version"],
            EXECUTION_VALUE_FEATURE_SCHEMA_VERSION,
        )
        features = record["features"]
        self.assertEqual(
            features["plan.transfer_distance_total"],
            8,
        )
        self.assertEqual(features["state.loaded_agent_count"], 1)
        self.assertEqual(features["progress.stagnation_ms"], 100)
        self.assertEqual(len(record["feature_hash"]), 64)

    def test_nullable_progress_fields_use_safe_defaults(self):
        kwargs = _prediction_kwargs()
        bundle = kwargs["bundle"]
        metadata = dict(bundle.metadata)
        trace = dict(metadata["solver_progress_trace_audit"])
        trace["last_improvement_elapsed_ms"] = None
        trace["initial_objective"] = None
        metadata["solver_progress_trace_audit"] = trace
        kwargs["bundle"] = replace(bundle, metadata=metadata)

        record = extract_execution_value_features(**kwargs)

        features = record["features"]
        self.assertEqual(features["progress.stagnation_ms"], 0)
        self.assertEqual(features["progress.initial_objective"], 3)


class ExecutionValuePredictorTest(unittest.TestCase):
    @staticmethod
    def _decorated_result(predictor):
        kwargs = _prediction_kwargs()
        bundle = kwargs["bundle"]

        def evaluator(*_args):
            return OptionProbeResult(
                status="completed",
                feasible=True,
                elapsed_ms=400,
                objective_value=3,
                metadata={
                    "bundle_hash": bundle.bundle_hash,
                    "instrumentation": {
                        "final_bundle": bundle.to_dict(),
                    },
                },
            )

        decorator = ExecutionValueProbeDecorator(
            evaluator,
            predictor=predictor,
            state_context=kwargs["state_context"],
            problem=kwargs["problem"],
        )
        return decorator(kwargs["option"], 500, 7, 0)

    def test_shadow_model_cannot_change_probe_objective(self):
        predictor = LinearExecutionValuePredictor(
            _model(authorized=True),
            allow_online_selection=False,
        )
        result = self._decorated_result(predictor)
        prediction = result.metadata["execution_value_prediction"]
        audit = result.metadata["backup_cost_audit"]

        self.assertEqual(prediction["status"], "predicted")
        self.assertFalse(prediction["selection_authorized"])
        self.assertEqual(result.objective_value, 3)
        self.assertFalse(audit["execution_value_used"])

    def test_authorized_model_defers_selection_until_commit(self):
        predictor = LinearExecutionValuePredictor(
            _model(authorized=True),
            allow_online_selection=True,
        )
        result = self._decorated_result(predictor)
        prediction = result.metadata["execution_value_prediction"]
        audit = result.metadata["backup_cost_audit"]

        self.assertTrue(prediction["selection_authorized"])
        self.assertEqual(result.objective_value, 3)
        self.assertFalse(audit["execution_value_used"])
        self.assertTrue(
            audit["execution_value_selection_deferred"]
        )
        self.assertTrue(
            audit["prediction_selection_authorized"]
        )
        self.assertEqual(audit["raw_probe_objective_value"], 3)

    def test_development_model_is_never_authorized(self):
        predictor = LinearExecutionValuePredictor(
            _model(
                authorized=True,
                development_only=True,
            ),
            allow_online_selection=True,
        )

        self.assertFalse(predictor.selection_authorized)

    def test_prediction_failure_does_not_fail_probe(self):
        class Broken:
            def predict(self, **_kwargs):
                raise RuntimeError("bad model")

        payload = safe_execution_value_prediction(
            Broken(),
            **_prediction_kwargs(),
        )

        self.assertEqual(payload["status"], "prediction_failure")
        self.assertFalse(payload["selection_authorized"])
        self.assertEqual(len(payload["feature_record"]["feature_hash"]), 64)

    def test_feature_collector_is_shadow_only(self):
        prediction = ExecutionValueFeatureCollector().predict(
            **_prediction_kwargs()
        )

        self.assertEqual(prediction.status, "features_only")
        self.assertFalse(prediction.selection_authorized)


class ExecutionValueOutcomeTest(unittest.TestCase):
    def test_outcome_links_selected_prediction_to_terminal_label(self):
        feature = {"feature_hash": "a" * 64}
        prediction = {
            "prediction_hash": "b" * 64,
            "feature_record": feature,
        }
        decision = {
            "selected_bundle_hash": "c" * 64,
            "sampling_decision": {
                "selected_option": {"option_id": "de"},
                "attempts": [
                    {
                        "result": {
                            "metadata": {
                                "bundle_hash": "c" * 64,
                                "execution_value_prediction": prediction,
                            }
                        }
                    }
                ],
            },
        }

        outcome = build_execution_value_outcome(
            decision=decision,
            event_timeline=100,
            terminal_timeline=150,
            episode_done=True,
            selection_policy="mcts",
        )

        self.assertEqual(outcome["target_value"], 50)
        self.assertEqual(outcome["selected_feature_hash"], "a" * 64)
        self.assertEqual(outcome["selected_prediction_hash"], "b" * 64)
        self.assertFalse(outcome["counterfactual_complete"])
        self.assertIsNone(outcome["decision_status"])

    def test_fallback_outcome_links_selected_probe_and_rebase(self):
        bundle_hash = "c" * 64
        decision = {
            "status": "fallback_stale_plan",
            "reason": "selected plan cannot be safely rebased",
            "freshness": {"rebase": {"passed": False}},
            "sampling_decision": {
                "selected_option": {"option_id": "de"},
                "attempts": [
                    {
                        "option_id": "de",
                        "accepted_for_backup": True,
                        "result": {
                            "feasible": True,
                            "metadata": {
                                "bundle_hash": bundle_hash,
                                "instrumentation": {
                                    "final_bundle": {
                                        "objective_value": 41,
                                    }
                                },
                                "execution_value_prediction": {
                                    "prediction_hash": "b" * 64,
                                    "feature_record": {
                                        "feature_hash": "a" * 64,
                                    },
                                },
                            },
                        },
                    }
                ],
            },
        }

        outcome = build_execution_value_outcome(
            decision=decision,
            event_timeline=100,
            terminal_timeline=150,
            episode_done=True,
            selection_policy="fixed",
        )

        self.assertEqual(
            outcome["decision_status"],
            "fallback_stale_plan",
        )
        self.assertFalse(outcome["plan_activated"])
        self.assertTrue(outcome["fallback"])
        self.assertFalse(outcome["rebase_passed"])
        self.assertEqual(outcome["selected_bundle_hash"], bundle_hash)
        self.assertEqual(outcome["selected_feature_hash"], "a" * 64)

    def test_keep_current_outcome_is_explicit(self):
        outcome = build_execution_value_outcome(
            decision={
                "status": "kept_current_plan",
                "reason": "explicit no-replanning baseline",
                "selected_action": {
                    "action_id": "keep_current",
                    "action_kind": "keep_current",
                    "action_hash": "d" * 64,
                    "option_id": None,
                },
            },
            event_timeline=100,
            terminal_timeline=140,
            episode_done=True,
            selection_policy="keep_current",
        )

        self.assertTrue(outcome["kept_current_plan"])
        self.assertFalse(outcome["plan_activated"])
        self.assertFalse(outcome["fallback"])
        self.assertEqual(outcome["target_value"], 40)
        self.assertEqual(
            outcome["selected_action_id"],
            "keep_current",
        )
        self.assertIsNone(outcome["selected_option_id"])

    def test_explicit_fallback_does_not_label_stale_bundle_selected(self):
        outcome = build_execution_value_outcome(
            decision={
                "status": "fallback_stale_plan",
                "reason": "no candidate survived freshness",
                "selected_bundle_hash": "c" * 64,
                "selected_action": {
                    "action_id": "keep_current",
                    "action_kind": "keep_current",
                    "action_hash": "d" * 64,
                    "option_id": None,
                },
                "sampling_decision": {
                    "selected_option": {"option_id": "de"},
                },
            },
            event_timeline=100,
            terminal_timeline=145,
            episode_done=True,
            selection_policy="mcts",
        )

        self.assertTrue(outcome["fallback"])
        self.assertTrue(outcome["kept_current_plan"])
        self.assertEqual(
            outcome["selected_action_kind"],
            "keep_current",
        )
        self.assertIsNone(outcome["selected_option_id"])
        self.assertIsNone(outcome["selected_bundle_hash"])


if __name__ == "__main__":
    unittest.main()
