import unittest
from types import SimpleNamespace

from experiment.skycausal.decision_backend import SolverProfile
from experiment.skycausal.solver_profile_activation import (
    FJSPRuntimeProfile,
    MAPFRuntimeProfile,
    SolverProfileActivator,
)
from sky_executor.grid_factory.factory.Component.JobSolver.http_solver.online_fjsp_gateway import (
    OnlineFJSPGateway,
)
from sky_executor.grid_factory.factory.Component.JobSolver.http_solver.replayable_http_job_solver import (
    ReplayableHTTPJobSolver,
)
from sky_executor.grid_factory.factory.Component.RouteSolver.http_solver.http_route_solver import (
    RollingMAPFHTTPRouteSolver,
)


class SolverProfileActivationTest(unittest.TestCase):
    @staticmethod
    def _job_solver():
        gateway = OnlineFJSPGateway(
            service_url="http://old-fjsp:8002",
            config={
                "time_limit": 1,
                "num_workers": 1,
                "seed": 7,
            },
        )
        gateway._artifact_cache["old"] = {"artifact": True}
        return ReplayableHTTPJobSolver(
            gateway=gateway,
            algorithm="cp_sat_old",
        )

    @staticmethod
    def _route_solver():
        solver = RollingMAPFHTTPRouteSolver(
            service_url="http://old-mapf:8001",
            time_limit_ms=50,
            seed=7,
        )
        solver._goal_signature = ("old",)
        solver._expected_positions = [(1, 1)]
        solver._steps_since_replan = 3
        solver._remote_init_payload = {"starts": [[1, 1]]}
        solver._remote_steps_consumed = 3
        solver._remote_consumed_actions = [[0], [1], [2]]
        return solver

    @staticmethod
    def _activator():
        return SolverProfileActivator(
            fjsp_profiles={
                "cp_sat_200ms": FJSPRuntimeProfile(
                    service_url="http://new-fjsp:8002",
                    algorithm="cp_sat",
                    config={
                        "time_limit": 0.2,
                        "num_workers": 1,
                        "seed": 11,
                    },
                    timeout_seconds=2,
                )
            },
            mapf_profiles={
                "eecbs_200ms": MAPFRuntimeProfile(
                    service_url="http://new-mapf:8001",
                    config={
                        "time_limit_ms": 200,
                        "suboptimality": 1.2,
                        "seed": 11,
                    },
                    timeout_seconds=2,
                )
            },
        )

    def test_joint_profile_changes_physical_endpoints_and_config(self):
        job_solver = self._job_solver()
        job_solver.gateway.set_request_id_prefix("root-worker-1")
        route_solver = self._route_solver()
        coordinator = SimpleNamespace(
            job_solver=job_solver,
            route_solver=route_solver,
        )
        profile = SolverProfile(
            name="balanced",
            fjsp_profile="cp_sat_200ms",
            mapf_profile="eecbs_200ms",
        )

        audit = self._activator()(
            SimpleNamespace(
                active_transfers=[],
                agv_current_task=[],
            ),
            coordinator,
            profile,
        )

        self.assertEqual(
            job_solver.service_url,
            "http://new-fjsp:8002",
        )
        self.assertEqual(job_solver.solver_config["time_limit"], 0.2)
        self.assertEqual(job_solver.gateway.budget_ms, 200)
        self.assertEqual(job_solver.gateway.service_url, job_solver.service_url)
        self.assertEqual(job_solver.gateway._artifact_cache, {})
        self.assertEqual(
            job_solver.gateway._request_id_prefix,
            "root-worker-1",
        )
        self.assertEqual(
            route_solver.service_url,
            "http://new-mapf:8001",
        )
        self.assertEqual(route_solver.time_limit_ms, 200)
        self.assertIsNone(route_solver._goal_signature)
        self.assertIsNone(route_solver._remote_init_payload)
        self.assertEqual(route_solver._remote_steps_consumed, 0)
        self.assertEqual(audit["status"], "applied")
        self.assertEqual(len(audit["activation_hash"]), 64)
        self.assertTrue(
            audit["fjsp_activation"]["cache_reset"]
        )
        self.assertTrue(
            audit["mapf_activation"]["trajectory_cache_reset"]
        )

    def test_loaded_transport_rejects_joint_switch_before_mutation(self):
        job_solver = self._job_solver()
        route_solver = self._route_solver()
        coordinator = SimpleNamespace(
            job_solver=job_solver,
            route_solver=route_solver,
        )
        loaded_task = SimpleNamespace(pickup_time=4, finish_time=-1)
        profile = SolverProfile(
            name="balanced",
            fjsp_profile="cp_sat_200ms",
            mapf_profile="eecbs_200ms",
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "unsafe during loaded transport",
        ):
            self._activator()(
                SimpleNamespace(
                    active_transfers=[loaded_task],
                    agv_current_task=[loaded_task],
                ),
                coordinator,
                profile,
            )

        self.assertEqual(job_solver.service_url, "http://old-fjsp:8002")
        self.assertEqual(route_solver.service_url, "http://old-mapf:8001")
        self.assertEqual(route_solver._remote_steps_consumed, 3)

    def test_fjsp_only_profile_does_not_require_route_solver(self):
        job_solver = self._job_solver()
        profile = SolverProfile(
            name="fjsp-only",
            fjsp_profile="cp_sat_200ms",
        )

        audit = self._activator()(
            object(),
            SimpleNamespace(job_solver=job_solver, route_solver=None),
            profile,
        )

        self.assertEqual(audit["status"], "applied")
        self.assertIsNone(audit["mapf_activation"])
        self.assertEqual(
            job_solver.gateway.config["num_workers"],
            1,
        )

    def test_unregistered_profile_is_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "unregistered FJSP profile",
        ):
            self._activator()(
                object(),
                SimpleNamespace(
                    job_solver=self._job_solver(),
                    route_solver=None,
                ),
                SolverProfile(
                    name="unknown",
                    fjsp_profile="not-registered",
                ),
            )

    def test_unknown_mapf_runtime_field_is_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "unknown MAPF runtime config",
        ):
            MAPFRuntimeProfile(
                service_url="http://mapf:8001",
                config={"ignored_parameter": 1},
            )


if __name__ == "__main__":
    unittest.main()
