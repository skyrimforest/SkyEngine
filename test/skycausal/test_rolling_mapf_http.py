import copy
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import requests

from sky_executor.grid_factory.factory.Component.RouteSolver.http_solver.http_route_solver import (
    MAPFPlanningError,
    RollingMAPFHTTPRouteSolver,
)
from sky_executor.grid_factory.factory.Utils.structure import RoutingTask


class _Response:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        return None

    def json(self):
        return self._data


class _FailingResponse(_Response):
    status_code = 503

    def raise_for_status(self):
        raise requests.HTTPError("503 solver failure", response=self)


class RollingMAPFHTTPRouteSolverTest(unittest.TestCase):
    def test_solver_request_propagates_absolute_deadline(self):
        solver = RollingMAPFHTTPRouteSolver(
            timeout=6.0,
            cancellation_grace_ms=50,
            cancel_ack_timeout_ms=250,
        )
        calls = []

        def post(url, json, timeout):
            calls.append((url, copy.deepcopy(json), timeout))
            return _Response({"status": "initialized"})

        before = time.time_ns()
        with patch(
            "sky_executor.grid_factory.factory.Component.RouteSolver."
            "http_solver.http_route_solver.requests.post",
            side_effect=post,
        ):
            _, control = solver._post_solver_request(
                "init",
                {"config": {"time_limit_ms": 200}},
                200,
            )
        after = time.time_ns()

        _, payload, timeout = calls[0]
        self.assertTrue(payload["request_id"].startswith("mapf-"))
        self.assertTrue(
            payload["session_id"].startswith("mapf-session-")
        )
        self.assertEqual(
            payload["request_id"],
            control["request_id"],
        )
        self.assertGreaterEqual(
            payload["hard_deadline_unix_ns"],
            before + 200_000_000,
        )
        self.assertLessEqual(
            payload["hard_deadline_unix_ns"],
            after + 200_000_000,
        )
        self.assertEqual(timeout, (0.2, 0.5))

    def test_remote_session_prefix_also_prefixes_request_id(self):
        solver = RollingMAPFHTTPRouteSolver(timeout=6.0)
        solver.set_remote_session_prefix("root-worker-1")
        calls = []

        def post(url, json, timeout):
            calls.append((url, copy.deepcopy(json), timeout))
            return _Response({"status": "initialized"})

        with patch(
            "sky_executor.grid_factory.factory.Component.RouteSolver."
            "http_solver.http_route_solver.requests.post",
            side_effect=post,
        ):
            solver._post_solver_request(
                "init",
                {"config": {"time_limit_ms": 200}},
                200,
            )

        payload = calls[0][1]
        self.assertTrue(
            payload["request_id"].startswith(
                "root-worker-1-mapf-"
            )
        )
        self.assertTrue(
            payload["session_id"].startswith("root-worker-1-")
        )

    def test_transport_timeout_sends_explicit_cancel(self):
        solver = RollingMAPFHTTPRouteSolver(
            timeout=6.0,
            cancellation_grace_ms=50,
            cancel_ack_timeout_ms=250,
        )
        calls = []

        def post(url, json, timeout):
            calls.append((url, copy.deepcopy(json), timeout))
            if "/cancel/" in url:
                return _Response({"status": "cancelled"})
            raise requests.Timeout("read timeout")

        with patch(
            "sky_executor.grid_factory.factory.Component.RouteSolver."
            "http_solver.http_route_solver.requests.post",
            side_effect=post,
        ):
            with self.assertRaises(requests.Timeout) as caught:
                solver._post_solver_request(
                    "init",
                    {"config": {"time_limit_ms": 100}},
                    100,
                )

        request_id = calls[0][1]["request_id"]
        self.assertEqual(
            calls[1][0],
            f"{solver.service_url}/cancel/{request_id}",
        )
        self.assertEqual(calls[1][1], {"reason": "client_timeout"})
        self.assertEqual(
            caught.exception.mapf_request_control["cancel"]["status"],
            "cancelled",
        )

    def test_hard_deadline_falls_back_to_wait_and_replan(self):
        solver = RollingMAPFHTTPRouteSolver(
            seed=42,
            max_init_retries=0,
        )
        response = _FailingResponse(
            {
                "status": "solver_failure",
                "failure_type": "hard_deadline",
                "error": "eecbs reached hard deadline",
                "deadline_audit": {
                    "status": "hard_deadline_exceeded",
                    "stopped_by": "hard_deadline",
                },
            }
        )
        calls = []

        def post(url, json, timeout):
            calls.append(url.rsplit("/", 1)[-1])
            return response

        obs = [
            {
                "global_obstacles": np.zeros((3, 3), dtype=np.int8),
                "global_xy": (0, 0),
                "global_target_xy": (2, 2),
            }
        ]
        with patch(
            "sky_executor.grid_factory.factory.Component.RouteSolver."
            "http_solver.http_route_solver.requests.post",
            side_effect=post,
        ):
            actions = solver.plan(obs)

        self.assertEqual(actions, [0])
        self.assertEqual(calls, ["init"])
        self.assertIsNone(solver._goal_signature)
        self.assertTrue(solver.query_events[-1]["fallback_used"])
        self.assertEqual(
            solver.query_events[-1]["fallback_policy"],
            "wait_and_replan",
        )
        self.assertEqual(
            solver.query_events[-1]["failure_attempts"][0][
                "deadline_audit"
            ]["status"],
            "hard_deadline_exceeded",
        )

    def test_retries_share_one_replan_deadline(self):
        solver = RollingMAPFHTTPRouteSolver(
            seed=42,
            time_limit_ms=1000,
            max_init_retries=1,
        )
        response = _FailingResponse(
            {
                "status": "solver_failure",
                "failure_type": "no_solution",
                "error": "no path",
            }
        )
        payloads = []

        def post(url, json, timeout):
            payloads.append(copy.deepcopy(json))
            return response

        with patch(
            "sky_executor.grid_factory.factory.Component.RouteSolver."
            "http_solver.http_route_solver.requests.post",
            side_effect=post,
        ):
            with self.assertRaises(MAPFPlanningError):
                solver._initialize_plan(
                    np.zeros((3, 3), dtype=np.int8),
                    starts=[(0, 0)],
                    desired_goals=[(2, 2)],
                    active_mask=[True],
                )

        self.assertEqual(len(payloads), 2)
        self.assertEqual(
            payloads[0]["hard_deadline_unix_ns"],
            payloads[1]["hard_deadline_unix_ns"],
        )
        self.assertEqual(
            [item["config"]["time_limit_ms"] for item in payloads],
            [1000, 2000],
        )

    def test_task_goal_switches_from_pickup_to_delivery(self):
        task = RoutingTask(
            task_id=0,
            job_id=0,
            op_id=1,
            source=(1, 1),
            destination=(3, 3),
            ready_time=0,
        )
        solver = RollingMAPFHTTPRouteSolver()
        solver.set_context(
            {"agents": [SimpleNamespace(id=0, current_task=task)]}
        )

        goals, active = solver._task_aware_goals([(0, 0)], [(4, 4)])
        self.assertEqual(goals, [(1, 1)])
        self.assertEqual(active, [True])

        task.pickup_time = 2
        goals, active = solver._task_aware_goals([(1, 1)], [(4, 4)])
        self.assertEqual(goals, [(3, 3)])
        self.assertEqual(active, [True])

    def test_idle_clearance_motion_does_not_change_task_signature(self):
        before = RollingMAPFHTTPRouteSolver._task_goal_signature(
            [(5, 15), (5, 13)],
            [True, False],
        )
        after = RollingMAPFHTTPRouteSolver._task_goal_signature(
            [(5, 15), (5, 14)],
            [True, False],
        )
        self.assertEqual(before, after)

    def test_active_agent_keeps_duplicate_dock(self):
        obstacles = np.zeros((5, 5), dtype=np.int8)
        starts = [(2, 1), (1, 2), (4, 4)]
        goals = [(2, 2), (2, 2), (4, 4)]

        assigned = RollingMAPFHTTPRouteSolver._make_goals_unique(
            obstacles,
            starts,
            goals,
            active_mask=[True, False, False],
        )

        self.assertEqual(assigned[0], (2, 2))
        self.assertEqual(len(set(assigned)), len(assigned))
        self.assertNotIn(assigned[1], starts)
        self.assertGreaterEqual(
            RollingMAPFHTTPRouteSolver._free_degree(obstacles, assigned[1]),
            3,
        )

    def test_idle_agent_clears_single_width_dock_approach(self):
        obstacles = np.ones((7, 7), dtype=np.int8)
        obstacles[3, 1:6] = 0
        obstacles[2, 1] = 0
        obstacles[4, 1] = 0
        starts = [(3, 5), (3, 2)]
        goals = [(3, 3), (3, 2)]

        assigned = RollingMAPFHTTPRouteSolver._make_goals_unique(
            obstacles,
            starts,
            goals,
            active_mask=[True, False],
        )

        self.assertEqual(assigned[0], (3, 3))
        self.assertEqual(assigned[1], (3, 1))

    def test_counterfactual_probe_does_not_advance_solver_seed(self):
        solver = RollingMAPFHTTPRouteSolver(
            seed=42,
            max_init_retries=0,
            refine_plan_threshold=100,
            probe_refinement_rate=1.0,
        )
        calls = []

        def post(url, json, timeout):
            calls.append((url.rsplit("/", 1)[-1], copy.deepcopy(json)))
            if url.endswith("/probe"):
                return _Response({"total_timesteps": 8})
            return _Response({"total_timesteps": 10})

        obstacles = np.zeros((3, 3), dtype=np.int8)
        with patch(
            "sky_executor.grid_factory.factory.Component.RouteSolver."
            "http_solver.http_route_solver.requests.post",
            side_effect=post,
        ):
            solver._initialize_plan(
                obstacles,
                starts=[(0, 0)],
                desired_goals=[(2, 2)],
                active_mask=[True],
            )
            self.assertEqual(solver._solver_seed_count, 1)
            solver.probe_refinement_rate = 0.0
            solver._initialize_plan(
                obstacles,
                starts=[(0, 0)],
                desired_goals=[(2, 2)],
                active_mask=[True],
            )

        self.assertEqual([kind for kind, _ in calls], ["init", "probe", "init"])
        self.assertEqual(
            [payload["config"]["seed"] for _, payload in calls],
            [42, 42, 43],
        )
        self.assertEqual(solver._solver_seed_count, 2)

    def test_longer_refinement_candidate_is_not_selected(self):
        solver = RollingMAPFHTTPRouteSolver(
            seed=42,
            max_init_retries=0,
            refine_plan_threshold=5,
        )

        def post(url, json, timeout):
            if json["config"]["flg_star"]:
                return _Response(
                    {
                        "total_timesteps": 10,
                        "candidate_total_timesteps": 12,
                        "refinement_accepted": False,
                    }
                )
            return _Response(
                {
                    "total_timesteps": 10,
                    "candidate_total_timesteps": 10,
                    "refinement_accepted": True,
                }
            )

        with patch(
            "sky_executor.grid_factory.factory.Component.RouteSolver."
            "http_solver.http_route_solver.requests.post",
            side_effect=post,
        ):
            solver._initialize_plan(
                np.zeros((3, 3), dtype=np.int8),
                starts=[(0, 0)],
                desired_goals=[(2, 2)],
                active_mask=[True],
            )

        self.assertEqual(solver.last_plan_length, 10)
        self.assertEqual(solver.query_events[-1]["refined_plan_length"], 12)
        self.assertEqual(solver.query_events[-1]["refinement_benefit_steps"], -2)
        self.assertEqual(solver.refinement_improved_count, 0)

    def test_refinement_timeout_is_audited_and_keeps_base_plan(self):
        solver = RollingMAPFHTTPRouteSolver(
            seed=42,
            max_init_retries=0,
            refine_plan_threshold=5,
            refine_time_limit_ms=100,
        )

        def post(url, json, timeout):
            if url.endswith("/init") and json["config"]["flg_star"]:
                raise requests.Timeout("refinement timeout")
            if "/cancel/" in url:
                return _Response({"status": "cancelled"})
            return _Response(
                {
                    "total_timesteps": 10,
                    "candidate_total_timesteps": 10,
                    "refinement_accepted": True,
                    "deadline_audit": {"status": "completed"},
                }
            )

        with patch(
            "sky_executor.grid_factory.factory.Component.RouteSolver."
            "http_solver.http_route_solver.requests.post",
            side_effect=post,
        ):
            solver._initialize_plan(
                np.zeros((3, 3), dtype=np.int8),
                starts=[(0, 0)],
                desired_goals=[(2, 2)],
                active_mask=[True],
            )

        event = solver.query_events[-1]
        self.assertTrue(event["query_succeeded"])
        self.assertFalse(event["refinement_succeeded"])
        self.assertEqual(
            event["refinement_failure"]["failure_type"],
            "transport_timeout",
        )
        self.assertEqual(
            event["refinement_request_control"]["cancel"]["status"],
            "cancelled",
        )
        self.assertEqual(solver.last_plan_length, 10)

    def test_execution_window_forces_rolling_replan(self):
        solver = RollingMAPFHTTPRouteSolver(
            seed=42,
            max_init_retries=0,
            planning_horizon=3,
            execution_window=1,
        )
        calls = []

        def post(url, json, timeout):
            calls.append(url.rsplit("/", 1)[-1])
            if url.endswith("/plan"):
                return _Response({"actions": [0], "finished": False})
            return _Response(
                {
                    "total_timesteps": 3,
                    "solver": "rhcr_style_pbs",
                    "runtime_ms": 2.0,
                    "sum_of_costs": 4,
                }
            )

        obs = [
            {
                "global_obstacles": np.zeros((3, 3), dtype=np.int8),
                "global_xy": (0, 0),
                "global_target_xy": (2, 2),
            }
        ]
        with patch(
            "sky_executor.grid_factory.factory.Component.RouteSolver."
            "http_solver.http_route_solver.requests.post",
            side_effect=post,
        ):
            solver.plan(obs)
            solver.plan(obs)

        self.assertEqual(calls, ["init", "plan", "init", "plan"])
        self.assertEqual(solver.plan_count, 2)
        self.assertEqual(solver.solver_runtime_ms_total, 4.0)

    def test_state_restore_rebuilds_and_seeks_remote_plan(self):
        solver = RollingMAPFHTTPRouteSolver(
            seed=42,
            max_init_retries=0,
        )
        remote_step = {"value": 0}
        calls = []
        session_ids = []

        def post(url, json, timeout):
            endpoint = url.rsplit("/", 1)[-1]
            calls.append(endpoint)
            session_ids.append(json["session_id"])
            if endpoint == "init":
                remote_step["value"] = 0
                return _Response({"total_timesteps": 3})
            action = [0] if remote_step["value"] < 3 else [0]
            remote_step["value"] += 1
            return _Response({"actions": action, "finished": False})

        obs = [
            {
                "global_obstacles": np.zeros((3, 3), dtype=np.int8),
                "global_xy": (0, 0),
                "global_target_xy": (2, 2),
            }
        ]
        with patch(
            "sky_executor.grid_factory.factory.Component.RouteSolver."
            "http_solver.http_route_solver.requests.post",
            side_effect=post,
        ), patch(
            "sky_executor.grid_factory.factory.Component.RouteSolver."
            "http_solver.http_route_solver.requests.delete",
            return_value=_Response({"status": "deleted"}),
        ) as delete:
            first_action = solver.plan(obs)
            state = solver.get_state()
            second_action = solver.plan(obs)
            solver.set_state(state)
            replayed_second_action = solver.plan(obs)

        self.assertEqual(first_action, [0])
        self.assertEqual(second_action, replayed_second_action)
        self.assertEqual(
            calls,
            ["init", "plan", "plan", "init", "plan", "plan"],
        )
        self.assertEqual(len(set(session_ids[:3])), 1)
        self.assertEqual(len(set(session_ids[3:])), 1)
        self.assertNotEqual(session_ids[0], session_ids[3])
        self.assertEqual(delete.call_count, 1)

    def test_failed_initialization_records_replayable_diagnostics(self):
        solver = RollingMAPFHTTPRouteSolver(
            seed=42,
            max_init_retries=1,
        )
        response = _FailingResponse(
            {
                "status": "solver_failure",
                "failure_type": "no_solution",
                "error": "pbs returned no path file",
            }
        )
        with patch(
            "sky_executor.grid_factory.factory.Component.RouteSolver."
            "http_solver.http_route_solver.requests.post",
            return_value=response,
        ):
            with self.assertRaisesRegex(MAPFPlanningError, "no_solution"):
                solver._initialize_plan(
                    np.zeros((3, 3), dtype=np.int8),
                    starts=[(0, 0)],
                    desired_goals=[(2, 2)],
                    active_mask=[True],
                )

        self.assertEqual(solver.failure_count, 2)
        self.assertEqual(solver.failure_type_counts["no_solution"], 2)
        event = solver.query_events[-1]
        self.assertFalse(event["query_succeeded"])
        self.assertEqual(event["grid"], [[0, 0, 0], [0, 0, 0], [0, 0, 0]])
        self.assertEqual(event["starts"], [[0, 0]])
        self.assertEqual(event["assigned_goals"], [[2, 2]])
        self.assertEqual(len(event["failure_attempts"]), 2)
        self.assertEqual(
            event["failure_attempts"][-1]["response_error"],
            "pbs returned no path file",
        )


if __name__ == "__main__":
    unittest.main()
