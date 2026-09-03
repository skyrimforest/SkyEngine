import importlib.util
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import requests

from experiment.skycausal.solver_catalog import SolverCatalog
from sky_executor.grid_factory.factory.Component.Assigner.assigner_factory import (
    AssignerFactory,
)
from sky_executor.grid_factory.factory.Component.JobSolver.job_solver_factory import (
    JobSolverFactory,
)
from sky_executor.grid_factory.factory.Component.RouteSolver.route_solver_factory import (
    RouteSolverFactory,
)
from sky_executor.grid_factory.factory.Component.solver_protocol import (
    BaseSolverLifecycle,
    LegacySolverAdapter,
    SolverCapability,
    SolverDomain,
    SolverResult,
    SolverStatus,
)


MANIFEST_DIR = (
    Path(__file__).resolve().parents[2]
    / "experiment"
    / "skycausal"
    / "manifests"
    / "fjsp"
)

EXPECTED_RUNTIME_SOLVERS = {
    "FJSP": {
        "greedy",
        "http",
        "online_fjsp",
    },
    "ASSIGNER": {
        "adaptive_coupling",
        "coupling_hungarian",
        "fifo",
        "greedy",
        "hungarian",
        "least_congestion",
        "load_balance",
        "nearest",
        "nn",
        "random",
        "sjt",
        "urgency",
    },
    "MAPF": {
        "astar",
        "http",
        "liveness_guard",
        "reservation_astar",
        "rolling_mapf_http",
    },
}


def _empty_observation(domain):
    if domain is SolverDomain.FJSP:
        return {"jobs": [], "machines": []}
    if domain is SolverDomain.ASSIGNER:
        return {
            "agents": [],
            "machines": [],
            "pending_transfers": [],
        }
    return []


def _capability(
    domain,
    *,
    supports_time_budget=False,
    fallback_solver=None,
):
    return SolverCapability(
        domain=domain,
        online=True,
        deterministic=True,
        supports_dynamic_failure=True,
        supports_warm_start=False,
        supports_time_budget=supports_time_budget,
        stateful=True,
        snapshot_compatible=True,
        incremental=True,
        fallback_solver=fallback_solver,
    )


def test_catalog_completeness_matches_authoritative_factories():
    catalog = SolverCatalog.from_runtime_factories()

    assert set(JobSolverFactory.available()) == EXPECTED_RUNTIME_SOLVERS["FJSP"]
    assert set(AssignerFactory.available()) == EXPECTED_RUNTIME_SOLVERS["ASSIGNER"]
    assert set(RouteSolverFactory.available()) == EXPECTED_RUNTIME_SOLVERS["MAPF"]
    assert {
        entry.factory_name
        for entry in catalog.list_by_domain("FJSP")
    } == EXPECTED_RUNTIME_SOLVERS["FJSP"]
    assert {
        entry.factory_name
        for entry in catalog.list_by_domain("ASSIGNER")
    } == EXPECTED_RUNTIME_SOLVERS["ASSIGNER"]
    assert {
        entry.factory_name
        for entry in catalog.list_by_domain("MAPF")
    } == EXPECTED_RUNTIME_SOLVERS["MAPF"]
    assert len(catalog.list_all()) == 20


def test_catalog_filters_capabilities_and_runtime_dependencies():
    catalog = SolverCatalog.from_runtime_factories()

    dynamic_mapf = catalog.available(
        domain="MAPF",
        require={
            "online": True,
            "supports_dynamic_failure": True,
        },
    )
    assert {entry.solver_id for entry in dynamic_mapf} == {
        "mapf.liveness_guard",
        "mapf.reservation_astar",
    }
    assert catalog.get("assigner.nn").instantiable is True
    torch_available = importlib.util.find_spec("torch") is not None
    assert catalog.get("assigner.nn").runtime_available is torch_available
    assert (
        "assigner.nn"
        in {
            entry.solver_id
            for entry in catalog.available(domain="ASSIGNER")
        }
    ) is torch_available
    assert "assigner.nn" in {
        entry.solver_id
        for entry in catalog.available(
            domain="ASSIGNER",
            include_runtime_unavailable=True,
        )
    }


def test_external_fjsp_manifests_expose_phase2_capability():
    catalog = SolverCatalog.load_directory(MANIFEST_DIR)

    cp_sat = catalog.capability("fjsp.cp_sat")
    de = catalog.capability("fjsp.de")
    assert cp_sat.domain is SolverDomain.FJSP
    assert cp_sat.supports_time_budget is True
    assert cp_sat.supports_warm_start is True
    assert de.supports_warm_start is False
    assert de.uses_global_rng is True


def test_every_registered_solver_has_unified_lifecycle_and_state_round_trip():
    catalog = SolverCatalog.from_runtime_factories()

    for entry in catalog.runtime_entries:
        adapter = entry.create()
        assert isinstance(adapter, BaseSolverLifecycle)
        assert adapter.capability() == catalog.capability(entry.solver_id)
        result = adapter.solve(
            _empty_observation(adapter.capability().domain)
        )
        assert isinstance(result, SolverResult)
        assert result.status is SolverStatus.SUCCESS
        state = adapter.export_state()
        adapter.import_state(state)
        adapter.reset()


def test_failure_semantics_cover_infeasible_unassigned_and_unsupported():
    catalog = SolverCatalog.from_runtime_factories()

    fjsp = catalog.create_solver("fjsp.greedy")
    no_machine = fjsp.solve(
        {
            "jobs": [SimpleNamespace(ops=[])],
            "machines": [SimpleNamespace(id=0, status="DOWN")],
        }
    )
    assert no_machine.status is SolverStatus.INFEASIBLE
    assert no_machine.feasible is False

    assigner = catalog.create_solver("assigner.nearest")
    task = SimpleNamespace(task_id=1)
    no_agv = assigner.solve(
        {
            "agents": [],
            "machines": [SimpleNamespace(id=0)],
            "pending_transfers": [task],
        }
    )
    assert no_agv.status is SolverStatus.NO_ASSIGNMENT
    assert no_agv.decision["pending_transfers"] == [task]

    no_operational_agv = assigner.solve(
        {
            "agents": [
                SimpleNamespace(
                    id=0,
                    status="DOWN",
                    current_task=None,
                )
            ],
            "machines": [SimpleNamespace(id=0)],
            "pending_transfers": [task],
        }
    )
    assert no_operational_agv.status is SolverStatus.NO_ASSIGNMENT

    unsupported = fjsp.solve(
        {"jobs": [SimpleNamespace(ops=[])], "machines": [object()]},
        constraints={"dynamic_failure": True},
    )
    assert unsupported.status is SolverStatus.UNSUPPORTED

    random_assigner = catalog.create_solver("assigner.random")
    mixed_fleet = random_assigner.solve(
        {
            "agents": [
                SimpleNamespace(
                    id=0,
                    status="DOWN",
                    current_task=None,
                ),
                SimpleNamespace(
                    id=1,
                    status="OK",
                    current_task=None,
                ),
            ],
            "machines": [SimpleNamespace(id=0)],
            "pending_transfers": [task],
        },
        constraints={"dynamic_failure": True},
    )
    assert mixed_fleet.status is SolverStatus.UNSUPPORTED


def test_local_astar_no_path_is_not_reported_as_success():
    catalog = SolverCatalog.from_runtime_factories()
    solver = catalog.create_solver(
        "mapf.astar",
        random_seed=7,
        random_rate=0.0,
    )
    obstacles = np.ones((5, 5), dtype=np.int8)
    obstacles[2, 2] = 0
    obstacles[1, 1] = 0
    other_agents = np.zeros((5, 5), dtype=np.int8)
    goals = np.zeros((5, 5), dtype=np.int8)
    goals[1, 1] = 1
    observation = [np.stack((obstacles, other_agents, goals))]

    result = solver.solve(observation)

    assert result.status is SolverStatus.NO_PATH
    assert result.decision == [0]
    assert result.diagnostics["solver"]["last_no_path_agents"] == [0]


def test_timeout_and_fallback_are_structured_results():
    class TimeoutSolver:
        def __init__(self):
            self.time_limit_ms = None

        def plan(self, _observation):
            raise requests.Timeout("budget exhausted")

    timeout = LegacySolverAdapter(
        solver_id="mapf.timeout_fixture",
        solver=TimeoutSolver(),
        capability=_capability(
            SolverDomain.MAPF,
            supports_time_budget=True,
        ),
        factory=TimeoutSolver,
    ).solve([{"agent": 0}], budget=10)
    assert timeout.status is SolverStatus.TIMEOUT
    assert timeout.feasible is False

    class FallbackSolver:
        def __init__(self):
            self.fallback_count = 0

        def plan(self, _observation):
            self.fallback_count += 1
            return [0]

        def get_diagnostics(self):
            return {"fallback_count": self.fallback_count}

    fallback = LegacySolverAdapter(
        solver_id="mapf.fallback_fixture",
        solver=FallbackSolver(),
        capability=_capability(
            SolverDomain.MAPF,
            fallback_solver="mapf.safe_wait",
        ),
        factory=FallbackSolver,
    ).solve([{"agent": 0}])
    assert fallback.status is SolverStatus.SUCCESS
    assert fallback.fallback_used is True
    assert fallback.diagnostics["fallback"]["fallback_solver"] == (
        "mapf.safe_wait"
    )


def test_programming_errors_are_not_silently_converted():
    class BrokenSolver:
        def plan(self, _observation):
            raise AssertionError("invariant broken")

    adapter = LegacySolverAdapter(
        solver_id="mapf.broken_fixture",
        solver=BrokenSolver(),
        capability=_capability(SolverDomain.MAPF),
        factory=BrokenSolver,
    )
    with pytest.raises(AssertionError, match="invariant broken"):
        adapter.solve([{"agent": 0}])

    class BrokenImportSolver:
        def plan(self, _observation):
            raise ImportError("unexpected implementation import")

    import_adapter = LegacySolverAdapter(
        solver_id="mapf.broken_import_fixture",
        solver=BrokenImportSolver(),
        capability=_capability(SolverDomain.MAPF),
        factory=BrokenImportSolver,
    )
    with pytest.raises(ImportError, match="unexpected implementation import"):
        import_adapter.solve([{"agent": 0}])


def _assignment_signature(result):
    return tuple(
        (
            agent_id,
            getattr(task, "task_id", None),
        )
        for agent_id, task in sorted(
            result.decision["assignments"].items()
        )
    )


def test_every_runtime_available_assigner_replays_nonempty_decision():
    catalog = SolverCatalog.from_runtime_factories()
    agents = [
        SimpleNamespace(
            id=0,
            pos=(0, 0),
            current_task=None,
            status="OK",
            finished_tasks=[],
        ),
        SimpleNamespace(
            id=1,
            pos=(4, 4),
            current_task=None,
            status="OK",
            finished_tasks=[object()],
        ),
    ]
    machines = [
        SimpleNamespace(
            id=0,
            location=(1, 1),
            current_op=None,
            history_ops=[],
        ),
        SimpleNamespace(
            id=1,
            location=(3, 3),
            current_op=None,
            history_ops=[],
        ),
    ]
    tasks = [
        SimpleNamespace(
            task_id=index,
            job_id=index % 2,
            op_id=index,
            source=(index, 0),
            destination=machines[index % 2].location,
            ready_time=0,
            create_time=index,
            priority=index,
        )
        for index in range(3)
    ]
    observation = {
        "agents": agents,
        "machines": machines,
        "pending_transfers": tasks,
        "env_timeline": 5,
        "prev_metrics": {},
    }

    for entry in catalog.list_by_domain("ASSIGNER"):
        if not entry.runtime_available:
            continue
        solver = entry.create()
        snapshot = solver.export_state()
        first = solver.solve(observation)
        first_state = solver.export_state()
        solver.import_state(snapshot)
        replay = solver.solve(observation)

        assert first.status is replay.status
        assert first.fallback_used is replay.fallback_used
        assert _assignment_signature(first) == _assignment_signature(replay)
        assert [
            task.task_id
            for task in first.decision["pending_transfers"]
        ] == [
            task.task_id
            for task in replay.decision["pending_transfers"]
        ]
        assert pickle.dumps(solver.export_state()) == pickle.dumps(first_state)


def test_random_assigner_snapshot_replay_and_clones_do_not_share_rng():
    catalog = SolverCatalog.from_runtime_factories()
    solver = catalog.create_solver("assigner.random", seed=19)
    agents = [
        SimpleNamespace(id=0, current_task=None),
        SimpleNamespace(id=1, current_task=None),
    ]
    tasks = [
        SimpleNamespace(task_id=index)
        for index in range(5)
    ]
    observation = {
        "agents": agents,
        "machines": [SimpleNamespace(id=0)],
        "pending_transfers": tasks,
    }
    snapshot = solver.export_state()

    first = solver.solve(observation)
    solver.import_state(snapshot)
    replay = solver.solve(observation)
    clone_a = solver.clone()
    clone_b = solver.clone()
    branch_a = clone_a.solve(observation)
    branch_b = clone_b.solve(observation)

    assert _assignment_signature(first) == _assignment_signature(replay)
    assert _assignment_signature(branch_a) == _assignment_signature(branch_b)
    clone_a.solve(observation)
    assert clone_a.export_state() != clone_b.export_state()


def test_astar_rng_and_planner_cache_snapshot_replay():
    catalog = SolverCatalog.from_runtime_factories()
    solver = catalog.create_solver(
        "mapf.astar",
        random_seed=23,
        random_rate=0.5,
    )
    obstacles = np.zeros((5, 5), dtype=np.int8)
    other_agents = np.zeros((5, 5), dtype=np.int8)
    goals = np.zeros((5, 5), dtype=np.int8)
    goals[1, 2] = 1
    observation = [np.stack((obstacles, other_agents, goals))]
    snapshot = solver.export_state()

    first = solver.solve(observation)
    first_state = solver.export_state()
    solver.import_state(snapshot)
    replay = solver.solve(observation)

    assert first.status is replay.status
    assert first.decision == replay.decision
    assert pickle.dumps(solver.export_state()) == pickle.dumps(first_state)
