from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from sim_server import SimulationManager
from sky_executor.grid_factory.factory.Utils.structure import Job, Operation, RoutingTask


def _manager():
    manager = SimulationManager()
    manager.env = SimpleNamespace(pogema_env=SimpleNamespace(machines=[object(), object()]))
    manager.running = True
    manager._fjsp_algorithm = "pso"
    manager._assigner_name = "nearest"
    manager._supports_job_insertion = True
    manager._broadcast_current_frame = lambda: None
    return manager


def _body(processing=3):
    return {
        "machines": 2,
        "jobs": [[[{"machine": 0, "processing": processing}]]],
        "extensions": {"job_metadata": [{"name": "urgent", "priority": 100}]},
    }


def test_insertion_is_rejected_until_safe_activation_is_available():
    manager = SimulationManager()
    manager.env = SimpleNamespace()
    manager.running = True
    manager._supports_job_insertion = False

    result = manager.enqueue_insert_jobs(_body())

    assert result["status"] == "error"
    assert result["phase"] == "rejected"
    assert result["failure_type"] == "capability_unavailable"
    assert not manager._pending_inserts


def test_partial_acceptance_rejects_only_invalid_job():
    manager = _manager()
    body = _body()
    body["jobs"].append([[{"machine": 8, "processing": 1}]])
    body["extensions"]["job_metadata"].append({"name": "bad"})
    result = manager.enqueue_insert_jobs(body)
    assert result["status"] == "partial"
    assert len(result["inserted"]) == 1
    assert len(result["rejected"]) == 1
    assert manager._event_history[-1]["type"] == "job_insertion_phase_changed"
    assert manager._event_history[-1]["payload"]["phase"] == "queued"


def test_concurrent_requests_receive_unique_ids():
    manager = _manager()
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: manager.enqueue_insert_jobs(_body()), range(20)))
    assert len({result["request_id"] for result in results}) == 20
    assert len({result["inserted"][0]["job_id"] for result in results}) == 20


def test_machine_count_mismatch_rejects_whole_request():
    manager = _manager()
    body = _body()
    body["machines"] = 3
    result = manager.enqueue_insert_jobs(body)
    assert result["status"] == "error"
    assert not manager._pending_inserts


def test_replan_failure_keeps_environment_unchanged():
    manager = _manager()
    machines = [
        SimpleNamespace(id=index, current_op=None, input_queue=[])
        for index in range(2)
    ]
    pogema = SimpleNamespace(
        machines=machines, jobs=[], hash_operations={}, machine_process_time={},
        active_transfers=[], agv_current_task=[None], pending_transfers=[],
        buffered_tasks=[], transfers_to_assign=[], job_epoch=0,
    )
    manager.env = SimpleNamespace(pogema_env=pogema)
    manager.obs = {
        "job_observation": {"jobs": [], "machines": machines},
        "task_observation": {"pending_transfers": []},
    }

    class FailingSolver:
        @staticmethod
        def replan(problem):
            raise RuntimeError("solver timeout")

    manager.coordinator = SimpleNamespace(job_solver=FailingSolver())
    manager.enqueue_insert_jobs(_body())
    manager._drain_insert_queue()
    assert pogema.jobs == []
    assert pogema.hash_operations == {}
    assert pogema.job_epoch == 0
    assert manager._insertion_requests[0]["phase"] == "failed"
    assert manager._insertion_requests[0]["error"] == "solver timeout"


def test_replan_freezes_current_and_machine_queue_operations():
    manager = _manager()
    manager.step = 10
    ops = [
        Operation(0, 0, [0], [(0, 5)], proc_time=5, status="PROCESSING", assigned_machine=0),
        Operation(0, 1, [0], [(0, 4)], proc_time=4, assigned_machine=0),
        Operation(0, 2, [1], [(1, 3)], proc_time=3),
    ]
    job = Job(0, ops)
    machines = [
        SimpleNamespace(id=0, current_op=ops[0], input_queue=[ops[1]]),
        SimpleNamespace(id=1, current_op=None, input_queue=[]),
    ]
    pogema = SimpleNamespace(
        machines=machines, jobs=[job], hash_operations={(0, op.op_id): op for op in ops},
        machine_process_time={0: 2}, active_transfers=[], agv_current_task=[None],
    )
    manager.env = SimpleNamespace(pogema_env=pogema)
    problem, new_jobs = manager._build_replan_problem([])
    assert new_jobs == []
    assert problem["machine_ready_times"] == [17.0, 10.0]
    assert [op["op_id"] for op in problem["jobs"][0]["operations"]] == [2]
    assert problem["jobs"][0]["ready_time"] == 17.0


def test_replan_uses_inflight_destination_when_previous_machine_is_none():
    manager = _manager()
    manager.step = 12
    ops = [
        Operation(0, 0, [1], [(1, 5)], proc_time=5, assigned_machine=None),
        Operation(0, 1, [0], [(0, 3)], proc_time=3),
    ]
    job = Job(0, ops)
    machines = [
        SimpleNamespace(id=0, location=(2, 2), current_op=None, input_queue=[]),
        SimpleNamespace(id=1, location=(4, 4), current_op=None, input_queue=[]),
    ]
    transfer = RoutingTask(
        task_id=7, job_id=0, op_id=0, source=(0, 0), destination=(4, 4),
        candidate_machines=[1], ready_time=0,
    )
    pogema = SimpleNamespace(
        machines=machines, jobs=[job], hash_operations={(0, op.op_id): op for op in ops},
        machine_process_time={}, active_transfers=[transfer], agv_current_task=[transfer],
    )
    manager.env = SimpleNamespace(pogema_env=pogema)

    problem, _ = manager._build_replan_problem([])

    assert problem["jobs"][0]["from_machine"] == 1
    assert problem["jobs"][0]["ready_time"] == 17.0
