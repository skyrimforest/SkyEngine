from types import SimpleNamespace

from sky_executor.grid_factory.factory.assign_env import PogemaLifeLongWithAssign
from sky_executor.grid_factory.factory.Utils.structure import Machine, Operation, RoutingTask


def _operation(priority=0, proc_time=10):
    return Operation(
        job_id=0, op_id=0, machine_options=[0],
        machine_options_with_time=[(0, proc_time)], proc_time=proc_time,
        nominal_proc_time=proc_time, priority=priority, status="PROCESSING",
        start_process_at=1,
    )


def _urgent_task(priority=200):
    return RoutingTask(
        task_id=10, job_id=1, op_id=0, source=(0, 0), destination=(2, 2),
        candidate_machines=[0], ready_time=0, priority=priority,
        request_id="insert-0001",
    )


def _preemption_env(current):
    machine = Machine(0, (2, 2))
    machine.current_op = current
    return SimpleNamespace(
        hash_machines={(2, 2): machine},
        machine_process_time={0: 4},
        activated_machines=[machine],
    ), machine


def test_expedited_task_suspends_non_expedited_processing():
    current = _operation(priority=100, proc_time=10)
    env, machine = _preemption_env(current)

    PogemaLifeLongWithAssign._reserve_for_urgent_transfer(env, _urgent_task())

    assert machine.current_op is None
    assert machine.suspended_ops == [current]
    assert current.status == "SUSPENDED"
    assert current.remaining_proc_time == 6
    assert current.accumulated_process_time == 4
    assert current.preemption_count == 1
    assert (1, 0) in machine.urgent_reservations


def test_high_priority_task_does_not_preempt_processing():
    current = _operation(priority=0)
    env, machine = _preemption_env(current)

    PogemaLifeLongWithAssign._reserve_for_urgent_transfer(env, _urgent_task(priority=100))

    assert machine.current_op is current
    assert machine.suspended_ops == []
    assert machine.urgent_reservations == set()


def test_expedited_task_cannot_preempt_previous_expedited_task():
    current = _operation(priority=200)
    env, machine = _preemption_env(current)

    PogemaLifeLongWithAssign._reserve_for_urgent_transfer(env, _urgent_task())

    assert machine.current_op is current
    assert machine.suspended_ops == []
    assert (1, 0) in machine.urgent_reservations


def test_suspended_operation_resumes_without_resampling():
    current = _operation(priority=100, proc_time=10)
    current.status = "SUSPENDED"
    current.remaining_proc_time = 6
    current.accumulated_process_time = 4
    machine = Machine(0, (2, 2))
    machine.suspended_ops.append(current)

    class NoResample:
        @staticmethod
        def sample_for_operation(*args, **kwargs):
            raise AssertionError("resumed operation must not be resampled")

    env = SimpleNamespace(
        activated_machines=[machine], machine_process_time={0: 0},
        hash_operations={(0, 0): current}, processing_time_sampler=NoResample(),
        env_timeline=20, debug_mode=False,
    )

    PogemaLifeLongWithAssign.machine_process(env)

    assert machine.current_op is current
    assert current.status == "PROCESSING"
    assert current.proc_time == 6
    assert current.remaining_proc_time is None
    assert env.machine_process_time[0] == 1
