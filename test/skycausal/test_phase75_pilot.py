from copy import deepcopy

from experiment.skycausal.phase75.controller import (
    ScheduledInvocationPolicy,
)
from experiment.skycausal.phase75.pilot import (
    _semantic_payload,
    replay_depth2_allocation,
)
from experiment.skycausal.phase75.protocol import (
    PHASE75_PILOT_MAX_WORKERS,
    PHASE75_PILOT_WALL_SECONDS,
    PHASE75_REPLAY_CONTROL_PAIRS,
    phase75_pilot_episode_ids,
    phase75_pilot_policies,
    protocol_payload,
)
from experiment.skycausal.solver_recipe import canonical_hash


def _paths():
    costs = {
        "A": [10, 20, 30, 40],
        "B": [11, 12, 13, 14],
        "C": [15, 16, 17, 18],
        "D": [19, 20, 21, 22],
    }
    return [
        {
            "path_id": f"{first} -> {second}",
            "actions": [
                {"action_id": first},
                {"action_id": second},
            ],
            "evaluation_cost": float(cost),
            "switch_count": 0,
        }
        for first, values in costs.items()
        for second, cost in zip("wxyz", values)
    ]


def test_phase75_protocol_freezes_bounded_scope():
    protocol = protocol_payload()

    assert len(phase75_pilot_episode_ids()) == 12
    assert len(phase75_pilot_policies()) == 5
    assert PHASE75_PILOT_WALL_SECONDS == 1800
    assert PHASE75_PILOT_MAX_WORKERS == 6
    assert len(PHASE75_REPLAY_CONTROL_PAIRS) == 2
    assert protocol["stop_after"] == "PHASE7_5_PILOT_REPORT.md"
    assert protocol["replay"]["selection_uses_outcomes"] is False
    assert "phase8" in protocol["forbidden"]
    assert "rl" in protocol["forbidden"]


def test_phase75_schedules_are_exact():
    policies = {
        item.schedule: ScheduledInvocationPolicy(item)
        for item in phase75_pilot_policies()
    }

    assert not policies["never"]._scheduled(0)
    assert policies["root_once"]._scheduled(0)
    assert not policies["root_once"]._scheduled(30)
    assert policies["step30_once"]._scheduled(30)
    assert not policies["step30_once"]._scheduled(60)
    assert policies["root_plus_p30"]._scheduled(0)
    assert policies["root_plus_p30"]._scheduled(30)
    assert policies["root_plus_p30"]._scheduled(60)
    assert not policies["p30"]._scheduled(0)
    assert policies["p30"]._scheduled(30)


def test_uniform_depth2_replay_is_round_robin():
    result = replay_depth2_allocation(
        _paths(),
        method="uniform",
        budget=8,
        seed=0,
    )

    assert result["sampled_path_ids"] == [
        "A -> w",
        "B -> w",
        "C -> w",
        "D -> w",
        "A -> x",
        "B -> x",
        "C -> x",
        "D -> x",
    ]
    assert result["visit_count_by_first_action"] == {
        "A": 2,
        "B": 2,
        "C": 2,
        "D": 2,
    }
    assert result["selected_path_id"] == "A -> w"


def test_mcts_depth2_replay_is_seed_deterministic():
    first = replay_depth2_allocation(
        _paths(),
        method="mcts",
        budget=8,
        seed=42,
    )
    second = replay_depth2_allocation(
        list(reversed(_paths())),
        method="mcts",
        budget=8,
        seed=42,
    )

    assert first == second
    assert first["sampled_path_ids"] == [
        "A -> w",
        "D -> y",
        "B -> x",
        "C -> w",
        "A -> z",
        "B -> z",
        "B -> w",
        "B -> y",
    ]
    assert first["selected_path_id"] == "B -> w"


def test_phase75_semantic_hash_excludes_runtime_and_hash_seed():
    payload = {
        "value": 7,
        "runtime_ms": 10.0,
        "nested": {"solver_runtime_ms": 20.0},
        "run_hash_seed": "11",
    }
    changed = deepcopy(payload)
    changed["runtime_ms"] = 999.0
    changed["nested"]["solver_runtime_ms"] = 888.0
    changed["run_hash_seed"] = "29"

    assert canonical_hash(_semantic_payload(payload)) == canonical_hash(
        _semantic_payload(changed)
    )
