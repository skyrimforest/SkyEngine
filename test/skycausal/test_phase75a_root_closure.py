import math

from experiment.skycausal.phase75a.analysis import (
    _bootstrap_mean,
    _wilson,
    root_headroom_statistics,
)
from experiment.skycausal.phase75a.protocol import (
    PHASE75A_CALIBRATION_EPISODE_IDS,
    PHASE75A_REPLAY_EPISODE_IDS,
    PHASE75A_SPEC_SHA256,
    protocol_payload,
)


def _episode_rows(relative_gain: float):
    context = 100.0
    root = context * (1.0 - relative_gain)
    return {
        "rows": [
            {
                "episode_id": f"episode-{index}",
                "J_context_best": context,
                "J_root_exact": root,
                "paired_difference": root - context,
                "relative_gain": relative_gain,
                "better_tie_worse": (
                    "better" if relative_gain > 0 else "tie"
                ),
                "workload_family": "small_sparse",
                "topology_family": "wide_open",
                "tape_family": "no_failure",
            }
            for index in range(12)
        ]
    }


def test_phase75a_protocol_freezes_scope_and_stop_gate():
    protocol = protocol_payload()

    assert len(PHASE75A_SPEC_SHA256) == 64
    assert len(PHASE75A_CALIBRATION_EPISODE_IDS) == 5
    assert len(PHASE75A_REPLAY_EPISODE_IDS) == 6
    assert protocol["practical_threshold"] == 0.03
    assert protocol["sensitivity_threshold"] == 0.05
    assert protocol["bootstrap"]["statistic"] == (
        "simple_arithmetic_mean"
    )
    assert protocol["stop_after"] == (
        "PHASE7_5A_ROOT_HEADROOM_CLOSURE_AUDIT.md"
    )
    assert "phase8" in protocol["forbidden"]
    assert "mcts_rescue" in protocol["forbidden"]


def test_phase75a_bootstrap_is_deterministic():
    values = [0.0, 0.01, 0.03, 0.06]

    first = _bootstrap_mean(values, label="test")
    second = _bootstrap_mean(values, label="test")

    assert first == second
    assert first["mean"] == 0.025
    assert first["bootstrap_95_ci"][0] <= first["mean"]
    assert first["bootstrap_95_ci"][1] >= first["mean"]


def test_phase75a_mean_gate_assigns_root_headroom_go():
    result = root_headroom_statistics(_episode_rows(0.04))

    assert result["ROOT_HEADROOM"] == "GO"
    assert result["verdict_case"] == "ROOT_LOCAL_HEADROOM"
    assert math.isclose(result["relative_gain"]["mean"], 0.04)


def test_phase75a_no_gain_assigns_no_go():
    result = root_headroom_statistics(_episode_rows(0.0))

    assert result["ROOT_HEADROOM"] == "NO-GO"
    assert result["verdict_case"] == "NO_MATERIAL_ROOT_HEADROOM"
    assert result["relative_gain"]["bootstrap_95_ci"] == [0.0, 0.0]


def test_phase75a_root_late_wilson_intervals_separate():
    root_interval = _wilson(69, 72)
    late_interval = _wilson(0, 38)

    assert root_interval[0] > late_interval[1]
