import math

from experiment.skycausal.phase77.analysis import (
    _coverage_threshold,
    coverage_gain_analysis,
    gain_calibration,
    override_error_decomposition,
)
from experiment.skycausal.phase77.protocol import protocol_payload


def _row(
    index: int,
    *,
    predicted_gain: float,
    realized_gain: float,
    oracle_headroom: float = 2.0,
):
    cb_cost = 100.0
    model_cost = cb_cost - realized_gain
    oracle_cost = cb_cost - oracle_headroom
    return {
        "root_id": f"root-{index:03d}",
        "fold": index % 5,
        "predicted_override_gain": predicted_gain,
        "relative_realized_override_gain": realized_gain / cb_cost,
        "realized_override_gain": realized_gain,
        "relative_oracle_headroom": oracle_headroom / cb_cost,
        "oracle_headroom": oracle_headroom,
        "context_best_eval_cost": cb_cost,
        "model_eval_cost": model_cost,
        "expected_q_eval_cost": oracle_cost,
        "model_regret": model_cost - oracle_cost,
        "model_action": "MODEL",
        "context_best_action": "CB",
        "model_overrode_context_best": True,
        "oracle_prefers_override": True,
    }


def test_phase77_protocol_is_artifact_only_and_excludes_confirmation():
    protocol = protocol_payload()
    assert protocol["input_contract"]["root_count"] == 180
    assert protocol["input_contract"]["confirmation_roots_used"] is False
    assert protocol["input_contract"]["new_simulator_outcomes"] is False
    assert "phase8" in protocol["forbidden"]


def test_gain_calibration_detects_monotonic_deciles():
    rows = [
        _row(
            index,
            predicted_gain=float(index),
            realized_gain=float(index) / 10.0,
        )
        for index in range(100)
    ]
    result = gain_calibration({"rows": rows})
    assert result["verdict"] == "GAIN_CALIBRATION=POSITIVE"
    assert math.isclose(result["decile_mean_spearman"], 1.0)


def test_cross_fitted_coverage_finds_selective_signal():
    rows = []
    for index in range(100):
        high_confidence = index % 10 >= 5
        rows.append(
            _row(
                index,
                predicted_gain=10.0 if high_confidence else 0.0,
                realized_gain=2.0 if high_confidence else -2.0,
            )
        )
    result = coverage_gain_analysis({"rows": rows})
    assert result["selective_signal"]
    assert 0.50 in result["qualifying_coverages"]
    full = next(
        item
        for item in result["results"]
        if item["target_coverage"] == 1.0
    )
    half = next(
        item
        for item in result["results"]
        if item["target_coverage"] == 0.50
    )
    assert half["mean_relative_gain"] >= full["mean_relative_gain"] + 0.005
    assert (
        half["harmful_override_rate_per_root"]
        < full["harmful_override_rate_per_root"]
    )


def test_coverage_threshold_uses_training_predicted_gains_only():
    rows = [
        {"predicted_override_gain": float(index)}
        for index in range(100)
    ]
    assert _coverage_threshold(rows, 1.0) == -math.inf
    assert _coverage_threshold(rows, 0.0) == math.inf
    assert _coverage_threshold(rows, 0.20) == 80.0


def test_override_decomposition_has_arithmetic_closure():
    rows = [
        _row(0, predicted_gain=1.0, realized_gain=2.0),
        _row(1, predicted_gain=1.0, realized_gain=-2.0),
        {
            **_row(2, predicted_gain=0.0, realized_gain=0.0),
            "model_action": "CB",
            "model_overrode_context_best": False,
        },
        {
            **_row(3, predicted_gain=0.0, realized_gain=0.0),
            "model_action": "CB",
            "model_overrode_context_best": False,
            "relative_oracle_headroom": 0.0,
            "oracle_headroom": 0.0,
        },
    ]
    result = override_error_decomposition({"rows": rows})
    for report in result["thresholds"].values():
        assert report["arithmetic_closure_count"] == len(rows)
