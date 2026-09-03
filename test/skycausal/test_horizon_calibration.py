import pytest

from experiment.skycausal.sequential.calibration_dataset import (
    CalibrationDataset,
    CalibrationRecord,
)
from experiment.skycausal.sequential.horizon_calibration import (
    calibration_report,
    spearman_rank_correlation,
)


def _record(recipe, horizon, score, terminal):
    return CalibrationRecord(
        context_id="context-0",
        snapshot_hash="a" * 64,
        tape_id="tape-0",
        tape_hash="b" * 64,
        state_category="normal",
        recipe_id=recipe,
        recipe_hash=(recipe[-1] * 64),
        horizon=horizon,
        score=score,
        rollout_status=(
            "TERMINAL_SUCCESS"
            if horizon is None
            else "HORIZON_REACHED"
        ),
        terminal_makespan=terminal,
        terminal_status="TERMINAL_SUCCESS",
        failure_reason=None,
        fallback_used=False,
        solver_runtime_ms=1.0,
        rollout_runtime_ms=float(horizon or 100),
    )


def test_spearman_supports_ties_and_inverse_order():
    assert spearman_rank_correlation([1, 2, 3], [1, 2, 3]) == 1
    assert spearman_rank_correlation([1, 2, 3], [3, 2, 1]) == -1
    assert spearman_rank_correlation([1, 1, 1], [1, 2, 3]) is None


def test_calibration_report_uses_frozen_terminal_labels():
    records = []
    terminal = {"recipe.a": 10.0, "recipe.b": 12.0, "recipe.c": 20.0}
    for recipe, value in terminal.items():
        records.append(_record(recipe, None, value, value))
    for recipe, score in {
        "recipe.a": 3.0,
        "recipe.b": 2.0,
        "recipe.c": 1.0,
    }.items():
        records.append(_record(recipe, 5, score, terminal[recipe]))
    for recipe, score in {
        "recipe.a": 1.0,
        "recipe.b": 2.0,
        "recipe.c": 3.0,
    }.items():
        records.append(_record(recipe, 10, score, terminal[recipe]))
    dataset = CalibrationDataset(
        records=tuple(records),
        horizons=(5, 10),
        metadata={"fixture": True},
    )

    report = calibration_report(dataset)

    by_horizon = {
        row["horizon"]: row for row in report["horizons"]
    }
    assert by_horizon[5]["winner_agreement"] == 0
    assert by_horizon[5]["mean_regret"] == 10
    assert by_horizon[10]["winner_agreement"] == 1
    assert by_horizon[10]["mean_regret"] == 0
    assert report["recommended_horizon"] == 10
    assert len(dataset.terminal_label_hash) == 64
    restored = CalibrationDataset.from_dict(dataset.to_dict())
    assert restored.digest == dataset.digest


def test_dataset_rejects_candidate_set_changes_across_horizons():
    records = [
        _record("recipe.a", None, 10, 10),
        _record("recipe.b", None, 12, 12),
        _record("recipe.a", 5, 1, 10),
    ]

    with pytest.raises(ValueError, match="candidate set changed"):
        CalibrationDataset(
            records=tuple(records),
            horizons=(5,),
            metadata={},
        )


def test_dataset_rejects_missing_manifest_group_and_duplicate_record():
    records = (
        _record("recipe.a", None, 10, 10),
        _record("recipe.a", 5, 1, 10),
    )
    with pytest.raises(ValueError, match="manifest mismatch"):
        CalibrationDataset(
            records=records,
            horizons=(5,),
            metadata={
                "expected_context_tapes": [
                    {"context_id": "context-0", "tape_id": "tape-0"},
                    {"context_id": "context-1", "tape_id": "tape-0"},
                ]
            },
        )

    with pytest.raises(ValueError, match="duplicate calibration"):
        CalibrationDataset(
            records=(*records, records[-1]),
            horizons=(5,),
            metadata={},
        )


def test_calibration_report_uses_true_even_sample_median_and_reports_ties():
    records = []
    for context_id, regret in (
        ("context-0", 0.0),
        ("context-1", 10.0),
    ):
        terminal = {"recipe.a": 10.0, "recipe.b": 10.0 + regret}
        for recipe, value in terminal.items():
            row = _record(recipe, None, value, value)
            records.append(
                CalibrationRecord(
                    **{
                        **row.__dict__,
                        "context_id": context_id,
                    }
                )
            )
        for recipe in terminal:
            row = _record(
                recipe,
                5,
                1.0 if recipe == "recipe.b" else 2.0,
                terminal[recipe],
            )
            records.append(
                CalibrationRecord(
                    **{
                        **row.__dict__,
                        "context_id": context_id,
                    }
                )
            )
    dataset = CalibrationDataset(
        records=tuple(records),
        horizons=(5,),
        metadata={"recipe_ids": ["recipe.a", "recipe.b"]},
    )

    row = calibration_report(dataset)["horizons"][0]

    assert row["median_regret"] == 5.0
    assert row["terminal_winner_tie_rate"] == 0.5


def test_specialization_report_detects_state_dependent_terminal_winners():
    records = []
    for context_id, category, terminal in (
        (
            "context-normal",
            "normal",
            {"recipe.a": 10.0, "recipe.b": 12.0},
        ),
        (
            "context-failure",
            "machine_failure",
            {"recipe.a": 15.0, "recipe.b": 9.0},
        ),
    ):
        for recipe, value in terminal.items():
            for horizon, score in ((None, value), (5, value)):
                row = _record(recipe, horizon, score, value)
                records.append(
                    CalibrationRecord(
                        **{
                            **row.__dict__,
                            "context_id": context_id,
                            "state_category": category,
                        }
                    )
                )
    dataset = CalibrationDataset(
        records=tuple(records),
        horizons=(5,),
        metadata={"recipe_ids": ["recipe.a", "recipe.b"]},
    )

    specialization = calibration_report(dataset)[
        "terminal_specialization"
    ]

    assert specialization["winner_is_state_dependent"]
    assert specialization["distinct_winner_recipe_ids"] == [
        "recipe.a",
        "recipe.b",
    ]


def test_horizon_selection_penalizes_undefined_spearman_groups():
    records = []
    terminal = {"recipe.a": 10.0, "recipe.b": 20.0, "recipe.c": 30.0}
    for context_id in ("context-0", "context-1"):
        for recipe, value in terminal.items():
            for horizon, score in (
                (None, value),
                (
                    5,
                    value if context_id == "context-0" else 1.0,
                ),
                (10, value),
            ):
                row = _record(recipe, horizon, score, value)
                records.append(
                    CalibrationRecord(
                        **{
                            **row.__dict__,
                            "context_id": context_id,
                        }
                    )
                )
    dataset = CalibrationDataset(
        records=tuple(records),
        horizons=(5, 10),
        metadata={
            "recipe_ids": ["recipe.a", "recipe.b", "recipe.c"]
        },
    )

    report = calibration_report(dataset)
    by_horizon = {
        row["horizon"]: row for row in report["horizons"]
    }

    assert by_horizon[5]["spearman_mean"] == 1.0
    assert by_horizon[5]["spearman_coverage"] == 0.5
    assert by_horizon[5]["coverage_adjusted_spearman"] == 0.5
    assert by_horizon[10]["coverage_adjusted_spearman"] == 1.0
    assert report["recommended_horizon"] == 10
