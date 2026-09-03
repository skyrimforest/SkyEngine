from dataclasses import replace

import pytest

from experiment.skycausal.monitoring.trigger_dataset import (
    SearchTriggerDataset,
    SearchTriggerRecord,
)
from test.skycausal.phase4e_helpers import feature_vector


def _record(step=10):
    return SearchTriggerRecord(
        context_id="context-a",
        snapshot_id=f"snapshot-{step}",
        snapshot_hash="a" * 64,
        tape_id="no-failure",
        tape_hash="b" * 64,
        step=step,
        state_category="normal",
        active_recipe_id="recipe.current",
        active_recipe_hash="c" * 64,
        active_runtime_hash="d" * 64,
        window_size=10,
        feature_vector=feature_vector(step),
        keep_terminal_outcome=100,
        keep_status="TERMINAL",
        oracle_best_outcome=90,
        oracle_status="TERMINAL",
        oracle_best_action="SWITCH:recipe.other",
        oracle_gain=10,
        search_cost={"search_runtime_ms": 12.0, "rollout_count": 3},
        oracle_switch_count=1,
        fallback_used=False,
    )


def test_trigger_dataset_identity_round_trip_and_duplicate_rejection():
    record = _record()
    dataset = SearchTriggerDataset(
        records=(record,),
        metadata={"expected_record_count": 1},
    )

    restored = SearchTriggerDataset.from_dict(dataset.to_dict())

    assert restored.dataset_hash == dataset.dataset_hash
    assert restored.records[0].record_id == record.record_id
    assert restored.records[0].search_worthwhile(delta=5)
    with pytest.raises(ValueError, match="duplicate"):
        SearchTriggerDataset(
            records=(record, replace(record)),
            metadata={},
        )


def test_dataset_hash_excludes_wall_clock_but_includes_work_counts():
    record = _record()
    baseline = SearchTriggerDataset(records=(record,), metadata={})
    slower = SearchTriggerDataset(
        records=(
            replace(
                record,
                search_cost={
                    "search_runtime_ms": 999.0,
                    "solver_runtime_ms": 777.0,
                    "rollout_count": 3,
                },
            ),
        ),
        metadata={},
    )
    more_work = SearchTriggerDataset(
        records=(
            replace(
                record,
                search_cost={
                    "search_runtime_ms": 12.0,
                    "rollout_count": 4,
                },
            ),
        ),
        metadata={},
    )

    assert slower.dataset_hash == baseline.dataset_hash
    assert more_work.dataset_hash != baseline.dataset_hash
