from experiment.skycausal.phase76.analysis import (
    expected_q_targets,
    precision_summary,
    predictability_audit,
    stable_headroom,
)
from experiment.skycausal.phase76.protocol import protocol_payload
from experiment.skycausal.phase76.replay import replay_selection


ACTIONS = ("A", "B", "C", "D")


def _outcome(
    context: str,
    *,
    index: int,
    costs: tuple[float, float, float, float],
    split: str = "development",
    workload: str = "w0",
    topology: str = "t0",
):
    return {
        "context_id": context,
        "context_index": int(context[-1]),
        "workload_family": workload,
        "topology_family": topology,
        "future_id": f"{context}-{split}-{index}",
        "future_split": split,
        "future_index": index,
        "tape_family": "no_failure",
        "action_outcomes": [
            {
                "action_id": action_id,
                "evaluation_cost": cost,
                "switch_count": action_index,
                "target_recipe_id": f"recipe-{action_id}",
                "terminal_status": "TERMINAL",
            }
            for action_index, (action_id, cost) in enumerate(
                zip(ACTIONS, costs)
            )
        ],
    }


def test_phase76_protocol_stops_after_pilot_review():
    protocol = protocol_payload()
    assert protocol["full_development_authorized"] is False
    assert protocol["phase8_authorized"] is False
    assert protocol["stop_after"] == "PHASE7_6_PILOT_AUDIT.md"


def test_expected_q_precision_uses_paired_top2_mc_se():
    rows = [
        _outcome(
            "context0",
            index=index,
            costs=(10.0, 12.0, 20.0, 30.0),
        )
        for index in range(4)
    ]
    targets = expected_q_targets(rows, development_k=4)
    root = targets["rows"][0]
    assert root["expected_action_id"] == "A"
    assert root["second_action_id"] == "B"
    assert root["top2_paired_difference_mc_se"] == 0.0
    assert root["precision_passed"]
    assert precision_summary(targets)["passed"]


def test_stable_headroom_refits_context_best_from_development_only():
    development = []
    for index in range(4):
        development.append(
            _outcome(
                "context0",
                index=index,
                costs=(5.0, 40.0, 50.0, 60.0),
            )
        )
        development.append(
            _outcome(
                "context1",
                index=index,
                costs=(30.0, 12.0, 35.0, 45.0),
                topology="t1",
            )
        )
    targets = expected_q_targets(development, development_k=4)
    held = [
        _outcome(
            "context0",
            index=index,
            costs=(5.0, 40.0, 50.0, 60.0),
            split="held",
        )
        for index in range(2)
    ] + [
        _outcome(
            "context1",
            index=index,
            costs=(30.0, 12.0, 35.0, 45.0),
            split="held",
            topology="t1",
        )
        for index in range(2)
    ]
    result = stable_headroom(targets, development, held)
    assert result["context_best_mapping"]["w0"]["action_id"] == "A"
    assert result["stable_relative_gain"]["mean"] > 0
    assert result["future_completion_regression_count"] == 0
    assert result["gate_passed"]


def test_pilot_predictability_audit_marks_cell_entropy_unidentifiable():
    rows = []
    for context_index in range(2):
        rows.extend(
            _outcome(
                f"context{context_index}",
                index=index,
                costs=(
                    (10.0, 20.0, 30.0, 40.0)
                    if context_index == 0
                    else (20.0, 10.0, 30.0, 40.0)
                ),
                workload=f"w{context_index}",
                topology=f"t{context_index}",
            )
            for index in range(4)
        )
    audit = predictability_audit(
        expected_q_targets(rows, development_k=4)
    )
    assert audit["entropy_bits"]["H_A"] == 1.0
    assert audit["entropy_bits"]["H_A_given_workload_topology"] == 0.0
    assert audit["fine_grained_predictability_claim_authorized"] is False


def test_replay_selection_uses_only_root_future_identity():
    outcomes = {
        "rows": [
            {
                "context_id": f"context-{index}",
                "future_id": f"future-{index}",
                "future_split": "development",
                "future_index": index,
                "tape_hash": f"tape-{index}",
                "semantic_hash": f"semantic-{index}",
                "selected_evaluation_cost": 1000 - index,
            }
            for index in range(20)
        ]
    }
    first = replay_selection(outcomes)
    for row in outcomes["rows"]:
        row["selected_evaluation_cost"] *= -1
    second = replay_selection(outcomes)
    assert first == second
    assert len(first) == 12
