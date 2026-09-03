import json

import pytest

from experiment.skycausal.representation_v2.p0_inventory import (
    build_feature_manifest,
    build_state_inventory,
    run_p0,
)
from experiment.skycausal.representation_v2.protocol import protocol_payload


@pytest.fixture(scope="module")
def p0_output(tmp_path_factory):
    output = tmp_path_factory.mktemp("representation-v2-p0")
    result = run_p0(output)
    return output, result


def test_protocol_freezes_artifact_only_p0_boundary():
    protocol = protocol_payload()
    assert protocol["phase"] == "P0_RAW_STATE_INVENTORY"
    assert protocol["source_artifacts"]["root_count"] == 180
    assert protocol["source_artifacts"]["shared_root_manifest_index_read"]
    assert not protocol["source_artifacts"]["confirmation_root_payloads_read"]
    assert not protocol["source_artifacts"]["confirmation_outcomes_read"]
    assert protocol["inventory_contract"]["simulator_transition_calls"] == 0
    assert (
        protocol["inventory_contract"]["state_exporter_implementation"]
        is False
    )
    assert "structured_state_exporter_implementation" in protocol["forbidden"]
    assert "phase8" in protocol["forbidden"]


def test_feature_manifest_enforces_future_firewall():
    manifest = build_feature_manifest()
    assert manifest["firewall_violation_count"] == 0
    assert manifest["blocked_source_contract_pattern_count"] == 2
    assert manifest["label_side_only"]
    assert all(
        not item["uses_future"] and item["online_available"]
        for item in manifest["candidate_inputs"]
    )
    assert all(
        item["input_status"] == "blocked_source_contract"
        for item in manifest["blocked_source_contract"]
    )
    assert all(
        item["uses_future"] and not item["online_available"]
        for item in manifest["label_side_only"]
    )


def test_inventory_separates_r0_monitoring_and_source_contract():
    inventory = build_state_inventory()
    facts = inventory["facts"]
    boundary = inventory["critical_boundary"]
    assert facts["root_count"] == 180
    assert facts["timeline_counts"] == {"0": 180}
    assert facts["all_machines_idle"]
    assert facts["all_operations_pending"]
    assert facts["all_transfer_sets_empty"]
    assert facts["all_agvs_taskless"]
    assert facts["all_current_paths_absent"]
    assert facts["configured_runtime_processing_matrix_match_count"] == 180
    assert (
        facts["root_count_with_config_runtime_job_metadata_mismatch"] == 180
    )
    assert boundary["phase76b_r0_is_static"]
    assert boundary["monitoring_state_feature_is_distinct"]
    assert boundary["p1_requires_metadata_source_reconciliation"]
    assert not boundary["path_interaction_observable_in_existing_roots"]
    assert not boundary["temporal_aliasing_observable_in_existing_roots"]


def test_run_p0_writes_complete_stop_and_review_artifacts(p0_output):
    output, result = p0_output
    expected = {
        "representation_v2_p0_protocol.json",
        "state_inventory.json",
        "state_inventory.md",
        "feature_manifest.json",
        "aliasing_case_studies.json",
        "REPRESENTATION_V2_P0_AUDIT.md",
    }
    assert {path.name for path in output.iterdir()} == expected
    assert result["verdict"] == "P0_COMPLETE_STOP_AND_REVIEW"
    assert result["root_count"] == 180
    assert result["case_count"] == 15
    assert result["firewall_violation_count"] == 0

    cases = json.loads(
        (output / "aliasing_case_studies.json").read_text(encoding="utf-8")
    )
    summary = cases["summary"]
    assert summary["unique_phase77_contradiction_pair_count"] == 195
    assert summary["processing_matrix_diff_case_count"] == 15
    assert summary["job_metadata_diff_case_count"] == 15
    assert summary["same_topology_case_count"] == 15
    assert summary["same_initial_agv_positions_case_count"] == 15
    assert summary["same_solver_runtime_case_count"] == 15
    assert summary["path_or_temporal_case_count"] == 0
    assert len(
        {
            tuple(sorted((case["left_root_id"], case["right_root_id"])))
            for case in cases["cases"]
        }
    ) == 15

    audit = (output / "REPRESENTATION_V2_P0_AUDIT.md").read_text(
        encoding="utf-8"
    )
    assert "P0_COMPLETE_STOP_AND_REVIEW" in audit
    assert "StructuredStateExporter implemented: NO" in audit
    assert "STOP AND REVIEW:                     YES" in audit
