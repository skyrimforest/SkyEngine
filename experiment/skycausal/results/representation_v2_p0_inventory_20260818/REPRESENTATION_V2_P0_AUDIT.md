# Structured State Representation V2 P0 Audit

## 1. Status

```text
Phase:                              P0_RAW_STATE_INVENTORY
Specification SHA-256:              f37f2099e7b4d70ee2075f2da83975c6f68e5cbecc51cbb4a6cc41754c6c6b73
Protocol fingerprint:               ddfcfcf6e53981f48bdfe01f7bf9f09c163deae57c412581604157a053b036a7
Development roots inspected:        180 / 180
Contradiction pairs audited:         15 / 15
Confirmation root payloads read:     NO
Confirmation outcomes read:          NO
Shared root manifest index read:     YES, split filtering only
Simulator transitions:               0
New outcomes / roots / futures:      0 / 0 / 0
StructuredStateExporter implemented: NO
P1 automatically authorized:         NO
Verdict:                             P0_COMPLETE_STOP_AND_REVIEW
```

## 2. Representation Boundary

Phase 7.6B R0 used static aggregate features derived from
`FormalWorkload + FormalTopology`. The dynamic monitoring
`StateFeatureVector` was a separate subsystem and was not the failed
selector's input.

The inventory contains 54 semantic field patterns; 46 are candidate current-state inputs and 2 are blocked pending source-contract repair. The future firewall has 0 violations.

## 3. Frozen-root Observability

```text
All roots at t=0:                    True
All machines idle:                  True
All operations pending:             True
All transfer sets empty:            True
All AGVs taskless:                  True
All current paths absent:           True
```

The roots identify static operation-machine structure, configured
release/due/priority metadata, static topology, initial AGV layout, and
initial solver state. They do not identify running MAPF path interactions,
transfer-task interactions, or temporal history.

## 4. Source-contract Defect

```text
Roots with job metadata mismatch:    180 / 180
Release mismatches:                  368
Due mismatches:                      660
Priority mismatches:                 660
Processing matrices preserved:       180 / 180
```

The configured job time/priority metadata is present in each root artifact,
but it was not propagated into execution-layer `Job/Operation` objects.
P1 must fix or explicitly reconcile this source contract before the
exporter is implemented. Reading the runtime defaults as semantic values
would silently corrupt the representation.

## 5. Contradiction Cases

The deterministic selection deduplicated the Phase 7.7 directed nearest
neighbors and selected the 15 lowest-distance unique 1% contradictions,
breaking ties by larger bidirectional cross-regret and root IDs.

```text
Unique 1% contradiction pairs:      195
Audited pairs:                       15
Processing matrix differs:          15 / 15
Configured job metadata differs:    15 / 15
Same topology:                       15 / 15
Same initial AGV positions:          15 / 15
Same initial solver runtime:         15 / 15
Path/temporal cases identifiable:    0 / 15
```

The cases support entity-level operation-machine processing assignments
and configured job metadata as candidate information hidden by R0
aggregation. This is not a causal sufficiency claim. The existing roots
cannot test path-conflict, following, transport-interaction, or temporal
hypotheses.

## 6. P1 Entry Conditions

Before `StructuredStateExporter` implementation:

1. Freeze the authoritative source for configured and dynamically inserted
   job/operation metadata, and add config-to-runtime propagation tests.
2. Keep physical semantic state, solver runtime state, replay RNG state,
   future labels, and wall-clock telemetry in separate schema domains.
3. Define deterministic entity ordering and permutation-invariance tests.
4. Mark reference-path/conflict/history fields unavailable at `t=0`; do
   not synthesize evidence absent from the snapshot.
5. Obtain explicit review approval. Do not start R1-R5 or Phase 8.

## 7. Evidence

| Artifact | SHA-256 |
|---|---|
| `/Users/bytedance/project/learn/flex_manufacture/260601天工论文准备/codebase/SkyEngine/experiment/skycausal/results/phase76b_decision_stable_root_selection_20260817/phase76b_root_manifest.json` | `0f2028703f5a4e2995d5e1c36ac4448993fb2e2d8827722661d4af6b879db594` |
| `/Users/bytedance/project/learn/flex_manufacture/260601天工论文准备/codebase/SkyEngine/experiment/skycausal/results/phase77_observability_selective_override_20260817/phase77_nearest_neighbor_analysis.json` | `9797a6912d43ec2bfa91a62a6cca94141f0ec02502b59da2442f07ccf5312359` |
| `representation_v2_p0_protocol.json` | `4b951d8c3e156f5a5ed7a7e56b04a4fdf6919526c03efefb6edac8289f383035` |
| `state_inventory.json` | `2d761cdae76e5076c3b0d139c6345e00e68f65027bf7b4a2b56e4daf50282292` |
| `state_inventory.md` | `9ef06599b4497d0da70a834686927385745e613c0c6d430d55b7b3710fd30eee` |
| `feature_manifest.json` | `78845627b0368653e586247d08c6b456f718816de936ccb6a198cfa8eaf16bb6` |
| `aliasing_case_studies.json` | `8b75d6ce53ee5088a951d81e7854da2b40d4a97eb74d3bca676e8794c32d3877` |

## 8. Stop

```text
P0 inventory:                       COMPLETE
Future-information firewall:        PASS
Contradiction-case audit:            COMPLETE
StructuredStateExporter:            NOT IMPLEMENTED
Training / simulator execution:      NOT STARTED
STOP AND REVIEW:                     YES
```
