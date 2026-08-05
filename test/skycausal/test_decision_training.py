import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import trainer as trainer_package
from trainer.decision_backend import (
    DecisionTransition,
    TrainingRecipe,
    build_cluster_split,
    build_model_artifact_manifest,
    canonical_sha256,
    decision_transition_from_audit,
    sha256_file,
    validate_dataset_directory,
    validate_model_artifact,
    validate_transitions,
    write_decision_dataset,
)
from trainer.decision_backend.contracts import write_json


def _digest(value):
    return canonical_sha256({"value": value})


def _transitions(feature_schema_hash, cluster_count=6):
    records = []
    action_vocabulary = ("wait", "reassign")
    for cluster_index in range(cluster_count):
        cluster_id = f"family-a/instance-{cluster_index}/seed-42"
        group_id = f"group-{cluster_index}"
        snapshot_hash = _digest(f"snapshot-{cluster_index}")
        state = {
            "event_type": "machine_breakdown",
            "features": {"duration_steps": cluster_index + 1},
        }
        for action_index, action_id in enumerate(action_vocabulary):
            records.append(
                DecisionTransition(
                    decision_id=f"decision-{cluster_index}-{action_index}",
                    counterfactual_group_id=group_id,
                    cluster_id=cluster_id,
                    snapshot_hash=snapshot_hash,
                    event_type="machine_breakdown",
                    decision_state=state,
                    feature_schema_hash=feature_schema_hash,
                    action_vocabulary=action_vocabulary,
                    legal_action_ids=action_vocabulary,
                    legal_action_mask=(True, True),
                    selected_action_id=action_id,
                    selected_solver_profile=None,
                    behavior_backend="counterfactual_fork",
                    behavior_config_hash=_digest("behavior-config"),
                    behavior_propensity=0.5,
                    duration_steps=cluster_index + action_index + 1,
                    cumulative_cost={
                        "makespan": 100 + cluster_index - action_index,
                        "twt": 10 + cluster_index,
                    },
                    next_decision_state=None,
                    terminal=True,
                    terminal_makespan=100 + cluster_index,
                    terminal_twt=10 + cluster_index,
                    terminal_otd=0.9,
                    terminal_nervousness=float(action_index),
                    physical_invariants={
                        "completion": True,
                        "capacity": True,
                    },
                    planning_seed=1000 + cluster_index,
                    execution_seed=2000 + cluster_index,
                    code_commit="abc123",
                    container_digest="sha256:test-image",
                    input_artifact_hash=_digest("input-artifact"),
                )
            )
    return tuple(records)


class DecisionTrainingContractTest(unittest.TestCase):
    def test_trainer_package_does_not_eagerly_import_torch(self):
        self.assertEqual(trainer_package.__name__, "trainer")
        self.assertNotIn("trainer.ppo_trainer", sys.modules)

    def test_transition_round_trip_and_strict_fields(self):
        transition = _transitions(_digest("feature-schema"), 3)[0]
        restored = DecisionTransition.from_dict(transition.to_dict())
        self.assertEqual(restored, transition)
        self.assertEqual(restored.record_hash, transition.record_hash)

        payload = transition.to_dict()
        payload["ignored"] = True
        with self.assertRaisesRegex(
            ValueError,
            "unknown decision transition",
        ):
            DecisionTransition.from_dict(payload)

    def test_transition_rejects_illegal_selected_action(self):
        payload = _transitions(_digest("feature-schema"), 3)[0].to_dict()
        payload["selected_action_id"] = "unavailable"
        with self.assertRaisesRegex(
            ValueError,
            "selected_action_id must be legal",
        ):
            DecisionTransition.from_dict(payload)

    def test_counterfactual_group_cannot_mix_snapshots(self):
        records = list(_transitions(_digest("feature-schema"), 3))
        payload = records[1].to_dict()
        payload["snapshot_hash"] = _digest("different-snapshot")
        records[1] = DecisionTransition.from_dict(payload)
        with self.assertRaisesRegex(
            ValueError,
            "counterfactual_group_id must identify one state",
        ):
            validate_transitions(records)

    def test_decision_audit_adapter_requires_explicit_rollout_provenance(
        self,
    ):
        audit = {
            "schema_version": "skycausal.event-response.v1",
            "event_type": "machine_breakdown",
            "event_intensity": {
                "severity": "high",
                "duration_steps": 20,
            },
            "status": "applied",
            "decision_state": {
                "event_type": "machine_breakdown",
                "features": {"duration_steps": 20},
                "context": {},
            },
            "decision_budget": {"wall_time_ms": 100},
            "legal_actions": [
                {"action_id": "reassign"},
                {"action_id": "wait"},
            ],
            "decision": {
                "backend_type": "priority",
                "selected_action": {
                    "action_id": "reassign",
                    "solver_profile": None,
                },
                "score": 1.0,
                "reason": "fixture",
                "backend_config": {"type": "priority"},
            },
            "profile_activation": None,
        }
        transition = decision_transition_from_audit(
            audit,
            decision_id="decision-audit-1",
            counterfactual_group_id="group-audit-1",
            cluster_id="family/instance/seed",
            snapshot_hash=_digest("snapshot"),
            feature_schema_hash=_digest("feature-schema"),
            action_vocabulary=("wait", "reassign", "global"),
            behavior_propensity=0.5,
            duration_steps=20,
            cumulative_cost={"makespan": 12.0},
            next_decision_state=None,
            terminal=True,
            terminal_metrics={
                "makespan": 120.0,
                "twt": 3.0,
                "otd": 0.8,
                "nervousness": 1.0,
            },
            physical_invariants={"completion": True},
            planning_seed=10,
            execution_seed=20,
            code_commit="abc123",
            container_digest="sha256:test-image",
            input_artifact_hash=_digest("input"),
        )

        self.assertEqual(
            transition.legal_action_ids,
            ("wait", "reassign"),
        )
        self.assertEqual(
            transition.legal_action_mask,
            (True, True, False),
        )
        self.assertEqual(
            transition.event_intensity,
            {"severity": "high", "duration_steps": 20},
        )
        self.assertEqual(
            transition.metadata["behavior_backend_config"],
            {"type": "priority"},
        )

        invalid_audit = dict(audit)
        invalid_audit["status"] = "not_applicable"
        with self.assertRaisesRegex(
            ValueError,
            "only applied decision audits",
        ):
            decision_transition_from_audit(
                invalid_audit,
                decision_id="invalid",
                counterfactual_group_id="group-invalid",
                cluster_id="family/instance/seed",
                snapshot_hash=_digest("snapshot"),
                feature_schema_hash=_digest("feature-schema"),
                action_vocabulary=("wait", "reassign"),
                behavior_propensity=1.0,
                duration_steps=1,
                cumulative_cost={"makespan": 1.0},
                next_decision_state=None,
                terminal=True,
                terminal_metrics={},
                physical_invariants={"completion": True},
                planning_seed=10,
                execution_seed=20,
                code_commit="abc123",
                container_digest="sha256:test-image",
                input_artifact_hash=_digest("input"),
            )

    def test_cluster_split_keeps_counterfactual_groups_isolated(self):
        records = _transitions(_digest("feature-schema"))
        manifest = build_cluster_split(records, seed=19)

        self.assertEqual(
            set(manifest.split_record_counts),
            {"train", "development", "locked_validation"},
        )
        for group_id in {item.counterfactual_group_id for item in records}:
            splits = {
                manifest.assignments[item.cluster_id]
                for item in records
                if item.counterfactual_group_id == group_id
            }
            self.assertEqual(len(splits), 1)

    def test_dataset_is_immutable_and_detects_tampering(self):
        records = _transitions(_digest("feature-schema"))
        split = build_cluster_split(records, seed=21)
        with tempfile.TemporaryDirectory() as directory:
            dataset_dir = Path(directory) / "dataset"
            manifest = write_decision_dataset(
                dataset_dir,
                records,
                split,
            )
            loaded, loaded_split, loaded_manifest = (
                validate_dataset_directory(dataset_dir)
            )
            self.assertEqual(len(loaded), len(records))
            self.assertEqual(
                loaded_split.manifest_hash,
                split.manifest_hash,
            )
            self.assertEqual(
                loaded_manifest.manifest_hash,
                manifest.manifest_hash,
            )

            with self.assertRaisesRegex(
                FileExistsError,
                "refusing to overwrite",
            ):
                write_decision_dataset(dataset_dir, records, split)

            with (dataset_dir / "transitions.jsonl").open(
                "a",
                encoding="utf-8",
            ) as handle:
                handle.write("{}\n")
            with self.assertRaisesRegex(
                ValueError,
                "invalid transition",
            ):
                validate_dataset_directory(dataset_dir)

    def test_recipe_requires_declared_fields_and_hashes(self):
        recipe = self._recipe(
            _digest("feature-schema"),
            _digest("split-manifest"),
        )
        restored = TrainingRecipe.from_dict(recipe.to_dict())
        self.assertEqual(restored.recipe_hash, recipe.recipe_hash)

        payload = recipe.to_dict()
        payload["silent_override"] = True
        with self.assertRaisesRegex(
            ValueError,
            "unknown training recipe",
        ):
            TrainingRecipe.from_dict(payload)

    def test_artifact_binds_all_contracts_and_detects_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact_dir = self._artifact_fixture(Path(directory))
            manifest = build_model_artifact_manifest(
                artifact_dir,
                code_commit="abc123",
                container_digest="sha256:test-image",
            )
            restored = validate_model_artifact(artifact_dir)
            self.assertEqual(
                restored.artifact_hash,
                manifest.artifact_hash,
            )

            with (artifact_dir / "model.pt").open("ab") as handle:
                handle.write(b"tampered")
            with self.assertRaisesRegex(
                ValueError,
                "model artifact file hash mismatch",
            ):
                validate_model_artifact(artifact_dir)

    def test_artifact_status_requires_gate_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact_dir = self._artifact_fixture(Path(directory))
            with self.assertRaisesRegex(
                ValueError,
                "requires passed gates",
            ):
                build_model_artifact_manifest(
                    artifact_dir,
                    code_commit="abc123",
                    container_digest="sha256:test-image",
                    promotion_status="estimator_passed",
                )

    @staticmethod
    def _recipe(feature_schema_hash, split_manifest_hash):
        return TrainingRecipe(
            recipe_id="masked-advantage-v1",
            model_family="neural_advantage",
            model_architecture={
                "type": "mlp",
                "hidden_sizes": [64, 64],
            },
            feature_schema_version="decision-features.v1",
            feature_schema_hash=feature_schema_hash,
            action_vocabulary=("wait", "reassign"),
            target_definitions={
                "advantage": "reference_cost-action_cost",
            },
            losses={"regression": "huber", "ranking": "pairwise"},
            optimizer={"type": "adam", "lr": 0.001},
            scheduler={},
            random_seeds=(11, 23, 37),
            data_filters={"physical_invariants": "all_passed"},
            split_manifest_hash=split_manifest_hash,
            early_stopping_metric="development.rank_correlation",
            calibration={"method": "temperature_scaling"},
            fallback_backend_config={
                "type": "fixed",
                "preferred_action_id": "wait",
            },
        )

    def _artifact_fixture(self, root):
        artifact_dir = root / "artifact"
        dataset_dir = root / "dataset"
        artifact_dir.mkdir()

        write_json(
            artifact_dir / "feature_schema.json",
            {
                "schema_version": "decision-features.v1",
                "features": ["duration_steps"],
            },
        )
        feature_schema_hash = sha256_file(
            artifact_dir / "feature_schema.json"
        )
        records = _transitions(feature_schema_hash)
        split = build_cluster_split(records, seed=23)
        write_decision_dataset(dataset_dir, records, split)

        shutil.copyfile(
            dataset_dir / "dataset_manifest.json",
            artifact_dir / "dataset_manifest.json",
        )
        shutil.copyfile(
            dataset_dir / "split_manifest.json",
            artifact_dir / "split_manifest.json",
        )
        write_json(
            artifact_dir / "action_schema.json",
            {
                "schema_version": "decision-actions.v1",
                "action_vocabulary": ["wait", "reassign"],
                "legal_mask_semantics": "true_means_eligible",
            },
        )
        write_json(
            artifact_dir / "normalization.json",
            {"duration_steps": {"mean": 3.5, "std": 1.2}},
        )
        write_json(
            artifact_dir / "calibration.json",
            {"status": "not_evaluated"},
        )
        write_json(
            artifact_dir / "evaluation.json",
            {"gates": {}},
        )
        recipe = self._recipe(
            feature_schema_hash,
            split.manifest_hash,
        )
        write_json(
            artifact_dir / "training_recipe.json",
            recipe.to_dict(),
        )
        (artifact_dir / "model.pt").write_bytes(b"test-model-weights")
        (artifact_dir / "model_card.md").write_text(
            "# Test model\n",
            encoding="utf-8",
        )
        return artifact_dir


if __name__ == "__main__":
    unittest.main()
