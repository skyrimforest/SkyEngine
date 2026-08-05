"""Build and validate immutable decision-backend model artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from .contracts import (
    PROMOTION_STATUSES,
    ModelArtifactManifest,
    TrainingRecipe,
    canonical_sha256,
    read_json,
    sha256_file,
    write_json,
)
from .dataset import (
    DecisionDatasetManifest,
    DatasetSplitManifest,
)


ARTIFACT_MANIFEST_FILE = "artifact.json"
REQUIRED_ARTIFACT_FILES = (
    "model.pt",
    "feature_schema.json",
    "action_schema.json",
    "normalization.json",
    "training_recipe.json",
    "dataset_manifest.json",
    "split_manifest.json",
    "calibration.json",
    "evaluation.json",
    "model_card.md",
)

_STATUS_GATES = {
    "candidate": (),
    "estimator_passed": ("estimator",),
    "calibration_passed": ("estimator", "calibration"),
    "shadow_passed": ("estimator", "calibration", "shadow"),
    "terminal_value_passed": (
        "estimator",
        "calibration",
        "shadow",
        "terminal_value",
    ),
    "promoted": (
        "estimator",
        "calibration",
        "shadow",
        "terminal_value",
    ),
}


def _validate_artifact_files(artifact_dir: Path) -> None:
    missing = [
        name
        for name in REQUIRED_ARTIFACT_FILES
        if not (artifact_dir / name).is_file()
    ]
    if missing:
        raise ValueError(
            "artifact directory is missing: " + ", ".join(missing)
        )
    if (artifact_dir / "model.pt").stat().st_size <= 0:
        raise ValueError("model.pt must not be empty")
    if not (artifact_dir / "model_card.md").read_text(
        encoding="utf-8"
    ).strip():
        raise ValueError("model_card.md must not be empty")

    expected = set(REQUIRED_ARTIFACT_FILES) | {
        ARTIFACT_MANIFEST_FILE
    }
    actual = {
        path.name
        for path in artifact_dir.iterdir()
        if path.is_file()
    }
    extra = sorted(actual - expected)
    if extra:
        raise ValueError(
            "artifact contains untracked files: " + ", ".join(extra)
        )


def _read_contracts(artifact_dir: Path):
    feature_schema = read_json(artifact_dir / "feature_schema.json")
    action_schema = read_json(artifact_dir / "action_schema.json")
    normalization = read_json(artifact_dir / "normalization.json")
    calibration = read_json(artifact_dir / "calibration.json")
    evaluation = read_json(artifact_dir / "evaluation.json")
    recipe = TrainingRecipe.from_dict(
        read_json(artifact_dir / "training_recipe.json")
    )
    dataset_manifest = DecisionDatasetManifest.from_dict(
        read_json(artifact_dir / "dataset_manifest.json")
    )
    split_manifest = DatasetSplitManifest.from_dict(
        read_json(artifact_dir / "split_manifest.json")
    )
    return (
        feature_schema,
        action_schema,
        normalization,
        calibration,
        evaluation,
        recipe,
        dataset_manifest,
        split_manifest,
    )


def _validate_contract_links(
    artifact_dir: Path,
    *,
    feature_schema: Mapping[str, Any],
    action_schema: Mapping[str, Any],
    normalization: Mapping[str, Any],
    calibration: Mapping[str, Any],
    evaluation: Mapping[str, Any],
    recipe: TrainingRecipe,
    dataset_manifest: DecisionDatasetManifest,
    split_manifest: DatasetSplitManifest,
) -> None:
    if not feature_schema:
        raise ValueError("feature_schema.json must not be empty")
    if not normalization:
        raise ValueError("normalization.json must not be empty")
    if not calibration:
        raise ValueError("calibration.json must not be empty")
    if not evaluation:
        raise ValueError("evaluation.json must not be empty")

    feature_schema_hash = sha256_file(
        artifact_dir / "feature_schema.json"
    )
    if feature_schema_hash != recipe.feature_schema_hash:
        raise ValueError(
            "training recipe feature schema hash mismatch"
        )
    if feature_schema_hash != dataset_manifest.feature_schema_hash:
        raise ValueError("dataset feature schema hash mismatch")

    vocabulary = action_schema.get("action_vocabulary")
    if not isinstance(vocabulary, list):
        raise ValueError(
            "action_schema.json must define action_vocabulary"
        )
    if tuple(vocabulary) != recipe.action_vocabulary:
        raise ValueError(
            "action schema vocabulary does not match training recipe"
        )
    if tuple(vocabulary) != dataset_manifest.action_vocabulary:
        raise ValueError(
            "action schema vocabulary does not match dataset"
        )
    if (
        action_schema.get("legal_mask_semantics")
        != "true_means_eligible"
    ):
        raise ValueError(
            "action schema must declare true_means_eligible mask semantics"
        )

    if split_manifest.manifest_hash != recipe.split_manifest_hash:
        raise ValueError(
            "training recipe split manifest hash mismatch"
        )
    if (
        split_manifest.manifest_hash
        != dataset_manifest.split_manifest_hash
    ):
        raise ValueError("dataset split manifest hash mismatch")


def _validate_gate_evidence(
    promotion_status: str,
    evaluation: Mapping[str, Any],
) -> None:
    required_gates = _STATUS_GATES[promotion_status]
    gates = evaluation.get("gates")
    if not isinstance(gates, Mapping):
        if required_gates:
            raise ValueError(
                "evaluation.json must contain gate evidence"
            )
        return
    failed = [
        gate
        for gate in required_gates
        if gates.get(gate) is not True
    ]
    if failed:
        raise ValueError(
            f"{promotion_status} requires passed gates: "
            + ", ".join(failed)
        )


def build_model_artifact_manifest(
    artifact_dir: Path,
    *,
    code_commit: str,
    container_digest: str,
    promotion_status: str = "candidate",
    metadata: Mapping[str, Any] | None = None,
) -> ModelArtifactManifest:
    artifact_dir = Path(artifact_dir)
    if not artifact_dir.is_dir():
        raise ValueError(
            f"artifact directory does not exist: {artifact_dir}"
        )
    manifest_path = artifact_dir / ARTIFACT_MANIFEST_FILE
    if manifest_path.exists():
        raise FileExistsError(
            "refusing to overwrite immutable artifact.json"
        )
    if promotion_status not in PROMOTION_STATUSES:
        raise ValueError(f"unknown promotion status: {promotion_status}")
    _validate_artifact_files(artifact_dir)
    (
        feature_schema,
        action_schema,
        normalization,
        calibration,
        evaluation,
        recipe,
        dataset_manifest,
        split_manifest,
    ) = _read_contracts(artifact_dir)
    _validate_contract_links(
        artifact_dir,
        feature_schema=feature_schema,
        action_schema=action_schema,
        normalization=normalization,
        calibration=calibration,
        evaluation=evaluation,
        recipe=recipe,
        dataset_manifest=dataset_manifest,
        split_manifest=split_manifest,
    )
    _validate_gate_evidence(promotion_status, evaluation)

    file_hashes = {
        name: sha256_file(artifact_dir / name)
        for name in REQUIRED_ARTIFACT_FILES
    }
    manifest = ModelArtifactManifest(
        backend_family=recipe.model_family,
        model_architecture=recipe.model_architecture,
        weights_sha256=file_hashes["model.pt"],
        feature_schema_hash=file_hashes["feature_schema.json"],
        action_schema_hash=file_hashes["action_schema.json"],
        training_recipe_hash=recipe.recipe_hash,
        dataset_manifest_hash=dataset_manifest.manifest_hash,
        split_manifest_hash=split_manifest.manifest_hash,
        code_commit=code_commit,
        container_digest=container_digest,
        random_seeds=recipe.random_seeds,
        fallback_backend_config=recipe.fallback_backend_config,
        promotion_status=promotion_status,
        file_hashes=file_hashes,
        metadata=metadata or {},
    )
    write_json(manifest_path, manifest.to_dict())
    return manifest


def validate_model_artifact(
    artifact_dir: Path,
) -> ModelArtifactManifest:
    artifact_dir = Path(artifact_dir)
    manifest_path = artifact_dir / ARTIFACT_MANIFEST_FILE
    if not manifest_path.is_file():
        raise ValueError("artifact directory is missing artifact.json")
    _validate_artifact_files(artifact_dir)
    manifest = ModelArtifactManifest.from_dict(
        read_json(manifest_path)
    )
    (
        feature_schema,
        action_schema,
        normalization,
        calibration,
        evaluation,
        recipe,
        dataset_manifest,
        split_manifest,
    ) = _read_contracts(artifact_dir)
    _validate_contract_links(
        artifact_dir,
        feature_schema=feature_schema,
        action_schema=action_schema,
        normalization=normalization,
        calibration=calibration,
        evaluation=evaluation,
        recipe=recipe,
        dataset_manifest=dataset_manifest,
        split_manifest=split_manifest,
    )
    _validate_gate_evidence(manifest.promotion_status, evaluation)

    actual_hashes = {
        name: sha256_file(artifact_dir / name)
        for name in REQUIRED_ARTIFACT_FILES
    }
    if actual_hashes != dict(manifest.file_hashes):
        raise ValueError("model artifact file hash mismatch")
    if manifest.feature_schema_hash != actual_hashes[
        "feature_schema.json"
    ]:
        raise ValueError("artifact feature schema hash mismatch")
    if manifest.action_schema_hash != actual_hashes[
        "action_schema.json"
    ]:
        raise ValueError("artifact action schema hash mismatch")
    if manifest.training_recipe_hash != recipe.recipe_hash:
        raise ValueError("artifact training recipe hash mismatch")
    if (
        manifest.dataset_manifest_hash
        != dataset_manifest.manifest_hash
    ):
        raise ValueError("artifact dataset manifest hash mismatch")
    if manifest.split_manifest_hash != split_manifest.manifest_hash:
        raise ValueError("artifact split manifest hash mismatch")
    if manifest.backend_family != recipe.model_family:
        raise ValueError("artifact backend family mismatch")
    if canonical_sha256(manifest.model_architecture) != canonical_sha256(
        recipe.model_architecture
    ):
        raise ValueError("artifact model architecture mismatch")
    if manifest.random_seeds != recipe.random_seeds:
        raise ValueError("artifact random seeds mismatch")
    if canonical_sha256(
        manifest.fallback_backend_config
    ) != canonical_sha256(recipe.fallback_backend_config):
        raise ValueError("artifact fallback backend mismatch")
    return manifest
