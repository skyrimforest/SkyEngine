"""Discovery and validation for an open, versioned solver catalog."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any

from experiment.skycausal.portfolio_sampling import SolverOption
from experiment.skycausal.solver_manifest import SolverManifest


SOLVER_CATALOG_SCHEMA_VERSION = "skycausal.solver-catalog.v1"


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class SolverCatalog:
    """Immutable lookup over independently registered solver manifests."""

    def __init__(self, manifests: Iterable[SolverManifest]):
        by_id: dict[str, SolverManifest] = {}
        for manifest in manifests:
            if not isinstance(manifest, SolverManifest):
                raise TypeError(
                    "solver catalog accepts SolverManifest values only"
                )
            if manifest.solver_id in by_id:
                raise ValueError(
                    "duplicate solver_id in catalog: "
                    f"{manifest.solver_id}"
                )
            by_id[manifest.solver_id] = manifest
        if not by_id:
            raise ValueError(
                "solver catalog requires at least one manifest"
            )
        self._by_id = dict(sorted(by_id.items()))

    @classmethod
    def load_directory(
        cls,
        directory: str | Path,
        *,
        domain: str | None = None,
    ):
        root = Path(directory)
        if not root.is_dir():
            raise ValueError(
                f"solver manifest directory does not exist: {root}"
            )
        manifests = []
        for path in sorted(root.glob("*.json")):
            manifest = SolverManifest.from_path(path)
            if domain is None or manifest.domain == str(domain):
                manifests.append(manifest)
        if not manifests:
            qualifier = "" if domain is None else f" for {domain}"
            raise ValueError(
                f"no solver manifests found{qualifier} in {root}"
            )
        return cls(manifests)

    @property
    def solver_ids(self) -> tuple[str, ...]:
        return tuple(self._by_id)

    @property
    def manifests(self) -> tuple[SolverManifest, ...]:
        return tuple(self._by_id.values())

    def get(self, solver_id: str) -> SolverManifest:
        try:
            return self._by_id[str(solver_id)]
        except KeyError as exc:
            raise KeyError(
                f"unknown solver_id: {solver_id!r}"
            ) from exc

    def matching(
        self,
        *,
        domain: str | None = None,
        required_capabilities: Sequence[str] = (),
        minimum_budget_ms: int | None = None,
    ) -> tuple[SolverManifest, ...]:
        required = {
            str(getattr(item, "value", item))
            for item in required_capabilities
        }
        matches = []
        for manifest in self.manifests:
            if domain is not None and manifest.domain != str(domain):
                continue
            if not required.issubset(set(manifest.capabilities)):
                continue
            if (
                minimum_budget_ms is not None
                and manifest.max_budget_ms < int(minimum_budget_ms)
            ):
                continue
            matches.append(manifest)
        return tuple(matches)

    def create_option(
        self,
        solver_id: str,
        *,
        budget_ms: int,
        config_overrides: Mapping[str, Any] | None = None,
        prior_score: float = 0.0,
        required_capabilities: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> SolverOption:
        return self.get(solver_id).create_option(
            budget_ms=budget_ms,
            config_overrides=config_overrides,
            prior_score=prior_score,
            required_capabilities=required_capabilities,
            metadata=metadata,
        )

    def resolve_option(
        self,
        option: SolverOption,
    ) -> SolverManifest:
        manifest = self.get(option.solver_id)
        manifest.validate_option(option)
        return manifest

    def unsigned_dict(self) -> dict:
        return {
            "schema_version": SOLVER_CATALOG_SCHEMA_VERSION,
            "solvers": [
                {
                    "solver_id": manifest.solver_id,
                    "manifest_hash": manifest.manifest_hash,
                    "domain": manifest.domain,
                    "solver_version": manifest.solver_version,
                    "image_digest": manifest.image_digest,
                    "admission_tier": manifest.admission_tier,
                }
                for manifest in self.manifests
            ],
        }

    @property
    def catalog_hash(self) -> str:
        return _canonical_hash(self.unsigned_dict())

    def to_dict(self) -> dict:
        return {
            **deepcopy(self.unsigned_dict()),
            "catalog_hash": self.catalog_hash,
        }
