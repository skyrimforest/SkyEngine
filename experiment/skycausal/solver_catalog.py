"""Discovery and validation for an open, versioned solver catalog."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any

from experiment.skycausal.portfolio_sampling import SolverOption
from experiment.skycausal.runtime_solver_catalog import (
    RuntimeSolverEntry,
    manifest_capability,
    runtime_solver_entries,
)
from experiment.skycausal.solver_manifest import SolverManifest
from sky_executor.grid_factory.factory.Component.solver_protocol import (
    LegacySolverAdapter,
    SolverCapability,
)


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
    """Immutable lookup over manifests and existing runtime factories."""

    def __init__(
        self,
        manifests: Iterable[SolverManifest] = (),
        *,
        runtime_entries: Iterable[RuntimeSolverEntry] = (),
    ):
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
        runtime_by_id: dict[str, RuntimeSolverEntry] = {}
        for entry in runtime_entries:
            if not isinstance(entry, RuntimeSolverEntry):
                raise TypeError(
                    "runtime catalog accepts RuntimeSolverEntry values only"
                )
            if entry.solver_id in by_id or entry.solver_id in runtime_by_id:
                raise ValueError(
                    "duplicate solver_id in catalog: "
                    f"{entry.solver_id}"
                )
            runtime_by_id[entry.solver_id] = entry
        if not by_id and not runtime_by_id:
            raise ValueError(
                "solver catalog requires at least one solver"
            )
        self._by_id = dict(sorted(by_id.items()))
        self._runtime_by_id = dict(sorted(runtime_by_id.items()))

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

    @classmethod
    def from_runtime_factories(cls) -> "SolverCatalog":
        """Use the existing JobSolver, Assigner and RouteSolver registries."""

        return cls(runtime_entries=runtime_solver_entries())

    @classmethod
    def load_complete(
        cls,
        directory: str | Path,
        *,
        domain: str | None = None,
    ) -> "SolverCatalog":
        manifest_catalog = cls.load_directory(directory, domain=domain)
        return cls(
            manifest_catalog.manifests,
            runtime_entries=runtime_solver_entries(),
        )

    @property
    def solver_ids(self) -> tuple[str, ...]:
        return tuple(sorted((*self._by_id, *self._runtime_by_id)))

    @property
    def manifests(self) -> tuple[SolverManifest, ...]:
        return tuple(self._by_id.values())

    @property
    def runtime_entries(self) -> tuple[RuntimeSolverEntry, ...]:
        return tuple(self._runtime_by_id.values())

    def get(self, solver_id: str) -> SolverManifest | RuntimeSolverEntry:
        normalized = str(solver_id)
        if normalized in self._by_id:
            return self._by_id[normalized]
        if normalized in self._runtime_by_id:
            return self._runtime_by_id[normalized]
        raise KeyError(f"unknown solver_id: {solver_id!r}")

    def list_all(
        self,
    ) -> tuple[SolverManifest | RuntimeSolverEntry, ...]:
        return tuple(self.get(solver_id) for solver_id in self.solver_ids)

    def list_by_domain(
        self,
        domain: str,
    ) -> tuple[SolverManifest | RuntimeSolverEntry, ...]:
        normalized = str(getattr(domain, "value", domain)).lower()
        return tuple(
            entry
            for entry in self.list_all()
            if str(entry.domain).lower() == normalized
        )

    def capability(self, solver_id: str) -> SolverCapability:
        entry = self.get(solver_id)
        if isinstance(entry, RuntimeSolverEntry):
            return entry.capability()
        return manifest_capability(entry)

    def available(
        self,
        *,
        domain: str | None = None,
        require: Mapping[str, Any] | None = None,
        include_runtime_unavailable: bool = False,
    ) -> tuple[SolverManifest | RuntimeSolverEntry, ...]:
        candidates = (
            self.list_all()
            if domain is None
            else self.list_by_domain(domain)
        )
        requirements = dict(require or {})
        return tuple(
            entry
            for entry in candidates
            if self.capability(entry.solver_id).supports(requirements)
            and (
                include_runtime_unavailable
                or not isinstance(entry, RuntimeSolverEntry)
                or entry.runtime_available
            )
        )

    def create_solver(
        self,
        solver_id: str,
        **kwargs: Any,
    ) -> LegacySolverAdapter:
        entry = self.get(solver_id)
        if not isinstance(entry, RuntimeSolverEntry):
            raise ValueError(
                f"{solver_id!r} is an external manifest, not a local "
                "runtime factory entry"
            )
        return entry.create(**kwargs)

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
        manifest = self.get(solver_id)
        if not isinstance(manifest, SolverManifest):
            raise ValueError(
                f"{solver_id!r} is not an external solver manifest"
            )
        return manifest.create_option(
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
        if not isinstance(manifest, SolverManifest):
            raise ValueError(
                f"{option.solver_id!r} is not an external solver manifest"
            )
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
            ]
            + [
                {
                    "solver_id": entry.solver_id,
                    "domain": entry.domain,
                    "factory_name": entry.factory_name,
                    "implementation": (
                        f"{entry.solver_class.__module__}."
                        f"{entry.solver_class.__qualname__}"
                    ),
                    "capability": entry.capability().to_dict(),
                }
                for entry in self.runtime_entries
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
