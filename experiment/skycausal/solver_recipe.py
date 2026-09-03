"""Stable solver-recipe identities and the Phase 3 research allowlist."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
import json
import re
from types import MappingProxyType
from typing import Any


SOLVER_RECIPE_SCHEMA_VERSION = "skycausal.solver-recipe.v1"
RESEARCH_ALLOWLIST_SCHEMA_VERSION = (
    "skycausal.research-candidate-allowlist.v1"
)
_RECIPE_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _freeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType(
            {
                str(key): _freeze_json(item)
                for key, item in sorted(
                    value.items(),
                    key=lambda pair: str(pair[0]),
                )
            }
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item) for item in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        canonical_json(value)
        return value
    raise TypeError(
        "solver recipe config values must be JSON-compatible; "
        f"got {type(value).__name__}"
    )


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _thaw_json(item)
            for key, item in value.items()
        }
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


@dataclass(frozen=True)
class SolverRecipe:
    recipe_id: str
    fjsp_solver_id: str
    assigner_solver_id: str
    mapf_solver_id: str
    fjsp_config: Mapping[str, Any] = field(default_factory=dict)
    assigner_config: Mapping[str, Any] = field(default_factory=dict)
    mapf_config: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        recipe_id = str(self.recipe_id).strip()
        if not _RECIPE_ID_PATTERN.fullmatch(recipe_id):
            raise ValueError(
                "recipe_id must use lowercase letters, digits, '.', '_' "
                "or '-'"
            )
        object.__setattr__(self, "recipe_id", recipe_id)
        for field_name, prefix in (
            ("fjsp_solver_id", "fjsp."),
            ("assigner_solver_id", "assigner."),
            ("mapf_solver_id", "mapf."),
        ):
            solver_id = str(getattr(self, field_name)).strip()
            if not solver_id.startswith(prefix):
                raise ValueError(
                    f"{field_name} must start with {prefix!r}"
                )
            object.__setattr__(self, field_name, solver_id)
        for field_name in (
            "fjsp_config",
            "assigner_config",
            "mapf_config",
        ):
            config = getattr(self, field_name)
            if not isinstance(config, Mapping):
                raise TypeError(f"{field_name} must be a mapping")
            object.__setattr__(
                self,
                field_name,
                _freeze_json(config),
            )

    @property
    def solver_ids(self) -> tuple[str, str, str]:
        return (
            self.fjsp_solver_id,
            self.assigner_solver_id,
            self.mapf_solver_id,
        )

    @property
    def recipe_hash(self) -> str:
        return canonical_hash(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SOLVER_RECIPE_SCHEMA_VERSION,
            "recipe_id": self.recipe_id,
            "fjsp_solver_id": self.fjsp_solver_id,
            "assigner_solver_id": self.assigner_solver_id,
            "mapf_solver_id": self.mapf_solver_id,
            "fjsp_config": _thaw_json(self.fjsp_config),
            "assigner_config": _thaw_json(self.assigner_config),
            "mapf_config": _thaw_json(self.mapf_config),
        }

    def to_json(self) -> str:
        return canonical_json(self.to_dict())

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SolverRecipe":
        if payload.get("schema_version") not in {
            None,
            SOLVER_RECIPE_SCHEMA_VERSION,
        }:
            raise ValueError(
                "unsupported solver recipe schema: "
                f"{payload.get('schema_version')!r}"
            )
        return cls(
            recipe_id=payload["recipe_id"],
            fjsp_solver_id=payload["fjsp_solver_id"],
            assigner_solver_id=payload["assigner_solver_id"],
            mapf_solver_id=payload["mapf_solver_id"],
            fjsp_config=payload.get("fjsp_config") or {},
            assigner_config=payload.get("assigner_config") or {},
            mapf_config=payload.get("mapf_config") or {},
        )

    def __hash__(self) -> int:
        return int(self.recipe_hash[:16], 16)


@dataclass(frozen=True)
class ResearchCandidateAllowlist:
    recipes: tuple[SolverRecipe, ...]
    schema_version: str = RESEARCH_ALLOWLIST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != RESEARCH_ALLOWLIST_SCHEMA_VERSION:
            raise ValueError(
                "unsupported research allowlist schema: "
                f"{self.schema_version!r}"
            )
        recipes = tuple(self.recipes)
        if not 1 <= len(recipes) <= 12:
            raise ValueError(
                "research allowlist must contain between 1 and 12 recipes"
            )
        recipe_ids = [recipe.recipe_id for recipe in recipes]
        if len(recipe_ids) != len(set(recipe_ids)):
            raise ValueError("research allowlist recipe_id values must be unique")
        recipe_hashes = [recipe.recipe_hash for recipe in recipes]
        if len(recipe_hashes) != len(set(recipe_hashes)):
            raise ValueError("research allowlist recipes must be unique")
        object.__setattr__(self, "recipes", recipes)

    @property
    def digest(self) -> str:
        return canonical_hash(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "recipes": [recipe.to_dict() for recipe in self.recipes],
        }

    @classmethod
    def phase3_default(cls) -> "ResearchCandidateAllowlist":
        fjsp = "fjsp.greedy"
        mapf = "mapf.reservation_astar"
        fjsp_config = {"priority_rule": "SPT"}
        mapf_config = {"seed": 42, "max_time": 128}
        recipes = (
            SolverRecipe(
                "recipe.greedy_nearest_resastar",
                fjsp,
                "assigner.nearest",
                mapf,
                fjsp_config,
                {},
                mapf_config,
            ),
            SolverRecipe(
                "recipe.greedy_hungarian_resastar",
                fjsp,
                "assigner.hungarian",
                mapf,
                fjsp_config,
                {},
                mapf_config,
            ),
            SolverRecipe(
                "recipe.greedy_adaptive_resastar",
                fjsp,
                "assigner.adaptive_coupling",
                mapf,
                fjsp_config,
                {},
                mapf_config,
            ),
            SolverRecipe(
                "recipe.greedy_least_congestion_resastar",
                fjsp,
                "assigner.least_congestion",
                mapf,
                fjsp_config,
                {},
                mapf_config,
            ),
            SolverRecipe(
                "recipe.greedy_coupling_hungarian_resastar",
                fjsp,
                "assigner.coupling_hungarian",
                mapf,
                fjsp_config,
                {},
                mapf_config,
            ),
            SolverRecipe(
                "recipe.greedy_sjt_resastar",
                fjsp,
                "assigner.sjt",
                mapf,
                fjsp_config,
                {},
                mapf_config,
            ),
            SolverRecipe(
                "recipe.greedy_urgency_resastar",
                fjsp,
                "assigner.urgency",
                mapf,
                fjsp_config,
                {},
                mapf_config,
            ),
            SolverRecipe(
                "recipe.greedy_nearest_liveness",
                fjsp,
                "assigner.nearest",
                "mapf.liveness_guard",
                fjsp_config,
                {},
                {
                    "random_seed": 42,
                    "random_rate": 0.0,
                    "stall_threshold": 12,
                    "recovery_window": 32,
                },
            ),
        )
        return cls(recipes=recipes)
