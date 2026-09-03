"""Frozen component levels and analysis-only factorial recipes."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any

from experiment.skycausal.solver_recipe import (
    ResearchCandidateAllowlist,
    SolverRecipe,
    canonical_hash,
)


FACTORIAL_RECIPE_SCHEMA_VERSION = "skycausal.factorial-recipe.v1"
FJSP_LEVELS = ("greedy",)
ASSIGNER_LEVELS = ("nearest", "hungarian", "urgency")
MAPF_LEVELS = ("reservation_astar", "liveness_guard")

_FROZEN_RECIPE_IDS = {
    ("greedy", "nearest", "reservation_astar"):
        "recipe.greedy_nearest_resastar",
    ("greedy", "nearest", "liveness_guard"):
        "recipe.greedy_nearest_liveness",
    ("greedy", "hungarian", "reservation_astar"):
        "recipe.greedy_hungarian_resastar",
    ("greedy", "urgency", "reservation_astar"):
        "recipe.greedy_urgency_resastar",
}
_ANALYSIS_RECIPE_IDS = {
    ("greedy", "hungarian", "liveness_guard"):
        "recipe.analysis.greedy_hungarian_liveness",
    ("greedy", "urgency", "liveness_guard"):
        "recipe.analysis.greedy_urgency_liveness",
}


@dataclass(frozen=True)
class FactorialConfiguration:
    """One explicit component intervention cell."""

    fjsp_level: str
    assigner_level: str
    mapf_level: str
    recipe: SolverRecipe
    analysis_only: bool
    schema_version: str = FACTORIAL_RECIPE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != FACTORIAL_RECIPE_SCHEMA_VERSION:
            raise ValueError("unsupported factorial recipe schema")
        if self.fjsp_level not in FJSP_LEVELS:
            raise ValueError(f"unknown FJSP level: {self.fjsp_level}")
        if self.assigner_level not in ASSIGNER_LEVELS:
            raise ValueError(
                f"unknown Assigner level: {self.assigner_level}"
            )
        if self.mapf_level not in MAPF_LEVELS:
            raise ValueError(f"unknown MAPF level: {self.mapf_level}")
        expected = (
            f"fjsp.{self.fjsp_level}",
            f"assigner.{self.assigner_level}",
            f"mapf.{self.mapf_level}",
        )
        if self.recipe.solver_ids != expected:
            raise ValueError(
                "factor levels do not match recipe solver identities"
            )

    @property
    def cell_id(self) -> str:
        return (
            f"fjsp={self.fjsp_level}|"
            f"assigner={self.assigner_level}|"
            f"mapf={self.mapf_level}"
        )

    @property
    def digest(self) -> str:
        return canonical_hash(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "cell_id": self.cell_id,
            "fjsp_level": self.fjsp_level,
            "assigner_level": self.assigner_level,
            "mapf_level": self.mapf_level,
            "recipe": self.recipe.to_dict(),
            "analysis_only": self.analysis_only,
        }


def _recipe_templates() -> dict[str, SolverRecipe]:
    return {
        recipe.recipe_id: recipe
        for recipe in ResearchCandidateAllowlist.phase3_default().recipes
    }


def _analysis_recipe(
    fjsp_level: str,
    assigner_level: str,
    mapf_level: str,
    *,
    templates: dict[str, SolverRecipe],
) -> tuple[SolverRecipe, bool]:
    key = (fjsp_level, assigner_level, mapf_level)
    frozen_id = _FROZEN_RECIPE_IDS.get(key)
    if frozen_id is not None:
        return templates[frozen_id], False

    recipe_id = _ANALYSIS_RECIPE_IDS.get(key)
    if recipe_id is None:
        raise ValueError(f"factorial cell is not preregistered: {key!r}")
    fjsp_template = templates["recipe.greedy_nearest_resastar"]
    mapf_template = templates[
        "recipe.greedy_nearest_liveness"
        if mapf_level == "liveness_guard"
        else "recipe.greedy_nearest_resastar"
    ]
    return (
        SolverRecipe(
            recipe_id=recipe_id,
            fjsp_solver_id=f"fjsp.{fjsp_level}",
            assigner_solver_id=f"assigner.{assigner_level}",
            mapf_solver_id=f"mapf.{mapf_level}",
            fjsp_config=fjsp_template.fjsp_config,
            assigner_config={},
            mapf_config=mapf_template.mapf_config,
        ),
        True,
    )


def analysis_factorial_configurations(
) -> tuple[FactorialConfiguration, ...]:
    """Return the preregistered Greedy x 3 Assigner x 2 MAPF design."""

    templates = _recipe_templates()
    configurations = []
    for fjsp_level, assigner_level, mapf_level in product(
        FJSP_LEVELS,
        ASSIGNER_LEVELS,
        MAPF_LEVELS,
    ):
        recipe, analysis_only = _analysis_recipe(
            fjsp_level,
            assigner_level,
            mapf_level,
            templates=templates,
        )
        configurations.append(
            FactorialConfiguration(
                fjsp_level=fjsp_level,
                assigner_level=assigner_level,
                mapf_level=mapf_level,
                recipe=recipe,
                analysis_only=analysis_only,
            )
        )
    return tuple(configurations)
