"""Canonical KEEP, SWITCH, RESTART and root-only INITIALIZE actions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from experiment.skycausal.solver_recipe import SolverRecipe, canonical_hash


ORCHESTRATION_ACTION_SCHEMA_VERSION = (
    "skycausal.orchestration-action.v1"
)


class TransitionType(str, Enum):
    KEEP = "KEEP"
    SWITCH = "SWITCH"
    RESTART = "RESTART"
    INITIALIZE = "INITIALIZE"


@dataclass(frozen=True)
class OrchestrationAction:
    action_type: TransitionType
    target_recipe: SolverRecipe | None = None

    def __post_init__(self) -> None:
        action_type = TransitionType(self.action_type)
        object.__setattr__(self, "action_type", action_type)
        if action_type is TransitionType.KEEP:
            if self.target_recipe is not None:
                raise ValueError("KEEP must not specify target_recipe")
        elif self.target_recipe is None:
            raise ValueError(
                f"{action_type.value} requires target_recipe"
            )

    @classmethod
    def keep(cls) -> "OrchestrationAction":
        return cls(TransitionType.KEEP)

    @classmethod
    def switch(
        cls,
        recipe: SolverRecipe,
    ) -> "OrchestrationAction":
        return cls(TransitionType.SWITCH, recipe)

    @classmethod
    def restart(
        cls,
        recipe: SolverRecipe,
    ) -> "OrchestrationAction":
        return cls(TransitionType.RESTART, recipe)

    @classmethod
    def initialize(
        cls,
        recipe: SolverRecipe,
    ) -> "OrchestrationAction":
        return cls(TransitionType.INITIALIZE, recipe)

    def canonicalize(
        self,
        active_recipe: SolverRecipe | None,
    ) -> "OrchestrationAction":
        if (
            self.action_type is TransitionType.SWITCH
            and active_recipe is not None
            and self.target_recipe is not None
            and self.target_recipe.recipe_hash == active_recipe.recipe_hash
        ):
            return type(self).keep()
        return self

    @property
    def action_id(self) -> str:
        if self.action_type is TransitionType.KEEP:
            return "KEEP"
        assert self.target_recipe is not None
        return (
            f"{self.action_type.value}:"
            f"{self.target_recipe.recipe_id}:"
            f"{self.target_recipe.recipe_hash[:12]}"
        )

    @property
    def digest(self) -> str:
        return canonical_hash(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": ORCHESTRATION_ACTION_SCHEMA_VERSION,
            "action_type": self.action_type.value,
            "target_recipe": (
                self.target_recipe.to_dict()
                if self.target_recipe is not None
                else None
            ),
            "action_id": self.action_id,
        }
