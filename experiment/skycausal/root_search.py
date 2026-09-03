"""Depth-1 counterfactual root search over admitted solver recipes."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from typing import Any

from experiment.skycausal.candidate_admission import (
    CandidateAdmissionPolicy,
    CandidateGenerator,
    CandidateStateContext,
)
from experiment.skycausal.counterfactual_evaluation import (
    BranchCertifier,
    CandidateEvaluation,
    CounterfactualRolloutEvaluator,
    RecipeRuntime,
    RolloutConfig,
    RolloutStatus,
    preserve_process_rng,
)
from experiment.skycausal.solver_recipe import (
    SolverRecipe,
    canonical_hash,
)
from sky_executor.grid_factory.factory.snapshot import (
    ExogenousTape,
    normalize_exogenous_tape,
)


ROOT_SEARCH_SCHEMA_VERSION = "skycausal.counterfactual-root-search.v1"


class WinnerApplicability(str, Enum):
    APPLICABLE = "APPLICABLE"
    STALE_ROOT = "STALE_ROOT"


@dataclass(frozen=True)
class WinnerDecision:
    recipe: SolverRecipe
    root_snapshot_hash: str
    score: float
    rollout_status: RolloutStatus

    def instantiate(self, catalog) -> RecipeRuntime:
        return RecipeRuntime(self.recipe, catalog=catalog)

    def check_applicability(self, env) -> WinnerApplicability:
        current_hash = env.snapshot_hash()
        if current_hash == self.root_snapshot_hash:
            return WinnerApplicability.APPLICABLE
        return WinnerApplicability.STALE_ROOT

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe": self.recipe.to_dict(),
            "root_snapshot_hash": self.root_snapshot_hash,
            "score": self.score,
            "rollout_status": self.rollout_status.value,
        }


@dataclass
class RootSearchResult:
    experiment_id: str
    root_snapshot_hash: str
    root_step: int
    exogenous_tape_hash: str
    rollout_config: RolloutConfig
    candidate_recipes: tuple[SolverRecipe, ...]
    admission_results: tuple[dict[str, Any], ...]
    evaluations: tuple[CandidateEvaluation, ...]
    winner: WinnerDecision | None
    root_hash_after_search: str
    diagnostics: dict[str, Any]

    @property
    def root_unchanged(self) -> bool:
        return self.root_snapshot_hash == self.root_hash_after_search

    def evaluation_by_id(self) -> dict[str, CandidateEvaluation]:
        return {
            evaluation.recipe_id: evaluation
            for evaluation in self.evaluations
        }

    def score_table(self) -> list[dict[str, Any]]:
        return [
            {
                "recipe_id": evaluation.recipe_id,
                "certified": evaluation.certification.certified,
                "status": evaluation.rollout_status.value,
                "fallback": evaluation.fallback_used,
                "score": evaluation.score,
                "completed_makespan": evaluation.metrics.get(
                    "completed_makespan"
                ),
                "solver_runtime_ms": evaluation.solver_runtime_ms,
                "rollout_runtime_ms": evaluation.rollout_runtime_ms,
                "failure_reason": evaluation.failure_reason,
            }
            for evaluation in self.evaluations
        ]

    def deterministic_signature(self) -> dict[str, Any]:
        return {
            "root_snapshot_hash": self.root_snapshot_hash,
            "root_step": self.root_step,
            "exogenous_tape_hash": self.exogenous_tape_hash,
            "rollout_config_hash": self.rollout_config.config_hash,
            "candidate_recipes": [
                recipe.to_dict() for recipe in self.candidate_recipes
            ],
            "admission": [
                {
                    "recipe_id": result["recipe_id"],
                    "admitted": result["admitted"],
                    "reasons": result["reasons"],
                }
                for result in self.admission_results
            ],
            "evaluations": [
                evaluation.deterministic_signature()
                for evaluation in self.evaluations
            ],
            "winner": (
                self.winner.recipe.recipe_id
                if self.winner is not None
                else None
            ),
            "root_unchanged": self.root_unchanged,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": ROOT_SEARCH_SCHEMA_VERSION,
            "experiment_id": self.experiment_id,
            "root_snapshot_hash": self.root_snapshot_hash,
            "root_step": self.root_step,
            "exogenous_tape_hash": self.exogenous_tape_hash,
            "rollout_config": self.rollout_config.to_dict(),
            "candidate_recipes": [
                recipe.to_dict() for recipe in self.candidate_recipes
            ],
            "admission_results": deepcopy(list(self.admission_results)),
            "evaluations": [
                evaluation.to_dict()
                for evaluation in self.evaluations
            ],
            "score_table": self.score_table(),
            "winner": (
                self.winner.to_dict()
                if self.winner is not None
                else None
            ),
            "root_hash_after_search": self.root_hash_after_search,
            "root_unchanged": self.root_unchanged,
            "diagnostics": deepcopy(self.diagnostics),
        }

    def to_markdown_table(self) -> str:
        lines = [
            "| Recipe | Certified | Status | Fallback | Score | "
            "Solver Time ms | Rollout Time ms |",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
        for row in self.score_table():
            lines.append(
                "| {recipe_id} | {certified} | {status} | {fallback} | "
                "{score} | {solver_runtime_ms:.3f} | "
                "{rollout_runtime_ms:.3f} |".format(
                    recipe_id=row["recipe_id"],
                    certified="Y" if row["certified"] else "N",
                    status=row["status"],
                    fallback="Y" if row["fallback"] else "N",
                    score=(
                        "DISQUALIFIED"
                        if row["score"] is None
                        else f"{row['score']:.3f}"
                    ),
                    solver_runtime_ms=row["solver_runtime_ms"],
                    rollout_runtime_ms=row["rollout_runtime_ms"],
                )
            )
        lines.append("")
        lines.append(
            "Winner: "
            + (
                self.winner.recipe.recipe_id
                if self.winner is not None
                else "NONE"
            )
        )
        return "\n".join(lines)


def _status_rank(
    status: RolloutStatus,
    *,
    until_terminal: bool,
) -> int:
    if status is RolloutStatus.TERMINAL_SUCCESS:
        return 0
    if not until_terminal and status is RolloutStatus.HORIZON_REACHED:
        return 1
    if status in {
        RolloutStatus.DEADLOCK,
        RolloutStatus.INFEASIBLE,
        RolloutStatus.NO_PATH,
        RolloutStatus.NO_ASSIGNMENT,
        RolloutStatus.TIMEOUT,
        RolloutStatus.MAX_STEPS,
    }:
        return 2
    return 3


def _select_winner(
    evaluations: tuple[CandidateEvaluation, ...],
    recipes_by_id: dict[str, SolverRecipe],
    recipe_rank: dict[str, int],
    *,
    root_snapshot_hash: str,
    rollout_config: RolloutConfig,
) -> WinnerDecision | None:
    eligible = [
        evaluation
        for evaluation in evaluations
        if evaluation.certification.certified
        and evaluation.score is not None
    ]
    if not eligible:
        return None
    selected = min(
        eligible,
        key=lambda evaluation: (
            _status_rank(
                evaluation.rollout_status,
                until_terminal=rollout_config.until_terminal,
            ),
            float(evaluation.score),
            recipe_rank[evaluation.recipe_id],
            evaluation.recipe_id,
        ),
    )
    return WinnerDecision(
        recipe=recipes_by_id[selected.recipe_id],
        root_snapshot_hash=root_snapshot_hash,
        score=float(selected.score),
        rollout_status=selected.rollout_status,
    )


class RootSearch:
    """One root intervention only; no sequence, tree, UCT or MCTS."""

    def __init__(
        self,
        *,
        catalog,
        policy: CandidateAdmissionPolicy | None = None,
        certifier: BranchCertifier | None = None,
        evaluator_factory=CounterfactualRolloutEvaluator,
    ):
        self.catalog = catalog
        self.policy = policy or CandidateAdmissionPolicy()
        self.certifier = certifier or BranchCertifier()
        self.evaluator_factory = evaluator_factory

    def search(
        self,
        env,
        *,
        candidate_generator: CandidateGenerator,
        exogenous_tape: ExogenousTape | dict[str, Any],
        rollout_config: RolloutConfig,
        state_context: CandidateStateContext | None = None,
        experiment_id: str | None = None,
    ) -> RootSearchResult:
        tape = normalize_exogenous_tape(exogenous_tape)
        root_snapshot = env.export_snapshot()
        root_hash = env.snapshot_hash(root_snapshot)
        root_step = int(env.env_timeline)
        context = state_context or CandidateStateContext.from_env(env)
        if context.root_step != root_step:
            raise ValueError(
                "state_context.root_step does not match root environment"
            )

        result: RootSearchResult | None = None
        try:
            with preserve_process_rng():
                recipes = candidate_generator.generate(
                    context,
                    catalog=self.catalog,
                    policy=self.policy,
                    rollout_config=rollout_config,
                )
                certifications = {
                    recipe.recipe_id: self.certifier.certify(
                        env_template=env,
                        root_snapshot=root_snapshot,
                        recipe=recipe,
                        catalog=self.catalog,
                    )
                    for recipe in recipes
                }
                evaluator = self.evaluator_factory(
                    env_template=env,
                    catalog=self.catalog,
                )
                evaluations = tuple(
                    evaluator.evaluate(
                        root_snapshot=root_snapshot,
                        exogenous_tape=tape,
                        recipes=recipes,
                        rollout_config=rollout_config,
                        certifications=certifications,
                    )
                )
                recipes_by_id = {
                    recipe.recipe_id: recipe
                    for recipe in recipes
                }
                recipe_rank = {
                    recipe.recipe_id: index
                    for index, recipe in enumerate(recipes)
                }
                winner = _select_winner(
                    evaluations,
                    recipes_by_id,
                    recipe_rank,
                    root_snapshot_hash=root_hash,
                    rollout_config=rollout_config,
                )
                derived_experiment_id = (
                    experiment_id
                    or "phase3-"
                    + canonical_hash(
                        {
                            "root": root_hash,
                            "tape": tape.digest,
                            "allowlist": (
                                candidate_generator.allowlist.digest
                            ),
                            "rollout": rollout_config.config_hash,
                        }
                    )[:16]
                )
                capability_snapshot = {
                    solver_id: self.catalog.capability(
                        solver_id
                    ).to_dict()
                    for recipe in recipes
                    for solver_id in recipe.solver_ids
                }
                result = RootSearchResult(
                    experiment_id=derived_experiment_id,
                    root_snapshot_hash=root_hash,
                    root_step=root_step,
                    exogenous_tape_hash=tape.digest,
                    rollout_config=rollout_config,
                    candidate_recipes=tuple(recipes),
                    admission_results=tuple(
                        admission.to_dict()
                        for admission in candidate_generator.last_results
                    ),
                    evaluations=evaluations,
                    winner=winner,
                    root_hash_after_search="",
                    diagnostics={
                        "search_depth": 1,
                        "candidate_allowlist_hash": (
                            candidate_generator.allowlist.digest
                        ),
                        "capability_snapshot": capability_snapshot,
                        "certifications": {
                            recipe_id: certification.to_dict()
                            for recipe_id, certification
                            in certifications.items()
                        },
                    },
                )
        finally:
            root_hash_after = env.snapshot_hash()
            if result is not None:
                result.root_hash_after_search = root_hash_after
            if root_hash_after != root_hash:
                raise RuntimeError(
                    "RootSearch mutated the physical root environment: "
                    f"before={root_hash}, after={root_hash_after}"
                )
        assert result is not None
        return result
