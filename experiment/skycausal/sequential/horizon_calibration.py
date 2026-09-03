"""Collect and analyze paired H=5/10/20/50 versus terminal outcomes."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
import math
from statistics import median
from typing import Any

from experiment.skycausal.candidate_admission import (
    CandidateAdmissionPolicy,
    CandidateStateContext,
    ExternalSolverGate,
)
from experiment.skycausal.counterfactual_evaluation import (
    BranchCertifier,
    CounterfactualRolloutEvaluator,
    RolloutConfig,
    RolloutStatus,
)
from experiment.skycausal.sequential.calibration_dataset import (
    CalibrationDataset,
    CalibrationRecord,
)
from experiment.skycausal.sequential.search_state import (
    semantic_snapshot_hash,
)
from experiment.skycausal.solver_recipe import SolverRecipe
from sky_executor.grid_factory.factory.snapshot import ExogenousTape


@dataclass(frozen=True)
class CalibrationContext:
    context_id: str
    state_category: str
    env_snapshot: Mapping[str, Any]
    tapes: tuple[tuple[str, ExogenousTape], ...]


def _average_ranks(values: Sequence[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: (item[1], item[0]))
    ranks = [0.0] * len(values)
    index = 0
    while index < len(indexed):
        end = index + 1
        while end < len(indexed) and indexed[end][1] == indexed[index][1]:
            end += 1
        rank = (index + 1 + end) / 2.0
        for position in range(index, end):
            ranks[indexed[position][0]] = rank
        index = end
    return ranks


def _pearson(first: Sequence[float], second: Sequence[float]) -> float | None:
    if len(first) != len(second) or len(first) < 2:
        return None
    mean_first = sum(first) / len(first)
    mean_second = sum(second) / len(second)
    centered_first = [value - mean_first for value in first]
    centered_second = [value - mean_second for value in second]
    denominator = math.sqrt(
        sum(value * value for value in centered_first)
        * sum(value * value for value in centered_second)
    )
    if denominator == 0:
        return None
    return sum(
        left * right
        for left, right in zip(centered_first, centered_second)
    ) / denominator


def spearman_rank_correlation(
    first: Sequence[float],
    second: Sequence[float],
) -> float | None:
    return _pearson(_average_ranks(first), _average_ranks(second))


class HorizonCalibrationCollector:
    """Evaluate each admitted recipe once terminal and once per H."""

    def __init__(
        self,
        *,
        env_template,
        catalog,
        policy: CandidateAdmissionPolicy,
        recipes: Sequence[SolverRecipe],
        horizons: Sequence[int] = (5, 10, 20, 50),
        terminal_max_steps: int = 256,
        external_gates: Mapping[str, ExternalSolverGate] | None = None,
    ):
        self.env_template = env_template
        self.catalog = catalog
        self.policy = policy
        self.recipes = tuple(recipes)
        self.horizons = tuple(int(value) for value in horizons)
        self.terminal_max_steps = int(terminal_max_steps)
        self.external_gates = dict(external_gates or {})
        self.certifier = BranchCertifier()

    def collect(
        self,
        contexts: Sequence[CalibrationContext],
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> CalibrationDataset:
        records = []
        for context in contexts:
            records.extend(self._collect_context(context))
        return CalibrationDataset(
            records=tuple(records),
            horizons=self.horizons,
            metadata={
                "context_count": len(contexts),
                "recipe_count": len(self.recipes),
                "terminal_max_steps": self.terminal_max_steps,
                **deepcopy(dict(metadata or {})),
            },
        )

    def _collect_context(
        self,
        context: CalibrationContext,
    ) -> list[CalibrationRecord]:
        branch = self.env_template.clone_from_snapshot(
            context.env_snapshot
        )
        state_context = CandidateStateContext.from_env(branch)
        state_context = CandidateStateContext(
            root_step=state_context.root_step,
            active_dynamic_domains=state_context.active_dynamic_domains,
            external_gates=self.external_gates,
            experiment_mode=state_context.experiment_mode,
        )
        terminal_config = RolloutConfig.terminal(
            max_steps=self.terminal_max_steps
        )
        admitted = []
        for recipe in self.recipes:
            result = self.policy.check(
                recipe,
                state_context=state_context,
                rollout_config=terminal_config,
                catalog=self.catalog,
            )
            if result.admitted:
                admitted.append(recipe)
        certifications = {
            recipe.recipe_id: self.certifier.certify(
                env_template=self.env_template,
                root_snapshot=context.env_snapshot,
                recipe=recipe,
                catalog=self.catalog,
            )
            for recipe in admitted
        }
        certified = [
            recipe
            for recipe in admitted
            if certifications[recipe.recipe_id].certified
        ]
        evaluator = CounterfactualRolloutEvaluator(
            env_template=self.env_template,
            catalog=self.catalog,
        )
        snapshot_hash = semantic_snapshot_hash(context.env_snapshot)
        records = []
        for tape_id, tape in context.tapes:
            terminal_evaluations = evaluator.evaluate(
                root_snapshot=context.env_snapshot,
                exogenous_tape=tape,
                recipes=certified,
                rollout_config=terminal_config,
                certifications=certifications,
            )
            terminal_by_recipe = {
                evaluation.recipe_id: evaluation
                for evaluation in terminal_evaluations
            }
            for evaluation in terminal_evaluations:
                records.append(
                    self._record(
                        context,
                        tape_id,
                        tape,
                        snapshot_hash,
                        evaluation,
                        horizon=None,
                        terminal=evaluation,
                    )
                )
            for horizon in self.horizons:
                evaluations = evaluator.evaluate(
                    root_snapshot=context.env_snapshot,
                    exogenous_tape=tape,
                    recipes=certified,
                    rollout_config=RolloutConfig.truncated(horizon),
                    certifications=certifications,
                )
                for evaluation in evaluations:
                    records.append(
                        self._record(
                            context,
                            tape_id,
                            tape,
                            snapshot_hash,
                            evaluation,
                            horizon=horizon,
                            terminal=terminal_by_recipe[
                                evaluation.recipe_id
                            ],
                        )
                    )
        return records

    @staticmethod
    def _record(
        context: CalibrationContext,
        tape_id: str,
        tape: ExogenousTape,
        snapshot_hash: str,
        evaluation,
        *,
        horizon: int | None,
        terminal,
    ) -> CalibrationRecord:
        terminal_makespan = (
            float(terminal.score)
            if terminal.rollout_status is RolloutStatus.TERMINAL_SUCCESS
            and terminal.score is not None
            else None
        )
        return CalibrationRecord(
            context_id=context.context_id,
            snapshot_hash=snapshot_hash,
            tape_id=tape_id,
            tape_hash=tape.digest,
            state_category=context.state_category,
            recipe_id=evaluation.recipe_id,
            recipe_hash=evaluation.recipe_hash,
            horizon=horizon,
            score=(
                float(evaluation.score)
                if evaluation.score is not None
                else None
            ),
            rollout_status=evaluation.rollout_status.value,
            terminal_makespan=terminal_makespan,
            terminal_status=terminal.rollout_status.value,
            failure_reason=evaluation.failure_reason,
            fallback_used=evaluation.fallback_used,
            solver_runtime_ms=float(evaluation.solver_runtime_ms),
            rollout_runtime_ms=float(evaluation.rollout_runtime_ms),
        )


def calibration_report(dataset: CalibrationDataset) -> dict[str, Any]:
    groups: dict[tuple[str, str], list[CalibrationRecord]] = defaultdict(list)
    for record in dataset.records:
        groups[(record.context_id, record.tape_id)].append(record)

    horizon_rows = []
    recipe_priority = {
        str(recipe_id): index
        for index, recipe_id in enumerate(
            dataset.metadata.get("recipe_ids", ())
        )
    }

    def recipe_order(recipe_id: str) -> tuple[int, str]:
        return (
            recipe_priority.get(recipe_id, len(recipe_priority)),
            recipe_id,
        )

    for horizon in dataset.horizons:
        correlations = []
        winner_matches = []
        recalls = []
        regrets = []
        runtimes = []
        predicted_tie_counts = []
        terminal_tie_counts = []
        eligible_group_count = 0
        for rows in groups.values():
            terminal = {
                row.recipe_id: row
                for row in rows
                if row.horizon is None
                and row.terminal_makespan is not None
            }
            truncated = {
                row.recipe_id: row
                for row in rows
                if row.horizon == horizon
                and row.score is not None
                and row.recipe_id in terminal
            }
            recipe_ids = sorted(set(terminal) & set(truncated))
            if not recipe_ids:
                continue
            eligible_group_count += 1
            predicted = [truncated[item].score for item in recipe_ids]
            actual = [
                terminal[item].terminal_makespan
                for item in recipe_ids
            ]
            correlation = spearman_rank_correlation(predicted, actual)
            if correlation is not None:
                correlations.append(correlation)
            predicted_order = sorted(
                recipe_ids,
                key=lambda item: (
                    truncated[item].score,
                    recipe_order(item),
                ),
            )
            actual_order = sorted(
                recipe_ids,
                key=lambda item: (
                    terminal[item].terminal_makespan,
                    recipe_order(item),
                ),
            )
            predicted_best_score = truncated[predicted_order[0]].score
            terminal_best_score = terminal[
                actual_order[0]
            ].terminal_makespan
            predicted_tie_counts.append(
                sum(
                    truncated[item].score == predicted_best_score
                    for item in recipe_ids
                )
            )
            terminal_tie_counts.append(
                sum(
                    terminal[item].terminal_makespan == terminal_best_score
                    for item in recipe_ids
                )
            )
            winner_matches.append(
                float(predicted_order[0] == actual_order[0])
            )
            recalls.append(
                float(actual_order[0] in predicted_order[:2])
            )
            regrets.append(
                float(
                    terminal[
                        predicted_order[0]
                    ].terminal_makespan
                    - terminal[actual_order[0]].terminal_makespan
                )
            )
            runtimes.extend(
                truncated[item].rollout_runtime_ms
                for item in recipe_ids
            )
        horizon_rows.append(
            {
                "horizon": horizon,
                "eligible_group_count": eligible_group_count,
                "spearman_mean": (
                    sum(correlations) / len(correlations)
                    if correlations
                    else None
                ),
                "spearman_defined_group_count": len(correlations),
                "spearman_coverage": (
                    len(correlations) / eligible_group_count
                    if eligible_group_count
                    else None
                ),
                "coverage_adjusted_spearman": (
                    sum(correlations) / eligible_group_count
                    if eligible_group_count
                    else None
                ),
                "winner_agreement": (
                    sum(winner_matches) / len(winner_matches)
                    if winner_matches
                    else None
                ),
                "recall_at_2": (
                    sum(recalls) / len(recalls) if recalls else None
                ),
                "mean_regret": (
                    sum(regrets) / len(regrets) if regrets else None
                ),
                "median_regret": (
                    float(median(regrets))
                    if regrets
                    else None
                ),
                "predicted_winner_tie_rate": (
                    sum(count > 1 for count in predicted_tie_counts)
                    / len(predicted_tie_counts)
                    if predicted_tie_counts
                    else None
                ),
                "mean_predicted_winner_count": (
                    sum(predicted_tie_counts)
                    / len(predicted_tie_counts)
                    if predicted_tie_counts
                    else None
                ),
                "terminal_winner_tie_rate": (
                    sum(count > 1 for count in terminal_tie_counts)
                    / len(terminal_tie_counts)
                    if terminal_tie_counts
                    else None
                ),
                "mean_rollout_runtime_ms": (
                    sum(runtimes) / len(runtimes)
                    if runtimes
                    else None
                ),
            }
        )
    candidates = [
        row
        for row in horizon_rows
        if row["winner_agreement"] is not None
    ]
    recommended = (
        min(
            candidates,
            key=lambda row: (
                -row["coverage_adjusted_spearman"],
                -row["spearman_coverage"],
                -(
                    row["spearman_mean"]
                    if row["spearman_mean"] is not None
                    else float("-inf")
                ),
                -row["winner_agreement"],
                -row["recall_at_2"],
                row["mean_regret"],
                row["mean_rollout_runtime_ms"],
                row["horizon"],
            ),
        )["horizon"]
        if candidates
        else None
    )

    specialization = {}
    winner_recipe_ids = set()
    for group_key, rows in groups.items():
        terminal_rows = [
            row
            for row in rows
            if row.horizon is None
        ]
        category = terminal_rows[0].state_category
        category_row = specialization.setdefault(
            category,
            {
                "context_tape_count": 0,
                "terminal_winner_counts": defaultdict(int),
                "terminal_winner_tie_count": 0,
                "recipes": defaultdict(
                    lambda: {
                        "evaluation_count": 0,
                        "terminal_success_count": 0,
                        "terminal_makespans": [],
                    }
                ),
            },
        )
        category_row["context_tape_count"] += 1
        successful = [
            row
            for row in terminal_rows
            if row.terminal_makespan is not None
        ]
        for row in terminal_rows:
            recipe_row = category_row["recipes"][row.recipe_id]
            recipe_row["evaluation_count"] += 1
            if row.terminal_makespan is not None:
                recipe_row["terminal_success_count"] += 1
                recipe_row["terminal_makespans"].append(
                    float(row.terminal_makespan)
                )
        if successful:
            best_makespan = min(
                float(row.terminal_makespan)
                for row in successful
            )
            tied = [
                row
                for row in successful
                if float(row.terminal_makespan) == best_makespan
            ]
            winner = min(
                tied,
                key=lambda row: recipe_order(row.recipe_id),
            )
            category_row["terminal_winner_counts"][winner.recipe_id] += 1
            category_row["terminal_winner_tie_count"] += int(
                len(tied) > 1
            )
            winner_recipe_ids.add(winner.recipe_id)

    serialized_specialization = {}
    for category, row in sorted(specialization.items()):
        recipe_rows = {}
        for recipe_id, recipe_row in sorted(row["recipes"].items()):
            makespans = recipe_row.pop("terminal_makespans")
            recipe_rows[recipe_id] = {
                **recipe_row,
                "mean_terminal_makespan": (
                    sum(makespans) / len(makespans)
                    if makespans
                    else None
                ),
                "median_terminal_makespan": (
                    float(median(makespans))
                    if makespans
                    else None
                ),
            }
        serialized_specialization[category] = {
            "context_tape_count": row["context_tape_count"],
            "terminal_winner_counts": dict(
                sorted(row["terminal_winner_counts"].items())
            ),
            "terminal_winner_tie_rate": (
                row["terminal_winner_tie_count"]
                / row["context_tape_count"]
            ),
            "recipes": recipe_rows,
        }

    return {
        "dataset_hash": dataset.digest,
        "terminal_label_hash": dataset.terminal_label_hash,
        "horizons": horizon_rows,
        "recommended_horizon": recommended,
        "selection_rule": (
            "maximize coverage-adjusted within-context Spearman with "
            "undefined correlations scored as zero, then Spearman coverage "
            "and defined-group mean, winner agreement and Recall@2, then "
            "minimize mean regret, runtime and H"
        ),
        "winner_tie_break": (
            "frozen recipe_ids priority, then recipe_id"
        ),
        "terminal_specialization": {
            "distinct_winner_recipe_ids": sorted(winner_recipe_ids),
            "winner_is_state_dependent": len(winner_recipe_ids) > 1,
            "by_state_category": serialized_specialization,
        },
    }
