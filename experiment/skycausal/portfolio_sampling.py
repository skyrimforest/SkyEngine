"""Open, deadline-budgeted sampling for FJSP-MAPF solver options.

This module deliberately implements a shallow root search over solver options,
not a future physical-state tree. Progressive widening keeps the candidate
set open while UCT allocates repeated probe budgets to promising options.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Protocol


SOLVER_OPTION_SCHEMA_VERSION = "skycausal.solver-option.v1"
JOINT_OPTION_SCHEMA_VERSION = "skycausal.joint-solver-option.v1"
PORTFOLIO_SAMPLING_SCHEMA_VERSION = "skycausal.portfolio-sampling.v1"

_ATOMIC_DOMAINS = {"fjsp", "mapf"}
_PROBE_STATUSES = {
    "completed",
    "solver_failure",
    "hard_deadline",
    "cancelled",
    "infrastructure_failure",
}


def _nonempty(value: Any, name: str) -> str:
    normalized = str(value).strip()
    if not normalized:
        raise ValueError(f"{name} must not be empty")
    return normalized


def _finite(value: Any, name: str) -> float:
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(normalized):
        raise ValueError(f"{name} must be finite")
    return normalized


def _json_value(value: Any, name: str) -> Any:
    try:
        return json.loads(
            json.dumps(
                value,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            )
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must contain finite JSON data"
        ) from exc


def _json_mapping(value: Any, name: str) -> dict:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return _json_value(dict(value), name)


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(
        value,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class SolverOption:
    """One versioned, executable configuration of an atomic solver."""

    option_id: str
    solver_id: str
    solver_version: str
    domain: str
    config: Mapping[str, Any]
    budget_ms: int
    prior_score: float = 0.0
    required_capabilities: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "option_id",
            _nonempty(self.option_id, "option_id"),
        )
        object.__setattr__(
            self,
            "solver_id",
            _nonempty(self.solver_id, "solver_id"),
        )
        object.__setattr__(
            self,
            "solver_version",
            _nonempty(self.solver_version, "solver_version"),
        )
        domain = str(self.domain).strip().lower()
        if domain not in _ATOMIC_DOMAINS:
            allowed = ", ".join(sorted(_ATOMIC_DOMAINS))
            raise ValueError(f"domain must be one of: {allowed}")
        object.__setattr__(self, "domain", domain)
        object.__setattr__(
            self,
            "config",
            _json_mapping(self.config, "config"),
        )
        budget_ms = int(self.budget_ms)
        if budget_ms <= 0:
            raise ValueError("budget_ms must be positive")
        object.__setattr__(self, "budget_ms", budget_ms)
        object.__setattr__(
            self,
            "prior_score",
            _finite(self.prior_score, "prior_score"),
        )
        capabilities = tuple(
            sorted(
                {
                    _nonempty(item, "required capability")
                    for item in self.required_capabilities
                }
            )
        )
        object.__setattr__(
            self,
            "required_capabilities",
            capabilities,
        )
        object.__setattr__(
            self,
            "metadata",
            _json_mapping(self.metadata, "metadata"),
        )

    def unsigned_dict(self) -> dict:
        return {
            "schema_version": SOLVER_OPTION_SCHEMA_VERSION,
            "option_id": self.option_id,
            "solver_id": self.solver_id,
            "solver_version": self.solver_version,
            "domain": self.domain,
            "config": deepcopy(dict(self.config)),
            "budget_ms": self.budget_ms,
            "prior_score": self.prior_score,
            "required_capabilities": list(
                self.required_capabilities
            ),
            "metadata": deepcopy(dict(self.metadata)),
        }

    @property
    def option_hash(self) -> str:
        return _canonical_hash(self.unsigned_dict())

    def to_dict(self) -> dict:
        return {
            **self.unsigned_dict(),
            "option_hash": self.option_hash,
        }


@dataclass(frozen=True)
class JointSolverOption:
    """A lazily generated FJSP-MAPF option pair."""

    option_id: str
    fjsp_option: SolverOption
    mapf_option: SolverOption
    prior_score: float
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "option_id",
            _nonempty(self.option_id, "option_id"),
        )
        if self.fjsp_option.domain != "fjsp":
            raise ValueError("fjsp_option must have fjsp domain")
        if self.mapf_option.domain != "mapf":
            raise ValueError("mapf_option must have mapf domain")
        object.__setattr__(
            self,
            "prior_score",
            _finite(self.prior_score, "prior_score"),
        )
        object.__setattr__(
            self,
            "metadata",
            _json_mapping(self.metadata, "metadata"),
        )

    @property
    def domain(self) -> str:
        return "joint"

    @property
    def budget_ms(self) -> int:
        return (
            self.fjsp_option.budget_ms
            + self.mapf_option.budget_ms
        )

    def unsigned_dict(self) -> dict:
        return {
            "schema_version": JOINT_OPTION_SCHEMA_VERSION,
            "option_id": self.option_id,
            "domain": self.domain,
            "fjsp_option": self.fjsp_option.to_dict(),
            "mapf_option": self.mapf_option.to_dict(),
            "budget_ms": self.budget_ms,
            "prior_score": self.prior_score,
            "metadata": deepcopy(dict(self.metadata)),
        }

    @property
    def option_hash(self) -> str:
        return _canonical_hash(self.unsigned_dict())

    def to_dict(self) -> dict:
        return {
            **self.unsigned_dict(),
            "option_hash": self.option_hash,
        }


class PortfolioCandidate(Protocol):
    option_id: str
    prior_score: float
    budget_ms: int

    def to_dict(self) -> dict:
        """Return a serializable, provenance-bearing candidate."""


CompatibilityPredicate = Callable[[SolverOption, SolverOption], bool]
PairBonus = Callable[[SolverOption, SolverOption], float]


@dataclass(frozen=True)
class FactorizedCompositionResult:
    options: tuple[JointSolverOption, ...]
    fjsp_input_count: int
    mapf_input_count: int
    fjsp_beam_count: int
    mapf_beam_count: int
    evaluated_pair_count: int
    rejected_pair_count: int

    def to_dict(self) -> dict:
        return {
            "options": [option.to_dict() for option in self.options],
            "fjsp_input_count": self.fjsp_input_count,
            "mapf_input_count": self.mapf_input_count,
            "fjsp_beam_count": self.fjsp_beam_count,
            "mapf_beam_count": self.mapf_beam_count,
            "evaluated_pair_count": self.evaluated_pair_count,
            "rejected_pair_count": self.rejected_pair_count,
        }


class FactorizedTopKComposer:
    """Compose only bounded FJSP and MAPF beams, never the full catalog."""

    def __init__(
        self,
        *,
        fjsp_beam_width: int,
        mapf_beam_width: int,
        joint_limit: int,
        compatibility: CompatibilityPredicate | None = None,
        pair_bonus: PairBonus | None = None,
    ):
        for value, name in (
            (fjsp_beam_width, "fjsp_beam_width"),
            (mapf_beam_width, "mapf_beam_width"),
            (joint_limit, "joint_limit"),
        ):
            if int(value) <= 0:
                raise ValueError(f"{name} must be positive")
        self.fjsp_beam_width = int(fjsp_beam_width)
        self.mapf_beam_width = int(mapf_beam_width)
        self.joint_limit = int(joint_limit)
        self.compatibility = compatibility or (
            lambda _fjsp, _mapf: True
        )
        self.pair_bonus = pair_bonus or (
            lambda _fjsp, _mapf: 0.0
        )

    @staticmethod
    def _ordered(
        options: Sequence[SolverOption],
        domain: str,
    ) -> tuple[SolverOption, ...]:
        normalized = tuple(options)
        ids = [option.option_id for option in normalized]
        if len(ids) != len(set(ids)):
            raise ValueError(
                f"{domain} options contain duplicate option_id values"
            )
        for option in normalized:
            if option.domain != domain:
                raise ValueError(
                    f"{domain} beam contains {option.domain} option"
                )
        return tuple(
            sorted(
                normalized,
                key=lambda item: (
                    -item.prior_score,
                    item.option_id,
                ),
            )
        )

    @staticmethod
    def _joint_id(
        fjsp: SolverOption,
        mapf: SolverOption,
    ) -> str:
        digest = _canonical_hash(
            {
                "fjsp_option_hash": fjsp.option_hash,
                "mapf_option_hash": mapf.option_hash,
            }
        )
        return f"joint:{digest[:20]}"

    def compose(
        self,
        fjsp_options: Sequence[SolverOption],
        mapf_options: Sequence[SolverOption],
    ) -> FactorizedCompositionResult:
        fjsp_ordered = self._ordered(fjsp_options, "fjsp")
        mapf_ordered = self._ordered(mapf_options, "mapf")
        fjsp_beam = fjsp_ordered[: self.fjsp_beam_width]
        mapf_beam = mapf_ordered[: self.mapf_beam_width]
        candidates = []
        evaluated = 0
        rejected = 0
        for fjsp in fjsp_beam:
            for mapf in mapf_beam:
                evaluated += 1
                if not bool(self.compatibility(fjsp, mapf)):
                    rejected += 1
                    continue
                bonus = _finite(
                    self.pair_bonus(fjsp, mapf),
                    "pair bonus",
                )
                candidates.append(
                    JointSolverOption(
                        option_id=self._joint_id(fjsp, mapf),
                        fjsp_option=fjsp,
                        mapf_option=mapf,
                        prior_score=(
                            fjsp.prior_score
                            + mapf.prior_score
                            + bonus
                        ),
                        metadata={
                            "composition": "factorized_top_k",
                            "pair_bonus": bonus,
                        },
                    )
                )
        selected = tuple(
            sorted(
                candidates,
                key=lambda item: (
                    -item.prior_score,
                    item.option_id,
                ),
            )[: self.joint_limit]
        )
        return FactorizedCompositionResult(
            options=selected,
            fjsp_input_count=len(fjsp_ordered),
            mapf_input_count=len(mapf_ordered),
            fjsp_beam_count=len(fjsp_beam),
            mapf_beam_count=len(mapf_beam),
            evaluated_pair_count=evaluated,
            rejected_pair_count=rejected,
        )


@dataclass(frozen=True)
class OptionProbeResult:
    """One audited gray-box probe outcome."""

    status: str
    feasible: bool
    elapsed_ms: float
    objective_value: float | None = None
    lower_bound: float | None = None
    optimality_gap: float | None = None
    improvement_rate: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        status = str(self.status)
        if status not in _PROBE_STATUSES:
            allowed = ", ".join(sorted(_PROBE_STATUSES))
            raise ValueError(
                f"probe status must be one of: {allowed}"
            )
        object.__setattr__(self, "status", status)
        elapsed_ms = _finite(self.elapsed_ms, "elapsed_ms")
        if elapsed_ms < 0:
            raise ValueError("elapsed_ms must not be negative")
        object.__setattr__(self, "elapsed_ms", elapsed_ms)
        if self.feasible:
            if self.objective_value is None:
                raise ValueError(
                    "feasible probe requires objective_value"
                )
            object.__setattr__(
                self,
                "objective_value",
                _finite(
                    self.objective_value,
                    "objective_value",
                ),
            )
        elif self.objective_value is not None:
            raise ValueError(
                "infeasible probe must not expose objective_value"
            )
        for name in (
            "lower_bound",
            "optimality_gap",
            "improvement_rate",
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(
                    self,
                    name,
                    _finite(value, name),
                )
        if (
            self.optimality_gap is not None
            and self.optimality_gap < 0
        ):
            raise ValueError(
                "optimality_gap must not be negative"
            )
        if status == "infrastructure_failure" and self.feasible:
            raise ValueError(
                "infrastructure failure cannot be feasible"
            )
        object.__setattr__(
            self,
            "metadata",
            _json_mapping(self.metadata, "metadata"),
        )

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "feasible": bool(self.feasible),
            "elapsed_ms": self.elapsed_ms,
            "objective_value": self.objective_value,
            "lower_bound": self.lower_bound,
            "optimality_gap": self.optimality_gap,
            "improvement_rate": self.improvement_rate,
            "metadata": deepcopy(dict(self.metadata)),
        }


class OptionProbeEvaluator(Protocol):
    def __call__(
        self,
        candidate: PortfolioCandidate,
        probe_budget_ms: int,
        planning_seed: int,
        probe_index: int,
    ) -> OptionProbeResult:
        """Run one bounded probe without activating physical output."""


@dataclass(frozen=True)
class PortfolioSamplingBudget:
    total_wall_time_ms: int
    probe_budget_schedule_ms: tuple[int, ...]
    commit_reserve_ms: int = 0
    max_probes: int | None = None

    def __post_init__(self) -> None:
        total = int(self.total_wall_time_ms)
        reserve = int(self.commit_reserve_ms)
        if total <= 0:
            raise ValueError("total_wall_time_ms must be positive")
        if reserve < 0 or reserve >= total:
            raise ValueError(
                "commit_reserve_ms must leave probe time"
            )
        schedule = tuple(
            int(value) for value in self.probe_budget_schedule_ms
        )
        if not schedule or any(value <= 0 for value in schedule):
            raise ValueError(
                "probe budget schedule must contain positive values"
            )
        if any(
            current > following
            for current, following in zip(
                schedule,
                schedule[1:],
            )
        ):
            raise ValueError(
                "probe budget schedule must be nondecreasing"
            )
        if schedule[0] > total - reserve:
            raise ValueError(
                "first probe budget exceeds available probe time"
            )
        if self.max_probes is not None and int(self.max_probes) <= 0:
            raise ValueError("max_probes must be positive when set")
        object.__setattr__(self, "total_wall_time_ms", total)
        object.__setattr__(self, "commit_reserve_ms", reserve)
        object.__setattr__(
            self,
            "probe_budget_schedule_ms",
            schedule,
        )
        if self.max_probes is not None:
            object.__setattr__(
                self,
                "max_probes",
                int(self.max_probes),
            )

    @property
    def search_budget_ms(self) -> int:
        return self.total_wall_time_ms - self.commit_reserve_ms

    def next_probe_budget_ms(self, visits: int) -> int:
        if visits < 0:
            raise ValueError("visits must not be negative")
        return self.probe_budget_schedule_ms[
            min(visits, len(self.probe_budget_schedule_ms) - 1)
        ]

    def to_dict(self) -> dict:
        return {
            "total_wall_time_ms": self.total_wall_time_ms,
            "probe_budget_schedule_ms": list(
                self.probe_budget_schedule_ms
            ),
            "commit_reserve_ms": self.commit_reserve_ms,
            "max_probes": self.max_probes,
            "search_budget_ms": self.search_budget_ms,
        }


@dataclass
class _CandidateStatistics:
    candidate: PortfolioCandidate
    visits: int = 0
    total_cost: float = 0.0
    feasible_count: int = 0
    failure_count: int = 0
    best_cost: float | None = None
    samples: list[dict] = field(default_factory=list)

    @property
    def mean_cost(self) -> float | None:
        if self.visits <= 0:
            return None
        return self.total_cost / self.visits

    def backup(self, cost: float, result: OptionProbeResult) -> None:
        self.visits += 1
        self.total_cost += float(cost)
        if result.feasible:
            self.feasible_count += 1
            if self.best_cost is None or cost < self.best_cost:
                self.best_cost = float(cost)
        else:
            self.failure_count += 1


@dataclass(frozen=True)
class PortfolioSamplingDecision:
    selected_option: PortfolioCandidate
    status: str
    reason: str
    used_probe_budget_ms: int
    evaluations: tuple[Mapping[str, Any], ...]
    attempts: tuple[Mapping[str, Any], ...]
    sampler_config: Mapping[str, Any]

    def to_dict(self) -> dict:
        return {
            "schema_version": PORTFOLIO_SAMPLING_SCHEMA_VERSION,
            "selected_option": self.selected_option.to_dict(),
            "status": self.status,
            "reason": self.reason,
            "used_probe_budget_ms": self.used_probe_budget_ms,
            "evaluations": [
                deepcopy(dict(item)) for item in self.evaluations
            ],
            "attempts": [
                deepcopy(dict(item)) for item in self.attempts
            ],
            "sampler_config": deepcopy(dict(self.sampler_config)),
        }


class ProgressiveWideningPortfolioMCTS:
    """Root UCT over a dynamic option set with gray-box probes."""

    sampler_type = "progressive_widening_portfolio_mcts"

    def __init__(
        self,
        evaluator: OptionProbeEvaluator,
        *,
        fallback_option_id: str,
        failure_cost: float,
        planning_seed_base: int = 0,
        exploration_constant: float = math.sqrt(2.0),
        progressive_widening_constant: float = 1.0,
        progressive_widening_exponent: float = 0.5,
        initial_candidate_count: int = 2,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ):
        self.evaluator = evaluator
        self.fallback_option_id = _nonempty(
            fallback_option_id,
            "fallback_option_id",
        )
        self.failure_cost = _finite(failure_cost, "failure_cost")
        if exploration_constant < 0:
            raise ValueError(
                "exploration_constant must not be negative"
            )
        if progressive_widening_constant <= 0:
            raise ValueError(
                "progressive_widening_constant must be positive"
            )
        if not 0 < progressive_widening_exponent <= 1:
            raise ValueError(
                "progressive_widening_exponent must be in (0, 1]"
            )
        if int(initial_candidate_count) <= 0:
            raise ValueError(
                "initial_candidate_count must be positive"
            )
        self.planning_seed_base = int(planning_seed_base)
        self.exploration_constant = float(exploration_constant)
        self.progressive_widening_constant = float(
            progressive_widening_constant
        )
        self.progressive_widening_exponent = float(
            progressive_widening_exponent
        )
        self.initial_candidate_count = int(
            initial_candidate_count
        )
        self._clock_ns = clock_ns

    def to_config(self) -> dict:
        return {
            "type": self.sampler_type,
            "fallback_option_id": self.fallback_option_id,
            "failure_cost": self.failure_cost,
            "planning_seed_base": self.planning_seed_base,
            "exploration_constant": self.exploration_constant,
            "progressive_widening_constant": (
                self.progressive_widening_constant
            ),
            "progressive_widening_exponent": (
                self.progressive_widening_exponent
            ),
            "initial_candidate_count": (
                self.initial_candidate_count
            ),
            "search_depth": 1,
            "backup": "solver_failure_as_capped_cost",
            "planning_seed_policy": "paired_by_candidate_visit",
        }

    def _allowed_candidate_count(
        self,
        total_visits: int,
        candidate_count: int,
    ) -> int:
        widened = math.ceil(
            self.progressive_widening_constant
            * max(1, total_visits)
            ** self.progressive_widening_exponent
        )
        return min(
            candidate_count,
            max(self.initial_candidate_count, widened),
        )

    def _uct_score(
        self,
        state: _CandidateStatistics,
        active: Sequence[_CandidateStatistics],
        total_visits: int,
    ) -> float:
        if state.visits <= 0:
            return math.inf
        means = [
            float(item.mean_cost)
            for item in active
            if item.visits > 0
        ]
        minimum = min(means)
        maximum = max(means)
        if math.isclose(minimum, maximum):
            exploitation = 0.5
        else:
            exploitation = (
                maximum - float(state.mean_cost)
            ) / (maximum - minimum)
        exploration = self.exploration_constant * math.sqrt(
            math.log(max(2, total_visits + 1)) / state.visits
        )
        return exploitation + exploration

    @staticmethod
    def _evaluations(
        ordered: Sequence[PortfolioCandidate],
        states: Mapping[str, _CandidateStatistics],
        *,
        selected_option_id: str,
    ) -> tuple[dict, ...]:
        evaluations = []
        for candidate in ordered:
            state = states[candidate.option_id]
            evaluations.append(
                {
                    "option_id": candidate.option_id,
                    "selected": (
                        candidate.option_id == selected_option_id
                    ),
                    "prior_score": candidate.prior_score,
                    "visits": state.visits,
                    "mean_cost": state.mean_cost,
                    "best_cost": state.best_cost,
                    "feasible_count": state.feasible_count,
                    "failure_count": state.failure_count,
                    "samples": deepcopy(state.samples),
                }
            )
        return tuple(evaluations)

    def _decision(
        self,
        selected: PortfolioCandidate,
        ordered: Sequence[PortfolioCandidate],
        states: Mapping[str, _CandidateStatistics],
        attempts: Sequence[dict],
        *,
        status: str,
        reason: str,
        used_probe_budget_ms: int,
        budget: PortfolioSamplingBudget,
    ) -> PortfolioSamplingDecision:
        return PortfolioSamplingDecision(
            selected_option=selected,
            status=status,
            reason=reason,
            used_probe_budget_ms=used_probe_budget_ms,
            evaluations=self._evaluations(
                ordered,
                states,
                selected_option_id=selected.option_id,
            ),
            attempts=tuple(deepcopy(attempts)),
            sampler_config={
                **self.to_config(),
                "budget": budget.to_dict(),
                "candidate_count": len(ordered),
            },
        )

    def sample(
        self,
        candidates: Sequence[PortfolioCandidate],
        budget: PortfolioSamplingBudget,
    ) -> PortfolioSamplingDecision:
        ordered = tuple(
            sorted(
                candidates,
                key=lambda candidate: (
                    -_finite(
                        candidate.prior_score,
                        "candidate prior_score",
                    ),
                    _nonempty(
                        candidate.option_id,
                        "candidate option_id",
                    ),
                ),
            )
        )
        if not ordered:
            raise ValueError(
                "portfolio sampling requires at least one candidate"
            )
        option_ids = [candidate.option_id for candidate in ordered]
        if len(option_ids) != len(set(option_ids)):
            raise ValueError(
                "portfolio candidates contain duplicate option_id values"
            )
        for candidate in ordered:
            if int(candidate.budget_ms) <= 0:
                raise ValueError(
                    f"candidate {candidate.option_id!r} budget must "
                    "be positive"
                )
        try:
            fallback = next(
                candidate
                for candidate in ordered
                if candidate.option_id == self.fallback_option_id
            )
        except StopIteration as exc:
            raise ValueError(
                "fallback_option_id must reference one candidate"
            ) from exc

        states = {
            candidate.option_id: _CandidateStatistics(candidate)
            for candidate in ordered
        }
        attempts: list[dict] = []
        used_budget_ms = 0
        total_visits = 0
        probe_index = 0
        search_status = "not_started"
        search_started_at_ns = self._clock_ns()
        search_deadline_ns = (
            search_started_at_ns
            + budget.search_budget_ms * 1_000_000
        )

        while (
            budget.max_probes is None
            or probe_index < budget.max_probes
        ):
            remaining_ms = budget.search_budget_ms - used_budget_ms
            allowed_count = self._allowed_candidate_count(
                total_visits,
                len(ordered),
            )
            active = [
                states[candidate.option_id]
                for candidate in ordered[:allowed_count]
            ]
            admissible = [
                state
                for state in active
                if budget.next_probe_budget_ms(state.visits)
                <= remaining_ms
                and budget.next_probe_budget_ms(state.visits)
                <= int(state.candidate.budget_ms)
            ]
            if not admissible:
                search_status = "probe_budget_exhausted"
                break

            unvisited = [
                state
                for state in admissible
                if state.visits == 0
            ]
            if unvisited:
                selected_state = unvisited[0]
            else:
                selected_state = max(
                    admissible,
                    key=lambda state: (
                        self._uct_score(
                            state,
                            active,
                            total_visits,
                        ),
                        state.candidate.prior_score,
                        state.candidate.option_id,
                    ),
                )
            probe_budget_ms = budget.next_probe_budget_ms(
                selected_state.visits
            )
            probe_started_at_ns = self._clock_ns()
            if (
                probe_started_at_ns
                + probe_budget_ms * 1_000_000
                > search_deadline_ns
            ):
                search_status = "wall_deadline_before_next_probe"
                break
            candidate_visit_index = selected_state.visits
            planning_seed = (
                self.planning_seed_base + candidate_visit_index
            )
            evaluator_error = None
            try:
                result = self.evaluator(
                    selected_state.candidate,
                    probe_budget_ms,
                    planning_seed,
                    probe_index,
                )
                if not isinstance(result, OptionProbeResult):
                    raise TypeError(
                        "probe evaluator must return OptionProbeResult"
                    )
            except Exception as exc:
                result = OptionProbeResult(
                    status="infrastructure_failure",
                    feasible=False,
                    elapsed_ms=0,
                    metadata={"phase": "probe_evaluator"},
                )
                evaluator_error = {
                    "type": type(exc).__name__,
                    "message": str(exc),
                }

            probe_completed_at_ns = self._clock_ns()
            measured_elapsed_ms = (
                probe_completed_at_ns - probe_started_at_ns
            ) / 1_000_000.0
            used_budget_ms += probe_budget_ms
            attempt = {
                "probe_index": probe_index,
                "candidate_visit_index": candidate_visit_index,
                "planning_seed": planning_seed,
                "option_id": selected_state.candidate.option_id,
                "admitted_probe_budget_ms": probe_budget_ms,
                "started_at_ns": probe_started_at_ns,
                "completed_at_ns": probe_completed_at_ns,
                "measured_elapsed_ms": measured_elapsed_ms,
                "result": result.to_dict(),
                "evaluator_error": evaluator_error,
                "accepted_for_backup": False,
            }
            attempts.append(attempt)
            probe_index += 1

            if (
                result.status == "infrastructure_failure"
                or result.elapsed_ms > probe_budget_ms
                or measured_elapsed_ms > probe_budget_ms
                or probe_completed_at_ns > search_deadline_ns
            ):
                search_status = "infrastructure_failure"
                if (
                    result.status != "infrastructure_failure"
                    and (
                        result.elapsed_ms > probe_budget_ms
                        or measured_elapsed_ms > probe_budget_ms
                        or probe_completed_at_ns > search_deadline_ns
                    )
                ):
                    attempt["deadline_violation"] = {
                        "reported_elapsed_ms": result.elapsed_ms,
                        "measured_elapsed_ms": measured_elapsed_ms,
                        "admitted_probe_budget_ms": (
                            probe_budget_ms
                        ),
                        "search_deadline_ns": search_deadline_ns,
                    }
                return self._decision(
                    fallback,
                    ordered,
                    states,
                    attempts,
                    status="fallback_infrastructure_failure",
                    reason=(
                        "probe infrastructure failure or deadline "
                        "accounting violation"
                    ),
                    used_probe_budget_ms=used_budget_ms,
                    budget=budget,
                )

            cost = (
                float(result.objective_value)
                if result.feasible
                else self.failure_cost
            )
            attempt["accepted_for_backup"] = True
            attempt["backed_up_cost"] = cost
            selected_state.backup(cost, result)
            selected_state.samples.append(deepcopy(attempt))
            total_visits += 1
            search_status = "probe_completed"

        feasible_states = [
            state
            for state in states.values()
            if state.feasible_count > 0
        ]
        if not feasible_states:
            return self._decision(
                fallback,
                ordered,
                states,
                attempts,
                status="fallback_no_feasible_probe",
                reason=(
                    f"search_status={search_status};"
                    "no feasible probed option"
                ),
                used_probe_budget_ms=used_budget_ms,
                budget=budget,
            )

        selected_state = min(
            feasible_states,
            key=lambda state: (
                float(state.mean_cost),
                -state.feasible_count,
                -state.visits,
                state.candidate.option_id,
            ),
        )
        return self._decision(
            selected_state.candidate,
            ordered,
            states,
            attempts,
            status="selected",
            reason=(
                f"search_status={search_status};"
                f"visits={selected_state.visits};"
                f"mean_cost={selected_state.mean_cost};"
                f"best_cost={selected_state.best_cost}"
            ),
            used_probe_budget_ms=used_budget_ms,
            budget=budget,
        )
