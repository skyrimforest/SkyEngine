"""Budgeted Racing: breadth-first candidate competition (M-C1, V1).

Rounds evaluate every surviving candidate action on the SAME set of future
tapes at the SAME cumulative horizon (uniform-horizon principle), then
eliminate statistically dominated candidates. Branches (candidate x tape
rollouts) are extended INCREMENTALLY via warm KEEP transitions, never
recomputed from scratch, and each branch keeps its child SearchNodeState so
the top-K branch scenes can continue into deeper search or a live switch.

With the schedule extended to terminal horizon, no elimination (keep = |A|)
and all tapes materialized, racing degenerates to exhaustive enumeration,
i.e. exact ground truth over the frozen action/tape set.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Mapping, Sequence

from experiment.skycausal.budgeted_search.budget import SearchBudget
from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
    TransitionType,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.sequential.transition import (
    TransitionEngine,
    TransitionStatus,
)
from experiment.skycausal.solver_recipe import canonical_hash
from sky_executor.grid_factory.factory.snapshot import ExogenousTape

RACING_SCHEMA_VERSION = "skycausal.racing.v1"

_BRANCH_RUNNING = "RUNNING"
_BRANCH_TERMINAL = "TERMINAL"
_BRANCH_ERROR = "ERROR"


@dataclass(frozen=True)
class RacingRound:
    """One competition round: cumulative horizon, new tapes, survivors."""

    horizon: int
    new_tapes: int
    keep: int


@dataclass(frozen=True)
class RacingConfig:
    rounds: tuple[RacingRound, ...]
    final_branches: int = 3
    censor_penalty: float = 1000.0
    error_penalty: float = 2000.0

    def __post_init__(self) -> None:
        if not self.rounds:
            raise ValueError("racing requires at least one round")
        horizons = [round_.horizon for round_ in self.rounds]
        if any(
            later <= earlier
            for earlier, later in zip(horizons, horizons[1:])
        ):
            raise ValueError("round horizons must strictly increase")
        if self.final_branches < 1:
            raise ValueError("final_branches must be >= 1")


@dataclass
class _Branch:
    branch_id: str
    action_id: str
    tape_id: str
    tape: ExogenousTape
    node: SearchNodeState | None
    status: str = _BRANCH_RUNNING
    terminal_makespan: float | None = None
    executed_steps: int = 0
    transition_calls: int = 0
    simulated_steps: int = 0
    solver_calls: int = 0
    failure_reason: str | None = None
    history: list[dict[str, Any]] = field(default_factory=list)

    def record(self, horizon: int, cost: float) -> None:
        self.history.append(
            {
                "horizon": int(horizon),
                "cost": float(cost),
                "status": self.status,
                "executed_steps": int(self.executed_steps),
            }
        )

    def cost(self, horizon: int, config: RacingConfig) -> float:
        if self.status == _BRANCH_TERMINAL:
            value = self.terminal_makespan
            return float(value) if value is not None else float(horizon)
        if self.status == _BRANCH_ERROR:
            return float(horizon) + config.error_penalty
        return float(horizon) + config.censor_penalty


@dataclass
class _Candidate:
    action_id: str
    action: OrchestrationAction
    branches: dict[str, _Branch] = field(default_factory=dict)
    eliminated_at: int | None = None

    def mean_cost(self, horizon: int, config: RacingConfig) -> float:
        if not self.branches:
            raise ValueError(
                f"candidate {self.action_id} has no branch evaluations"
            )
        return sum(
            branch.cost(horizon, config)
            for branch in self.branches.values()
        ) / len(self.branches)

    def rank_key(
        self, horizon: int, config: RacingConfig
    ) -> tuple[float, float, int, str]:
        """Deterministic ranking: mean, then std, then keep-current
        preferred on exact ties, then action_id (all-censored ties do
        not eliminate the incumbent arbitrarily)."""
        return (
            self.mean_cost(horizon, config),
            self.std_cost(horizon, config),
            0 if self.action_id == "keep-current" else 1,
            self.action_id,
        )

    def std_cost(self, horizon: int, config: RacingConfig) -> float:
        values = [
            branch.cost(horizon, config)
            for branch in self.branches.values()
        ]
        if len(values) < 2:
            return 0.0
        mean = sum(values) / len(values)
        return (
            sum((value - mean) ** 2 for value in values)
            / (len(values) - 1)
        ) ** 0.5


@dataclass(frozen=True)
class BranchScene:
    """One maintained best branch scene for continued search/switching."""

    branch_id: str
    action_id: str
    tape_id: str
    rank: int
    cost: float
    status: str
    terminal_makespan: float | None
    node: SearchNodeState | None


@dataclass
class RacingResult:
    schema_version: str = RACING_SCHEMA_VERSION
    config: RacingConfig | None = None
    stop_reason: str = ""
    rounds: list[dict[str, Any]] = field(default_factory=list)
    ranking: list[dict[str, Any]] = field(default_factory=list)
    top_branches: list[BranchScene] = field(default_factory=list)
    accounting: dict[str, Any] = field(default_factory=dict)

    def semantic_hash(self) -> str:
        payload = {
            "schema_version": self.schema_version,
            "stop_reason": self.stop_reason,
            "rounds": self.rounds,
            "ranking": self.ranking,
            "top_branches": [
                {
                    "branch_id": scene.branch_id,
                    "action_id": scene.action_id,
                    "tape_id": scene.tape_id,
                    "rank": scene.rank,
                    "cost": scene.cost,
                    "status": scene.status,
                    "state_hash": (
                        scene.node.search_state_hash
                        if scene.node is not None
                        else None
                    ),
                }
                for scene in self.top_branches
            ],
            "accounting": {
                key: value
                for key, value in self.accounting.items()
                if key != "wall_ms"
            },
        }
        return canonical_hash(payload)


def _root_for_tape(
    *,
    env_snapshot: Mapping[str, Any],
    active_recipe: Any,
    runtime_snapshot: Any,
    tape_hash: str,
    physical_step: int,
) -> SearchNodeState:
    return SearchNodeState(
        env_snapshot=env_snapshot,
        active_recipe=active_recipe,
        runtime_snapshot=runtime_snapshot,
        tape_hash=tape_hash,
        tape_offset=0,
        physical_step=physical_step,
        search_depth=0,
    )


class BudgetedRacingSearch:
    """Round-robin successive elimination over candidate first actions."""

    def __init__(self, transition_engine: TransitionEngine):
        self.engine = transition_engine

    def search(
        self,
        *,
        env_snapshot: Mapping[str, Any],
        active_recipe: Any,
        runtime_snapshot: Any,
        physical_step: int,
        tapes: Sequence[tuple[str, ExogenousTape]],
        actions: Sequence[tuple[str, OrchestrationAction]],
        config: RacingConfig,
        budget: SearchBudget,
    ) -> RacingResult:
        if not tapes:
            raise ValueError("racing requires at least one future tape")
        if not actions:
            raise ValueError("racing requires at least one action")
        tape_index = {tape_id: tape for tape_id, tape in tapes}
        candidates = {
            action_id: _Candidate(action_id=action_id, action=action)
            for action_id, action in actions
        }
        result = RacingResult(config=config)
        started = perf_counter()
        previous_horizon = 0
        tape_pointer = 0
        survivors = sorted(candidates)

        for round_index, round_ in enumerate(config.rounds):
            if not survivors:
                break
            new_tape_ids = [
                tape_id
                for tape_id, _ in tapes[
                    tape_pointer : tape_pointer + round_.new_tapes
                ]
            ]
            if len(new_tape_ids) < round_.new_tapes:
                new_tape_ids = list(tape_index)[tape_pointer:]
            tape_pointer += len(new_tape_ids)

            stop_reason = self._run_round(
                candidates=candidates,
                survivors=survivors,
                round_index=round_index,
                round_=round_,
                new_tape_ids=new_tape_ids,
                previous_horizon=previous_horizon,
                env_snapshot=env_snapshot,
                active_recipe=active_recipe,
                runtime_snapshot=runtime_snapshot,
                physical_step=physical_step,
                tape_index=tape_index,
                config=config,
                budget=budget,
                started=started,
                result=result,
            )
            previous_horizon = round_.horizon
            if stop_reason:
                result.stop_reason = stop_reason
                break
            stats = {
                "round_index": round_index,
                "horizon": round_.horizon,
                "tape_count": len(
                    candidates[survivors[0]].branches
                ),
                "candidates": [
                    {
                        "action_id": action_id,
                        "mean_cost": candidates[
                            action_id
                        ].mean_cost(round_.horizon, config),
                        "std_cost": candidates[
                            action_id
                        ].std_cost(round_.horizon, config),
                        "branch_statuses": {
                            status: sum(
                                1
                                for branch in candidates[
                                    action_id
                                ].branches.values()
                                if branch.status == status
                            )
                            for status in (
                                _BRANCH_RUNNING,
                                _BRANCH_TERMINAL,
                                _BRANCH_ERROR,
                            )
                        },
                    }
                    for action_id in sorted(survivors)
                ],
            }
            ranked = sorted(
                survivors,
                key=lambda action_id: candidates[action_id].rank_key(
                    round_.horizon, config
                ),
            )
            kept = ranked[: max(round_.keep, 1)]
            eliminated = [
                action_id for action_id in ranked if action_id not in kept
            ]
            for action_id in eliminated:
                candidates[action_id].eliminated_at = round_index
            stats["eliminated"] = eliminated
            stats["survivors"] = kept
            result.rounds.append(stats)
            survivors = kept
            if all(
                branch.status == _BRANCH_TERMINAL
                for action_id in survivors
                for branch in candidates[action_id].branches.values()
            ):
                result.stop_reason = "all_terminal"
                break
        else:
            result.stop_reason = result.stop_reason or "schedule_complete"

        final_horizon = previous_horizon
        ranked_final = sorted(
            [
                action_id
                for action_id, candidate in candidates.items()
                if candidate.branches
            ],
            key=lambda action_id: candidates[action_id].rank_key(
                final_horizon, config
            ),
        )
        result.ranking = [
            {
                "rank": position + 1,
                "action_id": action_id,
                "mean_cost": candidates[action_id].mean_cost(
                    final_horizon, config
                ),
                "std_cost": candidates[action_id].std_cost(
                    final_horizon, config
                ),
                "branch_count": len(candidates[action_id].branches),
                "eliminated_at": candidates[action_id].eliminated_at,
            }
            for position, action_id in enumerate(ranked_final)
        ]
        all_branches = sorted(
            (
                branch
                for candidate in candidates.values()
                for branch in candidate.branches.values()
            ),
            key=lambda branch: (branch.cost(final_horizon, config), branch.branch_id),
        )
        result.top_branches = [
            BranchScene(
                branch_id=branch.branch_id,
                action_id=branch.action_id,
                tape_id=branch.tape_id,
                rank=position + 1,
                cost=branch.cost(final_horizon, config),
                status=branch.status,
                terminal_makespan=branch.terminal_makespan,
                node=branch.node,
            )
            for position, branch in enumerate(
                all_branches[: config.final_branches]
            )
        ]
        result.accounting = {
            "wall_ms": (perf_counter() - started) * 1000.0,
            "transition_calls": sum(
                branch.transition_calls
                for candidate in candidates.values()
                for branch in candidate.branches.values()
            ),
            "simulated_steps": sum(
                branch.simulated_steps
                for candidate in candidates.values()
                for branch in candidate.branches.values()
            ),
            "solver_calls": sum(
                branch.solver_calls
                for candidate in candidates.values()
                for branch in candidate.branches.values()
            ),
            "branch_count": sum(
                len(candidate.branches)
                for candidate in candidates.values()
            ),
            "final_horizon": final_horizon,
        }
        return result

    def _run_round(
        self,
        *,
        candidates,
        survivors,
        round_index,
        round_,
        new_tape_ids,
        previous_horizon,
        env_snapshot,
        active_recipe,
        runtime_snapshot,
        physical_step,
        tape_index,
        config,
        budget,
        started,
        result,
    ) -> str | None:
        delta = round_.horizon - previous_horizon
        for action_id in sorted(survivors):
            candidate = candidates[action_id]
            for tape_id in new_tape_ids:
                tape = tape_index[tape_id]
                branch = _Branch(
                    branch_id=f"{action_id}::{tape_id}",
                    action_id=action_id,
                    tape_id=tape_id,
                    tape=tape,
                    node=None,
                )
                candidate.branches[tape_id] = branch
                outcome = self._transition(
                    root=_root_for_tape(
                        env_snapshot=env_snapshot,
                        active_recipe=active_recipe,
                        runtime_snapshot=runtime_snapshot,
                        tape_hash=tape.digest,
                        physical_step=physical_step,
                    ),
                    action=candidate.action,
                    execution_steps=round_.horizon,
                    branch=branch,
                    budget=budget,
                    started=started,
                )
                if outcome == "budget_exhausted":
                    return "budget_exhausted"
                branch.record(round_.horizon, branch.cost(round_.horizon, config))
            for tape_id, branch in sorted(candidate.branches.items()):
                if branch.status != _BRANCH_RUNNING:
                    continue
                if tape_id in new_tape_ids:
                    continue
                outcome = self._transition(
                    root=branch.node,
                    action=OrchestrationAction.keep(),
                    execution_steps=delta,
                    branch=branch,
                    budget=budget,
                    started=started,
                )
                if outcome == "budget_exhausted":
                    return "budget_exhausted"
                branch.record(round_.horizon, branch.cost(round_.horizon, config))
        return None

    def _transition(
        self,
        *,
        root,
        action,
        execution_steps,
        branch,
        budget,
        started,
    ) -> str | None:
        if root is None:
            branch.status = _BRANCH_ERROR
            branch.failure_reason = "branch has no node to extend"
            return None
        if budget.wall_clock_ms is not None and (
            (perf_counter() - started) * 1000.0 >= budget.wall_clock_ms
        ):
            return "budget_exhausted"
        if not budget.permits(
            rollout_count=0,
            transition_count=branch.transition_calls,
            simulated_steps=branch.simulated_steps,
            next_transition_count=branch.transition_calls + 1,
            next_simulated_steps=branch.simulated_steps
            + int(execution_steps),
        ):
            return "budget_exhausted"
        transition = self.engine.transition(
            root,
            action,
            execution_steps=int(execution_steps),
            exogenous_tape=branch.tape,
        )
        branch.transition_calls += 1
        branch.executed_steps += int(transition.executed_steps)
        branch.simulated_steps += int(transition.executed_steps)
        branch.solver_calls += 1
        if transition.status in {
            TransitionStatus.SUCCESS,
        }:
            branch.node = transition.child_state
        elif transition.status is TransitionStatus.TERMINAL:
            branch.node = transition.child_state
            branch.status = _BRANCH_TERMINAL
            makespan = transition.metrics.get("completed_makespan")
            if makespan is None:
                branch.status = _BRANCH_ERROR
                branch.failure_reason = (
                    "terminal transition lacks completed_makespan"
                )
            else:
                branch.terminal_makespan = float(makespan)
        else:
            branch.status = _BRANCH_ERROR
            branch.failure_reason = transition.failure_reason
        return None


def racing_tree_payload(result: RacingResult) -> dict[str, Any]:
    """JSON-ready tree of the racing process for artifact dumps."""
    return {
        "schema_version": RACING_SCHEMA_VERSION,
        "stop_reason": result.stop_reason,
        "rounds": result.rounds,
        "ranking": result.ranking,
        "top_branches": [
            {
                "branch_id": scene.branch_id,
                "action_id": scene.action_id,
                "tape_id": scene.tape_id,
                "rank": scene.rank,
                "cost": scene.cost,
                "status": scene.status,
                "terminal_makespan": scene.terminal_makespan,
            }
            for scene in result.top_branches
        ],
        "accounting": result.accounting,
    }


def render_racing_report(result: RacingResult) -> str:
    """Markdown report with an ASCII tree of the search process."""
    lines: list[str] = []
    lines.append("# Budgeted Racing Search Report")
    lines.append("")
    lines.append(f"- stop reason: `{result.stop_reason}`")
    accounting = result.accounting
    lines.append(
        f"- wall ms: `{accounting.get('wall_ms', 0):.1f}`  "
        f"transitions: `{accounting.get('transition_calls', 0)}`  "
        f"simulated steps: `{accounting.get('simulated_steps', 0)}`  "
        f"branches: `{accounting.get('branch_count', 0)}`  "
        f"final horizon: `{accounting.get('final_horizon', 0)}`"
    )
    lines.append("")
    lines.append("## Round-by-round eliminations")
    lines.append("")
    lines.append(
        "| round | horizon | tapes | survivors | eliminated |"
    )
    lines.append("| ---: | ---: | ---: | --- | --- |")
    for round_ in result.rounds:
        lines.append(
            f"| {round_['round_index']} "
            f"| {round_['horizon']} "
            f"| {round_['tape_count']} "
            f"| {', '.join(round_['survivors'])} "
            f"| {', '.join(round_['eliminated']) or '-'} |"
        )
    lines.append("")
    lines.append("## Final ranking (mean cost, lower is better)")
    lines.append("")
    lines.append("| rank | action | mean | std | branches | eliminated at |")
    lines.append("| ---: | --- | ---: | ---: | ---: | --- |")
    for row in result.ranking:
        lines.append(
            f"| {row['rank']} | `{row['action_id']}` "
            f"| {row['mean_cost']:.3f} | {row['std_cost']:.3f} "
            f"| {row['branch_count']} "
            f"| {row['eliminated_at'] if row['eliminated_at'] is not None else '-'} |"
        )
    lines.append("")
    lines.append("## Maintained top branch scenes")
    lines.append("")
    for scene in result.top_branches:
        lines.append(
            f"- rank {scene.rank}: `{scene.branch_id}`  "
            f"cost `{scene.cost:.3f}`  status `{scene.status}`  "
            f"terminal makespan "
            f"`{scene.terminal_makespan if scene.terminal_makespan is not None else 'N/A'}`"
        )
    lines.append("")
    lines.append("```text")
    lines.append("ROOT")
    eliminated_at = {
        row["action_id"]: row["eliminated_at"]
        for row in result.ranking
    }
    for row in result.ranking:
        action_id = row["action_id"]
        eliminated = eliminated_at.get(action_id)
        if eliminated is None:
            tag = "SURVIVOR"
        else:
            tag = f"ELIMINATED@round{eliminated}"
        lines.append(
            f"+-- {action_id}  mean={row['mean_cost']:.1f}"
            f"  [{tag}]"
        )
        scene_by_action = {
            scene.action_id: scene for scene in result.top_branches
        }
        scene = scene_by_action.get(action_id)
        if scene is not None:
            lines.append(
                f"|   +-- best scene {scene.branch_id} "
                f"cost={scene.cost:.1f} status={scene.status}"
            )
    lines.append("```")
    return "\n".join(lines) + "\n"
