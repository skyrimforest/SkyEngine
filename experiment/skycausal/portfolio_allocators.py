"""Simple online budget allocators used as meta-search baselines."""

from __future__ import annotations

from copy import deepcopy
import math
import time

from experiment.skycausal.portfolio_sampling import (
    _CandidateStatistics,
    OptionProbeResult,
    PortfolioSamplingDecision,
    ProgressiveWideningPortfolioMCTS,
)


class FixedBudgetPortfolioSampler:
    """Run one solver while reserving time for probe wrapper overhead."""

    sampler_type = "fixed_budget"

    def __init__(
        self,
        evaluator,
        *,
        fallback_option_id: str,
        failure_cost: float,
        planning_seed_base: int = 0,
        clock_ns=time.monotonic_ns,
        work_reserve_ms: int = 100,
        **_ignored,
    ):
        self.evaluator = evaluator
        self.fallback_option_id = str(fallback_option_id)
        self.failure_cost = float(failure_cost)
        self.planning_seed_base = int(planning_seed_base)
        self.work_reserve_ms = int(work_reserve_ms)
        self._clock_ns = clock_ns
        if not math.isfinite(self.failure_cost):
            raise ValueError("failure_cost must be finite")
        if self.work_reserve_ms <= 0:
            raise ValueError("work_reserve_ms must be positive")

    def _decision(
        self,
        *,
        candidate,
        attempt,
        budget,
        status,
        reason,
    ) -> PortfolioSamplingDecision:
        feasible = bool(attempt["result"]["feasible"])
        samples = (
            [deepcopy(attempt)]
            if attempt["accepted_for_backup"]
            else []
        )
        return PortfolioSamplingDecision(
            selected_option=candidate,
            status=status,
            reason=reason,
            used_probe_budget_ms=budget.search_budget_ms,
            evaluations=(
                {
                    "option_id": candidate.option_id,
                    "selected": True,
                    "prior_score": candidate.prior_score,
                    "visits": len(samples),
                    "mean_cost": (
                        attempt.get("backed_up_cost")
                        if samples
                        else None
                    ),
                    "best_cost": (
                        attempt.get("backed_up_cost")
                        if feasible and samples
                        else None
                    ),
                    "feasible_count": int(feasible and bool(samples)),
                    "failure_count": int(not feasible and bool(samples)),
                    "samples": samples,
                },
            ),
            attempts=(deepcopy(attempt),),
            sampler_config={
                "type": self.sampler_type,
                "fallback_option_id": self.fallback_option_id,
                "failure_cost": self.failure_cost,
                "planning_seed_base": self.planning_seed_base,
                "planning_seed_policy": "single_fixed_solver",
                "candidate_count": 1,
                "work_reserve_ms": self.work_reserve_ms,
                "budget": budget.to_dict(),
            },
        )

    def sample(self, candidates, budget) -> PortfolioSamplingDecision:
        ordered = tuple(candidates)
        if len(ordered) != 1:
            raise ValueError(
                "fixed budget sampler requires exactly one candidate"
            )
        candidate = ordered[0]
        if candidate.option_id != self.fallback_option_id:
            raise ValueError(
                "fallback_option_id must reference the fixed candidate"
            )
        work_budget_ms = min(
            int(candidate.budget_ms),
            budget.search_budget_ms - self.work_reserve_ms,
        )
        if work_budget_ms <= 0:
            raise ValueError(
                "search budget must exceed fixed wrapper reserve"
            )

        started_at_ns = self._clock_ns()
        deadline_ns = (
            started_at_ns + budget.search_budget_ms * 1_000_000
        )
        evaluator_error = None
        try:
            result = self.evaluator(
                candidate,
                work_budget_ms,
                self.planning_seed_base,
                0,
            )
            if not isinstance(result, OptionProbeResult):
                raise TypeError(
                    "evaluator must return OptionProbeResult"
                )
        except Exception as exc:
            evaluator_error = {
                "type": type(exc).__name__,
                "message": str(exc),
            }
            result = OptionProbeResult(
                status="infrastructure_failure",
                feasible=False,
                elapsed_ms=0,
                metadata={"phase": "probe_evaluator"},
            )
        completed_at_ns = self._clock_ns()
        measured_ms = (
            completed_at_ns - started_at_ns
        ) / 1_000_000.0
        attempt = {
            "probe_index": 0,
            "candidate_visit_index": 0,
            "planning_seed": self.planning_seed_base,
            "option_id": candidate.option_id,
            "admitted_probe_budget_ms": budget.search_budget_ms,
            "evaluator_work_budget_ms": work_budget_ms,
            "wrapper_reserve_ms": self.work_reserve_ms,
            "started_at_ns": started_at_ns,
            "completed_at_ns": completed_at_ns,
            "measured_elapsed_ms": measured_ms,
            "result": result.to_dict(),
            "evaluator_error": evaluator_error,
            "accepted_for_backup": False,
        }
        if (
            result.status == "infrastructure_failure"
            or result.elapsed_ms > work_budget_ms
            or measured_ms > budget.search_budget_ms
            or completed_at_ns > deadline_ns
        ):
            attempt["deadline_violation"] = {
                "reported_elapsed_ms": result.elapsed_ms,
                "measured_elapsed_ms": measured_ms,
                "evaluator_work_budget_ms": work_budget_ms,
                "search_budget_ms": budget.search_budget_ms,
                "search_deadline_ns": deadline_ns,
            }
            return self._decision(
                candidate=candidate,
                attempt=attempt,
                budget=budget,
                status="fallback_infrastructure_failure",
                reason=(
                    "fixed probe infrastructure failure or deadline "
                    "accounting violation"
                ),
            )

        attempt["accepted_for_backup"] = True
        attempt["backed_up_cost"] = (
            float(result.objective_value)
            if result.feasible
            else self.failure_cost
        )
        if not result.feasible:
            return self._decision(
                candidate=candidate,
                attempt=attempt,
                budget=budget,
                status="fallback_no_feasible_probe",
                reason="fixed solver returned no feasible probe",
            )
        return self._decision(
            candidate=candidate,
            attempt=attempt,
            budget=budget,
            status="selected",
            reason=(
                f"fixed_solver_completed;objective="
                f"{result.objective_value}"
            ),
        )


class CalibratedBudgetPortfolioMCTS(
    ProgressiveWideningPortfolioMCTS
):
    """Root UCT with a solver-declared first informative budget."""

    sampler_type = "calibrated_budget_portfolio_mcts"
    informative_budget_metadata_key = (
        "minimum_informative_probe_ms"
    )

    def to_config(self) -> dict:
        return {
            **super().to_config(),
            "type": self.sampler_type,
            "first_probe_budget_policy": (
                "solver_option_metadata_then_global_schedule"
            ),
            "informative_budget_metadata_key": (
                self.informative_budget_metadata_key
            ),
        }

    def _next_probe_budget_ms(
        self,
        state,
        budget,
    ) -> int:
        schedule = budget.probe_budget_schedule_ms
        declared = state.candidate.metadata.get(
            self.informative_budget_metadata_key,
            schedule[0],
        )
        first_budget_ms = int(declared)
        if first_budget_ms not in schedule:
            raise ValueError(
                "minimum informative probe budget must be one of the "
                "registered probe budget levels"
            )
        first_index = schedule.index(first_budget_ms)
        schedule_index = min(
            first_index + state.visits,
            len(schedule) - 1,
        )
        return int(schedule[schedule_index])

    def sample(self, candidates, budget) -> PortfolioSamplingDecision:
        ordered = tuple(
            sorted(
                candidates,
                key=lambda candidate: (
                    -float(candidate.prior_score),
                    candidate.option_id,
                ),
            )
        )
        if not ordered:
            raise ValueError(
                "calibrated portfolio sampling requires candidates"
            )
        option_ids = [candidate.option_id for candidate in ordered]
        if len(option_ids) != len(set(option_ids)):
            raise ValueError(
                "portfolio candidates contain duplicate option ids"
            )
        try:
            fallback = next(
                candidate
                for candidate in ordered
                if candidate.option_id == self.fallback_option_id
            )
        except StopIteration as exc:
            raise ValueError(
                "fallback option must reference one candidate"
            ) from exc

        states = {
            candidate.option_id: _CandidateStatistics(candidate)
            for candidate in ordered
        }
        attempts = []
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
                if self._next_probe_budget_ms(state, budget)
                <= remaining_ms
                and self._next_probe_budget_ms(state, budget)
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
            probe_budget_ms = self._next_probe_budget_ms(
                selected_state,
                budget,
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
                evaluator_error = {
                    "type": type(exc).__name__,
                    "message": str(exc),
                }
                result = OptionProbeResult(
                    status="infrastructure_failure",
                    feasible=False,
                    elapsed_ms=0,
                    metadata={"phase": "probe_evaluator"},
                )

            completed_at_ns = self._clock_ns()
            measured_elapsed_ms = (
                completed_at_ns - probe_started_at_ns
            ) / 1_000_000.0
            used_budget_ms += probe_budget_ms
            attempt = {
                "probe_index": probe_index,
                "candidate_visit_index": candidate_visit_index,
                "planning_seed": planning_seed,
                "option_id": selected_state.candidate.option_id,
                "admitted_probe_budget_ms": probe_budget_ms,
                "minimum_informative_probe_ms": int(
                    selected_state.candidate.metadata.get(
                        self.informative_budget_metadata_key,
                        budget.probe_budget_schedule_ms[0],
                    )
                ),
                "started_at_ns": probe_started_at_ns,
                "completed_at_ns": completed_at_ns,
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
                or completed_at_ns > search_deadline_ns
            ):
                if result.status != "infrastructure_failure":
                    attempt["deadline_violation"] = {
                        "reported_elapsed_ms": result.elapsed_ms,
                        "measured_elapsed_ms": measured_elapsed_ms,
                        "admitted_probe_budget_ms": probe_budget_ms,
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
                "selected lowest mean calibrated probe cost"
            ),
            used_probe_budget_ms=used_budget_ms,
            budget=budget,
        )


class SuccessiveHalvingPortfolioSampler:
    """Give equal budgets per round, then retain the better half."""

    sampler_type = "successive_halving"

    def __init__(
        self,
        evaluator,
        *,
        fallback_option_id: str,
        failure_cost: float,
        planning_seed_base: int = 0,
        clock_ns=time.monotonic_ns,
        **_ignored,
    ):
        self.evaluator = evaluator
        self.fallback_option_id = str(fallback_option_id)
        self.failure_cost = float(failure_cost)
        if not math.isfinite(self.failure_cost):
            raise ValueError("failure_cost must be finite")
        self.planning_seed_base = int(planning_seed_base)
        self._clock_ns = clock_ns

    def _decision(
        self,
        *,
        selected,
        ordered,
        records,
        attempts,
        budget,
        status,
        reason,
        used_budget_ms,
    ) -> PortfolioSamplingDecision:
        evaluations = []
        for candidate in ordered:
            candidate_records = records[candidate.option_id]
            feasible = [
                record
                for record in candidate_records
                if record["result"]["feasible"]
            ]
            costs = [
                float(record["backed_up_cost"])
                for record in candidate_records
            ]
            evaluations.append(
                {
                    "option_id": candidate.option_id,
                    "selected": (
                        candidate.option_id == selected.option_id
                    ),
                    "prior_score": candidate.prior_score,
                    "visits": len(candidate_records),
                    "mean_cost": (
                        None
                        if not costs
                        else sum(costs) / len(costs)
                    ),
                    "best_cost": (
                        None
                        if not feasible
                        else min(
                            float(item["backed_up_cost"])
                            for item in feasible
                        )
                    ),
                    "feasible_count": len(feasible),
                    "failure_count": (
                        len(candidate_records) - len(feasible)
                    ),
                    "samples": deepcopy(candidate_records),
                }
            )
        return PortfolioSamplingDecision(
            selected_option=selected,
            status=status,
            reason=reason,
            used_probe_budget_ms=used_budget_ms,
            evaluations=tuple(evaluations),
            attempts=tuple(deepcopy(attempts)),
            sampler_config={
                "type": self.sampler_type,
                "fallback_option_id": self.fallback_option_id,
                "failure_cost": self.failure_cost,
                "planning_seed_base": self.planning_seed_base,
                "planning_seed_policy": "paired_by_round",
                "candidate_count": len(ordered),
                "budget": budget.to_dict(),
            },
        )

    def sample(self, candidates, budget) -> PortfolioSamplingDecision:
        ordered = tuple(
            sorted(
                candidates,
                key=lambda candidate: (
                    -float(candidate.prior_score),
                    candidate.option_id,
                ),
            )
        )
        if not ordered:
            raise ValueError(
                "successive halving requires candidates"
            )
        ids = [candidate.option_id for candidate in ordered]
        if len(ids) != len(set(ids)):
            raise ValueError("candidate option ids must be unique")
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

        active = list(ordered)
        records = {candidate.option_id: [] for candidate in ordered}
        attempts = []
        used_budget_ms = 0
        probe_index = 0
        started_at_ns = self._clock_ns()
        deadline_ns = (
            started_at_ns + budget.search_budget_ms * 1_000_000
        )
        max_probes = budget.max_probes

        for round_index, round_budget_ms in enumerate(
            budget.probe_budget_schedule_ms
        ):
            if len(active) <= 1 and round_index > 0:
                break
            required_probes = len(active)
            if (
                max_probes is not None
                and probe_index + required_probes > max_probes
            ):
                break
            required_budget_ms = required_probes * round_budget_ms
            if (
                used_budget_ms + required_budget_ms
                > budget.search_budget_ms
            ):
                break
            if (
                self._clock_ns()
                + required_budget_ms * 1_000_000
                > deadline_ns
            ):
                break

            round_records = []
            planning_seed = (
                self.planning_seed_base + round_index
            )
            for candidate in active:
                if round_budget_ms > int(candidate.budget_ms):
                    raise ValueError(
                        "round budget exceeds candidate budget"
                    )
                probe_started_at_ns = self._clock_ns()
                evaluator_error = None
                try:
                    result = self.evaluator(
                        candidate,
                        round_budget_ms,
                        planning_seed,
                        probe_index,
                    )
                    if not isinstance(result, OptionProbeResult):
                        raise TypeError(
                            "evaluator must return OptionProbeResult"
                        )
                except Exception as exc:
                    evaluator_error = {
                        "type": type(exc).__name__,
                        "message": str(exc),
                    }
                    result = OptionProbeResult(
                        status="infrastructure_failure",
                        feasible=False,
                        elapsed_ms=0,
                        metadata={"phase": "probe_evaluator"},
                    )
                completed_at_ns = self._clock_ns()
                measured_ms = (
                    completed_at_ns - probe_started_at_ns
                ) / 1_000_000.0
                cost = (
                    float(result.objective_value)
                    if result.feasible
                    else self.failure_cost
                )
                attempt = {
                    "probe_index": probe_index,
                    "round_index": round_index,
                    "planning_seed": planning_seed,
                    "option_id": candidate.option_id,
                    "admitted_probe_budget_ms": round_budget_ms,
                    "started_at_ns": probe_started_at_ns,
                    "completed_at_ns": completed_at_ns,
                    "measured_elapsed_ms": measured_ms,
                    "result": result.to_dict(),
                    "evaluator_error": evaluator_error,
                    "accepted_for_backup": False,
                }
                attempts.append(attempt)
                probe_index += 1
                used_budget_ms += round_budget_ms
                if (
                    result.status == "infrastructure_failure"
                    or result.elapsed_ms > round_budget_ms
                    or measured_ms > round_budget_ms
                    or completed_at_ns > deadline_ns
                ):
                    return self._decision(
                        selected=fallback,
                        ordered=ordered,
                        records=records,
                        attempts=attempts,
                        budget=budget,
                        status="fallback_infrastructure_failure",
                        reason=(
                            "probe infrastructure failure or deadline "
                            "accounting violation"
                        ),
                        used_budget_ms=used_budget_ms,
                    )
                attempt["accepted_for_backup"] = True
                attempt["backed_up_cost"] = cost
                stored = deepcopy(attempt)
                records[candidate.option_id].append(stored)
                round_records.append(
                    (candidate, cost, result.feasible)
                )

            round_records.sort(
                key=lambda item: (
                    not item[2],
                    item[1],
                    -float(item[0].prior_score),
                    item[0].option_id,
                )
            )
            keep = max(1, math.ceil(len(round_records) / 2))
            active = [
                item[0] for item in round_records[:keep]
            ]

        feasible_candidates = [
            candidate
            for candidate in active
            if any(
                item["result"]["feasible"]
                for item in records[candidate.option_id]
            )
        ]
        if not feasible_candidates:
            return self._decision(
                selected=fallback,
                ordered=ordered,
                records=records,
                attempts=attempts,
                budget=budget,
                status="fallback_no_feasible_probe",
                reason="no active candidate has a feasible probe",
                used_budget_ms=used_budget_ms,
            )
        selected = min(
            feasible_candidates,
            key=lambda candidate: (
                float(
                    records[candidate.option_id][-1][
                        "backed_up_cost"
                    ]
                ),
                candidate.option_id,
            ),
        )
        return self._decision(
            selected=selected,
            ordered=ordered,
            records=records,
            attempts=attempts,
            budget=budget,
            status="selected",
            reason=(
                f"rounds_completed="
                f"{max((item['round_index'] for item in attempts), default=-1) + 1};"
                f"survivors={len(active)}"
            ),
            used_budget_ms=used_budget_ms,
        )
