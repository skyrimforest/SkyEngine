"""TransitionEngine-backed materialization for integration verification."""

from __future__ import annotations

from collections.abc import Sequence

from experiment.skycausal.budgeted_search.rollout_policy import (
    FrozenDepth2Backend,
)
from experiment.skycausal.sequential.exact_depth2 import ExactDepth2Search
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.sequential.sequential_admission import (
    SequentialAdmissionPolicy,
)
from experiment.skycausal.sequential.transition import TransitionEngine
from experiment.skycausal.solver_recipe import SolverRecipe
from sky_executor.grid_factory.factory.snapshot import ExogenousTape


class TransitionDepth2Backend:
    """Materialize the frozen topology solely through production semantics.

    Phase 5C formal allocation experiments use recorded artifacts from this
    exact procedure. This adapter exists to prove that the same search
    algorithms can consume a tree produced by TransitionEngine and formal
    SequentialAdmission without duplicating either contract.
    """

    def __init__(
        self,
        *,
        root_state: SearchNodeState,
        transition_engine: TransitionEngine,
        candidate_policy: SequentialAdmissionPolicy,
        candidate_recipes: Sequence[SolverRecipe],
        exogenous_tape: ExogenousTape,
        decision_interval_steps: int = 50,
        terminal_max_steps: int = 200,
    ):
        exact = ExactDepth2Search(
            env_template=transition_engine.env_template,
            catalog=transition_engine.catalog,
            admission_policy=candidate_policy,
            transition_engine=transition_engine,
            terminal_max_steps=terminal_max_steps,
        ).search(
            root_state,
            candidate_recipes=tuple(candidate_recipes),
            exogenous_tape=exogenous_tape,
            decision_interval_steps=decision_interval_steps,
        )
        if not exact.root_unchanged:
            raise RuntimeError(
                "TransitionDepth2Backend materialization mutated root"
            )
        self.materialization_diagnostics = dict(exact.diagnostics)
        self._frozen = FrozenDepth2Backend(
            exact.to_dict(),
            source_id="transition-engine-materialization",
        )
        self.root_state_hash = self._frozen.root_state_hash

    @property
    def path_count(self) -> int:
        return self._frozen.path_count

    def paths(self):
        return self._frozen.paths()

    def root_action_ids(self):
        return self._frozen.root_action_ids()

    def paths_for_first_action(self, action_id):
        return self._frozen.paths_for_first_action(action_id)

    def evaluate(self, path_id):
        return self._frozen.evaluate(path_id)
