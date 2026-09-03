import pytest

from experiment.skycausal.candidate_admission import CandidateGenerator
from experiment.skycausal.counterfactual_evaluation import (
    CounterfactualRolloutEvaluator,
    RecipeRuntime,
    RolloutConfig,
    RolloutStatus,
    RuntimeDecision,
)
from experiment.skycausal.root_search import RootSearch
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import (
    ResearchCandidateAllowlist,
)
from sky_executor.grid_factory.factory.Component.solver_protocol import (
    SolverResult,
    SolverStatus,
)
from test.skycausal.phase3_helpers import (
    make_tiny_online_env,
    processing_tape,
)


@pytest.mark.parametrize(
    ("failure_status", "expected_rollout_status"),
    (
        (SolverStatus.NO_PATH, RolloutStatus.NO_PATH),
        (SolverStatus.ERROR, RolloutStatus.ERROR),
        (SolverStatus.TIMEOUT, RolloutStatus.TIMEOUT),
        (SolverStatus.INFEASIBLE, RolloutStatus.INFEASIBLE),
    ),
)
def test_one_structured_branch_failure_does_not_pollute_other_candidate(
    failure_status,
    expected_rollout_status,
):
    defaults = ResearchCandidateAllowlist.phase3_default().recipes
    allowlist = ResearchCandidateAllowlist(
        recipes=(defaults[0], defaults[-1])
    )
    failing_recipe_id = defaults[-1].recipe_id

    class OneBranchNoPathRuntime(RecipeRuntime):
        def decide(self, observation):
            decision = super().decide(observation)
            if self.recipe.recipe_id != failing_recipe_id:
                return decision
            failure = SolverResult(
                status=failure_status,
                decision=[0] * len(observation["agent_observation"]),
                feasible=False,
                runtime_ms=0.0,
                diagnostics={
                    "reason": (
                        "injected branch-local "
                        f"{failure_status.value.lower()}"
                    )
                },
            )
            return RuntimeDecision(
                actions=None,
                job_result=decision.job_result,
                assigner_result=decision.assigner_result,
                mapf_result=failure,
            )

    class FailureIsolationEvaluator(CounterfactualRolloutEvaluator):
        def __init__(self, *, env_template, catalog):
            super().__init__(
                env_template=env_template,
                catalog=catalog,
                runtime_factory=OneBranchNoPathRuntime,
            )

    env = make_tiny_online_env()
    root_hash = env.snapshot_hash()
    result = RootSearch(
        catalog=SolverCatalog.from_runtime_factories(),
        evaluator_factory=FailureIsolationEvaluator,
    ).search(
        env,
        candidate_generator=CandidateGenerator(allowlist),
        exogenous_tape=processing_tape(env),
        rollout_config=RolloutConfig.truncated(5),
    )
    by_id = result.evaluation_by_id()

    assert by_id[failing_recipe_id].rollout_status is (
        expected_rollout_status
    )
    assert by_id[defaults[0].recipe_id].rollout_status is (
        RolloutStatus.HORIZON_REACHED
    )
    assert result.winner.recipe.recipe_id == defaults[0].recipe_id
    assert result.root_unchanged
    assert env.snapshot_hash() == root_hash
