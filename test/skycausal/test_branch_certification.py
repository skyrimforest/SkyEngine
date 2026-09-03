from experiment.skycausal.counterfactual_evaluation import (
    BranchCertifier,
    RecipeRuntime,
)
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import (
    ResearchCandidateAllowlist,
)
from sky_executor.grid_factory.factory.Component.solver_protocol import (
    SolverStatus,
)
from test.skycausal.phase3_helpers import make_tiny_online_env


def test_branch_certification_probes_all_solvers_without_mutating_clone():
    env = make_tiny_online_env()
    root_snapshot = env.export_snapshot()
    recipe = ResearchCandidateAllowlist.phase3_default().recipes[0]

    certification = BranchCertifier().certify(
        env_template=env,
        root_snapshot=root_snapshot,
        recipe=recipe,
        catalog=SolverCatalog.from_runtime_factories(),
    )

    assert certification.certified
    assert certification.status is SolverStatus.SUCCESS
    assert certification.reasons == []
    assert (
        certification.diagnostics["initial_snapshot_hash"]
        == certification.diagnostics["final_snapshot_hash"]
    )
    assert {
        item["status"]
        for item in certification.diagnostics["solver_results"].values()
    } == {"SUCCESS"}


def test_branch_certification_rejects_illegal_mapf_action():
    class IllegalActionRuntime(RecipeRuntime):
        def decide(self, observation):
            decision = super().decide(observation)
            action_count = len(observation["agent_observation"])
            decision.mapf_result.decision = [99] * action_count
            decision.actions["agent_actions"] = [99] * action_count
            return decision

    env = make_tiny_online_env()
    recipe = ResearchCandidateAllowlist.phase3_default().recipes[0]
    certification = BranchCertifier(
        runtime_factory=IllegalActionRuntime
    ).certify(
        env_template=env,
        root_snapshot=env.export_snapshot(),
        recipe=recipe,
        catalog=SolverCatalog.from_runtime_factories(),
    )

    assert not certification.certified
    assert certification.status is SolverStatus.SUCCESS
    assert any(
        "outside the action space" in reason
        for reason in certification.reasons
    )
