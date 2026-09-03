from types import SimpleNamespace

from experiment.skycausal.candidate_admission import (
    CandidateAdmissionPolicy,
    CandidateStateContext,
)
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import SolverRecipe
from sky_executor.grid_factory.factory.Component.solver_protocol import (
    SolverDomain,
)


ROLLOUT = SimpleNamespace(
    until_terminal=False,
    horizon_steps=20,
    max_steps=100,
)


def _recipe(
    recipe_id="recipe.test",
    fjsp="fjsp.greedy",
    assigner="assigner.nearest",
    mapf="mapf.reservation_astar",
):
    return SolverRecipe(recipe_id, fjsp, assigner, mapf)


def test_safe_local_recipe_is_admitted_from_catalog_capabilities():
    result = CandidateAdmissionPolicy().check(
        _recipe(),
        state_context=CandidateStateContext(root_step=5),
        rollout_config=ROLLOUT,
        catalog=SolverCatalog.from_runtime_factories(),
    )

    assert result.admitted
    assert result.reasons == []
    assert set(result.diagnostics["solvers"]) == {
        "fjsp.greedy",
        "assigner.nearest",
        "mapf.reservation_astar",
    }


def test_unsafe_solvers_fail_closed_with_explicit_reasons():
    catalog = SolverCatalog.from_runtime_factories()
    policy = CandidateAdmissionPolicy()
    for recipe, expected in (
        (
            _recipe("recipe.bad_fjsp", fjsp="fjsp.http"),
            "remote shared solver state",
        ),
        (
            _recipe("recipe.bad_assigner", assigner="assigner.nn"),
            "model artifact",
        ),
        (
            _recipe("recipe.bad_mapf", mapf="mapf.http"),
            "remote session",
        ),
    ):
        result = policy.check(
            recipe,
            state_context=CandidateStateContext(root_step=0),
            rollout_config=ROLLOUT,
            catalog=catalog,
        )
        assert not result.admitted
        assert expected in " ".join(result.reasons)


def test_active_dynamic_condition_is_checked_by_solver_domain():
    result = CandidateAdmissionPolicy().check(
        _recipe(),
        state_context=CandidateStateContext(
            root_step=9,
            active_dynamic_domains=frozenset({SolverDomain.FJSP}),
        ),
        rollout_config=ROLLOUT,
        catalog=SolverCatalog.from_runtime_factories(),
    )

    assert not result.admitted
    assert any(
        "active FJSP dynamic condition is unsupported" in reason
        for reason in result.reasons
    )
