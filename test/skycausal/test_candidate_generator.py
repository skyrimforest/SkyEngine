from experiment.skycausal.candidate_admission import (
    CandidateAdmissionPolicy,
    CandidateGenerator,
    CandidateStateContext,
)
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import ResearchCandidateAllowlist


class RolloutFixture:
    until_terminal = False
    horizon_steps = 20
    max_steps = 100


def test_generator_filters_allowlist_without_running_solver_or_cartesian_product():
    allowlist = ResearchCandidateAllowlist.phase3_default()
    generator = CandidateGenerator(allowlist)

    recipes = generator.generate(
        CandidateStateContext(root_step=0),
        catalog=SolverCatalog.from_runtime_factories(),
        policy=CandidateAdmissionPolicy(),
        rollout_config=RolloutFixture(),
    )

    assert tuple(recipes) == allowlist.recipes
    assert len(recipes) == 8
    assert all(result.admitted for result in generator.last_results)


def test_generator_records_fail_closed_rejections():
    generator = CandidateGenerator()
    context = CandidateStateContext.from_env(
        type(
            "EnvFixture",
            (),
            {
                "env_timeline": 3,
                "pogema_env": type(
                    "PEnvFixture",
                    (),
                    {
                        "machines": [
                            type("Machine", (), {"status": "DOWN"})()
                        ],
                        "agv_status": ["OK"],
                    },
                )(),
                "exception_injector": type(
                    "InjectorFixture",
                    (),
                    {"_active_obstacles": {}},
                )(),
            },
        )()
    )

    recipes = generator.generate(
        context,
        catalog=SolverCatalog.from_runtime_factories(),
        policy=CandidateAdmissionPolicy(),
        rollout_config=RolloutFixture(),
    )

    assert recipes == []
    assert len(generator.last_results) == 8
    assert all(not result.admitted for result in generator.last_results)
