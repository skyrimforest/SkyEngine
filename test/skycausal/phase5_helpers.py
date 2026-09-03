import json
from pathlib import Path

from experiment.skycausal.counterfactual_evaluation import RecipeRuntime
from experiment.skycausal.explanation import (
    CounterfactualAlternativeGenerator,
)
from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.sequential.transition import TransitionEngine
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import ResearchCandidateAllowlist
from sky_executor.grid_factory.factory.env_builder import (
    create_env_from_config,
)
from test.skycausal.phase3_helpers import processing_tape


def make_phase5_env():
    path = (
        Path(__file__).resolve().parents[2]
        / "dataset/minimal/factory/tiny_online.json"
    )
    config = json.loads(path.read_text(encoding="utf-8"))
    config["id"] = "phase5-two-agv-explanation"
    config["agvs"].append(
        {
            "id": 1,
            "name": "AGV 1",
            "initialLocation": [2, 9],
            "velocity": 1.0,
            "capacity": 1,
            "status": "IDLE",
        }
    )
    env = create_env_from_config(
        config,
        mapf_algorithm="reservation_astar",
    )
    env.reset(seed=42)
    return env


def phase5_context():
    env = make_phase5_env()
    catalog = SolverCatalog.from_runtime_factories()
    recipes = ResearchCandidateAllowlist.phase3_default().recipes
    active = next(
        item
        for item in recipes
        if item.recipe_id == "recipe.greedy_nearest_liveness"
    )
    runtime = RecipeRuntime(active, catalog=catalog)
    tape = processing_tape(env)
    root = SearchNodeState(
        env_snapshot=env.export_snapshot(),
        active_recipe=active,
        runtime_snapshot=runtime.export_snapshot(),
        tape_hash=tape.digest,
        tape_offset=0,
        physical_step=0,
        search_depth=0,
    )
    engine = TransitionEngine(env_template=env, catalog=catalog)
    generator = CounterfactualAlternativeGenerator(
        env_template=env,
        catalog=catalog,
    )
    assignment_node = None
    route_node = None
    node = root
    for _ in range(20):
        if (
            assignment_node is None
            and generator.assignment_alternatives(node)
        ):
            assignment_node = node
        if (
            route_node is None
            and generator.route_alternatives(node)
        ):
            route_node = node
        if assignment_node is not None and route_node is not None:
            break
        transition = engine.transition(
            node,
            OrchestrationAction.keep(),
            execution_steps=1,
            exogenous_tape=tape,
        )
        assert transition.child_state is not None
        node = transition.child_state
    assert assignment_node is not None
    assert route_node is not None
    return {
        "env": env,
        "catalog": catalog,
        "recipes": recipes,
        "active": active,
        "tape": tape,
        "root": root,
        "assignment_node": assignment_node,
        "route_node": route_node,
    }
