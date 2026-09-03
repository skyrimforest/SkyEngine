import json

import pytest

from experiment.skycausal.solver_recipe import (
    ResearchCandidateAllowlist,
    SolverRecipe,
)


def test_solver_recipe_serialization_and_hash_ignore_config_order():
    first = SolverRecipe(
        recipe_id="recipe.hash_contract",
        fjsp_solver_id="fjsp.greedy",
        assigner_solver_id="assigner.nearest",
        mapf_solver_id="mapf.reservation_astar",
        fjsp_config={"priority_rule": "SPT", "nested": {"b": 2, "a": 1}},
        mapf_config={"seed": 42, "max_time": 128},
    )
    second = SolverRecipe(
        recipe_id="recipe.hash_contract",
        fjsp_solver_id="fjsp.greedy",
        assigner_solver_id="assigner.nearest",
        mapf_solver_id="mapf.reservation_astar",
        fjsp_config={"nested": {"a": 1, "b": 2}, "priority_rule": "SPT"},
        mapf_config={"max_time": 128, "seed": 42},
    )

    assert first == second
    assert first.recipe_hash == second.recipe_hash
    assert hash(first) == hash(second)
    assert SolverRecipe.from_dict(json.loads(first.to_json())) == first
    assert "0x" not in first.to_json()


def test_solver_recipe_config_is_deeply_immutable():
    source = {"nested": {"items": [1, 2]}}
    recipe = SolverRecipe(
        "recipe.immutable",
        "fjsp.greedy",
        "assigner.nearest",
        "mapf.reservation_astar",
        fjsp_config=source,
    )
    source["nested"]["items"].append(3)

    assert recipe.to_dict()["fjsp_config"] == {
        "nested": {"items": [1, 2]}
    }
    with pytest.raises(TypeError):
        recipe.fjsp_config["new"] = True


def test_phase3_allowlist_is_small_controlled_and_contains_baseline():
    allowlist = ResearchCandidateAllowlist.phase3_default()

    assert 6 <= len(allowlist.recipes) <= 12
    assert allowlist.recipes[0].recipe_id == (
        "recipe.greedy_nearest_resastar"
    )
    assert all(
        recipe.fjsp_solver_id == "fjsp.greedy"
        for recipe in allowlist.recipes
    )
    assert len({recipe.recipe_hash for recipe in allowlist.recipes}) == len(
        allowlist.recipes
    )
