import json
from copy import deepcopy
from pathlib import Path

from sim_server import create_env_from_config
from sky_executor.grid_factory.factory.Component.RouteSolver.reservation_astar_solver import (
    ReservationAStarRouteSolver,
)


MINIMAL_CONFIG = (
    Path(__file__).parents[2]
    / "dataset"
    / "minimal"
    / "factory"
    / "tiny_online.json"
)


def test_factory_coordinates_share_pogema_internal_frame():
    with MINIMAL_CONFIG.open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    original = deepcopy(config)

    env = create_env_from_config(config, mapf_algorithm="astar")
    env.reset()
    pogema = env.pogema_env
    radius = pogema.grid_config.obs_radius

    assert tuple(pogema.grid.positions_xy[0]) == (2 + radius, 2 + radius)
    assert [tuple(machine.location) for machine in pogema.machines] == [
        (8 + radius, 3 + radius),
        (8 + radius, 8 + radius),
    ]
    assert config == original

    start = tuple(pogema.grid.positions_xy[0])
    goal = tuple(pogema.machines[0].location)
    obstacles = pogema.grid.obstacles
    assert int(obstacles[goal]) == 0
    assert (
        ReservationAStarRouteSolver._shortest_distance(
            obstacles,
            start,
            goal,
        )
        < obstacles.size
    )
