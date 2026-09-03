import math

import pytest

from experiment.skycausal.monitoring.traffic_heatmap import (
    TrafficHeatmap,
    route_concentration_metrics,
)


def test_route_concentration_uses_edge_shares():
    heatmap = TrafficHeatmap(
        start_step=0,
        end_step=10,
        directed=True,
        node_count={},
        edge_count={"a->b": 3, "b->c": 1},
        occupancy_count={},
        total_moves=4,
    )

    metrics = route_concentration_metrics(heatmap)

    assert metrics["maximum_edge_share"] == 0.75
    assert metrics["edge_hhi"] == pytest.approx(0.625)
    assert metrics["path_entropy"] == pytest.approx(
        -(0.75 * math.log(0.75) + 0.25 * math.log(0.25))
    )
    assert 0 < metrics["normalized_path_entropy"] < 1
