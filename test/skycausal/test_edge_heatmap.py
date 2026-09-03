from experiment.skycausal.monitoring.traffic_heatmap import (
    executed_traffic_heatmap,
)
from test.skycausal.phase4e_helpers import monitoring_window, state_sample


def test_edge_heatmap_counts_executed_directed_moves_only():
    window = monitoring_window(
        (
            state_sample(0, positions=((1, 1), (3, 1))),
            state_sample(1, positions=((2, 1), (3, 1))),
            state_sample(2, positions=((1, 1), (3, 2))),
        )
    )

    heatmap = executed_traffic_heatmap(window, directed=True)

    assert heatmap.total_moves == 3
    assert heatmap.edge_count == {
        "1,1->2,1": 1,
        "2,1->1,1": 1,
        "3,1->3,2": 1,
    }
    assert heatmap.node_count == {
        "1,1": 1,
        "2,1": 1,
        "3,2": 1,
    }
