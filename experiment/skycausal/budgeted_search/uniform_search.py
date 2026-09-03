"""Deterministic round-robin allocation over first actions."""

from __future__ import annotations

from collections import deque
from time import perf_counter

from experiment.skycausal.budgeted_search.search_interface import (
    BackendSearchMixin,
    SearchAccumulator,
    flat_tree_artifact,
    make_result,
    wall_clock_exhausted,
)


class UniformSearch(BackendSearchMixin):
    method = "uniform"

    def search_backend(self, backend, *, budget, seed):
        started = perf_counter()
        queues = {
            action_id: deque(backend.paths_for_first_action(action_id))
            for action_id in backend.root_action_ids()
        }
        accumulator = SearchAccumulator()
        stopped = False
        while queues and not stopped:
            progressed = False
            for action_id in tuple(sorted(queues)):
                queue = queues[action_id]
                if not queue:
                    del queues[action_id]
                    continue
                if wall_clock_exhausted(budget, started):
                    stopped = True
                    break
                if not accumulator.evaluate(
                    backend,
                    queue[0],
                    budget=budget,
                ):
                    stopped = True
                    break
                queue.popleft()
                progressed = True
                if not queue:
                    del queues[action_id]
            if not progressed:
                break
        artifact = flat_tree_artifact(
            method=self.method,
            backend=backend,
            seed=0,
            evaluations=accumulator.evaluated,
        )
        result = make_result(
            method=self.method,
            backend=backend,
            accumulator=accumulator,
            artifact=artifact,
            started=started,
            diagnostics={
                "allocation": "round_robin_first_action",
                "canonical_action_order": True,
            },
        )
        return result, artifact
