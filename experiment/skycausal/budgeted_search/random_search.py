"""Explicit-local-RNG random complete-path allocation baseline."""

from __future__ import annotations

import random
from time import perf_counter

from experiment.skycausal.budgeted_search.search_interface import (
    BackendSearchMixin,
    SearchAccumulator,
    flat_tree_artifact,
    make_result,
    wall_clock_exhausted,
)


class RandomSearch(BackendSearchMixin):
    method = "random"

    def search_backend(self, backend, *, budget, seed):
        started = perf_counter()
        rng = random.Random(int(seed))
        paths = list(backend.paths())
        if (
            budget.max_rollouts is None
            or budget.max_rollouts < backend.path_count
        ):
            rng.shuffle(paths)
        accumulator = SearchAccumulator()
        for path in paths:
            if wall_clock_exhausted(budget, started):
                break
            if not accumulator.evaluate(
                backend,
                path,
                budget=budget,
            ):
                break
        artifact = flat_tree_artifact(
            method=self.method,
            backend=backend,
            seed=seed,
            evaluations=accumulator.evaluated,
        )
        result = make_result(
            method=self.method,
            backend=backend,
            accumulator=accumulator,
            artifact=artifact,
            started=started,
            diagnostics={"rng": "random.Random"},
        )
        return result, artifact
