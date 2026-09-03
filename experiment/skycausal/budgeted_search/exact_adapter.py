"""Exact oracle adapter with Phase 5C accounting."""

from __future__ import annotations

from time import perf_counter

from experiment.skycausal.budgeted_search.search_interface import (
    BackendSearchMixin,
    SearchAccumulator,
    flat_tree_artifact,
    make_result,
)


class ExactSearchAdapter(BackendSearchMixin):
    method = "exact"

    def search_backend(self, backend, *, budget, seed):
        started = perf_counter()
        accumulator = SearchAccumulator()
        for path in backend.paths():
            if not accumulator.evaluate(
                backend,
                path,
                budget=budget,
            ):
                raise ValueError(
                    "Exact adapter budget cannot evaluate every path"
                )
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
            diagnostics={"oracle": True},
        )
        return result, artifact
