"""Catalog metadata derived from the three existing SkyEngine factories."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import inspect
from pathlib import Path
from typing import Any

from sky_executor.grid_factory.factory.Component.solver_protocol import (
    LegacySolverAdapter,
    SolverCapability,
    SolverDomain,
)


def _capability(
    domain: SolverDomain,
    *,
    online: bool = True,
    deterministic: bool = True,
    supports_dynamic_failure: bool = True,
    supports_warm_start: bool = False,
    supports_time_budget: bool = False,
    stateful: bool = False,
    snapshot_compatible: bool = True,
    incremental: bool = True,
    supports_replan: bool = False,
    mutates_observation: bool = False,
    uses_global_rng: bool = False,
    fallback_solver: str | None = None,
) -> SolverCapability:
    return SolverCapability(
        domain=domain,
        online=online,
        deterministic=deterministic,
        supports_dynamic_failure=supports_dynamic_failure,
        supports_warm_start=supports_warm_start,
        supports_time_budget=supports_time_budget,
        stateful=stateful,
        snapshot_compatible=snapshot_compatible,
        incremental=incremental,
        supports_replan=supports_replan,
        mutates_observation=mutates_observation,
        uses_global_rng=uses_global_rng,
        fallback_solver=fallback_solver,
    )


_RUNTIME_CAPABILITIES = {
    SolverDomain.FJSP: {
        "greedy": _capability(
            SolverDomain.FJSP,
            supports_dynamic_failure=False,
            stateful=True,
            incremental=False,
        ),
        "http": _capability(
            SolverDomain.FJSP,
            deterministic=False,
            supports_dynamic_failure=False,
            stateful=True,
            snapshot_compatible=False,
            incremental=False,
        ),
        "online_fjsp": _capability(
            SolverDomain.FJSP,
            deterministic=False,
            supports_time_budget=True,
            stateful=True,
            incremental=True,
            supports_replan=True,
        ),
    },
    SolverDomain.ASSIGNER: {
        "adaptive_coupling": _capability(
            SolverDomain.ASSIGNER,
            fallback_solver="internal.greedy_match",
        ),
        "coupling_hungarian": _capability(
            SolverDomain.ASSIGNER,
            fallback_solver="internal.greedy_match",
        ),
        "fifo": _capability(SolverDomain.ASSIGNER),
        "greedy": _capability(SolverDomain.ASSIGNER),
        "hungarian": _capability(
            SolverDomain.ASSIGNER,
            fallback_solver="internal.greedy_match",
        ),
        "least_congestion": _capability(SolverDomain.ASSIGNER),
        "load_balance": _capability(SolverDomain.ASSIGNER),
        "nearest": _capability(SolverDomain.ASSIGNER),
        "nn": _capability(
            SolverDomain.ASSIGNER,
            deterministic=False,
            supports_dynamic_failure=False,
            stateful=True,
            snapshot_compatible=False,
            uses_global_rng=True,
        ),
        "random": _capability(
            SolverDomain.ASSIGNER,
            deterministic=False,
            supports_dynamic_failure=False,
            stateful=True,
        ),
        "sjt": _capability(SolverDomain.ASSIGNER),
        "urgency": _capability(SolverDomain.ASSIGNER),
    },
    SolverDomain.MAPF: {
        "astar": _capability(
            SolverDomain.MAPF,
            deterministic=False,
            supports_dynamic_failure=False,
            stateful=True,
        ),
        "http": _capability(
            SolverDomain.MAPF,
            deterministic=False,
            supports_dynamic_failure=False,
            stateful=True,
            snapshot_compatible=False,
        ),
        "liveness_guard": _capability(
            SolverDomain.MAPF,
            deterministic=False,
            stateful=True,
            fallback_solver="mapf.reservation_astar",
        ),
        "reservation_astar": _capability(
            SolverDomain.MAPF,
            stateful=True,
            fallback_solver="internal.pibt_step",
        ),
        "rolling_mapf_http": _capability(
            SolverDomain.MAPF,
            deterministic=False,
            supports_dynamic_failure=False,
            supports_time_budget=True,
            stateful=True,
            supports_replan=True,
            fallback_solver="internal.wait_and_replan",
        ),
    },
}


@dataclass(frozen=True)
class RuntimeSolverEntry:
    """One instantiable class already registered in a SkyEngine factory."""

    solver_id: str
    factory_name: str
    solver_class: type
    capability_metadata: SolverCapability
    source_path: str
    initialization_parameters: tuple[str, ...]
    required_packages: tuple[str, ...] = ()

    @property
    def domain(self) -> str:
        return self.capability_metadata.domain.value

    def capability(self) -> SolverCapability:
        return self.capability_metadata

    @property
    def instantiable(self) -> bool:
        return True

    @property
    def runtime_available(self) -> bool:
        return all(
            importlib.util.find_spec(package) is not None
            for package in self.required_packages
        )

    @property
    def unavailable_reason(self) -> str | None:
        missing = [
            package
            for package in self.required_packages
            if importlib.util.find_spec(package) is None
        ]
        if not missing:
            return None
        return "missing optional packages: " + ", ".join(missing)

    def create(self, **kwargs: Any) -> LegacySolverAdapter:
        return LegacySolverAdapter(
            solver_id=self.solver_id,
            solver=self.solver_class(**kwargs),
            capability=self.capability_metadata,
            factory=self.solver_class,
            init_kwargs=kwargs,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "solver_id": self.solver_id,
            "factory_name": self.factory_name,
            "implementation": (
                f"{self.solver_class.__module__}."
                f"{self.solver_class.__qualname__}"
            ),
            "source_path": self.source_path,
            "initialization_parameters": list(
                self.initialization_parameters
            ),
            "instantiable": self.instantiable,
            "runtime_available": self.runtime_available,
            "unavailable_reason": self.unavailable_reason,
            "required_packages": list(self.required_packages),
            "capability": self.capability_metadata.to_dict(),
        }


def _source_path(solver_class: type) -> str:
    source = inspect.getsourcefile(solver_class)
    if source is None:
        return "<unknown>"
    path = Path(source).resolve()
    root = Path(__file__).resolve().parents[2]
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _initialization_parameters(solver_class: type) -> tuple[str, ...]:
    signature = inspect.signature(solver_class)
    return tuple(
        name
        for name, parameter in signature.parameters.items()
        if parameter.kind
        not in {
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        }
    )


def runtime_solver_entries() -> tuple[RuntimeSolverEntry, ...]:
    """Build catalog entries from, and verify, the authoritative factories."""

    from sky_executor.grid_factory.factory.Component.Assigner.assigner_factory import (
        AssignerFactory,
    )
    from sky_executor.grid_factory.factory.Component.JobSolver.job_solver_factory import (
        JobSolverFactory,
    )
    from sky_executor.grid_factory.factory.Component.RouteSolver.route_solver_factory import (
        RouteSolverFactory,
    )

    factories = (
        (SolverDomain.FJSP, "fjsp", JobSolverFactory),
        (SolverDomain.ASSIGNER, "assigner", AssignerFactory),
        (SolverDomain.MAPF, "mapf", RouteSolverFactory),
    )
    entries = []
    for domain, prefix, factory in factories:
        registered = set(factory.available())
        declared = set(_RUNTIME_CAPABILITIES[domain])
        if registered != declared:
            missing = sorted(registered - declared)
            stale = sorted(declared - registered)
            raise RuntimeError(
                f"{domain.value} capability metadata is incomplete; "
                f"missing={missing}, stale={stale}"
            )
        for name in sorted(registered):
            solver_class = factory._registry[name]
            entries.append(
                RuntimeSolverEntry(
                    solver_id=f"{prefix}.{name}",
                    factory_name=name,
                    solver_class=solver_class,
                    capability_metadata=(
                        _RUNTIME_CAPABILITIES[domain][name]
                    ),
                    source_path=_source_path(solver_class),
                    initialization_parameters=(
                        _initialization_parameters(solver_class)
                    ),
                    required_packages=(
                        ("torch",)
                        if domain is SolverDomain.ASSIGNER
                        and name == "nn"
                        else ()
                    ),
                )
            )
    return tuple(entries)


def manifest_capability(manifest: Any) -> SolverCapability:
    """Conservatively map an admitted external manifest to Phase 2 fields."""

    domain = SolverDomain(str(manifest.domain).upper())
    capabilities = set(manifest.capabilities)
    return _capability(
        domain,
        deterministic=False,
        supports_dynamic_failure=True,
        supports_warm_start="import_warm_start" in capabilities,
        supports_time_budget=True,
        stateful=False,
        snapshot_compatible=True,
        incremental="continue_run" in capabilities,
        supports_replan=True,
        uses_global_rng=str(manifest.algorithm).lower() in {"de", "pso"},
    )
