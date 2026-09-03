"""External MAPF solver manifest integration tests.

Validates that the nine external MAPF algorithms from the SkyEngine-MAPF
repository are correctly registered through the manifest catalog, mirroring
the FJSP manifest contract in test_phase2_solver_catalog.py.

Provenance: image digests are the locally built image IDs recorded on
2026-08-26; classical variants share one image and select the backend via
MAPF_BACKEND (see SkyEngine-MAPF docker-compose.yaml).
"""

from pathlib import Path

from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_manifest import SolverManifest

MANIFEST_DIR = (
    Path(__file__).resolve().parents[2]
    / "experiment"
    / "skycausal"
    / "manifests"
    / "mapf"
)

CLASSICAL_IMAGE = (
    "sha256:35a1600badd25ec60dd592819afc692ece3b6259c22dc1de417c308c51ae5c24"
)
LACAM_IMAGE = (
    "sha256:6dee176f0c9397cd08824cc63b05d9535311e3df2a25b2dec712093cb70ec8a8"
)
PIBT_IMAGE = (
    "sha256:066d647bb7fd31ea9c63e1ce5b21085bb5dd109a50f9bc6b11bbd64d0b950141"
)

EXPECTED_MANIFESTS = {
    "mapf.eecbs": ("eecbs", "http://eecbs:8001", CLASSICAL_IMAGE),
    "mapf.pbs": ("pbs", "http://pbs:8001", CLASSICAL_IMAGE),
    "mapf.lns2": ("mapf_lns2", "http://mapf-lns2:8001", CLASSICAL_IMAGE),
    "mapf.lacam3": ("lacam3", "http://lacam3:8001", CLASSICAL_IMAGE),
    "mapf.rhcr_style_pbs": (
        "rhcr_style_pbs",
        "http://rhcr-style-pbs:8001",
        CLASSICAL_IMAGE,
    ),
    "mapf.cbsh2_rtc": ("cbsh2_rtc", "http://cbsh2-rtc:8001", CLASSICAL_IMAGE),
    "mapf.lg_lacam": ("lg_lacam", "http://lg-lacam:8001", CLASSICAL_IMAGE),
    "mapf.lacam": ("lacam", "http://lacam:8001", LACAM_IMAGE),
    "mapf.pibt": ("pibt", "http://pibt:8001", PIBT_IMAGE),
}

RUNTIME_MAPF_IDS = {
    "mapf.astar",
    "mapf.http",
    "mapf.liveness_guard",
    "mapf.reservation_astar",
    "mapf.rolling_mapf_http",
}


def test_all_external_mapf_algorithms_are_registered():
    catalog = SolverCatalog.load_directory(MANIFEST_DIR, domain="mapf")
    assert set(catalog.solver_ids) == set(EXPECTED_MANIFESTS)


def test_manifest_fields_are_consistent_and_valid():
    catalog = SolverCatalog.load_directory(MANIFEST_DIR, domain="mapf")
    for solver_id, (algorithm, url, digest) in EXPECTED_MANIFESTS.items():
        manifest = catalog.get(solver_id)
        assert isinstance(manifest, SolverManifest)
        assert manifest.algorithm == algorithm
        assert manifest.service_url == url
        assert manifest.image_digest == digest
        assert manifest.solver_version == digest
        assert manifest.admission_tier == "shadow"
        # every default config must satisfy its own schema, and the
        # default budget must lie inside the declared range
        manifest.validate_config(manifest.default_config)
        manifest.validate_budget(manifest.min_budget_ms)
        manifest.validate_budget(manifest.max_budget_ms)


def test_service_urls_are_unique_per_algorithm():
    catalog = SolverCatalog.load_directory(MANIFEST_DIR, domain="mapf")
    urls = [catalog.get(sid).service_url for sid in catalog.solver_ids]
    assert len(urls) == len(set(urls))


def test_combined_catalog_has_no_id_collisions():
    combined = SolverCatalog.load_complete(MANIFEST_DIR, domain="mapf")
    ids = list(combined.solver_ids)
    assert len(ids) == len(set(ids))
    assert RUNTIME_MAPF_IDS.issubset(set(ids))
    assert set(EXPECTED_MANIFESTS).issubset(set(ids))


def test_manifest_capabilities_map_conservatively():
    catalog = SolverCatalog.load_directory(MANIFEST_DIR, domain="mapf")
    for solver_id in EXPECTED_MANIFESTS:
        capability = catalog.capability(solver_id)
        assert capability.domain.value == "MAPF"
        # rolling session services expose no warm start and no incremental
        # continuation; time budgets are bounded by the manifest range
        assert capability.supports_warm_start is False
        assert capability.incremental is False
        assert capability.supports_time_budget is True


def test_manifests_instantiate_rolling_route_solver():
    """manifest.service_url + default_config must drive the rolling bridge."""
    from sky_executor.grid_factory.factory.Component.RouteSolver.http_solver.http_route_solver import (
        RollingMAPFHTTPRouteSolver,
    )

    catalog = SolverCatalog.load_directory(MANIFEST_DIR, domain="mapf")
    for solver_id in EXPECTED_MANIFESTS:
        manifest = catalog.get(solver_id)
        config = dict(manifest.default_config)
        config.pop("keep_shorter_cached_plan", None)
        config.pop("grid_encoding", None)
        solver = RollingMAPFHTTPRouteSolver(
            service_url=manifest.service_url,
            **config,
        )
        assert solver.service_url == manifest.service_url.rstrip("/")
