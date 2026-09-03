"""Frozen multi-workload pilot definitions for Phase 5A."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from experiment.skycausal.solver_recipe import canonical_hash


WORKLOAD_SCHEMA_VERSION = "skycausal.phase5-workload.v1"


@dataclass(frozen=True)
class Phase5WorkloadSpec:
    workload_id: str
    scale: str
    family: str
    split: str
    config: dict[str, Any]
    terminal_max_steps: int
    schema_version: str = WORKLOAD_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != WORKLOAD_SCHEMA_VERSION:
            raise ValueError("unsupported Phase 5 workload schema")
        if self.scale not in {"small", "medium", "large_pilot"}:
            raise ValueError("unsupported workload scale")
        if self.split not in {"calibration", "validation", "test"}:
            raise ValueError("unsupported workload split")
        object.__setattr__(self, "config", deepcopy(self.config))
        object.__setattr__(
            self,
            "terminal_max_steps",
            int(self.terminal_max_steps),
        )

    @property
    def workload_hash(self) -> str:
        return canonical_hash(self.config)

    @property
    def job_count(self) -> int:
        return len(self.config["jobs"]["job_list"])

    @property
    def machine_count(self) -> int:
        return len(self.config["topology"]["machines"])

    @property
    def agv_count(self) -> int:
        return len(self.config["agvs"])

    def identity_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "workload_id": self.workload_id,
            "workload_hash": self.workload_hash,
            "scale": self.scale,
            "family": self.family,
            "split": self.split,
            "job_count": self.job_count,
            "machine_count": self.machine_count,
            "agv_count": self.agv_count,
            "terminal_max_steps": self.terminal_max_steps,
        }


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _small(repo_root: Path) -> dict[str, Any]:
    config = _load(
        repo_root / "dataset/minimal/factory/tiny_online.json"
    )
    config["id"] = "phase5-small-sparse"
    config["name"] = "Phase 5 Small Sparse"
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
    config["simulation_control"]["max_steps"] = 160
    return config


def _medium(repo_root: Path) -> dict[str, Any]:
    config = _load(
        repo_root
        / "experiment/skycausal/protocols/phase3_multi_factory_v0.json"
    )
    config["id"] = "phase5-medium-balanced"
    config["name"] = "Phase 5 Medium Balanced"
    config["simulation_control"]["max_steps"] = 200
    return config


def _large_pilot(repo_root: Path) -> dict[str, Any]:
    config = _medium(repo_root)
    config["id"] = "phase5-large-corridor-pilot"
    config["name"] = "Phase 5 Large Corridor Pilot"
    config["topology"]["zones"] = [
        {
            "id": "wall-north",
            "type": "obstacle",
            "area": {"x": 5, "y": 0, "w": 1, "h": 5},
        },
        {
            "id": "wall-south",
            "type": "obstacle",
            "area": {"x": 5, "y": 6, "w": 1, "h": 6},
        },
    ]
    config["agvs"].extend(
        [
            {
                "id": 2,
                "name": "AGV 2",
                "initialLocation": [2, 6],
                "velocity": 1.0,
                "capacity": 1,
                "status": "IDLE",
            },
            {
                "id": 3,
                "name": "AGV 3",
                "initialLocation": [9, 6],
                "velocity": 1.0,
                "capacity": 1,
                "status": "IDLE",
            },
        ]
    )
    base_jobs = deepcopy(config["jobs"]["job_list"])
    for offset, source in enumerate(base_jobs, start=len(base_jobs)):
        copied = deepcopy(source)
        copied["job_id"] = offset
        copied["name"] = f"Corridor Job {offset}"
        copied["priority"] = 2 if offset % 2 else 1
        copied["due_time"] = 140
        config["jobs"]["job_list"].append(copied)
    config["simulation_control"]["max_steps"] = 256
    return config


def phase5_workloads(repo_root: Path) -> tuple[Phase5WorkloadSpec, ...]:
    return (
        Phase5WorkloadSpec(
            workload_id="workload-small-sparse",
            scale="small",
            family="sparse-single-job",
            split="calibration",
            config=_small(repo_root),
            terminal_max_steps=160,
        ),
        Phase5WorkloadSpec(
            workload_id="workload-medium-balanced",
            scale="medium",
            family="balanced-three-job",
            split="validation",
            config=_medium(repo_root),
            terminal_max_steps=200,
        ),
        Phase5WorkloadSpec(
            workload_id="workload-large-corridor-pilot",
            scale="large_pilot",
            family="corridor-six-job",
            split="test",
            config=_large_pilot(repo_root),
            terminal_max_steps=256,
        ),
    )
