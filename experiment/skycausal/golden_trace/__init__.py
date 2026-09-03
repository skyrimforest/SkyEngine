"""Golden-trace collection package (pre-registered 2026-08-26)."""

from experiment.skycausal.golden_trace.collector import (
    GoldenTraceController,
    SamplerMode,
)
from experiment.skycausal.golden_trace.pool import (
    golden_trace_round1_recipes,
    golden_trace_external_gates,
)

__all__ = [
    "GoldenTraceController",
    "SamplerMode",
    "golden_trace_round1_recipes",
    "golden_trace_external_gates",
]
