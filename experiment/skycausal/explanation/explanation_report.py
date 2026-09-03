"""Deterministic Markdown rendering for explanation artifacts."""

from __future__ import annotations

from experiment.skycausal.explanation.mechanism_trace import (
    CounterfactualExplanationResult,
)


def render_explanation_markdown(
    result: CounterfactualExplanationResult,
) -> str:
    lines = [
        f"# Counterfactual Explanation: {result.explanation_type}",
        "",
        "## Decision Context",
        "",
        f"- Context: `{result.context_id}`",
        f"- Snapshot: `{result.snapshot_hash}`",
        f"- Tape: `{result.tape_hash}`",
        f"- Explanation ID: `{result.explanation_id}`",
        "",
        "## Actual Action",
        "",
        "```json",
        _compact(result.actual_action),
        "```",
        "",
        "## Counterfactual Outcomes",
        "",
        f"- Actual terminal outcome: `{result.actual_outcome}`",
        f"- Best alternative: `{result.best_alternative_id}`",
        f"- Actual advantage: `{result.actual_advantage}`",
        f"- Decision regret: `{result.decision_regret}`",
        "",
        "| Alternative | Terminal outcome |",
        "|---|---:|",
    ]
    for identifier, outcome in result.alternative_outcomes.items():
        lines.append(f"| `{identifier}` | {outcome} |")
    lines.extend(
        [
            "",
            "## First Divergence",
            "",
            f"- Relative step: `{result.first_divergence_step}`",
            "",
            "## Mechanism Trace",
            "",
            "| Metric | Actual | Counterfactual | Delta | Peak step | First change |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    traces = sorted(
        result.mechanism_traces,
        key=lambda item: (
            -abs(item.delta),
            item.metric_name,
        ),
    )
    for trace in traces:
        lines.append(
            f"| `{trace.metric_name}` | {trace.actual_value:.6g} | "
            f"{trace.counterfactual_value:.6g} | {trace.delta:.6g} | "
            f"{trace.comparison_step} | {trace.first_divergence_step} |"
        )
    lines.extend(
        [
            "",
            "## Evidence Provenance",
            "",
            f"- Same snapshot: `{result.provenance.get('same_snapshot')}`",
            "- Same runtime context: "
            f"`{result.provenance.get('same_runtime_context')}`",
            "- Same ExogenousTape: "
            f"`{result.provenance.get('same_exogenous_tape')}`",
            f"- Root unchanged: `{result.provenance.get('root_unchanged')}`",
            "- Alternatives evaluated: "
            f"`{result.provenance.get('alternative_count')}`",
            "- Simulated physical steps: "
            f"`{result.provenance.get('simulated_physical_steps')}`",
            "",
            "This report describes a controlled paired simulator "
            "counterfactual. It does not identify observational mediation "
            "effects or a complete causal graph.",
            "",
        ]
    )
    return "\n".join(lines)


def _compact(value) -> str:
    import json

    return json.dumps(
        value,
        allow_nan=False,
        indent=2,
        sort_keys=True,
    )
