"""Generate paper table T3 (golden-trace summary) from the round-1 manifest.

Outputs (under <collection>/paper_tables/):
    golden_summary.md   human-readable summary
    tab_golden.tex      LaTeX table body (paper-ready)
    golden_summary.csv  machine-readable per-spec reference values
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COLLECTION = (
    REPO_ROOT
    / "experiment/skycausal/results/golden_trace_r1_20260826"
)
ONLINE_RECIPE = "recipe.online_nearest_resastar"


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(args) -> None:
    collection = Path(args.collection)
    manifest = _load(collection / "manifest.json")
    out_dir = collection / "paper_tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    cp_sat_switches = 0
    cp_sat_admitted = 0
    decision_rows = 0
    per_spec = []
    for episode in manifest["episodes"]:
        golden_index = int(
            episode["golden_trace_id"].rsplit("-t", 1)[-1]
        )
        trace_dir = (
            collection
            / "episodes"
            / episode["episode_id"]
            / f"trace-{golden_index:02d}"
        )
        rows = _load(trace_dir / "decision_log.json")["rows"]
        decisions = [t["decision_count"] for t in episode["traces"]]
        makespans = sorted(
            t["evaluation_makespan"]
            for t in episode["traces"]
            if t["terminal_status"] == "TERMINAL"
        )
        per_spec.append(
            {
                "episode_id": episode["episode_id"],
                "workload_family": episode["workload_family"],
                "topology_family": episode["topology_family"],
                "tape_family": episode["tape_family"],
                "k": episode["trace_count"],
                "terminal_count": len(makespans),
                "golden_evaluation_makespan": (
                    episode["golden_evaluation_makespan"]
                ),
                "k_median_makespan": (
                    median(makespans) if makespans else None
                ),
                "k_worst_makespan": makespans[-1] if makespans else None,
                "golden_switches": next(
                    t["switch_count"]
                    for t in episode["traces"]
                    if t["trace_index"] == golden_index
                ),
                "mean_decisions": round(mean(decisions), 1),
            }
        )
        for row in rows:
            decision_rows += 1
            admitted = row.get("admitted_action_ids") or []
            if any(
                ONLINE_RECIPE in action_id
                for action_id in admitted
            ):
                cp_sat_admitted += 1
            target = (row["selected_first_action"] or {}).get(
                "target_recipe"
            )
            if target and target.get("recipe_id") == ONLINE_RECIPE:
                cp_sat_switches += 1

    traces = [
        t for e in manifest["episodes"] for t in e["traces"]
    ]
    terminal = [t for t in traces if t["terminal_status"] == "TERMINAL"]
    golden_mk = [s["golden_evaluation_makespan"] for s in per_spec]

    with (out_dir / "golden_summary.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(per_spec[0]))
        writer.writeheader()
        writer.writerows(per_spec)

    by_family: dict[str, list[dict]] = {}
    for row in per_spec:
        by_family.setdefault(row["workload_family"], []).append(row)

    md = [
        "# Golden trace round-1 摘要（论文表 T3 数据源）",
        "",
        f"- spec 数：{len(per_spec)}，每 spec K={manifest['traces_per_episode']}",
        f"- 轨迹总数 {len(traces)}，TERMINAL {len(terminal)}"
        f"（{100 * len(terminal) / len(traces):.1f}%），"
        f"MAX_STEPS {len(traces) - len(terminal)}",
        f"- golden 参考值（K 内最优 makespan）：均值 "
        f"{mean(golden_mk):.1f}，中位数 {median(golden_mk):.0f}，"
        f"范围 [{min(golden_mk):.0f}, {max(golden_mk):.0f}]",
        f"- 决策行总数 {decision_rows}；CP-SAT 切入 "
        f"{cp_sat_switches} 次，合法可切决策点 {cp_sat_admitted} 个",
        "",
        "| workload 家族 | spec 数 | golden 均值 | K 内中位 | 切换数(均值) |",
        "|---|---|---|---|---|",
    ]
    for family in sorted(by_family):
        rows = by_family[family]
        md.append(
            f"| {family} | {len(rows)} | "
            f"{mean(r['golden_evaluation_makespan'] for r in rows):.1f} | "
            f"{mean(r['k_median_makespan'] for r in rows):.1f} | "
            f"{mean(r['golden_switches'] for r in rows):.1f} |"
        )
    (out_dir / "golden_summary.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8"
    )

    tex = [
        "% auto-generated from golden_trace_r1 manifest; do not edit by hand",
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "workload & specs & golden mean & $K$-median & "
        "golden switches & terminal \\\\",
        "\\midrule",
    ]
    for family in sorted(by_family):
        rows = by_family[family]
        family_tex = family.replace("_", "\\_")
        tex.append(
            f"{family_tex} & {len(rows)} & "
            f"{mean(r['golden_evaluation_makespan'] for r in rows):.1f} & "
            f"{mean(r['k_median_makespan'] for r in rows):.1f} & "
            f"{mean(r['golden_switches'] for r in rows):.1f} & "
            f"{sum(r['terminal_count'] for r in rows)}/{sum(r['k'] for r in rows)} \\\\"
        )
    tex += [
        "\\midrule",
        f"all & {len(per_spec)} & {mean(golden_mk):.1f} & "
        f"{median(golden_mk):.0f} & "
        f"{mean(r['golden_switches'] for r in per_spec):.1f} & "
        f"{len(terminal)}/{len(traces)} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
    ]
    (out_dir / "tab_golden.tex").write_text(
        "\n".join(tex) + "\n", encoding="utf-8"
    )
    print(f"written: {out_dir}/golden_summary.md")
    print(f"written: {out_dir}/tab_golden.tex")
    print(f"written: {out_dir}/golden_summary.csv")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", type=Path, default=DEFAULT_COLLECTION)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
