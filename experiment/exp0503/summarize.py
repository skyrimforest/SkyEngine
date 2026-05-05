#!/usr/bin/env python3
"""
快速汇总 results.csv，输出各策略组合的均值 / 标准差表格
用法:
  python summarize.py results.csv
  python summarize.py results.csv --metric full_makespan transport_delay_ratio
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path


DEFAULT_METRICS = [
    "full_makespan",
    "machine_utilization",
    "job_completion_rate",
    "transport_delay_ratio",
    "transport_blocking_delay_mean",
    "machine_waiting_for_inbound_transfer_ratio",
    "agv_loaded_utilization",
    "swap_conflict_count",
]


def load(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def group_key(row: dict) -> str:
    return f"{row['fjsp_image'].split(':')[0]}|{row['mapf_image'].split(':')[0]}"


def stats(values: list[float]) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return float("nan"), float("nan")
    mean = sum(values) / n
    var  = sum((v - mean) ** 2 for v in values) / n
    return mean, var ** 0.5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", nargs="?", default="results.csv")
    parser.add_argument("--metric", nargs="+", default=DEFAULT_METRICS)
    args = parser.parse_args()

    path = Path(args.csv)
    if not path.exists():
        print(f"File not found: {path}", file=sys.stderr)
        sys.exit(1)

    rows = load(path)
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("terminated_reason") in ("error", "timeout", "dry_run"):
            continue
        groups[group_key(row)].append(row)

    metrics = args.metric
    col_w = 18

    header = f"{'config':<40}" + "".join(f"{m[:col_w]:>{col_w}}" for m in metrics)
    print(header)
    print("-" * len(header))

    for key, group_rows in sorted(groups.items()):
        label = key.replace("|", " / ")
        line  = f"{label:<40}"
        for m in metrics:
            vals = []
            for r in group_rows:
                try:
                    vals.append(float(r[m]))
                except (ValueError, KeyError):
                    pass
            if vals:
                mean, std = stats(vals)
                cell = f"{mean:.3f}±{std:.3f}"
            else:
                cell = "—"
            line += f"{cell:>{col_w}}"
        print(line)

    print(f"\nn={len(rows)} total rows, {len(groups)} configs")


if __name__ == "__main__":
    main()
