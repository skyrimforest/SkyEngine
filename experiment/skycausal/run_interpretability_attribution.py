"""CLI: feature-to-aggregate attribution for switching benefit (interpretability).

Answers the paper's "why/when to switch" interpretability claim with two
analyses over frozen artifacts:

  1. E2a channel attribution — join the 140 paired counterfactual deltas
     with the 7-domain feature vectors recorded at the same decision
     roots; per-feature Spearman rho with Delta>0, aggregated per domain,
     plus leave-one-domain-out / domain-only cross-validated AUC from a
     tiny rank-based logistic regression (numpy only; exploratory n).
  2. Decision-layer transparency — from hero_v0b E1 logs: what the rule
     trigger and the LCB layer actually looked at when they acted
     (signal composition at switch vs keep points; G/LCB distribution).

Outputs: results/interpretability_20260827/attribution_report.json
         + a markdown summary next to it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiment.skycausal.phase7.integrity import atomic_json

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS = REPO_ROOT / "experiment/skycausal/results"
DEFAULT_OUTPUT = RESULTS / "interpretability_20260827"
SCHEMA = "skycausal.feature-attribution.v1"
DOMAINS = (
    "production",
    "transport",
    "traffic",
    "solver",
    "progress",
    "availability",
)


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    def ranks(v: np.ndarray) -> np.ndarray:
        # tie-averaged ranks (average rank within each tie group);
        # without this, near-constant flags get arbitrary within-tie
        # ordering and produce spurious correlations
        order = np.argsort(v, kind="stable")
        sorted_v = v[order]
        out = np.empty(len(v))
        start = 0
        for index in range(1, len(v) + 1):
            if index == len(v) or sorted_v[index] != sorted_v[start]:
                out[order[start:index]] = (
                    start + 1 + index
                ) / 2.0
                start = index
        return out

    rx, ry = ranks(x), ranks(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / denom) if denom > 0 else 0.0


class _Logistic:
    """Rank-based logistic regression with L2, plain gradient descent."""

    def __init__(self, l2: float = 1.0, epochs: int = 400, lr: float = 0.1):
        self.l2, self.epochs, self.lr = l2, epochs, lr
        self.w = None
        self.b = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_Logistic":
        X = self._scale(X)
        self.w = np.zeros(X.shape[1])
        self.b = 0.0
        for _ in range(self.epochs):
            z = X @ self.w + self.b
            p = 1 / (1 + np.exp(-z))
            grad = X.T @ (p - y) / len(y)
            self.w -= self.lr * (grad + self.l2 * self.w / len(y))
            self.b -= self.lr * float((p - y).mean())
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = (X - self.mean) / self.std
        return 1 / (1 + np.exp(-(X @ self.w + self.b)))

    def _scale(self, X: np.ndarray) -> np.ndarray:
        if self.w is None:
            self.mean = X.mean(axis=0)
            self.std = X.std(axis=0)
            self.std[self.std == 0] = 1.0
        return (X - self.mean) / self.std


def _cv_auc(X: np.ndarray, y: np.ndarray, folds: int = 5, seed: int = 7):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    aucs = []
    for fold in range(folds):
        test = order[fold::folds]
        train = np.setdiff1d(order, test)
        if len(np.unique(y[train])) < 2 or len(test) < 2:
            continue
        model = _Logistic().fit(X[train], y[train])
        scores = model.predict(X[test])
        pos = scores[y[test] == 1]
        neg = scores[y[test] == 0]
        if not len(pos) or not len(neg):
            continue
        wins = sum(
            1
            for p in pos
            for n in neg
            if p > n
        )
        ties = sum(1 for p in pos for n in neg if p == n)
        aucs.append((wins + 0.5 * ties) / (len(pos) * len(neg)))
    return float(np.mean(aucs)) if aucs else float("nan")


def _collect_samples():
    e2a = _load(RESULTS / "e2a_full_20260827/e2a_report.json")
    rows = []
    for record in e2a["pairs"]:
        log_path = (
            RESULTS
            / "golden_trace_r1_20260826/episodes"
            / record["episode_id"]
            / f"trace-{record['trace_index']:02d}"
            / "decision_log.json"
        )
        rows_by_step = {
            row["physical_step"]: row
            for row in _load(log_path)["rows"]
        }
        row = rows_by_step.get(record["physical_step"])
        if row is None:
            continue
        features = row["features"]
        position = record["pair_row_index"] / max(record["rows_len"], 1)
        for target, delta in record["deltas"].items():
            if delta is None:
                continue
            flat = {"position_in_episode": position}
            for domain in DOMAINS:
                for key, value in (features.get(domain) or {}).items():
                    if isinstance(value, (int, float)):
                        flat[f"{domain}.{key}"] = float(value)
            rows.append(
                {
                    "y": 1 if delta > 0 else 0,
                    "delta": delta,
                    "target": target,
                    "workload_family": record["workload_family"],
                    "features": flat,
                }
            )
    return rows


def _transparency_summary():
    episodes_dir = RESULTS / "e1_hero_v0b_20260827/episodes"
    if not episodes_dir.exists():
        return None
    signal_counts = {"switch": {}, "keep": {}}
    glcb = []
    switch_steps = []
    for episode_dir in sorted(episodes_dir.iterdir()):
        hero = episode_dir / "hero_v0b"
        log = hero / "decision_log.json"
        calls = sorted((hero / "search_calls").glob("*.json"))
        glcb_by_step = {}
        for call in calls:
            payload = _load(call)
            diag = payload["result"]["diagnostics"]
            if "LCB" in diag:
                glcb_by_step[payload["step"]] = diag
        if not log.exists():
            continue
        for row in _load(log)["rows"]:
            inv = row.get("optimization_invocation_decision") or {}
            if not inv.get("invoke"):
                continue
            action = row["selected_first_action"]["action_type"]
            kind = "switch" if action in {"SWITCH", "RESTART"} else "keep"
            for reason in inv.get("reasons", []):
                key = reason.replace("_signal", "").replace("_active", "")
                signal_counts[kind][key] = (
                    signal_counts[kind].get(key, 0) + 1
                )
            diag = glcb_by_step.get(row["physical_step"])
            if diag and "LCB" in diag:
                glcb.append(
                    {
                        "decision": kind,
                        "G": diag.get("G"),
                        "LCB": diag.get("LCB"),
                        "delta": diag.get("delta"),
                    }
                )
            if kind == "switch":
                switch_steps.append(row["physical_step"])
    return {
        "signal_counts": signal_counts,
        "glcb_rows": glcb,
        "switch_steps": switch_steps,
    }


def run(args) -> dict:
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    samples = _collect_samples()
    if not samples:
        raise SystemExit("no samples joined; check artifact paths")
    keys = sorted(
        {
            key
            for sample in samples
            for key in sample["features"]
        }
    )
    X = np.array(
        [
            [sample["features"].get(key, np.nan) for key in keys]
            for sample in samples
        ]
    )
    # median-impute missing values per column
    for column in range(X.shape[1]):
        column_values = X[:, column]
        finite = np.isfinite(column_values)
        fill = (
            np.median(column_values[finite])
            if finite.any()
            else 0.0
        )
        column_values[~finite] = fill
    y = np.array([sample["y"] for sample in samples], dtype=float)
    n_pos = int(y.sum())

    per_feature = []
    for index, key in enumerate(keys):
        rho = _spearman(X[:, index], y)
        per_feature.append(
            {"feature": key, "spearman_with_switch_better": round(rho, 3)}
        )
    per_feature.sort(
        key=lambda item: -abs(item["spearman_with_switch_better"])
    )
    by_domain = {}
    for domain in (*DOMAINS, "position"):
        rows_domain = [
            item
            for item in per_feature
            if item["feature"] == domain
            or item["feature"].startswith(domain + ".")
        ]
        if rows_domain:
            best = max(
                rows_domain,
                key=lambda item: abs(
                    item["spearman_with_switch_better"]
                ),
            )
            by_domain[domain] = {
                "n_features": len(rows_domain),
                "best_feature": best["feature"],
                "best_abs_rho": abs(best["spearman_with_switch_better"]),
                "mean_abs_rho": round(
                    float(
                        np.mean(
                            [
                                abs(
                                    item[
                                        "spearman_with_switch_better"
                                    ]
                                )
                                for item in rows_domain
                            ]
                        )
                    ),
                    3,
                ),
            }

    domain_index = {
        domain: [
            index
            for index, key in enumerate(keys)
            if key == domain or key.startswith(domain + ".")
        ]
        for domain in DOMAINS
    }
    position_index = [
        index for index, key in enumerate(keys)
        if key == "position_in_episode"
    ]
    auc_all = _cv_auc(X, y)
    ablation = {
        "all_features": round(auc_all, 3),
        "domain_only": {},
        "leave_one_domain_out": {},
    }
    for domain, indices in domain_index.items():
        if not indices:
            continue
        ablation["domain_only"][domain] = round(
            _cv_auc(X[:, indices], y), 3
        )
    for domain, indices in domain_index.items():
        if not indices:
            continue
        kept = np.setdiff1d(np.arange(X.shape[1]), indices)
        ablation["leave_one_domain_out"][domain] = round(
            _cv_auc(X[:, kept], y), 3
        )
    ablation["position_only"] = round(
        _cv_auc(X[:, position_index], y), 3
    )

    transparency = _transparency_summary()
    transparency_summary = None
    if transparency:
        glcb = transparency["glcb_rows"]
        switch_g = [row["G"] for row in glcb if row["decision"] == "switch" and row["G"] is not None]
        keep_g = [row["G"] for row in glcb if row["decision"] == "keep" and row["G"] is not None]
        transparency_summary = {
            "search_invocations_with_glcb": len(glcb),
            "committed_switches": len(transparency["switch_steps"]),
            "switch_step_median": (
                float(np.median(transparency["switch_steps"]))
                if transparency["switch_steps"]
                else None
            ),
            "G_at_switch_median": (
                round(float(np.median(switch_g)), 2) if switch_g else None
            ),
            "G_at_keep_median": (
                round(float(np.median(keep_g)), 2) if keep_g else None
            ),
            "signal_counts": transparency["signal_counts"],
        }

    report = {
        "schema_version": SCHEMA,
        "e2a_pairs_used": len(samples),
        "positive_class": "switch-better (Delta > 0)",
        "n_positive": n_pos,
        "top_features": per_feature[:20],
        "by_domain": by_domain,
        "ablation_auc": ablation,
        "decision_layer_transparency": transparency_summary,
        "caveats": [
            "exploratory n (paired deltas on 36 stratified roots)",
            "Spearman per feature is unadjusted for multiplicity",
            "AUC from 5-fold CV of a small rank-logistic model",
        ],
    }
    report["report_hash"] = _canonical(report)
    atomic_json(output / "attribution_report.json", report)
    _write_markdown(output / "attribution_summary.md", report)
    print(json.dumps({k: report[k] for k in ("e2a_pairs_used", "n_positive", "ablation_auc", "decision_layer_transparency")}, indent=2, ensure_ascii=False))
    return report


def _canonical(value):
    from experiment.skycausal.solver_recipe import canonical_hash

    return canonical_hash(value)


def _write_markdown(path: Path, report: dict) -> None:
    lines = [
        "# 特征→聚合信息归因（可解释性分析，2026-08-27）",
        "",
        f"- 样本：E2a 配对 Δ {report['e2a_pairs_used']} 条"
        f"（正类=切换更优 {report['n_positive']} 条）",
        f"- 全特征 5 折 CV AUC：{report['ablation_auc']['all_features']}",
        f"- 仅决策点位置：{report['ablation_auc']['position_only']}",
        "",
        "| 域 | 特征数 | 最强特征 | |rho| | 域内均值 |rho| | 域单独 AUC | 去掉该域 AUC |",
        "|---|---|---|---|---|---|---|",
    ]
    for domain, row in report["by_domain"].items():
        lines.append(
            f"| {domain} | {row['n_features']} | "
            f"{row['best_feature'].split('.')[-1]} | "
            f"{row['best_abs_rho']:.3f} | {row['mean_abs_rho']} | "
            f"{report['ablation_auc']['domain_only'].get(domain, '—')} | "
            f"{report['ablation_auc']['leave_one_domain_out'].get(domain, '—')} |"
        )
    lines += [
        "",
        "## 决策层透明度（hero_v0b）",
        "",
        "```json",
        json.dumps(
            report["decision_layer_transparency"], indent=1,
            ensure_ascii=False,
        ),
        "```",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
