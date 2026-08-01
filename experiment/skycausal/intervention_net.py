#!/usr/bin/env python3
"""PyTorch baseline for budgeted MAPF refinement decisions."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


FEATURE_NAMES = [
    "grid_height",
    "grid_width",
    "obstacle_density",
    "num_agents",
    "active_agents",
    "duplicate_goal_count",
    "relocated_goal_count",
    "idle_near_active_dock",
    "mean_manhattan_distance",
    "max_manhattan_distance",
    "mean_shortest_distance",
    "max_shortest_distance",
    "start_junction_fraction",
    "goal_junction_fraction",
    "initial_plan_length",
    "base_query_seconds",
]
QUANTILES = (0.1, 0.5, 0.9)


def load_samples(path: Path) -> list[dict]:
    samples = []
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("outcome_observed", row.get("refinement_succeeded")) and row.get(
                "refinement_benefit_steps"
            ) is not None:
                samples.append(row)
    if not samples:
        raise ValueError(f"no observed refinement outcomes in {path}")
    return samples


class InterventionDataset(Dataset):
    def __init__(self, rows, mean, std):
        self.features = torch.tensor(
            [[float(row[name]) for name in FEATURE_NAMES] for row in rows],
            dtype=torch.float32,
        )
        self.features = (self.features - mean) / std
        benefits = [float(row["refinement_benefit_steps"]) for row in rows]
        self.beneficial = torch.tensor(
            [benefit > 0 for benefit in benefits], dtype=torch.float32
        )
        self.delta = torch.tensor(benefits, dtype=torch.float32)
        self.log_cost = torch.log1p(
            torch.tensor(
                [float(row["refinement_query_seconds"]) for row in rows],
                dtype=torch.float32,
            )
        )

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return (
            self.features[index],
            self.beneficial[index],
            self.delta[index],
            self.log_cost[index],
        )


class BudgetedInterventionNet(nn.Module):
    """Shared state encoder with benefit, quantile-delta, and cost heads."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.benefit_head = nn.Linear(hidden_dim, 1)
        self.delta_quantile_head = nn.Linear(hidden_dim, len(QUANTILES))
        self.cost_head = nn.Linear(hidden_dim, 1)

    def forward(self, features):
        hidden = self.encoder(features)
        return {
            "benefit_logit": self.benefit_head(hidden).squeeze(-1),
            "delta_quantiles": self.delta_quantile_head(hidden),
            "log_cost": self.cost_head(hidden).squeeze(-1),
        }


def quantile_loss(prediction, target):
    errors = target.unsqueeze(-1) - prediction
    quantiles = prediction.new_tensor(QUANTILES)
    return torch.maximum(quantiles * errors, (quantiles - 1) * errors).mean()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    logits = []
    labels = []
    predicted_delta = []
    true_delta = []
    predicted_cost = []
    true_cost = []
    for features, beneficial, delta, log_cost in loader:
        outputs = model(features.to(device))
        logits.append(outputs["benefit_logit"].cpu())
        labels.append(beneficial)
        predicted_delta.append(outputs["delta_quantiles"][:, 1].cpu())
        true_delta.append(delta)
        predicted_cost.append(torch.expm1(outputs["log_cost"]).clamp_min(0).cpu())
        true_cost.append(torch.expm1(log_cost))

    probability = torch.sigmoid(torch.cat(logits))
    labels = torch.cat(labels)
    decision = probability >= 0.5
    true_positive = ((decision == 1) & (labels == 1)).sum().item()
    false_positive = ((decision == 1) & (labels == 0)).sum().item()
    false_negative = ((decision == 0) & (labels == 1)).sum().item()
    return {
        "samples": len(labels),
        "accuracy": float((decision == labels.bool()).float().mean()),
        "precision": true_positive / max(true_positive + false_positive, 1),
        "recall": true_positive / max(true_positive + false_negative, 1),
        "delta_mae": float(
            torch.mean(torch.abs(torch.cat(predicted_delta) - torch.cat(true_delta)))
        ),
        "cost_mae_seconds": float(
            torch.mean(torch.abs(torch.cat(predicted_cost) - torch.cat(true_cost)))
        ),
        "positive_rate": float(labels.mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument(
        "--val-maps",
        default="medium-mazes-seed-0008,medium-mazes-seed-0009",
    )
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = load_samples(args.data)
    val_maps = {name.strip() for name in args.val_maps.split(",") if name.strip()}
    train_rows = [row for row in rows if row["map"] not in val_maps]
    val_rows = [row for row in rows if row["map"] in val_maps]
    if not train_rows or not val_rows:
        raise ValueError("map-based train/validation split is empty")

    raw_train = torch.tensor(
        [[float(row[name]) for name in FEATURE_NAMES] for row in train_rows],
        dtype=torch.float32,
    )
    mean = raw_train.mean(dim=0)
    std = raw_train.std(dim=0).clamp_min(1e-6)
    train_dataset = InterventionDataset(train_rows, mean, std)
    val_dataset = InterventionDataset(val_rows, mean, std)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
    )
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)

    model = BudgetedInterventionNet(
        len(FEATURE_NAMES),
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-4,
    )
    bce = nn.BCEWithLogitsLoss()
    mse = nn.MSELoss()
    best_state = None
    best_score = float("inf")

    for _ in range(args.epochs):
        model.train()
        for features, beneficial, delta, log_cost in train_loader:
            features = features.to(device)
            beneficial = beneficial.to(device)
            delta = delta.to(device)
            log_cost = log_cost.to(device)
            outputs = model(features)
            loss = (
                bce(outputs["benefit_logit"], beneficial)
                + 0.2 * quantile_loss(outputs["delta_quantiles"], delta)
                + 0.2 * mse(outputs["log_cost"], log_cost)
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        metrics = evaluate(model, val_loader, device)
        score = metrics["delta_mae"] + metrics["cost_mae_seconds"]
        if score < best_score:
            best_score = score
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }

    model.load_state_dict(best_state)
    train_metrics = evaluate(model, train_loader, device)
    val_metrics = evaluate(model, val_loader, device)
    result = {
        "device": str(device),
        "feature_names": FEATURE_NAMES,
        "train_maps": sorted({row["map"] for row in train_rows}),
        "val_maps": sorted(val_maps),
        "train": train_metrics,
        "validation": val_metrics,
        "selection_bias_note": (
            "Observed outcomes can combine heuristic interventions and randomized "
            "teacher probes; predictive metrics are not policy-value estimates."
        ),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state,
            "feature_names": FEATURE_NAMES,
            "feature_mean": mean,
            "feature_std": std,
            "config": vars(args),
        },
        args.output,
    )
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
