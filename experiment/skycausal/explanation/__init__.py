"""Controlled contrastive explanations over paired factory trajectories."""

from .alternative_generator import CounterfactualAlternativeGenerator
from .counterfactual_explainer import CounterfactualExplainer
from .explanation_dataset import CounterfactualExplanationDataset
from .intervention import AssignmentIntervention, RouteIntervention
from .mechanism_trace import (
    BranchOutcome,
    CounterfactualExplanationResult,
    MechanismTrace,
    TemporalDifference,
)
from .paired_execution import PairedBranchExecutor

__all__ = [
    "AssignmentIntervention",
    "BranchOutcome",
    "CounterfactualAlternativeGenerator",
    "CounterfactualExplanationDataset",
    "CounterfactualExplanationResult",
    "CounterfactualExplainer",
    "MechanismTrace",
    "PairedBranchExecutor",
    "RouteIntervention",
    "TemporalDifference",
]
