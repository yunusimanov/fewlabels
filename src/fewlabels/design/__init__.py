"""Planning prediction-powered studies: how many labels, and how to spend a budget."""

from fewlabels.design.budget import (
    Allocation,
    cost_optimal_allocation,
    design_effect,
    effective_sample_size,
    half_width,
    planning_table,
    power,
    ppi_variance,
    required_labels,
    required_labels_for_power,
)
from fewlabels.design.pilot import DesignParameters, explained_variance

__all__ = [
    "Allocation",
    "DesignParameters",
    "cost_optimal_allocation",
    "design_effect",
    "effective_sample_size",
    "explained_variance",
    "half_width",
    "planning_table",
    "power",
    "ppi_variance",
    "required_labels",
    "required_labels_for_power",
]
