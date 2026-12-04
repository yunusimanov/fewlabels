"""fewlabels: design and robustness for inference with AI predictions.

Prediction-powered inference combines a few gold-standard labels with many
AI predictions to estimate population quantities with valid confidence
intervals. fewlabels answers the practical questions around it:

* :mod:`fewlabels.design`: how many labels are needed, and how to split a
  budget between labelling and prediction.
* :mod:`fewlabels.estimation`: estimators for one or several annotators,
  clustered data and labels selected with known probabilities.
* :mod:`fewlabels.robustness`: what happens when labels are not selected at
  random, and how correlated several annotators are.
* :mod:`fewlabels.compat`: the mean estimation interface of ``ppi_py``.
"""

from fewlabels._version import __version__
from fewlabels.design import (
    Allocation,
    DesignParameters,
    cost_optimal_allocation,
    design_effect,
    effective_sample_size,
    half_width,
    planning_table,
    power,
    required_labels,
    required_labels_for_power,
)
from fewlabels.estimation import (
    MeanEstimate,
    classical_mean,
    inclusion_probabilities,
    ipw_ppi_mean,
    poisson_sample,
    ppi_mean,
)
from fewlabels.exceptions import FewLabelsError, ValidationError
from fewlabels.robustness import (
    AnnotatorReport,
    SensitivityResult,
    annotator_report,
    selection_sensitivity,
    tipping_point,
)

__all__ = [
    "Allocation",
    "AnnotatorReport",
    "DesignParameters",
    "FewLabelsError",
    "MeanEstimate",
    "SensitivityResult",
    "ValidationError",
    "__version__",
    "annotator_report",
    "classical_mean",
    "cost_optimal_allocation",
    "design_effect",
    "effective_sample_size",
    "half_width",
    "inclusion_probabilities",
    "ipw_ppi_mean",
    "planning_table",
    "poisson_sample",
    "power",
    "ppi_mean",
    "required_labels",
    "required_labels_for_power",
    "selection_sensitivity",
    "tipping_point",
]
