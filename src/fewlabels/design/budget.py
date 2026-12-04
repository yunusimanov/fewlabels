"""Label budget planning: precision, power and cost-optimal allocation."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from fewlabels._utils.validation import (
    Alternative,
    check_alpha,
    check_alternative,
    normal_cdf,
    normal_quantile,
)
from fewlabels.design.pilot import DesignParameters
from fewlabels.exceptions import ValidationError

__all__ = [
    "Allocation",
    "cost_optimal_allocation",
    "design_effect",
    "effective_sample_size",
    "half_width",
    "planning_table",
    "power",
    "ppi_variance",
    "required_labels",
    "required_labels_for_power",
]

_MAX_LABELS = 10**9


def design_effect(mean_cluster_size: float, icc: float) -> float:
    """Kish design effect ``1 + (m - 1) * icc`` for clustered sampling.

    Parameters
    ----------
    mean_cluster_size:
        Average number of cases per cluster, for example images per patient.
    icc:
        Intra-cluster correlation of the quantity being averaged.

    Examples
    --------
    >>> design_effect(4, 0.25)
    1.75
    """
    if mean_cluster_size < 1:
        raise ValidationError("mean_cluster_size must be at least 1.")
    if not 0 <= icc <= 1:
        raise ValidationError("icc must lie in [0, 1].")
    return 1.0 + (float(mean_cluster_size) - 1.0) * float(icc)


def _check_sizes(n: float, n_unlabeled: float) -> None:
    if not n >= 1:
        raise ValidationError("The number of labels must be at least 1.")
    if not n_unlabeled > 0:
        raise ValidationError("n_unlabeled must be positive (use math.inf for unlimited).")


def ppi_variance(n: float, n_unlabeled: float, params: DesignParameters) -> float:
    """Variance of the optimally tuned estimator with ``n`` labels.

    ``n_unlabeled`` may be ``math.inf`` for a practically unlimited pool.

    Examples
    --------
    >>> p = DesignParameters(sd_y=0.5, r2=0.6)
    >>> round(ppi_variance(100, math.inf, p), 6)
    0.001
    """
    _check_sizes(n, n_unlabeled)
    ratio = 0.0 if math.isinf(n_unlabeled) else n / n_unlabeled
    base = params.sd_y**2 * params.design_effect / n
    return base * (1.0 - params.r2 / (1.0 + ratio))


def effective_sample_size(n: float, n_unlabeled: float, params: DesignParameters) -> float:
    """Return the number of labels a classical study would need for the same variance.

    Examples
    --------
    >>> round(effective_sample_size(100, math.inf, DesignParameters(0.5, 0.75)))
    400
    """
    _check_sizes(n, n_unlabeled)
    ratio = 0.0 if math.isinf(n_unlabeled) else n / n_unlabeled
    return n / (1.0 - params.r2 / (1.0 + ratio))


def _z(alpha: float, alternative: Alternative) -> float:
    return normal_quantile(1.0 - alpha / 2.0 if alternative == "two-sided" else 1.0 - alpha)


def half_width(
    n: float,
    n_unlabeled: float,
    params: DesignParameters,
    alpha: float = 0.05,
    alternative: Alternative = "two-sided",
) -> float:
    """Return the expected half-width of the confidence interval (margin of error).

    Examples
    --------
    >>> round(half_width(400, math.inf, DesignParameters(0.5, 0.0)), 4)
    0.049
    """
    z = _z(check_alpha(alpha), check_alternative(alternative))
    return z * math.sqrt(ppi_variance(n, n_unlabeled, params))


def _smallest_n(condition: Any, limit: int = _MAX_LABELS) -> int:
    if condition(1):
        return 1
    lo, hi = 1, 2
    while not condition(hi):
        lo, hi = hi, hi * 2
        if hi > limit:
            raise ValidationError("The target cannot be reached with a realistic number of labels.")
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if condition(mid):
            hi = mid
        else:
            lo = mid
    return hi


def required_labels(
    target_half_width: float,
    params: DesignParameters,
    n_unlabeled: float = math.inf,
    alpha: float = 0.05,
    alternative: Alternative = "two-sided",
) -> int:
    """Smallest number of labels that reaches a target margin of error.

    Examples
    --------
    >>> p = DesignParameters.from_proportion(0.2, 0.9, 0.95)
    >>> classical = required_labels(0.02, DesignParameters(p.sd_y, 0.0))
    >>> with_ai = required_labels(0.02, p, n_unlabeled=50_000)
    >>> classical, with_ai
    (1537, 512)
    """
    if not target_half_width > 0:
        raise ValidationError("target_half_width must be positive.")
    return _smallest_n(
        lambda n: half_width(n, n_unlabeled, params, alpha, alternative) <= target_half_width
    )


def power(
    n: float,
    effect: float,
    params: DesignParameters,
    n_unlabeled: float = math.inf,
    alpha: float = 0.05,
    alternative: Alternative = "two-sided",
) -> float:
    """Power of the normal test for a difference ``effect`` from the null value.

    ``effect`` is the true mean minus the null value. For ``"larger"`` it
    should be positive and for ``"smaller"`` negative.

    Examples
    --------
    >>> round(power(500, 0.05, DesignParameters(0.5, 0.5)), 3)
    0.885
    """
    level = check_alpha(alpha)
    alt = check_alternative(alternative)
    se = math.sqrt(ppi_variance(n, n_unlabeled, params))
    shift = effect / se
    if alt == "two-sided":
        z = normal_quantile(1.0 - level / 2.0)
        return (1.0 - normal_cdf(z - shift)) + normal_cdf(-z - shift)
    z = normal_quantile(1.0 - level)
    if alt == "larger":
        return 1.0 - normal_cdf(z - shift)
    return normal_cdf(-z - shift)


def required_labels_for_power(
    effect: float,
    params: DesignParameters,
    target_power: float = 0.8,
    n_unlabeled: float = math.inf,
    alpha: float = 0.05,
    alternative: Alternative = "two-sided",
) -> int:
    """Smallest number of labels with at least ``target_power``.

    Examples
    --------
    >>> required_labels_for_power(0.05, DesignParameters(0.5, 0.5))
    393
    """
    if effect == 0:
        raise ValidationError("effect must be nonzero.")
    if not 0 < target_power < 1:
        raise ValidationError("target_power must lie in (0, 1).")
    return _smallest_n(
        lambda n: power(n, effect, params, n_unlabeled, alpha, alternative) >= target_power
    )


@dataclass(frozen=True)
class Allocation:
    """A labelling plan.

    Attributes
    ----------
    n_labeled:
        Number of cases to label.
    n_unlabeled:
        Number of additional cases to run the model on.
    cost:
        Total cost of the plan.
    variance, half_width:
        Expected variance and margin of error.
    effective_labels:
        Classical sample size with the same precision.
    """

    n_labeled: int
    n_unlabeled: int
    cost: float
    variance: float
    half_width: float
    effective_labels: float

    def to_dict(self) -> dict[str, Any]:
        """Return the plan as a dictionary."""
        return asdict(self)


def cost_optimal_allocation(
    budget: float,
    cost_label: float,
    cost_prediction: float,
    params: DesignParameters,
    max_unlabeled: float = math.inf,
    alpha: float = 0.05,
) -> Allocation:
    """Split a budget between human labels and model predictions.

    Each labelled case costs ``cost_label`` (including its prediction) and
    each additional unlabelled case costs ``cost_prediction``, for example
    an API call. The function searches all feasible numbers of labels and
    returns the plan with the smallest variance.

    Parameters
    ----------
    budget:
        Total budget.
    cost_label:
        Cost per labelled case.
    cost_prediction:
        Cost per unlabelled prediction. May be zero if predictions already
        exist, in which case ``max_unlabeled`` must be finite.
    params:
        Design parameters.
    max_unlabeled:
        Size of the available unlabelled pool.
    alpha:
        Error level used to report the margin of error.

    Examples
    --------
    >>> plan = cost_optimal_allocation(10_000, 20.0, 0.05, DesignParameters(0.4, 0.7))
    >>> plan.n_labeled, plan.n_unlabeled
    (466, 13600)
    """
    if not (cost_label > 0 and cost_prediction >= 0 and budget >= cost_label):
        raise ValidationError(
            "Costs must be positive (prediction cost may be zero) and the budget must cover "
            "at least one label."
        )
    if cost_prediction == 0 and math.isinf(max_unlabeled):
        raise ValidationError("With free predictions, max_unlabeled must be finite.")
    n_max = int(budget // cost_label)
    n = np.arange(1, n_max + 1, dtype=np.float64)
    remaining = budget - n * cost_label
    if cost_prediction > 0:
        n_unl: npt.NDArray[np.float64] = np.floor(remaining / cost_prediction + 1e-9)
    else:
        n_unl = np.full_like(n, max_unlabeled)
    n_unl = np.minimum(n_unl, max_unlabeled)
    feasible = n_unl >= 1
    if not feasible.any():
        raise ValidationError("The budget does not allow any unlabelled predictions.")
    ratio = n / np.where(feasible, n_unl, 1.0)
    variance = params.sd_y**2 * params.design_effect / n * (1.0 - params.r2 / (1.0 + ratio))
    variance = np.where(feasible, variance, np.inf)
    best = int(np.argmin(variance))
    nl, nu = int(n[best]), int(n_unl[best])
    var = float(variance[best])
    return Allocation(
        n_labeled=nl,
        n_unlabeled=nu,
        cost=nl * cost_label + nu * cost_prediction,
        variance=var,
        half_width=normal_quantile(1.0 - check_alpha(alpha) / 2.0) * math.sqrt(var),
        effective_labels=effective_sample_size(nl, nu, params),
    )


def planning_table(
    n_values: npt.ArrayLike,
    params: DesignParameters,
    n_unlabeled: float = math.inf,
    alpha: float = 0.05,
) -> list[dict[str, float]]:
    """Margin of error with and without predictions for several label counts.

    Examples
    --------
    >>> rows = planning_table([100, 400], DesignParameters(0.5, 0.6))
    >>> [round(r["ppi_half_width"], 3) for r in rows]
    [0.062, 0.031]
    """
    classical = DesignParameters(params.sd_y, 0.0, params.design_effect)
    rows = []
    for n in np.atleast_1d(np.asarray(n_values, dtype=np.float64)):
        rows.append(
            {
                "n_labeled": float(n),
                "classical_half_width": half_width(n, n_unlabeled, classical, alpha),
                "ppi_half_width": half_width(n, n_unlabeled, params, alpha),
                "effective_labels": effective_sample_size(n, n_unlabeled, params),
            }
        )
    return rows
