r"""Prediction-powered inference for a population mean.

Setting
-------
A small labelled set contains gold-standard outcomes :math:`Y_i` and the
predictions :math:`f(X_i) \in \mathbb{R}^K` of one or more AI annotators. A
large unlabelled set contains only the predictions. The estimator is

.. math::

    \hat\theta_\lambda = \bar Y_n - \lambda^\top
    \bigl(\bar f_n - \tilde f_N\bigr),

where :math:`\bar f_n` and :math:`\tilde f_N` are the mean predictions on
the labelled and unlabelled sets. It is unbiased for every fixed
:math:`\lambda`, because the two prediction means estimate the same
quantity. Its variance is

.. math::

    V(\lambda) = V_L(Y) - 2 \lambda^\top C_L(f, Y)
    + \lambda^\top \bigl(V_L(f) + V_U(f)\bigr) \lambda,

where :math:`V_L` and :math:`C_L` are (co)variances of means on the labelled
set and :math:`V_U` on the unlabelled set. The minimiser is

.. math::

    \lambda^* = \bigl(V_L(f) + V_U(f)\bigr)^{-1} C_L(f, Y).

With one annotator and independent rows this is the power tuning of PPI++
(Angelopoulos, Duchi and Zrnic, 2023). With several annotators the full
covariance matrix accounts for correlated errors. With clusters the
(co)variances are cluster-robust.

References
----------
Angelopoulos, A. N., Bates, S., Fannjiang, C., Jordan, M. I. and Zrnic, T.
(2023). Prediction-powered inference. *Science*, 382(6671), 669-674.

Angelopoulos, A. N., Duchi, J. C. and Zrnic, T. (2023). PPI++: Efficient
prediction-powered inference. arXiv:2311.01453.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from fewlabels._utils.validation import (
    Alternative,
    as_matrix,
    as_vector,
    check_alpha,
    check_alternative,
    check_clusters,
    normal_cdf,
    normal_quantile,
)
from fewlabels.estimation._variance import mean_covariance
from fewlabels.exceptions import ValidationError

__all__ = ["MeanEstimate", "classical_mean", "normal_interval", "ppi_mean"]

LamSpec = Literal["optimal"] | float | npt.ArrayLike


def normal_interval(
    estimate: float, std_error: float, alpha: float, alternative: Alternative
) -> tuple[float, float]:
    """Compute a normal confidence interval with the conventions of statsmodels.

    ``"larger"`` gives a lower bound only and ``"smaller"`` an upper bound
    only, matching the alternative hypothesis of the corresponding test.
    """
    if alternative == "two-sided":
        z = normal_quantile(1.0 - alpha / 2.0)
        return estimate - z * std_error, estimate + z * std_error
    z = normal_quantile(1.0 - alpha)
    if alternative == "larger":
        return estimate - z * std_error, math.inf
    return -math.inf, estimate + z * std_error


@dataclass(frozen=True)
class MeanEstimate:
    """Result of a mean estimation.

    Attributes
    ----------
    estimate:
        Point estimate of the population mean.
    std_error:
        Estimated standard error.
    ci_lower, ci_upper:
        Confidence interval at level ``1 - alpha``.
    alpha:
        Error level of the interval.
    alternative:
        ``"two-sided"``, ``"larger"`` or ``"smaller"``.
    lam:
        Power tuning weights, one per annotator. Zero for the classical
        estimator.
    n_labeled, n_unlabeled:
        Sizes of the two samples.
    classical_std_error:
        Standard error of the labelled-only sample mean on the same data.
    method:
        Short name of the estimator.
    clustered:
        Whether cluster-robust variances were used.
    """

    estimate: float
    std_error: float
    ci_lower: float
    ci_upper: float
    alpha: float
    alternative: Alternative
    lam: tuple[float, ...]
    n_labeled: int
    n_unlabeled: int
    classical_std_error: float
    method: str
    clustered: bool = False

    @property
    def ci(self) -> tuple[float, float]:
        """The confidence interval as a tuple."""
        return (self.ci_lower, self.ci_upper)

    @property
    def width(self) -> float:
        """Width of the confidence interval (infinite for one-sided intervals)."""
        return self.ci_upper - self.ci_lower

    @property
    def variance_ratio(self) -> float:
        """Variance of this estimator divided by the classical variance."""
        if self.classical_std_error == 0:
            return math.nan
        return (self.std_error / self.classical_std_error) ** 2

    @property
    def effective_labels(self) -> float:
        """Number of labels the classical estimator would need for the same precision."""
        ratio = self.variance_ratio
        if not ratio or math.isnan(ratio):
            return math.nan
        return self.n_labeled / ratio

    def pvalue(self, null: float = 0.0) -> float:
        r"""Compute the normal p-value for :math:`H_0: \theta = \text{null}`.

        The alternative hypothesis is the one stored in ``alternative``.
        """
        if self.std_error <= 0:
            raise ValidationError("The standard error is zero; a p-value is not defined.")
        z = (self.estimate - float(null)) / self.std_error
        if self.alternative == "two-sided":
            return 2.0 * (1.0 - normal_cdf(abs(z)))
        if self.alternative == "larger":
            return 1.0 - normal_cdf(z)
        return normal_cdf(z)

    def to_dict(self) -> dict[str, Any]:
        """Return the result, including derived quantities, as a dictionary."""
        out = asdict(self)
        out["lam"] = list(self.lam)
        out["variance_ratio"] = self.variance_ratio
        out["effective_labels"] = self.effective_labels
        return out


def _resolve_lam(
    lam: LamSpec,
    k: int,
    cov_fy: npt.NDArray[np.float64],
    var_f: npt.NDArray[np.float64],
    clip: bool,
    ridge: float,
) -> npt.NDArray[np.float64]:
    if isinstance(lam, str):
        if lam != "optimal":
            raise ValidationError(f"lam must be 'optimal', a number or an array, got {lam!r}.")
        if ridge < 0:
            raise ValidationError("ridge must be nonnegative.")
        penalty = ridge * float(np.trace(var_f)) / k * np.eye(k)
        try:
            weights = np.linalg.solve(var_f + penalty, cov_fy)
        except np.linalg.LinAlgError:
            weights = np.linalg.lstsq(var_f + penalty, cov_fy, rcond=None)[0]
        if clip and k == 1:
            weights = np.clip(weights, 0.0, 1.0)
        return np.asarray(weights, dtype=np.float64)
    weights = np.atleast_1d(np.asarray(lam, dtype=np.float64))
    if weights.shape == (1,) and k > 1:
        weights = np.full(k, float(weights[0]))
    if weights.shape != (k,) or not np.all(np.isfinite(weights)):
        raise ValidationError(f"lam must be a finite number or an array of length {k}.")
    return weights


def ppi_mean(
    y: npt.ArrayLike,
    preds_labeled: npt.ArrayLike,
    preds_unlabeled: npt.ArrayLike,
    alpha: float = 0.05,
    alternative: Alternative = "two-sided",
    lam: LamSpec = "optimal",
    clip: bool = True,
    clusters_labeled: npt.ArrayLike | None = None,
    clusters_unlabeled: npt.ArrayLike | None = None,
    ridge: float = 0.0,
) -> MeanEstimate:
    """Prediction-powered estimate and confidence interval for a mean.

    Parameters
    ----------
    y:
        Gold-standard outcomes of the labelled cases, shape ``(n,)``.
    preds_labeled:
        Predictions for the labelled cases, shape ``(n,)`` for one annotator
        or ``(n, K)`` for ``K`` annotators.
    preds_unlabeled:
        Predictions for the unlabelled cases, shape ``(N,)`` or ``(N, K)``.
    alpha:
        Error level of the confidence interval.
    alternative:
        ``"two-sided"``, ``"larger"`` (lower bound only) or ``"smaller"``
        (upper bound only).
    lam:
        ``"optimal"`` estimates the variance minimising weights. A number or
        an array fixes them; ``1`` gives the original PPI estimator and ``0``
        the classical sample mean.
    clip:
        With one annotator, clip the optimal weight to [0, 1] as in PPI++.
        Ignored for several annotators, whose optimal weights may be
        negative to cancel correlated errors.
    clusters_labeled, clusters_unlabeled:
        Optional cluster labels, for example patient or site identifiers.
        When given, variances are cluster-robust. Sampling is assumed to be
        independent between clusters.
    ridge:
        Relative ridge penalty for the optimal weights. Useful when several
        annotators are almost collinear.

    Returns
    -------
    MeanEstimate

    Notes
    -----
    The interval uses the normal approximation. Estimating the weights on
    the same data introduces an error of smaller order than the standard
    error, so the interval is asymptotically valid.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> y = rng.binomial(1, 0.3, 200)
    >>> f_lab = np.clip(y + rng.normal(0, 0.3, 200), 0, 1)
    >>> f_unl = np.clip(rng.binomial(1, 0.3, 20000) + rng.normal(0, 0.3, 20000), 0, 1)
    >>> result = ppi_mean(y, f_lab, f_unl)
    >>> bool(result.std_error < result.classical_std_error)
    True
    """
    level = check_alpha(alpha)
    alt = check_alternative(alternative)
    yv = as_vector(y, "y")
    f_lab = as_matrix(preds_labeled, "preds_labeled")
    f_unl = as_matrix(preds_unlabeled, "preds_unlabeled")
    n, k = f_lab.shape
    if yv.shape[0] != n:
        raise ValidationError(f"y has {yv.shape[0]} rows but preds_labeled has {n}.")
    if f_unl.shape[1] != k:
        raise ValidationError(
            f"preds_unlabeled has {f_unl.shape[1]} columns but preds_labeled has {k}."
        )
    n_unl = f_unl.shape[0]
    if n_unl < 2:
        raise ValidationError("preds_unlabeled must contain at least two rows.")
    cl_lab = check_clusters(clusters_labeled, n, "clusters_labeled")
    cl_unl = check_clusters(clusters_unlabeled, n_unl, "clusters_unlabeled")

    cov_lab = mean_covariance(np.column_stack([yv, f_lab]), cl_lab)
    var_y = float(cov_lab[0, 0])
    cov_fy = cov_lab[1:, 0]
    var_f = cov_lab[1:, 1:] + mean_covariance(f_unl, cl_unl)

    weights = _resolve_lam(lam, k, cov_fy, var_f, clip, ridge)
    mean_f_lab = f_lab.mean(axis=0)
    mean_f_unl = f_unl.mean(axis=0)
    estimate = float(yv.mean() - weights @ (mean_f_lab - mean_f_unl))
    variance = var_y - 2.0 * float(weights @ cov_fy) + float(weights @ var_f @ weights)
    std_error = math.sqrt(max(variance, 0.0))
    lower, upper = normal_interval(estimate, std_error, level, alt)
    is_classical = bool(np.all(weights == 0))
    return MeanEstimate(
        estimate=estimate,
        std_error=std_error,
        ci_lower=lower,
        ci_upper=upper,
        alpha=level,
        alternative=alt,
        lam=tuple(float(w) for w in weights),
        n_labeled=n,
        n_unlabeled=n_unl,
        classical_std_error=math.sqrt(max(var_y, 0.0)),
        method="classical" if is_classical else ("ppi++" if k == 1 else "ppi++ (multi)"),
        clustered=cl_lab is not None or cl_unl is not None,
    )


def classical_mean(
    y: npt.ArrayLike,
    alpha: float = 0.05,
    alternative: Alternative = "two-sided",
    clusters: npt.ArrayLike | None = None,
) -> MeanEstimate:
    """Classical labelled-only estimate and normal confidence interval.

    Examples
    --------
    >>> result = classical_mean([0, 1, 1, 0, 1, 1, 1, 0])
    >>> round(result.estimate, 3)
    0.625
    """
    level = check_alpha(alpha)
    alt = check_alternative(alternative)
    yv = as_vector(y, "y")
    cl = check_clusters(clusters, yv.shape[0], "clusters")
    std_error = math.sqrt(max(float(mean_covariance(yv[:, None], cl)[0, 0]), 0.0))
    estimate = float(yv.mean())
    lower, upper = normal_interval(estimate, std_error, level, alt)
    return MeanEstimate(
        estimate=estimate,
        std_error=std_error,
        ci_lower=lower,
        ci_upper=upper,
        alpha=level,
        alternative=alt,
        lam=(0.0,),
        n_labeled=int(yv.shape[0]),
        n_unlabeled=0,
        classical_std_error=std_error,
        method="classical",
        clustered=cl is not None,
    )
