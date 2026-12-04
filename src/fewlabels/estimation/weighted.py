r"""Prediction-powered inference when labels are not chosen uniformly at random.

If case :math:`i` of a population of size :math:`N` is sent for labelling
independently with a known probability :math:`\pi_i` (Poisson sampling),
the inverse probability weighted estimator

.. math::

    \hat\theta_\lambda = \frac{1}{N} \sum_{i=1}^{N}
    \Bigl[\lambda^\top f_i + \frac{\xi_i}{\pi_i}\bigl(Y_i - \lambda^\top f_i\bigr)\Bigr],

with :math:`\xi_i` the labelling indicator, is unbiased for the population
mean for every fixed :math:`\lambda`. This covers stratified designs,
oversampling of rare or uncertain cases and active labelling, where
:math:`\pi_i` depends on the prediction itself.

References
----------
Zrnic, T. and Candès, E. J. (2024). Active statistical inference.
*Proceedings of the 41st International Conference on Machine Learning*.

Horvitz, D. G. and Thompson, D. J. (1952). A generalization of sampling
without replacement from a finite universe. *Journal of the American
Statistical Association*, 47(260), 663-685.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from fewlabels._utils.validation import (
    Alternative,
    as_matrix,
    as_vector,
    check_alpha,
    check_alternative,
    check_clusters,
)
from fewlabels.estimation._variance import mean_covariance
from fewlabels.estimation.ppi import LamSpec, MeanEstimate, _resolve_lam, normal_interval
from fewlabels.exceptions import ValidationError

__all__ = ["inclusion_probabilities", "ipw_ppi_mean", "poisson_sample"]


def ipw_ppi_mean(
    y: npt.ArrayLike,
    preds: npt.ArrayLike,
    labeled: npt.ArrayLike,
    pi: npt.ArrayLike,
    alpha: float = 0.05,
    alternative: Alternative = "two-sided",
    lam: LamSpec = "optimal",
    clip: bool = True,
    clusters: npt.ArrayLike | None = None,
    ridge: float = 0.0,
) -> MeanEstimate:
    """Inverse probability weighted prediction-powered estimate of a mean.

    Parameters
    ----------
    y:
        Outcomes for all ``N`` cases. Entries of unlabelled cases are
        ignored and may be NaN.
    preds:
        Predictions for all cases, shape ``(N,)`` or ``(N, K)``.
    labeled:
        Boolean labelling indicator of length ``N``.
    pi:
        Known labelling probabilities in (0, 1], one per case. They must be
        the probabilities that were actually used to select the labels.
    alpha, alternative:
        Settings of the confidence interval.
    lam:
        ``"optimal"``, a number or an array, as in
        :func:`~fewlabels.estimation.ppi_mean`. ``0`` gives the
        Horvitz-Thompson estimator.
    clip:
        Clip a single optimal weight to [0, 1].
    clusters:
        Optional cluster labels of the ``N`` cases for cluster-robust
        variances. Selection must then be made by cluster.
    ridge:
        Relative ridge penalty for the optimal weights.

    Returns
    -------
    MeanEstimate

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(1)
    >>> f = rng.uniform(size=5000)
    >>> y = rng.binomial(1, f)
    >>> pi = inclusion_probabilities(np.sqrt(f * (1 - f)), budget=500)
    >>> labeled = poisson_sample(pi, seed=2)
    >>> result = ipw_ppi_mean(np.where(labeled, y, np.nan), f, labeled, pi)
    >>> bool(abs(result.estimate - 0.5) < 0.05)
    True
    """
    level = check_alpha(alpha)
    alt = check_alternative(alternative)
    f = as_matrix(preds, "preds")
    n_total, k = f.shape
    mask = np.atleast_1d(np.asarray(labeled))
    if mask.dtype != bool:
        if not np.all(np.isin(mask, (0, 1))):
            raise ValidationError("labeled must be boolean or contain only 0 and 1.")
        mask = mask.astype(bool)
    probs = as_vector(pi, "pi")
    yv = as_vector(y, "y", allow_nan=True)
    for name, arr in (("labeled", mask), ("pi", probs), ("y", yv)):
        if arr.shape != (n_total,):
            raise ValidationError(f"{name} must have length {n_total}.")
    if np.any(probs <= 0) or np.any(probs > 1):
        raise ValidationError("pi must lie in (0, 1].")
    if np.any(np.isnan(yv[mask])):
        raise ValidationError("y is missing for some labelled cases.")
    if mask.sum() < 2:
        raise ValidationError("At least two labelled cases are needed.")
    cl = check_clusters(clusters, n_total, "clusters")

    weight = np.where(mask, 1.0 / probs, 0.0)
    a = weight * np.where(mask, yv, 0.0)
    b = f - weight[:, None] * f
    cov = mean_covariance(np.column_stack([a, b]), cl)
    var_a = float(cov[0, 0])
    cov_ab = cov[1:, 0]
    var_b = cov[1:, 1:]
    weights = _resolve_lam(lam, k, -cov_ab, var_b, clip, ridge)
    psi = a + b @ weights
    estimate = float(psi.mean())
    variance = var_a + 2.0 * float(weights @ cov_ab) + float(weights @ var_b @ weights)
    std_error = math.sqrt(max(variance, 0.0))
    lower, upper = normal_interval(estimate, std_error, level, alt)
    return MeanEstimate(
        estimate=estimate,
        std_error=std_error,
        ci_lower=lower,
        ci_upper=upper,
        alpha=level,
        alternative=alt,
        lam=tuple(float(w) for w in weights),
        n_labeled=int(mask.sum()),
        n_unlabeled=int(n_total - mask.sum()),
        classical_std_error=math.sqrt(max(var_a, 0.0)),
        method="ipw-ppi" if np.any(weights != 0) else "horvitz-thompson",
        clustered=cl is not None,
    )


def inclusion_probabilities(
    scores: npt.ArrayLike, budget: float, floor: float = 0.0
) -> npt.NDArray[np.float64]:
    r"""Labelling probabilities proportional to a score, with an expected budget.

    Returns :math:`\pi_i = \min(1, \max(\text{floor}, c\, s_i))` with
    :math:`c` chosen so that :math:`\sum_i \pi_i` equals ``budget``. Using
    the expected absolute prediction error (or, for binary outcomes,
    :math:`\sqrt{p_i (1 - p_i)}`) as the score approximately minimises the
    variance of :func:`ipw_ppi_mean`, as in active statistical inference.

    Parameters
    ----------
    scores:
        Nonnegative scores, one per case.
    budget:
        Expected number of labels, between 0 and the number of cases.
    floor:
        Minimum probability for every case. A positive floor keeps the
        weights bounded and protects against a poorly calibrated score.

    Examples
    --------
    >>> pi = inclusion_probabilities([0.0, 1.0, 1.0, 2.0], budget=2, floor=0.1)
    >>> round(float(pi.sum()), 6)
    2.0
    """
    s = as_vector(scores, "scores")
    n = s.shape[0]
    if np.any(s < 0):
        raise ValidationError("scores must be nonnegative.")
    if not 0 < budget <= n:
        raise ValidationError(f"budget must lie in (0, {n}].")
    if not 0 <= floor <= 1 or floor * n > budget:
        raise ValidationError("floor must lie in [0, 1] and floor * N must not exceed budget.")
    if s.sum() == 0:
        return np.full(n, budget / n)

    def total(c: float) -> float:
        return float(np.clip(c * s, floor, 1.0).sum())

    lo, hi = 0.0, 1.0
    while total(hi) < budget and hi < 1e300:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if total(mid) < budget:
            lo = mid
        else:
            hi = mid
    probs = np.clip(hi * s, floor, 1.0)
    if probs.max() <= 0:
        raise ValidationError("budget cannot be reached with these scores.")
    return probs


def poisson_sample(
    pi: npt.ArrayLike, seed: int | np.random.Generator | None = None
) -> npt.NDArray[np.bool_]:
    """Select each case independently with probability ``pi``.

    Examples
    --------
    >>> poisson_sample([1.0, 0.0, 1.0], seed=0).tolist()
    [True, False, True]
    """
    probs = as_vector(pi, "pi")
    if np.any(probs < 0) or np.any(probs > 1):
        raise ValidationError("pi must lie in [0, 1].")
    rng = np.random.default_rng(seed)
    return rng.uniform(size=probs.shape[0]) < probs
