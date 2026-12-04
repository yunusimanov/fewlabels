r"""Sensitivity analysis for labels that were not selected at random.

Prediction-powered inference assumes that the labelled cases are a random
sample, or that their selection probabilities are known. In practice,
labels are often missing for reasons related to the outcome: difficult
cases are skipped, follow-up is incomplete, or experts label the cases
they find interesting.

This module bounds the estimate under a marginal sensitivity model. The
true labelling probability :math:`\pi_i^\ast` of a labelled case may
differ from the assumed probability :math:`\pi_i` by an odds ratio of at
most :math:`\Gamma`:

.. math::

    \frac{1}{\Gamma} \le
    \frac{\pi_i^\ast / (1 - \pi_i^\ast)}{\pi_i / (1 - \pi_i)} \le \Gamma .

:math:`\Gamma = 1` is the assumption of the main analysis. For each
:math:`\Gamma` the module computes the smallest and largest estimate
compatible with the model, and a percentile bootstrap interval for these
bounds. The *tipping point* is the smallest :math:`\Gamma` at which the
interval includes a value of interest.

References
----------
Tan, Z. (2006). A distributional approach for causal inference using
propensity scores. *Journal of the American Statistical Association*,
101(476), 1619-1637.

Zhao, Q., Small, D. S. and Bhattacharya, B. B. (2019). Sensitivity analysis
for inverse probability weighting estimators via the percentile bootstrap.
*Journal of the Royal Statistical Society Series B*, 81(4), 735-761.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from fewlabels._utils.validation import as_vector, check_alpha
from fewlabels.exceptions import ValidationError

__all__ = ["SensitivityResult", "selection_sensitivity", "tipping_point"]

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class SensitivityResult:
    r"""Bounds on the estimate for one value of :math:`\Gamma`.

    Attributes
    ----------
    gamma:
        Sensitivity parameter.
    estimate:
        Estimate under the assumed probabilities (:math:`\Gamma = 1`).
    lower, upper:
        Smallest and largest estimate compatible with the model.
    ci_lower, ci_upper:
        Percentile bootstrap interval that covers the identified set.
    alpha:
        Error level of the interval.
    """

    gamma: float
    estimate: float
    lower: float
    upper: float
    ci_lower: float
    ci_upper: float
    alpha: float

    def contains(self, value: float) -> bool:
        """Whether the sensitivity interval contains ``value``."""
        return self.ci_lower <= value <= self.ci_upper

    def to_dict(self) -> dict[str, Any]:
        """Return the result as a dictionary."""
        return asdict(self)


def _extreme_mean(r: FloatArray, w_lo: FloatArray, w_hi: FloatArray, upper: bool) -> float:
    """Largest (or smallest) weighted mean over the box ``w_lo <= w <= w_hi``.

    The optimum gives the high weights to the largest (or smallest)
    residuals, so it suffices to scan the sorted cut points.
    """
    order = np.argsort(-r if upper else r, kind="stable")
    rs, lo, hi = r[order], w_lo[order], w_hi[order]
    num_hi = np.concatenate([[0.0], np.cumsum(hi * rs)])
    den_hi = np.concatenate([[0.0], np.cumsum(hi)])
    num_lo = np.concatenate([np.cumsum((lo * rs)[::-1])[::-1], [0.0]])
    den_lo = np.concatenate([np.cumsum(lo[::-1])[::-1], [0.0]])
    means = (num_hi + num_lo) / (den_hi + den_lo)
    return float(means.max() if upper else means.min())


def _bounds(
    resid: FloatArray, inv_pi: FloatArray, base: float, gamma: float
) -> tuple[float, float, float]:
    odds = inv_pi - 1.0
    w_lo = 1.0 + odds / gamma
    w_hi = 1.0 + odds * gamma
    centre = base + float(np.sum(inv_pi * resid) / np.sum(inv_pi))
    lower = base + _extreme_mean(resid, w_lo, w_hi, upper=False)
    upper = base + _extreme_mean(resid, w_lo, w_hi, upper=True)
    return centre, lower, upper


class _Problem:
    def __init__(
        self,
        y: npt.ArrayLike,
        preds_labeled: npt.ArrayLike,
        preds_unlabeled: npt.ArrayLike,
        pi: npt.ArrayLike | None,
        lam: float,
    ) -> None:
        self.y = as_vector(y, "y")
        self.f_lab = as_vector(preds_labeled, "preds_labeled")
        self.f_unl = as_vector(preds_unlabeled, "preds_unlabeled")
        n = self.y.shape[0]
        if self.f_lab.shape[0] != n:
            raise ValidationError("y and preds_labeled must have the same length.")
        if n < 2 or self.f_unl.shape[0] < 1:
            raise ValidationError("At least two labelled and one unlabelled case are needed.")
        n_total = n + self.f_unl.shape[0]
        if pi is None:
            probs = np.full(n, n / n_total)
        else:
            probs = as_vector(pi, "pi")
            if probs.shape != (n,):
                raise ValidationError("pi must have one entry per labelled case.")
            if np.any(probs <= 0) or np.any(probs > 1):
                raise ValidationError("pi must lie in (0, 1].")
        self.inv_pi = 1.0 / probs
        self.lam = float(lam)
        self.resid = self.y - self.lam * self.f_lab

    def base(self, f_lab: FloatArray, f_unl: FloatArray) -> float:
        total = f_lab.sum() + f_unl.sum()
        return float(self.lam * float(total) / (f_lab.shape[0] + f_unl.shape[0]))


def _run(
    problem: _Problem,
    gamma: float,
    alpha: float,
    idx_lab: npt.NDArray[np.intp],
    idx_unl: npt.NDArray[np.intp],
) -> SensitivityResult:
    if not gamma >= 1:
        raise ValidationError("gamma must be at least 1.")
    centre, lower, upper = _bounds(
        problem.resid, problem.inv_pi, problem.base(problem.f_lab, problem.f_unl), gamma
    )
    lows = np.empty(idx_lab.shape[0])
    highs = np.empty(idx_lab.shape[0])
    for b in range(idx_lab.shape[0]):
        il, iu = idx_lab[b], idx_unl[b]
        base = problem.base(problem.f_lab[il], problem.f_unl[iu])
        _, lows[b], highs[b] = _bounds(problem.resid[il], problem.inv_pi[il], base, gamma)
    return SensitivityResult(
        gamma=float(gamma),
        estimate=centre,
        lower=lower,
        upper=upper,
        ci_lower=float(np.quantile(lows, alpha / 2.0)),
        ci_upper=float(np.quantile(highs, 1.0 - alpha / 2.0)),
        alpha=alpha,
    )


def _indices(
    problem: _Problem, n_boot: int, seed: int | np.random.Generator | None
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    if n_boot < 100:
        raise ValidationError("n_boot must be at least 100.")
    rng = np.random.default_rng(seed)
    n, m = problem.y.shape[0], problem.f_unl.shape[0]
    return rng.integers(0, n, (n_boot, n)), rng.integers(0, m, (n_boot, m))


def selection_sensitivity(
    y: npt.ArrayLike,
    preds_labeled: npt.ArrayLike,
    preds_unlabeled: npt.ArrayLike,
    gamma: float | npt.ArrayLike = 1.0,
    pi: npt.ArrayLike | None = None,
    lam: float = 1.0,
    alpha: float = 0.05,
    n_boot: int = 1000,
    seed: int | np.random.Generator | None = None,
) -> SensitivityResult | list[SensitivityResult]:
    r"""Bounds on the prediction-powered estimate under non-random labelling.

    The target is the mean outcome over all cases (labelled and unlabelled).
    The estimator is the mean prediction over all cases plus a weighted
    mean of the labelled residuals :math:`Y_i - \lambda f_i` with weights
    :math:`1 / \pi_i`.

    Parameters
    ----------
    y:
        Outcomes of the labelled cases.
    preds_labeled, preds_unlabeled:
        Predictions of a single annotator for the labelled and unlabelled
        cases.
    gamma:
        One value or a sequence of values of :math:`\Gamma \ge 1`.
    pi:
        Assumed labelling probabilities of the labelled cases. By default
        every case is assumed to be labelled with probability
        ``n / (n + N)``, which is the assumption of ordinary PPI.
    lam:
        Fixed power tuning weight. The default ``1`` is the original PPI
        estimator.
    alpha:
        Error level of the bootstrap interval.
    n_boot:
        Number of bootstrap resamples. The same resamples are used for all
        values of ``gamma``, so the intervals are nested.
    seed:
        Seed for the bootstrap.

    Returns
    -------
    SensitivityResult or list of SensitivityResult

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> y = rng.binomial(1, 0.4, 300)
    >>> f_lab = np.clip(y + rng.normal(0, 0.3, 300), 0, 1)
    >>> f_unl = np.clip(rng.binomial(1, 0.4, 3000) + rng.normal(0, 0.3, 3000), 0, 1)
    >>> res = selection_sensitivity(y, f_lab, f_unl, gamma=[1, 2], seed=1)
    >>> res[1].ci_upper - res[1].ci_lower > res[0].ci_upper - res[0].ci_lower
    True
    """
    level = check_alpha(alpha)
    problem = _Problem(y, preds_labeled, preds_unlabeled, pi, lam)
    idx_lab, idx_unl = _indices(problem, n_boot, seed)
    gammas = np.atleast_1d(np.asarray(gamma, dtype=np.float64))
    results = [_run(problem, float(g), level, idx_lab, idx_unl) for g in gammas]
    if np.ndim(gamma) == 0:
        return results[0]
    return results


def tipping_point(
    y: npt.ArrayLike,
    preds_labeled: npt.ArrayLike,
    preds_unlabeled: npt.ArrayLike,
    null: float,
    pi: npt.ArrayLike | None = None,
    lam: float = 1.0,
    alpha: float = 0.05,
    n_boot: int = 1000,
    max_gamma: float = 100.0,
    tol: float = 1e-3,
    seed: int | np.random.Generator | None = None,
) -> float:
    r"""Smallest :math:`\Gamma` at which the sensitivity interval contains ``null``.

    A large tipping point means that the conclusion survives strong
    departures from random labelling. Returns ``1.0`` if the interval
    already contains ``null`` at :math:`\Gamma = 1`, and ``math.inf`` if it
    excludes ``null`` up to ``max_gamma``.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> y = rng.binomial(1, 0.4, 400)
    >>> f_lab = np.clip(y + rng.normal(0, 0.3, 400), 0, 1)
    >>> f_unl = np.clip(rng.binomial(1, 0.4, 4000) + rng.normal(0, 0.3, 4000), 0, 1)
    >>> g = tipping_point(y, f_lab, f_unl, null=0.3, seed=1)
    >>> 1.0 < g < 100.0
    True
    """
    level = check_alpha(alpha)
    problem = _Problem(y, preds_labeled, preds_unlabeled, pi, lam)
    idx_lab, idx_unl = _indices(problem, n_boot, seed)

    def covers(g: float) -> bool:
        return _run(problem, g, level, idx_lab, idx_unl).contains(null)

    if covers(1.0):
        return 1.0
    if not covers(max_gamma):
        return math.inf
    lo, hi = 0.0, math.log(max_gamma)
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if covers(math.exp(mid)):
            hi = mid
        else:
            lo = mid
    return math.exp(hi)
