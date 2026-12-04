r"""Design parameters for planning a prediction-powered study.

For the estimator of :func:`~fewlabels.estimation.ppi_mean` with optimal
weights, independent rows, ``n`` labels and ``N`` unlabelled predictions,

.. math::

    \operatorname{Var}(\hat\theta) = \frac{\sigma_Y^2}{n}
    \left(1 - \frac{R^2}{1 + n / N}\right),

where :math:`\sigma_Y^2` is the outcome variance and :math:`R^2` is the
share of it explained by the best linear combination of the annotators'
predictions (the squared correlation for a single annotator). These two
numbers, plus a design effect for clustered sampling, are all that is
needed to plan the number of labels.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np
import numpy.typing as npt

from fewlabels._utils.validation import as_matrix, as_vector, check_alpha, check_probability
from fewlabels.exceptions import ValidationError

__all__ = ["DesignParameters", "explained_variance"]


def explained_variance(y: npt.ArrayLike, preds: npt.ArrayLike) -> float:
    r"""Share of the variance of ``y`` explained linearly by ``preds``.

    This is the population :math:`R^2` of the regression of the outcome on
    the predictions (with intercept), estimated by its sample analogue and
    truncated to [0, 1].

    Examples
    --------
    >>> round(explained_variance([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8]), 3)
    0.98
    """
    yv = as_vector(y, "y")
    f = as_matrix(preds, "preds")
    if f.shape[0] != yv.shape[0]:
        raise ValidationError("y and preds must have the same number of rows.")
    if yv.shape[0] <= f.shape[1] + 1:
        raise ValidationError("Not enough rows to estimate the explained variance.")
    yc = yv - yv.mean()
    fc = f - f.mean(axis=0)
    ss_y = float(yc @ yc)
    if ss_y == 0:
        raise ValidationError("y is constant, so the explained variance is not defined.")
    coef = np.linalg.lstsq(fc, yc, rcond=None)[0]
    resid = yc - fc @ coef
    return float(np.clip(1.0 - float(resid @ resid) / ss_y, 0.0, 1.0))


@dataclass(frozen=True)
class DesignParameters:
    """Inputs for sample size planning.

    Attributes
    ----------
    sd_y:
        Standard deviation of the outcome. For a proportion ``p`` it is
        ``sqrt(p (1 - p))``.
    r2:
        Share of the outcome variance explained by the predictions, in
        [0, 1).
    design_effect:
        Variance inflation due to clustered sampling, at least one. See
        :func:`~fewlabels.design.design_effect`.
    """

    sd_y: float
    r2: float
    design_effect: float = 1.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.sd_y) and self.sd_y > 0):
            raise ValidationError("sd_y must be positive.")
        if not 0.0 <= self.r2 < 1.0:
            raise ValidationError("r2 must lie in [0, 1).")
        if not self.design_effect >= 1.0:
            raise ValidationError("design_effect must be at least 1.")

    def with_design_effect(self, design_effect: float) -> DesignParameters:
        """Return a copy with a different design effect."""
        return replace(self, design_effect=float(design_effect))

    def to_dict(self) -> dict[str, Any]:
        """Return the parameters as a dictionary."""
        return asdict(self)

    @classmethod
    def from_proportion(
        cls,
        prevalence: float,
        sensitivity: float,
        specificity: float,
        design_effect: float = 1.0,
    ) -> DesignParameters:
        r"""Parameters for estimating a prevalence with a binary classifier.

        For a binary outcome with prevalence :math:`p` and a binary
        prediction with the given sensitivity and specificity,
        :math:`R^2` is the squared correlation between outcome and
        prediction.

        Examples
        --------
        >>> params = DesignParameters.from_proportion(0.2, 0.9, 0.95)
        >>> round(params.r2, 3)
        0.674
        """
        p = check_probability(prevalence, "prevalence")
        se = check_probability(sensitivity, "sensitivity", open_interval=False)
        sp = check_probability(specificity, "specificity", open_interval=False)
        q = p * se + (1.0 - p) * (1.0 - sp)
        if q in (0.0, 1.0):
            raise ValidationError("The classifier never or always predicts positive.")
        cov = p * se - p * q
        r2 = cov * cov / (p * (1.0 - p) * q * (1.0 - q))
        return cls(math.sqrt(p * (1.0 - p)), min(r2, 1.0 - 1e-12), design_effect)

    @classmethod
    def from_pilot(
        cls,
        y: npt.ArrayLike,
        preds: npt.ArrayLike,
        conservative: bool = True,
        alpha: float = 0.2,
        n_boot: int = 2000,
        design_effect: float = 1.0,
        seed: int | np.random.Generator | None = None,
    ) -> DesignParameters:
        """Estimate the parameters from a labelled pilot sample.

        Parameters
        ----------
        y:
            Pilot outcomes.
        preds:
            Pilot predictions, shape ``(n,)`` or ``(n, K)``.
        conservative:
            Plan with pessimistic values: the upper ``1 - alpha/2`` bootstrap
            quantile of ``sd_y`` and the lower ``alpha/2`` quantile of
            ``r2``. Small pilots give noisy estimates, and an optimistic
            ``r2`` leads to an underpowered study.
        alpha:
            Error level of the bootstrap bounds when ``conservative`` is true.
        n_boot:
            Number of bootstrap resamples.
        design_effect:
            Design effect to store with the parameters.
        seed:
            Seed for the bootstrap.

        Examples
        --------
        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> y = rng.binomial(1, 0.3, 300)
        >>> f = np.clip(y + rng.normal(0, 0.4, 300), 0, 1)
        >>> point = DesignParameters.from_pilot(y, f, conservative=False)
        >>> safe = DesignParameters.from_pilot(y, f, seed=1)
        >>> safe.r2 < point.r2
        True
        """
        yv = as_vector(y, "y")
        f = as_matrix(preds, "preds")
        sd = float(np.std(yv, ddof=1))
        r2 = explained_variance(yv, f)
        if conservative:
            level = check_alpha(alpha)
            if n_boot < 100:
                raise ValidationError("n_boot must be at least 100.")
            rng = np.random.default_rng(seed)
            n = yv.shape[0]
            sds = np.empty(n_boot)
            r2s = np.empty(n_boot)
            for b in range(n_boot):
                idx = rng.integers(0, n, n)
                yb = yv[idx]
                sds[b] = np.std(yb, ddof=1)
                r2s[b] = explained_variance(yb, f[idx]) if sds[b] > 0 else 0.0
            sd = max(sd, float(np.quantile(sds, 1.0 - level / 2.0)))
            r2 = min(r2, float(np.quantile(r2s, level / 2.0)))
        if sd <= 0:
            raise ValidationError("The pilot outcomes are constant.")
        return cls(sd, min(r2, 1.0 - 1e-12), design_effect)
