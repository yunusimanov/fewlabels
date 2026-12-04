"""Drop-in functions with the signatures and numerics of ``ppi_py``.

These functions reproduce the mean estimation interface of the ``ppi_py``
package (``ppi_mean_pointestimate``, ``ppi_mean_ci``, ``ppi_mean_pval``,
``classical_mean_ci``), so that existing code can switch to fewlabels by
changing one import:

.. code-block:: python

    from fewlabels.compat import ppi_mean_ci  # instead of: from ppi_py import ppi_mean_ci

The numerics follow ppi_py: the power tuning weight is computed from the
pooled prediction variance and clipped to [0, 1], standard deviations use
``ddof=0``, and outputs are arrays with one entry per column of ``Y``. One
difference is deliberate: when ``lam`` is ``None``, ``ppi_mean_ci`` here
honours ``alternative`` (ppi_py 0.2 falls back to a two-sided interval).

For new code the richer :func:`fewlabels.ppi_mean` is recommended. It adds
several annotators, cluster-robust variances and a result object.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from fewlabels._utils.validation import check_alpha, check_alternative, normal_cdf
from fewlabels.estimation.ppi import normal_interval
from fewlabels.exceptions import ValidationError

__all__ = [
    "classical_mean_ci",
    "ppi_mean_ci",
    "ppi_mean_pointestimate",
    "ppi_mean_pval",
]

FloatArray = npt.NDArray[np.float64]


def _as_2d(x: npt.ArrayLike, name: str) -> FloatArray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValidationError(f"{name} must be one or two dimensional.")
    return arr


def _weights(n: int, w: npt.ArrayLike | None) -> FloatArray:
    if w is None:
        return np.ones((n, 1))
    arr = np.asarray(w, dtype=np.float64).reshape(-1)
    if arr.shape[0] != n or np.any(arr < 0) or arr.sum() <= 0:
        raise ValidationError("Weights must be nonnegative, not all zero and match the data.")
    return (arr / arr.sum() * n)[:, None]


def _prepare(
    Y: npt.ArrayLike,
    Yhat: npt.ArrayLike,
    Yhat_unlabeled: npt.ArrayLike,
    w: npt.ArrayLike | None,
    w_unlabeled: npt.ArrayLike | None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    y = _as_2d(Y, "Y")
    f = _as_2d(Yhat, "Yhat")
    u = _as_2d(Yhat_unlabeled, "Yhat_unlabeled")
    if y.shape != f.shape or u.shape[1] != y.shape[1]:
        raise ValidationError("Y, Yhat and Yhat_unlabeled have incompatible shapes.")
    return y, f, u, _weights(y.shape[0], w), _weights(u.shape[0], w_unlabeled)


def _optimal_lam(
    y: FloatArray,
    f: FloatArray,
    u: FloatArray,
    w: FloatArray,
    wu: FloatArray,
    clip: bool,
    optim_mode: str,
) -> float | FloatArray:
    n, nu = y.shape[0], u.shape[0]
    point = (wu * u).mean(0) + (w * (y - f)).mean(0)
    g = w * (y - point)
    gh = w * (f - point)
    ghu = wu * (u - point)
    gc = g - g.mean(0)
    ghc = gh - gh.mean(0)
    cov = (gc.T @ ghc + ghc.T @ gc) / n
    d = y.shape[1]
    var_hat = np.cov(np.concatenate([gh, ghu], axis=0).T).reshape(d, d)
    lam: float | FloatArray
    if optim_mode == "overall":
        lam = float(np.trace(cov) / (2.0 * (1.0 + n / nu) * np.trace(var_hat)))
    elif optim_mode == "element":
        lam = np.diag(cov) / (2.0 * (1.0 + n / nu) * np.diag(var_hat))
    else:
        raise ValidationError("lam_optim_mode must be 'overall' or 'element'.")
    if clip:
        lam = np.clip(lam, 0.0, 1.0) if isinstance(lam, np.ndarray) else min(max(lam, 0.0), 1.0)
    return lam


def ppi_mean_pointestimate(
    Y: npt.ArrayLike,
    Yhat: npt.ArrayLike,
    Yhat_unlabeled: npt.ArrayLike,
    lam: float | npt.ArrayLike | None = None,
    coord: int | None = None,
    w: npt.ArrayLike | None = None,
    w_unlabeled: npt.ArrayLike | None = None,
    lam_optim_mode: str = "overall",
) -> FloatArray:
    """Prediction-powered point estimate of the mean (ppi_py interface).

    ``lam=None`` estimates the power tuning weight, ``lam=1`` gives PPI and
    ``lam=0`` the classical mean. ``coord`` is accepted for compatibility
    and ignored, as in ppi_py's mean estimator.

    Examples
    --------
    >>> import numpy as np
    >>> ppi_mean_pointestimate(np.array([1.0, 0.0]), np.array([1.0, 0.0]),
    ...                        np.array([1.0, 1.0, 0.0, 1.0]), lam=1).round(3).tolist()
    [0.75]
    """
    y, f, u, wl, wu = _prepare(Y, Yhat, Yhat_unlabeled, w, w_unlabeled)
    lam_value = (
        _optimal_lam(y, f, u, wl, wu, clip=True, optim_mode=lam_optim_mode)
        if lam is None
        else np.asarray(lam, dtype=np.float64)
    )
    result: FloatArray = (wu * lam_value * u).mean(0) + (wl * (y - lam_value * f)).mean(0)
    return result


def ppi_mean_ci(
    Y: npt.ArrayLike,
    Yhat: npt.ArrayLike,
    Yhat_unlabeled: npt.ArrayLike,
    alpha: float = 0.1,
    alternative: str = "two-sided",
    lam: float | npt.ArrayLike | None = None,
    coord: int | None = None,
    w: npt.ArrayLike | None = None,
    w_unlabeled: npt.ArrayLike | None = None,
    lam_optim_mode: str = "overall",
) -> tuple[FloatArray, FloatArray]:
    """Prediction-powered confidence interval for the mean (ppi_py interface).

    Note the ppi_py default ``alpha=0.1`` (90 % intervals).

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> y = rng.normal(size=100)
    >>> lower, upper = ppi_mean_ci(y, y + rng.normal(0, 0.1, 100), rng.normal(size=1000))
    >>> bool(lower[0] < upper[0])
    True
    """
    level = check_alpha(alpha)
    alt = check_alternative(alternative)
    y, f, u, wl, wu = _prepare(Y, Yhat, Yhat_unlabeled, w, w_unlabeled)
    n, nu = y.shape[0], u.shape[0]
    lam_value = (
        _optimal_lam(y, f, u, wl, wu, clip=True, optim_mode=lam_optim_mode)
        if lam is None
        else np.asarray(lam, dtype=np.float64)
    )
    estimate = (wu * lam_value * u).mean(0) + (wl * (y - lam_value * f)).mean(0)
    imputed_std = (wu * (lam_value * u)).std(0) / np.sqrt(nu)
    rectifier_std = (wl * (y - lam_value * f)).std(0) / np.sqrt(n)
    se = np.sqrt(imputed_std**2 + rectifier_std**2)
    bounds = [
        normal_interval(float(e), float(s), level, alt) for e, s in zip(estimate, se, strict=True)
    ]
    return np.array([b[0] for b in bounds]), np.array([b[1] for b in bounds])


def ppi_mean_pval(
    Y: npt.ArrayLike,
    Yhat: npt.ArrayLike,
    Yhat_unlabeled: npt.ArrayLike,
    null: float = 0.0,
    alternative: str = "two-sided",
    lam: float | npt.ArrayLike | None = None,
    coord: int | None = None,
    w: npt.ArrayLike | None = None,
    w_unlabeled: npt.ArrayLike | None = None,
    lam_optim_mode: str = "overall",
) -> FloatArray:
    """Prediction-powered p-value for the mean (ppi_py interface).

    As in ppi_py, the estimated weight is not clipped in this function.

    Examples
    --------
    >>> import numpy as np
    >>> y = np.array([1.0, 1.2, 0.9, 1.1, 1.0, 0.95])
    >>> p = ppi_mean_pval(y, y, np.array([1.0, 1.05, 0.98, 1.02]), null=0.0)
    >>> bool(p[0] < 1e-6)
    True
    """
    alt = check_alternative(alternative)
    y, f, u, wl, wu = _prepare(Y, Yhat, Yhat_unlabeled, w, w_unlabeled)
    n, nu = y.shape[0], u.shape[0]
    lam_value = (
        _optimal_lam(y, f, u, wl, wu, clip=False, optim_mode=lam_optim_mode)
        if lam is None
        else np.asarray(lam, dtype=np.float64)
    )
    rect = wl * y - lam_value * wl * f
    imp = wu * lam_value * u
    estimate = imp.mean(0) + rect.mean(0)
    se = np.maximum(np.sqrt(imp.std(0) ** 2 / nu + rect.std(0) ** 2 / n), 1e-16)
    z = (estimate - float(null)) / se
    if alt == "two-sided":
        p = [2.0 * (1.0 - normal_cdf(abs(float(v)))) for v in z]
    elif alt == "larger":
        p = [1.0 - normal_cdf(float(v)) for v in z]
    else:
        p = [normal_cdf(float(v)) for v in z]
    return np.asarray(p)


def classical_mean_ci(
    Y: npt.ArrayLike,
    w: npt.ArrayLike | None = None,
    alpha: float = 0.1,
    alternative: str = "two-sided",
) -> tuple[float, float]:
    """Classical normal confidence interval for the mean (ppi_py interface).

    Examples
    --------
    >>> lower, upper = classical_mean_ci([0.0, 1.0, 1.0, 1.0])
    >>> bool(lower < 0.75 < upper)
    True
    """
    level = check_alpha(alpha)
    alt = check_alternative(alternative)
    y = np.asarray(Y, dtype=np.float64).reshape(-1)
    n = y.shape[0]
    if w is not None:
        y = _weights(n, w)[:, 0] * y
    return normal_interval(float(y.mean()), float(y.std() / np.sqrt(n)), level, alt)
