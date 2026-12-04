"""Input validation and small numerical helpers."""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Literal, cast

import numpy as np
import numpy.typing as npt

from fewlabels.exceptions import ValidationError

__all__ = [
    "Alternative",
    "as_matrix",
    "as_vector",
    "check_alpha",
    "check_alternative",
    "check_clusters",
    "check_probability",
    "normal_cdf",
    "normal_quantile",
]

Alternative = Literal["two-sided", "larger", "smaller"]
"""Alternative hypothesis, using the names of ppi_py and statsmodels."""

FloatArray = npt.NDArray[np.float64]

_STANDARD_NORMAL = NormalDist()


def normal_quantile(p: float) -> float:
    """Quantile function of the standard normal distribution."""
    return _STANDARD_NORMAL.inv_cdf(p)


def normal_cdf(x: float) -> float:
    """Distribution function of the standard normal distribution."""
    return _STANDARD_NORMAL.cdf(x)


def check_alpha(alpha: float, name: str = "alpha") -> float:
    """Return ``alpha`` as a float after checking that it lies in (0, 1)."""
    value = float(alpha)
    if not 0.0 < value < 1.0:
        raise ValidationError(f"{name} must lie strictly between 0 and 1, got {alpha!r}.")
    return value


def check_probability(value: float, name: str, *, open_interval: bool = True) -> float:
    """Check that ``value`` is a probability, in (0, 1) or [0, 1]."""
    result = float(value)
    ok = 0.0 < result < 1.0 if open_interval else 0.0 <= result <= 1.0
    if not math.isfinite(result) or not ok:
        bounds = "(0, 1)" if open_interval else "[0, 1]"
        raise ValidationError(f"{name} must lie in {bounds}, got {value!r}.")
    return result


def check_alternative(alternative: str) -> Alternative:
    """Check that ``alternative`` is ``two-sided``, ``larger`` or ``smaller``."""
    if alternative not in ("two-sided", "larger", "smaller"):
        raise ValidationError(
            f"alternative must be 'two-sided', 'larger' or 'smaller', got {alternative!r}."
        )
    return cast(Alternative, alternative)


def as_vector(x: npt.ArrayLike, name: str, *, allow_nan: bool = False) -> FloatArray:
    """Convert ``x`` to a one dimensional float array."""
    try:
        arr = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be numeric.") from exc
    arr = np.atleast_1d(arr)
    if arr.ndim != 1:
        raise ValidationError(f"{name} must be one dimensional, got shape {arr.shape}.")
    bad = ~np.isfinite(arr) if not allow_nan else np.isinf(arr)
    if np.any(bad):
        raise ValidationError(f"{name} contains non-finite values.")
    return arr


def as_matrix(x: npt.ArrayLike, name: str) -> FloatArray:
    """Convert predictions to a two dimensional array of shape (n, K)."""
    try:
        arr = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be numeric.") from exc
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValidationError(f"{name} must be one or two dimensional, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValidationError(f"{name} contains non-finite values.")
    return arr


def check_clusters(
    clusters: npt.ArrayLike | None, n: int, name: str
) -> npt.NDArray[np.intp] | None:
    """Encode cluster labels as integer codes, or return ``None``."""
    if clusters is None:
        return None
    arr = np.atleast_1d(np.asarray(clusters))
    if arr.ndim != 1 or arr.shape[0] != n:
        raise ValidationError(f"{name} must be one dimensional with length {n}.")
    _, codes = np.unique(arr, return_inverse=True)
    if int(codes.max()) + 1 < 2:
        raise ValidationError(f"{name} must contain at least two clusters.")
    return cast(npt.NDArray[np.intp], codes.astype(np.intp))
