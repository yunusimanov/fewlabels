"""Covariance of sample means, with optional cluster-robust correction."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from fewlabels.exceptions import ValidationError

__all__ = ["mean_covariance"]


def mean_covariance(
    z: npt.NDArray[np.float64], clusters: npt.NDArray[np.intp] | None = None
) -> npt.NDArray[np.float64]:
    r"""Estimate the covariance matrix of the column means of ``z``.

    Without clusters the rows are treated as independent and the result is
    the sample covariance (``ddof=1``) divided by the number of rows. With
    clusters, rows in the same cluster may be dependent and the estimate is
    the cluster-robust (sandwich) form

    .. math::

        \frac{G}{G - 1} \frac{1}{n^2} \sum_{g=1}^{G} T_g T_g^\top, \qquad
        T_g = \sum_{i \in g} (z_i - \bar z),

    which reduces to the independent case when every row is its own cluster.

    Parameters
    ----------
    z:
        Array of shape ``(n, k)``.
    clusters:
        Integer cluster codes of length ``n``, or ``None``.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(k, k)``.
    """
    n, k = z.shape
    if n < 2:
        raise ValidationError("At least two observations are needed to estimate a variance.")
    centred = z - z.mean(axis=0)
    if clusters is None:
        iid: npt.NDArray[np.float64] = (centred.T @ centred) / (n - 1) / n
        return iid
    n_groups = int(clusters.max()) + 1
    totals = np.zeros((n_groups, k))
    np.add.at(totals, clusters, centred)
    result: npt.NDArray[np.float64] = n_groups / (n_groups - 1) * (totals.T @ totals) / (n * n)
    return result
