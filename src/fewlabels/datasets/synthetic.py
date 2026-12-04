"""Synthetic data for examples, tests and simulation studies."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from fewlabels.exceptions import ValidationError

__all__ = ["PPIData", "make_annotator_data", "make_clustered_data", "make_ppi_data"]


@dataclass(frozen=True)
class PPIData:
    """A labelled and an unlabelled sample with AI predictions.

    Attributes
    ----------
    y:
        Outcomes of the labelled cases.
    preds_labeled, preds_unlabeled:
        Predictions, shape ``(n,)`` or ``(n, K)``.
    y_unlabeled:
        Hidden outcomes of the unlabelled cases, for simulation checks.
    truth:
        True population mean.
    clusters_labeled, clusters_unlabeled:
        Cluster labels, if the data are clustered.
    """

    y: npt.NDArray[np.float64]
    preds_labeled: npt.NDArray[np.float64]
    preds_unlabeled: npt.NDArray[np.float64]
    y_unlabeled: npt.NDArray[np.float64]
    truth: float
    clusters_labeled: npt.NDArray[np.int64] | None = None
    clusters_unlabeled: npt.NDArray[np.int64] | None = None


def make_ppi_data(
    n: int,
    n_unlabeled: int,
    prevalence: float = 0.3,
    noise: float = 0.25,
    bias: float = 0.0,
    seed: int | np.random.Generator | None = None,
) -> PPIData:
    """Binary outcomes with a calibrated-looking but noisy model score.

    The prediction is ``clip(y + bias + noise * eps, 0, 1)``.

    Examples
    --------
    >>> data = make_ppi_data(100, 1000, seed=0)
    >>> data.y.shape, data.preds_unlabeled.shape
    ((100,), (1000,))
    """
    if n < 2 or n_unlabeled < 2:
        raise ValidationError("n and n_unlabeled must be at least 2.")
    if not 0 < prevalence < 1:
        raise ValidationError("prevalence must lie in (0, 1).")
    rng = np.random.default_rng(seed)
    y = rng.binomial(1, prevalence, n + n_unlabeled).astype(np.float64)
    f = np.clip(y + bias + noise * rng.normal(size=y.shape[0]), 0.0, 1.0)
    return PPIData(y[:n], f[:n], f[n:], y[n:], float(prevalence))


def make_annotator_data(
    n: int,
    n_unlabeled: int,
    n_annotators: int = 3,
    shared_error: float = 0.6,
    own_error: float = 0.4,
    biases: npt.ArrayLike | None = None,
    seed: int | np.random.Generator | None = None,
) -> PPIData:
    """Continuous outcomes rated by several annotators with correlated errors.

    Each annotator predicts ``y + bias_k + shared_error * s + own_error * e_k``
    with a shared error ``s`` common to all annotators, so the error
    correlation is ``shared_error**2 / (shared_error**2 + own_error**2)``.

    Examples
    --------
    >>> data = make_annotator_data(200, 2000, n_annotators=4, seed=0)
    >>> data.preds_labeled.shape
    (200, 4)
    """
    if n_annotators < 1:
        raise ValidationError("n_annotators must be positive.")
    rng = np.random.default_rng(seed)
    total = n + n_unlabeled
    y = rng.normal(size=total)
    b = np.zeros(n_annotators) if biases is None else np.asarray(biases, dtype=np.float64)
    if b.shape != (n_annotators,):
        raise ValidationError("biases must have one entry per annotator.")
    shared = rng.normal(size=(total, 1))
    own = rng.normal(size=(total, n_annotators))
    f = y[:, None] + b + shared_error * shared + own_error * own
    return PPIData(y[:n], f[:n], f[n:], y[n:], 0.0)


def make_clustered_data(
    n_clusters: int,
    n_clusters_unlabeled: int,
    cluster_size: int = 5,
    icc: float = 0.3,
    noise: float = 0.5,
    seed: int | np.random.Generator | None = None,
) -> PPIData:
    """Continuous outcomes in clusters, such as several images per patient.

    Outcomes have unit variance with intra-cluster correlation ``icc``.
    Model errors share the same cluster structure.

    Examples
    --------
    >>> data = make_clustered_data(50, 500, cluster_size=4, seed=0)
    >>> data.y.shape, int(data.clusters_labeled.max()) + 1
    ((200,), 50)
    """
    if not 0 <= icc < 1:
        raise ValidationError("icc must lie in [0, 1).")
    if n_clusters < 2 or n_clusters_unlabeled < 2 or cluster_size < 1:
        raise ValidationError("Need at least two clusters per sample and positive cluster size.")
    rng = np.random.default_rng(seed)
    g_total = n_clusters + n_clusters_unlabeled
    cluster = np.repeat(np.arange(g_total), cluster_size)
    effect = rng.normal(scale=np.sqrt(icc), size=g_total)[cluster]
    y = effect + rng.normal(scale=np.sqrt(1 - icc), size=cluster.shape[0])
    err_cluster = rng.normal(scale=noise * np.sqrt(icc), size=g_total)[cluster]
    f = y + err_cluster + rng.normal(scale=noise * np.sqrt(1 - icc), size=cluster.shape[0])
    cut = n_clusters * cluster_size
    return PPIData(
        y[:cut],
        f[:cut],
        f[cut:],
        y[cut:],
        0.0,
        cluster[:cut].astype(np.int64),
        cluster[cut:].astype(np.int64),
    )
