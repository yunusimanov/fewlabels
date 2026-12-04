r"""Diagnostics for several AI annotators with possibly correlated errors.

When several models (or several prompts of one model) label the same
cases, their errors are often correlated: they share training data,
architectures and blind spots. Averaging correlated annotators helps less
than averaging independent ones, and treating them as independent
overstates the precision.

:func:`annotator_report` measures the error correlation and summarises how
much each annotator, and the optimal combination used by
:func:`~fewlabels.estimation.ppi_mean`, reduces the variance.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from fewlabels._utils.validation import as_matrix, as_vector
from fewlabels.design.pilot import explained_variance
from fewlabels.exceptions import ValidationError

__all__ = ["AnnotatorReport", "annotator_report"]


@dataclass(frozen=True)
class AnnotatorReport:
    r"""Summary of the annotators' agreement with the gold labels.

    Attributes
    ----------
    names:
        Annotator names.
    bias:
        Mean error ``pred - y`` of each annotator.
    error_sd:
        Standard deviation of each annotator's error.
    error_correlation:
        Correlation matrix of the errors, shape ``(K, K)``.
    mean_error_correlation:
        Average off-diagonal error correlation.
    effective_annotators:
        :math:`K / (1 + (K - 1) \bar\rho)`, the number of independent
        annotators that would give the same benefit from averaging.
    r2_single:
        Share of the outcome variance explained by each annotator alone.
    r2_average:
        Share explained by the simple average of all annotators.
    r2_combined:
        Share explained by the best linear combination, which is what
        :func:`~fewlabels.estimation.ppi_mean` approximately achieves.
    """

    names: tuple[str, ...]
    bias: tuple[float, ...]
    error_sd: tuple[float, ...]
    error_correlation: tuple[tuple[float, ...], ...]
    mean_error_correlation: float
    effective_annotators: float
    r2_single: tuple[float, ...]
    r2_average: float
    r2_combined: float
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Return the report as a dictionary."""
        return {
            "names": list(self.names),
            "bias": list(self.bias),
            "error_sd": list(self.error_sd),
            "error_correlation": [list(row) for row in self.error_correlation],
            "mean_error_correlation": self.mean_error_correlation,
            "effective_annotators": self.effective_annotators,
            "r2_single": list(self.r2_single),
            "r2_average": self.r2_average,
            "r2_combined": self.r2_combined,
            "notes": list(self.notes),
        }

    def summary(self) -> str:
        """Plain text table of the report."""
        width = max(len(n) for n in self.names)
        lines = [f"{'annotator':<{width}}  {'bias':>8}  {'error sd':>8}  {'R2':>6}"]
        for name, b, s, r in zip(self.names, self.bias, self.error_sd, self.r2_single, strict=True):
            lines.append(f"{name:<{width}}  {b:>8.4f}  {s:>8.4f}  {r:>6.3f}")
        lines.append(f"mean error correlation: {self.mean_error_correlation:.3f}")
        lines.append(f"effective independent annotators: {self.effective_annotators:.2f}")
        lines.append(f"R2 of simple average: {self.r2_average:.3f}")
        lines.append(f"R2 of optimal combination: {self.r2_combined:.3f}")
        lines.extend(self.notes)
        return "\n".join(lines)


def annotator_report(
    y: npt.ArrayLike, preds: npt.ArrayLike, names: Sequence[str] | None = None
) -> AnnotatorReport:
    """Measure bias, error correlation and usefulness of several annotators.

    Parameters
    ----------
    y:
        Gold-standard outcomes of the labelled cases.
    preds:
        Predictions of ``K`` annotators, shape ``(n, K)``.
    names:
        Optional annotator names.

    Returns
    -------
    AnnotatorReport

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> y = rng.normal(size=500)
    >>> shared = rng.normal(size=500)
    >>> preds = np.column_stack([y + shared + rng.normal(size=500) for _ in range(3)])
    >>> report = annotator_report(y, preds)
    >>> round(report.mean_error_correlation, 1)
    0.5
    """
    yv = as_vector(y, "y")
    f = as_matrix(preds, "preds")
    n, k = f.shape
    if yv.shape[0] != n:
        raise ValidationError("y and preds must have the same number of rows.")
    if n < k + 3:
        raise ValidationError("Not enough labelled cases for this many annotators.")
    labels = tuple(names) if names is not None else tuple(f"annotator_{j + 1}" for j in range(k))
    if len(labels) != k:
        raise ValidationError(f"names must have {k} entries.")
    errors = f - yv[:, None]
    sd = errors.std(axis=0, ddof=1)
    notes: list[str] = []
    if k > 1:
        if np.any(sd == 0):
            raise ValidationError("An annotator agrees perfectly with the labels.")
        corr = np.atleast_2d(np.asarray(np.corrcoef(errors, rowvar=False), dtype=np.float64))
        off = corr[~np.eye(k, dtype=bool)]
        mean_corr = float(off.mean())
        k_eff = k / (1.0 + (k - 1) * mean_corr) if mean_corr > -1.0 / (k - 1) else math.inf
        if mean_corr > 0.5:
            notes.append("Errors are strongly correlated: extra annotators add little information.")
    else:
        corr = np.ones((1, 1))
        mean_corr = math.nan
        k_eff = 1.0
    r2_single = tuple(explained_variance(yv, f[:, j]) for j in range(k))
    r2_average = explained_variance(yv, f.mean(axis=1))
    r2_combined = explained_variance(yv, f)
    if r2_combined - max(r2_single) > 0.05:
        notes.append("Combining annotators explains clearly more variance than the best one.")
    return AnnotatorReport(
        names=labels,
        bias=tuple(float(v) for v in errors.mean(axis=0)),
        error_sd=tuple(float(v) for v in sd),
        error_correlation=tuple(tuple(float(v) for v in row) for row in corr),
        mean_error_correlation=mean_corr,
        effective_annotators=float(k_eff),
        r2_single=r2_single,
        r2_average=r2_average,
        r2_combined=r2_combined,
        notes=tuple(notes),
    )
