"""Simulation checks of confidence interval coverage.

Each test repeats an experiment many times and checks that the empirical
coverage is within a binomial tolerance of the nominal level.
"""

from __future__ import annotations

import numpy as np

from fewlabels.datasets import make_annotator_data, make_clustered_data, make_ppi_data
from fewlabels.estimation import inclusion_probabilities, ipw_ppi_mean, poisson_sample, ppi_mean

REPS = 400
ALPHA = 0.1


def _lower_tolerance(alpha: float, reps: int) -> float:
    return 1 - alpha - 3.0 * np.sqrt(alpha * (1 - alpha) / reps)


def test_ppi_coverage_binary() -> None:
    hits = 0
    for seed in range(REPS):
        data = make_ppi_data(150, 3000, prevalence=0.25, seed=seed)
        r = ppi_mean(data.y, data.preds_labeled, data.preds_unlabeled, alpha=ALPHA)
        hits += r.ci_lower <= data.truth <= r.ci_upper
    assert hits / REPS >= _lower_tolerance(ALPHA, REPS)


def test_ppi_coverage_with_biased_model() -> None:
    hits = 0
    for seed in range(REPS):
        data = make_ppi_data(150, 3000, prevalence=0.25, bias=0.2, seed=1000 + seed)
        r = ppi_mean(data.y, data.preds_labeled, data.preds_unlabeled, alpha=ALPHA)
        hits += r.ci_lower <= data.truth <= r.ci_upper
    assert hits / REPS >= _lower_tolerance(ALPHA, REPS)


def test_multi_annotator_coverage() -> None:
    hits = 0
    for seed in range(REPS):
        data = make_annotator_data(150, 3000, n_annotators=3, biases=[0.3, -0.2, 0.1], seed=seed)
        r = ppi_mean(data.y, data.preds_labeled, data.preds_unlabeled, alpha=ALPHA)
        hits += r.ci_lower <= data.truth <= r.ci_upper
    assert hits / REPS >= _lower_tolerance(ALPHA, REPS)


def test_cluster_robust_coverage_and_naive_undercoverage() -> None:
    robust_hits = naive_hits = 0
    for seed in range(REPS):
        data = make_clustered_data(40, 400, cluster_size=10, icc=0.5, seed=seed)
        kwargs = {"alpha": ALPHA}
        naive = ppi_mean(data.y, data.preds_labeled, data.preds_unlabeled, **kwargs)  # type: ignore[arg-type]
        robust = ppi_mean(
            data.y,
            data.preds_labeled,
            data.preds_unlabeled,
            clusters_labeled=data.clusters_labeled,
            clusters_unlabeled=data.clusters_unlabeled,
            **kwargs,  # type: ignore[arg-type]
        )
        truth = data.truth
        robust_hits += robust.ci_lower <= truth <= robust.ci_upper
        naive_hits += naive.ci_lower <= truth <= naive.ci_upper
    assert robust_hits / REPS >= _lower_tolerance(ALPHA, REPS) - 0.02
    assert naive_hits / REPS < robust_hits / REPS


def test_ipw_coverage_under_selection() -> None:
    hits = 0
    for seed in range(REPS):
        rng = np.random.default_rng(seed)
        f = rng.beta(2, 5, 4000)
        y = rng.binomial(1, f).astype(float)
        pi = inclusion_probabilities(np.sqrt(f * (1 - f)), 300, floor=0.01)
        lab = poisson_sample(pi, rng)
        r = ipw_ppi_mean(np.where(lab, y, np.nan), f, lab, pi, alpha=ALPHA)
        hits += r.ci_lower <= 2 / 7 <= r.ci_upper
    assert hits / REPS >= _lower_tolerance(ALPHA, REPS)
