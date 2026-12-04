"""Coverage, interval width and planning accuracy of the estimators.

Run with ``python benchmarks/bench_coverage.py``. The script prints a small
table; it is not part of the test suite.
"""

from __future__ import annotations

import time

import numpy as np

import fewlabels as fl
from fewlabels.datasets import make_annotator_data, make_clustered_data, make_ppi_data

REPS = 500
ALPHA = 0.1


def single_annotator() -> None:
    print(f"One annotator, n = 200, N = 5000, {REPS} repetitions, nominal coverage 0.90")
    print(f"  {'noise':>5}  {'coverage':>8}  {'width':>7}  {'classical':>9}  {'planned':>7}")
    for noise in (0.1, 0.3, 0.6, 1.5):
        hits, widths, classic = [], [], []
        for seed in range(REPS):
            d = make_ppi_data(200, 5000, prevalence=0.3, noise=noise, seed=seed)
            r = fl.ppi_mean(d.y, d.preds_labeled, d.preds_unlabeled, alpha=ALPHA)
            hits.append(r.ci_lower <= d.truth <= r.ci_upper)
            widths.append(r.width)
            classic.append(fl.classical_mean(d.y, alpha=ALPHA).width)
        big = make_ppi_data(100_000, 10, prevalence=0.3, noise=noise, seed=10_000)
        params = fl.DesignParameters(
            float(np.std(big.y)), fl.design.explained_variance(big.y, big.preds_labeled)
        )
        planned = 2 * fl.half_width(200, 5000, params, alpha=ALPHA)
        print(
            f"  {noise:>5}  {np.mean(hits):>8.3f}  {np.mean(widths):>7.4f}  "
            f"{np.mean(classic):>9.4f}  {planned:>7.4f}"
        )


def annotators_and_clusters() -> None:
    hits_multi, hits_cl, hits_naive = [], [], []
    for seed in range(REPS):
        d = make_annotator_data(200, 5000, n_annotators=3, biases=[0.3, -0.2, 0.1], seed=seed)
        r = fl.ppi_mean(d.y, d.preds_labeled, d.preds_unlabeled, alpha=ALPHA)
        hits_multi.append(r.ci_lower <= d.truth <= r.ci_upper)
        c = make_clustered_data(40, 400, cluster_size=10, icc=0.5, seed=seed)
        robust = fl.ppi_mean(
            c.y,
            c.preds_labeled,
            c.preds_unlabeled,
            alpha=ALPHA,
            clusters_labeled=c.clusters_labeled,
            clusters_unlabeled=c.clusters_unlabeled,
        )
        naive = fl.ppi_mean(c.y, c.preds_labeled, c.preds_unlabeled, alpha=ALPHA)
        hits_cl.append(robust.ci_lower <= c.truth <= robust.ci_upper)
        hits_naive.append(naive.ci_lower <= c.truth <= naive.ci_upper)
    print("\nCoverage of 90% intervals")
    print(f"  three correlated, biased annotators: {np.mean(hits_multi):.3f}")
    print(f"  clustered data, cluster-robust:      {np.mean(hits_cl):.3f}")
    print(f"  clustered data, ignoring clusters:   {np.mean(hits_naive):.3f}")


def speed() -> None:
    d = make_ppi_data(10_000, 1_000_000, seed=0)
    start = time.perf_counter()
    fl.ppi_mean(d.y, d.preds_labeled, d.preds_unlabeled)
    print(f"\nppi_mean with n = 10 000 and N = 1 000 000: {time.perf_counter() - start:.3f} s")


if __name__ == "__main__":
    single_annotator()
    annotators_and_clusters()
    speed()
