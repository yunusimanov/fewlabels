from __future__ import annotations

import math

import numpy as np
import pytest

from fewlabels.datasets import make_annotator_data, make_clustered_data, make_ppi_data
from fewlabels.estimation import classical_mean, normal_interval, ppi_mean
from fewlabels.estimation._variance import mean_covariance
from fewlabels.exceptions import ValidationError


def test_ppi_beats_classical() -> None:
    data = make_ppi_data(300, 20000, seed=0)
    result = ppi_mean(data.y, data.preds_labeled, data.preds_unlabeled)
    assert result.std_error < result.classical_std_error
    assert result.effective_labels > 300
    assert 0 < result.variance_ratio < 1
    assert result.ci_lower < result.estimate < result.ci_upper
    assert result.method == "ppi++"


def test_lam_zero_is_classical() -> None:
    data = make_ppi_data(200, 2000, seed=1)
    ppi0 = ppi_mean(data.y, data.preds_labeled, data.preds_unlabeled, lam=0)
    classic = classical_mean(data.y)
    assert ppi0.estimate == pytest.approx(classic.estimate)
    assert ppi0.std_error == pytest.approx(classic.std_error)
    assert ppi0.method == "classical"


def test_lam_one_matches_vanilla_formula() -> None:
    data = make_ppi_data(150, 1500, seed=2)
    result = ppi_mean(data.y, data.preds_labeled, data.preds_unlabeled, lam=1)
    expected = data.preds_unlabeled.mean() + (data.y - data.preds_labeled).mean()
    assert result.estimate == pytest.approx(expected)
    se = math.sqrt(
        np.var(data.y - data.preds_labeled, ddof=1) / 150
        + np.var(data.preds_unlabeled, ddof=1) / 1500
    )
    assert result.std_error == pytest.approx(se)


def test_optimal_lam_minimises_variance() -> None:
    data = make_ppi_data(200, 1000, seed=3, noise=0.6)
    opt = ppi_mean(data.y, data.preds_labeled, data.preds_unlabeled, clip=False)
    for lam in np.linspace(0, 1.5, 16):
        other = ppi_mean(data.y, data.preds_labeled, data.preds_unlabeled, lam=float(lam))
        assert opt.std_error <= other.std_error + 1e-12


def test_clip_keeps_single_lam_in_unit_interval(rng: np.random.Generator) -> None:
    y = rng.normal(size=200)
    f = -y + rng.normal(0, 0.1, 200)
    u = rng.normal(size=2000)
    assert ppi_mean(y, f, u).lam == (0.0,)
    assert ppi_mean(y, f, u, clip=False).lam[0] < 0


def test_multiple_annotators_use_correlation() -> None:
    data = make_annotator_data(400, 20000, n_annotators=3, seed=4)
    multi = ppi_mean(data.y, data.preds_labeled, data.preds_unlabeled)
    single = ppi_mean(data.y, data.preds_labeled[:, 0], data.preds_unlabeled[:, 0])
    assert len(multi.lam) == 3
    assert multi.method == "ppi++ (multi)"
    assert multi.std_error <= single.std_error


def test_scalar_lam_broadcasts_to_annotators() -> None:
    data = make_annotator_data(100, 1000, n_annotators=2, seed=5)
    result = ppi_mean(data.y, data.preds_labeled, data.preds_unlabeled, lam=0.5)
    assert result.lam == (0.5, 0.5)


def test_ridge_shrinks_weights() -> None:
    data = make_annotator_data(100, 1000, n_annotators=3, shared_error=1.0, seed=6)
    plain = ppi_mean(data.y, data.preds_labeled, data.preds_unlabeled)
    ridged = ppi_mean(data.y, data.preds_labeled, data.preds_unlabeled, ridge=5.0)
    assert np.linalg.norm(ridged.lam) < np.linalg.norm(plain.lam)


def test_clusters_widen_interval() -> None:
    data = make_clustered_data(60, 600, cluster_size=8, icc=0.5, seed=7)
    naive = ppi_mean(data.y, data.preds_labeled, data.preds_unlabeled)
    robust = ppi_mean(
        data.y,
        data.preds_labeled,
        data.preds_unlabeled,
        clusters_labeled=data.clusters_labeled,
        clusters_unlabeled=data.clusters_unlabeled,
    )
    assert robust.clustered
    assert robust.std_error > naive.std_error


def test_singleton_clusters_equal_iid(rng: np.random.Generator) -> None:
    z = rng.normal(size=(50, 2))
    np.testing.assert_allclose(mean_covariance(z), mean_covariance(z, np.arange(50)))


@pytest.mark.parametrize("alternative", ["larger", "smaller"])
def test_one_sided(alternative: str) -> None:
    data = make_ppi_data(100, 1000, seed=8)
    result = ppi_mean(
        data.y,
        data.preds_labeled,
        data.preds_unlabeled,
        alternative=alternative,  # type: ignore[arg-type]
    )
    assert math.isinf(result.width)
    assert 0 <= result.pvalue(0.3) <= 1


def test_pvalue_two_sided() -> None:
    data = make_ppi_data(300, 3000, seed=9, prevalence=0.3)
    result = ppi_mean(data.y, data.preds_labeled, data.preds_unlabeled)
    assert result.pvalue(0.6) < 1e-6
    assert result.pvalue(result.estimate) == pytest.approx(1.0)


def test_normal_interval_conventions() -> None:
    lo, hi = normal_interval(0.0, 1.0, 0.05, "two-sided")
    assert lo == pytest.approx(-1.959964, abs=1e-5)
    assert hi == pytest.approx(1.959964, abs=1e-5)
    assert normal_interval(0.0, 1.0, 0.05, "larger")[1] == math.inf
    assert normal_interval(0.0, 1.0, 0.05, "smaller")[0] == -math.inf


def test_to_dict() -> None:
    data = make_ppi_data(50, 500, seed=10)
    out = ppi_mean(data.y, data.preds_labeled, data.preds_unlabeled).to_dict()
    assert {"estimate", "ci_lower", "effective_labels", "lam"} <= set(out)
    assert isinstance(out["lam"], list)


def test_classical_clustered() -> None:
    data = make_clustered_data(30, 30, cluster_size=5, icc=0.6, seed=11)
    iid = classical_mean(data.y)
    clustered = classical_mean(data.y, clusters=data.clusters_labeled)
    assert clustered.std_error > iid.std_error


@pytest.mark.parametrize(
    "kwargs",
    [
        {"y": [1.0, 0.0], "preds_labeled": [1.0], "preds_unlabeled": [1.0, 0.0]},
        {"y": [1.0, 0.0], "preds_labeled": [[1.0, 0], [0, 1]], "preds_unlabeled": [1.0, 0.0]},
        {"y": [1.0, 0.0], "preds_labeled": [1.0, 0.0], "preds_unlabeled": [1.0]},
        {"y": [1.0, float("nan")], "preds_labeled": [1.0, 0.0], "preds_unlabeled": [1.0, 0.0]},
        {
            "y": [1.0, 0.0],
            "preds_labeled": [1.0, 0.0],
            "preds_unlabeled": [1.0, 0.0],
            "lam": "best",
        },
        {
            "y": [1.0, 0.0],
            "preds_labeled": [1.0, 0.0],
            "preds_unlabeled": [1.0, 0.0],
            "lam": [1, 2],
        },
        {"y": [1.0, 0.0], "preds_labeled": [1.0, 0.0], "preds_unlabeled": [1.0, 0.0], "alpha": 2},
        {
            "y": [1.0, 0.0],
            "preds_labeled": [1.0, 0.0],
            "preds_unlabeled": [1.0, 0.0],
            "clusters_labeled": ["a", "a"],
        },
        {"y": [1.0, 0.0], "preds_labeled": [1.0, 0.0], "preds_unlabeled": [1.0, 0.0], "ridge": -1},
    ],
)
def test_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ppi_mean(**kwargs)  # type: ignore[arg-type]


def test_pvalue_requires_positive_se() -> None:
    result = classical_mean([1.0, 1.0, 1.0])
    with pytest.raises(ValidationError):
        result.pvalue(0.5)
    assert math.isnan(result.variance_ratio)
    assert math.isnan(result.effective_labels)
