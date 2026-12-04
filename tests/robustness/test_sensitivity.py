from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from fewlabels.datasets import make_ppi_data
from fewlabels.estimation import ppi_mean
from fewlabels.exceptions import ValidationError
from fewlabels.robustness import selection_sensitivity, tipping_point
from fewlabels.robustness.sensitivity import SensitivityResult, _extreme_mean


def _data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = make_ppi_data(300, 3000, prevalence=0.4, noise=0.3, seed=0)
    return d.y, d.preds_labeled, d.preds_unlabeled


def test_gamma_one_matches_ppi_point_estimate() -> None:
    y, fl, fu = _data()
    res = selection_sensitivity(y, fl, fu, gamma=1.0, seed=0)
    assert isinstance(res, SensitivityResult)
    expected = np.concatenate([fl, fu]).mean() + (y - fl).mean()
    assert res.estimate == pytest.approx(expected)
    assert res.lower == pytest.approx(res.estimate)
    assert res.upper == pytest.approx(res.estimate)
    ppi = ppi_mean(y, fl, fu, lam=1)
    assert res.ci_upper - res.ci_lower == pytest.approx(ppi.width, rel=0.3)


def test_bounds_widen_with_gamma() -> None:
    y, fl, fu = _data()
    results = selection_sensitivity(y, fl, fu, gamma=[1.0, 1.5, 2.0, 4.0], seed=0)
    assert isinstance(results, list)
    for a, b in itertools.pairwise(results):
        assert b.lower <= a.lower + 1e-12
        assert b.upper >= a.upper - 1e-12
        assert b.ci_lower <= a.ci_lower + 1e-12
        assert b.ci_upper >= a.ci_upper - 1e-12
    assert results[-1].to_dict()["gamma"] == 4.0


def test_bounds_cover_truth_under_model() -> None:
    """Outcome dependent labelling with true odds ratio 2 is covered at gamma 2."""
    rng = np.random.default_rng(5)
    hits = 0
    reps = 60
    for _ in range(reps):
        n_total = 3000
        y = rng.binomial(1, 0.4, n_total).astype(float)
        f = np.clip(y + rng.normal(0, 0.3, n_total), 0, 1)
        odds = 0.1 * np.where(y == 1, 2.0, 1.0)
        labeled = rng.uniform(size=n_total) < odds / (1 + odds)
        res = selection_sensitivity(
            y[labeled], f[labeled], f[~labeled], gamma=2.0, n_boot=200, seed=1
        )
        hits += res.contains(float(y.mean()))
    assert hits / reps >= 0.85


def test_custom_pi_and_lam() -> None:
    y, fl, fu = _data()
    pi = np.full(y.shape[0], 0.2)
    res = selection_sensitivity(y, fl, fu, gamma=1.5, pi=pi, lam=0.5, seed=0)
    assert isinstance(res, SensitivityResult)
    assert res.lower < res.estimate < res.upper


def test_tipping_point() -> None:
    y, fl, fu = _data()
    far = tipping_point(y, fl, fu, null=0.2, seed=0, n_boot=200)
    near = tipping_point(y, fl, fu, null=0.35, seed=0, n_boot=200)
    inside = tipping_point(y, fl, fu, null=0.4, seed=0, n_boot=200)
    assert 1.0 < near < far
    assert inside == 1.0
    assert tipping_point(y, fl, fu, null=-5.0, seed=0, n_boot=200, max_gamma=3.0) == math.inf
    at = selection_sensitivity(y, fl, fu, gamma=near, seed=0, n_boot=200)
    assert isinstance(at, SensitivityResult)
    assert at.contains(0.35)


def test_extreme_mean_box() -> None:
    r = np.array([1.0, -1.0, 0.0])
    lo = np.ones(3)
    hi = np.array([3.0, 3.0, 3.0])
    assert _extreme_mean(r, lo, hi, upper=True) == pytest.approx(2 / 5)
    assert _extreme_mean(r, lo, hi, upper=False) == pytest.approx(-2 / 5)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"gamma": 0.5},
        {"pi": np.full(3, 0.5)},
        {"pi": np.full(300, 1.5)},
        {"n_boot": 10},
    ],
)
def test_validation(kwargs: dict[str, object]) -> None:
    y, fl, fu = _data()
    with pytest.raises(ValidationError):
        selection_sensitivity(y, fl, fu, **kwargs)  # type: ignore[arg-type]


def test_shape_validation() -> None:
    with pytest.raises(ValidationError):
        selection_sensitivity([1.0, 0.0], [1.0], [0.5])
    with pytest.raises(ValidationError):
        selection_sensitivity([1.0], [1.0], [0.5])
