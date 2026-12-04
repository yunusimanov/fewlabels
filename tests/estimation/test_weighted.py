from __future__ import annotations

import numpy as np
import pytest

from fewlabels.estimation import inclusion_probabilities, ipw_ppi_mean, poisson_sample, ppi_mean
from fewlabels.exceptions import ValidationError


def _population(rng: np.random.Generator, n: int = 20000) -> tuple[np.ndarray, np.ndarray]:
    f = rng.beta(2, 5, n)
    y = rng.binomial(1, f).astype(float)
    return y, f


def test_uniform_probabilities_close_to_ppi(rng: np.random.Generator) -> None:
    y, f = _population(rng)
    pi = np.full(y.shape[0], 0.05)
    labeled = poisson_sample(pi, seed=1)
    ipw = ipw_ppi_mean(np.where(labeled, y, np.nan), f, labeled, pi)
    ppi = ppi_mean(y[labeled], f[labeled], f[~labeled])
    assert ipw.estimate == pytest.approx(ppi.estimate, abs=0.01)
    assert ipw.std_error == pytest.approx(ppi.std_error, rel=0.25)


def test_corrects_selection_bias(rng: np.random.Generator) -> None:
    y, f = _population(rng)
    pi = np.where(f > 0.4, 0.2, 0.01)
    labeled = poisson_sample(pi, seed=2)
    truth = y.mean()
    ipw = ipw_ppi_mean(np.where(labeled, y, np.nan), f, labeled, pi)
    assert abs(ipw.estimate - truth) < 3 * ipw.std_error
    naive = float(y[labeled].mean())
    assert abs(naive - truth) > 0.1


def test_active_probabilities_reduce_variance(rng: np.random.Generator) -> None:
    y, f = _population(rng)
    budget = 600
    uniform = np.full(y.shape[0], budget / y.shape[0])
    active = inclusion_probabilities(np.sqrt(f * (1 - f)), budget, floor=0.005)
    ses = {}
    for name, pi in (("uniform", uniform), ("active", active)):
        values = []
        for seed in range(20):
            lab = poisson_sample(pi, seed=seed)
            values.append(ipw_ppi_mean(np.where(lab, y, np.nan), f, lab, pi).std_error)
        ses[name] = float(np.mean(values))
    assert ses["active"] < ses["uniform"]


def test_horvitz_thompson_and_integer_mask(rng: np.random.Generator) -> None:
    y, f = _population(rng, 2000)
    pi = np.full(2000, 0.2)
    labeled = poisson_sample(pi, seed=3).astype(int)
    result = ipw_ppi_mean(np.where(labeled == 1, y, np.nan), f, labeled, pi, lam=0)
    assert result.method == "horvitz-thompson"
    assert result.n_labeled + result.n_unlabeled == 2000


def test_clustered_ipw(rng: np.random.Generator) -> None:
    y, f = _population(rng, 3000)
    clusters = np.repeat(np.arange(300), 10)
    pi = np.repeat(np.where(rng.uniform(size=300) < 0.5, 0.3, 0.1), 10)
    labeled = np.repeat(rng.uniform(size=300), 10) < pi
    result = ipw_ppi_mean(np.where(labeled, y, np.nan), f, labeled, pi, clusters=clusters)
    assert result.clustered


def test_inclusion_probabilities_budget_and_caps() -> None:
    scores = np.array([0.0, 0.1, 0.2, 5.0, 10.0])
    pi = inclusion_probabilities(scores, budget=2.5, floor=0.05)
    assert pi.sum() == pytest.approx(2.5, abs=1e-6)
    assert pi.max() <= 1.0
    assert pi.min() >= 0.05
    np.testing.assert_allclose(inclusion_probabilities([0, 0, 0, 0], budget=2), 0.5)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"scores": [-1.0, 1.0], "budget": 1},
        {"scores": [1.0, 1.0], "budget": 3},
        {"scores": [1.0, 1.0], "budget": 1, "floor": 0.9},
    ],
)
def test_inclusion_probabilities_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        inclusion_probabilities(**kwargs)  # type: ignore[arg-type]


def test_ipw_validation() -> None:
    f = np.array([0.1, 0.5, 0.9, 0.3])
    y = np.array([0.0, 1.0, np.nan, 0.0])
    lab = np.array([True, True, False, True])
    pi = np.full(4, 0.5)
    with pytest.raises(ValidationError):
        ipw_ppi_mean(y, f, lab, np.array([0.5, 0.0, 0.5, 0.5]))
    with pytest.raises(ValidationError):
        ipw_ppi_mean(np.array([0.0, np.nan, 1.0, 0.0]), f, lab, pi)
    with pytest.raises(ValidationError):
        ipw_ppi_mean(y, f, np.array([2, 1, 0, 1]), pi)
    with pytest.raises(ValidationError):
        ipw_ppi_mean(y[:3], f, lab, pi)
    with pytest.raises(ValidationError):
        ipw_ppi_mean(y, f, np.array([True, False, False, False]), pi)
    with pytest.raises(ValidationError):
        poisson_sample([1.5])
