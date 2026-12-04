from __future__ import annotations

import math

import numpy as np
import pytest

from fewlabels.datasets import make_ppi_data
from fewlabels.design import DesignParameters, explained_variance
from fewlabels.exceptions import ValidationError


def test_from_proportion_matches_simulation(rng: np.random.Generator) -> None:
    params = DesignParameters.from_proportion(0.2, 0.9, 0.95)
    y = rng.binomial(1, 0.2, 200_000)
    f = np.where(y == 1, rng.binomial(1, 0.9, y.size), rng.binomial(1, 0.05, y.size))
    assert params.r2 == pytest.approx(np.corrcoef(y, f)[0, 1] ** 2, abs=0.01)
    assert params.sd_y == pytest.approx(math.sqrt(0.16))


def test_explained_variance_single_and_multi(rng: np.random.Generator) -> None:
    x = rng.normal(size=(500, 2))
    y = x[:, 0] + x[:, 1] + rng.normal(size=500)
    assert explained_variance(y, x) == pytest.approx(2 / 3, abs=0.05)
    assert explained_variance(y, x[:, 0]) == pytest.approx(1 / 3, abs=0.05)


def test_pilot_conservative_is_pessimistic() -> None:
    data = make_ppi_data(150, 10, noise=0.4, seed=0)
    point = DesignParameters.from_pilot(data.y, data.preds_labeled, conservative=False)
    safe = DesignParameters.from_pilot(data.y, data.preds_labeled, seed=1)
    assert safe.r2 < point.r2
    assert safe.sd_y >= point.sd_y


def test_pilot_conservative_bound_holds_often() -> None:
    """The lower bound of r2 should rarely exceed the true value."""
    big = make_ppi_data(100_000, 10, noise=0.4, seed=99)
    true_r2 = explained_variance(big.y, big.preds_labeled)
    exceed = 0
    for seed in range(40):
        d = make_ppi_data(120, 10, noise=0.4, seed=seed)
        p = DesignParameters.from_pilot(d.y, d.preds_labeled, alpha=0.2, n_boot=300, seed=seed)
        exceed += p.r2 > true_r2
    assert exceed / 40 <= 0.25


def test_with_design_effect_and_dict() -> None:
    params = DesignParameters(1.0, 0.5).with_design_effect(1.5)
    assert params.to_dict() == {"sd_y": 1.0, "r2": 0.5, "design_effect": 1.5}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sd_y": 0.0, "r2": 0.5},
        {"sd_y": 1.0, "r2": 1.0},
        {"sd_y": 1.0, "r2": -0.1},
        {"sd_y": 1.0, "r2": 0.5, "design_effect": 0.5},
    ],
)
def test_parameter_validation(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        DesignParameters(**kwargs)


def test_other_validation() -> None:
    with pytest.raises(ValidationError):
        DesignParameters.from_proportion(0.2, 0.0, 1.0)
    with pytest.raises(ValidationError):
        DesignParameters.from_proportion(1.2, 0.9, 0.9)
    with pytest.raises(ValidationError):
        explained_variance([1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0])
    with pytest.raises(ValidationError):
        explained_variance([1.0, 0.0], [0.0, 1.0])
    with pytest.raises(ValidationError):
        explained_variance([1.0, 0.0, 1.0], [0.0, 1.0])
    with pytest.raises(ValidationError):
        DesignParameters.from_pilot([0, 1, 0, 1, 1], [0, 1, 0, 1, 1], n_boot=10)
    with pytest.raises(ValidationError):
        DesignParameters.from_pilot([1, 1, 1, 1, 1], [0, 1, 0, 1, 1], conservative=False)
