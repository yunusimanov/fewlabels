from __future__ import annotations

import math

import numpy as np
import pytest

from fewlabels.datasets import make_ppi_data
from fewlabels.design import (
    DesignParameters,
    cost_optimal_allocation,
    design_effect,
    effective_sample_size,
    half_width,
    planning_table,
    power,
    ppi_variance,
    required_labels,
    required_labels_for_power,
)
from fewlabels.estimation import ppi_mean
from fewlabels.exceptions import ValidationError

PARAMS = DesignParameters(sd_y=0.5, r2=0.6)


def test_variance_formula() -> None:
    assert ppi_variance(100, math.inf, PARAMS) == pytest.approx(0.25 / 100 * 0.4)
    assert ppi_variance(100, 100, PARAMS) == pytest.approx(0.25 / 100 * (1 - 0.6 / 2))
    deff = PARAMS.with_design_effect(2.0)
    assert ppi_variance(100, math.inf, deff) == pytest.approx(
        2 * ppi_variance(100, math.inf, PARAMS)
    )


def test_no_predictions_is_classical() -> None:
    classical = DesignParameters(0.5, 0.0)
    n = required_labels(0.05, classical)
    assert n == math.ceil((1.959964 * 0.5 / 0.05) ** 2)


def test_required_labels_is_minimal() -> None:
    n = required_labels(0.03, PARAMS, n_unlabeled=10_000)
    assert half_width(n, 10_000, PARAMS) <= 0.03
    assert half_width(n - 1, 10_000, PARAMS) > 0.03


def test_effective_sample_size() -> None:
    assert effective_sample_size(100, math.inf, DesignParameters(1.0, 0.75)) == pytest.approx(400)
    assert effective_sample_size(100, 100, DesignParameters(1.0, 0.0)) == pytest.approx(100)


def test_power_and_required_labels_for_power() -> None:
    n = required_labels_for_power(0.05, PARAMS, target_power=0.9)
    assert power(n, 0.05, PARAMS) >= 0.9
    assert power(n - 1, 0.05, PARAMS) < 0.9
    assert power(n, 0.05, PARAMS, alternative="larger") > power(n, 0.05, PARAMS)
    assert power(n, 0.05, PARAMS, alternative="smaller") < 0.05
    assert required_labels_for_power(-0.05, PARAMS, alternative="smaller") > 0


def test_planning_formula_matches_simulation() -> None:
    """The planned margin of error matches the realised one on average."""
    data = make_ppi_data(4000, 4000, prevalence=0.3, noise=0.3, seed=0)
    from fewlabels.design import explained_variance

    params = DesignParameters(
        float(np.std(data.y, ddof=1)), explained_variance(data.y, data.preds_labeled)
    )
    widths = []
    for seed in range(200):
        d = make_ppi_data(200, 5000, prevalence=0.3, noise=0.3, seed=seed + 1)
        widths.append(ppi_mean(d.y, d.preds_labeled, d.preds_unlabeled).width / 2)
    assert float(np.mean(widths)) == pytest.approx(half_width(200, 5000, params), rel=0.05)


def test_cost_optimal_allocation_beats_alternatives() -> None:
    plan = cost_optimal_allocation(5000, 10.0, 0.1, PARAMS)
    assert plan.cost <= 5000 + 1e-9
    for n in (50, 100, 300, 450):
        n_unl = int((5000 - n * 10) / 0.1)
        assert plan.variance <= ppi_variance(n, n_unl, PARAMS) + 1e-15
    assert plan.to_dict()["n_labeled"] == plan.n_labeled


def test_cost_optimal_with_free_predictions() -> None:
    plan = cost_optimal_allocation(1000, 10.0, 0.0, PARAMS, max_unlabeled=20_000)
    assert plan.n_labeled == 100
    assert plan.n_unlabeled == 20_000


def test_planning_table() -> None:
    rows = planning_table([100, 400], PARAMS)
    assert rows[0]["ppi_half_width"] < rows[0]["classical_half_width"]
    assert rows[1]["effective_labels"] == pytest.approx(1000)


def test_design_effect() -> None:
    assert design_effect(1, 0.9) == 1.0
    assert design_effect(11, 0.1) == pytest.approx(2.0)
    with pytest.raises(ValidationError):
        design_effect(0.5, 0.1)
    with pytest.raises(ValidationError):
        design_effect(2, 1.5)


@pytest.mark.parametrize(
    "call",
    [
        lambda: ppi_variance(0, 10, PARAMS),
        lambda: ppi_variance(10, 0, PARAMS),
        lambda: required_labels(0, PARAMS),
        lambda: required_labels(1e-9, PARAMS),
        lambda: required_labels_for_power(0, PARAMS),
        lambda: required_labels_for_power(0.1, PARAMS, target_power=1.0),
        lambda: cost_optimal_allocation(5, 10.0, 0.1, PARAMS),
        lambda: cost_optimal_allocation(100, 10.0, 0.0, PARAMS),
        lambda: cost_optimal_allocation(100, 10.0, 1000.0, PARAMS),
        lambda: half_width(10, 10, PARAMS, alternative="both"),  # type: ignore[arg-type]
    ],
)
def test_validation(call) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValidationError):
        call()
