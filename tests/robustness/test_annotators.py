from __future__ import annotations

import math

import numpy as np
import pytest

from fewlabels.datasets import make_annotator_data
from fewlabels.exceptions import ValidationError
from fewlabels.robustness import annotator_report


def test_error_correlation_matches_design() -> None:
    data = make_annotator_data(4000, 10, n_annotators=4, shared_error=0.6, own_error=0.8, seed=0)
    report = annotator_report(data.y, data.preds_labeled)
    expected = 0.36 / (0.36 + 0.64)
    assert report.mean_error_correlation == pytest.approx(expected, abs=0.03)
    assert report.effective_annotators == pytest.approx(4 / (1 + 3 * expected), abs=0.15)
    assert report.r2_combined >= max(report.r2_single) - 1e-12


def test_bias_and_names() -> None:
    data = make_annotator_data(2000, 10, n_annotators=2, biases=[0.5, -0.2], seed=1)
    report = annotator_report(data.y, data.preds_labeled, names=["a", "b"])
    assert report.names == ("a", "b")
    assert report.bias[0] == pytest.approx(0.5, abs=0.06)
    assert report.bias[1] == pytest.approx(-0.2, abs=0.06)
    text = report.summary()
    assert "mean error correlation" in text
    assert report.to_dict()["names"] == ["a", "b"]


def test_strong_correlation_note() -> None:
    data = make_annotator_data(1000, 10, n_annotators=3, shared_error=1.0, own_error=0.3, seed=2)
    report = annotator_report(data.y, data.preds_labeled)
    assert any("strongly correlated" in note for note in report.notes)


def test_complementary_annotators_note(rng: np.random.Generator) -> None:
    y = rng.normal(size=1000)
    a = y + 2 * rng.normal(size=1000)
    b = y - (a - y) + 0.2 * rng.normal(size=1000)
    report = annotator_report(y, np.column_stack([a, b]))
    assert any("Combining" in note for note in report.notes)
    assert report.mean_error_correlation < 0


def test_single_annotator() -> None:
    data = make_annotator_data(300, 10, n_annotators=1, seed=3)
    report = annotator_report(data.y, data.preds_labeled)
    assert math.isnan(report.mean_error_correlation)
    assert report.effective_annotators == 1.0


def test_validation() -> None:
    with pytest.raises(ValidationError):
        annotator_report([1.0, 2.0], [[1.0, 2.0], [1.0, 2.0]])
    with pytest.raises(ValidationError):
        annotator_report(np.arange(10.0), np.ones((9, 2)))
    with pytest.raises(ValidationError):
        annotator_report(np.arange(10.0), np.ones((10, 2)), names=["a"])
    y = np.arange(10.0)
    with pytest.raises(ValidationError):
        annotator_report(y, np.column_stack([y, y + np.sin(y)]))
