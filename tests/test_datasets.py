from __future__ import annotations

import numpy as np
import pytest

from fewlabels.datasets import make_annotator_data, make_clustered_data, make_ppi_data
from fewlabels.exceptions import ValidationError


def test_ppi_data() -> None:
    data = make_ppi_data(1000, 50_000, prevalence=0.3, seed=0)
    assert data.y.shape == (1000,)
    assert data.y_unlabeled.shape == (50_000,)
    assert data.y_unlabeled.mean() == pytest.approx(0.3, abs=0.01)
    assert data.preds_labeled.min() >= 0
    assert data.preds_labeled.max() <= 1


def test_annotator_data_correlation() -> None:
    data = make_annotator_data(20_000, 10, n_annotators=2, shared_error=1.0, own_error=1.0, seed=1)
    errors = data.preds_labeled - data.y[:, None]
    assert np.corrcoef(errors.T)[0, 1] == pytest.approx(0.5, abs=0.03)


def test_clustered_data_icc() -> None:
    data = make_clustered_data(2000, 2, cluster_size=2, icc=0.4, seed=2)
    pairs = data.y.reshape(-1, 2)
    assert np.corrcoef(pairs.T)[0, 1] == pytest.approx(0.4, abs=0.05)
    assert data.clusters_unlabeled is not None
    assert data.clusters_unlabeled.min() == 2000


@pytest.mark.parametrize(
    "call",
    [
        lambda: make_ppi_data(1, 10),
        lambda: make_ppi_data(10, 10, prevalence=1.0),
        lambda: make_annotator_data(10, 10, n_annotators=0),
        lambda: make_annotator_data(10, 10, n_annotators=2, biases=[1.0]),
        lambda: make_clustered_data(10, 10, icc=1.0),
        lambda: make_clustered_data(1, 10),
    ],
)
def test_validation(call) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValidationError):
        call()
