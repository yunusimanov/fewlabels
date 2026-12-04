"""Agreement with ppi_py, which is installed in CI through the ``ppi`` extra."""

from __future__ import annotations

import numpy as np
import pytest

from fewlabels import compat
from fewlabels.exceptions import ValidationError

ppi_py = pytest.importorskip("ppi_py")


def _same(a: object, b: object) -> bool:
    return all(
        np.allclose(np.asarray(x, dtype=float).ravel(), np.asarray(y, dtype=float).ravel())
        for x, y in zip(a, b, strict=True)  # type: ignore[call-overload]
    )


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("lam", [None, 1.0, 0.3, 0.0])
def test_matches_ppi_py_one_dimensional(seed: int, lam: float | None) -> None:
    rng = np.random.default_rng(seed)
    n, big_n = int(rng.integers(20, 300)), int(rng.integers(100, 3000))
    y = rng.normal(size=n)
    f = y + rng.normal(0, rng.uniform(0.1, 2.0), n)
    u = rng.normal(size=big_n) + rng.normal(0, 0.5, big_n)
    w = rng.uniform(0.5, 2.0, n) if seed % 2 else None
    assert _same(
        ppi_py.ppi_mean_ci(y, f, u, alpha=0.1, lam=lam, w=w),
        compat.ppi_mean_ci(y, f, u, alpha=0.1, lam=lam, w=w),
    )
    np.testing.assert_allclose(
        ppi_py.ppi_mean_pointestimate(y, f, u, lam=lam, w=w),
        compat.ppi_mean_pointestimate(y, f, u, lam=lam, w=w),
    )
    np.testing.assert_allclose(
        ppi_py.ppi_mean_pval(y, f, u, null=0.1, lam=lam, w=w),
        compat.ppi_mean_pval(y, f, u, null=0.1, lam=lam, w=w),
    )


@pytest.mark.parametrize("alternative", ["two-sided", "larger", "smaller"])
def test_matches_ppi_py_alternatives(alternative: str) -> None:
    rng = np.random.default_rng(42)
    y = rng.normal(size=120)
    f = y + rng.normal(0, 0.5, 120)
    u = rng.normal(size=1200)
    assert _same(
        ppi_py.ppi_mean_ci(y, f, u, alpha=0.05, lam=1, alternative=alternative),
        compat.ppi_mean_ci(y, f, u, alpha=0.05, lam=1, alternative=alternative),
    )
    np.testing.assert_allclose(
        ppi_py.ppi_mean_pval(y, f, u, null=0.2, alternative=alternative),
        compat.ppi_mean_pval(y, f, u, null=0.2, alternative=alternative),
    )
    assert _same(
        ppi_py.classical_mean_ci(y, alpha=0.05, alternative=alternative),
        compat.classical_mean_ci(y, alpha=0.05, alternative=alternative),
    )
    w = rng.uniform(0.5, 2.0, 120)
    assert _same(ppi_py.classical_mean_ci(y, w=w), compat.classical_mean_ci(y, w=w))


@pytest.mark.parametrize("mode", ["overall", "element"])
def test_matches_ppi_py_multivariate(mode: str) -> None:
    rng = np.random.default_rng(7)
    y = rng.normal(size=(100, 3))
    f = y + rng.normal(size=(100, 3))
    u = rng.normal(size=(1000, 3))
    assert _same(
        ppi_py.ppi_mean_ci(y, f, u, lam_optim_mode=mode),
        compat.ppi_mean_ci(y, f, u, lam_optim_mode=mode),
    )


def test_compat_validation() -> None:
    with pytest.raises(ValidationError):
        compat.ppi_mean_ci(np.ones(3), np.ones(4), np.ones(5))
    with pytest.raises(ValidationError):
        compat.ppi_mean_ci(np.ones(3), np.ones(3), np.ones(5), w=np.ones(2))
    with pytest.raises(ValidationError):
        compat.ppi_mean_ci(np.ones((2, 2, 2)), np.ones(3), np.ones(5))
    with pytest.raises(ValidationError):
        compat.ppi_mean_pointestimate(
            np.arange(5.0), np.arange(5.0), np.arange(9.0), lam_optim_mode="bad"
        )
