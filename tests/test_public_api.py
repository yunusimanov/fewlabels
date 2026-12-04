from __future__ import annotations

import importlib
from importlib import resources

import pytest

import fewlabels

MODULES = [
    "fewlabels",
    "fewlabels.design",
    "fewlabels.estimation",
    "fewlabels.robustness",
    "fewlabels.datasets",
    "fewlabels.compat",
]


def test_version_string() -> None:
    parts = fewlabels.__version__.split(".")
    assert len(parts) == 3
    assert all(p.isdigit() for p in parts)


@pytest.mark.parametrize("module_name", MODULES)
def test_all_names_exist(module_name: str) -> None:
    module = importlib.import_module(module_name)
    for name in module.__all__:
        assert hasattr(module, name), f"{module_name}.{name} is listed in __all__ but missing"
    assert len(module.__all__) == len(set(module.__all__))


def test_py_typed_marker_is_shipped() -> None:
    assert resources.files("fewlabels").joinpath("py.typed").is_file()
