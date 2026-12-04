from __future__ import annotations

import json

import pytest

from fewlabels import __version__
from fewlabels.cli import main


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_half_width_with_classifier(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "plan",
            "--prevalence",
            "0.2",
            "--sensitivity",
            "0.9",
            "--specificity",
            "0.95",
            "--half-width",
            "0.02",
            "--unlabeled",
            "50000",
            "--json",
        ]
    )
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["labels_with_predictions"] == 512
    assert out["labels_without_predictions"] == 1537


def test_power_text_output(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["plan", "--sd-y", "0.5", "--r2", "0.5", "--effect", "0.05"])
    assert code == 0
    text = capsys.readouterr().out
    assert "labels_with_predictions: 393" in text


def test_budget_with_clusters(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "plan",
            "--sd-y",
            "0.4",
            "--r2",
            "0.7",
            "--budget",
            "10000",
            "--cost-label",
            "20",
            "--cost-prediction",
            "0.05",
            "--cluster-size",
            "3",
            "--icc",
            "0.2",
        ]
    )
    assert code == 0
    text = capsys.readouterr().out
    assert "plan:" in text
    assert "design_effect: 1.4" in text


@pytest.mark.parametrize(
    "argv",
    [
        ["plan", "--sd-y", "0.5", "--r2", "0.5"],
        ["plan", "--half-width", "0.02"],
        ["plan", "--prevalence", "0.2", "--half-width", "0.02"],
        ["plan", "--sd-y", "0.5", "--r2", "1.5", "--half-width", "0.02"],
    ],
)
def test_errors(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert main(argv) == 1
    assert "error" in capsys.readouterr().err
