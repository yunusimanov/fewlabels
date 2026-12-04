r"""Command line interface for label budget planning.

Examples::

    fewlabels plan --prevalence 0.2 --sensitivity 0.9 --specificity 0.95 \
        --half-width 0.02 --unlabeled 50000

    fewlabels plan --sd-y 0.5 --r2 0.6 --budget 10000 --cost-label 20 \
        --cost-prediction 0.05
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence

from fewlabels._version import __version__
from fewlabels.design import (
    DesignParameters,
    cost_optimal_allocation,
    design_effect,
    effective_sample_size,
    required_labels,
    required_labels_for_power,
)
from fewlabels.exceptions import FewLabelsError

__all__ = ["main"]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fewlabels",
        description="Plan how many human labels a prediction-powered study needs.",
    )
    parser.add_argument("--version", action="version", version=f"fewlabels {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="Compute a labelling plan.")
    src = plan.add_argument_group("design parameters (give sd-y and r2, or a classifier)")
    src.add_argument("--sd-y", type=float, help="Standard deviation of the outcome.")
    src.add_argument("--r2", type=float, help="Variance explained by the predictions.")
    src.add_argument("--prevalence", type=float, help="Prevalence of a binary outcome.")
    src.add_argument("--sensitivity", type=float, help="Classifier sensitivity.")
    src.add_argument("--specificity", type=float, help="Classifier specificity.")
    plan.add_argument("--cluster-size", type=float, default=1.0)
    plan.add_argument("--icc", type=float, default=0.0)
    goal = plan.add_argument_group("goal (choose one)")
    goal.add_argument("--half-width", type=float, help="Target margin of error.")
    goal.add_argument("--effect", type=float, help="Effect to detect with --power.")
    goal.add_argument("--budget", type=float, help="Total budget for a cost-optimal plan.")
    plan.add_argument("--power", type=float, default=0.8)
    plan.add_argument("--cost-label", type=float, default=1.0)
    plan.add_argument("--cost-prediction", type=float, default=0.0)
    plan.add_argument("--unlabeled", type=float, default=math.inf, help="Unlabelled pool size.")
    plan.add_argument("--alpha", type=float, default=0.05)
    plan.add_argument("--json", action="store_true", help="Print JSON instead of text.")
    return parser


def _params(args: argparse.Namespace) -> DesignParameters:
    deff = design_effect(args.cluster_size, args.icc)
    if args.prevalence is not None:
        if args.sensitivity is None or args.specificity is None:
            raise FewLabelsError("--prevalence needs --sensitivity and --specificity.")
        return DesignParameters.from_proportion(
            args.prevalence, args.sensitivity, args.specificity, deff
        )
    if args.sd_y is None or args.r2 is None:
        raise FewLabelsError("Give --sd-y and --r2, or --prevalence with a classifier.")
    return DesignParameters(args.sd_y, args.r2, deff)


def _plan(args: argparse.Namespace) -> dict[str, object]:
    params = _params(args)
    classical = DesignParameters(params.sd_y, 0.0, params.design_effect)
    out: dict[str, object] = {"parameters": params.to_dict()}
    if args.budget is not None:
        plan = cost_optimal_allocation(
            args.budget, args.cost_label, args.cost_prediction, params, args.unlabeled, args.alpha
        )
        out["plan"] = plan.to_dict()
    elif args.half_width is not None:
        n = required_labels(args.half_width, params, args.unlabeled, args.alpha)
        out["labels_with_predictions"] = n
        out["labels_without_predictions"] = required_labels(
            args.half_width, classical, args.unlabeled, args.alpha
        )
        out["effective_labels"] = effective_sample_size(n, args.unlabeled, params)
    elif args.effect is not None:
        out["labels_with_predictions"] = required_labels_for_power(
            args.effect, params, args.power, args.unlabeled, args.alpha
        )
        out["labels_without_predictions"] = required_labels_for_power(
            args.effect, classical, args.power, args.unlabeled, args.alpha
        )
    else:
        raise FewLabelsError("Choose a goal: --half-width, --effect or --budget.")
    return out


def _format(result: dict[str, object]) -> str:
    lines = []
    for key, value in result.items():
        if isinstance(value, dict):
            lines.append(f"{key}:")
            for k, v in value.items():
                shown = f"{v:.6g}" if isinstance(v, float) else str(v)
                lines.append(f"  {k}: {shown}")
        else:
            shown = f"{value:.6g}" if isinstance(value, float) else str(value)
            lines.append(f"{key}: {shown}")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the ``fewlabels`` command. Returns the exit status."""
    args = _build_parser().parse_args(argv)
    try:
        result = _plan(args)
    except (FewLabelsError, ValueError) as exc:
        print(f"fewlabels: error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        sys.stdout.write(json.dumps(result, indent=2, default=str) + "\n")
    else:
        sys.stdout.write(_format(result))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
