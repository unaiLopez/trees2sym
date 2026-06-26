from __future__ import annotations

import argparse
import json

from tree2equation.datasets import AVAILABLE_DATASETS
from tree2equation.modeling import TRAINING_PROFILES
from tree2equation.pipeline import PipelineConfig, run_pipeline
from tree2equation.reporting import RunReport, render_detailed, render_json, render_summary


DEFAULT_MODE = "hooke"
ALL_MODE = "all"
MODE_CHOICES = (ALL_MODE, *AVAILABLE_DATASETS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Discover symbolic formulas using LightGBM-guided regression."
    )
    parser.add_argument(
        "--mode",
        choices=MODE_CHOICES,
        default=DEFAULT_MODE,
        help="Synthetic benchmark to train on, or 'all' to run every benchmark.",
    )
    parser.add_argument(
        "--output",
        choices=("summary", "detailed", "json"),
        default="summary",
        help="How much information to print.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use a quicker internal search with lower confidence.",
    )

    advanced = argparse.SUPPRESS
    parser.add_argument("--samples", type=int, default=None, help=advanced)
    parser.add_argument("--seed", type=int, default=42, help=advanced)
    parser.add_argument(
        "--profile",
        choices=tuple(TRAINING_PROFILES),
        default=None,
        help=advanced,
    )
    parser.add_argument(
        "--estimators",
        type=int,
        default=None,
        help=advanced,
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=None,
        help=advanced,
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help=advanced,
    )
    parser.add_argument(
        "--show-terms",
        type=int,
        default=20,
        help=advanced,
    )
    parser.add_argument(
        "--skip-symbolic",
        action="store_true",
        help=advanced,
    )
    return parser.parse_args()


def resolve_modes(mode: str) -> tuple[str, ...]:
    if mode == ALL_MODE:
        return AVAILABLE_DATASETS
    return (mode,)


def build_pipeline_config(args: argparse.Namespace, mode: str) -> PipelineConfig:
    return PipelineConfig(
        mode=mode,
        samples=args.samples,
        seed=args.seed,
        fast=args.fast,
        profiles=None if args.profile is None else (args.profile,),
        n_estimators=args.estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        skip_symbolic=args.skip_symbolic,
    )


def render_reports(reports: list[RunReport], *, output: str, show_terms: int) -> str:
    if output == "summary":
        return "\n\n".join(render_summary(report) for report in reports)
    if output == "detailed":
        return "\n\n".join(render_detailed(report, show_terms=show_terms) for report in reports)

    payloads = [json.loads(render_json(report)) for report in reports]
    payload = payloads[0] if len(payloads) == 1 else payloads
    return json.dumps(payload, indent=2)


def main() -> None:
    args = parse_args()
    reports = [
        run_pipeline(build_pipeline_config(args, mode))
        for mode in resolve_modes(args.mode)
    ]
    print(render_reports(reports, output=args.output, show_terms=args.show_terms))


if __name__ == "__main__":
    main()
