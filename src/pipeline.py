from __future__ import annotations

from dataclasses import dataclass
from math import inf

from .datasets import load_dataset
from .extractor import extract_ensemble
from .modeling import predict_model, train_lightgbm
from .reporting import RunReport
from .simplifier import merge_identical_regions
from .symbolic_discovery import discover_symbolic_candidates
from .validation import validate_against_model


@dataclass(frozen=True)
class PipelineConfig:
    mode: str = "hooke"
    samples: int | None = None
    seed: int = 42
    fast: bool = False
    profiles: tuple[str, ...] | None = None
    n_estimators: int | None = None
    max_depth: int | None = None
    learning_rate: float | None = None
    skip_symbolic: bool = False


class PipelineRunner:
    """Run the full dataset, teacher, extraction, simplification, and discovery workflow."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

    def run(self) -> RunReport:
        dataset = load_dataset(
            self.config.mode,
            n_samples=self.config.samples or self._default_samples(),
            seed=self.config.seed,
        )
        profiles = self.config.profiles or self._default_profiles()

        reports = [
            self._run_single_teacher(dataset=dataset, profile=profile)
            for profile in profiles
        ]
        return min(reports, key=self._report_score)

    def _run_single_teacher(self, *, dataset, profile: str) -> RunReport:
        portfolio_overrides = self._profile_overrides(profile)
        result = train_lightgbm(
            dataset.X,
            dataset.y,
            profile=profile,
            n_estimators=self.config.n_estimators or portfolio_overrides.get("n_estimators"),
            max_depth=(
                self.config.max_depth
                if self.config.max_depth is not None
                else portfolio_overrides.get("max_depth")
            ),
            learning_rate=self.config.learning_rate or portfolio_overrides.get("learning_rate"),
            seed=self.config.seed,
        )

        expression = extract_ensemble(result.model.booster_, dataset.feature_names)
        fidelity = validate_against_model(expression, result.model, result.X_test)

        simplified_expression, simplification = merge_identical_regions(expression)
        simplified_fidelity = validate_against_model(
            simplified_expression,
            result.model,
            result.X_test,
        )

        candidates = []
        if not self.config.skip_symbolic:
            teacher_predictions = predict_model(result.model, dataset.X)
            candidates = discover_symbolic_candidates(
                dataset.X,
                teacher_predictions,
                dataset.feature_names,
                booster=result.model.booster_,
                data_y=dataset.y,
                max_terms=3,
                top_k=5,
            )

        return RunReport(
            dataset=dataset,
            training=result,
            expression=expression,
            fidelity=fidelity,
            simplified_expression=simplified_expression,
            simplification=simplification,
            simplified_fidelity=simplified_fidelity,
            candidates=candidates,
        )

    def _default_samples(self) -> int:
        return _default_samples(self.config.mode, self.config.fast)

    def _default_profiles(self) -> tuple[str, ...]:
        return _default_profiles(self.config.fast)

    def _profile_overrides(self, profile: str) -> dict[str, float | int]:
        return _profile_overrides(profile, self.config.fast)

    @staticmethod
    def _report_score(report: RunReport) -> float:
        return _report_score(report)


def run_pipeline(config: PipelineConfig) -> RunReport:
    return PipelineRunner(config).run()


def _default_samples(mode: str, fast: bool) -> int:
    if fast:
        return 1000 if mode == "hooke" else 3000
    return 5000 if mode == "hooke" else 12000


def _default_profiles(fast: bool) -> tuple[str, ...]:
    if fast:
        return ("extractable",)
    return ("extractable", "standard")


def _profile_overrides(profile: str, fast: bool) -> dict[str, float | int]:
    if fast:
        return {"n_estimators": 60} if profile == "extractable" else {"n_estimators": 80}
    if profile == "standard":
        return {"n_estimators": 120, "max_depth": 5}
    return {}


def _report_score(report: RunReport) -> float:
    best = report.best_candidate
    if best is None:
        return inf

    tree_scale = float(report.training.y_pred.std()) + 1e-12
    complexity_penalty = 0.005 * best.complexity
    tree_complexity_penalty = 0.00001 * report.expression.term_count
    return (
        best.rmse / tree_scale
        + complexity_penalty
        + tree_complexity_penalty
    )
