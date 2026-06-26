from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .datasets import Dataset
from .ir import EnsembleExpression
from .modeling import TrainingResult
from .simplifier import SimplificationReport
from .symbolic_discovery import SymbolicCandidate
from .validation import FidelityReport


@dataclass(frozen=True)
class RunReport:
    dataset: Dataset
    training: TrainingResult
    expression: EnsembleExpression
    fidelity: FidelityReport
    simplified_expression: EnsembleExpression
    simplification: SimplificationReport
    simplified_fidelity: FidelityReport
    candidates: list[SymbolicCandidate]

    @property
    def best_candidate(self) -> SymbolicCandidate | None:
        return self.candidates[0] if self.candidates else None


def render_summary(report: RunReport) -> str:
    best = report.best_candidate
    formula = best.expression if best else "No symbolic candidate generated"
    tree_rmse = "n/a" if best is None else f"{best.rmse:.6g}"
    tree_r2 = "n/a" if best is None else f"{best.r2:.6f}"
    data_rmse = "n/a"
    data_r2 = "n/a"
    if best is not None and best.data_rmse is not None:
        data_rmse = f"{best.data_rmse:.6g}"
    if best is not None and best.data_r2 is not None:
        data_r2 = f"{best.data_r2:.6f}"

    confidence = _confidence_label(best)
    diagnosis = _diagnosis_line(best)

    lines = [
            "=" * 72,
            "TREE2EQUATION SUMMARY",
            "=" * 72,
            f"Benchmark: {report.dataset.mode}",
            f"Training profile: {report.training.profile.name}",
            "",
            "Best symbolic approximation:",
            f"  {formula}",
            f"  confidence: {confidence}",
            f"  RMSE vs tree: {tree_rmse}",
            f"  R2 vs tree: {tree_r2}",
            f"  RMSE vs data labels: {data_rmse}",
            f"  R2 vs data labels: {data_r2}",
    ]
    if diagnosis:
        lines.extend(["", f"Diagnosis: {diagnosis}"])

    lines.extend(
        [
            "",
            "Exact tree extraction:",
            f"  fidelity: {'PASS' if report.fidelity.passed else 'FAIL'}",
            f"  trees: {report.expression.metadata.get('num_trees')}",
            f"  exact leaf terms: {report.expression.term_count}",
            f"  simplified terms: {report.simplified_expression.term_count}",
            "",
            "Use --output detailed to inspect tree terms and candidate rankings.",
        ]
    )
    return "\n".join(lines)


def render_detailed(report: RunReport, *, show_terms: int = 20) -> str:
    lines = [render_summary(report), ""]

    lines.extend(
        [
            "=" * 72,
            "MODEL PERFORMANCE",
            "=" * 72,
            f"Test RMSE vs data labels: {report.training.rmse:.8f}",
            f"Profile description: {report.training.profile.description}",
            "",
            "=" * 72,
            "EXACT TREE MODEL",
            "=" * 72,
            report.fidelity.render(),
            "",
            f"First {show_terms} canonical terms:",
        ]
    )
    for index, term in enumerate(report.expression.render_terms(limit=show_terms), start=1):
        lines.append(f"{index}: {term}")

    lines.extend(
        [
            "",
            "=" * 72,
            "SIMPLIFIED TREE MODEL",
            "=" * 72,
            report.simplification.render(),
            report.simplified_fidelity.render(),
            "",
            "=" * 72,
            "SYMBOLIC APPROXIMATION CANDIDATES",
            "=" * 72,
            "These formulas approximate the trained tree teacher over the sampled domain.",
        ]
    )
    if report.candidates:
        for rank, candidate in enumerate(report.candidates, start=1):
            lines.append(candidate.render(rank))
    else:
        lines.append("No symbolic candidates generated.")

    return "\n".join(lines)


def render_json(report: RunReport) -> str:
    payload: dict[str, Any] = {
        "benchmark": report.dataset.mode,
        "features": report.dataset.feature_names,
        "training_profile": {
            "name": report.training.profile.name,
            "n_estimators": report.training.profile.n_estimators,
            "max_depth": report.training.profile.max_depth,
            "num_leaves": report.training.profile.resolved_num_leaves(),
            "learning_rate": report.training.profile.learning_rate,
            "description": report.training.profile.description,
        },
        "model_metrics": {
            "rmse_vs_data_test": report.training.rmse,
        },
        "exact_tree": {
            "fidelity_passed": report.fidelity.passed,
            "max_abs_error": report.fidelity.max_abs_error,
            "rmse": report.fidelity.rmse,
            "term_count": report.expression.term_count,
            "tree_count": report.expression.metadata.get("num_trees"),
        },
        "simplified_tree": {
            "term_count": report.simplified_expression.term_count,
            "merged_terms": report.simplification.merged_terms,
            "dropped_terms": report.simplification.dropped_terms,
            "approximate": report.simplification.approximate,
            "fidelity_passed": report.simplified_fidelity.passed,
            "rmse": report.simplified_fidelity.rmse,
        },
        "symbolic_candidates": [
            {
                "expression": candidate.expression,
                "rmse_vs_tree": candidate.rmse,
                "mae_vs_tree": candidate.mae,
                "r2_vs_tree": candidate.r2,
                "rmse_vs_data": candidate.data_rmse,
                "r2_vs_data": candidate.data_r2,
                "complexity": candidate.complexity,
                "score": candidate.score,
                "term_count": candidate.term_count,
            }
            for candidate in report.candidates
        ],
    }
    return json.dumps(payload, indent=2)


def _confidence_label(candidate: SymbolicCandidate | None) -> str:
    if candidate is None:
        return "none"
    quality_r2 = candidate.data_r2 if candidate.data_r2 is not None else candidate.r2
    if quality_r2 >= 0.999 and candidate.complexity <= 6:
        return "high"
    if quality_r2 >= 0.99:
        return "medium"
    return "low"


def _diagnosis_line(candidate: SymbolicCandidate | None) -> str:
    if candidate is None:
        return "No symbolic candidate was generated."
    if candidate.data_r2 is not None and candidate.data_r2 >= 0.999 and candidate.r2 < 0.5:
        return "Formula matches the data labels strongly; the selected tree teacher is less faithful."
    if candidate.data_r2 is not None and candidate.data_r2 < 0.9:
        return "Best formula is still weak against the data labels; use --output detailed for diagnostics."
    if candidate.r2 < 0.9:
        return "Formula does not closely match the tree teacher, but data-label metrics may still justify it."
    return ""
