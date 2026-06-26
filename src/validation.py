from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .ir import EnsembleExpression
from .modeling import predict_model


@dataclass(frozen=True)
class FidelityReport:
    sample_count: int
    max_abs_error: float
    mean_abs_error: float
    rmse: float
    passed: bool
    atol: float
    rtol: float

    def render(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return "\n".join(
            [
                f"Exact fidelity: {status}",
                f"Samples: {self.sample_count}",
                f"Max abs error: {self.max_abs_error:.12g}",
                f"Mean abs error: {self.mean_abs_error:.12g}",
                f"RMSE: {self.rmse:.12g}",
            ]
        )


class FidelityValidator:
    """Compare an extracted expression against model predictions within fixed tolerances."""

    def __init__(self, expression: EnsembleExpression, *, atol: float = 1e-9, rtol: float = 1e-9) -> None:
        self.expression = expression
        self.atol = atol
        self.rtol = rtol

    def against_model(self, model: Any, X: np.ndarray) -> FidelityReport:
        expected = predict_model(model, X)
        return self.compare_predictions(expected, X)

    def against_booster(self, booster: Any, X: np.ndarray) -> FidelityReport:
        expected = np.asarray(booster.predict(X), dtype=float)
        return self.compare_predictions(expected, X)

    def compare_predictions(self, expected: np.ndarray, X: np.ndarray) -> FidelityReport:
        actual = self.expression.predict(X)
        errors = np.abs(actual - expected)
        tolerance = self.atol + self.rtol * np.abs(expected)

        return FidelityReport(
            sample_count=int(len(expected)),
            max_abs_error=float(np.max(errors)) if len(errors) else 0.0,
            mean_abs_error=float(np.mean(errors)) if len(errors) else 0.0,
            rmse=float(np.sqrt(np.mean(errors**2))) if len(errors) else 0.0,
            passed=bool(np.all(errors <= tolerance)),
            atol=self.atol,
            rtol=self.rtol,
        )


def validate_against_model(
    expression: EnsembleExpression,
    model: Any,
    X: np.ndarray,
    *,
    atol: float = 1e-9,
    rtol: float = 1e-9,
) -> FidelityReport:
    return FidelityValidator(expression, atol=atol, rtol=rtol).against_model(model, X)


def compare_with_booster(
    expression: EnsembleExpression,
    booster: Any,
    X: np.ndarray,
    *,
    atol: float = 1e-9,
    rtol: float = 1e-9,
) -> FidelityReport:
    return FidelityValidator(expression, atol=atol, rtol=rtol).against_booster(booster, X)
