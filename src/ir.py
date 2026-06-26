from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np


PredicateOperator = str


def _feature_name(feature_index: int, feature_names: Sequence[str] | None) -> str:
    if feature_names and feature_index < len(feature_names):
        return feature_names[feature_index]
    return f"x[{feature_index}]"


def _format_number(value: float, precision: int = 6) -> str:
    return f"{value:.{precision}g}"


@dataclass(frozen=True)
class SplitPredicate:
    feature_index: int
    threshold: float
    operator: PredicateOperator
    decision_type: str = "<="
    default_left: bool | None = None
    missing_type: str | None = None
    split_index: int | None = None

    def render(
        self,
        feature_names: Sequence[str] | None = None,
        precision: int = 6,
    ) -> str:
        name = _feature_name(self.feature_index, feature_names)
        return f"{name} {self.operator} {_format_number(self.threshold, precision)}"


@dataclass(frozen=True)
class IntervalConstraint:
    feature_index: int
    lower: float | None = None
    lower_inclusive: bool = False
    upper: float | None = None
    upper_inclusive: bool = True

    def tighten_lower(self, value: float, inclusive: bool) -> IntervalConstraint | None:
        lower = self.lower
        lower_inclusive = self.lower_inclusive

        if lower is None or value > lower:
            lower = value
            lower_inclusive = inclusive
        elif value == lower and lower_inclusive and not inclusive:
            lower_inclusive = False

        candidate = IntervalConstraint(
            feature_index=self.feature_index,
            lower=lower,
            lower_inclusive=lower_inclusive,
            upper=self.upper,
            upper_inclusive=self.upper_inclusive,
        )
        return None if candidate.is_empty() else candidate

    def tighten_upper(self, value: float, inclusive: bool) -> IntervalConstraint | None:
        upper = self.upper
        upper_inclusive = self.upper_inclusive

        if upper is None or value < upper:
            upper = value
            upper_inclusive = inclusive
        elif value == upper and upper_inclusive and not inclusive:
            upper_inclusive = False

        candidate = IntervalConstraint(
            feature_index=self.feature_index,
            lower=self.lower,
            lower_inclusive=self.lower_inclusive,
            upper=upper,
            upper_inclusive=upper_inclusive,
        )
        return None if candidate.is_empty() else candidate

    def is_empty(self) -> bool:
        if self.lower is None or self.upper is None:
            return False
        if self.lower < self.upper:
            return False
        if self.lower > self.upper:
            return True
        return not (self.lower_inclusive and self.upper_inclusive)

    def contains(self, values: np.ndarray) -> np.ndarray:
        mask = np.ones(values.shape[0], dtype=bool)
        if self.lower is not None:
            if self.lower_inclusive:
                mask &= values >= self.lower
            else:
                mask &= values > self.lower
        if self.upper is not None:
            if self.upper_inclusive:
                mask &= values <= self.upper
            else:
                mask &= values < self.upper
        return mask

    def render(
        self,
        feature_names: Sequence[str] | None = None,
        precision: int = 6,
    ) -> str:
        name = _feature_name(self.feature_index, feature_names)
        if self.lower is None and self.upper is None:
            return "1"
        if self.lower is None:
            op = "<=" if self.upper_inclusive else "<"
            return f"{name} {op} {_format_number(self.upper, precision)}"
        if self.upper is None:
            op = ">=" if self.lower_inclusive else ">"
            return f"{name} {op} {_format_number(self.lower, precision)}"

        left_op = "<=" if self.lower_inclusive else "<"
        right_op = "<=" if self.upper_inclusive else "<"
        return (
            f"{_format_number(self.lower, precision)} {left_op} "
            f"{name} {right_op} {_format_number(self.upper, precision)}"
        )

    def key(self, precision: int = 12) -> tuple[object, ...]:
        lower = None if self.lower is None else round(float(self.lower), precision)
        upper = None if self.upper is None else round(float(self.upper), precision)
        return (
            self.feature_index,
            lower,
            self.lower_inclusive,
            upper,
            self.upper_inclusive,
        )


@dataclass(frozen=True)
class RegionBox:
    constraints: tuple[IntervalConstraint, ...] = ()

    @classmethod
    def from_predicates(cls, predicates: Iterable[SplitPredicate]) -> RegionBox | None:
        constraints: dict[int, IntervalConstraint] = {}

        for predicate in predicates:
            if predicate.decision_type != "<=":
                raise NotImplementedError(
                    f"Only numeric '<=' LightGBM splits are supported for now; "
                    f"got {predicate.decision_type!r}."
                )

            constraint = constraints.get(
                predicate.feature_index,
                IntervalConstraint(feature_index=predicate.feature_index),
            )

            if predicate.operator == "<=":
                constraint = constraint.tighten_upper(predicate.threshold, inclusive=True)
            elif predicate.operator == ">":
                constraint = constraint.tighten_lower(predicate.threshold, inclusive=False)
            else:
                raise ValueError(f"Unsupported predicate operator: {predicate.operator}")

            if constraint is None:
                return None
            constraints[predicate.feature_index] = constraint

        return cls(tuple(sorted(constraints.values(), key=lambda item: item.feature_index)))

    def contains(self, X: np.ndarray) -> np.ndarray:
        matrix = np.asarray(X)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)

        mask = np.ones(matrix.shape[0], dtype=bool)
        for constraint in self.constraints:
            mask &= constraint.contains(matrix[:, constraint.feature_index])
        return mask

    def render_indicator(
        self,
        feature_names: Sequence[str] | None = None,
        precision: int = 6,
    ) -> str:
        if not self.constraints:
            return "1"
        conditions = [
            f"I({constraint.render(feature_names, precision)})"
            for constraint in self.constraints
        ]
        return " * ".join(conditions)

    @property
    def predicate_count(self) -> int:
        count = 0
        for constraint in self.constraints:
            count += int(constraint.lower is not None)
            count += int(constraint.upper is not None)
        return count

    def key(self, precision: int = 12) -> tuple[tuple[object, ...], ...]:
        return tuple(constraint.key(precision) for constraint in self.constraints)


@dataclass(frozen=True)
class LeafTerm:
    tree_index: int
    leaf_index: int
    value: float
    region: RegionBox
    path: tuple[SplitPredicate, ...] = ()

    def render(
        self,
        feature_names: Sequence[str] | None = None,
        precision: int = 6,
    ) -> str:
        return (
            f"({self.value:.{precision}f}) * "
            f"{self.region.render_indicator(feature_names, precision)}"
        )


@dataclass(frozen=True)
class EnsembleExpression:
    terms: tuple[LeafTerm, ...]
    feature_names: tuple[str, ...]
    base_value: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def term_count(self) -> int:
        return len(self.terms)

    @property
    def n_terms(self) -> int:
        return self.term_count

    def predict(self, X: np.ndarray) -> np.ndarray:
        matrix = np.asarray(X)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)

        predictions = np.full(matrix.shape[0], self.base_value, dtype=float)
        for term in self.terms:
            mask = term.region.contains(matrix)
            predictions[mask] += term.value
        return predictions

    def with_terms(self, terms: Iterable[LeafTerm]) -> EnsembleExpression:
        return EnsembleExpression(
            terms=tuple(terms),
            feature_names=self.feature_names,
            base_value=self.base_value,
            metadata=dict(self.metadata),
        )

    def render_terms(self, limit: int | None = None, precision: int = 6) -> list[str]:
        selected_terms = self.terms if limit is None else self.terms[:limit]
        return [term.render(self.feature_names, precision) for term in selected_terms]

    def render(self, max_chars: int = 8000, precision: int = 6) -> str:
        rendered = " +\n".join(self.render_terms(precision=precision))
        if len(rendered) <= max_chars:
            return rendered
        return rendered[:max_chars] + "\n... <truncated>"

    def render_equation(self, max_chars: int | None = None, precision: int = 6) -> str:
        rendered = " +\n".join(self.render_terms(precision=precision))
        if max_chars is None or len(rendered) <= max_chars:
            return rendered
        return rendered[:max_chars]
