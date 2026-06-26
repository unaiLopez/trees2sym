from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
from itertools import combinations
from typing import Any
import warnings

import numpy as np
import sympy as sp
from sklearn.linear_model import LinearRegression, OrthogonalMatchingPursuit


@dataclass(frozen=True)
class BasisTerm:
    name: str
    expression: sp.Expr
    values: np.ndarray
    complexity: int
    feature_indexes: tuple[int, ...]


@dataclass(frozen=True)
class SymbolicCandidate:
    expression: str
    rmse: float
    mae: float
    r2: float
    data_rmse: float | None
    data_r2: float | None
    complexity: int
    score: float
    term_count: int

    def render(self, rank: int) -> str:
        data = ""
        if self.data_rmse is not None:
            data = f", data_RMSE={self.data_rmse:.6g}"
        return (
            f"{rank}. {self.expression} | RMSE={self.rmse:.6g}, "
            f"R2={self.r2:.6f}{data}, "
            f"complexity={self.complexity}, score={self.score:.6g}"
        )


@dataclass(frozen=True)
class TreeGuidance:
    feature_counts: Counter[int]
    pair_counts: Counter[tuple[int, int]]

    def score(self, term: BasisTerm) -> float:
        feature_score = sum(self.feature_counts[index] for index in term.feature_indexes)
        pair_score = 0
        for left, right in combinations(sorted(set(term.feature_indexes)), 2):
            pair_score += self.pair_counts[(left, right)]
        return float(feature_score + 2 * pair_score)


class SymbolicDiscoveryEngine:
    """Find compact formulas that approximate a tree teacher over a sampled domain."""

    def __init__(
        self,
        X: np.ndarray,
        y_teacher: np.ndarray,
        feature_names: tuple[str, ...],
        *,
        booster: Any | None = None,
        data_y: np.ndarray | None = None,
        coefficient_tolerance: float = 1e-20,
    ) -> None:
        self.matrix = np.asarray(X, dtype=float)
        self.tree_target = np.asarray(y_teacher, dtype=float)
        self.feature_names = feature_names
        self.booster = booster
        self.data_target = None if data_y is None else np.asarray(data_y, dtype=float)
        self.coefficient_tolerance = coefficient_tolerance

    def discover(self, *, max_terms: int = 3, top_k: int = 5) -> list[SymbolicCandidate]:
        """Build, rank, fit, and return the best symbolic candidates."""
        basis_terms = self.rank_basis_terms(self.build_basis_terms())
        candidates = [self.fit_candidate([term]) for term in basis_terms]

        for term_count in range(2, min(max_terms, len(basis_terms)) + 1):
            candidates.append(self.fit_omp_candidate(basis_terms, term_count=term_count))

        return self._best_unique_candidates(candidates, top_k=top_k)

    def build_basis_terms(self) -> list[BasisTerm]:
        return build_basis_terms(self.matrix, self.feature_names)

    def rank_basis_terms(self, terms: list[BasisTerm], *, max_terms: int = 80) -> list[BasisTerm]:
        guidance = None if self.booster is None else extract_tree_guidance(self.booster)
        return rank_basis_terms(terms, self.tree_target, guidance=guidance, max_terms=max_terms)

    def fit_candidate(self, terms: list[BasisTerm]) -> SymbolicCandidate:
        return _fit_candidate(
            terms,
            self.tree_target,
            tree_target=self.tree_target,
            data_target=self.data_target,
            coefficient_tolerance=self.coefficient_tolerance,
        )

    def fit_omp_candidate(
        self,
        terms: list[BasisTerm],
        *,
        term_count: int,
    ) -> SymbolicCandidate:
        return _fit_omp_candidate(
            terms,
            self.tree_target,
            term_count=term_count,
            tree_target=self.tree_target,
            data_target=self.data_target,
            coefficient_tolerance=self.coefficient_tolerance,
        )

    def _best_unique_candidates(
        self,
        candidates: list[SymbolicCandidate],
        *,
        top_k: int,
    ) -> list[SymbolicCandidate]:
        unique: dict[str, SymbolicCandidate] = {}
        for candidate in candidates:
            previous = unique.get(candidate.expression)
            if previous is None or candidate.score < previous.score:
                unique[candidate.expression] = candidate

        return sorted(unique.values(), key=lambda item: (item.score, item.rmse))[:top_k]


def discover_symbolic_candidates(
    X: np.ndarray,
    y_teacher: np.ndarray,
    feature_names: tuple[str, ...],
    *,
    booster: Any | None = None,
    data_y: np.ndarray | None = None,
    max_terms: int = 3,
    top_k: int = 5,
    coefficient_tolerance: float = 1e-20,
) -> list[SymbolicCandidate]:
    return SymbolicDiscoveryEngine(
        X,
        y_teacher,
        feature_names,
        booster=booster,
        data_y=data_y,
        coefficient_tolerance=coefficient_tolerance,
    ).discover(max_terms=max_terms, top_k=top_k)


def build_basis_terms(X: np.ndarray, feature_names: tuple[str, ...]) -> list[BasisTerm]:
    symbols = sp.symbols(" ".join(feature_names))
    if len(feature_names) == 1:
        symbols = (symbols,)

    terms: list[BasisTerm] = []
    eps = 1e-12

    def add(
        name: str,
        expression: sp.Expr,
        values: np.ndarray,
        complexity: int,
        feature_indexes: tuple[int, ...],
    ) -> None:
        values = np.asarray(values, dtype=float)
        if not np.all(np.isfinite(values)):
            return
        if float(np.std(values)) <= eps:
            return
        terms.append(
            BasisTerm(
                name=name,
                expression=expression,
                values=values,
                complexity=complexity,
                feature_indexes=feature_indexes,
            )
        )

    def add_unary_transform(
        name: str,
        expression: sp.Expr,
        values: np.ndarray,
        complexity: int,
        feature_index: int,
        *,
        max_abs_value: float | None = None,
    ) -> None:
        values = np.asarray(values, dtype=float)
        if max_abs_value is not None:
            if not np.all(np.isfinite(values)):
                return
            if float(np.max(np.abs(values))) > max_abs_value:
                return
        add(name, expression, values, complexity, (feature_index,))

    for index, name in enumerate(feature_names):
        column = X[:, index]
        symbol = symbols[index]
        add(name, symbol, column, 1, (index,))
        add(f"{name}^2", symbol**2, column**2, 2, (index,))

        if np.min(column) >= 0.0:
            add_unary_transform(
                f"sqrt({name})",
                sp.sqrt(symbol),
                np.sqrt(column),
                3,
                index,
            )

        if np.min(column) > eps:
            add_unary_transform(
                f"log({name})",
                sp.log(symbol),
                np.log(column),
                3,
                index,
            )

        with np.errstate(over="ignore", invalid="ignore"):
            exp_values = np.exp(column)
        add_unary_transform(
            f"exp({name})",
            sp.exp(symbol),
            exp_values,
            4,
            index,
            max_abs_value=1e12,
        )

        for function_name, sympy_function, numpy_function in (
            ("sin", sp.sin, np.sin),
            ("cos", sp.cos, np.cos),
            ("tan", sp.tan, np.tan),
        ):
            with np.errstate(over="ignore", invalid="ignore"):
                values = numpy_function(column)
            add_unary_transform(
                f"{function_name}({name})",
                sympy_function(symbol),
                values,
                4,
                index,
                max_abs_value=1e6 if function_name == "tan" else None,
            )

        if np.min(np.abs(column)) > eps:
            add(f"1/{name}", 1 / symbol, 1 / column, 2, (index,))
            add(f"1/{name}^2", 1 / (symbol**2), 1 / (column**2), 3, (index,))

    for left, right in combinations(range(len(feature_names)), 2):
        left_symbol = symbols[left]
        right_symbol = symbols[right]
        left_values = X[:, left]
        right_values = X[:, right]
        add(
            f"{feature_names[left]}*{feature_names[right]}",
            left_symbol * right_symbol,
            left_values * right_values,
            2,
            (left, right),
        )

    for numerator in range(len(feature_names)):
        numerator_values = X[:, numerator]
        numerator_symbol = symbols[numerator]
        for denominator in range(len(feature_names)):
            if numerator == denominator:
                continue
            denominator_values = X[:, denominator]
            if np.min(np.abs(denominator_values)) <= eps:
                continue
            denominator_symbol = symbols[denominator]
            add(
                f"{feature_names[numerator]}/{feature_names[denominator]}",
                numerator_symbol / denominator_symbol,
                numerator_values / denominator_values,
                3,
                (numerator, denominator),
            )
            add(
                f"{feature_names[numerator]}/{feature_names[denominator]}^2",
                numerator_symbol / denominator_symbol**2,
                numerator_values / denominator_values**2,
                4,
                (numerator, denominator),
            )

    for denominator in range(len(feature_names)):
        denominator_values = X[:, denominator]
        if np.min(np.abs(denominator_values)) <= eps:
            continue
        denominator_symbol = symbols[denominator]
        numerator_indexes = [index for index in range(len(feature_names)) if index != denominator]
        for left, right in combinations(numerator_indexes, 2):
            numerator_values = X[:, left] * X[:, right]
            numerator_expression = symbols[left] * symbols[right]
            add(
                f"{feature_names[left]}*{feature_names[right]}/{feature_names[denominator]}",
                numerator_expression / denominator_symbol,
                numerator_values / denominator_values,
                4,
                (left, right, denominator),
            )
            add(
                f"{feature_names[left]}*{feature_names[right]}/{feature_names[denominator]}^2",
                numerator_expression / denominator_symbol**2,
                numerator_values / denominator_values**2,
                5,
                (left, right, denominator),
            )

    return terms


def extract_tree_guidance(booster: Any) -> TreeGuidance:
    model_dump = booster.dump_model()
    feature_counts: Counter[int] = Counter()
    pair_counts: Counter[tuple[int, int]] = Counter()

    for tree_info in model_dump.get("tree_info", []):
        path_features: list[int] = []
        _collect_path_guidance(tree_info["tree_structure"], path_features, feature_counts, pair_counts)

    return TreeGuidance(feature_counts=feature_counts, pair_counts=pair_counts)


def rank_basis_terms(
    terms: list[BasisTerm],
    target: np.ndarray,
    *,
    guidance: TreeGuidance | None = None,
    max_terms: int = 80,
) -> list[BasisTerm]:
    target_scale = float(np.std(target)) + 1e-12

    def score(term: BasisTerm) -> float:
        correlation = abs(float(np.corrcoef(term.values, target)[0, 1]))
        if not np.isfinite(correlation):
            correlation = 0.0
        guidance_score = 0.0 if guidance is None else guidance.score(term)
        magnitude_ratio = np.log1p(float(np.std(term.values)) / target_scale)
        return correlation + 0.05 * np.log1p(guidance_score) + 0.01 * magnitude_ratio - 0.002 * term.complexity

    ranked = sorted(terms, key=score, reverse=True)
    return ranked[:max_terms]


def _collect_path_guidance(
    node: dict[str, Any],
    path_features: list[int],
    feature_counts: Counter[int],
    pair_counts: Counter[tuple[int, int]],
) -> None:
    if "leaf_value" in node:
        unique_features = sorted(set(path_features))
        for feature_index in unique_features:
            feature_counts[feature_index] += 1
        for left, right in combinations(unique_features, 2):
            pair_counts[(left, right)] += 1
        return

    split_feature = int(node["split_feature"])
    path_features.append(split_feature)
    _collect_path_guidance(node["left_child"], path_features, feature_counts, pair_counts)
    _collect_path_guidance(node["right_child"], path_features, feature_counts, pair_counts)
    path_features.pop()


def _fit_candidate(
    terms: list[BasisTerm],
    fit_target: np.ndarray,
    *,
    tree_target: np.ndarray,
    data_target: np.ndarray | None,
    coefficient_tolerance: float,
) -> SymbolicCandidate:
    values = np.column_stack([term.values for term in terms])
    model = LinearRegression()
    model.fit(values, fit_target)
    coefficients = np.asarray(model.coef_, dtype=float)
    intercept = float(model.intercept_)
    predictions = model.predict(values)
    return _make_candidate(
        terms,
        coefficients,
        intercept,
        tree_target,
        predictions,
        data_target=data_target,
        coefficient_tolerance=coefficient_tolerance,
    )


def _fit_omp_candidate(
    terms: list[BasisTerm],
    fit_target: np.ndarray,
    *,
    term_count: int,
    tree_target: np.ndarray,
    data_target: np.ndarray | None,
    coefficient_tolerance: float,
) -> SymbolicCandidate:
    values = np.column_stack([term.values for term in terms])
    means = values.mean(axis=0)
    scales = values.std(axis=0)
    active = scales > 1e-12
    scaled_values = (values[:, active] - means[active]) / scales[active]

    model = OrthogonalMatchingPursuit(n_nonzero_coefs=term_count, fit_intercept=True)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Orthogonal matching pursuit ended prematurely.*",
            category=RuntimeWarning,
        )
        model.fit(scaled_values, fit_target)

    coefficients = np.zeros(len(terms), dtype=float)
    coefficients[active] = model.coef_ / scales[active]
    intercept = float(model.intercept_ - np.sum(model.coef_ * means[active] / scales[active]))
    predictions = intercept + values @ coefficients

    return _make_candidate(
        terms,
        coefficients,
        intercept,
        tree_target,
        predictions,
        data_target=data_target,
        coefficient_tolerance=coefficient_tolerance,
    )


def _make_candidate(
    terms: list[BasisTerm],
    coefficients: np.ndarray,
    intercept: float,
    target: np.ndarray,
    predictions: np.ndarray,
    *,
    data_target: np.ndarray | None,
    coefficient_tolerance: float,
) -> SymbolicCandidate:
    errors = predictions - target
    rmse = float(np.sqrt(np.mean(errors**2)))
    mae = float(np.mean(np.abs(errors)))
    target_variance = float(np.sum((target - target.mean()) ** 2))
    residual_variance = float(np.sum(errors**2))
    r2 = 1.0 - residual_variance / target_variance if target_variance > 0 else 1.0

    data_rmse = None
    data_r2 = None
    if data_target is not None:
        data_errors = predictions - data_target
        data_rmse = float(np.sqrt(np.mean(data_errors**2)))
        data_variance = float(np.sum((data_target - data_target.mean()) ** 2))
        data_residual = float(np.sum(data_errors**2))
        data_r2 = 1.0 - data_residual / data_variance if data_variance > 0 else 1.0

    scale = float(np.std(target)) + 1e-12
    contribution_tolerance = max(scale * 1e-12, 1e-20)

    active_terms = [
        (term, float(coefficient))
        for term, coefficient in zip(terms, coefficients)
        if _is_active_term(term, float(coefficient), target, coefficient_tolerance)
    ]
    complexity = sum(term.complexity for term, _ in active_terms) + len(active_terms)
    display_intercept = intercept if abs(intercept) > contribution_tolerance else 0.0
    if abs(display_intercept) > contribution_tolerance:
        complexity += 1

    score = rmse / scale + 0.01 * complexity

    return SymbolicCandidate(
        expression=_format_expression(active_terms, display_intercept, coefficient_tolerance),
        rmse=rmse,
        mae=mae,
        r2=float(r2),
        data_rmse=data_rmse,
        data_r2=None if data_r2 is None else float(data_r2),
        complexity=int(complexity),
        score=float(score),
        term_count=len(active_terms),
    )


def _format_expression(
    active_terms: list[tuple[BasisTerm, float]],
    intercept: float,
    coefficient_tolerance: float,
) -> str:
    expression: sp.Expr = sp.Float(0.0)
    if abs(intercept) > coefficient_tolerance:
        expression += sp.Float(intercept, 8)

    for term, coefficient in active_terms:
        expression += sp.Float(coefficient, 8) * term.expression

    simplified = sp.expand(expression)
    return str(sp.N(simplified, 8))


def _is_active_term(
    term: BasisTerm,
    coefficient: float,
    target: np.ndarray,
    coefficient_tolerance: float,
) -> bool:
    contribution_scale = abs(coefficient) * (float(np.std(term.values)) + 1e-12)
    target_scale = float(np.std(target)) + 1e-12
    contribution_tolerance = max(target_scale * 1e-12, 1e-20)
    return abs(coefficient) > coefficient_tolerance or contribution_scale > contribution_tolerance
