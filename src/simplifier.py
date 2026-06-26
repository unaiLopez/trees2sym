from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from .ir import EnsembleExpression, LeafTerm


@dataclass(frozen=True)
class SimplificationReport:
    original_terms: int
    simplified_terms: int
    merged_terms: int
    dropped_terms: int
    approximate: bool

    def render(self) -> str:
        mode = "approximate" if self.approximate else "exact"
        return "\n".join(
            [
                f"Simplification mode: {mode}",
                f"Original terms: {self.original_terms}",
                f"Simplified terms: {self.simplified_terms}",
                f"Merged duplicate terms: {self.merged_terms}",
                f"Dropped near-zero terms: {self.dropped_terms}",
            ]
        )


class RegionSimplifier:
    """Conservatively merge exact duplicate tree regions."""

    def __init__(self, *, zero_tolerance: float = 0.0, key_precision: int = 12) -> None:
        self.zero_tolerance = zero_tolerance
        self.key_precision = key_precision

    def merge_identical_regions(
        self,
        expression: EnsembleExpression,
    ) -> tuple[EnsembleExpression, SimplificationReport]:
        grouped: dict[tuple[tuple[object, ...], ...], list[LeafTerm]] = defaultdict(list)
        for term in expression.terms:
            grouped[term.region.key(precision=self.key_precision)].append(term)

        simplified_terms: list[LeafTerm] = []
        merged_terms = 0
        dropped_terms = 0

        for group in grouped.values():
            value = sum(term.value for term in group)
            merged_terms += max(0, len(group) - 1)

            if abs(value) <= self.zero_tolerance:
                dropped_terms += len(group)
                continue

            representative = group[0]
            simplified_terms.append(
                LeafTerm(
                    tree_index=-1,
                    leaf_index=len(simplified_terms),
                    value=float(value),
                    region=representative.region,
                    path=representative.path,
                )
            )

        report = SimplificationReport(
            original_terms=expression.term_count,
            simplified_terms=len(simplified_terms),
            merged_terms=merged_terms,
            dropped_terms=dropped_terms,
            approximate=self.zero_tolerance > 0.0,
        )
        return expression.with_terms(simplified_terms), report


def merge_identical_regions(
    expression: EnsembleExpression,
    *,
    zero_tolerance: float = 0.0,
    key_precision: int = 12,
) -> tuple[EnsembleExpression, SimplificationReport]:
    return RegionSimplifier(
        zero_tolerance=zero_tolerance,
        key_precision=key_precision,
    ).merge_identical_regions(expression)
