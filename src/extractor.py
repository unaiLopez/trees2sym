from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from .ir import EnsembleExpression, LeafTerm, RegionBox, SplitPredicate


class UnsupportedSplitError(NotImplementedError):
    """Raised when a LightGBM split cannot be represented by the current IR."""


class LightGBMTreeExtractor:
    """Extract an exact tree-native expression from a LightGBM booster dump."""

    def __init__(self, booster: Any, feature_names: Iterable[str] | None = None) -> None:
        self.booster = booster
        self.feature_names = None if feature_names is None else tuple(feature_names)

    def extract(self) -> EnsembleExpression:
        """Return the lossless piecewise-constant expression represented by the booster."""
        model_dump = self.booster.dump_model()
        tree_info = model_dump.get("tree_info", [])
        names = self._resolve_feature_names(model_dump, tree_info)

        terms: list[LeafTerm] = []
        for tree_index, tree in enumerate(tree_info):
            terms.extend(self._walk_tree(tree["tree_structure"], tree_index, ()))

        metadata = {
            "objective": model_dump.get("objective"),
            "num_trees": len(tree_info),
            "num_terms": len(terms),
        }
        return EnsembleExpression(terms=tuple(terms), feature_names=names, metadata=metadata)

    def _resolve_feature_names(
        self,
        model_dump: dict[str, Any],
        tree_info: list[dict[str, Any]],
    ) -> tuple[str, ...]:
        dump_feature_names = tuple(model_dump.get("feature_names") or ())
        names = tuple(self.feature_names or dump_feature_names)
        if names:
            return names

        max_feature_index = self._max_feature_index(tree_info)
        return tuple(f"x{index}" for index in range(max_feature_index + 1))

    def _walk_tree(
        self,
        node: dict[str, Any],
        tree_index: int,
        path: tuple[SplitPredicate, ...],
    ) -> list[LeafTerm]:
        if "leaf_value" in node:
            region = RegionBox.from_predicates(path)
            if region is None:
                return []
            return [
                LeafTerm(
                    tree_index=tree_index,
                    leaf_index=int(node.get("leaf_index", 0)),
                    value=float(node["leaf_value"]),
                    region=region,
                    path=path,
                )
            ]

        decision_type = node.get("decision_type", "<=")
        if decision_type != "<=":
            raise UnsupportedSplitError(
                f"Only numeric '<=' LightGBM splits are supported for now; got {decision_type!r}."
            )

        split_feature = int(node["split_feature"])
        threshold = float(node["threshold"])
        default_left = bool(node.get("default_left", True))
        missing_type = node.get("missing_type")
        split_index = node.get("split_index")

        left_predicate = SplitPredicate(
            feature_index=split_feature,
            threshold=threshold,
            operator="<=",
            decision_type=decision_type,
            default_left=default_left,
            missing_type=missing_type,
            split_index=split_index,
        )
        right_predicate = SplitPredicate(
            feature_index=split_feature,
            threshold=threshold,
            operator=">",
            decision_type=decision_type,
            default_left=default_left,
            missing_type=missing_type,
            split_index=split_index,
        )

        return [
            *self._walk_tree(node["left_child"], tree_index, path + (left_predicate,)),
            *self._walk_tree(node["right_child"], tree_index, path + (right_predicate,)),
        ]

    def _max_feature_index(self, tree_info: list[dict[str, Any]]) -> int:
        max_index = -1
        stack = [tree["tree_structure"] for tree in tree_info]
        while stack:
            node = stack.pop()
            if "split_feature" in node:
                max_index = max(max_index, int(node["split_feature"]))
                stack.append(node["left_child"])
                stack.append(node["right_child"])
        return max_index


def extract_ensemble(booster: Any, feature_names: Iterable[str] | None = None) -> EnsembleExpression:
    return LightGBMTreeExtractor(booster, feature_names).extract()


def extract_lgbm_booster(
    booster: Any,
    feature_names: Iterable[str] | None = None,
) -> EnsembleExpression:
    return extract_ensemble(booster, feature_names)
