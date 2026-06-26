"""Tree-native equation extraction utilities."""

from .datasets import AVAILABLE_DATASETS, DATASET_REGISTRY, Dataset, DatasetRegistry, load_dataset
from .extractor import LightGBMTreeExtractor, UnsupportedSplitError, extract_ensemble, extract_lgbm_booster
from .ir import EnsembleExpression, IntervalConstraint, LeafTerm, RegionBox, SplitPredicate
from .modeling import TRAINING_PROFILES, TrainingProfile
from .pipeline import PipelineConfig, PipelineRunner, run_pipeline
from .reporting import RunReport, render_detailed, render_json, render_summary
from .simplifier import RegionSimplifier, SimplificationReport, merge_identical_regions
from .symbolic_discovery import SymbolicCandidate, SymbolicDiscoveryEngine, discover_symbolic_candidates
from .validation import FidelityReport, FidelityValidator, compare_with_booster, validate_against_model

__all__ = [
    "Dataset",
    "DATASET_REGISTRY",
    "AVAILABLE_DATASETS",
    "EnsembleExpression",
    "FidelityReport",
    "FidelityValidator",
    "IntervalConstraint",
    "LeafTerm",
    "LightGBMTreeExtractor",
    "PipelineConfig",
    "PipelineRunner",
    "RegionBox",
    "RegionSimplifier",
    "SimplificationReport",
    "SplitPredicate",
    "SymbolicCandidate",
    "SymbolicDiscoveryEngine",
    "TRAINING_PROFILES",
    "TrainingProfile",
    "UnsupportedSplitError",
    "RunReport",
    "DatasetRegistry",
    "compare_with_booster",
    "discover_symbolic_candidates",
    "extract_ensemble",
    "extract_lgbm_booster",
    "load_dataset",
    "merge_identical_regions",
    "render_detailed",
    "render_json",
    "render_summary",
    "run_pipeline",
    "validate_against_model",
]
