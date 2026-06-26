import json

import numpy as np

from main import ALL_MODE, MODE_CHOICES, resolve_modes
from src.datasets import AVAILABLE_DATASETS, load_dataset, sample_domain
from src.extractor import LightGBMTreeExtractor, extract_ensemble
from src.ir import RegionBox, SplitPredicate
from src.modeling import predict_model, train_lightgbm
from src.pipeline import PipelineConfig, PipelineRunner, run_pipeline
from src.reporting import RunReport, render_json, render_summary
from src.simplifier import RegionSimplifier, merge_identical_regions
from src.symbolic_discovery import (
    SymbolicDiscoveryEngine,
    build_basis_terms,
    discover_symbolic_candidates,
)
from src.validation import FidelityValidator, validate_against_model


def test_region_box_canonicalizes_repeated_numeric_splits():
    region = RegionBox.from_predicates(
        [
            SplitPredicate(feature_index=0, threshold=10.0, operator="<="),
            SplitPredicate(feature_index=0, threshold=2.0, operator=">"),
            SplitPredicate(feature_index=0, threshold=8.0, operator="<="),
        ]
    )

    assert region is not None
    assert region.render_indicator(("k",)) == "I(2 < k <= 8)"
    assert region.contains(np.array([[3.0], [9.0]])).tolist() == [True, False]


def test_registered_physics_datasets_are_consistent():
    expected_modes = {
        "hooke",
        "gravity",
        "newton",
        "ohm",
        "kinetic_energy",
        "einstein_energy",
        "ideal_gas",
        "coulomb",
        "pendulum",
        "wave_speed",
        "hydrostatic_pressure",
    }

    assert expected_modes.issubset(AVAILABLE_DATASETS)
    for mode in AVAILABLE_DATASETS:
        dataset = load_dataset(mode, n_samples=128, seed=3)

        assert dataset.X.shape == (128, len(dataset.feature_names))
        assert dataset.y.shape == (128,)
        assert len(dataset.feature_ranges) == len(dataset.feature_names)
        assert np.all(np.isfinite(dataset.X))
        assert np.all(np.isfinite(dataset.y))
        np.testing.assert_allclose(dataset.evaluate_source(dataset.X), dataset.y)

        sampled_X, sampled_y = sample_domain(mode, n_samples=16, seed=4)
        assert sampled_X.shape == (16, len(dataset.feature_names))
        assert sampled_y.shape == (16,)
        assert np.all(np.isfinite(sampled_X))
        assert np.all(np.isfinite(sampled_y))


def test_all_cli_mode_expands_to_every_registered_dataset():
    assert ALL_MODE in MODE_CHOICES
    assert resolve_modes(ALL_MODE) == AVAILABLE_DATASETS
    assert resolve_modes("hooke") == ("hooke",)


def test_extracted_expression_matches_lightgbm_predictions():
    dataset = load_dataset("hooke", n_samples=600, seed=7)
    result = train_lightgbm(dataset.X, dataset.y, n_estimators=8, max_depth=3, seed=7)
    expression = extract_ensemble(result.model.booster_, dataset.feature_names)

    report = validate_against_model(expression, result.model, result.X_test)

    assert expression.term_count > 0
    assert report.passed, report.render()


def test_exact_duplicate_region_simplification_preserves_predictions():
    dataset = load_dataset("hooke", n_samples=600, seed=7)
    result = train_lightgbm(dataset.X, dataset.y, n_estimators=8, max_depth=3, seed=7)
    expression = extract_ensemble(result.model.booster_, dataset.feature_names)
    simplified_expression, report = merge_identical_regions(expression)

    original_predictions = expression.predict(result.X_test)
    simplified_predictions = simplified_expression.predict(result.X_test)

    assert report.approximate is False
    np.testing.assert_allclose(simplified_predictions, original_predictions, atol=1e-9)


def test_symbolic_discovery_finds_hooke_interaction_candidate():
    dataset = load_dataset("hooke", n_samples=1000, seed=11)
    result = train_lightgbm(dataset.X, dataset.y, n_estimators=20, max_depth=4, seed=11)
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

    assert candidates
    assert any("k*x" in candidate.expression for candidate in candidates)


def test_basis_library_includes_guarded_unary_functions():
    X = np.array(
        [
            [0.25, -1.0],
            [1.0, 0.0],
            [4.0, 1.0],
        ]
    )
    terms = build_basis_terms(X, ("positive", "signed"))
    terms_by_name = {term.name: term for term in terms}

    for name in (
        "sqrt(positive)",
        "log(positive)",
        "exp(positive)",
        "sin(positive)",
        "cos(positive)",
        "tan(positive)",
        "sin(signed)",
        "cos(signed)",
    ):
        assert name in terms_by_name
        assert np.all(np.isfinite(terms_by_name[name].values))

    assert "sqrt(signed)" not in terms_by_name
    assert "log(signed)" not in terms_by_name


def test_symbolic_discovery_does_not_rank_with_data_labels():
    dataset = load_dataset("hooke", n_samples=1000, seed=12)
    result = train_lightgbm(dataset.X, dataset.y, n_estimators=20, max_depth=4, seed=12)
    teacher_predictions = predict_model(result.model, dataset.X)

    baseline = discover_symbolic_candidates(
        dataset.X,
        teacher_predictions,
        dataset.feature_names,
        booster=result.model.booster_,
        max_terms=3,
        top_k=5,
    )
    corrupted_data = np.random.default_rng(12).permutation(dataset.y)
    with_data = discover_symbolic_candidates(
        dataset.X,
        teacher_predictions,
        dataset.feature_names,
        booster=result.model.booster_,
        data_y=corrupted_data,
        max_terms=3,
        top_k=5,
    )

    assert [candidate.expression for candidate in with_data] == [
        candidate.expression for candidate in baseline
    ]
    np.testing.assert_allclose(
        [candidate.rmse for candidate in with_data],
        [candidate.rmse for candidate in baseline],
    )
    np.testing.assert_allclose(
        [candidate.score for candidate in with_data],
        [candidate.score for candidate in baseline],
    )


def test_symbolic_discovery_reports_honest_gravity_candidates():
    dataset = load_dataset("gravity", n_samples=1500, seed=19)
    result = train_lightgbm(
        dataset.X,
        dataset.y,
        profile="extractable",
        n_estimators=20,
        seed=19,
    )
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

    assert candidates
    assert np.isfinite(candidates[0].rmse)
    assert candidates[0].r2 > 0.0
    assert candidates[0].data_r2 is not None


def test_automatic_pipeline_runs_gravity_without_advanced_options():
    report = run_pipeline(PipelineConfig(mode="gravity", samples=1200, fast=True))

    assert report.best_candidate is not None
    assert np.isfinite(report.best_candidate.rmse)
    assert report.best_candidate.r2 > 0.0
    assert report.best_candidate.data_r2 is not None


def test_extractable_training_profile_is_available():
    dataset = load_dataset("hooke", n_samples=400, seed=13)
    result = train_lightgbm(
        dataset.X,
        dataset.y,
        profile="extractable",
        n_estimators=8,
        seed=13,
    )

    assert result.profile.name == "extractable"
    assert result.profile.max_depth == 3
    assert result.profile.resolved_num_leaves() == 8


def test_summary_output_is_concise_and_json_is_parseable():
    dataset = load_dataset("hooke", n_samples=400, seed=17)
    result = train_lightgbm(dataset.X, dataset.y, n_estimators=8, max_depth=3, seed=17)
    expression = extract_ensemble(result.model.booster_, dataset.feature_names)
    fidelity = validate_against_model(expression, result.model, result.X_test)
    simplified_expression, simplification = merge_identical_regions(expression)
    simplified_fidelity = validate_against_model(
        simplified_expression,
        result.model,
        result.X_test,
    )
    teacher_predictions = predict_model(result.model, dataset.X)
    candidates = discover_symbolic_candidates(
        dataset.X,
        teacher_predictions,
        dataset.feature_names,
        booster=result.model.booster_,
        data_y=dataset.y,
        max_terms=2,
        top_k=2,
    )
    report = RunReport(
        dataset=dataset,
        training=result,
        expression=expression,
        fidelity=fidelity,
        simplified_expression=simplified_expression,
        simplification=simplification,
        simplified_fidelity=simplified_fidelity,
        candidates=candidates,
    )

    summary = render_summary(report)
    payload = json.loads(render_json(report))

    assert "TREE2EQUATION SUMMARY" in summary
    assert "FULL EXACT EQUATION" not in summary
    assert "First " not in summary
    assert payload["benchmark"] == "hooke"
    assert payload["exact_tree"]["fidelity_passed"] is True
    assert payload["symbolic_candidates"]


def test_oop_services_preserve_functional_wrapper_behavior():
    dataset = load_dataset("hooke", n_samples=600, seed=23)
    result = train_lightgbm(dataset.X, dataset.y, n_estimators=8, max_depth=3, seed=23)
    teacher_predictions = predict_model(result.model, dataset.X)

    wrapper_expression = extract_ensemble(result.model.booster_, dataset.feature_names)
    class_expression = LightGBMTreeExtractor(
        result.model.booster_,
        dataset.feature_names,
    ).extract()
    np.testing.assert_allclose(
        class_expression.predict(result.X_test),
        wrapper_expression.predict(result.X_test),
    )

    wrapper_fidelity = validate_against_model(wrapper_expression, result.model, result.X_test)
    class_fidelity = FidelityValidator(wrapper_expression).against_model(result.model, result.X_test)
    assert class_fidelity == wrapper_fidelity

    wrapper_simplified, wrapper_simplification = merge_identical_regions(wrapper_expression)
    class_simplified, class_simplification = RegionSimplifier().merge_identical_regions(
        wrapper_expression
    )
    assert class_simplification == wrapper_simplification
    np.testing.assert_allclose(
        class_simplified.predict(result.X_test),
        wrapper_simplified.predict(result.X_test),
    )

    wrapper_candidates = discover_symbolic_candidates(
        dataset.X,
        teacher_predictions,
        dataset.feature_names,
        booster=result.model.booster_,
        data_y=dataset.y,
        max_terms=2,
        top_k=3,
    )
    class_candidates = SymbolicDiscoveryEngine(
        dataset.X,
        teacher_predictions,
        dataset.feature_names,
        booster=result.model.booster_,
        data_y=dataset.y,
    ).discover(max_terms=2, top_k=3)
    assert class_candidates == wrapper_candidates

    pipeline_report = PipelineRunner(
        PipelineConfig(mode="hooke", samples=600, fast=True, skip_symbolic=True)
    ).run()
    assert pipeline_report.fidelity.passed
