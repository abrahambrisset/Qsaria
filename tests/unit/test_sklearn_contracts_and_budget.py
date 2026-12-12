import pytest
from pydantic import TypeAdapter, ValidationError

from cs_copilot.tools.prediction.hyperparameter_tuning import describe_backend_hyperparameters
from cs_copilot.tools.prediction.protocol_execution import (
    _benchmark_budget,
    training_request_payload,
)
from cs_copilot.tools.prediction.qsar_contracts import (
    BackendRunRequest,
    QsariaBenchmarkRequest,
    QsariaTrainingRequest,
    SklearnConfig,
    SklearnRunRequest,
    build_backend_run_request,
    sklearn_tuning_parameters,
)
from cs_copilot.tools.prediction.validation_budget import render_validation_budget, training_budget


def request(estimator="random_forest", task="regression", *, params=None, **options):
    return QsariaTrainingRequest(
        target_columns=["endpoint"],
        task_type=task,
        representation={"kind": "generated"},
        backend=SklearnConfig(estimator=estimator, **(params or {})),
        **options,
    )


@pytest.mark.parametrize("estimator", ["random_forest", "svm", "ridge", "dummy"])
@pytest.mark.parametrize("task", ["regression", "classification", "multiclass_classification"])
def test_sklearn_defaults_round_trip_and_match_tuning_catalog(estimator, task):
    bound = request(estimator, task)
    assert QsariaTrainingRequest.model_validate(training_request_payload(bound)) == bound
    assert not bound.applicability_domain.enabled and not bound.outlier_analysis.enabled
    assert bound.tuning.enabled == (estimator != "dummy")
    catalog = describe_backend_hyperparameters("sklearn")
    assert tuple(
        catalog["default_parameters_by_estimator"][estimator][task]
    ) == sklearn_tuning_parameters(estimator, task)
    assert training_budget(bound)["estimated_fits"] == (2 if estimator == "dummy" else 6)


@pytest.mark.parametrize(
    ("estimator", "task", "opts", "error"),
    [
        ("svm", "classification", {"params": {"epsilon": 0.1}}, "epsilon"),
        ("svm", "regression", {"params": {"class_weight": "balanced"}}, "class_weight"),
        ("svm", "regression", {"params": {"kernel": "linear", "gamma": "scale"}}, "gamma"),
        ("svm", "classification", {"tuning": {"parameters": ["epsilon"]}}, "epsilon"),
        ("ridge", "classification", {"params": {"alpha": 0.1}}, "alpha"),
        (
            "ridge",
            "regression",
            {"tuning": {"search_space": {"backend": "sklearn", "C": {"low": 1.0, "high": 2.0}}}},
            "estimator and task",
        ),
        (
            "svm",
            "regression",
            {
                "params": {"C": 1.0},
                "tuning": {"search_space": {"backend": "sklearn", "C": {"low": 1.0, "high": 2.0}}},
            },
            "fixed backend parameter",
        ),
        (
            "random_forest",
            "classification",
            {"params": {"max_depth": 0}},
            "greater than or equal to 1",
        ),
        ("dummy", "classification", {"tuning": {"enabled": True}}, "fixed dummy"),
        ("svm", "regression", {"validation": {"kind": "cross_validation"}}, "nested_cv"),
        ("svm", "regression", {"outlier_analysis": {"enabled": True}}, "outlier_analysis"),
        ("svm", "regression", {"tuning": {"engine": "optuna_tpe_multivariate"}}, "not supported"),
    ],
)
def test_incompatible_sklearn_options_fail_at_request_boundary(estimator, task, opts, error):
    with pytest.raises(ValidationError, match=error):
        request(estimator, task, **opts)


def test_tuning_can_pin_a_subset_or_all_dimensions_and_choose_all_rows():
    bound = request(
        "svm",
        "classification",
        params={"kernel": "linear", "C": 2.0},
        tuning={
            "n_trials": 13,
            "objective": {"metric": "balanced_accuracy", "direction": "maximize"},
        },
    )
    assert bound.tuning.objective.subset == "all"
    assert training_budget(bound)["candidate_count"] == 1
    space = {"backend": "sklearn", "epsilon": {"low": 0.02, "high": 0.04}}
    active = request(
        "svm", params={"kernel": "linear", "C": 1.0}, tuning={"n_trials": 3, "search_space": space}
    )
    assert training_budget(active)["estimated_fits"] == 4


@pytest.mark.parametrize(
    ("spec", "fits"),
    [
        ({"kind": "holdout", "split_sizes": [0.8, 0.2]}, 1),
        ({"kind": "repeated_holdout", "split_sizes": [0.8, 0.2], "n_repeats": 3}, 3),
        ({"kind": "repeated_holdout", "n_repeats": 3}, 18),
        ({"kind": "full_train"}, 1),
        ({"kind": "nested_cv", "n_outer_folds": 2, "n_inner_folds": 3}, 32),
    ],
)
def test_sklearn_budget_counts_search_and_refits(spec, fits):
    assert training_budget(request(validation=spec))["estimated_fits"] == fits


@pytest.mark.parametrize(
    ("kind", "total", "costs"),
    [
        ("nested_cv", 5 * (3 * 3 + 1) * 2 + 5 * (3 + 1), [50, 50, 20]),
        ("standard_qsar", 50 + 6 + 2, [50, 6, 2]),
    ],
)
def test_mixed_campaign_budgets_include_every_estimator_and_representation(kind, total, costs):
    campaign = QsariaBenchmarkRequest(
        target_columns=["endpoint"],
        task_type="regression",
        backends=["lightgbm", "sklearn"],
        sklearn_estimators=["svm", "dummy"],
        validation={"kind": kind},
        include_candidate_variants=False,
        nested_search_trials=3 if kind == "nested_cv" else None,
    )
    budget = _benchmark_budget(campaign)
    assert [row["candidate_id"] for row in budget["candidate_budgets"]] == [
        "lightgbm_rdkit_all",
        "sklearn_svm_rdkit_all",
        "sklearn_dummy_rdkit_all",
    ]
    assert [row["estimated_fits"] for row in budget["candidate_budgets"]] == costs
    assert budget["campaign_estimated_fits"] == total
    assert f"{total} fits" in render_validation_budget(budget)
    assert (
        _benchmark_budget(campaign.model_copy(update={"include_candidate_variants": True}))[
            "campaign_estimated_fits"
        ]
        == 3 * total
    )


def test_sklearn_remains_opt_in_and_run_request_uses_discriminated_union():
    assert (
        "sklearn"
        not in QsariaBenchmarkRequest(target_columns=["y"], task_type="classification").backends
    )
    built = build_backend_run_request(
        backend="sklearn",
        train_csv="data.csv",
        output_dir="out",
        task_type="regression",
        smiles_columns=["smiles"],
        target_columns=["y"],
        resolved_parameters={"estimator": "svm", "C": 2.5},
    )
    assert isinstance(built, SklearnRunRequest)
    assert TypeAdapter(BackendRunRequest).validate_python(built.model_dump()) == built


def test_nested_ensemble_and_clipping_preview_bind_to_the_same_request():
    from cs_copilot.tools.prediction.protocol_execution import (
        prepare_protocol_request,
        preview_modeling_protocol,
    )

    fields = {
        "endpoint": "logS",
        "question": "Estimate solubility for new scaffolds",
        "task_type": "regression",
        "unit": "log10(mol/L)",
        "deployment": "new scaffolds",
        "validation": {"kind": "nested_cv", "n_outer_folds": 2, "n_inner_folds": 2},
    }
    settings = {
        "backends": ["sklearn", "lightgbm"],
        "sklearn_estimators": ["random_forest", "svm", "ridge", "dummy"],
        "sklearn_clip_estimators": ["ridge"],
        "nested_ensemble_estimators": ["random_forest", "svm"],
        "nested_search_trials": 2,
        "include_candidate_variants": False,
    }
    plan = preview_modeling_protocol(fields, request=settings, benchmark=True)
    assert prepare_protocol_request(plan["snapshot"], settings, benchmark=True) == plan["request"]
    assert plan["budget"]["campaign_estimated_fits"] == 46
    costs = {row["candidate_id"]: row for row in plan["budget"]["candidate_budgets"]}
    assert costs["sklearn_ridge_rdkit_all"]["clip_to_training_range"] is True
    assert not costs["sklearn_svm_rdkit_all"].get("clip_to_training_range")
    assert costs["sklearn_ensemble_rdkit_all"]["member_ids"] == [
        "sklearn_random_forest_rdkit_all",
        "sklearn_svm_rdkit_all",
    ]
    assert costs["sklearn_ensemble_rdkit_all"]["estimated_fits"] == 0
    assert "0 additional fits" in plan["preview"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"nested_ensemble_estimators": ["svm"]},
        {"nested_ensemble_estimators": ["svm", "svm"]},
        {"nested_ensemble_estimators": ["svm", "ridge"]},
        {"sklearn_clip_estimators": ["random_forest"]},
        {"sklearn_clip_estimators": ["ridge"]},
        {"sklearn_clip_estimators": ["svm", "svm"]},
        {"sklearn_clip_estimators": ["svm"], "backends": ["lightgbm"]},
        {"nested_ensemble_estimators": ["random_forest", "svm"], "validation": {"kind": "holdout"}},
    ],
)
def test_unsupported_member_or_clipping_selection_is_rejected(overrides):
    settings = {
        "backends": ["sklearn"],
        "validation": {"kind": "nested_cv"},
        "target_columns": ["logS"],
        "task_type": "regression",
        **overrides,
    }
    with pytest.raises(ValidationError):
        QsariaBenchmarkRequest(**settings)
