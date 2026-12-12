"""Contract to runtime parity for opt-in descriptor and transfer-learning campaigns."""

from types import SimpleNamespace

import pytest

from cs_copilot.tools.prediction.benchmark_toolkit import BenchmarkToolkit
from cs_copilot.tools.prediction.protocol_execution import (
    _benchmark_budget,
    preview_modeling_protocol,
)
from cs_copilot.tools.prediction.qsar_contracts import QsariaBenchmarkRequest
from cs_copilot.tools.prediction.tabular_representations import (
    AUTOMATIC_TABULAR_REPRESENTATION_NAMES,
    benchmark_plan,
)


def request(**kwargs):
    return QsariaBenchmarkRequest.model_validate(
        {
            "task_type": "regression",
            "target_columns": ["y"],
            "validation": {"kind": "nested_cv", "n_outer_folds": 3, "n_inner_folds": 2},
            "backends": ["sklearn", "lightgbm", "chemprop"],
            "representation_names": ["mordred_2d", "chemeleon_frozen"],
            "sklearn_estimators": ["ridge"],
            "chemprop_foundation_models": ["scratch", "CheMeleon"],
            "chemprop_epochs": 4,
            **kwargs,
        }
    )


def test_requested_features_and_graph_variants_share_the_preview_and_fit_plan(tmp_path):
    assert set(AUTOMATIC_TABULAR_REPRESENTATION_NAMES) == {
        "rdkit_all",
        "morgan_only",
        "morgan_count_only",
    }
    mixed = ["chemprop_chemeleon", "sklearn_ridge_mordred_2d", "lightgbm_chemeleon_frozen"]
    campaign = request(
        nested_search_trials=2,
        nested_ensemble_members=mixed,
        nested_ensemble_weighting="inner_cv",
    )
    rows, ensembles, excluded = benchmark_plan(campaign)
    budget = _benchmark_budget(campaign)
    assert not excluded
    assert (
        [row["candidate_id"] for row in rows + ensembles]
        == [c["candidate_id"] for c in budget["candidate_budgets"]]
        == [
            "sklearn_ridge_mordred_2d",
            "sklearn_ridge_chemeleon_frozen",
            "lightgbm_mordred_2d",
            "lightgbm_chemeleon_frozen",
            "chemprop_default",
            "chemprop_chemeleon",
            "mixed_ensemble",
        ]
    )
    assert budget["campaign_estimated_fits"] == 6 * 3 * (2 * 2 + 1)
    assert budget["graph_fits"] == 30
    assert budget["tabular_fits"] == 60
    assert isinstance(budget["gpu_available"], bool)
    assert {
        row["representation_name"]: row["raw_bytes_per_row"] for row in budget["feature_generation"]
    } == {"mordred_2d": 1613 * 8, "chemeleon_frozen": 2048 * 4}
    assert ensembles[0]["weighting"] == "inner_cv"
    assert ensembles[0]["member_ids"] == mixed
    assert budget["candidate_budgets"][-1]["estimated_fits"] == 0

    calls = []
    training = SimpleNamespace(train_qsar_model=lambda **kw: calls.append(kw) or {})
    bench = BenchmarkToolkit(training_toolkit=training)
    for candidate in rows:
        bench._train_candidate(
            candidate=candidate,
            train_csv="unused",
            task_type="regression",
            smiles_column="smiles",
            target_columns=["y"],
            candidate_dir=tmp_path / candidate["candidate_id"],
            validation=campaign.validation,
            selection_metric="mae",
            nested_search_trials=2,
            compute=campaign.compute,
            agent=None,
            capture_inner_oof=candidate["candidate_id"] in mixed,
        )
    for candidate, call in zip(rows, calls, strict=True):
        req = call["request"]
        assert req.tuning.n_trials == 2
        assert req.tuning.objective.metric == "mae"
        assert call.get("capture_inner_oof", False) == (candidate["candidate_id"] in mixed)
        if req.backend.name == "chemprop":
            assert req.backend.epochs == 4
            assert req.backend.foundation_model == candidate.get("foundation_model")
            assert req.representation.kind == "molecular_graph"
            assert req.tuning.parameters == ["ffn_hidden_dim"]
            assert "feature_cache_dir" not in call
        else:
            assert call["feature_cache_dir"] == str(tmp_path / "feature_cache")
            assert req.representation.name == candidate["representation_name"]


def test_ordinary_graph_comparison_defaults_to_one_fit_per_variant(tmp_path):
    campaign = request(
        validation={"kind": "holdout"},
        backends=["chemprop"],
        representation_names=None,
        chemprop_epochs=1,
    )
    calls = []
    training = SimpleNamespace(
        backend_mapping=lambda: {"chemprop": SimpleNamespace(is_available=lambda: True)},
        train_qsar_model=lambda **kw: calls.append(kw) or {},
    )
    bench = BenchmarkToolkit(training_toolkit=training)
    budget = _benchmark_budget(campaign)
    assert budget["graph_fits"] == budget["campaign_estimated_fits"] == 2
    for candidate in bench._expand_candidates(request=campaign):
        bench._train_candidate(
            candidate=candidate,
            train_csv="unused",
            task_type="regression",
            smiles_column="smiles",
            target_columns=["y"],
            candidate_dir=tmp_path,
            validation=campaign.validation,
            compute=campaign.compute,
            agent=None,
        )
    assert [c["request"].backend.foundation_model for c in calls] == [None, "CheMeleon"]
    assert all(c["request"].backend.warmup_epochs == 0 for c in calls)
    assert all(not c["request"].tuning.enabled for c in calls)
    assert all(not c["request"].outlier_analysis.enabled for c in calls)


def test_explicit_selection_overrides_defaults_and_honors_tabicl_specific_variants():
    campaign = request(
        validation={"kind": "holdout"},
        backends=["sklearn", "tabicl"],
        chemprop_foundation_models=None,
        chemprop_epochs=None,
        include_candidate_variants=False,
        tabicl_candidate_variants=["morgan_only"],
    )
    candidates, _, _ = benchmark_plan(campaign)
    assert [row["candidate_id"] for row in candidates] == [
        "sklearn_ridge_mordred_2d",
        "sklearn_ridge_chemeleon_frozen",
        "tabicl_morgan_only",
    ]


def test_invalid_mixed_members_rejected_before_any_fit():
    campaign = request(nested_ensemble_members=["chemprop_chemeleon", "sklearn_svm_rdkit_all"])
    with pytest.raises(ValueError, match="sklearn_svm_rdkit_all"):
        _benchmark_budget(campaign)


def test_protocol_binds_metric_for_nested_graph_models():
    fields = {
        "endpoint": "y",
        "question": "Estimate solubility",
        "task_type": "regression",
        "unit": "log10(mol/L)",
        "deployment": "new scaffolds",
        "metric": "mae",
        "validation": {"kind": "nested_cv", "n_outer_folds": 2, "n_inner_folds": 2},
    }
    settings = {
        "backend": {"name": "chemprop", "foundation_model": "CheMeleon"},
        "representation": {"kind": "molecular_graph"},
        "tuning": {"n_trials": 2},
    }
    preview = preview_modeling_protocol(fields, request=settings)
    assert preview["request"]["tuning"]["objective"] == {
        "metric": "mae",
        "direction": "minimize",
        "subset": "all",
    }
    assert preview["budget"]["estimated_fits"] == 10
