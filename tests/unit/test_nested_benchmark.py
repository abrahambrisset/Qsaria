import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cs_copilot.tools.prediction.benchmark_toolkit import BenchmarkToolkit
from cs_copilot.tools.prediction.qsar_contracts import QsariaBenchmarkRequest
from cs_copilot.tools.prediction.training_orchestration import (
    compute_classification_metrics,
    compute_regression_metrics,
)


class NestedTraining:
    def __init__(self, *, defect=None, available=True):
        self.available = available
        self.defect = defect
        self.requests = []

    def backend_mapping(self):
        return {
            backend: SimpleNamespace(is_available=lambda: self.available)
            for backend in ("sklearn", "lightgbm")
        }

    def train_qsar_model(self, *, request, train_csv, output_dir, **kwargs):
        self.requests.append(request)
        index = len(self.requests)
        if index == 2 and self.defect == "failure":
            raise ValueError("inner fit failed")
        folder = Path(output_dir)
        folder.mkdir(parents=True)
        observed = pd.read_csv(train_csv).target
        prediction = observed.copy()
        if request.task_type == "regression":
            prediction = observed + (0.3 / index)
            metrics = compute_regression_metrics(observed, prediction)
        else:
            if index != 2:
                prediction.iloc[:2] = prediction.iloc[:2][::-1].values
            metrics = compute_classification_metrics(observed, prediction)
        folds = [1, 2] * (len(observed) // 2)
        if index == 2 and self.defect == "different_folds":
            folds[0], folds[1] = folds[1], folds[0]
        predictions = pd.DataFrame(
            {
                "source_row_index": range(len(observed)),
                "outer_fold": folds,
                "y_true": observed,
                "y_pred": prediction,
            }
        )
        if request.task_type != "regression":
            labels = sorted(observed.unique())
            confidence = 0.9 if index == 2 else 0.6
            for label in labels if index == 2 else reversed(labels):
                predictions[f"probability_{label.lower()}"] = np.where(
                    prediction == label, confidence, (1 - confidence) / (len(labels) - 1)
                )
            if index == 2 and self.defect == "invalid_probability":
                predictions.loc[0, "probability_a"] = -0.5
            if index == 2 and self.defect == "missing_probability":
                predictions = predictions.drop(columns=["probability_b"])
        if index % 2:
            predictions = predictions.iloc[::-1]
        if index == 2 and self.defect == "missing_rows":
            predictions = predictions.iloc[1:]
        if index == 2 and self.defect == "relabelled":
            predictions.loc[predictions.index[-1], "y_true"] = 100
        if index == 2 and self.defect == "stale_score":
            metrics["mae"] = 0
        path = folder / "outer_oof_predictions.csv"
        predictions.to_csv(path, index=False)
        trials = request.tuning.n_trials if request.tuning.enabled else 1
        clipping = {}
        if getattr(request.backend, "clip_to_training_range", False):
            clipping = {"outer_oof": {"n_rows_clipped": 3, "n_values_clipped": 9}}
        return {
            "evaluation_only": True,
            "metrics": {"validation": {"mae": -1000}},
            "nested_cv": {
                "outer_oof_metrics": metrics,
                "feature_clipping": clipping,
                "n_rows": len(observed),
                "outer_oof_predictions_path": str(path),
                "n_outer_folds": 2,
                "n_inner_folds": 2,
                "n_fits": 2 * (2 * trials + 1),
                "search_trials_per_outer": [trials, trials],
            },
        }


def campaign(tmp_path, *, training, task="regression", overrides=None):
    toolkit = BenchmarkToolkit(training_toolkit=training)
    source = tmp_path / "source.csv"
    target = {
        "regression": range(12),
        "classification": ["A", "B"] * 6,
        "multiclass_classification": ["A", "B", "C"] * 4,
    }[task]
    pd.DataFrame({"smiles": ["C"] * 12, "target": target}).to_csv(source, index=False)
    settings = {
        "task_type": task,
        "target_columns": ["target"],
        "selection_metric": "mae" if task == "regression" else "f1_macro",
        "validation": {
            "kind": "nested_cv",
            "seed": 42,
            "split_family": "random",
            "n_outer_folds": 2,
            "n_inner_folds": 2,
        },
        "backends": ["lightgbm", "chemprop", "tabicl"],
        "nested_search_trials": 2,
        **(overrides or {}),
    }
    return toolkit.benchmark_qsar_models(
        str(source), settings, str(tmp_path / "bench"), agent=SimpleNamespace(session_state={})
    )


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_nested_benchmark_compares_outer_rows_reports_cost_and_selection_bias(tmp_path, task):
    training = NestedTraining()
    result = campaign(tmp_path, training=training, task=task)
    rows = result["leaderboard"]
    assert len(rows) == len(training.requests) == 3
    assert all(
        request.validation.seed == 42
        and request.tuning.n_trials == 2
        and request.tuning.objective.subset == "all"
        for request in training.requests
    )
    assert all(
        request.tuning.objective.metric == result["selection_metric"]
        for request in training.requests
    )
    assert result["best_overall_candidate"] == rows[0]["candidate_id"]
    assert result["selection_status"] == "selected"
    assert result["selection_partition"] == "outer_oof"
    assert "optimistic" in result["selection_warning"]
    assert len({row["outer_fold_assignment_digest"] for row in rows}) == 1
    assert all(row["status"] == "evaluated" and row["n_rows"] == 12 for row in rows)
    assert result["cost"]["planned_fits"] == result["cost"]["n_fits"] == 30
    assert result["persisted_model_mapping"] == [] and result["evaluation_only"]
    assert {row["backend_name"]: row["status"] for row in result["excluded_backends"]} == {
        "chemprop": "unsupported",
        "tabicl": "unsupported",
    }
    handoff = result["reporting_handoff"]
    facts = handoff["report_facts"]
    assert facts["schema_version"] == "2.0" and facts["report_kind"] == "benchmark"
    assert facts["evaluation"]["scope"] == "internal" and facts["evaluation"]["evaluation_only"]
    assert facts["selection"]["winner"] == rows[0]["candidate_id"]
    assert facts["selection"]["warning"] == result["selection_warning"]
    assert facts["training_protocol"]["fit_budget"] == result["cost"]
    assert facts["artifacts"]["candidates"][rows[0]["candidate_id"]]["outer_oof_predictions_path"]
    assert len(handoff["report_tables"]["outer_oof_candidates"]["rows"]) == 3
    assert json.loads(Path(result["summary_path"]).read_text())["reporting_handoff"] == handoff
    assert "optimistic" in Path(result["report_path"]).read_text()
    assert json.loads(Path(result["summary_path"]).read_text())["cost"]["n_fits"] == 30


@pytest.mark.parametrize(
    "defect,status",
    [
        ("different_folds", "incomparable"),
        ("missing_rows", "incomplete"),
        ("relabelled", "incomplete"),
        ("stale_score", "incomplete"),
        ("failure", "incomplete"),
    ],
)
def test_nested_benchmark_withholds_unverified_recommendations(tmp_path, defect, status):
    result = campaign(tmp_path, training=NestedTraining(defect=defect))
    assert result["selection_status"] == status and result["best_overall_candidate"] is None
    facts = result["reporting_handoff"]["report_facts"]
    assert facts["selection"]["status"] == status and facts["selection"]["winner"] is None
    if defect == "failure":
        assert any(row.get("reason") == "inner fit failed" for row in facts["candidate_results"])
        assert result["cost"]["n_fits"] is None
        assert result["cost"]["reported_fits"] == 20
        assert result["cost"]["candidates_with_unreported_fits"] == 1


def test_nested_benchmark_no_eligible_backend_and_explicit_budget_scope(tmp_path):
    result = campaign(tmp_path, training=NestedTraining(available=False))
    assert result["selection_status"] == "unavailable" and not result["candidate_inventory"]
    assert result["cost"]["n_fits"] == 0 and result["persisted_model_mapping"] == []
    with pytest.raises(ValueError, match="nested_cv"):
        QsariaBenchmarkRequest(task_type="regression", target_columns=["Y"], nested_search_trials=2)


def test_nested_benchmark_default_trial_budget_and_metric(tmp_path):
    training = NestedTraining()
    result = campaign(
        tmp_path,
        training=training,
        overrides={
            "include_candidate_variants": False,
            "selection_metric": None,
            "nested_search_trials": None,
            "validation": {"kind": "nested_cv", "n_outer_folds": 2, "n_inner_folds": 2},
        },
    )
    assert training.requests[0].tuning.n_trials == 5
    assert (
        training.requests[0].validation.seed
        == result["campaign_seed_policy"]["campaign_seed"]
        == 42
    )
    assert result["selection_metric"] == "rmse"
    assert result["cost"]["planned_fits"] == 22
    assert result["selection_warning"] is None


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_mixed_nested_benchmark_uses_same_folds_and_estimator_budgets(tmp_path, task):
    training = NestedTraining()
    result = campaign(
        tmp_path,
        training=training,
        task=task,
        overrides={
            "backends": ["sklearn", "lightgbm"],
            "sklearn_estimators": ["random_forest", "svm", "dummy"],
            "include_candidate_variants": False,
        },
    )
    candidates = result["candidate_inventory"]
    assert {row["candidate_id"] for row in candidates} == {
        "lightgbm_rdkit_all",
        "sklearn_random_forest_rdkit_all",
        "sklearn_svm_rdkit_all",
        "sklearn_dummy_rdkit_all",
    }
    assert {getattr(r.backend, "estimator", None) for r in training.requests} == {
        None,
        "random_forest",
        "svm",
        "dummy",
    }
    assert all(r.validation.seed == 42 for r in training.requests)
    assert all(
        r.tuning.enabled == (getattr(r.backend, "estimator", None) != "dummy")
        for r in training.requests
    )
    rows = result["leaderboard"]
    assert len({row["outer_fold_assignment_digest"] for row in rows}) == 1
    assert all(row["status"] == "evaluated" for row in rows)
    assert all(
        row["n_fits"] == row["planned_fits"] == (6 if row.get("estimator") == "dummy" else 10)
        for row in rows
    )
    assert result["selection_status"] in {"selected", "tied"}
    assert result["cost"]["n_fits"] == result["cost"]["planned_fits"] == 36
    assert set(pd.read_csv(result["leaderboard_path"])["estimator"].dropna()) == {
        "random_forest",
        "svm",
        "dummy",
    }


@pytest.mark.parametrize("task", ["regression", "classification", "multiclass_classification"])
def test_predeclared_nested_ensemble_reuses_aligned_predictions_and_fit_budget(tmp_path, task):
    training = NestedTraining()
    result = campaign(
        tmp_path,
        training=training,
        task=task,
        overrides={
            "backends": ["sklearn", "lightgbm"],
            "nested_ensemble_estimators": ["random_forest", "svm"],
            "include_candidate_variants": False,
            **({"absolute_error_tolerance": 0.23} if task == "regression" else {}),
        },
    )
    assert len(training.requests) == 3
    assert result["cost"]["n_fits"] == result["cost"]["planned_fits"] == 30
    assert result["selection_status"] in {"selected", "tied"}
    assert result["persisted_model_mapping"] == [] and result["evaluation_only"]
    rows = {row["candidate_id"]: row for row in result["leaderboard"]}
    ensemble = rows["sklearn_ensemble_rdkit_all"]
    assert ensemble["status"] == "evaluated"
    assert ensemble["member_ids"] == ["sklearn_random_forest_rdkit_all", "sklearn_svm_rdkit_all"]
    assert ensemble["planned_fits"] == ensemble["n_fits"] == 0
    assert ensemble["member_fits_reused"] == 20
    assert len({row["outer_fold_assignment_digest"] for row in rows.values()}) == 1
    frame = pd.read_csv(ensemble["outer_oof_predictions_path"])
    assert frame["source_row_index"].tolist() == list(range(12))
    assert frame["outer_fold"].tolist() == [1, 2] * 6
    metrics = ensemble["outer_oof_metrics"]
    if task == "regression":
        assert ensemble["aggregation_strategy"] == "mean"
        np.testing.assert_allclose(frame["y_pred"], frame["y_true"] + 0.225)
        assert ensemble["selection_score"] == pytest.approx(0.225)
        assert metrics["within_tolerance"] == 1
    else:
        assert ensemble["aggregation_strategy"] == "soft_vote"
        assert ensemble["selection_score"] == 1.0
        assert frame["y_pred"].equals(frame["y_true"])
        # The first member misclassified the first two rows, with lower confidence.
        if task == "classification":
            assert frame["positive_probability"].iloc[0] == pytest.approx(0.35)
            assert metrics["brier_score"] == pytest.approx((2 * 0.35**2 + 10 * 0.25**2) / 12)
        else:
            assert frame["probability_a"].iloc[0] == pytest.approx(0.55)
            assert metrics["log_loss"] == pytest.approx(
                -(2 * np.log(0.55) + 10 * np.log(0.75)) / 12
            )
    manifest = json.loads(Path(ensemble["fold_manifest_path"]).read_text())
    assert [member["weight"] for member in manifest["members"]] == [0.5, 0.5]
    assert manifest["folds"][0]["test"] == list(range(0, 12, 2))
    assert pd.read_csv(ensemble["outer_fold_metrics_path"])["n"].tolist() == [6, 6]
    exported = pd.read_csv(result["leaderboard_path"]).set_index("candidate_id")
    assert (
        json.loads(exported.loc[ensemble["candidate_id"], "member_ids"]) == ensemble["member_ids"]
    )
    facts = result["reporting_handoff"]["report_facts"]["candidate_results"]
    assert (
        next(row for row in facts if row["backend_name"] == "ensemble")["member_fits_reused"] == 20
    )


@pytest.mark.parametrize(
    "defect,task,status",
    [
        ("failure", "regression", "incomplete"),
        ("missing_rows", "regression", "incomplete"),
        ("stale_score", "regression", "incomplete"),
        ("different_folds", "regression", "incomparable"),
        ("invalid_probability", "classification", "incomplete"),
        ("missing_probability", "multiclass_classification", "incomplete"),
    ],
)
def test_nested_ensemble_requires_every_member_on_the_same_folds(tmp_path, defect, task, status):
    result = campaign(
        tmp_path,
        training=NestedTraining(defect=defect),
        task=task,
        overrides={
            "backends": ["sklearn"],
            "nested_ensemble_estimators": ["random_forest", "svm"],
            "include_candidate_variants": False,
        },
    )
    assert result["selection_status"] == status
    assert result["best_overall_candidate"] is None
    ensemble = next(row for row in result["leaderboard"] if row["backend_name"] == "ensemble")
    assert ensemble["status"] == "unverified" and ensemble["reason"]
    assert "outer_oof_predictions_path" not in ensemble
    assert ensemble["n_fits"] == 0


def test_nested_ensemble_uses_only_requested_members_per_representation(tmp_path):
    result = campaign(
        tmp_path,
        training=NestedTraining(),
        overrides={
            "backends": ["sklearn"],
            "sklearn_estimators": ["random_forest", "svm", "ridge"],
            "sklearn_clip_estimators": ["ridge"],
            "nested_ensemble_estimators": ["svm", "random_forest"],
        },
    )
    ensembles = [row for row in result["leaderboard"] if row["backend_name"] == "ensemble"]
    assert len(ensembles) == 3
    for row in ensembles:
        assert row["status"] == "evaluated"
        name = row["representation_name"]
        assert row["member_ids"] == [f"sklearn_svm_{name}", f"sklearn_random_forest_{name}"]
    exported = pd.read_csv(result["leaderboard_path"])
    ridge = exported[exported["estimator"] == "ridge"]
    assert ridge["clip_to_training_range"].all()
    assert ridge["n_rows_clipped"].tolist() == [3, 3, 3]
    assert ridge["n_values_clipped"].tolist() == [9, 9, 9]
    facts = result["reporting_handoff"]["report_facts"]["candidate_results"]
    assert [row["n_rows_clipped"] for row in facts if row.get("estimator") == "ridge"] == [3, 3, 3]
