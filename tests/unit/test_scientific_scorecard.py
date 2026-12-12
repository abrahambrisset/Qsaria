"""Scientific scorecards use aligned observations, class probabilities and validation roles."""

import json
import math

import numpy as np
import pandas as pd
import pytest

from cs_copilot.tools.prediction.training_orchestration import (
    build_classification_prediction_frame,
    build_cross_validation_artifacts,
    classification_metrics_from_prediction_frame,
    classification_probabilities_from_frame,
    compute_classification_metrics,
    compute_regression_metrics,
)


def test_regression_filters_nonfinite_reports_signed_bias_and_inclusive_tolerance():
    metrics = compute_regression_metrics(
        pd.Series([1, 2, 8, np.inf, "missing", 100]),
        pd.Series([2, 4, 7, 1, 1, -np.inf]),
        absolute_error_tolerance=1,
    )
    assert metrics["n"] == 3
    assert metrics["bias"] == pytest.approx(2 / 3)
    assert metrics["rmse"] == pytest.approx(math.sqrt(2))
    assert metrics["within_tolerance"] == pytest.approx(2 / 3)
    assert metrics["absolute_error_tolerance"] == 1
    assert "within_tolerance" not in compute_regression_metrics(pd.Series([0]), pd.Series([1]))
    assert compute_regression_metrics(pd.Series([np.inf]), pd.Series([1])) == {"n": 0}
    constant = compute_regression_metrics(pd.Series([1, 1]), pd.Series([1, 1]))
    assert constant["bias"] == 0 and constant["r2"] is None and constant["spearman"] is None
    json.dumps(constant, allow_nan=False)


@pytest.mark.parametrize("tolerance", [-1, np.nan, np.inf])
def test_regression_rejects_invalid_tolerance(tolerance):
    with pytest.raises(ValueError, match="absolute_error_tolerance"):
        compute_regression_metrics(
            pd.Series([1]), pd.Series([2]), absolute_error_tolerance=tolerance
        )


def test_binary_scores_keep_row_and_domain_label_order():
    labels = ["untreated", "responds"]
    truth = pd.Series(["responds", None, "untreated", "outside", "responds", "untreated"])
    pred = pd.Series(["responds", "responds", "responds", "untreated", "responds", "untreated"])
    score = pd.Series([0.9, 0.5, 0.8, 0.1, 0.8, np.nan])
    metrics = compute_classification_metrics(
        truth, pred, class_labels=labels, positive_probabilities=score
    )
    assert metrics["positive_class"] == "responds"
    assert metrics["n"] == 4 and metrics["n_scores"] == 3
    assert metrics["prevalence"] == 0.5 and metrics["score_prevalence"] == pytest.approx(2 / 3)
    assert metrics["average_precision"] == pytest.approx((1 + 2 / 3) / 2)
    assert metrics["mcc"] == pytest.approx(1 / math.sqrt(3))
    assert metrics["brier_score"] == pytest.approx((0.1**2 + 0.8**2 + 0.2**2) / 3)


def test_binary_omits_probability_metrics_when_unsupported():
    truth = pd.Series(["low", "high"])
    pred = pd.Series(["low", "low"])
    labels = ["low", "high"]
    hard_only = compute_classification_metrics(truth, pred, class_labels=labels)
    assert hard_only["mcc"] is None
    assert {"brier_score", "roc_auc", "average_precision"}.isdisjoint(hard_only)
    margin = compute_classification_metrics(
        truth, pred, class_labels=labels, positive_scores=pd.Series([-2, 3])
    )
    assert margin["average_precision"] == 1 and "brier_score" not in margin
    bounded_scores = compute_classification_metrics(
        truth, pred, class_labels=labels, positive_scores=pd.Series([0.2, 0.6])
    )
    assert bounded_scores["roc_auc"] == 1 and "brier_score" not in bounded_scores
    one = compute_classification_metrics(
        truth[:1], pred[:1], class_labels=labels, positive_probabilities=pd.Series([0.2])
    )
    assert one["prevalence"] == 0
    assert "roc_auc" not in one and "average_precision" not in one
    assert one["brier_score"] == pytest.approx(0.04)


def test_balanced_accuracy_and_macro_f1_handle_unobserved_classes():
    truth = pd.Series(["A", "A"])
    for pred, accuracy, f1 in [(["A", "A"], 1, 1), (["A", "B"], 0.5, 1 / 3)]:
        metrics = compute_classification_metrics(
            truth, pd.Series(pred), class_labels=["A", "B", "C"]
        )
        assert metrics["balanced_accuracy"] == metrics["accuracy"] == accuracy
        assert metrics["recall_macro"] == accuracy and metrics["f1_macro"] == pytest.approx(f1)
        b, c = metrics["per_class"][1:]
        assert b["recall"] is None and b["support"] == 0 and c["recall"] is None
        assert b["f1"] == (None if pred == ["A", "A"] else 0)
        assert c["precision"] is None and c["f1"] is None


def test_multiclass_log_loss_aligns_by_label_and_counts_valid_probabilities():
    labels = ["low", "medium", "high"]
    truth = pd.Series(["high", "low", "medium", "medium", "low"])
    pred = pd.Series(["high", "medium", "medium", "medium", "low"])
    probabilities = pd.DataFrame(
        {
            "medium": [0.05, 0.6, 0.7, 0.9, -0.1],
            "high": [0.9, 0.2, 0.2, np.inf, 0.2],
            "low": [0.05, 0.2, 0.1, 0.2, 0.9],
        }
    )
    metrics = compute_classification_metrics(
        truth, pred, class_labels=labels, class_probabilities=probabilities
    )
    assert metrics["n"] == 5 and metrics["n_scores"] == 3
    assert metrics["log_loss"] == pytest.approx(-np.log([0.9, 0.2, 0.7]).mean())
    assert metrics["mcc"] == pytest.approx(0.734968415259167)
    assert "brier_score" not in metrics and "average_precision" not in metrics
    for malformed in (probabilities.iloc[:, :2], probabilities.set_axis(["x", "y", "z"], axis=1)):
        assert "log_loss" not in compute_classification_metrics(
            truth, pred, class_labels=labels, class_probabilities=malformed
        )


def test_only_target_specific_probability_columns_enter_scorecard():
    frame = pd.DataFrame(
        {
            "actual": ["Low", "Mid", "High"],
            "pred": ["Low", "Mid", "High"],
            "aux_probability_High": [0.1, 0.1, 0.8],
            "aux_probability_Low": [0.8, 0.1, 0.1],
            "aux_probability_Mid": [0.1, 0.8, 0.1],
            "probability_Low": [0.2] * 3,
        }
    )
    metrics = classification_metrics_from_prediction_frame(
        frame,
        true_column="actual",
        prediction_column="pred",
        target_column="aux",
        primary_target=False,
        class_labels=["Low", "Mid", "High"],
    )
    assert metrics["log_loss"] == pytest.approx(-math.log(0.8))
    assert metrics["mcc"] == 1


@pytest.mark.parametrize("labels", [["inactive", "active"], [0, 1], ["01", "02"]])
def test_oof_classification_scores_validation_labels_and_probabilities_only(tmp_path, labels):
    negative, positive = labels
    runs = []
    for fold, positives in ((1, [0.2, 0.9]), (2, [0.8, 0.7])):
        source = [fold * 2, fold * 2 + 1]
        path = tmp_path / f"validation_{fold}.csv"
        pd.DataFrame(
            {
                "source_row_index": source[::-1],
                "y_true": [positive, negative],
                "y_pred": [positive, negative if fold == 1 else positive],
                "positive_probability": positives[::-1],
            }
        ).to_csv(path, index=False)
        runs.append(
            {
                "validation_predictions_path": str(path),
                "class_labels": labels,
                "split_payload": [{"val": source, "test": [88, 89], "metadata": {"cv_fold": fold}}],
            }
        )
    runs.append(
        {"test_predictions_path": str(path), "split_payload": [{"val": [70, 71], "test": [88, 89]}]}
    )
    result = build_cross_validation_artifacts(
        split_results=runs,
        output_dir=tmp_path / "cv",
        target_column="activity",
        task_type="classification",
    )
    summary = result["summary"]
    assert summary["n_predictions"] == 4 and summary["n_scored_folds"] == 2
    assert "q2" not in summary["metrics"] and "rmse" not in summary["metrics"]
    assert summary["metrics"]["accuracy"]["mean"] == 0.75
    assert summary["metrics"]["brier_score"]["mean"] == pytest.approx(
        (0.04 + 0.01 + 0.64 + 0.09) / 4
    )
    assert len(pd.read_csv(result["fold_metrics_path"])) == 2
    assert list(pd.read_csv(result["fold_predictions_path"])["source_row_index"]) == [2, 3, 4, 5]


def test_oof_regression_keeps_bias_tolerance_and_original_q2(tmp_path):
    path = tmp_path / "validation.csv"
    pd.DataFrame({"y_true": [1, 2], "y_pred": [2, 2]}).to_csv(path, index=False)
    result = build_cross_validation_artifacts(
        split_results=[
            {
                "validation_predictions_path": str(path),
                "split_payload": [{"val": [3, 4]}],
            }
        ],
        output_dir=tmp_path,
        target_column="potency",
        absolute_error_tolerance=0,
    )
    metrics = result["summary"]["metrics"]
    assert metrics["within_tolerance"]["mean"] == 0.5
    assert metrics["bias"]["mean"] == 0.5
    assert metrics["q2"]["mean"] == metrics["r2"]["mean"] == -1


def test_oof_requires_explicit_observations_and_unique_rows_per_repeat(tmp_path):
    path = tmp_path / "validation.csv"
    run = {"validation_predictions_path": str(path), "split_payload": [{"val": [1, 2]}]}
    pd.DataFrame({"activity": [1, 2], "prediction": [1, 2]}).to_csv(path, index=False)
    assert not build_cross_validation_artifacts(
        split_results=[run], output_dir=tmp_path, target_column="activity"
    )
    pd.DataFrame({"y_true": [1, 2], "y_pred": [2, 2]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="more than once"):
        build_cross_validation_artifacts(
            split_results=[run, run], output_dir=tmp_path, target_column="activity"
        )


def test_probability_headers_survive_slug_collisions_and_tabicl_legacy_names():
    labels = ["A-B", "a b", "other"]
    probabilities = pd.DataFrame([[0.10, 0.65, 0.25], [0.50, 0.25, 0.25]])
    frame = build_classification_prediction_frame(
        predicted_codes=[1, 0],
        class_labels=labels,
        target_column="activity",
        probabilities=probabilities,
        primary_target=False,
    )
    assert "activity_probability_other" in frame
    legacy = probabilities.set_axis([f"activity_probability_{label}" for label in labels], axis=1)
    for predictions in (frame, legacy):
        result = classification_probabilities_from_frame(
            predictions, labels[::-1], target_column="activity", primary_target=False
        )
        np.testing.assert_allclose(result, probabilities.iloc[:, ::-1])
