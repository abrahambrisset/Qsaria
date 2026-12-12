"""Verify sklearn estimators share nested selection, folds and scorecards."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import balanced_accuracy_score, log_loss, root_mean_squared_error

from cs_copilot.tools.prediction.nested_cv import run_nested_cv
from cs_copilot.tools.prediction.qsar_contracts import QsariaTrainingRequest


@pytest.mark.parametrize("estimator", ["random_forest", "svm"])
@pytest.mark.parametrize("task", ["regression", "classification", "multiclass_classification"])
def test_sklearn_nested_tuning_keeps_outer_predictions_and_reproducible_scores(
    tmp_path, estimator, task
):
    features = np.arange(60) % 7
    if task == "classification":
        labels = np.where(features % 3, "soluble", "insoluble")
    elif task == "multiclass_classification":
        labels = np.array(["low", "medium", "high"])[features % 3]
    else:
        labels = features / 3.0
    data = pd.DataFrame({"descriptor": features.astype(float), "measurement": labels})
    data.loc[::13, "descriptor"] = np.nan
    source = tmp_path / "source.csv"
    data.to_csv(source, index=False)
    if estimator == "random_forest":
        backend = {"name": "sklearn", "estimator": estimator, "n_estimators": 8}
        param = "min_samples_leaf"
    else:
        backend = {"name": "sklearn", "estimator": estimator, "kernel": "linear"}
        param = "C"
    request = QsariaTrainingRequest.model_validate(
        {
            "task_type": task,
            "target_columns": ["measurement"],
            "backend": backend,
            "representation": {"kind": "precomputed", "feature_columns": ["descriptor"]},
            "validation": {
                "kind": "nested_cv",
                "split_family": "random",
                "n_outer_folds": 2,
                "n_inner_folds": 2,
                "seed": 12,
            },
            "tuning": {"n_trials": 2, "parameters": [param]},
        }
    )
    result = run_nested_cv(
        train_csv=str(source),
        output_dir=str(tmp_path / "results"),
        feature_columns=["descriptor"],
        request=request,
    )
    details = result["nested_cv"]
    assert result["backend_name"] == "sklearn" and result["evaluation_only"]
    assert details["estimator"] == estimator and details["n_fits"] == 10
    manifest = json.loads(Path(details["fold_manifest_path"]).read_text())
    for outer in manifest["folds"]:
        assert len(outer["trials"]) == 2 and param in outer["selected_parameters"]
        for inner in outer["inner_folds"]:
            assert set(inner["train"]) | set(inner["val"]) == set(outer["train"])
            assert set(inner["val"]).isdisjoint(outer["test"])
    oof = pd.read_csv(details["outer_oof_predictions_path"])
    assert oof["source_row_index"].tolist() == list(range(len(data)))
    assert len(set(oof["outer_fold"])) == 2
    if task != "regression":
        assert oof["y_true"].tolist() == list(labels)
        assert set(oof["y_pred"]) <= set(labels)
        assert details["outer_oof_metrics"]["balanced_accuracy"] == pytest.approx(
            balanced_accuracy_score(labels, oof["y_pred"])
        )
        if task == "classification":
            assert details["outer_oof_metrics"]["brier_score"] == pytest.approx(
                np.mean((oof["positive_probability"] - (labels == "soluble")) ** 2)
            )
        else:
            probabilities = oof[[f"probability_{label}" for label in sorted(set(labels))]]
            assert details["outer_oof_metrics"]["log_loss"] == pytest.approx(
                log_loss(labels, probabilities)
            )
    else:
        assert details["outer_oof_metrics"]["rmse"] == pytest.approx(
            root_mean_squared_error(labels, oof["y_pred"])
        )


def test_clipping_bounds_and_counts_are_local_to_each_outer_training_partition(tmp_path):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    x = np.arange(32, dtype=float)
    y = x * 0.14
    x[-1] = 1e10
    source = tmp_path / "source.csv"
    pd.DataFrame({"x": x, "y": y}).to_csv(source, index=False)
    request = QsariaTrainingRequest(
        task_type="regression",
        target_columns=["y"],
        representation={"kind": "precomputed", "feature_columns": ["x"]},
        backend={
            "name": "sklearn",
            "estimator": "ridge",
            "clip_to_training_range": True,
            "alpha": 1.0,
        },
        validation={
            "kind": "nested_cv",
            "n_outer_folds": 2,
            "n_inner_folds": 2,
            "split_family": "random",
            "seed": 1,
        },
    )
    nested = run_nested_cv(
        train_csv=str(source),
        request=request,
        output_dir=str(tmp_path / "run"),
        feature_columns=["x"],
    )["nested_cv"]
    oof = pd.read_csv(nested["outer_oof_predictions_path"]).set_index("source_row_index")
    manifest = json.loads(Path(nested["fold_manifest_path"]).read_text())
    affected = 0
    for partition in manifest["folds"]:
        train, test = partition["train"], partition["test"]
        train_x = x[train, None]
        scaler = StandardScaler().fit(train_x)
        model = Ridge().fit(scaler.transform(train_x), y[train])
        bounded = x[test].clip(train_x.min(), train_x.max())
        expected = model.predict(scaler.transform(bounded[:, None]))
        np.testing.assert_allclose(oof.loc[test, "y_pred"], expected)
        counts = (bounded != x[test]).astype(int)
        np.testing.assert_array_equal(oof.loc[test, "prediction_clipped_feature_count"], counts)
        affected += int(counts.sum())
    assert affected > 0
    assert (
        manifest["feature_clipping"]
        == nested["feature_clipping"]
        == {"outer_oof": {"n_rows_clipped": affected, "n_values_clipped": affected}}
    )
