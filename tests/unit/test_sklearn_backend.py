"""Public estimator round trips and fold-local preprocessing."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from cs_copilot.tools.prediction.backend import (
    InvalidPredictionInputError,
    PredictionModelRecord,
    PredictionTaskSpec,
)
from cs_copilot.tools.prediction.prediction_rows import ROW_ID
from cs_copilot.tools.prediction.sklearn_backend import SklearnBackend, SklearnRunRequest


def _input(tmp_path, task):
    n = 30
    values = np.arange(n, dtype=float)
    values[0:2] = [np.nan, np.inf]
    values[-3:] = 9000.0
    target = np.cos(np.arange(n)) + 0.1 * np.arange(n)
    if task != "regression":
        classes = ["active", "inactive"] if task == "classification" else ["a", "b", "c"]
        target = [classes[i % len(classes)] for i in range(n)]
    data = pd.DataFrame(
        {
            "endpoint": target,
            "descriptor": values,
            "bit": np.arange(n) % 4,
            "smiles": ["CCO", "CCN"] * 15,
            ROW_ID: [f"source-{i}" for i in reversed(range(n))],
        }
    )
    path = tmp_path / "input.csv"
    data.to_csv(path, index=False)
    return data, path


def _request(tmp_path, path, task, estimator, **overrides):
    options = {
        "train_csv": str(path),
        "output_dir": str(tmp_path / "run"),
        "target_columns": ["endpoint"],
        "task_type": task,
        "estimator": estimator,
        "split_payload": [
            {"train": list(range(20)), "val": list(range(20, 24)), "test": list(range(24, 30))}
        ],
        "feature_columns": ["descriptor", "bit"],
        "return_prediction_frames": True,
    }
    if estimator == "random_forest":
        options["n_estimators"] = 10
    return SklearnRunRequest(**{**options, **overrides})


@pytest.mark.parametrize("estimator", ["random_forest", "svm", "ridge", "dummy"])
@pytest.mark.parametrize("task", ["regression", "classification", "multiclass_classification"])
def test_train_evaluate_and_reload(tmp_path, estimator, task):
    data, path = _input(tmp_path, task)
    run = _request(tmp_path, path, task, estimator)
    backend = SklearnBackend()
    result = backend.train_model(run)
    assert result["feature_columns"] == ["descriptor", "bit"]
    assert result["effective_train_count"] == 20
    assert result["metrics"]["validation"]["n"] == 4
    assert result["metrics"]["test"]["n"] == 6
    frame = result["test_prediction_frame"]
    assert list(frame[ROW_ID]) == list(data[ROW_ID].iloc[24:])
    with Path(result["model_path"]).open("rb") as handle:
        model = pickle.load(handle)["model"]
    # Neither the held-out outliers nor the infinite training value influence the median.
    assert model["imputer"].statistics_[0] == np.median(np.arange(2, 20))
    if estimator in ("ridge", "svm"):
        assert model["scaler"].mean_[0] == pytest.approx(10.5)

    fresh = tmp_path / "unlabeled.csv"
    data.iloc[24:][::-1].drop(columns="endpoint").to_csv(fresh, index=False)
    record = PredictionModelRecord(
        "trained",
        "sklearn",
        result["model_path"],
        PredictionTaskSpec(task, target_columns=["endpoint"]),
    )
    predicted_path = str(tmp_path / "predictions.csv")
    SklearnBackend().predict_from_csv(str(fresh), record, predicted_path)
    actual = pd.read_csv(predicted_path)
    expected = pd.read_csv(result["test_predictions_path"])[::-1].reset_index(drop=True)
    pd.testing.assert_frame_equal(actual, expected.drop(columns=["y_true", "y_pred"]))
    if task == "regression":
        assert result["metrics"]["test"]["mse"] == pytest.approx(
            ((expected["y_true"] - expected["prediction"]) ** 2).mean()
        )
    else:
        classes = ["inactive", "active"] if task == "classification" else ["a", "b", "c"]
        assert result["class_labels"] == classes
        np.testing.assert_allclose(
            actual[[f"probability_{label}" for label in classes]].sum(axis=1), 1
        )
        if len(classes) == 2:
            np.testing.assert_allclose(
                actual["positive_probability"], actual[f"probability_{classes[1]}"]
            )


def test_held_out_labels_do_not_define_classifier_classes(tmp_path):
    data, path = _input(tmp_path, "classification")
    data.loc[29, "endpoint"] = "held-out-only"
    data.to_csv(path, index=False)
    run = _request(tmp_path, path, "classification", "svm")
    with pytest.raises(InvalidPredictionInputError, match="unknown training class"):
        SklearnBackend().train_model(run)
    assert not Path(run.output_dir).exists()


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"feature_columns": [ROW_ID]}, "numeric features"),
        ({"feature_columns": ["endpoint"]}, "numeric features"),
        ({"split_payload": [{"train": [0, 1, 2], "test": [2]}]}, "disjoint"),
        ({"split_payload": [{"train": [0, 1, 2], "test": [-1]}]}, "disjoint"),
    ],
)
def test_invalid_features_and_partitions(tmp_path, overrides, error):
    _, path = _input(tmp_path, "regression")
    with pytest.raises(InvalidPredictionInputError, match=error):
        SklearnBackend().train_model(_request(tmp_path, path, "regression", "svm", **overrides))


def test_ignored_estimator_options_rejected(tmp_path):
    with pytest.raises(ValidationError, match="Unsupported random_forest options"):
        _request(tmp_path, tmp_path / "input.csv", "regression", "random_forest", C=5)


def test_registered_morgan_count_model_rebuilds_features_from_smiles(tmp_path):
    from cs_copilot.tools.features.molecular_feature_toolkit import MolecularFeatureToolkit

    data, path = _input(tmp_path, "regression")
    prepared = tmp_path / "prepared.csv"
    MolecularFeatureToolkit().smiles_to_morgan_fingerprints(
        str(path),
        output_csv=str(prepared),
        fingerprint_kind="count",
        feature_prefix="cfp_",
        include_input_columns=True,
        n_jobs=1,
    )
    features = pd.read_csv(prepared).filter(like="cfp_")
    varying = features.columns[features.nunique() > 1].tolist()
    assert varying
    backend = SklearnBackend()
    result = backend.train_model(
        _request(tmp_path, prepared, "regression", "random_forest", feature_columns=varying)
    )
    fresh = tmp_path / "fresh.csv"
    data.iloc[24:][[ROW_ID, "smiles"]].rename(columns={"smiles": "molecule"}).to_csv(
        fresh, index=False
    )
    record = PredictionModelRecord(
        "trained",
        "sklearn",
        result["model_path"],
        PredictionTaskSpec("regression", smiles_columns=["molecule"], target_columns=["endpoint"]),
        inference_profile={"representation_name": "morgan_count_only"},
    )
    output = str(tmp_path / "predictions.csv")
    backend.predict_from_csv(str(fresh), record, output)
    predicted = pd.read_csv(output)
    pd.testing.assert_series_equal(
        predicted["prediction"], result["test_prediction_frame"]["prediction"]
    )
    assert list(predicted[ROW_ID]) == list(data[ROW_ID].iloc[24:])


def test_no_finite_training_features(tmp_path):
    data, path = _input(tmp_path, "regression")
    data.loc[:19, ["descriptor", "bit"]] = np.nan
    data.to_csv(path, index=False)
    with pytest.raises(InvalidPredictionInputError, match="observed finite value"):
        SklearnBackend().train_model(_request(tmp_path, path, "regression", "svm"))
