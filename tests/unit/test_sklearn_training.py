"""Validation metrics and the deployable sklearn artifact must describe distinct fits."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cs_copilot.tools.prediction.prediction_rows import ROW_ID
from cs_copilot.tools.prediction.qsar_contracts import QsariaTrainingRequest
from cs_copilot.tools.prediction.sklearn_backend import SklearnBackend
from cs_copilot.tools.prediction.sklearn_training import run_sklearn_training


@pytest.fixture
def descriptors(tmp_path):
    rng = np.random.default_rng(128)
    x = rng.normal(size=80)
    df = pd.DataFrame({ROW_ID: np.arange(100, 180), "x": x, "y": x**2 + rng.normal(0, 0.1, 80)})
    path = tmp_path / "descriptors.csv"
    df.to_csv(path, index=False)
    return path, df


def train(path, tmp_path, validation, *, tuning=None, task_type="regression", estimator="svm"):
    contract = {
        "backend": {"name": "sklearn", "estimator": estimator},
        "task_type": task_type,
        "target_columns": ["y"],
        "representation": {"kind": "precomputed", "feature_columns": ["x"]},
        "validation": {**validation, "seed": 17},
    }
    if tuning is not None:
        contract["tuning"] = tuning
    request = QsariaTrainingRequest.model_validate(contract)
    return run_sklearn_training(
        train_csv=str(path), request=request, output_dir=str(tmp_path), feature_columns=["x"]
    )


def test_tuned_holdout_keeps_test_out_of_every_trial(descriptors, tmp_path, monkeypatch):
    path, source = descriptors
    seen = []
    train_model = SklearnBackend.train_model

    def track(self, request):
        frame = pd.read_csv(request.train_csv)
        split = request.split_payload[0]
        seen.append(
            {
                key: frame.iloc[split.get(key, [])][ROW_ID].tolist()
                for key in ("train", "val", "test")
            }
        )
        return train_model(self, request)

    monkeypatch.setattr(SklearnBackend, "train_model", track)
    result = train(
        path,
        tmp_path,
        {"kind": "holdout", "split_sizes": [0.6, 0.2, 0.2]},
        tuning={"enabled": True, "n_trials": 3, "parameters": ["C"], "seed": 123},
    )
    assert result["n_fits"] == len(seen) == 4
    partition = result["selection_split_payload"][0]
    train_ids, val_ids, test_ids = (
        set(source.iloc[partition[k]][ROW_ID]) for k in ("train", "val", "test")
    )
    for trial in seen[:-1]:
        assert set(trial["train"]) == train_ids
        assert set(trial["val"]) == val_ids
        assert trial["test"] == []
    assert set(seen[-1]["train"]) == train_ids | val_ids
    assert set(seen[-1]["test"]) == test_ids
    assert result["selection_validation"]["metrics"]["all"] == result["metrics"]["validation"]
    assert pd.read_csv(result["validation_predictions_path"])[ROW_ID].tolist() == seen[0]["val"]
    assert pd.read_csv(result["test_predictions_path"])[ROW_ID].tolist() == seen[-1]["test"]
    assert result["metrics"]["validation"]["n"] == len(val_ids)
    assert result["metrics"]["test"]["n"] == len(test_ids)
    assert (
        result["selected_hyperparameters"]["C"]
        == result["hyperparameter_tuning"]["best_trial"]["params"]["C"]
    )
    assert json.loads(Path(result["canonical_summary_path"]).read_text())["n_fits"] == 4
    assert Path(result["best_model_path"]).is_file()


def test_repeated_fixed_classification_exposes_each_validation_run(descriptors, tmp_path):
    path, source = descriptors
    source["y"] = np.where(source["x"] > 0, "positive", "negative")
    source.to_csv(path, index=False)
    result = train(
        path,
        tmp_path,
        {"kind": "repeated_holdout", "n_repeats": 2},
        tuning={"enabled": False},
        task_type="classification",
        estimator="random_forest",
    )
    assert result["n_fits"] == 4
    assert len(result["split_results"]) == len(result["split_runs"]) == 2
    assert len({s["model_path"] for s in result["split_results"]}) == 2
    for run in result["split_results"]:
        validation = pd.read_csv(run["validation_predictions_path"])
        assert "positive_probability" in validation
        assert run["metrics"]["validation"]["balanced_accuracy"] >= 0
        assert run["selection_validation"]["metrics"]["all"]["n"] == len(validation)
    assert result["validation_assessment"]["aggregated_split_metrics"]["random"]


@pytest.mark.parametrize(
    "validation", [{"kind": "holdout", "split_sizes": [0.75, 0.25]}, {"kind": "full_train"}]
)
def test_one_fit_when_no_validation_is_planned(descriptors, tmp_path, validation):
    path, source = descriptors
    result = train(path, tmp_path, validation)
    assert result["n_fits"] == 1
    assert "selection_validation" not in result
    assert "validation" not in result["metrics"]
    if validation["kind"] == "full_train":
        assert result["evaluation_required"]
        assert result["metrics_status"] == "not_evaluated"
        assert result["effective_train_count"] == len(source)
    else:
        assert result["metrics"]["test"]["n"] == 20
        assert result["effective_train_count"] == 60


def test_scaffold_holdout_keeps_each_ring_family_in_one_partition(descriptors, tmp_path):
    path, source = descriptors
    scaffolds = [
        "c1ccccc1",
        "c1ccncc1",
        "C1CCCC1",
        "C1CCC1",
        "C1CCCCC1",
        "c1ccoc1",
        "c1ccsc1",
        "C1CC1",
    ]
    source["molecule"] = np.resize(scaffolds, len(source))
    source.to_csv(path, index=False)
    request = QsariaTrainingRequest.model_validate(
        {
            "backend": {"name": "sklearn", "estimator": "ridge"},
            "task_type": "regression",
            "smiles_column": "molecule",
            "target_columns": ["y"],
            "representation": {"kind": "precomputed", "feature_columns": ["x"]},
            "validation": {"kind": "holdout", "split_family": "scaffold", "seed": 12},
            "tuning": {"enabled": False},
        }
    )
    result = run_sklearn_training(
        train_csv=str(path), request=request, output_dir=str(tmp_path), feature_columns=["x"]
    )
    split = result["selection_split_payload"][0]
    train, val, test = (
        set(source.iloc[split[role]]["molecule"]) for role in ("train", "val", "test")
    )
    assert train and val and test
    assert train.isdisjoint(val) and val.isdisjoint(test) and train.isdisjoint(test)
    assert result["split_type"] == "scaffold_balanced"
    assert result["selection_validation"]["diagnostics"]["validation_count"] == len(split["val"])
    assert result["effective_train_count"] == len(split["train"]) + len(split["val"])
    assert result["test_count"] == result["metrics"]["test"]["n"] == len(split["test"])
