"""Run real CPU LightGBM fits and audit every hierarchical split and output row."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cs_copilot.tools.prediction.lightgbm_backend import LightGBMBackend
from cs_copilot.tools.prediction.nested_cv import run_nested_lightgbm_cv
from cs_copilot.tools.prediction.prediction_rows import ROW_ID
from cs_copilot.tools.prediction.qsar_contracts import QsariaTrainingRequest


def _request(task, target, *, tuned=False, generated=False):
    return QsariaTrainingRequest.model_validate(
        {
            "task_type": task,
            "target_columns": [target],
            "backend": {
                "name": "lightgbm",
                "device": "cpu",
                "n_estimators": 8,
                "num_leaves": 5,
                "min_child_samples": 2,
            },
            "validation": {
                "kind": "nested_cv",
                "split_family": "random",
                "n_outer_folds": 3,
                "n_inner_folds": 2,
                "seed": 42,
            },
            "representation": (
                {"kind": "generated", "name": "rdkit_all"}
                if generated
                else {"kind": "precomputed", "feature_columns": ["x"]}
            ),
            "tuning": (
                {
                    "enabled": True,
                    "n_trials": 2,
                    "parameters": ["learning_rate"],
                    "seed": 15,
                    "search_space": {
                        "backend": "lightgbm",
                        "learning_rate": {"type": "float", "low": 0.05, "high": 0.5},
                    },
                }
                if tuned
                else {"enabled": False}
            ),
            **({"absolute_error_tolerance": 0.5} if task == "regression" else {}),
        }
    )


def _run(data, path, request):
    path.mkdir(exist_ok=True)
    source = path / "source.csv"
    data.to_csv(source, index=False)
    result = run_nested_lightgbm_cv(
        train_csv=str(source), request=request, output_dir=str(path), feature_columns=["x"]
    )
    facts = result["nested_cv"]
    return (
        facts,
        pd.read_csv(facts["outer_oof_predictions_path"]),
        json.loads(Path(facts["fold_manifest_path"]).read_text()),
    )


def test_every_native_fit_and_predict_read_only_their_assigned_rows(tmp_path, monkeypatch):
    pytest.importorskip("lightgbm")
    native_train = LightGBMBackend.train_model
    native_predict = LightGBMBackend.predict_from_csv
    fitted, predicted = [], []

    def train(self, request):
        data = pd.read_csv(request.train_csv)
        assert request.final_refit and request.early_stopping_rounds == 0
        assert set(data) == {"x", "y"}
        fitted.append(sorted(data["x"].tolist()))
        return native_train(self, request)

    def predict(self, input_csv, model_record, preds_path, **kwargs):
        data = pd.read_csv(input_csv)
        assert set(data) == {"x", ROW_ID}
        predicted.append(data[ROW_ID].tolist())
        return native_predict(self, input_csv, model_record, preds_path, **kwargs)

    monkeypatch.setattr(LightGBMBackend, "train_model", train)
    monkeypatch.setattr(LightGBMBackend, "predict_from_csv", predict)
    x = np.arange(72)
    data = pd.DataFrame({"x": x, "y": np.sin(x / 12.0) + x / 120.0, "smiles": "CC"})
    request = _request("regression", "y", tuned=True)
    facts, oof, manifest = _run(data, tmp_path, request)
    assert facts["n_rows"] == 72 and facts["n_fits"] == len(fitted) == 15
    assert facts["search_trials_per_outer"] == [2, 2, 2]
    assert oof["source_row_index"].tolist() == x.tolist()
    np.testing.assert_allclose(oof["y_true"], data["y"])
    err = oof["y_pred"] - data["y"]
    scores = facts["outer_oof_metrics"]
    assert scores["rmse"] == pytest.approx(np.sqrt(np.mean(err**2)))
    assert scores["within_tolerance"] == pytest.approx((abs(err) <= 0.5).mean())
    expected_train, expected_predict = [], []
    for outer in manifest["folds"]:
        assert set(outer["train"]).isdisjoint(outer["test"])
        assert set(oof.loc[oof["outer_fold"] == outer["outer_fold"], "source_row_index"]) == set(
            outer["test"]
        )
        for trial in outer["trials"]:
            assert trial["state"] == "complete"
            assert trial["objective"] == pytest.approx(
                np.mean([item["score"] for item in trial["diagnostics"]["inner_fold_scores"]])
            )
            for fold in outer["inner_folds"]:
                assert set(fold["train"]).isdisjoint(fold["val"])
                assert set(fold["train"]) | set(fold["val"]) == set(outer["train"])
                expected_train.append(fold["train"])
                expected_predict.append(fold["val"])
        assert outer["inner_selection_score"] == min(t["objective"] for t in outer["trials"])
        expected_train.append(outer["train"])
        expected_predict.append(outer["test"])
    assert fitted == expected_train
    assert predicted == expected_predict
    # Retry retains the previous completed run and independently reproduces the OOF results.
    other, rerun, repeated = _run(data, tmp_path, request)
    assert other["fold_manifest_path"] != facts["fold_manifest_path"]
    pd.testing.assert_frame_equal(oof, rerun)
    assert [f["selected_parameters"] for f in manifest["folds"]] == [
        f["selected_parameters"] for f in repeated["folds"]
    ]
    # Break the relationship to the endpoint only on the first outer test fold.
    first = manifest["folds"][0]
    changed = data.copy()
    changed.loc[first["test"], "y"] += 1000
    _, changed_oof, altered = _run(changed, tmp_path, request)
    assert first["inner_selection_score"] == altered["folds"][0]["inner_selection_score"]
    assert first["selected_parameters"] == altered["folds"][0]["selected_parameters"]
    pd.testing.assert_series_equal(
        oof.loc[first["test"], "y_pred"], changed_oof.loc[first["test"], "y_pred"]
    )


@pytest.mark.parametrize(
    ("task", "labels", "probability_metric"),
    [
        ("classification", ["inactive", "active"], "brier_score"),
        ("multiclass_classification", ["low", "mid", "high"], "log_loss"),
    ],
)
def test_classification_oof_keeps_labels_and_probabilities_on_prepared_source_ids(
    tmp_path, task, labels, probability_metric
):
    pytest.importorskip("lightgbm")
    n = 72
    data = pd.DataFrame(
        {ROW_ID: range(n), "x": np.arange(n) % 6, "y": np.resize(labels, n), "smiles": "C"}
    )
    facts, oof, _ = _run(
        data.sample(frac=1, random_state=9), tmp_path, _request(task, "y", generated=True)
    )
    assert facts["n_fits"] == 9 and facts["search_trials_per_outer"] == [1] * 3
    assert oof["y_true"].tolist() == data["y"].tolist()
    assert set(oof["y_pred"]).issubset(labels)
    metrics = facts["outer_oof_metrics"]
    assert metrics["n"] == n and probability_metric in metrics
    assert "rmse" not in metrics
    if len(labels) == 2:
        assert metrics["brier_score"] == pytest.approx(
            np.mean((oof["positive_probability"] - (oof["y_true"] == "active")) ** 2)
        )
    else:
        expected = -np.log(
            [oof.loc[i, f"probability_{label}"] for i, label in enumerate(oof["y_true"])]
        ).mean()
        assert metrics["log_loss"] == pytest.approx(expected)


def test_nested_incomplete_score_cannot_select_configuration_or_publish(tmp_path):
    pytest.importorskip("lightgbm")
    raw = _request("regression", "y", tuned=True).model_dump(exclude_unset=True)
    raw["tuning"]["objective"] = {"metric": "r2", "direction": "maximize", "subset": "all"}
    request = QsariaTrainingRequest.model_validate(raw)
    data = pd.DataFrame({"x": range(72), "y": 1.0, "smiles": "C"})
    with pytest.raises(ValueError, match="no defined r2"):
        _run(data, tmp_path, request)
    assert not (tmp_path / "nested_cv").exists()


def test_empty_training_category_mapping_stays_empty_for_unseen_values():
    backend = LightGBMBackend()
    _, learned = backend._encode_categorical_frame(pd.DataFrame({"batch": [None, None]}), ["batch"])
    encoded, reused = backend._encode_categorical_frame(
        pd.DataFrame({"batch": ["x", "y"]}), ["batch"], category_mappings=learned
    )
    assert reused == learned == {"batch": {}}
    assert encoded["batch"].tolist() == [-1, -1]
