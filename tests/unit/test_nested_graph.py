"""Fold isolation, tuning and native Chemprop graph fits for nested CV."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cs_copilot.tools.prediction import advanced_features, nested_cv
from cs_copilot.tools.prediction.prediction_rows import ROW_ID
from cs_copilot.tools.prediction.qsar_contracts import QsariaTrainingRequest


def _request(task="regression", *, tuning=None, **backend):
    return QsariaTrainingRequest.model_validate(
        {
            "task_type": task,
            "target_columns": ["y"],
            "backend": {
                "name": "chemprop",
                "epochs": 1,
                "warmup_epochs": 0,
                "batch_size": 8,
                "accelerator": "cpu",
                **backend,
            },
            "representation": {"kind": "molecular_graph"},
            "tuning": tuning or {"enabled": False},
            "validation": {
                "kind": "nested_cv",
                "split_family": "random",
                "n_outer_folds": 2,
                "n_inner_folds": 2,
                "seed": 3,
            },
        }
    )


def _run(path, target, request):
    n = len(target)
    source = path / "train.csv"
    table = pd.DataFrame(
        {
            ROW_ID: range(n),
            "smiles": ["C", "CC", "CCC", "CCN", "CCO", "CCF"] * (n // 6),
            "y": target,
        }
    )
    table.iloc[::-1].to_csv(source, index=False)
    return nested_cv.run_nested_cv(
        train_csv=str(source), request=request, output_dir=str(path), feature_columns=[]
    )["nested_cv"]


def test_graph_head_search_passes_only_fitting_labels_and_refits_once(tmp_path, monkeypatch):
    fits = []

    def predict(*, train_smiles, train_target, predict_smiles, task_type, params, seed):
        assert len(train_smiles) == len(train_target)
        assert params["foundation_model"] == "CheMeleon"
        assert 8 <= params["ffn_hidden_dim"] <= 16 and params["ffn_num_layers"] == 1
        assert seed == 3 and task_type == "regression"
        fits.append(train_target.tolist())
        return pd.DataFrame({"y_pred": [train_target.mean()] * len(predict_smiles)}), None

    monkeypatch.setattr(nested_cv, "graph_predictions", predict)
    monkeypatch.setattr(nested_cv, "version", lambda name: "test")
    request = _request(
        foundation_model="CheMeleon",
        ffn_num_layers=1,
        tuning={
            "n_trials": 2,
            "parameters": ["ffn_hidden_dim"],
            "search_space": {"backend": "chemprop", "ffn_hidden_dim": {"low": 8, "high": 16}},
        },
    )
    details = _run(tmp_path, range(36), request)
    assert details["foundation_checkpoint_sha256"] == advanced_features.CHEMELEON_SHA256
    assert details["n_fits"] == len(fits) == 10
    manifest = json.loads(Path(details["fold_manifest_path"]).read_text())
    assert manifest["tuning_engine"] == "optuna_tpe"
    assert manifest["feature_columns"] == []
    assert manifest["early_stopping"] is False
    assert manifest["epochs_per_fit"] == 1
    expected = []
    for outer in manifest["folds"]:
        for _ in range(2):
            expected.extend(inner["train"] for inner in outer["inner_folds"])
        expected.append(outer["train"])
    assert fits == expected


@pytest.mark.parametrize(
    "fields",
    [
        {"patience": 4},
        {"num_replicates": 2},
        {"ensemble_size": 2},
        {"devices": 2},
        {"tuning": {"parameters": ["depth"]}},
        {"tuning": {"engine": "chemprop_hpopt_hyperopt"}},
    ],
)
def test_unsupported_nested_chemprop_options_fail_before_fitting(fields):
    with pytest.raises(ValueError):
        _request(**fields)


@pytest.mark.parametrize("task", ["classification", "multiclass_classification"])
def test_graph_classifier_emits_probabilities_for_every_held_out_row(tmp_path, task):
    pytest.importorskip("chemprop")
    labels = ["a", "b"] if task == "classification" else ["a", "b", "c"]
    target = labels * (36 // len(labels))
    result = _run(tmp_path, target, _request(task, message_hidden_dim=16, ffn_hidden_dim=8))
    predictions = pd.read_csv(result["outer_oof_predictions_path"])
    assert predictions.source_row_index.tolist() == list(range(36))
    assert predictions.y_true.tolist() == target
    assert result["n_fits"] == 6
    assert set(predictions.y_pred) <= set(labels)
    probabilities = predictions[[f"probability_{label}" for label in labels]]
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    if len(labels) == 2:
        np.testing.assert_allclose(predictions.positive_probability, predictions.probability_b)


def test_fresh_trainable_encoder_and_train_only_target_scaling(tmp_path, monkeypatch):
    chemprop = pytest.importorskip("chemprop")
    torch = pytest.importorskip("torch")
    initial = chemprop.nn.BondMessagePassing(d_h=16).state_dict()
    encoders, fit_targets = [], []

    def fresh_encoder():
        encoder = chemprop.nn.BondMessagePassing(d_h=16)
        encoder.load_state_dict(initial)
        encoders.append(encoder)
        return encoder

    normalize = chemprop.data.MoleculeDataset.normalize_targets

    def track_training_set(dataset):
        fit_targets.append(dataset.Y.ravel().tolist())
        return normalize(dataset)

    monkeypatch.setattr(advanced_features, "load_chemeleon_encoder", fresh_encoder)
    monkeypatch.setattr(chemprop.data.MoleculeDataset, "normalize_targets", track_training_set)
    result = _run(tmp_path, range(36), _request(foundation_model="CheMeleon", ffn_hidden_dim=8))
    assert result["n_fits"] == len(encoders) == 6
    assert len(set(map(id, encoders))) == 6
    for encoder in encoders:
        assert any(
            not torch.equal(tensor, initial[k]) for k, tensor in encoder.state_dict().items()
        )
    manifest = json.loads(Path(result["fold_manifest_path"]).read_text())
    expected = []
    for outer in manifest["folds"]:
        expected.extend(inner["train"] for inner in outer["inner_folds"])
        expected.append(outer["train"])
    assert fit_targets == expected
    assert np.isfinite(result["outer_oof_metrics"]["rmse"])
