"""Integration of the new generators with training, caching, budgets and inference."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from cs_copilot.tools.prediction import advanced_features
from cs_copilot.tools.prediction.backend import PredictionModelRecord
from cs_copilot.tools.prediction.qsar_contracts import QsariaTrainingRequest
from cs_copilot.tools.prediction.qsar_training_toolkit import QSARTrainingToolkit
from cs_copilot.tools.prediction.sklearn_backend import SklearnBackend
from cs_copilot.tools.prediction.validation_budget import training_budget


@pytest.mark.parametrize("name", ["mordred_2d", "chemeleon_frozen"])
def test_recipe_survives_full_training_and_smiles_inference(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    column = "mordred_MW" if name == "mordred_2d" else "chemeleon_0000"
    recipe = {"name": name, "feature_count": 1, "versions": {"example": "1.0"}}
    calls = []

    def generate(rep, smiles):
        assert rep == name
        calls.append(smiles)
        frame = pd.DataFrame({column: [float(len(s)) for s in smiles]})
        frame.attrs["diagnostics"] = {"n_rows": len(frame)}
        return frame

    monkeypatch.setattr(advanced_features, "feature_recipe", lambda _: dict(recipe))
    monkeypatch.setattr(advanced_features, "generate_features", generate)
    source = tmp_path / "train.csv"
    smiles = ["OCC", "C", "CCCC", "CCO"] * 3
    pd.DataFrame({"structure": smiles, "value": [1.4, 0.7, 2.3, 1.4] * 3, "leak": 1}).to_csv(
        source, index=False
    )
    toolkit = QSARTrainingToolkit()
    request = {
        "backend": {"name": "sklearn", "estimator": "ridge"},
        "target_columns": ["value"],
        "task_type": "regression",
        "smiles_column": "structure",
        "representation": {"kind": "generated", "name": name},
        "validation": {"kind": "full_train"},
        "tuning": {"enabled": False},
    }

    def train(folder):
        return toolkit.train_qsar_model(
            str(source), request, str(tmp_path / folder), feature_cache_dir=str(tmp_path / "shared")
        )

    first = train("first")
    second = train("second")
    assert calls == [["CCO", "C", "CCCC", "CCO"] * 3]
    assert first["generator_recipe"] == recipe
    assert second["feature_preparation"]["cache_hits"] == 2
    assert second["feature_preparation"]["diagnostics"]["n_rows"] == len(smiles)
    fitted = json.loads(Path(first["summary_path"]).read_text())
    assert fitted["feature_columns"] == [column]
    profile = fitted["recommended_registry_payload"]["inference_profile"]
    assert profile["generator_recipe"] == recipe
    assert (
        fitted["reporting_handoff"]["report_facts"]["training_protocol"]["generator_recipe"]
        == recipe
    )
    record = PredictionModelRecord.from_dict(
        {
            **fitted["recommended_registry_payload"],
            "task": {
                "task_type": "regression",
                "target_columns": ["value"],
                "smiles_columns": ["structure"],
            },
        }
    )
    query = tmp_path / "query.csv"
    pd.DataFrame({"structure": ["C", "OCC", "C"]}).to_csv(query, index=False)
    path = tmp_path / "pred.csv"
    SklearnBackend().predict_from_csv(str(query), record, str(path))
    values = pd.read_csv(path)["prediction"]
    assert np.isfinite(values).all() and values[0] == values[2] < values[1]

    table = Path(fitted["candidate_train_csv"])
    table.write_text("bad,cache\n")
    repaired = train("repaired")
    assert repaired["feature_preparation"]["feature_cache_status"] == "generated"
    assert len(pd.read_csv(table)) == len(smiles)
    recipe["versions"] = {"example": "2.0"}
    changed = train("changed")
    assert changed["feature_preparation"]["cache_hits"] == 0
    assert changed["feature_preparation"]["prepared_train_csv"] != str(table)

    request["validation"] = {
        "kind": "nested_cv",
        "n_outer_folds": 2,
        "n_inner_folds": 2,
        "split_family": "random",
        "seed": 7,
    }
    nested = train("nested")
    manifest = json.loads(Path(nested["nested_cv"]["fold_manifest_path"]).read_text())
    assert manifest["generator_recipe"] == nested["generator_recipe"] == recipe
    assert manifest["package_versions"]["example"] == "2.0"
    recipe["schema_sha256"] = "wrong_order"
    with pytest.raises(ValueError, match="ordered recipe"):
        train("mismatched")


@pytest.mark.parametrize("foundation", [None, "CheMeleon"])
def test_nested_graph_cost_accounts_for_explicit_head_and_fixed_epochs(foundation):
    request = {
        "task_type": "regression",
        "target_columns": ["logS"],
        "backend": {"name": "chemprop", "foundation_model": foundation, "epochs": 6},
        "representation": {"kind": "molecular_graph"},
        "validation": {"kind": "nested_cv", "n_outer_folds": 2, "n_inner_folds": 2},
        "tuning": {"n_trials": 3, "engine": "optuna_tpe"},
    }
    budget = training_budget(QsariaTrainingRequest.model_validate(request))
    assert budget["estimated_fits"] == 14
    assert budget["epochs_per_fit"] == 6
    request["backend"].update(ffn_hidden_dim=64, ffn_num_layers=1)
    assert training_budget(QsariaTrainingRequest.model_validate(request))["estimated_fits"] == 6
    request["backend"]["patience"] = 1
    with pytest.raises(ValidationError, match="fixed epochs"):
        QsariaTrainingRequest.model_validate(request)
