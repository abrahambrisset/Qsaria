"""Saved feature generators must behave identically across prediction and domain checks."""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

from cs_copilot.tools.prediction import advanced_features, model_registry_toolkit
from cs_copilot.tools.prediction.applicability_domain import (
    AD_INVALID_FEATURES,
    fit_modern_applicability_domain,
    prepare_advanced_features,
    score_modern_applicability_domain,
)
from cs_copilot.tools.prediction.backend import (
    InvalidPredictionInputError,
    PredictionExecutionError,
    PredictionModelRecord,
    PredictionTaskSpec,
)
from cs_copilot.tools.prediction.ensemble_backend import EnsembleBackend
from cs_copilot.tools.prediction.lightgbm_backend import LightGBMBackend
from cs_copilot.tools.prediction.model_registry_toolkit import (
    _hydrate_inference_profile_from_summary,
)
from cs_copilot.tools.prediction.prediction_rows import ROW_ID
from cs_copilot.tools.prediction.qsar_contracts import SklearnRunRequest
from cs_copilot.tools.prediction.sklearn_backend import SklearnBackend
from cs_copilot.tools.prediction.tabicl_backend import TabICLBackend

TASK = PredictionTaskSpec("regression", target_columns=["y"])
FEATURES = {"mordred_2d": "mordred_A", "chemeleon_frozen": "chemeleon_0000"}


@pytest.fixture
def generated(monkeypatch):
    calls = []

    def generate(name, smiles):
        calls.append((name, smiles))
        return pd.DataFrame({FEATURES[name]: [len(s) for s in smiles]})

    monkeypatch.setattr(advanced_features, "feature_recipe", lambda name: {"name": name})
    monkeypatch.setattr(advanced_features, "generate_features", generate)
    return calls


def _record(tmp_path, backend, name):
    column = FEATURES[name]
    profile = _hydrate_inference_profile_from_summary(
        current_profile={},
        override_profile=None,
        summary_payload={
            "representation_name": name,
            "feature_columns": [column],
            "feature_preparation": {"generator_recipe": {"name": name}},
        },
    )
    model = make_pipeline(LinearRegression()).fit(pd.DataFrame({column: [1, 2]}), [1, 2])
    artifact = {
        "model": model,
        "backend_name": backend,
        "estimator": "ridge",
        "feature_columns": [column],
        "target_columns": ["y"],
        "task_type": "regression",
    }
    path = tmp_path / f"{backend}.pkl"
    path.write_bytes(pickle.dumps(model if backend == "tabicl" else artifact))
    return PredictionModelRecord(backend, backend, str(path), TASK, inference_profile=profile)


@pytest.mark.parametrize("name", FEATURES)
@pytest.mark.parametrize("backend", [SklearnBackend, LightGBMBackend, TabICLBackend])
def test_regeneration_and_precomputed_bypass(tmp_path, generated, backend, name):
    adapter = backend()
    record = _record(tmp_path, adapter.backend_name, name)
    source, output = tmp_path / "input.csv", tmp_path / "out.csv"
    pd.DataFrame({"SMILES": ["OCC", "C", "OCC"], ROW_ID: [6, 2, 3]}).to_csv(source, index=False)
    adapter.predict_from_csv(str(source), record, str(output))
    predictions = pd.read_csv(output)
    assert predictions[ROW_ID].tolist() == [6, 2, 3]
    assert predictions["prediction"].tolist() == pytest.approx([3, 1, 3])
    assert generated == [(name, ["CCO", "C", "CCO"])]

    record.inference_profile["generator_recipe"] = {"name": "older_model"}
    with pytest.raises(InvalidPredictionInputError, match="generator recipe"):
        adapter.predict_from_csv(str(source), record, str(output))
    table = pd.DataFrame({FEATURES[name]: [8, 6], ROW_ID: [20, 10]})
    assert adapter.accepts_precomputed_input(record, table)
    table.to_csv(source, index=False)
    adapter.predict_from_csv(str(source), record, str(output))
    assert pd.read_csv(output)["prediction"].tolist() == pytest.approx([8, 6])
    assert len(generated) == 1


def test_mixed_ensemble_shares_one_generation_per_recipe_and_checks_every_member(
    tmp_path, generated
):
    components = [
        _record(tmp_path, "sklearn", "mordred_2d").as_dict(),
        _record(tmp_path, "lightgbm", "mordred_2d").as_dict(),
        _record(tmp_path, "tabicl", "chemeleon_frozen").as_dict(),
    ]
    manifest = {
        "schema_version": 1,
        "ensemble_kind": "catalog_consensus_regression",
        "aggregation_strategy": "mean",
        "components": components,
    }
    path = tmp_path / "ensemble.json"
    path.write_text(json.dumps(manifest))
    record = PredictionModelRecord("mixed", "ensemble", str(path), TASK)
    backend = EnsembleBackend(
        backends={
            "sklearn": SklearnBackend(),
            "lightgbm": LightGBMBackend(),
            "tabicl": TabICLBackend(),
        }
    )
    source, output = tmp_path / "input.csv", tmp_path / "out.csv"
    pd.DataFrame({"smiles": ["CC", "C"], ROW_ID: [5, 1]}).to_csv(source, index=False)
    backend.predict_from_csv(str(source), record, str(output))
    assert [name for name, _ in generated] == ["mordred_2d", "chemeleon_frozen"]
    assert pd.read_csv(output)[ROW_ID].tolist() == [5, 1]
    assert pd.read_csv(output)["prediction"].tolist() == pytest.approx([2, 1])
    components[1]["inference_profile"]["generator_recipe"] = {"version": "wrong"}
    path.write_text(json.dumps(manifest))
    with pytest.raises(PredictionExecutionError, match="generator recipe"):
        backend.predict_from_csv(str(source), record, str(output))


def test_real_mordred_schema_and_invalid_smiles():
    pytest.importorskip("mordred")
    name = "mordred_2d"
    recipe = advanced_features.feature_recipe(name)
    record = PredictionModelRecord(
        "m",
        "sklearn",
        "unused.pkl",
        TASK,
        training_data_summary={
            "representation_name": name,
            "feature_preparation": {"generator_recipe": recipe},
        },
    )
    source = pd.DataFrame({"smiles": ["CCO", "C"], ROW_ID: [42, 23]})
    prepared = prepare_advanced_features(source, record, ["mordred_MW"])
    assert prepared[ROW_ID].tolist() == [42, 23]
    assert prepared.shape[1] == recipe["feature_count"] + 2
    assert prepared["mordred_MW"].tolist() == pytest.approx([46.04, 16.03], abs=0.01)
    source.loc[1, "smiles"] = "broken"
    with pytest.raises(InvalidPredictionInputError, match="Invalid SMILES"):
        prepare_advanced_features(source, record, ["mordred_MW"])


def test_compact_profile_and_persisted_registry_retain_recipe(tmp_path, monkeypatch, generated):
    monkeypatch.setattr(model_registry_toolkit, "DEFAULT_INTERNAL_MODEL_ROOT", tmp_path / "catalog")
    record = _record(tmp_path, "sklearn", "mordred_2d")
    profile = record.inference_profile
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"feature_columns": profile.pop("feature_columns")}))
    profile["feature_columns_source"] = str(summary)
    record.inference_profile = _hydrate_inference_profile_from_summary(
        current_profile=profile,
        override_profile=None,
        summary_payload={},
    )
    registry = model_registry_toolkit.ModelRegistryToolkit(
        backends={"sklearn": SklearnBackend()},
        register_tools=False,
    )
    result = registry._materialize_internal_model(record=record)
    saved = json.loads(Path(result["metadata_path"]).read_text())
    assert (
        saved["generator_recipe"]
        == saved["inference_profile"]["generator_recipe"]
        == {"name": "mordred_2d"}
    )
    assert saved["inference_profile"]["feature_columns"] == ["mordred_A"]
    record.metadata_path = result["metadata_path"]
    record.inference_profile.pop("generator_recipe")
    source = pd.DataFrame({"smiles": ["CC"]})
    prepared = prepare_advanced_features(source, record, ["mordred_A"])
    assert prepared["mordred_A"].tolist() == [2]
    record.inference_profile["generator_recipe"] = saved["generator_recipe"]
    saved["generator_recipe"] = {"name": "older_version"}
    Path(record.metadata_path).write_text(json.dumps(saved))
    with pytest.raises(InvalidPredictionInputError, match="generator recipe"):
        prepare_advanced_features(source, record, ["mordred_A"])
    assert len(generated) == 1


@pytest.mark.filterwarnings("error:Skipping features without any observed values:UserWarning")
def test_mordred_drops_empty_training_features_before_imputation(tmp_path):
    table = pd.DataFrame(
        {
            "mordred_A": [2, 3, 5, 6, 3, 3],
            "mordred_empty": [np.nan] * 4 + [1e4, -1e4],
            "y": [1, 2, 4, 8, 2, 3],
        }
    )
    path = tmp_path / "train.csv"
    table.to_csv(path, index=False)
    result = SklearnBackend().train_model(
        SklearnRunRequest(
            train_csv=str(path),
            output_dir=str(tmp_path / "run"),
            estimator="ridge",
            task_type="regression",
            target_columns=["y"],
            feature_columns=list(table.columns[:2]),
            clip_to_training_range=True,
            split_payload=[{"train": [0, 1, 2, 3], "val": [], "test": [4, 5]}],
        )
    )
    assert result["n_features_missing_in_training"] == 1
    assert result["feature_columns"] == ["mordred_A", "mordred_empty"]
    assert result["feature_clipping"]["test"]["n_values_clipped"] == 0
    assert pd.read_csv(result["test_predictions_path"])["prediction"].nunique() == 1


def test_mordred_ad_reuses_training_medians_and_separates_frozen_embeddings(tmp_path):
    frame = pd.DataFrame(
        {
            "mordred_A": [1.0, np.nan, 3.0, 7.0, 100.0],
            "mordred_B": [2.0, 5.0, np.nan, 7.0, 100.0],
            "mordred_empty": [np.nan, np.nan, np.nan, np.nan, 1.0],
            "chemeleon_0000": [1.0, 2.0, 3.0, 5.0, 6.0],
        }
    )
    manifest = fit_modern_applicability_domain(
        feature_frame=frame.iloc[:4],
        all_feature_frame=frame,
        train_indices=[0, 1, 2, 3],
        feature_columns=list(frame),
        output_dir=tmp_path,
        model_id="model",
        feature_space="tabular",
    )
    assert manifest["mordred_training_medians"] == {"mordred_A": 3.0, "mordred_B": 5.0}
    assert "mordred_empty" not in manifest["feature_names"]
    assert set(manifest["methods"]) == {"bounding_box", "isolation_forest", "similarity_matrix"}
    assert set(manifest["methods"]["similarity_matrix"]["subspaces"]) == set(FEATURES)
    test = pd.DataFrame(
        {
            "mordred_A": [np.nan, 3.0, np.nan],
            "mordred_B": [2.0, 2.0, np.nan],
            "chemeleon_0000": [2.0, 2.0, 2.0],
        }
    )
    scored = score_modern_applicability_domain(
        feature_frame=test,
        applicability_domain={"manifest_path": manifest["manifest_path"]},
    )["scores"]
    assert scored.loc[0, "ad_status"] != AD_INVALID_FEATURES
    assert scored.loc[2, "ad_status"] == AD_INVALID_FEATURES
    assert scored.iloc[0].equals(scored.iloc[1])
