"""Registry inference and external evaluation support trained descriptors without structures."""

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from cs_copilot.tools.prediction.backend import PredictionModelRecord, PredictionTaskSpec
from cs_copilot.tools.prediction.catalog import PredictionModelCatalog
from cs_copilot.tools.prediction.model_registry_toolkit import ModelRegistryToolkit
from cs_copilot.tools.prediction.prediction_inference_toolkit import PredictionInferenceToolkit
from cs_copilot.tools.prediction.prediction_rows import ROW_ID
from cs_copilot.tools.prediction.qsar_contracts import SklearnRunRequest
from cs_copilot.tools.prediction.sklearn_backend import SklearnBackend


@pytest.mark.parametrize("clip", [False, True])
def test_descriptor_only_registry_inference_and_external_evaluation(tmp_path, monkeypatch, clip):
    monkeypatch.chdir(tmp_path)
    train = tmp_path / "train.csv"
    pd.DataFrame({"x": range(20), "y": ["insoluble"] * 10 + ["soluble"] * 10}).to_csv(
        train, index=False
    )
    backend = SklearnBackend()
    result = backend.train_model(
        SklearnRunRequest(
            train_csv=str(train),
            output_dir=str(tmp_path / "trained"),
            task_type="classification",
            target_columns=["y"],
            estimator="ridge",
            clip_to_training_range=clip,
            feature_columns=["x"],
            final_refit=True,
        )
    )
    metadata = tmp_path / "trained" / "metadata.json"
    metadata.write_text(json.dumps({"model_id": "solubility", "backend_name": "sklearn"}))
    record = PredictionModelRecord(
        "solubility",
        "sklearn",
        result["model_path"],
        PredictionTaskSpec("classification", target_columns=["y"]),
        metadata_path=str(metadata),
        inference_profile={"class_labels": result["class_labels"]},
    )
    registry = ModelRegistryToolkit(
        backends={"sklearn": backend},
        catalog=PredictionModelCatalog(records=[record], source_path=tmp_path / "catalog.json"),
        register_tools=False,
    )
    service = PredictionInferenceToolkit(
        backends={"sklearn": backend}, registry_toolkit=registry, register_tools=False
    )
    agent = SimpleNamespace(session_state={})
    path = tmp_path / "evaluate.csv"
    external = pd.DataFrame(
        {
            "molecule_id": ["a", "b", "c"],
            "x": [30, -10, -20],
            "y": ["soluble", "insoluble", "insoluble"],
            "prediction_clipped_feature_count": [9, 9, 9],
        }
    )
    external.to_csv(path, index=False)
    output = service.predict_from_csv(
        "solubility", str(path), preds_path=str(tmp_path / "pred.csv"), agent=agent
    )
    frame = pd.read_csv(output["preds_path"])
    assert frame["molecule_id"].tolist() == ["a", "b", "c"]
    assert frame[ROW_ID].tolist() == [0, 1, 2]
    assert frame["prediction"].tolist() == external["y"].tolist()
    assert frame["input__prediction_clipped_feature_count"].tolist() == [9, 9, 9]
    if clip:
        assert frame["prediction_clipped_feature_count"].tolist() == [1, 1, 1]
        assert output["feature_clipping"] == {"n_rows_clipped": 3, "n_values_clipped": 3}
    else:
        assert "prediction_clipped_feature_count" not in frame

    evaluation = service.evaluate_model_on_dataset("solubility", str(path), agent=agent)
    summary = json.loads(Path(evaluation["artifacts"]["evaluation_summary"]).read_text())
    assert summary["smiles_column"] is None
    assert summary["target_metrics"]["y"]["accuracy"] == 1
    assert summary["scored_count_by_target"] == {"y": 3}
    if clip:
        assert summary["feature_clipping"] == output["feature_clipping"]
        assert (
            summary["reporting_handoff"]["report_facts"]["evaluation"]["feature_clipping"]
            == output["feature_clipping"]
        )
    evaluations_dir = metadata.parent / "evaluations"
    previous = set(evaluations_dir.iterdir())
    external.loc[0, "y"] = "untested-label"
    external.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Unknown observed class.*1 row.*trained class vocabulary"):
        service.evaluate_model_on_dataset("solubility", str(path), agent=agent)
    assert set(evaluations_dir.iterdir()) == previous
    external.drop(columns=["x"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="trained descriptor columns"):
        service.predict_from_csv(
            "solubility", str(path), preds_path=str(tmp_path / "missing.csv"), agent=agent
        )
