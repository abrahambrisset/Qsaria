from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from cs_copilot.tools.prediction.backend import PredictionModelRecord, PredictionTaskSpec
from cs_copilot.tools.prediction.prediction_inference_toolkit import PredictionInferenceToolkit


class _Catalog:
    def __init__(self):
        self.refresh_calls = []

    def refresh_from_internal_store(self, *, persist=False):
        self.refresh_calls.append(persist)
        return None


class _Registry:
    def __init__(self, record):
        self.record = record
        self.catalog = _Catalog()

    def resolve_record(self, model_id, agent):
        assert model_id == self.record.model_id
        return self.record


class _Backend:
    backend_name = "mock"

    def predict_from_csv(self, input_csv, model_record, preds_path, *, return_uncertainty=False):
        df = pd.read_csv(input_csv)
        pd.DataFrame({"smiles": df["smiles"], "prediction": [1.0] * len(df)}).to_csv(
            preds_path,
            index=False,
        )
        return {"preds_path": preds_path}


def _record(tmp_path: Path) -> PredictionModelRecord:
    model_root = tmp_path / "model"
    model_root.mkdir()
    model_path = model_root / "best.pt"
    model_path.write_text("mock")
    metadata_path = model_root / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "model_id": "pxr_model",
                "backend_name": "mock",
                "task": {
                    "task_type": "regression",
                    "smiles_columns": ["smiles"],
                    "target_columns": ["pEC50"],
                },
                "artifacts": {"model_path": "best.pt"},
            }
        )
    )
    return PredictionModelRecord(
        model_id="pxr_model",
        backend_name="mock",
        model_path=str(model_path),
        metadata_path=str(metadata_path),
        task=PredictionTaskSpec(
            task_type="regression",
            smiles_columns=["smiles"],
            target_columns=["pEC50"],
        ),
    )


def test_failed_external_evaluation_blocks_implicit_blind_prediction(tmp_path):
    record = _record(tmp_path)
    toolkit = PredictionInferenceToolkit(
        backends={"mock": _Backend()},
        registry_toolkit=_Registry(record),
        register_tools=False,
    )
    agent = SimpleNamespace(session_state={})
    blinded_csv = tmp_path / "blinded.csv"
    pd.DataFrame({"SMILES": ["CCO"]}).to_csv(blinded_csv, index=False)

    try:
        toolkit.evaluate_model_on_dataset(
            model_id="pxr_model",
            test_csv=str(blinded_csv),
            smiles_column="SMILES",
            target_columns=["pEC50"],
            agent=agent,
        )
    except ValueError as exc:
        assert "missing required target columns" in str(exc)
    else:
        raise AssertionError("missing target columns should fail")

    blocked = toolkit.predict_from_csv(
        model_id="pxr_model",
        input_csv=str(blinded_csv),
        smiles_column="SMILES",
        preds_path=str(tmp_path / "blocked.csv"),
        agent=agent,
    )
    assert blocked["status"] == "blocked_failed_external_evaluation"
    assert blocked["prediction_generated"] is False
    assert not (tmp_path / "blocked.csv").exists()
    assert agent.session_state["prediction_models"]["prediction_history"] == []

    fresh_csv = tmp_path / "fresh_blind_prediction.csv"
    pd.DataFrame({"SMILES": ["CCN"]}).to_csv(fresh_csv, index=False)
    result = toolkit.predict_from_csv(
        model_id="pxr_model",
        input_csv=str(fresh_csv),
        smiles_column="SMILES",
        preds_path=str(tmp_path / "allowed.csv"),
        agent=agent,
    )
    assert Path(result["preds_path"]).exists()
    assert toolkit.registry_toolkit.catalog.refresh_calls == []


def test_successful_external_evaluation_refreshes_catalog_without_persisting(
    tmp_path,
    monkeypatch,
):
    record = _record(tmp_path)
    toolkit = PredictionInferenceToolkit(
        backends={"mock": _Backend()},
        registry_toolkit=_Registry(record),
        register_tools=False,
    )
    agent = SimpleNamespace(session_state={})
    labelled_csv = tmp_path / "labelled.csv"
    pd.DataFrame({"SMILES": ["CCO"], "pEC50": [6.0]}).to_csv(labelled_csv, index=False)
    expected = {"model_id": "pxr_model", "status": "completed"}
    monkeypatch.setattr(
        "cs_copilot.tools.prediction.prediction_inference_toolkit.evaluate_model_on_external_dataset",
        lambda **_: expected,
    )

    result = toolkit.evaluate_model_on_dataset(
        model_id="pxr_model",
        test_csv=str(labelled_csv),
        smiles_column="SMILES",
        target_columns=["pEC50"],
        agent=agent,
    )

    assert result == expected
    assert toolkit.registry_toolkit.catalog.refresh_calls == [False]


def test_inference_rejects_ambiguous_rows_and_preserves_stale_outputs(tmp_path):
    import pytest

    class ReorderingBackend:
        duplicate = False

        def predict_from_csv(
            self, input_csv, model_record, preds_path, *, return_uncertainty=False
        ):
            df = pd.read_csv(input_csv)
            assert "prediction" not in df
            frame = df[["__qsar_row_id"]].assign(prediction=[3.0, 8.0])
            if self.duplicate:
                frame["__qsar_row_id"] = [0, 0]
            frame.iloc[::-1].to_csv(preds_path, index=False)
            return {}

    record = _record(tmp_path)
    backend = ReorderingBackend()
    toolkit = PredictionInferenceToolkit(
        backends={"mock": backend}, registry_toolkit=_Registry(record), register_tools=False
    )
    src = tmp_path / "rescore.csv"
    pd.DataFrame(
        {"smiles": ["CCO", "CCO"], "prediction": [0.0, 0.0], "id": ["same", "same"]}
    ).to_csv(src, index=False)
    kwargs = {
        "model_id": record.model_id,
        "input_csv": str(src),
        "preds_path": str(tmp_path / "preds.csv"),
        "materialized_input_path": str(tmp_path / "prepared.csv"),
        "agent": SimpleNamespace(session_state={}),
    }
    result = toolkit.predict_from_csv(**kwargs)
    out = pd.read_csv(result["preds_path"])
    assert out["prediction"].tolist() == [3.0, 8.0]
    assert out["input__prediction"].tolist() == [0.0, 0.0]
    assert result["predicted_count"] == 2
    backend.duplicate = True
    with pytest.raises(ValueError, match="duplicated"):
        toolkit.predict_from_csv(**kwargs)
