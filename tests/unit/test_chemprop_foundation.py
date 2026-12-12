"""CheMeleon fine-tuning through typed requests and Chemprop's native CLI."""

import json
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from cs_copilot.tools.prediction import advanced_features
from cs_copilot.tools.prediction.backend import (
    InvalidPredictionInputError,
    PredictionModelRecord,
    PredictionTaskSpec,
)
from cs_copilot.tools.prediction.chemprop_adapter import materialize_chemprop_inputs
from cs_copilot.tools.prediction.chemprop_backend import ChempropBackend
from cs_copilot.tools.prediction.qsar_contracts import (
    CHEMELEON_HEAD_PARAMETERS,
    ChempropRunRequest,
    ChempropTrainingRequest,
    QsariaTrainingRequest,
)


def _request(**changes):
    return {
        "backend": {"name": "chemprop", "foundation_model": "CheMeleon"},
        "representation": {"kind": "molecular_graph"},
        "task_type": "regression",
        "target_columns": ["logS"],
        **changes,
    }


@pytest.mark.parametrize("schema", [ChempropTrainingRequest, QsariaTrainingRequest])
def test_foundation_uses_only_head_search_dimensions(schema):
    request = schema.model_validate(_request())
    assert request.tuning.parameters == list(CHEMELEON_HEAD_PARAMETERS)
    assert schema.model_validate(request.model_dump()).tuning == request.tuning
    with pytest.raises(ValueError, match="encoder"):
        schema.model_validate(
            _request(backend={"name": "chemprop", "foundation_model": "CheMeleon", "depth": 4})
        )
    with pytest.raises(ValueError, match="tuning parameters"):
        schema.model_validate(_request(tuning={"parameters": ["depth"]}))
    with pytest.raises(ValueError, match="search-space"):
        schema.model_validate(
            _request(
                tuning={
                    "search_space": {
                        "backend": "chemprop",
                        "dropout": {"type": "float", "low": 0.1, "high": 0.2},
                    }
                }
            )
        )
    scratch = schema.model_validate(_request(backend={"name": "chemprop", "depth": 4}))
    assert scratch.backend.foundation_model is None
    assert scratch.tuning.parameters is None


@pytest.mark.parametrize("command", ["train", "hpopt"])
def test_named_foundation_staged_and_identified_in_native_execution(tmp_path, monkeypatch, command):
    csv = tmp_path / "data.csv"
    csv.write_text("smiles,logS\nCCO,1\n")
    events = []
    monkeypatch.setattr(
        advanced_features, "ensure_chemeleon_weights", lambda: events.append("verified")
    )
    backend = ChempropBackend()

    def run(argv, **_kwargs):
        events.append("launched")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(backend, "_run_cli", run)
    request = ChempropRunRequest(
        train_csv=str(csv),
        output_dir=str(tmp_path / command),
        target_columns=["logS"],
        task_type="regression",
        foundation_model="CheMeleon",
    )
    execute = backend.train_model if command == "train" else backend.hpopt_model
    result = execute(request)
    assert events == ["verified", "launched"]
    argv = result["command"]
    assert argv[argv.index("--from-foundation") + 1] == "CheMeleon"
    assert "--foundation-model" not in argv
    assert result["foundation_checkpoint_sha256"] == advanced_features.CHEMELEON_SHA256
    if command == "hpopt":
        start = argv.index("--search-parameter-keywords") + 1
        assert argv[start : start + 2] == list(CHEMELEON_HEAD_PARAMETERS)


def test_foundation_standardization_preserves_split_and_custom_column(tmp_path):
    csv = tmp_path / "data.csv"
    csv.write_text("compound,logS\nOCC,1\nCC,2\nCO,3\n")
    split = [{"train": [2], "validation": [0], "test": [1]}]
    options = {
        "source_csv": str(csv),
        "task": PredictionTaskSpec("regression", ["compound"], ["logS"]),
        "split_payload": split,
        "split_label": "random",
        "seed": 4,
    }
    standardized = materialize_chemprop_inputs(
        **options, output_dir=tmp_path / "foundation", standardize_structures=True
    )
    plain = materialize_chemprop_inputs(**options, output_dir=tmp_path / "scratch")
    assert pd.read_csv(standardized["chemprop_training_input_csv"])["compound"].tolist() == [
        "CCO",
        "CC",
        "CO",
    ]
    assert pd.read_csv(plain["chemprop_training_input_csv"]).iloc[0]["compound"] == "OCC"
    assert json.loads(Path(standardized["chemprop_splits_file"]).read_text()) == json.loads(
        Path(plain["chemprop_splits_file"]).read_text()
    )
    csv.write_text("compound,logS\nCCO,1\nnot-a-molecule,2\nCO,3\n")
    with pytest.raises(InvalidPredictionInputError, match="standardize.*rows"):
        materialize_chemprop_inputs(
            **options, output_dir=tmp_path / "invalid", standardize_structures=True
        )


@pytest.mark.parametrize("source_name", ["smiles", "compound"])
def test_registered_model_recognizes_materialized_single_structure_column(
    tmp_path, monkeypatch, source_name
):
    backend = ChempropBackend()
    model = tmp_path / "best.pt"
    model.touch()
    source = tmp_path / "input.csv"
    source.write_text(f"{source_name}\nCCO\n")
    record = PredictionModelRecord(
        model_id="trained",
        model_path=str(model),
        backend_name="chemprop",
        task=PredictionTaskSpec("regression", ["compound"], ["logS"]),
    )

    def run(argv, **_kwargs):
        assert argv[argv.index("--smiles-columns") + 1] == source_name
        if argv[1] == "fingerprint":
            Path(argv[argv.index("--output") + 1]).write_text("fp_0\n0.2\n")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(backend, "_run_cli", run)
    backend.predict_from_csv(str(source), record, str(tmp_path / "predictions.csv"))
    backend.fingerprint_from_csv(
        input_csv=str(source),
        model_path=str(model),
        output_csv=str(tmp_path / "embedding.csv"),
        smiles_columns=["compound"],
    )
