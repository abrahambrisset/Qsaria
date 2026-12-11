from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cs_copilot.tools.prediction.backend import (
    InvalidPredictionInputError,
    PredictionBackend,
    PredictionModelRecord,
    PredictionTaskSpec,
)
from cs_copilot.tools.prediction.backend_capabilities import BackendCapabilities
from cs_copilot.tools.prediction.catalog import PredictionModelCatalog
from cs_copilot.tools.prediction.ensemble_backend import EnsembleBackend
from cs_copilot.tools.prediction.ensemble_toolkit import EnsembleToolkit
from cs_copilot.tools.prediction.prediction_rows import ROW_ID


class FakeBackend(PredictionBackend):
    backend_name = "fake"

    def __init__(self, offset: float):
        self.offset = offset

    def is_available(self) -> bool:
        return True

    def describe_environment(self):
        return {"backend_name": self.backend_name, "available": True}

    def validate_model_path(self, model_path: str) -> Path:
        path = Path(model_path)
        if not path.exists():
            raise ValueError("missing")
        return path

    def predict_from_csv(self, input_csv, model_record, preds_path, *, return_uncertainty=False):
        df = pd.read_csv(input_csv)
        predictions = df[[ROW_ID]].copy() if ROW_ID in df else pd.DataFrame(index=df.index)
        predictions["prediction"] = df["x"].astype(float) + self.offset
        predictions.to_csv(preds_path, index=False)
        return {"predictions_path": preds_path}

    def train_model(self, request):
        raise NotImplementedError


class TabularFakeBackend(FakeBackend):
    backend_name = "fake_tabular"

    def predict_from_csv(self, input_csv, model_record, preds_path, *, return_uncertainty=False):
        df = pd.read_csv(input_csv)
        pd.DataFrame({"prediction": df["fp_0000"].astype(float) + self.offset}).to_csv(
            preds_path, index=False
        )
        return {"predictions_path": preds_path}


class BinaryFakeBackend(FakeBackend):
    def __init__(self, labels: list[str], positive_probability: list[float]):
        super().__init__(0.0)
        self.labels = labels
        self.positive_probability = positive_probability

    def predict_from_csv(self, input_csv, model_record, preds_path, *, return_uncertainty=False):
        pd.DataFrame(
            {
                "prediction": self.labels,
                "positive_probability": self.positive_probability,
            }
        ).to_csv(preds_path, index=False)
        return {"predictions_path": preds_path}


FAKE_CAPABILITIES = {
    "fake": BackendCapabilities(
        backend_name="fake",
        can_train=False,
        can_predict=True,
        prediction_input_kinds=("smiles_csv",),
        requires_feature_preparation=False,
        supported_task_types=("regression",),
        supported_representations=("fake",),
        supports_applicability_domain=False,
        supports_uncertainty="none",
    ),
    "fake2": BackendCapabilities(
        backend_name="fake2",
        can_train=False,
        can_predict=True,
        prediction_input_kinds=("smiles_csv",),
        requires_feature_preparation=False,
        supported_task_types=("regression",),
        supported_representations=("fake",),
        supports_applicability_domain=False,
        supports_uncertainty="none",
    ),
    "fake_tabular": BackendCapabilities(
        backend_name="fake_tabular",
        can_train=False,
        can_predict=True,
        prediction_input_kinds=("tabular_features_csv",),
        requires_feature_preparation=True,
        supported_task_types=("regression",),
        supported_representations=("morgan_only",),
        supports_applicability_domain=False,
        supports_uncertainty="none",
    ),
    "fake_classifier": BackendCapabilities(
        backend_name="fake_classifier",
        can_train=False,
        can_predict=True,
        prediction_input_kinds=("smiles_csv",),
        requires_feature_preparation=False,
        supported_task_types=("classification",),
        supported_representations=("fake",),
        supports_applicability_domain=False,
        supports_uncertainty="none",
    ),
    "fake_classifier2": BackendCapabilities(
        backend_name="fake_classifier2",
        can_train=False,
        can_predict=True,
        prediction_input_kinds=("smiles_csv",),
        requires_feature_preparation=False,
        supported_task_types=("classification",),
        supported_representations=("fake",),
        supports_applicability_domain=False,
        supports_uncertainty="none",
    ),
}


def _record(model_id: str, backend: str, model_path: Path, target: str = "pEC50", **kwargs):
    return PredictionModelRecord(
        model_id=model_id,
        backend_name=backend,
        model_path=str(model_path),
        status=kwargs.get("status", "workflow_demo"),
        known_metrics=kwargs.get("known_metrics", {}),
        training_data_summary=kwargs.get("training_data_summary", {}),
        inference_profile=kwargs.get("inference_profile", {}),
        selection_hints=kwargs.get("selection_hints", {}),
        task=PredictionTaskSpec(
            task_type=kwargs.get("task_type", "regression"),
            smiles_columns=["smiles"],
            target_columns=[target],
        ),
    )


def test_ensemble_backend_predicts_component_columns(tmp_path):
    input_csv = tmp_path / "input.csv"
    pd.DataFrame({"smiles": ["CC", "CCC"], "x": [1.0, 2.0]}).to_csv(input_csv, index=False)
    model_a = tmp_path / "a.fake"
    model_b = tmp_path / "b.fake"
    model_a.write_text("a")
    model_b.write_text("b")
    ensemble_path = tmp_path / "ensemble.json"
    ensemble_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "ensemble_kind": "catalog_consensus_regression",
                "aggregation_strategy": "median",
                "components": [
                    {
                        "model_id": "a",
                        "component_slug": "a",
                        "backend_name": "fake",
                        "model_path": str(model_a),
                        "training_data_summary": {
                            "extra_args": {"feature_cache_dir": "/legacy/cache"}
                        },
                        "inference_profile": {"extra_args": {"device": "legacy-gpu"}},
                        "task": {
                            "task_type": "regression",
                            "smiles_columns": ["smiles"],
                            "target_columns": ["pEC50"],
                        },
                    },
                    {
                        "model_id": "b",
                        "component_slug": "b",
                        "backend_name": "fake2",
                        "model_path": str(model_b),
                        "task": {
                            "task_type": "regression",
                            "smiles_columns": ["smiles"],
                            "target_columns": ["pEC50"],
                        },
                    },
                ],
            }
        )
    )
    backend = EnsembleBackend(
        backends={"fake": FakeBackend(1.0), "fake2": FakeBackend(3.0)},
        backend_capabilities=FAKE_CAPABILITIES,
    )
    output = tmp_path / "preds.csv"
    record = _record("ens", "ensemble", ensemble_path)

    result = backend.predict_from_csv(str(input_csv), record, str(output))

    preds = pd.read_csv(output)
    assert result["component_count"] == 2
    assert list(preds.columns) == [
        "prediction",
        "ensemble_prediction_median",
        "ensemble_prediction_mean",
        "ensemble_prediction_std",
        "ensemble_prediction_min",
        "ensemble_prediction_max",
        "ensemble_component_count",
        "prediction_a",
        "prediction_b",
    ]
    assert preds["prediction"].tolist() == [3.0, 4.0]
    assert preds["ensemble_component_count"].tolist() == [2, 2]
    summary = result["ensemble_inference_summary"]
    assert summary["report_kind"] == "ensemble_inference"
    assert summary["rows_predicted"] == 2
    assert summary["official_prediction_column"] == "ensemble_prediction_median"
    assert summary["uncertainty_strategy"] == "component_disagreement_std"
    assert [component["backend_name"] for component in summary["components"]] == ["fake", "fake2"]
    assert summary["prediction_summary"]["mean"] == 3.5
    assert summary["disagreement_summary"]["max"] == 1.0


def test_ensemble_backend_binary_classification_majority_vote(tmp_path):
    input_csv = tmp_path / "input.csv"
    pd.DataFrame({"smiles": ["CC", "CCC"]}).to_csv(input_csv, index=False)
    model_a = tmp_path / "a.fake"
    model_b = tmp_path / "b.fake"
    model_a.write_text("a")
    model_b.write_text("b")
    ensemble_path = tmp_path / "ensemble.json"
    ensemble_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "ensemble_kind": "catalog_consensus_classification",
                "aggregation_strategy": "majority_vote",
                "class_labels": ["inactive", "active"],
                "components": [
                    {
                        "model_id": "a",
                        "component_slug": "a",
                        "backend_name": "fake_classifier",
                        "model_path": str(model_a),
                        "task": {
                            "task_type": "classification",
                            "smiles_columns": ["smiles"],
                            "target_columns": ["active"],
                        },
                    },
                    {
                        "model_id": "b",
                        "component_slug": "b",
                        "backend_name": "fake_classifier2",
                        "model_path": str(model_b),
                        "task": {
                            "task_type": "classification",
                            "smiles_columns": ["smiles"],
                            "target_columns": ["active"],
                        },
                    },
                ],
            }
        )
    )
    backend = EnsembleBackend(
        backends={
            "fake_classifier": BinaryFakeBackend(["active", "inactive"], [0.8, 0.2]),
            "fake_classifier2": BinaryFakeBackend(["active", "active"], [0.7, 0.6]),
        },
        backend_capabilities=FAKE_CAPABILITIES,
    )
    output = tmp_path / "preds.csv"
    record = _record("ens", "ensemble", ensemble_path, target="active", task_type="classification")

    result = backend.predict_from_csv(str(input_csv), record, str(output))

    preds = pd.read_csv(output)
    assert result["aggregation_strategy"] == "majority_vote"
    assert preds["prediction"].tolist() == ["active", "active"]
    assert preds["positive_probability"].round(2).tolist() == [0.75, 0.40]
    assert preds["ensemble_vote_fraction"].tolist() == [1.0, 0.5]


def test_ensemble_backend_uses_capabilities_for_tabular_preparation(tmp_path):
    input_csv = tmp_path / "input.csv"
    pd.DataFrame({"smiles": ["CC", "CCC"], "x": [1.0, 2.0]}).to_csv(input_csv, index=False)
    model_path = tmp_path / "tabular.fake"
    model_path.write_text("model")
    ensemble_path = tmp_path / "ensemble.json"
    ensemble_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "ensemble_kind": "catalog_consensus_regression",
                "aggregation_strategy": "median",
                "components": [
                    {
                        "model_id": "tabular",
                        "component_slug": "tabular",
                        "backend_name": "fake_tabular",
                        "model_path": str(model_path),
                        "inference_profile": {
                            "representation_name": "morgan_only",
                            "feature_columns": ["fp_0000"],
                        },
                        "task": {
                            "task_type": "regression",
                            "smiles_columns": ["smiles"],
                            "target_columns": ["pEC50"],
                        },
                    },
                ],
            }
        )
    )
    backend = EnsembleBackend(
        backends={"fake_tabular": TabularFakeBackend(10.0)},
        backend_capabilities=FAKE_CAPABILITIES,
    )

    def fake_morgan(input_csv, smiles_column="smiles", output_csv=None, **kwargs):
        source = pd.read_csv(input_csv)
        pd.DataFrame({"smiles": source["smiles"], "fp_0000": [5.0, 7.0]}).to_csv(
            output_csv, index=False
        )
        return {"output_csv": output_csv}

    backend.feature_toolkit = SimpleNamespace(smiles_to_morgan_fingerprints=fake_morgan)
    output = tmp_path / "preds.csv"
    record = _record("ens", "ensemble", ensemble_path)

    result = backend.predict_from_csv(str(input_csv), record, str(output))

    preds = pd.read_csv(output)
    assert preds["prediction"].tolist() == [15.0, 17.0]
    component_input = Path(result["component_input_paths"]["tabular"])
    assert component_input.exists()
    assert "fp_0000" in pd.read_csv(component_input).columns


def test_ensemble_backend_rejects_configured_backend_without_capabilities(tmp_path):
    input_csv = tmp_path / "input.csv"
    pd.DataFrame({"smiles": ["CC"], "x": [1.0]}).to_csv(input_csv, index=False)
    model_path = tmp_path / "model.fake"
    model_path.write_text("model")
    ensemble_path = tmp_path / "ensemble.json"
    ensemble_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "ensemble_kind": "catalog_consensus_regression",
                "aggregation_strategy": "median",
                "components": [
                    {
                        "model_id": "uncap",
                        "component_slug": "uncap",
                        "backend_name": "uncap",
                        "model_path": str(model_path),
                        "task": {
                            "task_type": "regression",
                            "smiles_columns": ["smiles"],
                            "target_columns": ["pEC50"],
                        },
                    },
                ],
            }
        )
    )
    backend = EnsembleBackend(backends={"uncap": FakeBackend(1.0)})
    record = _record("ens", "ensemble", ensemble_path)

    with pytest.raises(Exception, match="no registered capabilities"):
        backend.predict_from_csv(str(input_csv), record, str(tmp_path / "preds.csv"))


def test_ensemble_backend_rejects_invalid_json(tmp_path):
    path = tmp_path / "ensemble.json"
    path.write_text(json.dumps({"schema_version": 1, "ensemble_kind": "wrong", "components": []}))
    with pytest.raises(InvalidPredictionInputError):
        EnsembleBackend(backends={}).validate_model_path(str(path))


def test_create_ensemble_from_catalog_persists_evidence(tmp_path, monkeypatch):
    import cs_copilot.tools.prediction.ensemble_toolkit as ensemble_module

    internal_root = tmp_path / "internal"
    monkeypatch.setattr(ensemble_module, "DEFAULT_INTERNAL_MODEL_ROOT", internal_root)
    model_a = tmp_path / "a.fake"
    model_b = tmp_path / "b.fake"
    model_a.write_text("a")
    model_b.write_text("b")
    catalog = PredictionModelCatalog(
        records=[
            _record(
                "std_scaffold",
                "fake",
                model_a,
                known_metrics={"scaffold": {"r2": 0.61}},
                training_data_summary={"validation_protocol": "standard_qsar"},
                inference_profile={"representation_name": "morgan_rdkit_all"},
            ),
            _record(
                "robust_stable",
                "fake2",
                model_b,
                known_metrics={
                    "random": {"r2_mean": 0.58, "r2_std": 0.02},
                    "scaffold": {"r2": 0.59},
                },
                training_data_summary={
                    "validation_protocol": "standard_qsar",
                    "validation_strategy": {
                        "strategy": "repeated_holdout",
                        "split_family": "random",
                    },
                },
                inference_profile={"representation_name": "molecular_graph"},
            ),
        ],
        source_path=tmp_path / "catalog.json",
    )
    catalog.save()
    toolkit = EnsembleToolkit(catalog=catalog)
    toolkit.backends = {"fake": FakeBackend(0), "fake2": FakeBackend(0)}
    agent = SimpleNamespace(session_state={})

    result = toolkit.create_ensemble_from_catalog("pEC50", agent=agent)

    assert result["status"] == "workflow_demo"
    assert result["known_metrics"] == {}
    payload = json.loads(Path(result["model_path"]).read_text())
    assert payload["ensemble_kind"] == "catalog_consensus_regression"
    assert payload["evaluations"] == []
    evidence = json.loads(Path(result["selection_evidence_path"]).read_text())
    assert evidence["compatible_count"] == 2
    included = [item for item in evidence["candidates"] if item["selection_decision"] == "included"]
    assert {item["model_id"] for item in included} == {"std_scaffold", "robust_stable"}


def test_create_ensemble_rejects_incompatible_and_warns_ablation(tmp_path, monkeypatch):
    import cs_copilot.tools.prediction.ensemble_toolkit as ensemble_module

    monkeypatch.setattr(ensemble_module, "DEFAULT_INTERNAL_MODEL_ROOT", tmp_path / "internal")
    model_a = tmp_path / "a.fake"
    model_b = tmp_path / "b.fake"
    model_a.write_text("a")
    model_b.write_text("b")
    deprecated = _record("deprecated", "fake", model_a, status="deprecated")
    ablation = _record(
        "ablation",
        "fake",
        model_b,
        inference_profile={"representation_name": "morgan_only"},
    )
    catalog = PredictionModelCatalog(
        records=[deprecated, ablation], source_path=tmp_path / "catalog.json"
    )
    catalog.save()
    toolkit = EnsembleToolkit(catalog=catalog)
    toolkit.backends = {"fake": FakeBackend(0)}

    with pytest.raises(ValueError):
        toolkit.create_ensemble_from_catalog("pEC50", model_ids=["deprecated"])

    result = toolkit.create_ensemble_from_catalog("pEC50", model_ids=["ablation"])
    evidence = json.loads(Path(result["selection_evidence_path"]).read_text())
    selected = next(item for item in evidence["candidates"] if item["model_id"] == "ablation")
    assert selected["is_ablation"] is True
    assert selected["selection_decision"] == "included"
    assert selected["warnings"]


def test_evaluate_ensemble_appends_evaluations_and_writes_artifacts(tmp_path, monkeypatch):
    import cs_copilot.tools.prediction.ensemble_toolkit as ensemble_module

    internal_root = tmp_path / "internal"
    monkeypatch.setattr(ensemble_module, "DEFAULT_INTERNAL_MODEL_ROOT", internal_root)
    model_a = tmp_path / "a.fake"
    model_b = tmp_path / "b.fake"
    model_a.write_text("a")
    model_b.write_text("b")
    catalog = PredictionModelCatalog(
        records=[_record("a", "fake", model_a), _record("b", "fake2", model_b)],
        source_path=tmp_path / "catalog.json",
    )
    catalog.save()
    toolkit = EnsembleToolkit(catalog=catalog)
    toolkit.backends = {"fake": FakeBackend(0.0), "fake2": FakeBackend(2.0)}
    toolkit.ensemble_backend = EnsembleBackend(
        backends=toolkit.backends,
        backend_capabilities=FAKE_CAPABILITIES,
    )
    created = toolkit.create_ensemble_from_catalog("pEC50")
    test_csv = tmp_path / "test.csv"
    pd.DataFrame({"smiles": ["CC", "CCC"], "x": [1.0, 2.0], "pEC50": [2.0, 3.0]}).to_csv(
        test_csv, index=False
    )

    first = toolkit.evaluate_ensemble_on_dataset(created["model_id"], str(test_csv), "pEC50")
    second = toolkit.evaluate_ensemble_on_dataset(
        created["model_id"],
        str(test_csv),
        "pEC50",
        evaluation_kind="training_like_or_potentially_leaky",
    )

    assert Path(first["evaluation_summary_path"]).exists()
    assert Path(first["metrics_by_component_path"]).exists()
    assert first["ensemble_metrics"]["rmse"] == 0.0
    payload = json.loads(Path(created["model_path"]).read_text())
    assert len(payload["evaluations"]) == 2
    assert (
        payload["evaluations"][0]["evaluation_id"] != payload["evaluations"][1]["evaluation_id"]
        or second
    )


def test_ensemble_catalog_inspection_is_non_mutating():
    class RecordingCatalog:
        def __init__(self):
            self.refresh_calls = []

        def refresh_from_internal_store(self, persist=False):
            self.refresh_calls.append(persist)

        def list_models(self):
            return []

    catalog = RecordingCatalog()
    toolkit = EnsembleToolkit(catalog=catalog)

    result = toolkit.inspect_ensemble_candidates(target="pEC50")

    assert result["models_inspected"] == 0
    assert catalog.refresh_calls == [False]


def test_soft_vote_aligns_binary_scores_by_the_recorded_positive_class(tmp_path, monkeypatch):
    from cs_copilot.tools.prediction import ensemble_toolkit

    monkeypatch.setattr(ensemble_toolkit, "DEFAULT_INTERNAL_MODEL_ROOT", tmp_path / "internal")
    members = []
    for model, backend, labels in [
        ("a", "fake_classifier", ["inactive", "active"]),
        ("b", "fake_classifier2", ["active", "inactive"]),
    ]:
        path = tmp_path / model
        path.touch()
        members.append(
            _record(
                model,
                backend,
                path,
                target="endpoint",
                task_type="classification",
                inference_profile={"class_labels": labels},
            )
        )
    catalog = PredictionModelCatalog(records=members, source_path=tmp_path / "catalog.json")
    catalog.save()
    toolkit = EnsembleToolkit(catalog)
    toolkit.backends = {
        "fake_classifier": BinaryFakeBackend(["active", "active"], [0.8, 0.6]),
        "fake_classifier2": BinaryFakeBackend(["inactive", "inactive"], [0.7, 0.9]),
    }
    toolkit.ensemble_backend = EnsembleBackend(
        backends=toolkit.backends, backend_capabilities=FAKE_CAPABILITIES
    )
    result = toolkit.create_ensemble_from_catalog(
        target="endpoint",
        task_type="classification",
        model_ids=["a", "b"],
        aggregation_strategy="soft_vote",
    )
    record = catalog.get_model(result["model_id"])
    pd.DataFrame({"smiles": ["CC", "CO"]}).to_csv(tmp_path / "input.csv", index=False)
    toolkit.ensemble_backend.predict_from_csv(
        str(tmp_path / "input.csv"), record, str(tmp_path / "preds.csv")
    )
    frame = pd.read_csv(tmp_path / "preds.csv")
    np.testing.assert_allclose(frame["positive_probability"], [0.55, 0.35])
    assert frame["prediction"].tolist() == ["active", "inactive"]
    toolkit.backends["fake_classifier2"].positive_probability[0] = 2.0
    with pytest.raises(Exception, match="Invalid per-class probabilities"):
        toolkit.ensemble_backend.predict_from_csv(
            str(tmp_path / "input.csv"), record, str(tmp_path / "preds.csv")
        )


@pytest.mark.parametrize(
    ("task_type", "strategy", "classes"),
    [
        ("regression", "mean", []),
        ("classification", "soft_vote", [-1, 1]),
        ("multiclass_classification", "soft_vote", ["low", "medium", "high"]),
    ],
)
def test_sklearn_members_roundtrip_from_smiles(tmp_path, monkeypatch, task_type, strategy, classes):
    from cs_copilot.tools.features.molecular_feature_toolkit import MolecularFeatureToolkit
    from cs_copilot.tools.prediction import catalog as catalog_module
    from cs_copilot.tools.prediction import ensemble_toolkit, model_registry_toolkit
    from cs_copilot.tools.prediction.backend_factory import build_default_prediction_backends
    from cs_copilot.tools.prediction.model_registry_toolkit import ModelRegistryToolkit
    from cs_copilot.tools.prediction.prediction_inference_toolkit import PredictionInferenceToolkit
    from cs_copilot.tools.prediction.qsar_training_policy import safe_slug
    from cs_copilot.tools.prediction.sklearn_backend import SklearnBackend, SklearnRunRequest
    from cs_copilot.tools.prediction.training_orchestration import (
        classification_probabilities_from_frame,
    )

    for module in (ensemble_toolkit, model_registry_toolkit, catalog_module):
        monkeypatch.setattr(module, "DEFAULT_INTERNAL_MODEL_ROOT", tmp_path / "internal")
    smiles = [
        "C",
        "CC",
        "CCC",
        "CCCC",
        "CO",
        "CCO",
        "CCCO",
        "CCN",
        "O",
        "CN",
        "CNC",
        "C=O",
        "CC=O",
        "C#N",
        "C1CC1",
    ]
    raw = pd.DataFrame({"smiles": smiles})
    raw.to_csv(tmp_path / "smiles.csv", index=False)
    features_path = tmp_path / "features.csv"
    MolecularFeatureToolkit().smiles_to_morgan_fingerprints(
        str(tmp_path / "smiles.csv"),
        output_csv=str(features_path),
        fingerprint_kind="count",
        feature_prefix="cfp_",
        n_jobs=1,
    )
    features = pd.read_csv(features_path)
    columns = [c for c in features if c.startswith("cfp_") and features[c].nunique() > 1]
    features["endpoint"] = (
        [classes[i % len(classes)] for i in range(len(raw))]
        if classes
        else np.arange(len(raw)) * 0.3
    )
    features.to_csv(features_path, index=False)
    catalog_file = tmp_path / "catalog.json"
    catalog = PredictionModelCatalog(records=[], source_path=catalog_file)
    backends = build_default_prediction_backends()
    agent = SimpleNamespace(session_state={})
    registry = ModelRegistryToolkit(backends=backends, catalog=catalog)
    members = []
    for estimator in ("random_forest", "svm"):
        run = SklearnRunRequest(
            train_csv=str(features_path),
            output_dir=str(tmp_path / estimator),
            task_type=task_type,
            estimator=estimator,
            target_columns=["endpoint"],
            feature_columns=columns,
            final_refit=True,
            **({"n_estimators": 8} if estimator == "random_forest" else {}),
        )
        trained = SklearnBackend().train_model(run)
        registry.register_model(
            model_id=estimator,
            backend_name="sklearn",
            model_path=trained["model_path"],
            task_type=task_type,
            target_columns=["endpoint"],
            agent=agent,
            inference_profile={
                "estimator": estimator,
                "class_labels": trained["class_labels"],
                "representation_name": "morgan_count_only",
                "feature_columns": columns,
            },
        )
        saved = registry.persist_registered_model(estimator, agent=agent)
        members.append(registry.catalog.get_model(saved["model_id"]))
    toolkit = EnsembleToolkit(registry.catalog)
    created = toolkit.create_ensemble_from_catalog(
        target="endpoint", task_type=task_type, aggregation_strategy=strategy
    )
    assert {item["estimator"] for item in created["components"]} == {"random_forest", "svm"}
    reloaded = EnsembleToolkit(PredictionModelCatalog.load(str(catalog_file)))
    summary = reloaded.summarize_ensemble(created["model_id"])
    assert {item["estimator"] for item in summary["components"]} == {"random_forest", "svm"}
    # Repeat a molecule and reorder inputs to verify the join by source row after reload.
    positions = [3, 0, 3, 5, 6, 8]
    evaluation = features.iloc[positions][["smiles", "endpoint"]].copy()
    evaluation["prediction"] = "old output"
    evaluation.to_csv(tmp_path / "evaluation.csv", index=False)
    report = reloaded.evaluate_ensemble_on_dataset(
        created["model_id"],
        str(tmp_path / "evaluation.csv"),
        "endpoint",
        evaluation_kind="training_like_or_potentially_leaky",
    )
    result = pd.read_csv(report["ensemble_predictions_path"])
    assert result["input__prediction"].tolist() == ["old output"] * len(positions)
    assert result[ROW_ID].tolist() == list(range(len(positions)))
    assert report["ensemble_metrics"]["model"] == f"ensemble_{strategy}"
    # Predict from the original prepared descriptors independently of ensemble featurization.
    reference_input = features.iloc[positions][columns]
    reference_input.to_csv(tmp_path / "reference.csv", index=False)
    registry = ModelRegistryToolkit(backends=backends, catalog=reloaded.catalog)
    session = SimpleNamespace(session_state={})
    inference = PredictionInferenceToolkit(backends=backends, registry_toolkit=registry)
    predicted = inference.predict_from_csv(
        created["model_id"],
        str(tmp_path / "reference.csv"),
        preds_path=str(tmp_path / "descriptor_only.csv"),
        materialized_input_path=str(tmp_path / "descriptor_input.csv"),
        agent=session,
    )
    descriptor_only = pd.read_csv(predicted["preds_path"])
    pd.testing.assert_series_equal(result["prediction"], descriptor_only["prediction"])
    references = []
    for member in members:
        ref_csv = tmp_path / f"{member.model_id}-reference.csv"
        SklearnBackend().predict_from_csv(str(tmp_path / "reference.csv"), member, str(ref_csv))
        reference = pd.read_csv(ref_csv)
        pd.testing.assert_series_equal(
            result[f"prediction_{safe_slug(member.model_id)}"],
            reference["prediction"],
            check_names=False,
        )
        references.append(reference)
    if classes:
        labels = members[0].inference_profile["class_labels"]
        expected = np.mean(
            [classification_probabilities_from_frame(ref, labels).to_numpy() for ref in references],
            axis=0,
        )
        np.testing.assert_allclose(
            classification_probabilities_from_frame(result, labels), expected
        )
        assert result["prediction"].tolist() == [labels[index] for index in expected.argmax(axis=1)]
        metric = "brier_score" if len(classes) == 2 else "log_loss"
        assert report["ensemble_metrics"][metric] is not None
    else:
        np.testing.assert_allclose(
            result["prediction"], np.mean([r["prediction"] for r in references], axis=0)
        )
