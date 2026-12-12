from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from cs_copilot.tools.prediction import catalog as catalog_module
from cs_copilot.tools.prediction.benchmark_toolkit import BenchmarkToolkit, _coerce_list
from cs_copilot.tools.prediction.lightgbm_toolkit import LightGBMToolkit
from cs_copilot.tools.prediction.model_registry_toolkit import ModelRegistryToolkit
from cs_copilot.tools.prediction.qsar_contracts import (
    ComputeConfig,
    QsariaBenchmarkRequest,
    RepeatedHoldoutValidation,
    StandardQsarValidation,
    canonical_validation_strategy,
)
from cs_copilot.tools.prediction.qsar_training_toolkit import QSARTrainingToolkit


def _fake_agent() -> SimpleNamespace:
    return SimpleNamespace(
        session_state={
            "prediction_models": {
                "registered": {},
                "last_prediction": {},
                "prediction_history": [],
                "catalog_recommendations": {},
                "training_runs": [],
                "active_training_run": None,
            }
        }
    )


def _write_fake_training_outputs(
    root: Path,
    *,
    model_name: str,
    model_suffix: str,
) -> tuple[Path, Path, Path, Path]:
    model_dir = root / "model_0"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / model_name
    model_path.write_text("fake-model")

    test_predictions_path = model_dir / "test_predictions.csv"
    pd.DataFrame({"y_true": [1.0, 2.0], "y_pred": [1.1, 1.9]}).to_csv(
        test_predictions_path, index=False
    )

    config_path = root / "config.toml"
    config_path.write_text('backend_name = "fake"\n')

    splits_path = root / "splits.json"
    splits_path.write_text(json.dumps([{"train": [0], "val": [1], "test": [0, 1]}]))

    return model_path, test_predictions_path, config_path, splits_path


def test_tool_list_argument_coercion_accepts_scalar_strings():
    assert _coerce_list("pEC50") == ["pEC50"]
    assert _coerce_list("lightgbm") == ["lightgbm"]
    assert _coerce_list('["pEC50"]') == ["pEC50"]
    assert _coerce_list("pEC50,Emax") == ["pEC50", "Emax"]

    toolkit = LightGBMToolkit()
    assert toolkit._normalize_json_list_argument("pEC50", argument_name="target_columns") == [
        "pEC50"
    ]
    assert toolkit._normalize_json_list_argument(
        '["pEC50"]',
        argument_name="target_columns",
    ) == ["pEC50"]
    assert toolkit._normalize_json_list_argument(
        "0.8,0.1,0.1",
        argument_name="split_sizes",
    ) == [0.8, 0.1, 0.1]


def _fake_validation_assessment(
    protocol: str, random_r2: float, hardest_name: str, hardest_r2: float
) -> dict:
    aggregated = {
        "random": {"r2_mean": random_r2, "r2_std": 0.0},
        hardest_name: {"r2_mean": hardest_r2},
    }
    return {
        "hardest_split": hardest_name,
        "delta_vs_random": {hardest_name: {"r2": hardest_r2 - random_r2}},
        "aggregated_split_metrics": aggregated,
        "governance": {"recommended_status": "workflow_demo"},
    }


def test_benchmark_public_contract_has_no_benchmark_mode():
    import inspect

    parameters = inspect.signature(BenchmarkToolkit.benchmark_qsar_models).parameters

    assert "benchmark_mode" not in parameters
    assert "validation_strategy" not in parameters
    assert parameters["request"].annotation == "QsariaBenchmarkRequest"

    schema = BenchmarkToolkit().functions["benchmark_qsar_models"].parameters
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]) == {"train_csv", "request"}
    serialized = json.dumps(schema)
    assert "output_dir" not in serialized
    assert "bundle_dir" not in serialized
    assert "extra_args" not in serialized


def test_benchmark_propagates_one_explicit_strategy_to_every_candidate(tmp_path):
    calls = []

    class _TrainingFacade:
        def train_qsar_model(self, **kwargs):
            calls.append(kwargs)
            return {"train_csv": kwargs["train_csv"]}

    toolkit = BenchmarkToolkit(training_toolkit=_TrainingFacade())
    validation = RepeatedHoldoutValidation(split_family="scaffold", n_repeats=3, seed=42)
    for backend_name, representation_name in (
        ("chemprop", "molecular_graph"),
        ("lightgbm", "rdkit_all"),
    ):
        toolkit._train_candidate(
            candidate={
                "candidate_id": f"{backend_name}_{representation_name}",
                "backend_name": backend_name,
                "representation_name": representation_name,
            },
            train_csv=str(tmp_path / "curated.csv"),
            task_type="regression",
            smiles_column="smiles",
            target_columns=["Y"],
            candidate_dir=tmp_path / backend_name,
            validation=validation,
            compute=ComputeConfig(profile="heavy_validation", allow_heavy_compute=True),
            agent=_fake_agent(),
        )

    assert all(call["request"].tuning.objective is None for call in calls)
    assert [canonical_validation_strategy(call["request"].validation) for call in calls] == [
        canonical_validation_strategy(validation),
        canonical_validation_strategy(validation),
    ]


def test_expand_candidates_includes_heavy_tabicl_all():
    toolkit = BenchmarkToolkit()
    toolkit.training_toolkit.backend_mapping = lambda: {
        "chemprop": SimpleNamespace(is_available=lambda: False),
        "lightgbm": SimpleNamespace(is_available=lambda: False),
        "tabicl": SimpleNamespace(is_available=lambda: True),
    }
    candidates = toolkit._expand_candidates(
        task_type="regression",
        target_columns=["Y"],
        requested_backends=["tabicl"],
        include_candidate_variants=True,
        requested_tabicl_variants=None,
        training_profile="heavy_validation",
    )
    candidate_ids = [item["candidate_id"] for item in candidates]
    assert "tabicl_rdkit_all" in candidate_ids
    assert "tabicl_morgan_only" in candidate_ids
    assert "tabicl_morgan_count_only" in candidate_ids
    assert "tabicl_morgan_binary_count_rdkit_all" not in candidate_ids
    assert "tabicl_rdkit_basic_only" not in candidate_ids
    assert "tabicl_morgan_rdkit_basic" not in candidate_ids


def test_expand_candidates_includes_heavy_lightgbm_all():
    toolkit = BenchmarkToolkit()
    toolkit.training_toolkit.backend_mapping = lambda: {
        "chemprop": SimpleNamespace(is_available=lambda: False),
        "lightgbm": SimpleNamespace(is_available=lambda: True),
        "tabicl": SimpleNamespace(is_available=lambda: False),
    }
    candidates = toolkit._expand_candidates(
        task_type="regression",
        target_columns=["Y"],
        requested_backends=["lightgbm"],
        include_candidate_variants=True,
        requested_tabicl_variants=None,
        training_profile="heavy_validation",
    )
    candidate_ids = [item["candidate_id"] for item in candidates]
    assert "lightgbm_rdkit_all" in candidate_ids
    assert "lightgbm_morgan_only" in candidate_ids
    assert "lightgbm_morgan_count_only" in candidate_ids
    assert "lightgbm_morgan_binary_count_rdkit_all" not in candidate_ids
    assert "lightgbm_rdkit_basic_only" not in candidate_ids
    assert "lightgbm_morgan_rdkit_basic" not in candidate_ids


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_expand_and_train_sklearn_candidates_keeps_estimator_and_representation(task, tmp_path):
    captured = []
    facade = SimpleNamespace(
        backend_mapping=lambda: {"sklearn": SimpleNamespace(is_available=lambda: True)},
        train_qsar_model=lambda **kwargs: captured.append(kwargs["request"]) or {},
    )
    toolkit = BenchmarkToolkit(training_toolkit=facade)
    candidates = toolkit._expand_candidates(
        task_type=task,
        target_columns=["Y"],
        requested_backends=["sklearn"],
        sklearn_clip_estimators=["svm"],
        include_candidate_variants=True,
        requested_tabicl_variants=None,
        training_profile="balanced",
    )
    validation = RepeatedHoldoutValidation(split_family="scaffold", n_repeats=2, seed=7)
    for candidate in candidates:
        toolkit._train_candidate(
            candidate=candidate,
            train_csv=str(tmp_path / "curated.csv"),
            task_type=task,
            smiles_column="smiles",
            target_columns=["Y"],
            candidate_dir=tmp_path / candidate["candidate_id"],
            validation=validation,
            compute=ComputeConfig(),
            agent=_fake_agent(),
            selection_metric="mae" if task == "regression" else "f1_macro",
        )
    assert [row["candidate_id"] for row in candidates] == [
        f"sklearn_{r.backend.estimator}_{r.representation.name}" for r in captured
    ]
    assert {(r.backend.estimator, r.representation.name) for r in captured} == {
        (estimator, rep)
        for estimator in ("random_forest", "svm")
        for rep in ("rdkit_all", "morgan_only", "morgan_count_only")
    }
    assert all(r.validation == validation and r.tuning.objective.subset == "all" for r in captured)
    assert all(r.backend.clip_to_training_range == (r.backend.estimator == "svm") for r in captured)


@pytest.mark.parametrize("omit_score", [False, True])
def test_sklearn_benchmark_default_uses_verified_validation_scores(
    tmp_path, monkeypatch, omit_score
):
    source = tmp_path / "source.csv"
    pd.DataFrame({"smiles": ["CC", "O", "N", "C"], "Y": [1, 2, 3, 4]}).to_csv(source, index=False)
    validation_positions = [1, 3]

    def train(*, request, **kwargs):
        assert request.tuning.objective.metric == "rmse"
        rmse = 1.0 if request.backend.estimator == "svm" else (None if omit_score else 2.0)
        return {
            "selection_split_payload": [{"val": validation_positions}],
            "metrics": {"validation": {"n": 2, "rmse": rmse}},
        }

    training = SimpleNamespace(
        backend_mapping=lambda: {"sklearn": SimpleNamespace(is_available=lambda: True)},
        train_qsar_model=train,
    )
    toolkit = BenchmarkToolkit(training_toolkit=training)
    monkeypatch.setattr(
        toolkit,
        "_register_and_persist_candidate",
        lambda **kwargs: {"model_id": kwargs["candidate"]["candidate_id"]},
    )
    result = toolkit.benchmark_qsar_models(
        str(source),
        {
            "task_type": "regression",
            "target_columns": ["Y"],
            "backends": ["sklearn"],
            "include_candidate_variants": False,
            "validation": {"kind": "holdout"},
        },
        str(tmp_path / "campaign"),
        agent=_fake_agent(),
    )
    assert result["selection_metric"] == "rmse"
    assert result["selection_status"] == ("incomparable" if omit_score else "selected")
    assert result["best_overall_candidate"] == (None if omit_score else "sklearn_svm_rdkit_all")


def test_rank_summary_rows_prefers_hardest_split_then_gap():
    toolkit = BenchmarkToolkit()
    ranked = toolkit._rank_summary_rows(
        [
            {
                "candidate_id": "a",
                "hardest_split_r2": 0.50,
                "delta_r2": -0.10,
                "random_r2": 0.70,
                "train_time_s": 100.0,
            },
            {
                "candidate_id": "b",
                "hardest_split_r2": 0.55,
                "delta_r2": -0.20,
                "random_r2": 0.90,
                "train_time_s": 50.0,
            },
        ]
    )
    assert ranked[0]["candidate_id"] == "b"


def test_benchmark_standard_qsar_persists_all_candidates(tmp_path, monkeypatch):
    catalog_path = tmp_path / "model_catalog.json"
    internal_root = tmp_path / "internal"
    train_csv = tmp_path / "dataset_curated.csv"
    pd.DataFrame({"smiles": ["CCO", "CCC"], "Y": [1.0, 2.0]}).to_csv(train_csv, index=False)

    monkeypatch.setattr(catalog_module, "DEFAULT_INTERNAL_MODEL_ROOT", internal_root)
    import cs_copilot.tools.prediction.model_registry_toolkit as registry_module

    monkeypatch.setattr(registry_module, "DEFAULT_INTERNAL_MODEL_ROOT", internal_root)

    training_toolkit = QSARTrainingToolkit()
    monkeypatch.setattr(training_toolkit.chemprop_toolkit.backend, "is_available", lambda: True)
    monkeypatch.setattr(training_toolkit.lightgbm_toolkit.backend, "is_available", lambda: True)
    monkeypatch.setattr(training_toolkit.tabicl_toolkit.backend, "is_available", lambda: True)
    backends = training_toolkit.backend_mapping()

    registry_toolkit = ModelRegistryToolkit(
        backends=backends,
        catalog=catalog_module.PredictionModelCatalog(records=[], source_path=catalog_path),
        default_backend_name="chemprop",
        register_tools=False,
    )

    toolkit = BenchmarkToolkit(
        training_toolkit=training_toolkit,
        registry_toolkit=registry_toolkit,
    )

    monkeypatch.setattr(
        toolkit,
        "_resolve_compute_profile",
        lambda: {
            "compute_environment": {
                "execution_env": "apptainer_local",
                "cpu_count": 48,
                "gpu_available": True,
                "suggested_profile": "heavy_validation",
            },
            "training_profile": "heavy_validation",
            "profile_reason": "test",
        },
    )

    forwarded_bundle_dirs = []

    def fake_train_qsar_model(
        *,
        train_csv,
        request,
        output_dir,
        agent=None,
        **kwargs,
    ):
        backend_name = request.backend.name
        task_type = request.task_type
        smiles_column = request.smiles_column
        target_columns = request.target_columns
        validation_protocol = (
            "standard_qsar" if isinstance(request.validation, StandardQsarValidation) else "custom"
        )
        representation_name = getattr(request.representation, "name", None)
        forwarded_bundle_dirs.append(kwargs.get("bundle_dir"))
        root = Path(output_dir)
        model_name = "best.pt" if backend_name == "chemprop" else "best.pkl"
        model_suffix = ".pt" if backend_name == "chemprop" else ".pkl"
        model_path, test_predictions_path, config_path, splits_path = _write_fake_training_outputs(
            root,
            model_name=model_name,
            model_suffix=model_suffix,
        )
        deployment_predictions = root / "test_predictions.csv"
        deployment_predictions.write_text(test_predictions_path.read_text())

        random_r2 = {"chemprop": 0.60, "lightgbm": 0.57, "tabicl": 0.58}[backend_name]
        scaffold_r2 = {"chemprop": 0.52, "lightgbm": 0.49, "tabicl": 0.50}[backend_name]
        train_time = {"chemprop": 12.0, "lightgbm": 9.0, "tabicl": 10.0}[backend_name]
        feature_columns = [] if backend_name == "chemprop" else ["feature_a", "feature_b"]
        resolved_representation = representation_name or (
            "molecular_graph" if backend_name == "chemprop" else "rdkit_all"
        )

        result = {
            "best_model_path": str(model_path),
            "model_path": str(model_path),
            "summary_path": str(root / "cs_copilot_training_summary.json"),
            "config_path": str(config_path),
            "splits_path": str(splits_path),
            "test_predictions_path": str(deployment_predictions),
            "validation_assessment": _fake_validation_assessment(
                validation_protocol,
                random_r2,
                "scaffold",
                scaffold_r2,
            ),
            "split_results": [
                {
                    "strategy_label": "random",
                    "metrics": {
                        "test": {
                            "r2": random_r2,
                            "rmse": 0.70,
                            "mae": 0.50,
                            "mse": 0.49,
                        }
                    },
                },
                {
                    "strategy_label": "scaffold",
                    "metrics": {
                        "test": {
                            "r2": scaffold_r2,
                            "rmse": 0.75,
                            "mae": 0.55,
                            "mse": 0.56,
                        }
                    },
                },
            ],
            "training_durations": {"total_duration_seconds": train_time},
            "metrics": {"test": {"r2": random_r2}},
            "feature_columns": feature_columns,
            "categorical_feature_columns": [],
            "applicability_domain": {},
            "train_csv": train_csv,
            "candidate_train_csv": train_csv,
            "backend_name": backend_name,
            "representation_name": resolved_representation,
            "trained_at": "2026-04-27T12:00:00+02:00",
        }
        (root / "cs_copilot_training_summary.json").write_text(json.dumps(result))
        agent.session_state["prediction_models"]["training_runs"].append(
            {
                "train_csv": train_csv,
                "output_dir": str(root.resolve()),
                "task_type": task_type,
                "smiles_columns": [smiles_column],
                "target_columns": target_columns or [],
                "validation_protocol": validation_protocol,
                "training_profile": "heavy_validation",
            }
        )
        return result

    monkeypatch.setattr(training_toolkit, "train_qsar_model", fake_train_qsar_model)

    agent = _fake_agent()
    output_dir = tmp_path / "benchmark_output"
    bundle_dir = tmp_path / "benchmark_bundles"
    result = toolkit.benchmark_qsar_models(
        train_csv=str(train_csv),
        request=QsariaBenchmarkRequest(
            task_type="regression",
            target_columns=["Y"],
        ),
        output_dir=str(output_dir),
        bundle_dir=str(bundle_dir),
        agent=agent,
    )

    assert Path(result["summary_path"]).exists()
    assert Path(result["leaderboard_path"]).exists()
    assert Path(result["report_path"]).exists()
    assert result["workflow_kind"] == "benchmark"
    assert result["validation_protocol"] == "standard_qsar"
    assert "benchmark_mode" not in result
    assert result["campaign_seed_policy"]["mode"] == "generated_per_benchmark_campaign"
    assert result["campaign_seed_policy"]["shared_across_candidates"] is True
    assert (
        result["seed_policy_report"] == "Politique de seeds : partagée au niveau campagne benchmark"
    )
    assert result["feature_cache"]["feature_cache_dir"].endswith("feature_cache")
    assert len(forwarded_bundle_dirs) == len(result["persisted_model_mapping"])
    assert set(forwarded_bundle_dirs) == {str(bundle_dir)}

    candidate_ids = {item["candidate_id"] for item in result["persisted_model_mapping"]}
    assert "chemprop_default" in candidate_ids
    assert "lightgbm_rdkit_all" in candidate_ids
    assert "lightgbm_morgan_only" in candidate_ids
    assert "lightgbm_morgan_count_only" in candidate_ids
    assert "tabicl_rdkit_all" in candidate_ids
    assert "tabicl_morgan_only" in candidate_ids
    assert "tabicl_morgan_count_only" in candidate_ids
    assert "lightgbm_morgan_binary_count_rdkit_all" not in candidate_ids
    assert "tabicl_morgan_binary_count_rdkit_all" not in candidate_ids

    for item in result["persisted_model_mapping"]:
        model_root = Path(item["internal_model_root"])
        assert model_root.exists()
        assert (model_root / "metadata.json").exists()
        assert (model_root / "model").exists()
        assert (model_root / "artifacts").exists()
        metadata = json.loads((model_root / "metadata.json").read_text())
        assert metadata["training_data_summary"]["workflow_kind"] == "benchmark"
        assert "benchmark_mode" not in metadata["training_data_summary"]
        persisted_seed_policy = metadata["training_data_summary"]["seed_policy"]
        assert persisted_seed_policy["split_runs"] == result["campaign_seed_policy"]["split_runs"]
        assert (
            persisted_seed_policy["campaign_seed"]
            == result["campaign_seed_policy"]["campaign_seed"]
        )
        assert metadata["reproducibility"]["seed_policy_mode"] == "generated_per_benchmark_campaign"
        assert (
            metadata["training_data_summary"]["seed_policy_report"] == result["seed_policy_report"]
        )

    benchmark_summary = json.loads(Path(result["summary_path"]).read_text())
    assert (
        benchmark_summary["campaign_seed_policy"]["split_runs"]
        == result["campaign_seed_policy"]["split_runs"]
    )
    assert benchmark_summary["seed_policy_report"] == result["seed_policy_report"]
    assert benchmark_summary["feature_cache"]["feature_cache_dir"].endswith("feature_cache")

    leaderboard = pd.read_csv(result["leaderboard_path"])
    assert {"candidate_id", "model_id", "backend", "representation", "hardest_split_r2"}.issubset(
        set(leaderboard.columns)
    )
    chemprop_row = leaderboard.loc[leaderboard["candidate_id"] == "chemprop_default"].iloc[0]
    assert chemprop_row["representation"] == "molecular_graph"


@pytest.mark.parametrize(
    ("metric", "task", "scores", "winner", "cohort"),
    [
        ("mae", "regression", (0.0, 2.0), "lightgbm_rdkit_all", "matched"),
        ("rmse", "regression", (1.1, 0.2), "tabicl_rdkit_all", "matched"),
        ("r2", "regression", (-0.3, -0.7), "lightgbm_rdkit_all", "matched"),
        ("f1_macro", "classification", (0.6, 0.8), "tabicl_rdkit_all", "matched"),
        ("balanced_accuracy", "classification", (0.7, 0.5), "lightgbm_rdkit_all", "matched"),
        ("mae", "regression", (None, float("nan")), None, "matched"),
        ("mae", "regression", (1.0, 1.0), None, "matched"),
        ("mae", "regression", (0.0, 2.0), None, "changed_assignment"),
        ("mae", "regression", (0.0, 2.0), None, "dropped_row"),
        ("mae", "regression", (0.0, 2.0), None, "missing_assignment"),
        ("mae", "regression", (0.0, 2.0), None, "partial_score_coverage"),
    ],
)
def test_explicit_campaign_ranks_only_complete_validation_evidence(
    tmp_path, monkeypatch, metric, task, scores, winner, cohort
):
    seed_records = []
    saved_endpoints = []
    source = tmp_path / "data.csv"
    frame = pd.DataFrame({"smiles": ["C", "O", "N", "CC"], "activity": [0, 1, 1, 0]})
    frame.to_csv(source, index=False)

    class Training:
        def backend_mapping(self):
            return {
                name: SimpleNamespace(is_available=lambda: True)
                for name in ("chemprop", "lightgbm", "tabicl")
            }

        def train_qsar_model(self, *, request, **kwargs):
            seed_records.append(request.validation.seed)
            first = request.backend.name == "lightgbm"
            score = scores[0 if first else 1]
            if first:
                assert request.tuning.objective.model_dump() == {
                    "metric": metric,
                    "direction": "minimize" if metric in {"rmse", "mae"} else "maximize",
                    "subset": "all",
                }
            else:
                assert request.tuning.objective is None
            prepared = tmp_path / f"{request.backend.name}.csv"
            table = frame.assign(__qsar_row_id=range(len(frame)))
            if not first and cohort == "dropped_row":
                table = table.iloc[1:]
            table.to_csv(prepared, index=False)
            positions = [1, 2] if first else [2, 1]
            if not first and cohort == "changed_assignment":
                positions = [0, 2]
            payload = [] if not first and cohort == "missing_assignment" else [{"val": positions}]
            assert request.scorecard_presentation.metric == metric
            if task == "regression":
                assert request.unit == "logS" and request.absolute_error_tolerance == 0.0
            # The tuned holdout refit emits test metrics; its validation score
            # is retained at the top level from the original pre-refit trial.
            # Real public training compacts away the pre-refit assignment. Its
            # canonical on-disk summary preserves the original validation rows.
            summary = prepared.with_suffix(".json")
            n = 1 if not first and cohort == "partial_score_coverage" else 2
            summary.write_text(json.dumps({"selection_split_payload": payload}))
            return {
                "candidate_train_csv": str(prepared),
                "summary_path": str(summary),
                "metrics": {
                    "validation": {metric: score, "n": n},
                    "test": {metric: -999 if first else 999},
                },
                "split_results": [{"metrics": {"test": {metric: -999 if first else 999}}}],
                "training_durations": {"total_duration_seconds": 25.0 if first else 0.01},
            }

    toolkit = BenchmarkToolkit(training_toolkit=Training())

    def persist(*, candidate, endpoint, **kwargs):
        saved_endpoints.append(endpoint)
        return {"model_id": candidate["candidate_id"]}

    monkeypatch.setattr(toolkit, "_register_and_persist_candidate", persist)
    endpoint = {"unit": "logS", "absolute_error_tolerance": 0.0} if task == "regression" else {}
    selection = toolkit.benchmark_qsar_models(
        train_csv=str(source),
        request={
            "selection_metric": metric,
            "task_type": task,
            "target_columns": ["activity"],
            "validation": {"kind": "holdout"},
            "backends": ["lightgbm", "tabicl"],
            "include_candidate_variants": False,
            "scorecard_presentation": {
                "audience": "guided",
                "metric": metric,
                "snapshot_id": "a" * 64,
            },
            **endpoint,
        },
        output_dir=str(tmp_path),
        agent=_fake_agent(),
    )
    assert seed_records == [selection["campaign_seed_policy"]["campaign_seed"]] * 2
    assert all(e["scorecard_presentation"]["metric"] == metric for e in saved_endpoints)
    assert (
        selection["best_overall_candidate"]
        == selection["recommended_candidate_for_followup"]
        == winner
    )
    assert selection["selection_partition"] == "validation"
    assert selection["selection_direction"] == (
        "minimize" if metric in {"rmse", "mae"} else "maximize"
    )
    assert selection["selection_metric"] == metric
    status = "selected" if winner else ("tied" if scores[0] is not None else "unavailable")
    assert selection["selection_status"] == (status if cohort == "matched" else "incomparable")
    if cohort in {"changed_assignment", "dropped_row"}:
        assert selection["selection_comparability"] == "different_validation_rows"
        assert "different validation rows" in Path(selection["report_path"]).read_text()
    elif cohort in {"missing_assignment", "partial_score_coverage"}:
        assert selection["selection_comparability"] == "unverified_validation_rows"
    elif winner:
        assert selection["selection_comparability"] == "verified"
    if winner:
        assert selection["leaderboard"][0]["candidate_id"] == winner
    assert (
        json.loads(Path(selection["summary_path"]).read_text())[
            "recommended_candidate_for_followup"
        ]
        == winner
    )


def test_validation_score_requires_every_fold_and_ignores_primary_summary():
    from cs_copilot.tools.prediction.benchmark_toolkit import _validation_score

    run = {
        "metrics": {"validation": {"mae": -99}},
        "split_results": [
            {"metrics": {"validation": {"mae": 0.0}}},
            {"selection_validation": {"metrics": {"all": {"mae": 4.0}}}},
        ],
    }
    assert _validation_score(run, "mae", 2)["selection_score"] == 2.0
    run["split_results"][1] = {"metrics": {"test": {"mae": 1.0}, "train": {"mae": 0.1}}}
    assert _validation_score(run, "mae", 2)["selection_score"] is None


@pytest.mark.parametrize(
    "task,targets,kwargs",
    [
        ("classification", ["Y"], {"selection_metric": "mae"}),
        ("regression", ["Y"], {"selection_metric": "f1_macro"}),
        ("regression", ["Y"], {"absolute_error_tolerance": float("inf")}),
        ("classification", ["Y"], {"absolute_error_tolerance": 1.0}),
        ("regression", ["Y", "Z"], {"absolute_error_tolerance": 0.1}),
    ],
)
def test_benchmark_rejects_incompatible_endpoint(task, targets, kwargs):
    with pytest.raises(ValueError):
        QsariaBenchmarkRequest(task_type=task, target_columns=targets, **kwargs)


def test_validation_fingerprint_checks_actual_fold_membership_and_legacy_row_sequence(tmp_path):
    from cs_copilot.tools.prediction.benchmark_toolkit import _validation_rows_digest

    source = tmp_path / "input.csv"
    prepared = tmp_path / "features.csv"
    data = pd.DataFrame({"SMI": ["C", "N", "O", "CC"], "Y": [0.1, None, 0.3, 0.4]})
    data.to_csv(source, index=False)
    data.rename(columns={"SMI": "smiles"}).to_csv(prepared, index=False)

    def digest(backend, path, folds):
        split_results = []
        for i, indices in enumerate(folds):
            split_path = tmp_path / f"split_{i}.json"
            split_path.write_text(json.dumps([{"val": indices}]))
            split_results.append({"splits_path": str(split_path)})
        return _validation_rows_digest(
            {
                "candidate_train_csv": str(path),
                "backend_name": backend,
                "split_results": split_results,
            },
            expected=2,
            sample_counts=[1, 1],
            train_csv=str(source),
            smiles_column="SMI",
            target_columns=["Y"],
            task_type="regression",
        )

    graph = digest("chemprop", source, [[2], [3]])
    assert graph is not None
    # TabICL first removes the row whose target is missing. Positions 1 and 2
    # in its filtered matrix correspond to original source rows 2 and 3.
    assert digest("tabicl", prepared, [[1], [2]]) == graph
    assert digest("tabicl", prepared, [[2], [1]]) != graph
    data.iloc[::-1].rename(columns={"SMI": "smiles"}).to_csv(prepared, index=False)
    assert digest("tabicl", prepared, [[1], [2]]) is None


@pytest.mark.parametrize("selection_metric", ["mae", None])
@pytest.mark.parametrize(
    "validation",
    [
        {"kind": "full_train"},
        {"kind": "holdout", "split_sizes": [0.8, 0.2]},
        {"kind": "repeated_holdout", "split_sizes": [0.8, 0.2], "n_repeats": 2},
    ],
)
def test_no_development_benchmark_stops_before_compute(tmp_path, validation, selection_metric):
    output = tmp_path / "campaign"
    # A plain sentinel has no model or resource APIs. No compute should start.
    toolkit = BenchmarkToolkit(training_toolkit=object())
    with pytest.raises(ValueError, match="no development validation rows.*training request"):
        toolkit.benchmark_qsar_models(
            train_csv="unused.csv",
            output_dir=str(output),
            agent=_fake_agent(),
            request={
                "task_type": "regression",
                "target_columns": ["Y"],
                "validation": validation,
                "selection_metric": selection_metric,
            },
        )
    assert not output.exists()
