"""Protocol preview, replay, and scientific dispatch at the public MCP boundary."""

import asyncio

import pytest

from cs_copilot.mcp.errors import MCPToolError
from cs_copilot.mcp.qsaria.adapter import apply_experiment_protocol, build_qsaria_tool
from cs_copilot.mcp.qsaria.experiments import ExperimentManager
from cs_copilot.mcp.qsaria.facade import ExperimentFacade
from cs_copilot.mcp.tool_specs.qsaria import SPECS
from cs_copilot.tools.prediction.qsar_contracts import LightGBMTrainingRequest


def _fields():
    return {
        "question": "Estimate aqueous solubility",
        "endpoint": "logS",
        "unit": "log(mol/L)",
        "task_type": "regression",
        "deployment": "new scaffolds",
        "validation": {"kind": "holdout", "split_family": "scaffold"},
        "tolerance": 0.5,
    }


def test_preview_revision_freezes_the_accepted_snapshot(tmp_path, monkeypatch):
    facade = ExperimentFacade(ExperimentManager(tmp_path))
    practice = {
        "rule_id": "lab-solubility",
        "scope": {"endpoint": "logS"},
        "settings": {"metric": "mae"},
        "rationale": "Our instrument budget is expressed as absolute error.",
    }
    lookup = []
    monkeypatch.setattr(
        "cs_copilot.tools.prediction.protocol_literature.search_papers",
        lambda query, limit: lookup.append(query) or {"papers": []},
    )
    draft = facade.preview_protocol(_fields(), practices=[practice])["snapshot"]
    updated = facade.preview_protocol({"audience": "guided"}, previous_snapshot=draft)["snapshot"]
    assert updated["parent_snapshot_id"] == draft["snapshot_id"]
    assert updated["protocol"]["metric"] == "mae"
    assert facade.list() == []
    created = facade.create("Estimate solubility", protocol=updated)
    reopened = ExperimentFacade(ExperimentManager(tmp_path))
    assert reopened.open(created["experiment_id"])["modeling_protocol"] == updated
    report = reopened.report_build_context(created["experiment_id"])
    assert report["experiment"]["modeling_protocol"] == updated
    assert "mae" in report["protocol_summary"]
    assert lookup == []
    assert facade.search_protocol_papers("aqueous solubility", limit=3) == {"papers": []}
    assert lookup == ["aqueous solubility"]


def test_conflicting_request_does_not_change_experiment(tmp_path):
    facade = ExperimentFacade(ExperimentManager(tmp_path))
    state = facade.create("Solubility", protocol=_fields())
    spec = next(s for s in SPECS if s.method == "train_lightgbm_model")

    class Recorder:
        def train_lightgbm_model(
            self, train_csv, request: LightGBMTrainingRequest, output_dir, bundle_dir
        ):
            return {"used": LightGBMTrainingRequest.model_validate(request).model_dump(mode="json")}

    tool = build_qsaria_tool(spec, Recorder(), facade.manager)
    args = {"experiment_id": state["experiment_id"], "train_csv": str(tmp_path / "data.csv")}
    (tmp_path / "data.csv").write_text("smiles,logS\nCC,0\n")
    with pytest.raises(MCPToolError, match="endpoint"):
        asyncio.run(tool(**args, request={"task_type": "regression", "target_columns": ["other"]}))
    assert facade.get_state(state["experiment_id"]) == state
    result = asyncio.run(
        tool(**args, request={"target_columns": ["logS"], "task_type": "regression"})
    )
    effective = result["used"]
    assert effective["validation"]["split_family"] == "scaffold"
    assert effective["unit"] == _fields()["unit"]
    assert effective["absolute_error_tolerance"] == 0.5
    assert (
        effective["scorecard_presentation"]["snapshot_id"]
        == state["modeling_protocol"]["snapshot_id"]
    )


def test_explicit_protocol_controls_benchmark_and_external_scoring(tmp_path):
    facade = ExperimentFacade(ExperimentManager(tmp_path))
    plan = facade.preview_protocol(
        {**_fields(), "metric": "mae"},
        request={
            "backend": {"name": "lightgbm"},
            "representation": {"kind": "generated", "name": "rdkit_all"},
            "tuning": {"enabled": False},
        },
    )
    assert plan["request"]["backend"] == {"name": "lightgbm"}
    assert plan["request"]["tuning"]["enabled"] is False
    assert plan["request"]["validation"]["split_family"] == "scaffold"
    state = facade.create("Solubility", protocol=plan["snapshot"])
    from_snapshot = facade.preview_protocol(
        {}, previous_snapshot=state["modeling_protocol"], request={}, benchmark=True
    )
    assert from_snapshot["snapshot"] == plan["snapshot"]
    score_call = {"request": {"target_columns": ["logS"], "task_type": "regression"}}
    benchmark = next(s for s in SPECS if s.method == "benchmark_qsar_models")
    apply_experiment_protocol(benchmark, state, score_call)
    assert score_call["request"] == from_snapshot["request"]
    assert score_call["request"]["selection_metric"] == "mae"
    inference = next(s for s in SPECS if s.method == "evaluate_model_on_dataset")
    eval_args = {}
    apply_experiment_protocol(inference, state, eval_args)
    assert eval_args["absolute_error_tolerance"] == 0.5
    assert eval_args["target_columns"] == ["logS"]
    assert eval_args["protocol_endpoint"] == "logS"
    assert eval_args["protocol_task_type"] == "regression"
    assert eval_args["unit"] == _fields()["unit"]
    assert eval_args["scorecard_presentation"]["metric"] == "mae"
    with pytest.raises(ValueError, match="endpoint"):
        apply_experiment_protocol(inference, state, {"target_columns": ["logP"]})


def test_tampered_or_unspecified_protocol_cannot_be_frozen(tmp_path):
    facade = ExperimentFacade(ExperimentManager(tmp_path))
    snapshot = facade.preview_protocol(_fields())["snapshot"]
    snapshot["protocol"]["endpoint"] = "edited"
    with pytest.raises(ValueError):
        facade.create("Solubility", protocol=snapshot)
    with pytest.raises(ValueError, match="protocol is required"):
        facade.create("Solubility", practices=[{"rule_id": "lab"}])
    assert facade.list() == []


def test_nested_preview_and_request_replay_match_worker_settings(tmp_path):
    facade = ExperimentFacade(ExperimentManager(tmp_path))
    fields = {
        **_fields(),
        "validation": {"kind": "nested_cv", "n_outer_folds": 3, "n_inner_folds": 2},
    }
    request = {
        "backend": {"name": "lightgbm"},
        "representation": {"kind": "generated"},
        "tuning": {"n_trials": 4},
    }
    preview = facade.preview_protocol(fields, request=request)
    assert preview["budget"]["estimated_fits"] == 27
    assert "27" in preview["preview"]
    experiment = facade.create("Evaluate solubility", protocol=preview["snapshot"])
    reopened = facade.preview_protocol(
        {}, previous_snapshot=experiment["modeling_protocol"], request=request
    )
    assert reopened == preview
    tool = next(s for s in SPECS if s.method == "train_lightgbm_model")
    # The stdio server hands a typed object to the synchronous adapter. A detached
    # worker receives its JSON representation and replays the same frozen protocol.
    for argument in (
        LightGBMTrainingRequest.model_validate(preview["request"]),
        preview["request"],
    ):
        arguments = {"request": argument}
        apply_experiment_protocol(tool, experiment, arguments)
        assert arguments["request"] == preview["request"]


@pytest.mark.parametrize("clip", [False, True])
def test_sklearn_ridge_runs_through_the_protocol_training_tool(tmp_path, monkeypatch, clip):
    from pathlib import Path
    from zipfile import ZipFile

    from cs_copilot.tools.prediction.qsar_training_toolkit import QSARTrainingToolkit

    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("QSARIA_MCP_ALLOWED_INPUT_ROOTS", str(tmp_path))
    dataset = tmp_path / "solubility.csv"
    dataset.write_text(
        "smiles,descriptor,logS\n" + "".join(f"CC,{i},{-0.1 * i}\n" for i in range(40))
    )
    fields = {**_fields(), "validation": {"kind": "holdout", "split_family": "random"}}
    facade = ExperimentFacade(ExperimentManager(tmp_path))
    preview = facade.preview_protocol(
        fields,
        request={
            "backend": {
                "name": "sklearn",
                "estimator": "ridge",
                "alpha": 1.0,
                "clip_to_training_range": clip,
            },
            "representation": {"kind": "precomputed", "feature_columns": ["descriptor"]},
            "tuning": {"enabled": False},
        },
    )
    experiment = facade.create("Fit a fixed ridge model", protocol=preview["snapshot"])
    spec = next(s for s in SPECS if s.method == "train_qsar_model")
    train = build_qsaria_tool(spec, QSARTrainingToolkit(), facade.manager)
    run = asyncio.run(
        train(
            experiment_id=experiment["experiment_id"],
            train_csv=str(dataset),
            request=preview["request"],
        )
    )

    assert run["estimator"] == "ridge"
    assert preview["budget"]["estimated_fits"] == run["n_fits"] == 2
    assert run["metrics"]["test"]["within_tolerance"] == 1
    assert run["metrics"]["test"]["n"] == 4
    registry = run["recommended_registry_payload"]
    assert registry["model_id"].startswith("sklearn_ridge_")
    assert Path(registry["model_path"]).is_file()
    assert "test interne" in run["reporting_handoff"]["evaluation_metrics_markdown"]
    assert run["reporting_handoff"]["report_facts"]["training_protocol"]["estimator"] == "ridge"
    if clip:
        assert registry["inference_profile"]["clip_to_training_range"]
        assert registry["training_data_summary"]["feature_clipping"] == run["feature_clipping"]
        assert set(run["feature_clipping"]) == {"validation", "test"}
        assert (
            run["reporting_handoff"]["report_facts"]["training_protocol"]["feature_clipping"]
            == run["feature_clipping"]
        )
    with ZipFile(run["training_bundle"]) as bundle:
        assert any(member.endswith(".pkl") for member in bundle.namelist())
