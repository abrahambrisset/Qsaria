"""Exercise per-outer-fold inner prediction retention and ensemble selection."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cs_copilot.tools.prediction.benchmark_toolkit import _nested_outer_score
from cs_copilot.tools.prediction.inner_ensemble import _forward_selection
from cs_copilot.tools.prediction.nested_cv import evaluate_nested_ensemble, run_nested_cv
from cs_copilot.tools.prediction.qsar_contracts import QsariaBenchmarkRequest, QsariaTrainingRequest


@pytest.mark.parametrize("metric", ["rmse", "mae", "r2"])
def test_forward_selection_can_mix_members_or_discard_them(metric):
    truth = np.arange(12, dtype=float)
    predictions = np.stack([truth + 1, truth - 3, truth - 9])
    weights, score = _forward_selection(predictions, truth, metric)
    assert weights == pytest.approx([0.75, 0.25, 0.0])
    assert score == pytest.approx(1 if metric == "r2" else 0)


def _members(tmp_path, task, metric):
    x = np.arange(72) % 6
    y = {
        "regression": x / 3.0,
        "classification": np.where(x < 3, "soluble", "insoluble"),
        "multiclass_classification": np.array(["red", "green", "blue"])[x % 3],
    }[task]
    source = tmp_path / "data.csv"
    data = pd.DataFrame({"descriptor": x, "noise": np.ones(len(x)), "target": y})
    data.to_csv(source, index=False)
    protocol = {
        "target_columns": ["target"],
        "task_type": task,
        "validation": {
            "kind": "nested_cv",
            "n_outer_folds": 3,
            "n_inner_folds": 2,
            "split_family": "random",
            "seed": 42,
        },
    }
    verified = {}
    for estimator, feature in (("random_forest", "descriptor"), ("dummy", "noise")):
        tuned = estimator == "random_forest"
        backend = {"name": "sklearn", "estimator": estimator}
        if tuned:
            backend["n_estimators"] = 10
        req = QsariaTrainingRequest(
            **protocol,
            backend=backend,
            representation={"kind": "precomputed", "feature_columns": [feature]},
            tuning={"n_trials": 2, "parameters": ["max_depth"]} if tuned else {"enabled": False},
        )
        nested = run_nested_cv(
            train_csv=str(source),
            output_dir=str(tmp_path / estimator),
            request=req,
            feature_columns=[feature],
            capture_inner_oof=True,
        )["nested_cv"]
        _, digest, frame = _nested_outer_score(
            nested, observations=data.target, metric=metric, task_type=task, folds=3
        )
        assert nested["n_fits"] == (15 if tuned else 9)
        inner = pd.read_csv(nested["inner_oof_predictions_path"])
        assert len(inner) == 2 * len(data)
        nested.update(candidate_id=estimator, outer_fold_assignment_digest=digest)
        verified[estimator] = nested, frame
    request = QsariaBenchmarkRequest(
        **protocol, backends=["sklearn"], sklearn_estimators=["random_forest", "dummy"]
    )
    return {
        "candidate": {
            "candidate_id": "mixed_ensemble",
            "member_ids": list(verified),
            "weighting": "inner_cv",
        },
        "verified_members": verified,
        "request": request,
        "validation": request.validation,
        "metric": metric,
        "folder": tmp_path / "ensemble",
    }


@pytest.mark.parametrize(
    "task,metric",
    [
        ("regression", "rmse"),
        ("classification", "f1_macro"),
        ("multiclass_classification", "balanced_accuracy"),
    ],
)
def test_weight_selection_uses_only_winning_inner_predictions(tmp_path, task, metric):
    kwargs = _members(tmp_path, task, metric)
    result = evaluate_nested_ensemble(**kwargs)
    assert result["n_fits"] == 0 and result["member_fits_reused"] == 24
    assert set(result["weights_by_outer_fold"]) == {"1", "2", "3"}
    manifest = json.loads(Path(result["fold_manifest_path"]).read_text())
    for fold in manifest["folds"]:
        assert fold["inner_rows"] == 48
        assert fold["weights"] == result["weights_by_outer_fold"][str(fold["outer_fold"])]
        assert sum(fold["weights"].values()) == pytest.approx(1.0)
    # Swap outer predictions. If the selector inspected outer performance,
    # it would prefer the opposite member.
    left, right = (frame for _, frame in kwargs["verified_members"].values())
    columns = ["y_pred", *left.filter(regex="probability").columns]
    left[columns], right[columns] = right[columns].copy(), left[columns].copy()
    repeated = evaluate_nested_ensemble(**kwargs)
    assert result["weights_by_outer_fold"] == repeated["weights_by_outer_fold"]
    if task == "regression":
        assert result["selection_score"] < repeated["selection_score"]


def test_inner_selection_rejects_stale_or_leaking_artifacts(tmp_path):
    kwargs = _members(tmp_path, "regression", "mae")
    member, outer = kwargs["verified_members"]["random_forest"]
    manifest = Path(member["fold_manifest_path"])
    inner_file = Path(member["inner_oof_predictions_path"])
    original = pd.read_csv(inner_file)
    inner_file.write_text("stale")
    with pytest.raises(ValueError, match="differ"):
        evaluate_nested_ensemble(**kwargs)
    for field, value in (
        (
            "source_row_index",
            outer[outer.outer_fold == original.outer_fold.iat[0]].source_row_index.iloc[0],
        ),
        ("inner_fold", 99),
        ("selected_trial", 888),
        ("y_true", 1088.0),
        ("y_pred", np.inf),
    ):
        inner = original.copy()
        inner.loc[0, field] = value
        inner.to_csv(inner_file, index=False)
        meta = json.loads(manifest.read_text())
        meta["inner_oof_sha256"] = hashlib.sha256(inner_file.read_bytes()).hexdigest()
        manifest.write_text(json.dumps(meta))
        with pytest.raises(ValueError, match="assignments|observations|finite"):
            evaluate_nested_ensemble(**kwargs)
