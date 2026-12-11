import pandas as pd
import pytest
from pydantic import ValidationError

from cs_copilot.tools.prediction.backend import InvalidPredictionInputError
from cs_copilot.tools.prediction.modeling_protocol import (
    render_protocol,
    replay_protocol,
    resolve_protocol,
)
from cs_copilot.tools.prediction.qsar_contracts import (
    LightGBMTrainingRequest,
    NestedCVValidation,
    QsariaTrainingRequest,
    TuningConfig,
    canonical_validation_strategy,
)
from cs_copilot.tools.prediction.qsar_splitters import build_nested_cv_split_payloads
from cs_copilot.tools.prediction.qsar_training_toolkit import _to_unified_training_request
from cs_copilot.tools.prediction.qsar_validation_strategy import resolve_validation_strategy
from cs_copilot.tools.prediction.validation_budget import training_budget


def _assert_partition_folds(parts, n_folds, fit, holdout, rows):
    assert len(parts) == n_folds
    tested = []
    for fold in parts:
        fitting = fold[fit]
        held = fold[holdout]
        assert held and fitting
        assert set(held).isdisjoint(fitting)
        assert set(held).union(fitting) == set(rows)
        assert held == sorted(set(held))
        assert fitting == sorted(set(fitting))
        tested.extend(held)
    assert sorted(tested) == sorted(rows)


@pytest.mark.parametrize("family", ["scaffold", "random"])
def test_nested_folds_replay_absolute_source_positions_without_leakage(family):
    smiles = ["c1ccccc1", "Cc1ccccc1", "c1ccncc1", "C1CCCC1", "C1CCC1", "C1CCNC1", "C1CCCO1"]
    groups = ["phenyl", "phenyl", *smiles[2:]] * 4
    frame = pd.DataFrame({"compound": smiles * 4}, index=list(range(100, 128))[::-1])
    kwargs = {
        "n_outer_folds": 3,
        "n_inner_folds": 3,
        "split_family": family,
        "random_state": 73,
        "smiles_column": "compound",
    }
    folds = build_nested_cv_split_payloads(df=frame, **kwargs)
    assert folds == build_nested_cv_split_payloads(df=frame.reset_index(drop=True), **kwargs)
    assert folds != build_nested_cv_split_payloads(df=frame, **{**kwargs, "random_state": 81})
    assert [f["outer_fold"] for f in folds] == [1, 2, 3]
    _assert_partition_folds(folds, 3, "train", "test", range(len(frame)))
    for fold in folds:
        inner = fold["inner_folds"]
        assert [f["inner_fold"] for f in inner] == [1, 2, 3]
        _assert_partition_folds(inner, 3, "train", "val", fold["train"])
        if family == "scaffold":
            for fit, held in [
                (fold["train"], fold["test"]),
                *((f["train"], f["val"]) for f in inner),
            ]:
                assert {groups[i] for i in fit}.isdisjoint(groups[i] for i in held)


def test_nested_scaffold_handles_feasible_skew_and_rejects_too_few_groups():
    # Six groups are sufficient for 2 x 3 even when one core dwarfs all others.
    frame = pd.DataFrame(
        {"smiles": ["c1ccccc1"] * 100 + ["C1CCC1", "C1CCCC1", "C1CCCCC1", "C1CCNC1", "C1CCOC1"]}
    )
    options = {"n_outer_folds": 2, "n_inner_folds": 3, "random_state": 42}
    folds = build_nested_cv_split_payloads(df=frame, **options)
    for fold in folds:
        assert frame.iloc[fold["train"]]["smiles"].nunique() == 3
    with pytest.raises(InvalidPredictionInputError, match="inner folds"):
        build_nested_cv_split_payloads(df=frame.iloc[:-1], **options)
    with pytest.raises(InvalidPredictionInputError, match="at least 2 distinct scaffolds"):
        build_nested_cv_split_payloads(df=frame.iloc[:100], **options)
    with pytest.raises(InvalidPredictionInputError, match="SMILES column"):
        build_nested_cv_split_payloads(df=frame.drop(columns="smiles"), **options)
    with pytest.raises(InvalidPredictionInputError, match="inner folds"):
        build_nested_cv_split_payloads(df=frame.iloc[:5], split_family="random", **options)


def test_native_nested_plan_defaults_seed_and_replay():
    config = NestedCVValidation(seed=123)
    assert (
        config.n_outer_folds == 5
        and config.n_inner_folds == 3
        and config.split_family == "scaffold"
    )
    strategy = canonical_validation_strategy(config)
    policy = resolve_validation_strategy(
        requested_protocol=None, validation_strategy=strategy, training_profile="local_light"
    )
    assert policy["validation_strategy"] == strategy
    assert [f["fold_index"] for f in policy["split_runs"]] == [1, 2, 3, 4, 5]
    assert {f["seed"] for f in policy["split_runs"]} == {123}
    assert policy["aggregation"] == "outer_out_of_fold" and not policy["final_refit"]
    replay = resolve_validation_strategy(
        requested_protocol=None,
        validation_strategy=strategy,
        training_profile="local_light",
        seed_policy=policy["seed_policy"],
    )
    assert replay["split_runs"] == policy["split_runs"]
    without_seed = resolve_validation_strategy(
        requested_protocol=None,
        validation_strategy={"type": "nested_cv"},
        training_profile="local_light",
    )
    assert {f["seed"] for f in without_seed["split_runs"]} == {42}
    for invalid in (
        {"seed": 0},
        {"split_family": "cluster"},
        {"n_inner_folds": 1},
        {"n_outer_folds": 1},
    ):
        with pytest.raises(ValidationError):
            NestedCVValidation(**invalid)


@pytest.mark.parametrize(
    "tuning,expected",
    [
        (None, 5),
        ({}, 5),
        (TuningConfig(), 5),
        (TuningConfig(seed=37), 5),
        ({"n_trials": 50}, 50),
        (TuningConfig(n_trials=50), 50),
        (TuningConfig(n_trials=2), 2),
    ],
)
def test_nested_trial_default_preserves_explicit_trial_count(tuning, expected):
    fields = {
        "task_type": "regression",
        "target_columns": ["logS"],
        "validation": {"kind": "nested_cv"},
    }
    if tuning is not None:
        fields["tuning"] = tuning
    backend_request = LightGBMTrainingRequest.model_validate(fields)
    assert backend_request.tuning.n_trials == expected
    public = _to_unified_training_request(backend_request)
    assert training_budget(public)["estimated_fits"] == 5 * (3 * expected + 1)
    assert (
        QsariaTrainingRequest.model_validate_json(public.model_dump_json()).tuning.n_trials
        == expected
    )
    if isinstance(tuning, TuningConfig):
        assert public.tuning.seed == tuning.seed
    legacy = LightGBMTrainingRequest.model_validate(
        {k: v for k, v in fields.items() if k not in {"validation", "tuning"}}
    )
    assert legacy.tuning.n_trials == 50


def test_typed_nested_training_defaults_describe_the_actual_evaluation():
    fields = {
        "task_type": "regression",
        "target_columns": ["logS"],
        "validation": {"kind": "nested_cv"},
    }
    for tuning in ({"enabled": False}, {"n_trials": 2}):
        request = LightGBMTrainingRequest.model_validate({**fields, "tuning": tuning})
        assert not request.outlier_analysis.enabled
        assert request.applicability_domain.model_dump() == {"enabled": False}
        public = QsariaTrainingRequest.model_validate(request.model_dump())
        assert public.tuning.enabled is tuning.get("enabled", True)
        assert QsariaTrainingRequest.model_validate_json(public.model_dump_json()) == public
    ordinary = LightGBMTrainingRequest.model_validate(
        {**fields, "validation": {"kind": "standard_qsar"}}
    )
    assert ordinary.outlier_analysis.enabled and ordinary.applicability_domain.methods
    for changes, reason in (
        ({"target_columns": ["logS", "logP"]}, "one target"),
        (
            {"backend": {"name": "chemprop"}, "representation": {"kind": "molecular_graph"}},
            "LightGBM and scikit-learn",
        ),
        ({"backend": {"name": "lightgbm", "early_stopping_rounds": 3}}, "early_stopping_rounds"),
        ({"outlier_analysis": {"enabled": True}}, "outlier_analysis"),
        ({"activity_cliffs": {"feedback": True, "feedback_loops": 1}}, "activity-cliff"),
        ({"applicability_domain": {"methods": ["bounding_box"]}}, "applicability_domain"),
        (
            {
                "tuning": {
                    "objective": {"metric": "mae", "direction": "minimize", "subset": "in_domain"}
                }
            },
            "subset='all'",
        ),
    ):
        with pytest.raises(ValidationError, match=reason):
            QsariaTrainingRequest.model_validate(
                {
                    **fields,
                    "backend": {"name": "lightgbm"},
                    "representation": {"kind": "generated"},
                    **changes,
                }
            )


@pytest.mark.parametrize(
    "validation,description",
    [
        ({"kind": "nested_cv"}, "5 outer folds and 3 inner folds"),
        ({"kind": "full_train"}, "Fit on all rows"),
        ({"kind": "cross_validation", "n_repeats": 2, "outer_test_size": 0.15}, "15.0% test set"),
        (
            {
                "kind": "repeated_holdout",
                "split_family": "scaffold",
                "split_sizes": [0.8, 0.1, 0.1],
            },
            "Repeat the holdout 3 times",
        ),
    ],
)
def test_editable_validation_modes_preserve_snapshot_and_show_evaluation_role(
    validation, description
):
    fields = {
        "question": "What is the solubility of these compounds?",
        "endpoint": "logS",
        "unit": "logS",
        "task_type": "regression",
        "deployment": "new chemotypes",
        "validation": validation,
    }
    snapshot = resolve_protocol(fields)
    assert snapshot.protocol.validation.seed == 42
    assert replay_protocol(snapshot.model_dump_json()) == snapshot
    assert description in render_protocol(snapshot)
    if validation["kind"] == "repeated_holdout":
        with pytest.raises(TypeError):
            snapshot.protocol.validation.split_sizes[0] = 0.1
