import pandas as pd
import pytest

from cs_copilot.tools.prediction.modeling_protocol import (
    render_protocol,
    replay_protocol,
    resolve_protocol,
)
from cs_copilot.tools.prediction.protocol_execution import (
    bind_benchmark_request,
    bind_training_request,
    prepare_protocol_request,
    preview_modeling_protocol,
)
from cs_copilot.tools.prediction.qsar_contracts import (
    QsariaTrainingRequest,
    canonical_validation_strategy,
)
from cs_copilot.tools.prediction.qsar_splitters import build_qsar_split_payload
from cs_copilot.tools.prediction.qsar_validation_strategy import resolve_validation_strategy


def solubility_protocol():
    return resolve_protocol(
        {
            "question": "What is the solubility of a new scaffold?",
            "endpoint": "logS",
            "task_type": "regression",
            "unit": "log10(mol/L)",
            "deployment": "new scaffolds",
            "metric": "mae",
            "validation": {"kind": "holdout", "split_family": "scaffold", "seed": 42},
            "tolerance": 0.5,
        }
    )


def test_sklearn_protocol_freezes_selection_metric_and_previews_its_refit():
    fields = solubility_protocol().protocol.model_dump(mode="json")
    request = {
        "backend": {"name": "sklearn", "estimator": "svm", "kernel": "linear"},
        "representation": {"kind": "generated"},
        "tuning": {"parameters": ["C"], "n_trials": 3},
    }
    plan = preview_modeling_protocol(fields, request=request)
    assert plan["request"]["tuning"]["objective"] == {
        "metric": "mae",
        "direction": "minimize",
        "subset": "all",
    }
    assert plan["budget"]["estimated_fits"] == 4
    replayed = prepare_protocol_request(plan["snapshot"], request=request)
    assert replayed == plan["request"]
    assert replayed["backend"] == request["backend"]


def test_bound_protocol_preserves_user_backend_overrides_through_json_roundtrip():
    snapshot = solubility_protocol()
    original = {
        "task_type": "regression",
        "target_columns": ["logS"],
        "backend": {"name": "lightgbm", "min_child_samples": 7},
        "representation": {"kind": "generated"},
    }
    direct = bind_training_request(snapshot, QsariaTrainingRequest.model_validate(original))
    payload = prepare_protocol_request(snapshot.model_dump(mode="json"), original)
    bound = QsariaTrainingRequest.model_validate(payload)
    assert direct == bound
    assert bound.validation.split_family == "scaffold"
    assert bound.validation.seed == 42
    assert bound.tuning.objective.model_dump() == {
        "metric": "mae",
        "direction": "minimize",
        "subset": "all",
    }
    assert bound.backend.model_fields_set == {"name", "min_child_samples"}
    assert bound.absolute_error_tolerance == 0.5
    assert bound.unit == "log10(mol/L)"


def test_benchmark_selection_and_training_guard_match_the_protocol():
    snapshot = solubility_protocol()
    request = bind_benchmark_request(snapshot, {"backends": ["lightgbm"]})
    assert request.selection_metric == "mae"
    assert request.validation.split_family == "scaffold"
    assert request.absolute_error_tolerance == 0.5
    with pytest.raises(ValueError, match="endpoint and task"):
        bind_benchmark_request(snapshot, {"target_columns": ["pIC50"]})


def test_nested_budget_uses_executable_request_and_benchmark_representations():
    fields = solubility_protocol().protocol.model_dump(mode="json")
    fields["validation"] = {"kind": "nested_cv", "n_outer_folds": 3, "n_inner_folds": 2}
    fixed = {"backend": {"name": "lightgbm"}, "representation": {"kind": "generated"}}
    request = {**fixed, "tuning": {"n_trials": 4}}
    plan = preview_modeling_protocol(fields, request=request)
    assert plan["request"]["tuning"]["n_trials"] == 4
    assert plan["budget"]["estimated_fits"] == 27
    assert "27" in plan["preview"]
    for training in (
        fixed,
        QsariaTrainingRequest.model_validate(
            {**fixed, "task_type": "regression", "target_columns": ["logS"]}
        ),
    ):
        bound = bind_training_request(resolve_protocol(fields), training)
        assert bound.tuning.n_trials == 5
    explicit = preview_modeling_protocol(fields, request={**fixed, "tuning": {"n_trials": 50}})
    assert explicit["budget"]["estimated_fits"] == 303
    fixed["tuning"] = {"enabled": False}
    assert preview_modeling_protocol(fields, request=fixed)["budget"]["estimated_fits"] == 9
    generic = preview_modeling_protocol(fields)
    assert generic["budget"]["estimated_fits"] is None
    assert generic["snapshot"] == plan["snapshot"]

    campaign = {"backends": ["lightgbm", "tabicl"], "nested_search_trials": 4}
    budget = preview_modeling_protocol(fields, request=campaign, benchmark=True)["budget"]
    assert budget["estimated_fits"] == 27
    assert budget["excluded_backends"] == ["tabicl"]
    assert budget["representations"] == ["rdkit_all", "morgan_only", "morgan_count_only"]
    assert budget["campaign_estimated_fits"] == 81
    campaign.update(include_candidate_variants=False)
    campaign.pop("nested_search_trials")
    budget = preview_modeling_protocol(fields, request=campaign, benchmark=True)["budget"]
    assert budget["campaign_estimated_fits"] == 33


@pytest.mark.parametrize(
    "validation",
    [{"kind": "full_train"}, {"kind": "holdout", "split_sizes": [0.8, 0.2]}],
)
def test_binding_disables_only_omitted_validation_dependent_stages(validation):
    fields = solubility_protocol().protocol.model_dump(mode="json")
    snapshot = resolve_protocol({**fields, "validation": validation})
    request = {"backend": {"name": "lightgbm"}, "representation": {"kind": "generated"}}
    bound = bind_training_request(snapshot, request)
    assert not bound.tuning.enabled
    assert not bound.outlier_analysis.enabled
    with pytest.raises(ValueError, match="requires a validation subset"):
        bind_training_request(snapshot, {**request, "tuning": {"enabled": True}})


@pytest.mark.parametrize(
    "validation,expected_seed",
    [
        ({"kind": "standard_qsar"}, 42),
        ({"kind": "holdout", "split_family": "random", "seed": 1}, 1),
        ({"kind": "holdout", "split_family": "scaffold", "seed": 2_147_483_647}, 2_147_483_647),
    ],
)
def test_native_split_matches_preview_across_training_and_campaign(validation, expected_seed):
    fields = solubility_protocol().protocol.model_dump(mode="json")
    snapshot = resolve_protocol({**fields, "validation": validation})
    assert f"seed {expected_seed}." in render_protocol(snapshot)
    replay = replay_protocol(snapshot.model_dump_json())
    training = bind_training_request(
        replay, {"backend": {"name": "lightgbm"}, "representation": {"kind": "generated"}}
    )
    benchmark = bind_benchmark_request(replay, {"backends": ["lightgbm"]})
    rows = pd.DataFrame({"smiles": ["c1ccccc1", "c1ccncc1", "C1CCCCC1", "C1CCNC1"] * 8})
    outcomes = []
    for request, mode in [
        (training, "generated_per_run"),
        (benchmark, "generated_per_benchmark_campaign"),
    ]:
        policy = resolve_validation_strategy(
            requested_protocol="standard_qsar",
            validation_strategy=canonical_validation_strategy(request.validation),
            training_profile="local_light",
            base_seed=request.validation.seed,
            seed_policy_mode=mode,
        )
        run = policy["split_runs"][0]
        assert run["seed"] == expected_seed
        split = build_qsar_split_payload(
            df=rows,
            split_type=run["backend_split_type"],
            split_sizes=run["split_sizes"],
            random_state=run["seed"],
            smiles_column="smiles",
        )[0]
        assert split["metadata"]["random_state"] == expected_seed
        outcomes.append(split)
    assert outcomes[0] == outcomes[1]


@pytest.mark.parametrize(
    "validation",
    [
        {"kind": "full_train"},
        {"kind": "holdout", "split_sizes": [0.8, 0.2]},
        {"kind": "repeated_holdout", "split_sizes": [0.8, 0.2], "n_repeats": 2},
    ],
)
def test_benchmark_preview_requires_development_rows_even_without_request(validation):
    from cs_copilot.tools.prediction.protocol_execution import preview_protocol_snapshot

    fields = solubility_protocol().protocol.model_dump(
        include={"question", "endpoint", "task_type", "unit", "metric", "deployment"}
    )
    fields["validation"] = validation
    snapshot = resolve_protocol(fields)
    assert "preview" in preview_protocol_snapshot(snapshot)
    for request in (None, {}):
        with pytest.raises(ValueError, match="no development validation rows.*three-way holdout"):
            preview_protocol_snapshot(snapshot, request, benchmark=True)
