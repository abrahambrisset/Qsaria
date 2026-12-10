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
