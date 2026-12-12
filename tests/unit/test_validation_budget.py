import pytest

from cs_copilot.tools.prediction.qsar_contracts import QsariaTrainingRequest
from cs_copilot.tools.prediction.validation_budget import (
    estimate_validation_budget,
    render_validation_budget,
    training_budget,
)


@pytest.mark.parametrize(
    ("validation", "count", "splits", "trials", "outer", "final", "total"),
    [
        ({"kind": "standard_qsar"}, 50, 1, 50, 0, 0, 50),
        ({"kind": "holdout", "split_family": "scaffold"}, 1, 1, 1, 0, 0, 1),
        ({"kind": "holdout", "split_sizes": [0.8, 0.2]}, None, 1, 1, 0, 0, 1),
        ({"kind": "repeated_holdout", "n_repeats": 3}, 4, 3, 12, 0, 0, 12),
        ({"kind": "cross_validation", "n_folds": 4, "n_repeats": 2}, 3, 8, 24, 0, 1, 25),
        ({"kind": "cross_validation", "final_refit": False}, 1, 5, 5, 0, 0, 5),
        ({"kind": "nested_cv"}, 1, 5, 15, 5, 0, 20),
        ({"kind": "nested_cv"}, 5, 5, 75, 5, 0, 80),
        ({"kind": "full_train"}, None, 0, 0, 0, 1, 1),
    ],
)
def test_estimate_counts_requested_fold_fits(
    validation, count, splits, trials, outer, final, total
):
    budget = estimate_validation_budget(validation, candidate_count=count)
    assert budget["evaluation_splits"] == splits
    assert budget["candidate_fits"] == trials
    assert budget["outer_refits"] == outer
    assert budget["final_refits"] == final
    assert budget["estimated_fits"] == total


def test_symbolic_nested_preview_and_compound_request_totals():
    plan = {"kind": "nested_cv", "n_outer_folds": 3, "n_inner_folds": 2}
    symbolic = estimate_validation_budget(plan)
    assert symbolic["candidate_count"] is None
    assert symbolic["estimated_fits"] is None
    assert symbolic["formula"] == "3 × (2 × C + 1)"
    preview = render_validation_budget(symbolic)
    assert "core fit count is 9" in preview
    assert "5 trials and would require 33 fits" in preview
    priced = estimate_validation_budget(plan, candidate_count=3)
    assert "21 fits" in render_validation_budget(priced)
    campaign = dict(
        priced, representations=["rdkit_all", "morgan_only"], campaign_estimated_fits=42
    )
    assert "2 representations is 42 fits" in render_validation_budget(campaign)


@pytest.mark.parametrize(
    ("backend", "tuning", "count"),
    [
        ({"name": "lightgbm"}, {}, 5),
        ({"name": "lightgbm"}, {"n_trials": 50}, 50),
        ({"name": "lightgbm"}, {"enabled": False}, 1),
        ({"name": "lightgbm"}, {"parameters": [], "n_trials": 4}, 1),
        ({"name": "lightgbm", "num_leaves": 16}, {"parameters": ["num_leaves"], "n_trials": 4}, 1),
        (
            {"name": "lightgbm", "num_leaves": 16},
            {"parameters": ["num_leaves", "learning_rate"], "n_trials": 4},
            4,
        ),
    ],
)
def test_native_training_budget_matches_search_eligibility(backend, tuning, count):
    request = QsariaTrainingRequest.model_validate(
        {
            "validation": {"kind": "nested_cv"},
            "representation": {"kind": "generated"},
            "target_columns": ["solubility"],
            "task_type": "regression",
            "backend": backend,
            "tuning": tuning,
        }
    )
    budget = training_budget(request)
    assert budget["candidate_count"] == count
    assert budget["estimated_fits"] == 5 * (3 * count + 1)


def test_ordinary_lightgbm_holdout_keeps_its_50_trial_default():
    request = QsariaTrainingRequest.model_validate(
        {
            "validation": {"kind": "holdout"},
            "representation": {"kind": "generated"},
            "target_columns": ["solubility"],
            "task_type": "regression",
            "backend": {"name": "lightgbm"},
        }
    )
    assert training_budget(request)["candidate_count"] == 50


@pytest.mark.parametrize("bad", [0, -3, True, 1.5])
def test_candidate_budget_must_be_a_positive_integer(bad):
    with pytest.raises(ValueError, match="positive integer"):
        estimate_validation_budget({"kind": "nested_cv"}, candidate_count=bad)


def test_counts_do_not_invent_unavailable_search_or_refit():
    with pytest.raises(ValueError, match="only one"):
        estimate_validation_budget(
            {"kind": "holdout", "split_sizes": [0.8, 0.2]}, candidate_count=3
        )
    with pytest.raises(ValueError, match="no optional final"):
        estimate_validation_budget({"kind": "nested_cv"}, final_refit=True)
    assert (
        estimate_validation_budget(
            {"kind": "cross_validation", "n_folds": 4, "outer_test_size": 0.2},
            candidate_count=3,
            final_refit=False,
        )["estimated_fits"]
        == 12
    )
