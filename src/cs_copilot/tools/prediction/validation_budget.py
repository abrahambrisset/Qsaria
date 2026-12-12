"""Estimate model-fitting work before resolving features or reading endpoint values."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import TypeAdapter

from .hyperparameter_tuning import default_tuning_parameter_names
from .qsar_contracts import (
    CHEMELEON_HEAD_PARAMETERS,
    DEFAULT_NESTED_SEARCH_TRIALS,
    CrossValidation,
    FullTrainValidation,
    HoldoutValidation,
    NestedCVValidation,
    QsariaTrainingRequest,
    RepeatedHoldoutValidation,
    SklearnConfig,
    StandardQsarValidation,
    ValidationConfig,
    sklearn_tuning_parameters,
)


def estimate_validation_budget(
    validation: ValidationConfig | Mapping[str, Any],
    *,
    candidate_count: int | None = None,
    final_refit: bool | None = None,
    backend_name: str | None = None,
) -> dict[str, Any]:
    """Count planned candidate/fold evaluations for one backend and representation.

    An unknown candidate budget stays symbolic. For legacy backends these are
    core fit equivalents; their additional refits depend on the execution path.
    """
    if candidate_count is not None and (type(candidate_count) is not int or candidate_count < 1):
        raise ValueError("candidate_count must be a positive integer.")
    if final_refit is not None and not isinstance(final_refit, bool):
        raise ValueError("final_refit must be a boolean when specified.")
    if isinstance(validation, Mapping):
        validation = TypeAdapter(ValidationConfig).validate_python(validation)
    kind = validation.kind
    if final_refit and kind not in {"cross_validation", "full_train"}:
        raise ValueError(f"{kind} has no optional final development refit.")
    if kind == "full_train" and final_refit is False:
        raise ValueError("full_train is itself a final fit.")
    split_family = getattr(
        validation, "split_family", "random" if kind == "standard_qsar" else None
    )
    test_only = kind in {"holdout", "repeated_holdout"} and len(validation.split_sizes) == 2
    if kind == "full_train" or test_only:
        if candidate_count not in {None, 1}:
            raise ValueError("Without a validation partition only one fixed configuration can run.")
        candidate_count = 1

    evaluation_splits = 1
    inner_folds = 0
    outer_refits = 0
    final_refits = 0
    assumptions = (
        "Core fit equivalents per backend and representation. Backend-specific selection refits, "
        "outlier variants and ensemble members can add work."
    )
    if kind == "nested_cv":
        evaluation_splits = validation.n_outer_folds
        inner_folds = validation.n_inner_folds
        outer_refits = evaluation_splits
        formula = f"{evaluation_splits} × ({inner_folds} × C + 1)"
        guidance = (
            "Choose settings on inner folds. Score each outer fold once after refitting on its "
            "outer training rows. To reduce cost, fix a configuration or lower the inner search "
            "budget. A separate full-data deployment fit is optional after assessment."
        )
        assumptions = "One inner fit per candidate and fold, plus one winner refit per outer fold."
    elif kind == "cross_validation":
        evaluation_splits = validation.n_folds * validation.n_repeats
        final_refits = int(validation.final_refit if final_refit is None else final_refit)
        formula = f"{validation.n_folds} × {validation.n_repeats} × C"
        if final_refits:
            formula += " + 1"
        guidance = (
            "Each repeat validates every development row once. When tuning on these folds, "
            "use a reserved test set or nested CV to assess the selected procedure."
        )
    elif kind == "full_train":
        evaluation_splits = 0
        final_refits = 1
        formula = "1"
        guidance = (
            "Fit a previously selected configuration on all available training rows. "
            "An independent labeled dataset is required to measure prediction error."
        )
    elif kind == "repeated_holdout":
        evaluation_splits = validation.n_repeats
        formula = f"{evaluation_splits} × C"
        guidance = (
            "Repeat the split to see how scores vary with row assignment. "
            "Some molecules may be evaluated more than once and others never."
        )
    else:
        formula = "C"
        guidance = (
            "A single split is inexpensive for screening. Its score depends on one assignment. "
            "Keep test labels out of model and representation selection."
        )

    if test_only:
        guidance += " The two-way split evaluates a fixed configuration on the test partition."
    if backend_name == "sklearn":
        assumptions = (
            "Counts pipeline.fit calls. Forest trees and SVC's internal probability calibration "
            "add work within each call."
        )
        if kind in {"standard_qsar", "holdout", "repeated_holdout"} and not test_only:
            final_refits = evaluation_splits
            formula = "C + 1" if evaluation_splits == 1 else f"{evaluation_splits} × (C + 1)"
            assumptions += (
                " Each split refits the selected configuration on training and validation rows."
            )
    if split_family == "random":
        guidance += " Random splitting can place close analogues in both partitions."
    elif split_family == "scaffold":
        guidance += (
            " Scaffold splitting holds whole chemical cores together to assess new series. "
            "Check that enough distinct scaffolds remain in every training partition."
        )
    elif split_family == "cluster":
        guidance += " Cluster splitting assesses transfer between chemical similarity groups."

    fits_per_candidate = evaluation_splits * (inner_folds or 1)
    candidate_fits = None if candidate_count is None else fits_per_candidate * candidate_count
    estimated_fits = (
        None if candidate_fits is None else candidate_fits + outer_refits + final_refits
    )
    return {
        "kind": kind,
        "split_family": split_family,
        "candidate_count": candidate_count,
        "evaluation_splits": evaluation_splits,
        "inner_folds": inner_folds,
        "candidate_fits": candidate_fits,
        "outer_refits": outer_refits,
        "final_refits": final_refits,
        "estimated_fits": estimated_fits,
        "fits_per_candidate": fits_per_candidate,
        "formula": formula,
        "guidance": guidance,
        "assumptions": assumptions,
    }


def list_catalog(trials: int | None = None) -> list[dict[str, Any]]:
    """Compare representative native strategies at the same candidate budget."""
    repeated = RepeatedHoldoutValidation()
    ordinary = CrossValidation()
    nested = NestedCVValidation()
    examples = (
        (StandardQsarValidation(), "Random 80/10/10"),
        (HoldoutValidation(split_family="scaffold"), "Scaffold 80/10/10"),
        (
            HoldoutValidation(split_family="scaffold", split_sizes=[0.8, 0.2]),
            "Scaffold 80/20, fixed",
        ),
        (repeated, f"{repeated.n_repeats} random 80/10/10 splits"),
        (ordinary, f"{ordinary.n_folds} random folds + final fit"),
        (nested, f"{nested.n_outer_folds} outer × {nested.n_inner_folds} inner scaffold folds"),
        (FullTrainValidation(), "All training rows, fixed"),
    )
    rows = []
    for validation, design in examples:
        fixed_only = (
            validation.kind == "full_train" or len(getattr(validation, "split_sizes", [])) == 2
        )
        estimate = estimate_validation_budget(
            validation, candidate_count=1 if fixed_only else trials
        )
        rows.append(
            {**estimate, "validation": validation.model_dump(mode="json"), "design": design}
        )
    return rows


def add_representation_budget(estimate: dict[str, Any], representations: Sequence[str]) -> None:
    """Describe work shared across fits, without reading the dataset or loading an encoder."""
    sizes = {"mordred_2d": (1613, 8), "chemeleon_frozen": (2048, 4)}
    unique = dict.fromkeys(representations)
    if "molecular_graph" in unique:
        from .qsar_training_policy import describe_compute_environment

        environment = describe_compute_environment()
        estimate["gpu_available"] = environment.get("gpu_available")
        if estimate["gpu_available"] is not None:
            estimate["assumptions"] += (
                " A CUDA GPU was detected on the preview host."
                if estimate["gpu_available"]
                else " No CUDA GPU was detected on the preview host."
            )
    tables = [name for name in unique if name in sizes]
    if tables:
        estimate["feature_generation"] = [
            {
                "representation_name": name,
                "estimated_columns": sizes[name][0],
                "raw_bytes_per_row": sizes[name][0] * sizes[name][1],
            }
            for name in tables
        ]
        footprints = ", ".join(
            f"{row['representation_name']} ~{row['raw_bytes_per_row']:,} bytes"
            for row in estimate["feature_generation"]
        )
        estimate["assumptions"] += (
            " Generate one reusable table per requested advanced representation. "
            f"Estimated raw values per molecule with locked versions ({footprints}). "
            "Allow extra memory for preprocessing and fitting."
        )


def training_budget(request: QsariaTrainingRequest) -> dict[str, Any]:
    """Resolve the trial budget for a validated single-model training request."""
    candidates = 1
    if request.tuning.enabled:
        parameters = request.tuning.parameters
        if parameters is None:
            if isinstance(request.backend, SklearnConfig):
                parameters = sklearn_tuning_parameters(
                    request.backend.estimator, request.task_type, request.backend.kernel
                )
            elif request.validation.kind == "nested_cv" and request.backend.name == "chemprop":
                parameters = CHEMELEON_HEAD_PARAMETERS
            else:
                parameters = default_tuning_parameter_names(
                    request.backend.name, request.tuning.engine
                )
        pinned = request.backend.model_dump(exclude_unset=True, exclude_none=True)
        if any(parameter not in pinned for parameter in parameters):
            candidates = request.tuning.n_trials
    estimate = estimate_validation_budget(
        request.validation, candidate_count=candidates, backend_name=request.backend.name
    )
    if request.representation.kind == "generated":
        add_representation_budget(estimate, [request.representation.name])
    elif request.backend.name == "chemprop":
        add_representation_budget(estimate, ["molecular_graph"])
    if request.backend.name == "chemprop" and request.validation.kind == "nested_cv":
        estimate["epochs_per_fit"] = request.backend.epochs
        estimate["assumptions"] += (
            f" Each graph fit starts from a fresh {request.backend.foundation_model or 'Chemprop'} "
            f"initialization and trains for {request.backend.epochs} "
            f"{'epoch' if request.backend.epochs == 1 else 'epochs'}."
        )
    if isinstance(request.backend, SklearnConfig) and request.backend.clip_to_training_range:
        estimate["assumptions"] += " Each fit bounds new features to its own training range."
    return estimate


def render_validation_budget(estimate: Mapping[str, Any]) -> str:
    """Explain a symbolic or request-bound estimate without assuming machine speed."""
    if "candidate_budgets" in estimate:
        rows = estimate["candidate_budgets"]
        lines = [
            f"Planned campaign budget across {len(rows)} candidates is {estimate['campaign_estimated_fits']} fits.",
        ]
        for row in rows:
            if row.get("member_ids"):
                weighting = (
                    "Weights are learned on inner folds"
                    if row.get("weighting") == "inner_cv"
                    else "Weights are equal"
                )
                lines.append(
                    f"{row['candidate_id']} uses 0 additional fits. {weighting}. "
                    f"{row['aggregation_strategy']} reuses outer-fold predictions from {', '.join(row['member_ids'])}."
                )
            else:
                lines.append(
                    f"{row['candidate_id']}: {row['estimated_fits']} fits ({row['formula']}, C = {row['candidate_count']})."
                )
        lines.extend([estimate["assumptions"], estimate["guidance"]])
        return "\n".join(lines)
    count = estimate["candidate_count"]
    total = estimate["estimated_fits"]
    formula = estimate["formula"]
    if count is None:
        fixed = estimate["fits_per_candidate"] + estimate["outer_refits"] + estimate["final_refits"]
        headline = (
            f"Fit budget per representation uses {formula}, where C is the number of candidate "
            f"configurations. With one fixed configuration the core fit count is {fixed}."
        )
        if estimate["kind"] == "nested_cv":
            default_fits = (
                fixed + (DEFAULT_NESTED_SEARCH_TRIALS - 1) * estimate["fits_per_candidate"]
            )
            headline += (
                f" The default nested search uses {DEFAULT_NESTED_SEARCH_TRIALS} trials "
                f"and would require {default_fits} fits with these folds."
            )
    elif estimate["kind"] == "full_train":
        headline = (
            "Fit budget per representation is one final training fit and zero evaluation fits."
        )
    else:
        headline = (
            f"Fit budget per representation is {total} {'fit' if total == 1 else 'fits'} "
            f"({formula}, with C = {count})."
        )
    lines = [headline, estimate["assumptions"], estimate["guidance"]]
    if estimate.get("campaign_estimated_fits") is not None:
        representations = estimate["representations"]
        size = representations if isinstance(representations, int) else len(representations)
        lines.append(
            f"Campaign budget across {size} {'representation' if size == 1 else 'representations'} "
            f"is {estimate['campaign_estimated_fits']} fits."
        )
    return "\n".join(lines)
