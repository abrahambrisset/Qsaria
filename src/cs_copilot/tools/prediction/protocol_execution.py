"""Bind a reviewed protocol to the existing typed scientific entry points."""

from __future__ import annotations

from typing import Any

from .modeling_protocol import ProtocolSnapshot, render_protocol, replay_protocol, resolve_protocol
from .qsar_contracts import (
    DEFAULT_NESTED_SEARCH_TRIALS,
    DEFAULT_SKLEARN_SEARCH_TRIALS,
    QsariaBenchmarkRequest,
    QsariaTrainingRequest,
)


def _bound_fields(
    snapshot: ProtocolSnapshot, request: QsariaTrainingRequest | QsariaBenchmarkRequest | dict
) -> dict[str, Any]:
    protocol = snapshot.protocol
    # Preserve nested model fields_set. Materializing all backend defaults would
    # mark them as fixed user parameters and remove them from the HPO search.
    data = (
        dict(request)
        if isinstance(request, dict)
        else {key: getattr(request, key) for key in type(request).model_fields}
    )
    targets = data.setdefault("target_columns", [protocol.endpoint])
    if (
        targets != [protocol.endpoint]
        or data.setdefault("task_type", protocol.task_type) != protocol.task_type
    ):
        raise ValueError("The protocol endpoint and task must match the training dataset request.")
    data["validation"] = protocol.validation.model_dump(mode="json")
    data["unit"] = protocol.unit
    data["absolute_error_tolerance"] = protocol.tolerance
    data["scorecard_presentation"] = {
        "audience": protocol.audience,
        "metric": protocol.metric,
        "snapshot_id": snapshot.snapshot_id,
    }
    return data


def bind_training_request(
    snapshot: ProtocolSnapshot, request: QsariaTrainingRequest | dict
) -> QsariaTrainingRequest:
    """Apply the frozen split and scoring policy. Tabular HPO uses all validation rows."""
    data = protocol_training_fields(snapshot, request)
    bound = QsariaTrainingRequest.model_validate(data)
    if bound.backend.name in {"lightgbm", "sklearn"} and bound.tuning.enabled:
        data["tuning"] = {
            **bound.tuning.model_dump(),
            "objective": {
                "metric": snapshot.protocol.metric,
                "direction": snapshot.protocol.direction,
                "subset": "all",
            },
        }
        return QsariaTrainingRequest.model_validate(data)
    return bound


def protocol_training_fields(
    snapshot: ProtocolSnapshot, request: QsariaTrainingRequest | dict
) -> dict[str, Any]:
    """Apply the split and defaults shared by unified and backend-specific requests."""
    data = _bound_fields(snapshot, request)
    validation = snapshot.protocol.validation
    explicit = request.keys() if isinstance(request, dict) else request.model_fields_set
    if validation.kind == "nested_cv":
        for stage in ("tuning", "outlier_analysis", "applicability_domain"):
            if stage not in explicit:
                data.pop(stage, None)
    if validation.kind == "full_train" or len(getattr(validation, "split_sizes", [])) == 2:
        for stage in ("tuning", "outlier_analysis"):
            if stage not in explicit:
                data[stage] = {"enabled": False}
    return data


def bind_benchmark_request(
    snapshot: ProtocolSnapshot, request: QsariaBenchmarkRequest | dict
) -> QsariaBenchmarkRequest:
    """Rank benchmark candidates by the frozen development metric."""
    data = _bound_fields(snapshot, request)
    data["selection_metric"] = snapshot.protocol.metric
    return QsariaBenchmarkRequest.model_validate(data)


def _benchmark_budget(request: QsariaBenchmarkRequest) -> dict:
    from .hyperparameter_tuning import describe_backend_hyperparameters
    from .tabular_representations import (
        sklearn_benchmark_candidates,
        sklearn_nested_ensembles,
        tabular_candidates_for_backend,
    )
    from .validation_budget import estimate_validation_budget

    nested = request.validation.kind == "nested_cv"
    include_sklearn = "sklearn" in request.backends
    if not nested and not include_sklearn:
        return estimate_validation_budget(request.validation)

    trials = request.nested_search_trials or DEFAULT_NESTED_SEARCH_TRIALS
    budget = estimate_validation_budget(
        request.validation, candidate_count=trials if nested else None
    )
    candidates = []
    for backend in request.backends:
        if backend == "sklearn":
            candidates.extend(
                sklearn_benchmark_candidates(
                    request.sklearn_estimators,
                    include_candidate_variants=request.include_candidate_variants,
                    clip_estimators=request.sklearn_clip_estimators,
                )
            )
        elif backend == "lightgbm" or (backend == "tabicl" and not nested):
            candidates.extend(
                tabular_candidates_for_backend(
                    backend,
                    representation_names=(
                        request.tabicl_candidate_variants if backend == "tabicl" else None
                    ),
                    single_default_protocol=(
                        None if request.include_candidate_variants else "standard_qsar"
                    ),
                )
            )
        elif backend == "chemprop" and not nested:
            candidates.append(
                {
                    "backend_name": backend,
                    "candidate_id": "chemprop_default",
                    "representation_name": "molecular_graph",
                }
            )

    rows = []
    for candidate in candidates:
        backend = candidate["backend_name"]
        if candidate.get("estimator") == "dummy" or backend == "tabicl":
            count = 1
        elif nested:
            count = trials
        elif backend == "sklearn":
            count = DEFAULT_SKLEARN_SEARCH_TRIALS
        else:
            count = describe_backend_hyperparameters(backend)["default_trials"]
        rows.append(
            {
                **candidate,
                **estimate_validation_budget(
                    request.validation, candidate_count=count, backend_name=backend
                ),
            }
        )
    for ensemble in sklearn_nested_ensembles(
        request.nested_ensemble_estimators,
        include_candidate_variants=request.include_candidate_variants,
    ):
        rows.append(
            {
                **ensemble,
                "candidate_count": 0,
                "estimated_fits": 0,
                "formula": "reuse outer-fold predictions",
                "aggregation_strategy": (
                    "mean" if request.task_type == "regression" else "soft_vote"
                ),
            }
        )
    if include_sklearn:
        # A mixed campaign may evaluate a fixed baseline beside tuned candidates.
        # Expose a single per-candidate estimate only when all candidates share it.
        profiles = {(row["formula"], row["candidate_count"]) for row in rows}
        if len(profiles) == 1:
            budget = {key: rows[0][key] for key in budget}
        else:
            budget = estimate_validation_budget(request.validation)
    budget.update(
        representations=list(dict.fromkeys(row["representation_name"] for row in rows)),
        campaign_estimated_fits=sum(row["estimated_fits"] for row in rows),
    )
    if include_sklearn:
        budget["candidate_budgets"] = rows
        budget["assumptions"] = (
            "Counts the planned model fits assuming each requested backend is available. "
            "Random forest trees and SVC probability calibration add work within a pipeline fit."
        )
        if request.sklearn_clip_estimators:
            budget["assumptions"] += (
                " Training-range clipping applies to "
                + ", ".join(request.sklearn_clip_estimators)
                + " within each fit."
            )
        if not nested and len(request.backends) > 1:
            budget["assumptions"] += (
                " Legacy backend counts are core fit equivalents. Backend-specific refits, "
                "outlier variants and ensembles can add work."
            )
    excluded = [
        backend for backend in request.backends if nested and backend not in {"lightgbm", "sklearn"}
    ]
    if excluded:
        budget["excluded_backends"] = excluded
        names = ", ".join(excluded)
        budget["assumptions"] += f" Nested evaluation excludes {names} (0 fits)."
    return budget


def preview_protocol_snapshot(
    snapshot: ProtocolSnapshot, request: dict | None = None, benchmark: bool = False
) -> dict:
    """Render the reviewed protocol and estimate its cost against the actual request."""
    from .validation_budget import estimate_validation_budget, training_budget

    result = {"snapshot": snapshot.model_dump(mode="json")}
    if benchmark:
        campaign = bind_benchmark_request(snapshot, request if request is not None else {})
        budget = _benchmark_budget(campaign)
        if request is not None:
            result["request"] = campaign.model_dump(mode="json")
    elif request is None:
        budget = estimate_validation_budget(snapshot.protocol.validation)
    else:
        training = bind_training_request(snapshot, request)
        budget = training_budget(training)
        result["request"] = training_request_payload(training)
    result["budget"] = budget
    result["preview"] = render_protocol(snapshot, budget=budget)
    return result


def preview_modeling_protocol(
    fields: dict,
    practices: list[dict] | None = None,
    request: dict | None = None,
    benchmark: bool = False,
) -> dict:
    """Preview the protocol and fit budget. Supply the proposed request to count its trials."""

    snapshot = resolve_protocol(fields, practices or [])
    return preview_protocol_snapshot(snapshot, request, benchmark)


def prepare_protocol_request(snapshot: dict, request: dict, benchmark: bool = False) -> dict:
    """Build an executable request from a reviewed snapshot without starting training."""
    verified = replay_protocol(snapshot)
    if benchmark:
        return bind_benchmark_request(verified, request).model_dump(mode="json")
    return training_request_payload(bind_training_request(verified, request))


def training_request_payload(bound: QsariaTrainingRequest) -> dict:
    """Serialize a bound request without turning default backend knobs into overrides."""
    payload = bound.model_dump(mode="json")
    payload["backend"] = {
        **bound.backend.model_dump(mode="json", exclude_unset=True),
        "name": bound.backend.name,
    }
    return payload
