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
    if bound.tuning.enabled and (
        bound.backend.name in {"lightgbm", "sklearn"} or bound.validation.kind == "nested_cv"
    ):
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
    from .tabular_representations import benchmark_plan
    from .validation_budget import add_representation_budget, estimate_validation_budget

    nested = request.validation.kind == "nested_cv"
    include_sklearn = "sklearn" in request.backends
    detailed = bool(
        include_sklearn
        or request.representation_names
        or request.chemprop_foundation_models
        or request.chemprop_epochs
        or request.nested_ensemble_members
        or request.tabicl_candidate_variants
    )
    if not nested and not detailed:
        return estimate_validation_budget(request.validation)

    trials = request.nested_search_trials or DEFAULT_NESTED_SEARCH_TRIALS
    budget = estimate_validation_budget(
        request.validation, candidate_count=trials if nested else None
    )
    candidates, ensembles, unsupported = benchmark_plan(request)
    rows = []
    for candidate in candidates:
        backend = candidate["backend_name"]
        if (
            candidate.get("estimator") == "dummy"
            or backend == "tabicl"
            or candidate.get("fixed_configuration")
        ):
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
    for ensemble in ensembles:
        rows.append(
            {
                **ensemble,
                "candidate_count": 0,
                "estimated_fits": 0,
                "formula": (
                    "reuse inner and outer predictions"
                    if ensemble.get("weighting") == "inner_cv"
                    else "reuse outer-fold predictions"
                ),
            }
        )
    if detailed:
        # A mixed campaign may evaluate a fixed baseline beside tuned candidates.
        # Expose a single per-candidate estimate only when all candidates share it.
        profiles = {(row["formula"], row["candidate_count"]) for row in rows}
        if len(profiles) == 1:
            budget = {key: rows[0][key] for key in budget}
        else:
            budget = estimate_validation_budget(request.validation)
    budget.update(
        representations=list(dict.fromkeys(row["representation_name"] for row in candidates)),
        campaign_estimated_fits=sum(row["estimated_fits"] for row in rows),
    )
    if detailed:
        budget["candidate_budgets"] = rows
        budget["assumptions"] = "Counts planned fits assuming each requested backend is available."
        if include_sklearn:
            budget[
                "assumptions"
            ] += " Random forest trees and SVC probability calibration add work within a pipeline fit."
        if request.sklearn_clip_estimators:
            budget["assumptions"] += (
                " Training-range clipping applies to "
                + ", ".join(request.sklearn_clip_estimators)
                + " within each fit."
            )
        if any(row["backend_name"] == "chemprop" for row in rows):
            budget["graph_fits"] = sum(
                row["estimated_fits"] for row in rows if row["backend_name"] == "chemprop"
            )
            epochs = request.chemprop_epochs or 50
            duration = "exactly" if nested else "up to"
            budget["assumptions"] += (
                f" Includes {budget['graph_fits']} neural fits with {duration} "
                f"{epochs} {'epoch' if epochs == 1 else 'epochs'} each."
            )
        if (
            request.representation_names
            or request.chemprop_foundation_models
            or request.chemprop_epochs
        ):
            budget["tabular_fits"] = budget["campaign_estimated_fits"] - budget.get("graph_fits", 0)
            add_representation_budget(budget, budget["representations"])
        if request.nested_ensemble_weighting == "inner_cv":
            budget["assumptions"] += " Ensemble weights are learned on inner-fold predictions."
        if not nested and any(row["backend_name"] != "sklearn" for row in rows):
            budget["assumptions"] += (
                " Legacy backend counts are core fit equivalents. Backend-specific refits, "
                "outlier variants and ensembles can add work."
            )
    if unsupported:
        budget["excluded_backends"] = list(unsupported)
        for name, reason in unsupported.items():
            budget["assumptions"] += f" Excludes {name} (0 fits). {reason}"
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
