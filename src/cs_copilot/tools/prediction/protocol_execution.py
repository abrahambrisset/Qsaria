"""Bind a reviewed protocol to the existing typed scientific entry points."""

from __future__ import annotations

from typing import Any

from .modeling_protocol import ProtocolSnapshot, render_protocol, replay_protocol, resolve_protocol
from .qsar_contracts import (
    DEFAULT_NESTED_SEARCH_TRIALS,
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
    """Apply the frozen split and scoring policy. LightGBM HPO uses all validation rows."""
    data = protocol_training_fields(snapshot, request)
    bound = QsariaTrainingRequest.model_validate(data)
    if bound.backend.name == "lightgbm" and bound.tuning.enabled:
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
    from .tabular_representations import tabular_candidates_for_backend
    from .validation_budget import estimate_validation_budget

    if request.validation.kind != "nested_cv":
        # Each eligible backend applies its own tuning and representation policy.
        return estimate_validation_budget(request.validation)

    budget = estimate_validation_budget(
        request.validation,
        candidate_count=request.nested_search_trials or DEFAULT_NESTED_SEARCH_TRIALS,
        final_refit=False,
    )
    representations = []
    if "lightgbm" in request.backends:
        representations = [
            item["representation_name"]
            for item in tabular_candidates_for_backend(
                "lightgbm",
                single_default_protocol=(
                    None if request.include_candidate_variants else "standard_qsar"
                ),
            )
        ]
    budget.update(
        representations=representations,
        campaign_estimated_fits=budget["estimated_fits"] * len(representations),
    )
    excluded = [backend for backend in request.backends if backend != "lightgbm"]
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
