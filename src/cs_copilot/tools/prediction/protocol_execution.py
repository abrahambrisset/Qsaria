"""Bind a reviewed protocol to the existing typed scientific entry points."""

from __future__ import annotations

from typing import Any

from .modeling_protocol import ProtocolSnapshot, replay_protocol, resolve_protocol
from .qsar_contracts import QsariaBenchmarkRequest, QsariaTrainingRequest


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
    data = _bound_fields(snapshot, request)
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


def bind_benchmark_request(
    snapshot: ProtocolSnapshot, request: QsariaBenchmarkRequest | dict
) -> QsariaBenchmarkRequest:
    """Rank benchmark candidates by the frozen development metric."""
    data = _bound_fields(snapshot, request)
    data["selection_metric"] = snapshot.protocol.metric
    return QsariaBenchmarkRequest.model_validate(data)


def preview_modeling_protocol(fields: dict, practices: list[dict] | None = None) -> dict:
    """Preview a new QSAR protocol from explicit settings and optional selected practices."""
    from .modeling_protocol import render_protocol

    snapshot = resolve_protocol(fields, practices or [])
    return {"snapshot": snapshot.model_dump(mode="json"), "preview": render_protocol(snapshot)}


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
