"""Lifecycle and reporting specifications for the Qsaria MCP profile."""

from __future__ import annotations

from ..qsaria.facade import experiment_facade
from ..qsaria.lifecycle_adapter import QsariaLifecycleSpec


def _spec(
    *,
    name: str,
    method: str,
    summary: str,
    read_only: bool,
    group: str = "qsaria_lifecycle",
    open_world: bool = False,
) -> QsariaLifecycleSpec:
    return QsariaLifecycleSpec(
        mcp_name=name,
        toolkit_factory=experiment_facade,
        method=method,
        summary=summary,
        group=group,
        read_only=read_only,
        destructive=False,
        open_world=open_world,
    )


SPECS: list[QsariaLifecycleSpec] = [
    _spec(
        name="qsaria_bootstrap",
        method="bootstrap",
        summary="Describe Qsaria capabilities and contracts without resuming an experiment.",
        read_only=True,
    ),
    _spec(
        name="qsaria_preview_protocol",
        method="preview_protocol",
        summary=(
            "Preview an editable protocol without saving it. Supply question, endpoint, unit, "
            "task_type and deployment in fields, with optional audience, validation, metric, "
            "tolerance, accepted evidence, and explicitly selected inline practices. Supply "
            "previous_snapshot and changed fields to revise it. Optionally include a partial "
            "training or benchmark request to receive an executable request and estimate "
            "the number of fits using the proposed trial and fold counts. "
            "Use the accepted snapshot in create_experiment to freeze the protocol."
        ),
        read_only=True,
    ),
    _spec(
        name="qsaria_search_protocol_papers",
        method="search_protocol_papers",
        summary=(
            "Search Europe PMC for an explicit public topic, DOI, or PMID. Returns cited "
            "paper candidates. Selection, rationale, and applicability belong in the protocol."
        ),
        read_only=True,
        open_world=True,
    ),
    _spec(
        name="qsaria_create_experiment",
        method="create",
        summary=(
            "Create a durable Qsaria experiment. Optionally freeze an accepted preview "
            "snapshot or resolve explicit protocol fields and selected inline practices."
        ),
        read_only=False,
    ),
    _spec(
        name="qsaria_open_experiment",
        method="open",
        summary="Open one explicitly identified Qsaria experiment.",
        read_only=True,
    ),
    _spec(
        name="qsaria_list_experiments",
        method="list",
        summary="List Qsaria experiments only after an explicit request.",
        read_only=True,
    ),
    _spec(
        name="qsaria_get_experiment_state",
        method="get_state",
        summary="Read the public structured state of one Qsaria experiment.",
        read_only=True,
    ),
    _spec(
        name="qsaria_list_artifacts",
        method="list_artifacts",
        summary="List structured artifacts belonging to one Qsaria experiment.",
        read_only=False,
    ),
    _spec(
        name="qsaria_get_artifact",
        method="get_artifact",
        summary="Read metadata and a bounded preview for one experiment artifact.",
        read_only=False,
    ),
    _spec(
        name="qsaria_record_handoff",
        method="record_handoff",
        summary=(
            "Validate and record one fresh public Qsaria v1.0 sub-agent handoff; "
            "never pass a toolkit-returned handoff or reporting_handoff directly."
        ),
        read_only=False,
        group="qsaria_coordination",
    ),
    _spec(
        name="qsaria_complete_experiment",
        method="complete",
        summary="Finalize an experiment after coordinator verification.",
        read_only=False,
        group="qsaria_coordination",
    ),
    _spec(
        name="qsaria_report_build_context",
        method="report_build_context",
        summary="Build fact-first context for the final Qsaria Report sub-agent.",
        read_only=False,
        group="qsaria_report",
    ),
    _spec(
        name="qsaria_report_save",
        method="report_save",
        summary="Persist the single final Qsaria report as an experiment artifact.",
        read_only=False,
        group="qsaria_report",
    ),
    _spec(
        name="qsaria_curation_start_operation",
        method="curation_start_operation",
        summary="Start one durable detached Curation operation for a short-timeout client.",
        read_only=False,
        group="qsaria_operations",
    ),
    _spec(
        name="qsaria_training_start_operation",
        method="training_start_operation",
        summary="Start one durable detached Training operation for a short-timeout client.",
        read_only=False,
        group="qsaria_operations",
    ),
    _spec(
        name="qsaria_registry_start_operation",
        method="registry_start_operation",
        summary="Start one durable detached Registry or Ensemble operation.",
        read_only=False,
        group="qsaria_operations",
    ),
    _spec(
        name="qsaria_inference_start_operation",
        method="inference_start_operation",
        summary="Start one durable detached Inference operation for a short-timeout client.",
        read_only=False,
        group="qsaria_operations",
    ),
    _spec(
        name="qsaria_list_operations",
        method="list_operations",
        summary="List durable operations belonging to one Qsaria experiment.",
        read_only=True,
        group="qsaria_operations",
    ),
    _spec(
        name="qsaria_get_operation_state",
        method="get_operation_state",
        summary="Read the non-blocking state of one durable Qsaria operation.",
        read_only=True,
        group="qsaria_operations",
    ),
    _spec(
        name="qsaria_get_operation_result",
        method="get_operation_result",
        summary="Read the final payload of one durable Qsaria operation when ready.",
        read_only=True,
        group="qsaria_operations",
    ),
]


__all__ = ["SPECS"]
