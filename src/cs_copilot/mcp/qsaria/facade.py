"""Thin MCP-friendly facade over :mod:`.experiments`.

Tool registration lives outside this module so the generic MCP profile remains
unchanged.  The facade contains no scientific branching and never constructs
an LLM or an Agno team.
"""

from __future__ import annotations

from typing import Any, Literal, Mapping

from .experiments import ExperimentManager, get_experiment_manager
from .operations import OperationManager


class ExperimentFacade:
    """Expose experiment lifecycle/reporting as ordinary typed callables."""

    def __init__(self, manager: ExperimentManager | None = None) -> None:
        self.manager = manager or get_experiment_manager()
        self.operations = OperationManager(self.manager)

    def bootstrap(self) -> dict[str, Any]:
        """Return Qsaria capabilities without listing or resuming experiments."""

        return self.manager.bootstrap()

    def preview_protocol(
        self,
        fields: dict[str, Any],
        practices: list[dict[str, Any]] | None = None,
        previous_snapshot: dict[str, Any] | None = None,
        request: dict[str, Any] | None = None,
        benchmark: bool = False,
    ) -> dict[str, Any]:
        """Resolve explicit fields and selected practices without creating an experiment."""

        from cs_copilot.tools.prediction.modeling_protocol import (
            render_protocol,
            replay_protocol,
            revise_protocol,
        )
        from cs_copilot.tools.prediction.protocol_execution import (
            prepare_protocol_request,
            preview_modeling_protocol,
        )

        if previous_snapshot is None:
            result = preview_modeling_protocol(fields, practices)
        else:
            if practices:
                raise ValueError(
                    "A revision reuses the practices recorded in the previous snapshot."
                )
            snapshot = replay_protocol(previous_snapshot)
            if fields:
                snapshot = revise_protocol(snapshot, fields)
            result = {
                "snapshot": snapshot.model_dump(mode="json"),
                "preview": render_protocol(snapshot),
            }
        if request is not None:
            result["request"] = prepare_protocol_request(result["snapshot"], request, benchmark)
        return result

    def search_protocol_papers(self, query: str, limit: int = 5) -> dict[str, Any]:
        """Send an explicit bibliographic query to Europe PMC for proposal evidence."""

        from cs_copilot.tools.prediction.protocol_literature import search_papers

        return search_papers(query, limit=limit)

    def create(
        self,
        user_request: str,
        report_language: str = "fr",
        metadata: Mapping[str, Any] | None = None,
        experiment_id: str | None = None,
        protocol: dict[str, Any] | None = None,
        practices: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Create a new persistent Qsaria experiment."""

        return self.manager.create_experiment(
            user_request=user_request,
            report_language=report_language,
            metadata=metadata,
            experiment_id=experiment_id,
            protocol=protocol,
            practices=practices,
        )

    def open(self, experiment_id: str) -> dict[str, Any]:
        """Explicitly open a known experiment."""

        return self.manager.open_experiment(experiment_id)

    def list(
        self,
        limit: int = 20,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        """List compact experiment summaries on explicit request."""

        return self.manager.list_experiments(limit=limit, status=status)

    def get_state(self, experiment_id: str) -> dict[str, Any]:
        """Return the public state of one experiment."""

        return self.manager.get_experiment_state(experiment_id)

    def list_artifacts(
        self,
        experiment_id: str,
        kind: str | None = None,
    ) -> list[dict[str, Any]]:
        """List scientific artifacts belonging to an experiment."""

        return self.manager.list_artifacts(experiment_id, kind=kind)

    def get_artifact(
        self,
        experiment_id: str,
        artifact_id: str,
        max_preview_bytes: int = 65536,
    ) -> dict[str, Any]:
        """Get artifact metadata and a bounded text preview."""

        return self.manager.get_artifact(
            experiment_id,
            artifact_id,
            max_preview_bytes=max_preview_bytes,
        )

    def record_handoff(
        self,
        experiment_id: str,
        handoff: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Append one validated Qsaria sub-agent handoff."""

        return self.manager.record_handoff(experiment_id, handoff)

    def complete(
        self,
        experiment_id: str,
        status: Literal["completed", "partial", "terminal_failure"] = "completed",
        summary: str | None = None,
    ) -> dict[str, Any]:
        """Finalize an experiment after coordinator verification."""

        return self.manager.complete_experiment(experiment_id, status=status, summary=summary)

    def report_build_context(self, experiment_id: str) -> dict[str, Any]:
        """Return fact-first context for the Qsaria Report sub-agent."""

        return self.manager.build_report_context(experiment_id)

    def report_save(
        self,
        experiment_id: str,
        report_content: str | Mapping[str, Any],
        report_format: Literal["markdown", "json"] = "markdown",
    ) -> dict[str, Any]:
        """Persist a final structured or Markdown Qsaria report."""

        return self.manager.save_report(
            experiment_id,
            report_content=report_content,
            report_format=report_format,
        )

    def curation_start_operation(
        self,
        experiment_id: str,
        operation: str,
        arguments: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Start one detached Curation operation."""

        return self.operations.start(
            role="curation",
            experiment_id=experiment_id,
            operation=operation,
            arguments=arguments,
        )

    def training_start_operation(
        self,
        experiment_id: str,
        operation: str,
        arguments: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Start one detached Training operation."""

        return self.operations.start(
            role="training",
            experiment_id=experiment_id,
            operation=operation,
            arguments=arguments,
        )

    def registry_start_operation(
        self,
        experiment_id: str,
        operation: str,
        arguments: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Start one detached Registry or Ensemble operation."""

        return self.operations.start(
            role="registry",
            experiment_id=experiment_id,
            operation=operation,
            arguments=arguments,
        )

    def inference_start_operation(
        self,
        experiment_id: str,
        operation: str,
        arguments: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Start one detached Inference operation."""

        return self.operations.start(
            role="inference",
            experiment_id=experiment_id,
            operation=operation,
            arguments=arguments,
        )

    def list_operations(
        self,
        experiment_id: str,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """List detached operations for one experiment."""

        return self.operations.list(experiment_id, limit=limit)

    def get_operation_state(
        self,
        experiment_id: str,
        operation_id: str,
    ) -> dict[str, Any]:
        """Read the current state of one detached operation."""

        return self.operations.get_state(experiment_id, operation_id)

    def get_operation_result(
        self,
        experiment_id: str,
        operation_id: str,
    ) -> dict[str, Any]:
        """Read one detached operation result when it is ready."""

        return self.operations.get_result(experiment_id, operation_id)


def experiment_facade(manager: ExperimentManager | None = None) -> ExperimentFacade:
    """Build a facade sharing the server's :class:`ExperimentManager`."""

    return ExperimentFacade(manager)


__all__ = ["ExperimentFacade", "experiment_facade"]
