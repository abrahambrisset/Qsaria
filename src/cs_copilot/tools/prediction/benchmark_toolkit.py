#!/usr/bin/env python
# coding: utf-8
"""
Benchmark orchestration for multi-backend QSAR campaigns.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import secrets
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from agno.agent import Agent
from agno.tools.toolkit import Toolkit

from cs_copilot.storage import S3

from .backend_capabilities import BACKEND_CAPABILITIES
from .model_registry_toolkit import ModelRegistryToolkit
from .nested_cv import evaluate_nested_ensemble
from .qsar_contracts import (
    DEFAULT_NESTED_SEARCH_TRIALS,
    ChempropConfig,
    ComputeConfig,
    GeneratedRepresentation,
    LightGBMConfig,
    MolecularGraphRepresentation,
    NestedCVValidation,
    QsariaBenchmarkRequest,
    QsariaTrainingRequest,
    SklearnConfig,
    TabICLConfig,
    TuningConfig,
    TuningObjective,
    ValidationConfig,
    canonical_validation_strategy,
)
from .qsar_reporting import REPORT_FACTS_SCHEMA_VERSION
from .qsar_training_policy import (
    SEED_MAX,
    SEED_MIN,
    describe_compute_environment,
    resolve_training_profile,
    safe_slug,
    seed_policy_reporting_text,
    seed_policy_reproducibility_metadata,
)
from .qsar_training_toolkit import QSAR_ROW_ID_COLUMN, QSARTrainingToolkit, _agent_storage_path
from .qsar_validation_strategy import resolve_validation_strategy
from .tabicl_toolkit import _clean_split_source_target_for_task
from .tabular_representations import (
    get_tabular_representation,
    sklearn_benchmark_candidates,
    sklearn_nested_ensembles,
    tabular_candidates_for_backend,
)
from .training_orchestration import (
    compute_classification_metrics,
    compute_regression_metrics,
    label_key,
    resolve_class_labels,
)
from .validation_budget import estimate_validation_budget

logger = logging.getLogger(__name__)


def _coerce_list(value: Optional[List[str] | str]) -> Optional[List[str]]:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            if "," in stripped:
                return [item.strip() for item in stripped.split(",") if item.strip()]
            return [stripped]
        if not isinstance(parsed, list):
            if isinstance(parsed, str):
                return [parsed]
            raise ValueError("Expected a list, scalar string, or JSON-encoded list.")
        return [str(item) for item in parsed]
    return [str(item) for item in value]


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        converted = float(value)
        return converted if math.isfinite(converted) else None
    except (ValueError, TypeError, OverflowError):
        return None


def _validation_score(result: Dict[str, Any], metric: str, expected: int) -> Dict[str, Any]:
    """Treat each planned validation split equally and require a complete set."""
    splits = result.get("split_results") or []
    if expected == 1:
        # A tuned holdout's nested run is the deployment refit. The top-level
        # validation entry is the winning trial evaluated before that refit.
        sources = [result, *splits] if len(splits) <= 1 else []
    else:
        sources = splits
    scores = []
    sample_counts = []
    for item in sources:
        metrics = (item.get("selection_validation") or {}).get("metrics") or {}
        values = metrics.get("all") or (item.get("metrics") or {}).get("validation") or {}
        value = _safe_float(values.get(metric))
        if value is not None:
            scores.append(value)
            count = values.get("n")
            sample_counts.append(count if type(count) is int and count > 0 else None)
            if expected == 1:
                break
    complete = len(scores) == expected and (expected == 1 or len(splits) == expected)
    return {
        "selection_score": sum(scores) / expected if complete and expected else None,
        "selection_scored_splits": len(scores),
        "selection_expected_splits": expected,
        "selection_sample_counts": sample_counts,
    }


def _validation_evidence(result: Dict[str, Any]) -> Dict[str, Any]:
    # The public facade deliberately compacts split payloads out of its response.
    # Its canonical summary retains pre-refit HPO assignments and each scored fold.
    path = result.get("canonical_summary_path") or result.get("summary_path")
    if path:
        try:
            with S3.open(str(path), "r") as handle:
                summary = json.load(handle)
            if isinstance(summary, dict):
                return {**result, **summary}
        except (OSError, ValueError) as exc:
            logger.info("Validation summary is unavailable at %s: %s", path, exc)
    return result


def _validation_indices(run: Dict[str, Any]) -> Optional[list[int]]:
    payload = run.get("selection_split_payload") or run.get("split_payload")
    if not payload:
        path = run.get("splits_path") or run.get("chemprop_splits_file")
        if path:
            with S3.open(str(path), "r") as handle:
                payload = json.load(handle)
    if not isinstance(payload, list) or len(payload) != 1 or not isinstance(payload[0], dict):
        return None
    positions = payload[0].get("val") or payload[0].get("validation")
    if not isinstance(positions, list) or not positions:
        return None
    if any(type(i) is not int or i < 0 for i in positions) or len(set(positions)) != len(positions):
        return None
    return positions


def _validation_rows_digest(
    result: Dict[str, Any],
    *,
    expected: int,
    sample_counts: list[Optional[int]],
    train_csv: str,
    smiles_column: str,
    target_columns: list[str],
    task_type: str,
) -> Optional[str]:
    """Fingerprint each scored fold's original source rows, independent of feature order."""
    runs = result.get("split_results") or []
    try:
        if expected == 1 and len(runs) <= 1:
            # Some top-level holdout results retain only their nested fold's split
            # artifact, others (tuned LightGBM) retain the pre-refit split at the root.
            positions = _validation_indices(result)
            if positions is None and runs:
                positions = _validation_indices(runs[0])
            partitions = [positions]
        else:
            partitions = [_validation_indices(run) for run in runs]
        if len(partitions) != expected or not all(partitions):
            return None
        # A metric can silently exclude missing targets or nonfinite predictions.
        # Assignment identities alone then describe a larger cohort than the score.
        if [len(positions) for positions in partitions] != sample_counts:
            return None

        path = _agent_storage_path(result.get("candidate_train_csv") or train_csv)
        backend = result.get("backend_name")
        columns = {QSAR_ROW_ID_COLUMN, "smiles", smiles_column, *target_columns}
        with S3.open(path, "r") as handle:
            frame = pd.read_csv(handle, usecols=lambda name: name in columns)
        if backend == "chemprop" or path == _agent_storage_path(train_csv):
            # The graph adapter validates every input row and preserves raw CSV order.
            frame[QSAR_ROW_ID_COLUMN] = range(len(frame))
        elif QSAR_ROW_ID_COLUMN not in frame:
            # Legacy prepared tables have no original row ID. Positional evidence
            # is usable only if the input molecule and endpoint sequence is intact.
            with S3.open(_agent_storage_path(train_csv), "r") as handle:
                source = pd.read_csv(handle, usecols=lambda name: name in columns)
            source_smiles = smiles_column if smiles_column in source else "smiles"
            prepared_smiles = smiles_column if smiles_column in frame else "smiles"
            reference = source[[source_smiles, *target_columns]].copy()
            reference.columns = [prepared_smiles, *target_columns]
            if not reference.equals(frame[reference.columns]):
                return None
            frame[QSAR_ROW_ID_COLUMN] = range(len(frame))

        if backend == "tabicl":
            frame = _clean_split_source_target_for_task(
                frame, target_column=target_columns[0], task_type=task_type
            )
        ids = frame[QSAR_ROW_ID_COLUMN]
        if not pd.api.types.is_integer_dtype(ids) or not ids.is_unique or ids.min() < 0:
            return None
        folds = [sorted(ids.iloc[positions].tolist()) for positions in partitions]
        return hashlib.sha256(json.dumps(folds, separators=(",", ":")).encode()).hexdigest()
    except (OSError, ValueError, IndexError, KeyError, TypeError) as exc:
        logger.info("Validation row assignments could not be verified: %s", exc)
        return None


def _selection_direction(metric: str) -> str:
    return "minimize" if metric in {"rmse", "mae"} else "maximize"


_NESTED_SELECTION_WARNING = (
    "Choosing a representation or model family using these outer-fold scores can make the "
    "winner's reported performance optimistic. Use an independent external dataset to "
    "estimate the selected procedure's performance."
)


def _nested_outer_score(
    nested: Dict[str, Any], *, observations: pd.Series, metric: str, task_type: str, folds: int
) -> tuple[float, str, pd.DataFrame]:
    """Verify source-row coverage and reconstruct the pooled primary score from the outer OOF file."""
    path = nested.get("outer_oof_predictions_path")
    if not path:
        raise ValueError("The outer out-of-fold prediction file is missing.")
    with S3.open(str(path), "r") as handle:
        oof = pd.read_csv(handle)
    oof = oof.sort_values("source_row_index").reset_index(drop=True)
    size = len(observations)
    if (
        nested.get("n_rows") != size
        or not pd.api.types.is_integer_dtype(oof["source_row_index"])
        or oof["source_row_index"].tolist() != list(range(size))
        or not pd.api.types.is_integer_dtype(oof["outer_fold"])
        or set(oof["outer_fold"]) != set(range(1, folds + 1))
    ):
        raise ValueError(
            "Outer predictions must cover every source row exactly once across the requested folds."
        )
    if task_type == "regression":
        try:
            matches = all(
                math.isclose(float(observed), float(reported), rel_tol=1e-12, abs_tol=1e-14)
                for observed, reported in zip(observations, oof["y_true"], strict=True)
            )
        except (ValueError, TypeError):
            matches = False
        scores = compute_regression_metrics(observations, oof["y_pred"])
    else:
        matches = observations.map(label_key).equals(oof["y_true"].map(label_key))
        scores = compute_classification_metrics(
            observations, oof["y_pred"], class_labels=resolve_class_labels(observations)
        )
    if not matches:
        raise ValueError("Outer observations differ from their source dataset rows.")
    summary = nested.get("outer_oof_metrics") or {}
    reported, measured = _safe_float(summary.get(metric)), _safe_float(scores.get(metric))
    if (
        scores.get("n") != size
        or summary.get("n") != size
        or measured is None
        or reported is None
        or not math.isclose(reported, measured, rel_tol=1e-9, abs_tol=1e-12)
    ):
        raise ValueError(
            "The retained outer predictions do not reproduce a complete, finite primary score."
        )
    # Source IDs are consecutive and already sorted; the vector associates each
    # original row with its holdout fold and is invariant to OOF file ordering.
    assignment = hashlib.sha256(json.dumps(oof["outer_fold"].tolist()).encode()).hexdigest()
    return measured, assignment, oof


def _write_nested_benchmark_artifacts(result: Dict[str, Any]) -> None:
    rows = result["leaderboard"]
    costs = result["cost"]
    metric, direction = result["selection_metric"], result["selection_direction"]
    status, winner = result["selection_status"], result["best_overall_candidate"]
    warning = result["selection_warning"]
    strategy = result["validation_strategy"]
    table = pd.DataFrame(
        rows,
        columns=[
            "candidate_id",
            "backend_name",
            "estimator",
            "representation_name",
            "status",
            "selection_score",
            "n_rows",
            "planned_fits",
            "n_fits",
            "clip_to_training_range",
            "n_rows_clipped",
            "n_values_clipped",
            "aggregation_strategy",
            "member_ids",
            "member_fits_reused",
            "train_time_s",
            "outer_fold_assignment_digest",
            "reason",
        ],
    )
    if table["member_ids"].notna().any():
        table["member_ids"] = table["member_ids"].map(json.dumps, na_action="ignore")
    table.to_csv(result["leaderboard_path"], index=False)
    display = table[
        ["candidate_id", "status", "selection_score", "n_rows", "planned_fits", "n_fits"]
    ].copy()
    display.columns = [
        "Candidate",
        "Status",
        f"Outer OOF {metric}",
        "Rows",
        "Planned fits",
        "Reported fits",
    ]
    # Avoid an optional tabulate dependency for file rendering.
    lines = [
        "# Nested cross-validation benchmark",
        "",
        f"The protocol specifies {strategy['n_inner_folds']} inner tuning folds and "
        f"{strategy['n_outer_folds']} outer evaluation folds. The primary metric is pooled {metric} ({direction}).",
        "",
    ]
    table_lines = ["| " + " | ".join(display.columns) + " |", "|" + "---|" * len(display.columns)]
    for fields in display.fillna("—").itertuples(index=False, name=None):
        table_lines.append("| " + " | ".join(map(str, fields)) + " |")
    lines.extend(table_lines)
    lines += [
        "",
        f"Selection status: {status}.",
        f"Proposed candidate: {winner}." if winner else "No unique candidate was selected.",
        f"Total planned fits: {costs['planned_fits']}. Recorded fits: {costs['reported_fits']}.",
    ]
    if costs["candidates_with_unreported_fits"]:
        lines.append(
            f"Actual fit counts were unavailable for {costs['candidates_with_unreported_fits']} candidate(s)."
        )
    if status == "incomparable":
        lines.append("Outer-fold row assignments differ between candidates.")
    if warning:
        lines += ["", warning]
    for row in rows:
        if row.get("n_rows_clipped") is not None:
            lines.append(
                f"- {row['candidate_id']} clipped {row['n_values_clipped']} descriptor values "
                f"across {row['n_rows_clipped']} held-out rows using each fold's training bounds."
            )
        if row.get("member_ids") and row["status"] == "evaluated":
            lines.append(
                f"- {row['candidate_id']} uses {row['aggregation_strategy']} over "
                f"{', '.join(row['member_ids'])}. It reuses {row['member_fits_reused']} member fits "
                "with equal weights and requires zero additional fits."
            )
        if row.get("reason"):
            lines.append(f"- {row['candidate_id']} ({row['status']}): {row['reason']}")
    for item in result["excluded_backends"]:
        lines.append(f"- {item['backend_name']} ({item['status']}): {item['reason']}")
    table_name = "outer_oof_candidates"
    candidate_facts = [
        {key: row.get(key) for key in table.columns if row.get(key) is not None} for row in rows
    ]
    result["reporting_handoff"] = {
        "report_facts": {
            "schema_version": REPORT_FACTS_SCHEMA_VERSION,
            "report_kind": "benchmark",
            "dataset": {
                "path": result["train_csv"],
                "task_type": result["task_type"],
                "target_columns": result["target_columns"],
                "unit": result.get("unit"),
            },
            "evaluation": {
                "scope": "internal",
                "evaluation_only": True,
                "partition": "outer_oof",
                "statement": "Each candidate is assessed with pooled out-of-fold predictions from its nested evaluation.",
            },
            "training_protocol": {
                "validation_strategy": strategy,
                "fit_budget": costs,
                "seed_policy": result["campaign_seed_policy"],
            },
            "selection": {
                "metric": metric,
                "direction": direction,
                "status": status,
                "aggregation": result["selection_aggregation"],
                "winner": winner,
                "tied_candidates": result["tied_candidates"],
                "warning": warning,
            },
            "candidate_results": candidate_facts,
            "excluded_backends": result["excluded_backends"],
            "artifacts": {
                **{key: result[key] for key in ("leaderboard_path", "report_path", "summary_path")},
                "candidates": {
                    row["candidate_id"]: {
                        key: row[key]
                        for key in (
                            "outer_oof_predictions_path",
                            "outer_fold_metrics_path",
                            "fold_manifest_path",
                        )
                        if row.get(key)
                    }
                    for row in rows
                },
            },
            "tables_present": [table_name],
        },
        "report_tables": {
            table_name: {
                "title": "Nested benchmark outer-fold results",
                "kind": table_name,
                "rows": candidate_facts,
                "markdown": "\n".join(table_lines),
            }
        },
    }
    Path(result["report_path"]).write_text("\n".join(lines) + "\n")
    Path(result["summary_path"]).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def _benchmark_dataset_token(train_csv: str) -> str:
    stem = Path(train_csv).stem.lower()
    suffixes = (
        "_tabular_qsar",
        "_tabular",
        "_normalized",
        "_prepared",
        "_curated",
        "_cleaned",
        "_dataset",
        "_training",
    )
    for suffix in suffixes:
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    for trailing in ("_train", "_test"):
        if stem.endswith(trailing):
            stem = stem[: -len(trailing)]
            break
    return safe_slug(stem) or "dataset"


def _benchmark_target_token(target_columns: List[str]) -> str:
    if not target_columns:
        return "target"
    return safe_slug(str(target_columns[0])) or "target"


class BenchmarkToolkit(Toolkit):
    """Toolkit orchestrating multi-backend QSAR benchmark campaigns."""

    def __init__(
        self,
        *,
        training_toolkit: Optional[QSARTrainingToolkit] = None,
        registry_toolkit: Optional[ModelRegistryToolkit] = None,
    ):
        super().__init__("benchmark_prediction")
        self.training_toolkit = training_toolkit or QSARTrainingToolkit()
        self.registry_toolkit = registry_toolkit
        self.register(self._agno_benchmark_qsar_models, name="benchmark_qsar_models")
        function = self.functions["benchmark_qsar_models"]
        function.process_entrypoint()
        function.parameters["additionalProperties"] = False
        function.skip_entrypoint_processing = True

    def _agno_benchmark_qsar_models(
        self,
        train_csv: str,
        request: QsariaBenchmarkRequest,
        agent: Optional[Agent] = None,
    ) -> Dict[str, Any]:
        token = f"{time.time_ns():x}"
        return self.benchmark_qsar_models(
            train_csv=train_csv,
            request=request,
            output_dir=S3.path(f"benchmark/{token}"),
            bundle_dir=S3.path("training_bundles"),
            agent=agent,
        )

    def _get_registry_toolkit(self) -> ModelRegistryToolkit:
        if self.registry_toolkit is None:
            self.registry_toolkit = ModelRegistryToolkit(
                backends=self.training_toolkit.backend_mapping(),
                default_backend_name="chemprop",
                register_tools=False,
            )
        return self.registry_toolkit

    def _resolve_compute_profile(self) -> Dict[str, Any]:
        compute_env = describe_compute_environment()
        resolved = resolve_training_profile(compute_env)
        return {
            "compute_environment": compute_env,
            "training_profile": resolved["profile"],
            "profile_reason": resolved["reason"],
        }

    def _resolve_backends(
        self,
        *,
        task_type: str,
        target_columns: List[str],
        requested_backends: Optional[List[str]],
    ) -> List[str]:
        backends = self.training_toolkit.backend_mapping()
        available = [
            name
            for name in requested_backends or ("chemprop", "lightgbm", "tabicl")
            if name in backends
            and name in BACKEND_CAPABILITIES
            and task_type in BACKEND_CAPABILITIES[name].supported_task_types
            and (
                len(target_columns) == 1
                or task_type in BACKEND_CAPABILITIES[name].multi_target_task_types
            )
            and backends[name].is_available()
        ]

        if requested_backends and not available:
            raise ValueError(
                f"No requested backends are available or compatible: {requested_backends}"
            )
        return available

    def _expand_lightgbm_candidates(
        self,
        *,
        include_candidate_variants: bool,
        training_profile: str,
    ) -> List[Dict[str, Any]]:
        return tabular_candidates_for_backend(
            "lightgbm",
            single_default_protocol=None if include_candidate_variants else "standard_qsar",
            training_profile=training_profile,
        )

    def _expand_tabicl_candidates(
        self,
        *,
        include_candidate_variants: bool,
        requested_variants: Optional[List[str]],
        training_profile: str,
    ) -> List[Dict[str, Any]]:
        if requested_variants:
            representation_names: List[str] = []
            for name in requested_variants:
                normalized = str(name).strip().lower()
                if normalized.startswith("tabicl_"):
                    normalized = normalized.replace("tabicl_", "", 1)
                get_tabular_representation(normalized)
                representation_names.append(normalized)
            return tabular_candidates_for_backend(
                "tabicl",
                representation_names=representation_names,
                training_profile=training_profile,
            )

        return tabular_candidates_for_backend(
            "tabicl",
            single_default_protocol=None if include_candidate_variants else "standard_qsar",
            training_profile=training_profile,
        )

    def _expand_candidates(
        self,
        *,
        task_type: str,
        target_columns: List[str],
        requested_backends: Optional[List[str]],
        include_candidate_variants: bool,
        requested_tabicl_variants: Optional[List[str]],
        training_profile: str,
        sklearn_estimators: Optional[List[str]] = None,
        sklearn_clip_estimators: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        backends = self._resolve_backends(
            task_type=task_type,
            target_columns=target_columns,
            requested_backends=requested_backends,
        )
        candidates: List[Dict[str, Any]] = []
        if "chemprop" in backends:
            candidates.append(
                {
                    "candidate_id": "chemprop_default",
                    "backend_name": "chemprop",
                    "representation_name": "molecular_graph",
                }
            )
        if "lightgbm" in backends:
            candidates.extend(
                self._expand_lightgbm_candidates(
                    include_candidate_variants=include_candidate_variants,
                    training_profile=training_profile,
                )
            )
        if "sklearn" in backends:
            candidates.extend(
                sklearn_benchmark_candidates(
                    sklearn_estimators or ["random_forest", "svm"],
                    include_candidate_variants=include_candidate_variants,
                    clip_estimators=sklearn_clip_estimators,
                )
            )
        if "tabicl" in backends:
            candidates.extend(
                self._expand_tabicl_candidates(
                    include_candidate_variants=include_candidate_variants,
                    requested_variants=requested_tabicl_variants,
                    training_profile=training_profile,
                )
            )
        return candidates

    def _train_candidate(
        self,
        *,
        candidate: Dict[str, Any],
        train_csv: str,
        task_type: str,
        smiles_column: str,
        target_columns: List[str],
        candidate_dir: Path,
        validation: ValidationConfig,
        endpoint: Optional[Dict[str, Any]] = None,
        selection_metric: Optional[str] = None,
        nested_search_trials: Optional[int] = None,
        compute: ComputeConfig,
        agent: Agent,
        bundle_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        backend_name = candidate["backend_name"]
        if backend_name == "sklearn":
            backend = SklearnConfig(
                estimator=candidate["estimator"],
                clip_to_training_range=candidate.get("clip_to_training_range", False),
            )
        else:
            backend = {
                "chemprop": ChempropConfig,
                "lightgbm": LightGBMConfig,
                "tabicl": TabICLConfig,
            }[backend_name]()
        representation = (
            MolecularGraphRepresentation()
            if backend_name == "chemprop"
            else GeneratedRepresentation(name=candidate["representation_name"])
        )
        objective = None
        tune = backend_name != "tabicl" and candidate.get("estimator") != "dummy"
        if tune and backend_name in {"lightgbm", "sklearn"} and selection_metric:
            objective = TuningObjective(
                metric=selection_metric,
                direction=_selection_direction(selection_metric),
                subset="all",
            )
        training_request = QsariaTrainingRequest(
            smiles_column=smiles_column,
            target_columns=list(target_columns),
            task_type=task_type,
            representation=representation,
            validation=validation,
            **(endpoint or {}),
            tuning=TuningConfig(
                enabled=tune,
                objective=objective,
                **(
                    {"n_trials": nested_search_trials}
                    if tune and nested_search_trials is not None
                    else {}
                ),
            ),
            compute=compute,
            backend=backend,
        )
        bundle_kwargs = {"bundle_dir": bundle_dir} if bundle_dir else {}
        result = self.training_toolkit.train_qsar_model(
            train_csv=train_csv,
            request=training_request,
            output_dir=str(candidate_dir),
            agent=agent,
            **bundle_kwargs,
        )
        result["representation_name"] = candidate["representation_name"]
        result.setdefault("candidate_train_csv", result.get("train_csv") or train_csv)
        return result

    def _display_name_for_candidate(
        self,
        *,
        candidate: Dict[str, Any],
        target_columns: List[str],
    ) -> str:
        target_label = ", ".join(target_columns)
        family = candidate["backend_name"].upper()
        if candidate.get("estimator"):
            family += " " + candidate["estimator"]
        return f"{family} {candidate['representation_name']} benchmark model for {target_label}"

    def _register_and_persist_candidate(
        self,
        *,
        candidate: Dict[str, Any],
        result: Dict[str, Any],
        train_csv: str,
        benchmark_protocol: str,
        validation_strategy: Optional[Dict[str, Any]],
        campaign_root: Path,
        task_type: str,
        smiles_column: str,
        target_columns: List[str],
        training_profile: str,
        campaign_seed_policy: Dict[str, Any],
        endpoint: Dict[str, Any],
        agent: Agent,
    ) -> Dict[str, Any]:
        temporary_model_id = f"{candidate['candidate_id']}_session"
        model_path = result.get("best_model_path") or result.get("model_path")
        if not model_path:
            raise ValueError(
                f"Candidate {candidate['candidate_id']} did not produce a model artifact path."
            )

        metrics_payload = (
            ((result.get("validation_assessment") or {}).get("aggregated_split_metrics"))
            or result.get("metrics")
            or {}
        )
        registry_toolkit = self._get_registry_toolkit()
        registry_payload = result.get("recommended_registry_payload") or {}
        estimator = {"estimator": candidate["estimator"]} if "estimator" in candidate else {}
        registry_toolkit.register_model(
            model_id=temporary_model_id,
            model_path=str(model_path),
            backend_name=candidate["backend_name"],
            task_type=task_type,
            smiles_columns=[smiles_column],
            target_columns=list(target_columns),
            description=f"Benchmark candidate {candidate['candidate_id']} trained under {benchmark_protocol}.",
            tags={
                "workflow_kind": "benchmark",
                "candidate_id": candidate["candidate_id"],
                **estimator,
                "representation_name": candidate["representation_name"],
            },
            version="1.0.0",
            status=((result.get("validation_assessment") or {}).get("governance") or {}).get(
                "recommended_status",
                "experimental",
            ),
            owner="qsar_training_agent",
            source=result.get("candidate_train_csv") or result.get("train_csv"),
            known_metrics=metrics_payload if isinstance(metrics_payload, dict) else {},
            training_data_summary={
                **(registry_payload.get("training_data_summary") or {}),
                **endpoint,
                "workflow_kind": "benchmark",
                "candidate_id": candidate["candidate_id"],
                **estimator,
                "representation_name": candidate["representation_name"],
                "benchmark_dataset_name": _benchmark_dataset_token(train_csv),
                "benchmark_target_name": _benchmark_target_token(target_columns),
                "validation_protocol": benchmark_protocol,
                "validation_strategy": validation_strategy,
                "training_profile": training_profile,
                "campaign_root": str(campaign_root),
                "seed_policy": result.get("seed_policy") or campaign_seed_policy,
                "seed_policy_report": seed_policy_reporting_text(
                    result.get("seed_policy") or campaign_seed_policy
                ),
                "campaign_seed_policy": campaign_seed_policy,
                "reproducibility": seed_policy_reproducibility_metadata(
                    result.get("seed_policy") or campaign_seed_policy
                ),
                "feature_preparation": result.get("feature_preparation") or {},
                "feature_preparation_durations": result.get("feature_preparation_durations") or {},
                "trained_at": result.get("trained_at"),
            },
            inference_profile={
                "feature_columns": list(result.get("feature_columns") or []),
                "class_labels": list(result.get("class_labels") or []),
                **(registry_payload.get("inference_profile") or {}),
                **estimator,
                "categorical_feature_columns": list(
                    result.get("categorical_feature_columns") or []
                ),
                "representation_name": candidate["representation_name"],
            },
            selection_hints={
                "workflow_kind": "benchmark",
                "candidate_id": candidate["candidate_id"],
                **estimator,
                "representation_name": candidate["representation_name"],
            },
            applicability_domain=result.get("applicability_domain") or {},
            agent=agent,
        )
        persisted = registry_toolkit.persist_registered_model(
            model_id=temporary_model_id,
            display_name=self._display_name_for_candidate(
                candidate=candidate,
                target_columns=target_columns,
            ),
            version="1.0.0",
            agent=agent,
        )
        return persisted

    def _candidate_summary_row(
        self,
        *,
        candidate: Dict[str, Any],
        result: Dict[str, Any],
        persisted: Dict[str, Any],
        benchmark_protocol: str,
    ) -> Dict[str, Any]:
        validation_assessment = result.get("validation_assessment") or {}
        aggregated = validation_assessment.get("aggregated_split_metrics") or {}
        hardest_split = validation_assessment.get("hardest_split")
        hardest_family = aggregated.get(hardest_split) if hardest_split else None
        random_family = aggregated.get("random") or {}
        scaffold_family = aggregated.get("scaffold") or {}
        kmeans_family = aggregated.get("cluster_kmeans") or {}
        hardest_r2 = _safe_float(
            (hardest_family or {}).get("r2_mean") or (hardest_family or {}).get("r2")
        )
        hardest_balanced_accuracy = _safe_float(
            (hardest_family or {}).get("balanced_accuracy_mean")
            or (hardest_family or {}).get("balanced_accuracy")
        )
        delta_vs_random = validation_assessment.get("delta_vs_random") or {}
        hardest_delta_r2 = None
        hardest_delta_balanced_accuracy = None
        if hardest_split:
            hardest_delta_r2 = _safe_float((delta_vs_random.get(hardest_split) or {}).get("r2"))
            hardest_delta_balanced_accuracy = _safe_float(
                (delta_vs_random.get(hardest_split) or {}).get("balanced_accuracy")
            )

        row = {
            "candidate_id": candidate["candidate_id"],
            **({"estimator": candidate["estimator"]} if "estimator" in candidate else {}),
            "model_id": persisted.get("model_id"),
            "backend": candidate["backend_name"],
            "representation": candidate["representation_name"],
            "protocol": benchmark_protocol,
            "random_r2": _safe_float(random_family.get("r2_mean") or random_family.get("r2")),
            "scaffold_r2": _safe_float(scaffold_family.get("r2_mean") or scaffold_family.get("r2")),
            "cluster_kmeans_r2": _safe_float(
                kmeans_family.get("r2_mean") or kmeans_family.get("r2")
            ),
            "random_balanced_accuracy": _safe_float(
                random_family.get("balanced_accuracy_mean")
                or random_family.get("balanced_accuracy")
            ),
            "scaffold_balanced_accuracy": _safe_float(
                scaffold_family.get("balanced_accuracy_mean")
                or scaffold_family.get("balanced_accuracy")
            ),
            "cluster_kmeans_balanced_accuracy": _safe_float(
                kmeans_family.get("balanced_accuracy_mean")
                or kmeans_family.get("balanced_accuracy")
            ),
            "hardest_split": hardest_split,
            "hardest_split_r2": hardest_r2,
            "hardest_split_balanced_accuracy": hardest_balanced_accuracy,
            "delta_r2": hardest_delta_r2,
            "delta_balanced_accuracy": hardest_delta_balanced_accuracy,
            "roc_auc": _safe_float(
                (hardest_family or random_family).get("roc_auc_mean")
                or (hardest_family or random_family).get("roc_auc")
            ),
            "f1_macro": _safe_float(
                (hardest_family or random_family).get("f1_macro_mean")
                or (hardest_family or random_family).get("f1_macro")
            ),
            "random_family_r2_mean": _safe_float(random_family.get("r2_mean")),
            "random_family_r2_std": _safe_float(random_family.get("r2_std")),
            "random_family_balanced_accuracy_mean": _safe_float(
                random_family.get("balanced_accuracy_mean")
            ),
            "random_family_balanced_accuracy_std": _safe_float(
                random_family.get("balanced_accuracy_std")
            ),
            "train_time_s": _safe_float(
                (result.get("training_durations") or {}).get("total_duration_seconds")
            ),
            "status": persisted.get("status"),
            "internal_model_root": persisted.get("model_root"),
            "best_model_path": persisted.get("model_path"),
            "feature_cache_key": (result.get("feature_preparation") or {}).get("feature_cache_key"),
            "feature_cache_status": (result.get("feature_preparation") or {}).get(
                "feature_cache_status"
            ),
            "feature_cache_hits": (result.get("feature_preparation") or {}).get("cache_hits"),
            "feature_cache_misses": (result.get("feature_preparation") or {}).get("cache_misses"),
        }
        if candidate.get("clip_to_training_range"):
            row["clip_to_training_range"] = True
            for role, counts in result.get("feature_clipping", {}).items():
                row[f"{role}_rows_clipped"] = counts["n_rows_clipped"]
                row[f"{role}_values_clipped"] = counts["n_values_clipped"]
        return row

    def _compact_candidate_result(
        self,
        *,
        result: Dict[str, Any],
        row: Dict[str, Any],
    ) -> Dict[str, Any]:
        validation_assessment = result.get("validation_assessment") or {}
        split_summaries: List[Dict[str, Any]] = []
        for split_result in result.get("split_results") or []:
            metrics = (split_result.get("metrics") or {}).get("test") or {}
            split_summaries.append(
                {
                    "strategy_label": split_result.get("strategy_label"),
                    "test_count": split_result.get("test_count"),
                    **(
                        {"feature_clipping": split_result["feature_clipping"]}
                        if split_result.get("feature_clipping")
                        else {}
                    ),
                    "metrics": {
                        "r2": _safe_float(metrics.get("r2")),
                        "rmse": _safe_float(metrics.get("rmse")),
                        "mae": _safe_float(metrics.get("mae")),
                        "mse": _safe_float(metrics.get("mse")),
                        "balanced_accuracy": _safe_float(metrics.get("balanced_accuracy")),
                        "roc_auc": _safe_float(metrics.get("roc_auc")),
                        "f1_macro": _safe_float(metrics.get("f1_macro")),
                    },
                }
            )
        return {
            **{
                key: value
                for key, value in row.items()
                if key.startswith("selection_")
                or key == "clip_to_training_range"
                or key.endswith("_clipped")
            },
            "candidate_id": row.get("candidate_id"),
            **({"estimator": row["estimator"]} if "estimator" in row else {}),
            "model_id": row.get("model_id"),
            "backend_name": row.get("backend"),
            "representation_name": row.get("representation"),
            "status": row.get("status"),
            "hardest_split": row.get("hardest_split"),
            "hardest_split_r2": row.get("hardest_split_r2"),
            "hardest_split_balanced_accuracy": row.get("hardest_split_balanced_accuracy"),
            "random_r2": row.get("random_r2"),
            "random_balanced_accuracy": row.get("random_balanced_accuracy"),
            "scaffold_r2": row.get("scaffold_r2"),
            "scaffold_balanced_accuracy": row.get("scaffold_balanced_accuracy"),
            "cluster_kmeans_r2": row.get("cluster_kmeans_r2"),
            "cluster_kmeans_balanced_accuracy": row.get("cluster_kmeans_balanced_accuracy"),
            "delta_r2": row.get("delta_r2"),
            "delta_balanced_accuracy": row.get("delta_balanced_accuracy"),
            "roc_auc": row.get("roc_auc"),
            "f1_macro": row.get("f1_macro"),
            "train_time_s": row.get("train_time_s"),
            "governance": validation_assessment.get("governance"),
            "split_results": split_summaries,
            "internal_model_root": row.get("internal_model_root"),
            "best_model_path": row.get("best_model_path"),
            "feature_preparation": result.get("feature_preparation") or {},
        }

    def _rank_summary_rows(self, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        def sort_key(row: Dict[str, Any]) -> tuple[float, float, float, float, float]:
            classification_row = (
                row.get("hardest_split_balanced_accuracy") is not None
                or row.get("random_balanced_accuracy") is not None
            )
            hardest_metric = row.get(
                "hardest_split_balanced_accuracy" if classification_row else "hardest_split_r2"
            )
            delta_metric = row.get("delta_balanced_accuracy" if classification_row else "delta_r2")
            random_metric = row.get(
                "random_balanced_accuracy" if classification_row else "random_r2"
            )
            tie_breaker = row.get("roc_auc") if classification_row else None
            train_time = row.get("train_time_s")
            return (
                -(hardest_metric if hardest_metric is not None else float("-inf")),
                -(tie_breaker if tie_breaker is not None else float("-inf")),
                -(delta_metric if delta_metric is not None else float("-inf")),
                -(random_metric if random_metric is not None else float("-inf")),
                train_time if train_time is not None else float("inf"),
            )

        return sorted(rows, key=sort_key)

    def _resolve_recommendations(
        self,
        rows: List[Dict[str, Any]],
    ) -> Dict[str, Optional[str]]:
        ranked = self._rank_summary_rows(rows)
        best_overall = ranked[0]["candidate_id"] if ranked else None
        classification_rows = any(
            row.get("hardest_split_balanced_accuracy") is not None
            or row.get("random_balanced_accuracy") is not None
            for row in rows
        )
        best_hardest = max(
            rows,
            key=lambda row: (
                row.get(
                    "hardest_split_balanced_accuracy" if classification_rows else "hardest_split_r2"
                )
                if row.get(
                    "hardest_split_balanced_accuracy" if classification_rows else "hardest_split_r2"
                )
                is not None
                else float("-inf")
            ),
            default=None,
        )
        best_fast = min(
            rows,
            key=lambda row: (
                row.get("train_time_s") if row.get("train_time_s") is not None else float("inf")
            ),
            default=None,
        )
        best_stability = None
        stability_key = (
            "random_family_balanced_accuracy_std" if classification_rows else "random_family_r2_std"
        )
        stability_rows = [row for row in rows if row.get(stability_key) is not None]
        if stability_rows:
            best_stability = min(
                stability_rows,
                key=lambda row: row.get(stability_key, float("inf")),
            )

        return {
            "best_overall_candidate": best_overall,
            "best_hardest_split_candidate": best_hardest["candidate_id"] if best_hardest else None,
            "best_stability_candidate": best_stability["candidate_id"] if best_stability else None,
            "best_fast_candidate": best_fast["candidate_id"] if best_fast else None,
            "recommended_candidate_for_followup": best_overall,
        }

    def _render_benchmark_report(
        self,
        *,
        benchmark_protocol: str,
        validation_strategy: Optional[Dict[str, Any]],
        compute_environment: Dict[str, Any],
        candidate_rows: List[Dict[str, Any]],
        candidate_results: List[Dict[str, Any]],
        recommendations: Dict[str, Optional[str]],
        selection_comparability: Optional[str] = None,
        campaign_seed_policy: Dict[str, Any],
    ) -> str:
        lines: List[str] = []
        lines.append("# Benchmark QSAR Report")
        lines.append("")
        lines.append("## Executive summary")
        lines.append("")
        lines.append("- Workflow kind: `benchmark`")
        lines.append(f"- Effective protocol: `{benchmark_protocol}`")
        if validation_strategy:
            lines.append(
                f"- Effective validation strategy: `{json.dumps(validation_strategy, sort_keys=True)}`"
            )
        lines.append(f"- Candidates compared: `{len(candidate_rows)}`")
        lines.append(f"- {seed_policy_reporting_text(campaign_seed_policy)}")
        for key, value in recommendations.items():
            if value:
                lines.append(f"- {key.replace('_', ' ')}: `{value}`")
        lines.append("")
        lines.append("## Benchmark context")
        lines.append("")
        lines.append(f"- Execution environment: `{compute_environment.get('execution_env')}`")
        lines.append(f"- CPU count: `{compute_environment.get('cpu_count')}`")
        lines.append(f"- GPU available: `{compute_environment.get('gpu_available')}`")
        lines.append(f"- Suggested profile: `{compute_environment.get('suggested_profile')}`")
        lines.append(f"- Campaign seed: `{campaign_seed_policy.get('campaign_seed')}`")
        split_seed_text = ", ".join(
            f"{item.get('label')}={item.get('seed')}"
            for item in campaign_seed_policy.get("split_runs", [])
        )
        if split_seed_text:
            lines.append(f"- Shared split seeds: `{split_seed_text}`")
        cache_hits = sum(
            int(((result.get("feature_preparation") or {}).get("cache_hits") or 0))
            for result in candidate_results
        )
        cache_misses = sum(
            int(((result.get("feature_preparation") or {}).get("cache_misses") or 0))
            for result in candidate_results
        )
        if cache_hits or cache_misses:
            lines.append(f"- Feature cache hits/misses: `{cache_hits}` / `{cache_misses}`")
        lines.append("")
        lines.append("## Candidate inventory")
        lines.append("")
        for row in candidate_rows:
            lines.append(
                f"- `{row['candidate_id']}` — backend `{row['backend']}`, representation `{row['representation']}`, model `{row['model_id']}`"
            )
        lines.append("")
        lines.append("## Leaderboard")
        lines.append("")
        classification_rows = any(
            row.get("random_balanced_accuracy") is not None for row in candidate_rows
        )
        if candidate_rows and candidate_rows[0].get("selection_metric"):
            metric = candidate_rows[0]["selection_metric"]
            direction = candidate_rows[0]["selection_direction"]
            lines.append(
                f"Primary metric: {metric} ({direction}), averaged over validation splits."
            )
            lines.append("")
            lines.append("| Candidate | Validation score | Scored / expected splits |")
            lines.append("|---|---:|---:|")
            for row in candidate_rows:
                score = row["selection_score"]
                display = "unavailable" if score is None else f"{score:.6g}"
                lines.append(
                    f"| {row['candidate_id']} | {display} | {row['selection_scored_splits']} / {row['selection_expected_splits']} |"
                )
            if not recommendations.get("best_overall_candidate"):
                lines.append("")
                if selection_comparability == "different_validation_rows":
                    lines.append(
                        "Candidates were scored on different validation rows. No winner was selected."
                    )
                elif selection_comparability == "unverified_validation_rows":
                    lines.append(
                        "The identities or scored counts of validation rows could not be verified. No winner was selected."
                    )
                else:
                    lines.append("There is no unique winner on the requested validation metric.")
        elif classification_rows:
            lines.append(
                "| candidate_id | backend | representation | hardest_split | hardest_balanced_accuracy | random_balanced_accuracy | roc_auc | f1_macro | train_time_s | status |"
            )
            lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---|")
            for row in self._rank_summary_rows(candidate_rows):
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            str(row.get("candidate_id") or ""),
                            str(row.get("backend") or ""),
                            str(row.get("representation") or ""),
                            str(row.get("hardest_split") or ""),
                            (
                                f"{row['hardest_split_balanced_accuracy']:.3f}"
                                if row.get("hardest_split_balanced_accuracy") is not None
                                else ""
                            ),
                            (
                                f"{row['random_balanced_accuracy']:.3f}"
                                if row.get("random_balanced_accuracy") is not None
                                else ""
                            ),
                            f"{row['roc_auc']:.3f}" if row.get("roc_auc") is not None else "",
                            f"{row['f1_macro']:.3f}" if row.get("f1_macro") is not None else "",
                            (
                                f"{row['train_time_s']:.3f}"
                                if row.get("train_time_s") is not None
                                else ""
                            ),
                            str(row.get("status") or ""),
                        ]
                    )
                    + " |"
                )
        else:
            lines.append(
                "| candidate_id | backend | representation | hardest_split | hardest_split_r2 | random_r2 | scaffold_r2 | cluster_kmeans_r2 | delta_r2 | train_time_s | status |"
            )
            lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---|")
            for row in self._rank_summary_rows(candidate_rows):
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            str(row.get("candidate_id") or ""),
                            str(row.get("backend") or ""),
                            str(row.get("representation") or ""),
                            str(row.get("hardest_split") or ""),
                            (
                                f"{row['hardest_split_r2']:.3f}"
                                if row.get("hardest_split_r2") is not None
                                else ""
                            ),
                            f"{row['random_r2']:.3f}" if row.get("random_r2") is not None else "",
                            (
                                f"{row['scaffold_r2']:.3f}"
                                if row.get("scaffold_r2") is not None
                                else ""
                            ),
                            (
                                f"{row['cluster_kmeans_r2']:.3f}"
                                if row.get("cluster_kmeans_r2") is not None
                                else ""
                            ),
                            f"{row['delta_r2']:.3f}" if row.get("delta_r2") is not None else "",
                            (
                                f"{row['train_time_s']:.3f}"
                                if row.get("train_time_s") is not None
                                else ""
                            ),
                            str(row.get("status") or ""),
                        ]
                    )
                    + " |"
                )
        lines.append("")
        lines.append("## Split-by-split test metrics")
        lines.append("")
        for item in candidate_results:
            lines.append(f"### {item['candidate_id']}")
            lines.append("")
            lines.append(f"- backend: `{item['backend_name']}`")
            lines.append(f"- representation: `{item['representation_name']}`")
            validation_assessment = item.get("validation_assessment") or {}
            lines.append(f"- hardest split: `{validation_assessment.get('hardest_split')}`")
            for split_result in item.get("split_results") or []:
                metrics = (split_result.get("metrics") or {}).get("test") or {}
                if metrics.get("balanced_accuracy") is not None:
                    lines.append(
                        f"- `{split_result.get('strategy_label')}`: "
                        f"balanced_accuracy={metrics.get('balanced_accuracy')}, "
                        f"roc_auc={metrics.get('roc_auc')}, f1_macro={metrics.get('f1_macro')}"
                    )
                else:
                    lines.append(
                        f"- `{split_result.get('strategy_label')}`: "
                        f"R²={metrics.get('r2')}, RMSE={metrics.get('rmse')}, MAE={metrics.get('mae')}, MSE={metrics.get('mse')}"
                    )
            lines.append("")
        lines.append("## Governance and recommendation")
        lines.append("")
        for key, value in recommendations.items():
            if value:
                lines.append(f"- {key.replace('_', ' ')}: `{value}`")
        lines.append("")
        lines.append("## Artifact and model-path appendix")
        lines.append("")
        for row in candidate_rows:
            lines.append(f"### {row['candidate_id']}")
            lines.append("")
            lines.append(f"- model_id: `{row['model_id']}`")
            lines.append(f"- internal_model_root: `{row['internal_model_root']}`")
            lines.append(f"- best_model_path: `{row['best_model_path']}`")
            lines.append("")
        return "\n".join(lines).strip() + "\n"

    def _nested_benchmark(
        self,
        *,
        request: QsariaBenchmarkRequest,
        validation: NestedCVValidation,
        train_csv: str,
        output_dir: str,
        bundle_dir: Optional[str],
        agent: Agent,
        training_profile: str,
        campaign_seed_policy: Dict[str, Any],
        endpoint: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Compare complete nested evaluations without registering an outer-fold estimator."""
        root = Path(output_dir).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        default_metric = "rmse" if request.task_type == "regression" else "balanced_accuracy"
        metric = request.selection_metric or (
            request.scorecard_presentation.metric
            if request.scorecard_presentation
            else default_metric
        )
        direction = _selection_direction(metric)
        n_trials = request.nested_search_trials or DEFAULT_NESTED_SEARCH_TRIALS
        excluded = []
        candidates = []
        available = self.training_toolkit.backend_mapping()
        for backend in request.backends:
            availability = "unsupported"
            if backend not in {"lightgbm", "sklearn"}:
                reason = "Nested cross-validation supports LightGBM and scikit-learn."
            elif len(request.target_columns) != 1:
                reason = f"Nested {backend} evaluation requires exactly one target."
            elif backend not in available or not available[backend].is_available():
                availability = "unavailable"
                reason = f"{backend} is unavailable in this runtime."
            elif backend == "sklearn":
                candidates.extend(
                    sklearn_benchmark_candidates(
                        request.sklearn_estimators,
                        include_candidate_variants=request.include_candidate_variants,
                        clip_estimators=request.sklearn_clip_estimators,
                    )
                )
                continue
            else:
                candidates.extend(
                    self._expand_lightgbm_candidates(
                        include_candidate_variants=request.include_candidate_variants,
                        training_profile=training_profile,
                    )
                )
                continue
            excluded.append(
                {
                    "backend_name": backend,
                    "status": availability,
                    "reason": reason,
                    "n_fits": 0,
                }
            )

        ensembles = sklearn_nested_ensembles(
            request.nested_ensemble_estimators,
            include_candidate_variants=request.include_candidate_variants,
        )
        member_ids = {member for ensemble in ensembles for member in ensemble["member_ids"]}
        verified_members = {}
        rows = []
        if candidates:
            with S3.open(_agent_storage_path(train_csv), "r") as handle:
                observations = pd.read_csv(handle, usecols=request.target_columns)[
                    request.target_columns[0]
                ]
        for candidate in candidates:
            trials = 1 if candidate.get("estimator") == "dummy" else n_trials
            budget = estimate_validation_budget(
                validation, candidate_count=trials, backend_name=candidate["backend_name"]
            )
            row = {
                **candidate,
                "selection_score": None,
                "outer_fold_assignment_digest": None,
                "planned_fits": budget["estimated_fits"],
                "n_fits": None,
            }
            rows.append(row)
            started = time.monotonic()
            try:
                result = self._train_candidate(
                    candidate=candidate,
                    train_csv=train_csv,
                    task_type=request.task_type,
                    smiles_column=request.smiles_column,
                    target_columns=request.target_columns,
                    candidate_dir=root / candidate["candidate_id"],
                    validation=validation,
                    endpoint=endpoint,
                    selection_metric=metric,
                    nested_search_trials=n_trials,
                    compute=request.compute,
                    agent=agent,
                    bundle_dir=bundle_dir,
                )
            except Exception as exc:
                logger.exception("Nested evaluation failed for %s", candidate["candidate_id"])
                row.update(status="failed", reason=str(exc))
                continue
            finally:
                row["train_time_s"] = round(time.monotonic() - started, 3)
            nested = result.get("nested_cv") or {}
            row.update(
                {
                    key: nested.get(key)
                    for key in (
                        "n_fits",
                        "n_rows",
                        "n_outer_folds",
                        "n_inner_folds",
                        "search_trials_per_outer",
                        "outer_oof_predictions_path",
                        "outer_fold_metrics_path",
                        "fold_manifest_path",
                    )
                }
            )
            row["outer_oof_metrics"] = nested.get("outer_oof_metrics") or {}
            clipping = nested.get("feature_clipping", {}).get("outer_oof", {})
            if clipping:
                row["n_rows_clipped"] = clipping.get("n_rows_clipped")
                row["n_values_clipped"] = clipping.get("n_values_clipped")
            try:
                if (
                    nested.get("n_outer_folds") != validation.n_outer_folds
                    or nested.get("n_inner_folds") != validation.n_inner_folds
                ):
                    raise ValueError(
                        "The recorded inner or outer fold count differs from the requested protocol."
                    )
                score, digest, frame = _nested_outer_score(
                    nested,
                    observations=observations,
                    metric=metric,
                    task_type=request.task_type,
                    folds=validation.n_outer_folds,
                )
            except (OSError, ValueError, TypeError, KeyError) as exc:
                row.update(status="unverified", reason=str(exc))
            else:
                row.update(
                    status="evaluated", selection_score=score, outer_fold_assignment_digest=digest
                )
                if candidate["candidate_id"] in member_ids:
                    verified_members[candidate["candidate_id"]] = row, frame

        for ensemble in ensembles:
            ensemble["aggregation_strategy"] = (
                "mean" if request.task_type == "regression" else "soft_vote"
            )
            row = {
                **ensemble,
                "selection_score": None,
                "outer_fold_assignment_digest": None,
                "planned_fits": 0,
                "n_fits": 0,
            }
            try:
                details = evaluate_nested_ensemble(
                    candidate=ensemble,
                    verified_members=verified_members,
                    request=request,
                    validation=validation,
                    metric=metric,
                    folder=root / ensemble["candidate_id"],
                )
            except (OSError, ValueError, TypeError, KeyError) as exc:
                row.update(status="unverified", reason=str(exc))
            else:
                row.update(status="evaluated", **details)
            rows.append(row)
        candidates.extend(ensembles)
        scored = [row for row in rows if row["status"] == "evaluated"]
        assignments = {row["outer_fold_assignment_digest"] for row in scored}
        winners = []
        if not rows:
            status = "unavailable"
        elif len(assignments) > 1:
            status = "incomparable"
        elif len(scored) != len(rows):
            status = "incomplete"
        else:
            rows.sort(key=lambda row: row["selection_score"], reverse=direction == "maximize")
            winners = [
                row["candidate_id"]
                for row in rows
                if row["selection_score"] == rows[0]["selection_score"]
            ]
            status = "selected" if len(winners) == 1 else "tied"
        winner = winners[0] if status == "selected" else None
        warning = (
            _NESTED_SELECTION_WARNING
            if len(scored) > 1 and status in {"selected", "tied"}
            else None
        )
        known_fits = [
            row["n_fits"] for row in rows if type(row["n_fits"]) is int and row["n_fits"] >= 0
        ]
        costs = {
            "planned_fits": sum(row["planned_fits"] for row in rows),
            "n_fits": sum(known_fits) if len(known_fits) == len(rows) else None,
            "reported_fits": sum(known_fits),
            "candidates_with_unreported_fits": len(rows) - len(known_fits),
            "search_trials_per_outer_fold": n_trials,
        }
        report_path = root / "benchmark_report.md"
        leaderboard_path = root / "leaderboard.csv"
        summary_path = root / "benchmark_summary.json"
        result = {
            "workflow_kind": "benchmark",
            "validation_protocol": "nested_cv",
            "validation_strategy_type": "nested_cv",
            "validation_strategy": canonical_validation_strategy(validation),
            "evaluation_only": True,
            "train_csv": train_csv,
            "task_type": request.task_type,
            "target_columns": list(request.target_columns),
            "smiles_column": request.smiles_column,
            **endpoint,
            "selection_metric": metric,
            "selection_direction": direction,
            "selection_partition": "outer_oof",
            "selection_aggregation": "pooled_outer_oof",
            "selection_status": status,
            "selection_warning": warning,
            "tied_candidates": winners if status == "tied" else [],
            "best_overall_candidate": winner,
            "recommended_candidate_for_followup": winner,
            "campaign_seed_policy": campaign_seed_policy,
            "cost": costs,
            "candidate_inventory": candidates,
            "excluded_backends": excluded,
            "candidate_results": rows,
            "leaderboard": rows,
            "persisted_model_mapping": [],
            "output_dir": str(root),
            "leaderboard_path": str(leaderboard_path),
            "report_path": str(report_path),
            "summary_path": str(summary_path),
        }
        _write_nested_benchmark_artifacts(result)
        return result

    def benchmark_qsar_models(
        self,
        train_csv: str,
        request: QsariaBenchmarkRequest,
        output_dir: str = ".files/benchmark_output",
        bundle_dir: Optional[str] = None,
        agent: Optional[Agent] = None,
    ) -> Dict[str, Any]:
        """Run a multi-backend benchmark campaign for a QSAR-ready dataset."""
        if isinstance(request, dict):
            request = QsariaBenchmarkRequest.model_validate(request)
        if agent is None:
            raise ValueError("Agent is required when running a benchmark campaign")
        task_type = request.task_type
        target_columns = list(request.target_columns)
        smiles_column = request.smiles_column
        requested_backends = list(request.backends)
        requested_tabicl_variants = list(request.tabicl_candidate_variants)
        include_candidate_variants = request.include_candidate_variants
        selection_metric = request.selection_metric
        if not selection_metric and "sklearn" in requested_backends:
            selection_metric = (
                request.scorecard_presentation.metric
                if request.scorecard_presentation
                else "rmse" if task_type == "regression" else "balanced_accuracy"
            )
        selection_direction = _selection_direction(selection_metric) if selection_metric else None
        endpoint = request.model_dump(
            include={"unit", "absolute_error_tolerance", "scorecard_presentation"},
            exclude_none=True,
        )
        # The policy resolver deterministically derives every fold seed from this base.
        # Replay the same base in each candidate's public training request.
        seed = request.validation.seed
        if seed is None and isinstance(request.validation, NestedCVValidation):
            seed = 42  # Match direct nested evaluation and the protocol preview.
        generated_seed = seed is None
        if seed is None:
            seed = secrets.randbelow(SEED_MAX - SEED_MIN + 1) + SEED_MIN
        effective_seed = max(SEED_MIN, min(SEED_MAX, seed))
        validation = request.validation.model_copy(update={"seed": effective_seed})
        validation_strategy = canonical_validation_strategy(validation)

        compute_payload = self._resolve_compute_profile()
        effective_training_profile = (
            compute_payload["training_profile"]
            if request.compute.profile == "auto"
            else request.compute.profile
        )
        protocol_policy = resolve_validation_strategy(
            requested_protocol="standard_qsar",
            validation_strategy=validation_strategy,
            training_profile=effective_training_profile,
            seed_policy_mode="generated_per_benchmark_campaign",
            base_seed=effective_seed,
        )
        benchmark_protocol = protocol_policy["protocol"]
        effective_include_candidate_variants = include_candidate_variants
        campaign_seed_policy = protocol_policy["seed_policy"]
        campaign_seed_policy.update(campaign_seed=effective_seed, shared_across_candidates=True)
        if generated_seed:
            campaign_seed_policy.update(
                mode="generated_per_benchmark_campaign",
                reproducibility_note="One generated campaign seed determines each candidate’s validation splits.",
            )
        campaign_seed_policy["reporting_text"] = seed_policy_reporting_text(campaign_seed_policy)
        if isinstance(validation, NestedCVValidation):
            return self._nested_benchmark(
                request=request,
                validation=validation,
                train_csv=train_csv,
                output_dir=output_dir,
                bundle_dir=bundle_dir,
                agent=agent,
                training_profile=effective_training_profile,
                campaign_seed_policy=campaign_seed_policy,
                endpoint=endpoint,
            )
        selection_policy = (
            {
                "selection_metric": selection_metric,
                "selection_direction": selection_direction,
                "selection_partition": "validation",
                "selection_aggregation": "mean_over_planned_validation_splits",
            }
            if selection_metric
            else {}
        )

        candidates = self._expand_candidates(
            task_type=task_type,
            target_columns=target_columns,
            requested_backends=requested_backends,
            include_candidate_variants=effective_include_candidate_variants,
            requested_tabicl_variants=requested_tabicl_variants,
            sklearn_estimators=request.sklearn_estimators,
            sklearn_clip_estimators=request.sklearn_clip_estimators,
            training_profile=effective_training_profile,
        )
        if not candidates:
            raise ValueError("No compatible benchmark candidates are available.")

        campaign_root = Path(output_dir).expanduser().resolve()
        campaign_root.mkdir(parents=True, exist_ok=True)

        candidate_rows: List[Dict[str, Any]] = []
        candidate_results: List[Dict[str, Any]] = []
        compact_candidate_results: List[Dict[str, Any]] = []
        persisted_model_mapping: List[Dict[str, Any]] = []

        total_candidates = len(candidates)
        for candidate_index, candidate in enumerate(candidates, start=1):
            candidate_dir = campaign_root / candidate["candidate_id"]
            candidate_dir.mkdir(parents=True, exist_ok=True)
            logger.info(
                "Benchmark progress: candidate %d/%d - %s (backend=%s, representation=%s) starting.",
                candidate_index,
                total_candidates,
                candidate["candidate_id"],
                candidate["backend_name"],
                candidate["representation_name"],
            )
            try:
                result = self._train_candidate(
                    candidate=candidate,
                    train_csv=train_csv,
                    task_type=task_type,
                    smiles_column=smiles_column,
                    target_columns=target_columns,
                    candidate_dir=candidate_dir,
                    validation=validation,
                    endpoint=endpoint,
                    selection_metric=selection_metric,
                    compute=request.compute,
                    agent=agent,
                    bundle_dir=bundle_dir,
                )
            except Exception:
                logger.exception(
                    "Benchmark progress: candidate %d/%d - %s failed.",
                    candidate_index,
                    total_candidates,
                    candidate["candidate_id"],
                )
                raise
            persisted = self._register_and_persist_candidate(
                candidate=candidate,
                result=result,
                train_csv=train_csv,
                benchmark_protocol=benchmark_protocol,
                validation_strategy=protocol_policy.get("validation_strategy"),
                campaign_root=campaign_root,
                task_type=task_type,
                smiles_column=smiles_column,
                target_columns=target_columns,
                training_profile=effective_training_profile,
                campaign_seed_policy=campaign_seed_policy,
                endpoint=endpoint,
                agent=agent,
            )
            result["candidate_id"] = candidate["candidate_id"]
            result["backend_name"] = candidate["backend_name"]
            result["representation_name"] = candidate["representation_name"]
            candidate_results.append(result)
            candidate_row = self._candidate_summary_row(
                candidate=candidate,
                result=result,
                persisted=persisted,
                benchmark_protocol=benchmark_protocol,
            )
            if selection_metric:
                candidate_row.update(selection_policy)
                expected = len(protocol_policy["split_runs"])
                evidence = _validation_evidence(result)
                candidate_row.update(_validation_score(evidence, selection_metric, expected))
                candidate_row["selection_validation_rows_digest"] = (
                    _validation_rows_digest(
                        evidence,
                        expected=expected,
                        sample_counts=candidate_row["selection_sample_counts"],
                        train_csv=train_csv,
                        smiles_column=smiles_column,
                        target_columns=target_columns,
                        task_type=task_type,
                    )
                    if candidate_row["selection_score"] is not None
                    else None
                )
            candidate_rows.append(candidate_row)
            compact_candidate_results.append(
                self._compact_candidate_result(
                    result=result,
                    row=candidate_row,
                )
            )
            logger.info(
                "Benchmark progress: candidate %d/%d - %s completed (status=%s, hardest_split_r2=%s).",
                candidate_index,
                total_candidates,
                candidate["candidate_id"],
                persisted.get("status"),
                candidate_row.get("hardest_split_r2"),
            )
            persisted_model_mapping.append(
                {
                    "candidate_id": candidate["candidate_id"],
                    **({"estimator": candidate["estimator"]} if "estimator" in candidate else {}),
                    "model_id": persisted.get("model_id"),
                    "backend_name": candidate["backend_name"],
                    "representation_name": candidate["representation_name"],
                    "internal_model_root": persisted.get("model_root"),
                    "catalog_status": persisted.get("status"),
                    "best_model_path": persisted.get("model_path"),
                }
            )

        if selection_metric:
            ranked_rows = sorted(
                candidate_rows,
                key=lambda row: (
                    row["selection_score"] is None,
                    (row["selection_score"] or 0.0)
                    * (1 if selection_direction == "minimize" else -1),
                    row["candidate_id"],
                ),
            )
            scored = [row for row in ranked_rows if row["selection_score"] is not None]
            winners = [
                row["candidate_id"]
                for row in scored
                if row["selection_score"] == scored[0]["selection_score"]
            ]
            digests = {row["selection_validation_rows_digest"] for row in scored}
            if len(digests - {None}) > 1:
                comparability = "different_validation_rows"
            elif None in digests or (
                "sklearn" in requested_backends and 0 < len(scored) < len(candidate_rows)
            ):
                comparability = "unverified_validation_rows"
            elif len(scored) > 1:
                comparability = "verified"
            else:
                comparability = "not_applicable"
            if comparability in {"different_validation_rows", "unverified_validation_rows"}:
                winners = []
                status = "incomparable"
                ranked_rows = sorted(candidate_rows, key=lambda row: row["candidate_id"])
            elif len(winners) == 1:
                status = "selected"
            else:
                status = "tied" if winners else "unavailable"
            winner = winners[0] if status == "selected" else None
            selection_policy["selection_status"] = status
            selection_policy["selection_comparability"] = comparability
            selection_policy["tied_candidates"] = winners if len(winners) > 1 else []
            recommendations = {
                "best_overall_candidate": winner,
                "recommended_candidate_for_followup": winner,
                "best_hardest_split_candidate": None,
                "best_stability_candidate": None,
                "best_fast_candidate": None,
            }
        else:
            ranked_rows = self._rank_summary_rows(candidate_rows)
            recommendations = self._resolve_recommendations(ranked_rows)
        feature_cache = {
            "feature_cache_dir": str(campaign_root / "feature_cache"),
            "cache_hits": sum(int(row.get("feature_cache_hits") or 0) for row in candidate_rows),
            "cache_misses": sum(
                int(row.get("feature_cache_misses") or 0) for row in candidate_rows
            ),
        }

        leaderboard_path = campaign_root / "leaderboard.csv"
        pd.DataFrame(ranked_rows).to_csv(leaderboard_path, index=False)

        report_path = campaign_root / "benchmark_report.md"
        report_path.write_text(
            self._render_benchmark_report(
                benchmark_protocol=benchmark_protocol,
                validation_strategy=protocol_policy.get("validation_strategy"),
                compute_environment=compute_payload["compute_environment"],
                candidate_rows=ranked_rows,
                candidate_results=candidate_results,
                recommendations=recommendations,
                selection_comparability=selection_policy.get("selection_comparability"),
                campaign_seed_policy=campaign_seed_policy,
            )
        )

        benchmark_summary = {
            "workflow_kind": "benchmark",
            **endpoint,
            **selection_policy,
            "validation_protocol": benchmark_protocol,
            "train_csv": train_csv,
            "task_type": task_type,
            "target_columns": target_columns,
            "smiles_column": smiles_column,
            "compute_environment": compute_payload["compute_environment"],
            "training_profile": effective_training_profile,
            "campaign_seed_policy": campaign_seed_policy,
            "validation_strategy": protocol_policy.get("validation_strategy"),
            "validation_strategy_type": protocol_policy.get("validation_strategy_type"),
            "validation_aggregation": protocol_policy.get("aggregation"),
            "seed_policy_report": seed_policy_reporting_text(campaign_seed_policy),
            "reproducibility": seed_policy_reproducibility_metadata(campaign_seed_policy),
            "candidate_inventory": [
                {
                    "candidate_id": candidate["candidate_id"],
                    **({"estimator": candidate["estimator"]} if "estimator" in candidate else {}),
                    "backend_name": candidate["backend_name"],
                    "representation_name": candidate["representation_name"],
                    "validation_protocol": benchmark_protocol,
                    "training_profile": effective_training_profile,
                }
                for candidate in candidates
            ],
            "candidate_results": compact_candidate_results,
            "persisted_model_mapping": persisted_model_mapping,
            "feature_cache": feature_cache,
            "leaderboard_path": str(leaderboard_path),
            "report_path": str(report_path),
            **recommendations,
        }
        summary_path = campaign_root / "benchmark_summary.json"
        summary_path.write_text(json.dumps(benchmark_summary, indent=2) + "\n")

        return {
            "workflow_kind": "benchmark",
            **endpoint,
            **selection_policy,
            "validation_protocol": benchmark_protocol,
            "output_dir": str(campaign_root),
            "campaign_seed_policy": campaign_seed_policy,
            "validation_strategy": protocol_policy.get("validation_strategy"),
            "validation_strategy_type": protocol_policy.get("validation_strategy_type"),
            "validation_aggregation": protocol_policy.get("aggregation"),
            "seed_policy_report": seed_policy_reporting_text(campaign_seed_policy),
            "reproducibility": seed_policy_reproducibility_metadata(campaign_seed_policy),
            "candidate_results": compact_candidate_results,
            "leaderboard": ranked_rows,
            "persisted_model_mapping": persisted_model_mapping,
            "feature_cache": feature_cache,
            "leaderboard_path": str(leaderboard_path),
            "summary_path": str(summary_path),
            "report_path": str(report_path),
            **recommendations,
        }
