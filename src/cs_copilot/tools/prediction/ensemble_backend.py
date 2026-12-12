#!/usr/bin/env python
# coding: utf-8
"""Post-hoc consensus ensemble backend for catalogued QSAR models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import numpy as np
import pandas as pd

from cs_copilot.tools.features.molecular_feature_toolkit import MolecularFeatureToolkit

from .applicability_domain import advanced_representation_name, prepare_advanced_features
from .backend import (
    BackendNotAvailableError,
    InvalidPredictionInputError,
    PredictionBackend,
    PredictionExecutionError,
    PredictionModelRecord,
    PredictionTaskSpec,
)
from .backend_capabilities import (
    BACKEND_CAPABILITIES,
    BackendCapabilities,
    backend_requires_feature_preparation,
    enrich_backend_environment,
)
from .backend_factory import build_default_component_backends
from .prediction_rows import ROW_ID, align_rows
from .qsar_training_policy import safe_slug
from .tabular_representations import TABULAR_REPRESENTATIONS
from .training_orchestration import (
    classification_probabilities_from_frame,
    classification_probability_columns,
    is_classification_task,
    json_safe_label,
    label_key,
)


def _read_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(Path(path).expanduser())


def _prediction_column(frame: pd.DataFrame, target_columns: list[str]) -> str:
    if "prediction" in frame.columns:
        return "prediction"
    for column in target_columns:
        if column in frame.columns:
            return column
    numeric = [
        column
        for column in frame.columns
        if column != ROW_ID and pd.api.types.is_numeric_dtype(frame[column])
    ]
    if numeric:
        return numeric[-1]
    raise InvalidPredictionInputError(
        "Component prediction output does not contain a numeric prediction column."
    )


def _component_representation(component: Dict[str, Any]) -> str:
    sources = [
        component,
        component.get("inference_profile") or {},
        component.get("training_data_summary") or {},
        component.get("selection_hints") or {},
    ]
    for source in sources:
        for key in ("representation_name", "representation"):
            value = (source or {}).get(key)
            if value:
                return str(value)
    for key in ("model_id", "display_name", "description"):
        value = component.get(key)
        if value and any(token in str(value).lower() for token in ("morgan", "rdkit")):
            return str(value)
    return ""


def _expected_feature_columns(record: PredictionModelRecord) -> list[str]:
    profile = record.inference_profile or {}
    columns = profile.get("feature_columns") or profile.get("features") or []
    return [str(column) for column in columns]


def _component_probabilities(
    frame: pd.DataFrame, record: PredictionModelRecord, labels: list[Any], strategy: str
) -> Optional[np.ndarray]:
    """Map named class probabilities (or a legacy binary score) to the ensemble class order."""
    member_labels = record.inference_profile.get("class_labels") or []
    if (
        labels
        and member_labels
        and {label_key(v) for v in labels} != {label_key(v) for v in member_labels}
    ):
        raise InvalidPredictionInputError("Member and ensemble class labels differ.")
    probabilities = classification_probabilities_from_frame(frame, member_labels or labels)
    if probabilities is not None and labels:
        positions = [label_key(c) for c in probabilities.columns]
        probabilities = probabilities.iloc[
            :, [positions.index(label_key(label)) for label in labels]
        ]

    if probabilities is None and len(labels) == 2 and "positive_probability" in frame:
        # Legacy majority-vote manifests specified positive-class order only at ensemble level.
        if len(member_labels) == 2 or strategy == "majority_vote":
            positive_label = (member_labels or labels)[1]
            positive = pd.to_numeric(frame["positive_probability"], errors="raise")
            if label_key(positive_label) != label_key(labels[1]):
                positive = 1 - positive
            probabilities = pd.DataFrame({labels[0]: 1 - positive, labels[1]: positive})
    if probabilities is None:
        if strategy == "soft_vote":
            raise InvalidPredictionInputError(
                "Soft voting needs probabilities for each recorded class."
            )
        return None
    matrix = probabilities.to_numpy(dtype=float)
    if (
        not np.isfinite(matrix).all()
        or (matrix < 0).any()
        or (matrix > 1).any()
        or not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-6, rtol=0)
    ):
        raise InvalidPredictionInputError("Invalid per-class probabilities.")
    return matrix


def _finite_float(value: Any) -> Optional[float]:
    if pd.isna(value):
        return None
    return float(value)


def _numeric_summary(series: pd.Series) -> Dict[str, Optional[float]]:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return {"min": None, "max": None, "mean": None, "median": None, "q90": None, "q95": None}
    return {
        "min": _finite_float(values.min()),
        "max": _finite_float(values.max()),
        "mean": _finite_float(values.mean()),
        "median": _finite_float(values.median()),
        "q90": _finite_float(values.quantile(0.90)),
        "q95": _finite_float(values.quantile(0.95)),
    }


class EnsembleBackend(PredictionBackend):
    """Aggregate predictions from already-persisted component models."""

    backend_name = "ensemble"

    def __init__(
        self,
        backends: Optional[Dict[str, PredictionBackend]] = None,
        *,
        backend_capabilities: Optional[Mapping[str, BackendCapabilities]] = None,
    ) -> None:
        self.backends = build_default_component_backends() if backends is None else backends
        self.backend_capabilities: Dict[str, BackendCapabilities] = {
            **BACKEND_CAPABILITIES,
            **dict(backend_capabilities or {}),
        }
        self.feature_toolkit = MolecularFeatureToolkit()

    def is_available(self) -> bool:
        return True

    def describe_environment(self) -> Dict[str, Any]:
        return enrich_backend_environment(
            self.backend_name,
            {
                "backend_name": self.backend_name,
                "available": True,
                "component_backends": {
                    name: backend.describe_environment() for name, backend in self.backends.items()
                },
            },
            registry=self.backend_capabilities,
        )

    def _requires_feature_preparation(self, backend_name: str) -> bool:
        try:
            return backend_requires_feature_preparation(
                backend_name,
                registry=self.backend_capabilities,
            )
        except KeyError as exc:
            raise InvalidPredictionInputError(
                f"Backend `{backend_name}` is configured but has no registered capabilities."
            ) from exc

    def validate_model_path(self, model_path: str) -> Path:
        path = Path(model_path).expanduser()
        if not path.exists():
            raise InvalidPredictionInputError(f"Ensemble model path does not exist: {model_path}")
        if path.name != "ensemble.json":
            raise InvalidPredictionInputError(
                "Ensemble model artifact must be named ensemble.json."
            )
        payload = self._load_payload(path)
        if int(payload.get("schema_version", 0)) != 1:
            raise InvalidPredictionInputError("Unsupported ensemble schema_version.")
        if payload.get("ensemble_kind") not in {
            "catalog_consensus_regression",
            "catalog_consensus_classification",
        }:
            raise InvalidPredictionInputError("Unsupported ensemble_kind for this V1 backend.")
        if payload.get("ensemble_kind") == "catalog_consensus_regression" and payload.get(
            "aggregation_strategy"
        ) not in {"median", "mean"}:
            raise InvalidPredictionInputError("Regression aggregation must be mean or median.")
        if payload.get("ensemble_kind") == "catalog_consensus_classification" and payload.get(
            "aggregation_strategy"
        ) not in {"majority_vote", "soft_vote"}:
            raise InvalidPredictionInputError(
                "Classification aggregation must be majority_vote or soft_vote."
            )
        components = payload.get("components")
        if not isinstance(components, list) or not components:
            raise InvalidPredictionInputError("Ensemble must contain at least one component.")
        return path.resolve()

    def _load_payload(self, path: Path) -> Dict[str, Any]:
        try:
            payload = json.loads(path.read_text())
        except Exception as exc:
            raise InvalidPredictionInputError(f"Could not read ensemble.json: {exc}") from exc
        if not isinstance(payload, dict):
            raise InvalidPredictionInputError("ensemble.json must contain a JSON object.")
        return payload

    def _component_record(
        self, component: Dict[str, Any], ensemble_record: PredictionModelRecord
    ) -> PredictionModelRecord:
        task_payload = component.get("task") or {}
        profile = dict(component.get("inference_profile") or {})
        for key in ("representation_name", "generator_recipe"):
            if component.get(key):
                profile.setdefault(key, component[key])
        return PredictionModelRecord(
            model_id=str(component.get("model_id")),
            backend_name=str(component.get("backend_name")),
            model_path=str(component.get("model_path")),
            metadata_path=component.get("metadata_path"),
            display_name=component.get("display_name"),
            description=component.get("description"),
            version=component.get("version"),
            status=component.get("status", "workflow_demo"),
            known_metrics=dict(component.get("known_metrics") or {}),
            training_data_summary=dict(component.get("training_data_summary") or {}),
            inference_profile=profile,
            selection_hints=dict(component.get("selection_hints") or {}),
            applicability_domain=dict(component.get("applicability_domain") or {}),
            task=PredictionTaskSpec(
                task_type=task_payload.get("task_type") or ensemble_record.task.task_type,
                smiles_columns=task_payload.get("smiles_columns")
                or ensemble_record.task.smiles_columns,
                target_columns=task_payload.get("target_columns")
                or ensemble_record.task.target_columns,
            ),
        )

    def accepts_precomputed_input(
        self, model_record: PredictionModelRecord, source_df: pd.DataFrame
    ) -> bool:
        """A descriptor-only table is usable if it supplies every member's required inputs."""
        payload = self._load_payload(self.validate_model_path(model_record.model_path))
        for component in payload["components"]:
            record = self._component_record(component, model_record)
            backend = self.backends.get(record.backend_name)
            if backend is None or not self._requires_feature_preparation(record.backend_name):
                return False
            columns = _expected_feature_columns(record)
            if columns and all(column in source_df for column in columns):
                continue
            accepts = getattr(backend, "accepts_precomputed_input", None)
            if accepts is None or not accepts(record, source_df):
                return False
        return True

    def _prepare_component_input_csv(
        self,
        *,
        backend_name: str,
        component: Dict[str, Any],
        record: PredictionModelRecord,
        source_csv: str,
        source_df: pd.DataFrame,
        work_dir: Path,
        slug: str,
        feature_cache: Dict[str, str],
        prefer_rdkit_all: bool,
        advanced_cache: Optional[Dict[tuple[str, str], pd.DataFrame]] = None,
    ) -> str:
        if not self._requires_feature_preparation(backend_name):
            return source_csv

        expected_columns = _expected_feature_columns(record)
        if expected_columns and all(column in source_df.columns for column in expected_columns):
            return source_csv

        if advanced_representation_name(record):
            assembled = prepare_advanced_features(
                source_df, record, expected_columns, cache=advanced_cache
            )
            component_input = work_dir / "_feature_inputs" / f"{slug}_input.csv"
            component_input.parent.mkdir(parents=True, exist_ok=True)
            assembled.to_csv(component_input, index=False)
            return str(component_input)

        representation = _component_representation(component).strip().lower()
        spec = TABULAR_REPRESENTATIONS.get(representation)
        needs_binary = (
            spec.use_morgan_binary
            if spec
            else ("morgan" in representation or any(c.startswith("fp_") for c in expected_columns))
        )
        needs_count = (
            spec.use_morgan_count if spec else any(c.startswith("cfp_") for c in expected_columns)
        )
        needs_rdkit = (
            spec.use_rdkit
            if spec
            else ("rdkit" in representation or any(c.startswith("desc_") for c in expected_columns))
        )
        if not (needs_binary or needs_count or needs_rdkit):
            return source_csv
        if "smiles" not in source_df.columns:
            accepts = getattr(self.backends[backend_name], "accepts_precomputed_input", None)
            if accepts is not None and accepts(record, source_df):
                return source_csv
            raise InvalidPredictionInputError(
                f"Cannot prepare tabular features for `{record.model_id}`: normalized `smiles` column is missing."
            )

        feature_dir = work_dir / "_feature_inputs"
        feature_dir.mkdir(parents=True, exist_ok=True)
        feature_csvs: list[str] = []

        identity_columns = ["smiles", ROW_ID] if ROW_ID in source_df else ["smiles"]
        for kind, prefix, needed in (
            ("binary", "fp_", needs_binary),
            ("count", "cfp_", needs_count),
        ):
            if not needed:
                continue
            cache_key = f"morgan_{kind}_radius2_2048"
            if cache_key not in feature_cache:
                result = self.feature_toolkit.smiles_to_morgan_fingerprints(
                    input_csv=source_csv,
                    smiles_column="smiles",
                    output_csv=str(feature_dir / f"{cache_key}.csv"),
                    fingerprint_kind=kind,
                    feature_prefix=prefix,
                    input_columns_to_keep=identity_columns,
                )
                feature_cache[cache_key] = str(result["output_csv"])
            feature_csvs.append(feature_cache[cache_key])

        if needs_rdkit:
            descriptor_set = "all" if "all" in representation else "basic"
            if (
                descriptor_set == "basic"
                and len([c for c in expected_columns if c.startswith("desc_")]) > 10
            ):
                descriptor_set = "all"
            if descriptor_set == "basic" and prefer_rdkit_all:
                descriptor_set = "all"
            cache_key = f"rdkit_{descriptor_set}"
            if cache_key not in feature_cache:
                result = self.feature_toolkit.smiles_to_rdkit_descriptors(
                    input_csv=source_csv,
                    smiles_column="smiles",
                    output_csv=str(feature_dir / f"rdkit_{descriptor_set}.csv"),
                    descriptor_set=descriptor_set,
                    input_columns_to_keep=identity_columns,
                )
                feature_cache[cache_key] = str(result["output_csv"])
            feature_csvs.append(feature_cache[cache_key])

        assembled = source_df.copy().reset_index(drop=True)
        for feature_csv in feature_csvs:
            feature_df = _read_csv(feature_csv).reset_index(drop=True)
            if len(feature_df) != len(assembled):
                raise InvalidPredictionInputError(
                    f"Feature table `{feature_csv}` has {len(feature_df)} rows for {len(assembled)} inputs."
                )
            if ROW_ID in source_df and ROW_ID in feature_df:
                feature_df = align_rows(source_df, feature_df)
            elif "smiles" in feature_df.columns and not feature_df["smiles"].equals(
                assembled["smiles"]
            ):
                raise InvalidPredictionInputError(
                    f"Feature table `{feature_csv}` is not aligned with the ensemble input SMILES order."
                )
            feature_columns = [
                column
                for column in feature_df.columns
                if column != "smiles" and column not in assembled.columns
            ]
            assembled = pd.concat([assembled, feature_df[feature_columns]], axis=1)

        missing_after_prepare = [
            column for column in expected_columns if column not in assembled.columns
        ]
        if missing_after_prepare:
            raise InvalidPredictionInputError(
                f"Could not prepare all required feature columns for `{record.model_id}`: {missing_after_prepare}"
            )

        component_input = feature_dir / f"{slug}_input.csv"
        assembled.to_csv(component_input, index=False)
        return str(component_input)

    def _top_disagreement_rows(
        self,
        *,
        source_df: pd.DataFrame,
        aggregate: pd.DataFrame,
        limit: int = 5,
    ) -> list[Dict[str, Any]]:
        if "ensemble_prediction_std" not in aggregate.columns:
            return []
        rows: list[Dict[str, Any]] = []
        sorted_indices = (
            aggregate["ensemble_prediction_std"].sort_values(ascending=False).head(limit).index
        )
        id_columns = [
            column
            for column in ("Molecule Name", "molecule_name", "OCNT_ID", "id", "smiles")
            if column in source_df.columns
        ]
        for index in sorted_indices:
            item: Dict[str, Any] = {"row_index": int(index)}
            for column in id_columns:
                item[column] = source_df.iloc[int(index)][column]
            item["ensemble_prediction_median"] = _finite_float(
                aggregate.iloc[int(index)]["ensemble_prediction_median"]
            )
            item["ensemble_prediction_std"] = _finite_float(
                aggregate.iloc[int(index)]["ensemble_prediction_std"]
            )
            item["ensemble_prediction_min"] = _finite_float(
                aggregate.iloc[int(index)]["ensemble_prediction_min"]
            )
            item["ensemble_prediction_max"] = _finite_float(
                aggregate.iloc[int(index)]["ensemble_prediction_max"]
            )
            rows.append(item)
        return rows

    def predict_from_csv(
        self,
        input_csv: str,
        model_record: PredictionModelRecord,
        preds_path: str,
        *,
        return_uncertainty: bool = False,
    ) -> Dict[str, Any]:
        ensemble_path = self.validate_model_path(model_record.model_path)
        payload = self._load_payload(ensemble_path)
        ensemble_kind = str(payload.get("ensemble_kind") or "")
        task_is_classification = (
            ensemble_kind == "catalog_consensus_classification"
            or is_classification_task(model_record.task.task_type)
        )
        strategy = payload["aggregation_strategy"]
        labels = payload.get("class_labels") or []
        if strategy == "soft_vote" and len(labels) < 2:
            raise InvalidPredictionInputError("Soft voting requires a recorded class vocabulary.")
        components = payload.get("components") or []
        output_path = Path(preds_path).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        work_dir = output_path.parent / f"{output_path.stem}_components"
        work_dir.mkdir(parents=True, exist_ok=True)

        input_path = Path(input_csv).expanduser()
        component_input_csv = str(input_path.resolve()) if input_path.exists() else input_csv
        source_df = _read_csv(component_input_csv)
        component_columns: Dict[str, pd.Series] = {}
        component_probability_columns: Dict[str, pd.Series] = {}
        class_probabilities: list[np.ndarray] = []
        component_paths: Dict[str, str] = {}
        component_input_paths: Dict[str, str] = {}
        component_summaries: list[Dict[str, Any]] = []
        feature_cache: Dict[str, str] = {}
        advanced_cache: Dict[tuple[str, str], pd.DataFrame] = {}
        prefer_rdkit_all = False
        for component in components:
            backend_name = str(component.get("backend_name") or "")
            if backend_name not in self.backends:
                continue
            if not self._requires_feature_preparation(backend_name):
                continue
            record = self._component_record(component, model_record)
            representation = _component_representation(component).strip().lower()
            expected_columns = _expected_feature_columns(record)
            if (
                "rdkit_all" in representation
                or len([c for c in expected_columns if c.startswith("desc_")]) > 10
            ):
                prefer_rdkit_all = True
                break
        failures: list[str] = []

        for component in components:
            backend_name = str(component.get("backend_name") or "")
            backend = self.backends.get(backend_name)
            if backend is None:
                failures.append(
                    f"{component.get('model_id')}: unsupported backend `{backend_name}`"
                )
                continue
            record = self._component_record(component, model_record)
            slug = (
                safe_slug(
                    str(
                        component.get("component_slug") or component.get("model_id") or backend_name
                    )
                )
                or backend_name
            )
            component_path = work_dir / f"{slug}_predictions.csv"
            try:
                prepared_input_csv = self._prepare_component_input_csv(
                    backend_name=backend_name,
                    component=component,
                    record=record,
                    source_csv=component_input_csv,
                    source_df=source_df,
                    work_dir=work_dir,
                    slug=slug,
                    feature_cache=feature_cache,
                    advanced_cache=advanced_cache,
                    prefer_rdkit_all=prefer_rdkit_all,
                )
                backend.predict_from_csv(
                    input_csv=prepared_input_csv,
                    model_record=record,
                    preds_path=str(component_path),
                    return_uncertainty=False,
                )
                frame = _read_csv(component_path)
                if ROW_ID in source_df:
                    frame = align_rows(source_df, frame)
                if task_is_classification:
                    column = (
                        "prediction"
                        if "prediction" in frame.columns
                        else next(
                            (
                                target
                                for target in record.task.target_columns
                                if target in frame.columns
                            ),
                            None,
                        )
                    )
                    if column is None:
                        raise InvalidPredictionInputError(
                            f"Component `{record.model_id}` did not return a classification prediction column."
                        )
                    values = frame[column].map(json_safe_label)
                    probabilities = _component_probabilities(frame, record, labels, strategy)
                    if probabilities is not None:
                        class_probabilities.append(probabilities)
                        if len(labels) == 2:
                            component_probability_columns[f"positive_probability_{slug}"] = (
                                pd.Series(probabilities[:, 1])
                            )
                    elif not labels and "positive_probability" in frame:
                        component_probability_columns[f"positive_probability_{slug}"] = (
                            pd.to_numeric(frame["positive_probability"])
                        )
                else:
                    column = _prediction_column(frame, record.task.target_columns)
                    values = pd.to_numeric(frame[column], errors="coerce")
                if values.isna().any() or (
                    not task_is_classification and not np.isfinite(values).all()
                ):
                    raise InvalidPredictionInputError("Missing or non-finite member prediction.")
                if len(values) != len(source_df):
                    raise InvalidPredictionInputError(
                        f"Component `{record.model_id}` returned {len(values)} predictions for {len(source_df)} inputs."
                    )
                if f"prediction_{slug}" in component_columns:
                    raise InvalidPredictionInputError(f"Duplicate component identifier: {slug}")
                component_columns[f"prediction_{slug}"] = values.reset_index(drop=True)
                component_paths[slug] = str(component_path)
                component_input_paths[slug] = prepared_input_csv
                component_summaries.append(
                    {
                        "model_id": record.model_id,
                        "component_slug": slug,
                        "backend_name": backend_name,
                        "estimator": component.get("estimator")
                        or record.inference_profile.get("estimator"),
                        "representation_name": _component_representation(component) or "unknown",
                        "prediction_column": f"prediction_{slug}",
                        "predictions_path": str(component_path),
                        "input_csv": prepared_input_csv,
                        "status": "ok",
                    }
                )
            except Exception as exc:
                failures.append(f"{component.get('model_id')}: {exc}")

        if failures:
            raise PredictionExecutionError(
                "Ensemble component inference failed: " + " | ".join(failures)
            )
        if not component_columns:
            raise PredictionExecutionError("No component predictions were produced.")

        component_df = pd.DataFrame(component_columns)
        if task_is_classification:
            mean_probabilities = (
                np.mean(class_probabilities, axis=0)
                if len(class_probabilities) == len(component_columns)
                else None
            )
            if strategy == "soft_vote":
                winner = pd.Series([labels[i] for i in np.argmax(mean_probabilities, axis=1)])
            else:
                modes = component_df.mode(axis=1, dropna=True)
                winner = modes[0] if 0 in modes.columns else pd.Series([None] * len(component_df))
            vote_fraction = component_df.eq(winner, axis=0).sum(axis=1) / float(
                len(component_columns)
            )
            aggregate = pd.DataFrame(
                {
                    "prediction": winner,
                    "ensemble_prediction_class": winner,
                    "ensemble_vote_fraction": vote_fraction,
                    "ensemble_component_count": len(component_columns),
                }
            )
            if mean_probabilities is not None:
                for index, column in enumerate(classification_probability_columns(labels)):
                    aggregate[column] = mean_probabilities[:, index]
            if component_probability_columns:
                probability_df = pd.DataFrame(component_probability_columns)
                aggregate["positive_probability"] = probability_df.mean(axis=1, skipna=True)
                aggregate["ensemble_positive_probability_std"] = probability_df.std(
                    axis=1, ddof=0
                ).fillna(0.0)
                component_df = pd.concat([component_df, probability_df], axis=1)
        else:
            aggregate = pd.DataFrame(
                {
                    "prediction": (
                        component_df.mean(axis=1)
                        if strategy == "mean"
                        else component_df.median(axis=1)
                    ),
                    "ensemble_prediction_median": component_df.median(axis=1),
                    "ensemble_prediction_mean": component_df.mean(axis=1),
                    "ensemble_prediction_std": component_df.std(axis=1, ddof=0),
                    "ensemble_prediction_min": component_df.min(axis=1),
                    "ensemble_prediction_max": component_df.max(axis=1),
                    "ensemble_component_count": len(component_columns),
                }
            )
        result_df = pd.concat([aggregate, component_df], axis=1)
        if ROW_ID in source_df:
            result_df[ROW_ID] = source_df[ROW_ID].to_numpy()
        result_df.to_csv(output_path, index=False)
        ensemble_inference_summary = {
            "report_kind": "ensemble_inference",
            "model_id": model_record.model_id,
            "target_columns": list(model_record.task.target_columns),
            "task_type": model_record.task.task_type,
            "rows_in": int(len(source_df)),
            "rows_predicted": int(len(result_df)),
            "rows_failed": 0,
            "aggregation_strategy": strategy,
            "official_prediction_column": (
                "ensemble_prediction_class"
                if task_is_classification
                else f"ensemble_prediction_{strategy}"
            ),
            "uncertainty_strategy": (
                "vote_fraction" if task_is_classification else "component_disagreement_std"
            ),
            "uncertainty_note": (
                "ensemble_vote_fraction is component agreement, not calibrated predictive uncertainty."
                if task_is_classification
                else "ensemble_prediction_std is inter-component disagreement, not calibrated predictive uncertainty."
            ),
            "component_count": len(component_columns),
            "components": component_summaries,
            "output_columns": list(result_df.columns),
            "prediction_summary": (
                aggregate["ensemble_prediction_class"].value_counts(dropna=False).to_dict()
                if task_is_classification
                else _numeric_summary(aggregate["prediction"])
            ),
            "disagreement_summary": (
                _numeric_summary(aggregate["ensemble_vote_fraction"])
                if task_is_classification
                else _numeric_summary(aggregate["ensemble_prediction_std"])
            ),
            "top_disagreement_rows": (
                []
                if task_is_classification
                else self._top_disagreement_rows(
                    source_df=source_df,
                    aggregate=aggregate,
                )
            ),
            "applicability_domain_applied": False,
        }
        return {
            "backend_name": self.backend_name,
            "predictions_path": str(output_path),
            "component_prediction_paths": component_paths,
            "component_input_paths": component_input_paths,
            "components": component_summaries,
            "component_count": len(component_columns),
            "aggregation_strategy": strategy,
            "uncertainty_strategy": (
                "vote_fraction" if task_is_classification else "component_disagreement_std"
            ),
            "ensemble_inference_summary": ensemble_inference_summary,
            "download_file_ref": str(output_path),
            "download_file_tag": f"<file>{output_path}</file>",
            "return_uncertainty": return_uncertainty,
        }

    def train_model(self, request) -> Dict[str, Any]:
        raise BackendNotAvailableError(
            "EnsembleBackend is post-hoc only and does not train component models."
        )
