#!/usr/bin/env python
# coding: utf-8
"""Shared orchestration helpers for QSAR training toolkits.

This module intentionally keeps backend-specific training logic out of the
common layer. It centralizes the small, repeated orchestration pieces that all
training backends need: argument normalization, profile application, primary
artifact materialization, applicability-domain construction, plotting, summary
writing, and bundle file collection.
"""

from __future__ import annotations

import json
import math
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import quote

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import average_precision_score, log_loss, matthews_corrcoef

from .applicability_domain import (
    QSAR_ROW_ID_COLUMN,
    append_ad_scores_to_csv,
    build_modern_ad_plots,
    fit_modern_applicability_domain,
    metrics_by_ad_status,
    score_modern_applicability_domain,
)
from .backend import PredictionTaskSpec
from .qsar_plots import build_qsar_training_plots
from .qsar_training_policy import describe_compute_environment, resolve_training_profile, safe_slug

CLASSIFICATION_TASK_TYPES = {
    "classification",
    "binary_classification",
    "multiclass",
    "multiclass_classification",
}
MULTICLASS_TASK_TYPES = {"multiclass", "multiclass_classification"}


def strip_unnamed_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy without CSV index columns such as ``Unnamed: 0``."""
    return df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed:")].copy()


def normalize_task_type(task_type: str) -> str:
    normalized = str(task_type or "").strip().lower()
    if normalized in {"binary_classification", "classification"}:
        return "classification"
    if normalized in MULTICLASS_TASK_TYPES:
        return "multiclass_classification"
    return normalized or "regression"


def is_classification_task(task_type: str) -> bool:
    return str(task_type or "").strip().lower() in CLASSIFICATION_TASK_TYPES


def is_multiclass_task(task_type: str) -> bool:
    return str(task_type or "").strip().lower() in MULTICLASS_TASK_TYPES


def classification_task_kind(task_type: str, class_count: Optional[int] = None) -> str:
    if is_multiclass_task(task_type) or (class_count is not None and class_count > 2):
        return "multiclass_classification"
    if is_classification_task(task_type):
        return "binary_classification"
    return "regression"


def normalize_classification_label(value: Any) -> Any:
    if value is None or pd.isna(value):
        return None
    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            pass
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def label_key(value: Any) -> str:
    value = normalize_classification_label(value)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return json.dumps(value, sort_keys=True, default=str)


def json_safe_label(value: Any) -> Any:
    value = normalize_classification_label(value)
    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            pass
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def sort_class_labels(labels: Sequence[Any]) -> List[Any]:
    unique = {label_key(label): normalize_classification_label(label) for label in labels}
    values = list(unique.values())
    if len(values) == 2:
        negative_tokens = {"0", "false", "f", "no", "n", "inactive", "negative", "neg", "control"}
        positive_tokens = {"1", "true", "t", "yes", "y", "active", "positive", "pos"}

        def polarity(value: Any) -> Optional[int]:
            token = str(json_safe_label(value)).strip().lower()
            if token in negative_tokens:
                return 0
            if token in positive_tokens:
                return 1
            return None

        polarities = [polarity(value) for value in values]
        if set(polarities) == {0, 1}:
            return [
                value
                for _, value in sorted(
                    zip(polarities, values, strict=False), key=lambda item: item[0]
                )
            ]
    return sorted(values, key=lambda value: (str(type(value)), str(value)))


def resolve_class_labels(series: pd.Series) -> List[Any]:
    labels = [normalize_classification_label(value) for value in series.tolist()]
    return sort_class_labels([label for label in labels if label is not None])


def encode_classification_labels(
    series: pd.Series,
    class_labels: Sequence[Any],
) -> Tuple[pd.Series, Dict[str, int]]:
    mapping = {label_key(label): index for index, label in enumerate(class_labels)}

    def _encode(value: Any) -> Optional[int]:
        key = label_key(value)
        return mapping.get(key)

    encoded = series.map(_encode)
    return encoded, {str(json_safe_label(label)): index for index, label in enumerate(class_labels)}


def decode_classification_labels(codes: Sequence[Any], class_labels: Sequence[Any]) -> pd.Series:
    labels = list(class_labels)

    def _decode(code: Any) -> Any:
        try:
            index = int(code)
        except (TypeError, ValueError):
            return None
        return json_safe_label(labels[index]) if 0 <= index < len(labels) else None

    return pd.Series([_decode(code) for code in codes])


def classification_probability_column(
    class_label: Any,
    class_index: int,
    *,
    target_column: Optional[str] = None,
    primary_target: bool = True,
) -> str:
    """Return the canonical per-class probability column name."""
    label_slug = safe_slug(str(json_safe_label(class_label))) or f"class_{class_index}"
    prefix = "" if primary_target else f"{target_column}_"
    return f"{prefix}probability_{label_slug}"


def classification_probability_columns(
    class_labels: Sequence[Any],
    *,
    target_column: Optional[str] = None,
    primary_target: bool = True,
) -> list[str]:
    """Preserve historical names where unique; encode the original label on slug collisions."""
    names = [
        classification_probability_column(
            label, index, target_column=target_column, primary_target=primary_target
        )
        for index, label in enumerate(class_labels)
    ]
    counts = Counter(names)
    prefix = "" if primary_target else f"{target_column}_"
    # A tilde cannot occur in a legacy slug. The encoded label is independent of class order.
    return [
        name if counts[name] == 1 else f"{prefix}probability_~{quote(label_key(label), safe='')}"
        for label, name in zip(class_labels, names, strict=True)
    ]


def classification_probabilities_from_frame(
    frame: pd.DataFrame,
    class_labels: Sequence[Any],
    *,
    target_column: Optional[str] = None,
    primary_target: bool = True,
) -> Optional[pd.DataFrame]:
    """Read probabilities by class name, including the original TabICL column format."""
    canonical_names = classification_probability_columns(
        class_labels, target_column=target_column, primary_target=primary_target
    )
    if (
        canonical_names
        and len(set(canonical_names)) == len(canonical_names)
        and all(name in frame for name in canonical_names)
    ):
        return frame.loc[:, canonical_names].set_axis(class_labels, axis=1)
    # Historical outputs used either normalized names or the original TabICL label text.
    columns = []
    prefix = "" if primary_target else f"{target_column}_"
    for index, label in enumerate(class_labels):
        canonical = classification_probability_column(
            label, index, target_column=target_column, primary_target=primary_target
        )
        original = f"{prefix}probability_{json_safe_label(label)}"
        column = next((name for name in (original, canonical) if name in frame), None)
        if column is None or column in columns:
            return None
        columns.append(column)
    if not columns:
        return None
    return frame.loc[:, columns].set_axis(class_labels, axis=1)


def build_classification_prediction_frame(
    *,
    predicted_codes: Sequence[Any],
    class_labels: Sequence[Any],
    target_column: str,
    probabilities: Optional[pd.DataFrame] = None,
    primary_target: bool = True,
) -> pd.DataFrame:
    """Build the shared canonical prediction columns for a classification target."""
    codes = pd.to_numeric(pd.Series(predicted_codes), errors="coerce").astype("Int64")
    predicted_labels = decode_classification_labels(codes.tolist(), class_labels)
    output = pd.DataFrame(
        {
            f"{target_column}_prediction": predicted_labels,
            f"{target_column}_prediction_class_code": codes,
        }
    )
    if primary_target:
        output["prediction"] = predicted_labels
        output[target_column] = predicted_labels
        output["prediction_class_code"] = codes

    if probabilities is not None:
        probability_frame = probabilities.reset_index(drop=True)
        names = classification_probability_columns(
            class_labels, target_column=target_column, primary_target=primary_target
        )
        for index, name in enumerate(names[: probability_frame.shape[1]]):
            output[name] = pd.to_numeric(probability_frame.iloc[:, index], errors="coerce")
        if len(class_labels) == 2 and probability_frame.shape[1] >= 2:
            positive_column = (
                "positive_probability"
                if primary_target
                else f"{target_column}_positive_probability"
            )
            output[positive_column] = pd.to_numeric(probability_frame.iloc[:, 1], errors="coerce")
    return output


def normalize_json_list_argument(
    value: Optional[Sequence[Any] | str],
    *,
    argument_name: str,
    coerce_numbers: bool = False,
    allow_scalar: bool = True,
    allow_comma_separated: bool = True,
) -> Optional[List[Any]]:
    """Normalize a list-like tool argument.

    Agents often pass list arguments as real lists, JSON strings, scalar
    strings, or comma-separated strings. This helper accepts those safe forms
    and raises a clear error for unsupported shapes.
    """
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        try:
            parsed: Any = json.loads(stripped)
        except json.JSONDecodeError:
            if allow_comma_separated and "," in stripped:
                items = [item.strip() for item in stripped.split(",") if item.strip()]
            elif allow_scalar:
                items = [stripped]
            else:
                raise ValueError(
                    f"{argument_name} must be a list or a JSON-encoded list."
                ) from None
        else:
            if isinstance(parsed, list):
                items = parsed
            elif allow_scalar and isinstance(parsed, (str, int, float, bool)):
                items = [parsed]
            else:
                raise ValueError(
                    f"{argument_name} must be a list, scalar string, or JSON-encoded list."
                )
    elif isinstance(value, Sequence):
        items = list(value)
    else:
        raise ValueError(f"{argument_name} must be a list, scalar string, or JSON-encoded list.")

    if coerce_numbers:
        return [float(item) for item in items]
    return items


TrainingDefaultsProvider = Callable[[str], Dict[str, Any]]
TrainingProfileLimiter = Callable[[str, Dict[str, Any], bool], Dict[str, Any]]


def apply_training_profile(
    resolved_parameters: Optional[Mapping[str, Any]],
    *,
    defaults_for_profile: TrainingDefaultsProvider,
    limit_profile_args: Optional[TrainingProfileLimiter] = None,
    compute_environment: Optional[Dict[str, Any]] = None,
    protected_profiles: Iterable[str] = ("heavy_validation", "benchmark"),
) -> Dict[str, Any]:
    """Apply shared training-profile resolution around backend-specific defaults."""
    requested = dict(resolved_parameters or {})
    requested_profile = requested.pop("training_profile", None)
    requested_validation_protocol = requested.pop("validation_protocol", None)
    allow_heavy_compute = bool(requested.pop("allow_heavy_compute", False))

    compute_env = compute_environment or describe_compute_environment()
    resolved = resolve_training_profile(compute_env)
    profile = requested_profile or resolved["profile"]

    if not allow_heavy_compute and profile in set(protected_profiles):
        profile = resolved["profile"]

    merged = {
        **defaults_for_profile(profile),
        **requested,
    }
    if limit_profile_args is not None:
        merged = limit_profile_args(profile, merged, allow_heavy_compute)

    return {
        "compute_environment": compute_env,
        "training_profile": profile,
        "profile_reason": resolved["reason"],
        "validation_protocol": requested_validation_protocol,
        "resolved_parameters": merged,
    }


def materialize_primary_protocol_artifacts(
    *,
    root_output_dir: Path,
    primary_run: Mapping[str, Any],
    model_filename: str,
) -> Dict[str, Optional[str]]:
    """Copy primary-run artifacts to canonical root-level locations."""
    root_model_dir = root_output_dir / "model_0"
    root_model_dir.mkdir(parents=True, exist_ok=True)

    file_map = {
        primary_run.get("model_path")
        or primary_run.get("best_model_path"): root_model_dir / model_filename,
        primary_run.get("validation_predictions_path"): root_model_dir
        / "validation_predictions.csv",
        primary_run.get("test_predictions_path"): root_model_dir / "test_predictions.csv",
        primary_run.get("config_path"): root_output_dir / "config.toml",
        primary_run.get("splits_path"): root_output_dir / "splits.json",
    }
    copied: Dict[str, Optional[str]] = {
        "best_model_path": None,
        "validation_predictions_path": None,
        "test_predictions_path": None,
        "config_path": None,
        "splits_path": None,
    }

    for source_raw, target_path in file_map.items():
        if not source_raw:
            continue
        source_path = Path(str(source_raw)).expanduser()
        if not source_path.exists():
            continue
        if source_path.resolve() != target_path.resolve():
            target_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, target_path)
        if target_path == root_model_dir / model_filename:
            copied["best_model_path"] = str(target_path)
        elif target_path.name == "validation_predictions.csv":
            copied["validation_predictions_path"] = str(target_path)
        elif target_path.name == "test_predictions.csv":
            copied["test_predictions_path"] = str(target_path)
        elif target_path.name == "config.toml":
            copied["config_path"] = str(target_path)
        elif target_path.name == "splits.json":
            copied["splits_path"] = str(target_path)
    return copied


def compute_regression_metrics(
    y_true: pd.Series,
    y_pred: pd.Series,
    *,
    target_column: Optional[str] = None,
    absolute_error_tolerance: Optional[float] = None,
) -> Dict[str, Any]:
    """Score finite paired observations; bias is predicted minus observed."""
    if absolute_error_tolerance is not None and (
        not math.isfinite(absolute_error_tolerance) or absolute_error_tolerance < 0
    ):
        raise ValueError("absolute_error_tolerance must be finite and nonnegative.")
    actual_values = pd.to_numeric(y_true, errors="coerce")
    predicted_values = pd.to_numeric(y_pred, errors="coerce")
    valid_mask = np.isfinite(actual_values) & np.isfinite(predicted_values)
    if not valid_mask.any():
        return {"n": 0}

    actual = actual_values[valid_mask].astype(float)
    predicted = predicted_values[valid_mask].astype(float)
    residuals = actual - predicted
    mse = float((residuals.pow(2)).mean())
    mae = float(residuals.abs().mean())
    rae_denom = float((actual - float(actual.mean())).abs().sum())
    rae_num = float(residuals.abs().sum())
    centered = actual - float(actual.mean())
    ss_tot = float((centered.pow(2)).sum())
    ss_res = float((residuals.pow(2)).sum())
    spearman = None
    kendall = None
    if actual.nunique() > 1 and predicted.nunique() > 1:
        spearman = float(spearmanr(actual, predicted).statistic)
        kendall = float(kendalltau(actual, predicted).statistic)
    metrics = {
        "mse": mse,
        "mae": mae,
        "bias": -float(residuals.mean()),
        "rae": float(rae_num / rae_denom) if rae_denom > 0 else None,
        "rmse": float(math.sqrt(mse)),
        "r2": float(1.0 - (ss_res / ss_tot)) if ss_tot > 0 else None,
        "spearman": spearman,
        "kendall": kendall,
        "n": int(valid_mask.sum()),
        **({"target_column": target_column} if target_column else {}),
    }
    if absolute_error_tolerance is not None:
        metrics["absolute_error_tolerance"] = float(absolute_error_tolerance)
        metrics["within_tolerance"] = float(residuals.abs().le(absolute_error_tolerance).mean())
    return metrics


def _binary_roc_auc(y_true_codes: pd.Series, positive_scores: pd.Series) -> Optional[float]:
    aligned = pd.DataFrame({"y": y_true_codes, "score": positive_scores}).dropna()
    if aligned.empty:
        return None
    positives = int((aligned["y"] == 1).sum())
    negatives = int((aligned["y"] == 0).sum())
    if positives == 0 or negatives == 0:
        return None
    ranks = aligned["score"].rank(method="average")
    rank_sum_pos = float(ranks[aligned["y"] == 1].sum())
    return float((rank_sum_pos - positives * (positives + 1) / 2.0) / (positives * negatives))


def compute_classification_metrics(
    y_true: pd.Series,
    y_pred: pd.Series,
    *,
    class_labels: Optional[Sequence[Any]] = None,
    positive_scores: Optional[pd.Series] = None,
    positive_probabilities: Optional[pd.Series] = None,
    class_probabilities: Optional[pd.DataFrame] = None,
    target_column: Optional[str] = None,
) -> Dict[str, Any]:
    """Score paired labels. Probability columns are keyed by the original class labels.

    Binary scores refer to class_labels[1]. A decision score may be inside
    [0, 1] without being a probability. Brier score requires probabilities.
    Per-class metrics with a zero denominator are undefined. Macro averages
    include defined classes, so balanced accuracy averages recall over
    observed classes, and macro F1 includes classes observed or predicted.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("Classification observations and predictions must have the same length.")
    truth = y_true.reset_index(drop=True).map(normalize_classification_label)
    pred = y_pred.reset_index(drop=True).map(normalize_classification_label)
    labels = (
        list(class_labels)
        if class_labels is not None
        else resolve_class_labels(pd.concat([truth, pred], ignore_index=True))
    )

    true_codes, _ = encode_classification_labels(truth, labels)
    pred_codes, _ = encode_classification_labels(pred, labels)
    valid = true_codes.notna() & pred_codes.notna()
    true_codes = true_codes[valid].astype(int)
    pred_codes = pred_codes[valid].astype(int)
    if true_codes.empty:
        return {"n": 0}

    rows: List[Dict[str, Any]] = []
    recalls: List[float] = []
    precisions: List[float] = []
    f1_values: List[float] = []
    for class_index, class_label in enumerate(labels):
        tp = int(((true_codes == class_index) & (pred_codes == class_index)).sum())
        fp = int(((true_codes != class_index) & (pred_codes == class_index)).sum())
        fn = int(((true_codes == class_index) & (pred_codes != class_index)).sum())
        support = int((true_codes == class_index).sum())
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / support if support else None
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
        if precision is not None:
            precisions.append(precision)
        if recall is not None:
            recalls.append(recall)
        if f1 is not None:
            f1_values.append(f1)
        rows.append(
            {
                "class_label": json_safe_label(class_label),
                "support": support,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )

    accuracy = float((true_codes == pred_codes).mean())
    metrics: Dict[str, Any] = {
        "accuracy": accuracy,
        "mcc": (
            float(matthews_corrcoef(true_codes, pred_codes))
            if true_codes.nunique() > 1 and pred_codes.nunique() > 1
            else None
        ),
        "balanced_accuracy": float(sum(recalls) / len(recalls)) if recalls else None,
        "precision_macro": float(sum(precisions) / len(precisions)) if precisions else None,
        "recall_macro": float(sum(recalls) / len(recalls)) if recalls else None,
        "f1_macro": float(sum(f1_values) / len(f1_values)) if f1_values else None,
        "n": int(len(true_codes)),
        "num_classes": len(labels),
        "class_count": len(labels),
        "class_labels": [json_safe_label(label) for label in labels],
        "class_counts": {
            str(json_safe_label(labels[index])): int((true_codes == index).sum())
            for index in range(len(labels))
        },
        "per_class": rows,
        **({"target_column": target_column} if target_column else {}),
    }
    if len(labels) == 2:
        pos_label = labels[1]
        binary_row = rows[1]
        metrics.update(
            {
                "positive_class": json_safe_label(pos_label),
                "negative_class": json_safe_label(labels[0]),
                "precision": binary_row["precision"],
                "recall": binary_row["recall"],
                "f1": binary_row["f1"],
                "prevalence": float(true_codes.eq(1).mean()),
            }
        )
    probabilities = None
    if class_probabilities is not None and len(class_probabilities) == len(truth):
        column_keys = [label_key(column) for column in class_probabilities.columns]
        label_keys = [label_key(label) for label in labels]
        if len(set(column_keys)) == len(column_keys) and set(column_keys) == set(label_keys):
            probabilities = class_probabilities.iloc[
                :, [column_keys.index(key) for key in label_keys]
            ]
            probabilities = (
                probabilities.reset_index(drop=True)
                .loc[valid]
                .apply(pd.to_numeric, errors="coerce")
            )
            valid_probabilities = (
                probabilities.ge(0).all(axis=1)
                & probabilities.le(1).all(axis=1)
                & probabilities.notna().all(axis=1)
                & np.isclose(probabilities.sum(axis=1), 1.0, rtol=0, atol=1e-6)
            )
            probabilities = probabilities.loc[valid_probabilities]
    if len(labels) == 2:
        scores = None
        probability_scores = None
        if probabilities is not None:
            probability_scores = probabilities.iloc[:, 1]
        elif positive_probabilities is not None and len(positive_probabilities) == len(truth):
            probability_scores = pd.to_numeric(
                positive_probabilities.reset_index(drop=True).loc[valid], errors="coerce"
            )
            probability_scores = probability_scores.loc[probability_scores.between(0, 1)]
        if probability_scores is not None:
            scores = probability_scores
        if positive_scores is not None and len(positive_scores) == len(truth):
            scores = pd.to_numeric(
                positive_scores.reset_index(drop=True).loc[valid], errors="coerce"
            )
            scores = scores.loc[np.isfinite(scores)]
        if scores is not None:
            metrics["n_scores"] = len(scores)
            scored_truth = true_codes.loc[scores.index]
            if not scored_truth.empty:
                metrics["score_prevalence"] = float(scored_truth.eq(1).mean())
            if scored_truth.nunique() == 2:
                metrics["roc_auc"] = _binary_roc_auc(scored_truth, scores)
                metrics["average_precision"] = float(average_precision_score(scored_truth, scores))
        if probability_scores is not None and not probability_scores.empty:
            metrics["n_probabilities"] = len(probability_scores)
            metrics["brier_score"] = float(
                (probability_scores - true_codes.loc[probability_scores.index]).pow(2).mean()
            )
    elif len(labels) > 2 and probabilities is not None:
        metrics["n_scores"] = len(probabilities)
        if not probabilities.empty:
            metrics["log_loss"] = float(
                log_loss(
                    true_codes.loc[probabilities.index],
                    probabilities.to_numpy(dtype=float),
                    labels=list(range(len(labels))),
                )
            )
    return metrics


def build_applicability_domain_for_training(
    *,
    train_csv: str,
    primary_run: Mapping[str, Any],
    primary_output_dir: Path,
    task: PredictionTaskSpec,
    model_id_hint: Optional[str] = None,
    feature_columns: Optional[Sequence[str]] = None,
    feature_frame: Optional[pd.DataFrame] = None,
    feature_space: Optional[str] = None,
    feature_metadata: Optional[Mapping[str, Any]] = None,
    prediction_artifact_paths: Optional[Mapping[str, Any]] = None,
    applicability_domain_methods: Optional[Sequence[str] | str] = None,
    similarity_top_k_neighbors: int | str | None = None,
    similarity_threshold_percentile: float | str | None = None,
) -> Dict[str, Any]:
    """Build the modern AD from the train split."""
    splits_path = Path(str(primary_run.get("splits_path") or primary_output_dir / "splits.json"))
    if not splits_path.exists():
        return {}

    split_payload = json.loads(splits_path.read_text())
    if not split_payload or "train" not in split_payload[0]:
        return {}

    dataset = strip_unnamed_columns(pd.read_csv(Path(train_csv).expanduser()))
    modern_feature_frame = (
        strip_unnamed_columns(feature_frame.copy()) if feature_frame is not None else dataset
    )
    train_indices = split_payload[0].get("train") or []
    if not train_indices:
        return {}
    smiles_column = task.smiles_columns[0] if task.smiles_columns else "smiles"
    target_column = task.target_columns[0] if task.target_columns else None
    ad_output_dir = primary_output_dir / "applicability_domain"
    ad_output_dir.mkdir(parents=True, exist_ok=True)

    resolved_feature_columns = [
        str(column)
        for column in (
            feature_columns
            or primary_run.get("feature_columns")
            or primary_run.get("features")
            or []
        )
        if str(column) in modern_feature_frame.columns
    ]
    if not resolved_feature_columns:
        excluded = {
            smiles_column,
            "smiles",
            QSAR_ROW_ID_COLUMN,
            *list(task.target_columns or []),
        }
        resolved_feature_columns = [
            column
            for column in modern_feature_frame.columns
            if column not in excluded
            and pd.api.types.is_numeric_dtype(modern_feature_frame[column])
        ]

    resolved_feature_space = (
        feature_space
        or primary_run.get("representation_name")
        or primary_run.get("feature_space")
        or "tabular_features"
    )

    if str(resolved_feature_space) == "chemprop_embedding" and not feature_columns:
        resolved_feature_columns = []

    train_frame = modern_feature_frame.iloc[list(train_indices)].copy()
    split_item = split_payload[0]
    split_indices = {
        "train": list(split_item.get("train") or []),
        "validation": list(
            split_item.get("validation") or split_item.get("val") or split_item.get("valid") or []
        ),
        "test": list(split_item.get("test") or []),
    }
    ad_random_state = (
        primary_run.get("random_state")
        or primary_run.get("data_seed")
        or primary_run.get("seed")
        or 0
    )
    ad_summary = fit_modern_applicability_domain(
        feature_frame=train_frame,
        feature_columns=resolved_feature_columns,
        output_dir=ad_output_dir,
        model_id=model_id_hint or primary_output_dir.name,
        feature_space=str(resolved_feature_space),
        representation_name=str(resolved_feature_space),
        feature_metadata=feature_metadata,
        methods=applicability_domain_methods,
        random_state=int(ad_random_state),
        all_feature_frame=modern_feature_frame,
        train_indices=train_indices,
        split_indices=split_indices,
        similarity_top_k_neighbors=similarity_top_k_neighbors,
        similarity_threshold_percentile=similarity_threshold_percentile,
    )

    if ad_summary.get("available"):
        split_score_summaries: Dict[str, Any] = {}
        score_paths: Dict[str, str] = {}
        split_aliases = {
            "train": ["train"],
            "validation": ["validation", "val", "valid"],
            "test": ["test"],
        }
        for label, keys in split_aliases.items():
            indices: List[int] = []
            for key in keys:
                if split_item.get(key):
                    indices = list(split_item.get(key) or [])
                    break
            if not indices:
                continue
            scored = score_modern_applicability_domain(
                feature_frame=modern_feature_frame.iloc[indices].copy(),
                applicability_domain=ad_summary,
                output_dir=ad_output_dir,
                score_label=label,
                row_indices=indices,
            )
            split_score_summaries[label] = scored.get("summary") or {}
            if scored.get("scores_path"):
                score_paths[f"scores_{label}_path"] = str(scored["scores_path"])
            if scored.get("scores") is not None:
                predictions_path = primary_run.get(f"{label}_predictions_path")
                if label == "test":
                    predictions_path = predictions_path or primary_run.get("test_predictions_path")
                ad_metrics = attach_ad_scores_and_metrics_to_predictions(
                    predictions_path=str(predictions_path) if predictions_path else None,
                    scores=scored["scores"],
                    task=task,
                    target_column=target_column,
                    class_labels=primary_run.get("class_labels"),
                    absolute_error_tolerance=(
                        (primary_run.get("metrics") or {}).get(label) or {}
                    ).get("absolute_error_tolerance"),
                )
                if ad_metrics:
                    split_score_summaries[label].update(ad_metrics)
                elif label in {"validation", "test"}:
                    split_score_summaries[label][
                        "metrics_unavailable_reason"
                    ] = f"No {label}_predictions_path artifact was available."
                canonical_path = (prediction_artifact_paths or {}).get(label)
                if canonical_path and str(canonical_path) != str(predictions_path or ""):
                    try:
                        append_ad_scores_to_csv(str(canonical_path), scored["scores"])
                        split_score_summaries[label]["ad_enriched_canonical_predictions_path"] = (
                            str(canonical_path)
                        )
                    except Exception as exc:
                        split_score_summaries[label]["ad_canonical_sync_warning"] = str(exc)
            if label in {"validation", "test"} and scored.get("scores") is not None:
                plot_dir = ad_output_dir / "plots" / label
                plot_artifacts = build_modern_ad_plots(scored["scores"], plot_dir)
                if plot_artifacts:
                    split_score_summaries[label]["plots"] = plot_artifacts
        ad_summary["split_score_summaries"] = split_score_summaries
        ad_summary.update(score_paths)

    return ad_summary


def build_training_plots_if_possible(
    *,
    train_csv: str,
    split_results: List[Dict[str, Any]],
    primary_run: Dict[str, Any],
    root_artifacts: Mapping[str, Optional[str]],
    root_output_dir: Path,
    target_column: Optional[str],
    task_type: str = "regression",
) -> Dict[str, str]:
    """Build standard QSAR plots when the required split artifacts are present."""
    if (
        not target_column
        or not root_artifacts.get("splits_path")
        or not root_artifacts.get("test_predictions_path")
    ):
        return {}

    plots_output_dir = root_output_dir / "artifacts" / "plots"
    try:
        return build_qsar_training_plots(
            train_csv=train_csv,
            split_results=[
                {
                    **item,
                    "splits_path": (
                        root_artifacts["splits_path"]
                        if item is primary_run
                        else item.get("splits_path")
                    ),
                    "test_predictions_path": (
                        root_artifacts["test_predictions_path"]
                        if item is primary_run
                        else item.get("test_predictions_path")
                    ),
                }
                for item in split_results
            ],
            primary_run={
                **primary_run,
                "splits_path": root_artifacts.get("splits_path") or primary_run.get("splits_path"),
                "test_predictions_path": root_artifacts.get("test_predictions_path")
                or primary_run.get("test_predictions_path"),
            },
            output_dir=str(plots_output_dir),
            target_column=target_column,
            task_type=task_type,
        )
    except Exception:
        return {}


def _prediction_columns(
    frame: pd.DataFrame, target_column: str
) -> tuple[Optional[str], Optional[str]]:
    true_candidates = ["y_true", f"{target_column}_true", target_column]
    pred_candidates = ["y_pred", f"{target_column}_prediction", "prediction", target_column]
    true_col = next((column for column in true_candidates if column in frame.columns), None)
    pred_col = next(
        (column for column in pred_candidates if column in frame.columns and column != true_col),
        None,
    )
    return true_col, pred_col


def classification_metrics_from_prediction_frame(
    frame: pd.DataFrame,
    *,
    true_column: str,
    prediction_column: str,
    target_column: str,
    class_labels: Optional[Sequence[Any]] = None,
    primary_target: bool = True,
) -> Dict[str, Any]:
    truth, pred = frame[true_column], frame[prediction_column]
    labels = (
        list(class_labels)
        if class_labels is not None
        else resolve_class_labels(pd.concat([truth, pred], ignore_index=True))
    )
    score_names = [f"{target_column}_positive_probability", f"{target_column}_probability"]
    if primary_target:
        score_names.extend(["positive_probability", "probability"])
    score_column = next((name for name in score_names if name in frame), None)
    return compute_classification_metrics(
        truth,
        pred,
        class_labels=labels,
        positive_probabilities=frame[score_column] if score_column else None,
        class_probabilities=classification_probabilities_from_frame(
            frame, labels, target_column=target_column, primary_target=primary_target
        ),
        target_column=target_column,
    )


def attach_ad_scores_and_metrics_to_predictions(
    *,
    predictions_path: Optional[str],
    scores: pd.DataFrame,
    task: PredictionTaskSpec,
    target_column: Optional[str],
    class_labels: Optional[Sequence[Any]] = None,
    absolute_error_tolerance: Optional[float] = None,
) -> Dict[str, Any]:
    """Append AD scores to predictions and compute all/in/out metrics."""
    if not predictions_path or not target_column:
        return {}
    path = Path(str(predictions_path)).expanduser()
    if not path.exists():
        return {}
    try:
        append_ad_scores_to_csv(path, scores)
        frame = pd.read_csv(path)
        true_col, pred_col = _prediction_columns(frame, target_column)
        if not true_col or not pred_col:
            return {}
        metric_frame = frame.copy()
        metric_frame["__ad_true"] = metric_frame[true_col]
        metric_frame["__ad_pred"] = metric_frame[pred_col]
        if is_classification_task(task.task_type):
            labels = class_labels or resolve_class_labels(
                pd.concat([frame[true_col], frame[pred_col]])
            )

            def metric_func(
                y_true: pd.Series,
                y_pred: pd.Series,
                **_: Any,
            ) -> Dict[str, Any]:
                return classification_metrics_from_prediction_frame(
                    frame.loc[y_true.index],
                    true_column=true_col,
                    prediction_column=pred_col,
                    class_labels=labels,
                    target_column=target_column,
                )

        else:

            def metric_func(y_true: pd.Series, y_pred: pd.Series, **kwargs: Any) -> Dict[str, Any]:
                return compute_regression_metrics(
                    y_true, y_pred, absolute_error_tolerance=absolute_error_tolerance, **kwargs
                )

        metrics = metrics_by_ad_status(
            frame=metric_frame,
            metric_func=metric_func,
            target_column="__ad_true",
            prediction_column="__ad_pred",
        )
        for section in ("metrics_all", "metrics_in_domain", "metrics_out_of_domain"):
            if isinstance(metrics.get(section), dict) and metrics[section].get("target_column"):
                metrics[section]["target_column"] = target_column
        return metrics
    except Exception as exc:
        return {"metrics_unavailable_reason": str(exc)}


def build_cross_validation_artifacts(
    *,
    split_results: List[Dict[str, Any]],
    output_dir: Path,
    target_column: str,
    task_type: str = "regression",
    absolute_error_tolerance: Optional[float] = None,
) -> Dict[str, Any]:
    classification = is_classification_task(task_type)
    labels = None
    frames = []
    for run in split_results:
        split_payload = run.get("split_payload") or []
        predictions_path = run.get("validation_predictions_path")
        if not split_payload or not predictions_path or not Path(predictions_path).is_file():
            continue
        split = split_payload[0]
        # An outer test file may have the same length as a fold's validation set.
        # Only predictions for the specified validation rows are out of fold.
        indices = split.get("val") or split.get("validation") or []
        if not indices:
            continue
        if classification and labels is None:
            validation_metrics = (
                (run.get("metrics") or {}).get("validation") or run.get("validation_metrics") or {}
            )
            labels = run.get("class_labels") or validation_metrics.get("class_labels")
        label_dtypes = None
        if labels and all(isinstance(label, str) for label in labels):
            label_dtypes = dict.fromkeys(
                [
                    "y_true",
                    "y_pred",
                    target_column,
                    f"{target_column}_true",
                    f"{target_column}_prediction",
                    "prediction",
                ],
                str,
            )
        frame = pd.read_csv(predictions_path, dtype=label_dtypes)
        true_col, pred_col = _prediction_columns(frame, target_column)
        # All three backends write explicit observations to validation artifacts.
        # In inference-only CSVs the target-named column may alias the prediction.
        if (
            true_col not in ("y_true", f"{target_column}_true")
            or not pred_col
            or len(frame) != len(indices)
        ):
            continue
        if "source_row_index" in frame:
            indexed = frame.set_index("source_row_index")
            if not indexed.index.is_unique or set(indexed.index) != set(indices):
                continue
            frame = indexed.loc[indices].reset_index()
        metadata = split.get("metadata") or {}
        fold = pd.DataFrame(
            {
                "repeat": int(metadata.get("cv_repeat") or run.get("repeat_index") or 1),
                "fold": int(metadata.get("cv_fold") or run.get("fold_index") or 1),
                "fold_label": run.get("strategy_label"),
                "source_row_index": indices,
                "y_true": frame[true_col],
                "y_pred": frame[pred_col],
            }
        )
        if classification:
            for column in frame:
                if column.startswith("probability_") or column in (
                    "positive_probability",
                    "probability",
                    f"{target_column}_positive_probability",
                ):
                    fold[column] = frame[column]
            fold = fold.dropna(subset=["y_true", "y_pred"])
        else:
            numeric = fold[["y_true", "y_pred"]].apply(pd.to_numeric, errors="coerce")
            fold[["y_true", "y_pred"]] = numeric
            fold = fold.loc[np.isfinite(numeric).all(axis=1)].copy()
            fold["residual"] = fold["y_true"] - fold["y_pred"]
            fold["absolute_error"] = fold["residual"].abs()
        if not fold.empty:
            frames.append(fold)
    if not frames:
        return {}

    output_dir.mkdir(parents=True, exist_ok=True)
    fold_predictions = pd.concat(frames, ignore_index=True)
    if fold_predictions.duplicated(["repeat", "source_row_index"]).any():
        raise ValueError("A validation row occurs more than once in one cross-validation repeat.")
    fold_predictions_path = output_dir / "cv_fold_predictions.csv"
    fold_predictions.to_csv(fold_predictions_path, index=False)

    if classification and labels is None:
        labels = resolve_class_labels(
            pd.concat([fold_predictions["y_true"], fold_predictions["y_pred"]])
        )

    def pooled_scores(group: pd.DataFrame) -> Dict[str, Any]:
        if classification:
            return classification_metrics_from_prediction_frame(
                group,
                true_column="y_true",
                prediction_column="y_pred",
                target_column=target_column,
                class_labels=labels,
            )
        return compute_regression_metrics(
            group["y_true"],
            group["y_pred"],
            target_column=target_column,
            absolute_error_tolerance=absolute_error_tolerance,
        )

    fold_rows = [
        {"repeat": int(repeat), "fold": int(fold), **pooled_scores(group)}
        for (repeat, fold), group in fold_predictions.groupby(["repeat", "fold"], sort=True)
    ]
    fold_metrics_path = output_dir / "cv_fold_metrics.csv"
    pd.DataFrame(fold_rows).to_csv(fold_metrics_path, index=False)

    repeat_rows = []
    for repeat, group in fold_predictions.groupby("repeat", sort=True):
        metrics = pooled_scores(group)
        metrics["repeat"] = int(repeat)
        if not classification:
            metrics["q2"] = metrics.get("r2")
        repeat_rows.append(metrics)
    repeat_metrics = pd.DataFrame(repeat_rows)
    repeat_metrics_path = output_dir / "cv_repeat_metrics.csv"
    repeat_metrics.to_csv(repeat_metrics_path, index=False)

    metric_names = (
        (
            "accuracy",
            "balanced_accuracy",
            "precision_macro",
            "recall_macro",
            "f1_macro",
            "precision",
            "recall",
            "f1",
            "mcc",
            "prevalence",
            "roc_auc",
            "average_precision",
            "brier_score",
            "log_loss",
        )
        if classification
        else (
            "q2",
            "r2",
            "rmse",
            "mae",
            "mse",
            "rae",
            "spearman",
            "kendall",
            "bias",
            "within_tolerance",
        )
    )
    summary: Dict[str, Any] = {
        "n_repeats": int(fold_predictions["repeat"].nunique()),
        "n_folds": int(fold_predictions["fold"].nunique()),
        "n_predictions": int(len(fold_predictions)),
        "n_requested_folds": len(split_results),
        "n_scored_folds": len(frames),
        "metrics": {},
    }
    for metric_name in metric_names:
        if metric_name not in repeat_metrics:
            continue
        values = pd.to_numeric(repeat_metrics[metric_name], errors="coerce").dropna()
        if values.empty:
            continue
        summary["metrics"][metric_name] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
            "min": float(values.min()),
            "max": float(values.max()),
        }

    if classification:
        classified = fold_predictions.assign(
            correct=fold_predictions["y_pred"].eq(fold_predictions["y_true"])
        )
        molecule_stats = classified.groupby("source_row_index", as_index=False).agg(
            y_true=("y_true", "first"),
            n_predictions=("correct", "size"),
            fraction_correct=("correct", "mean"),
        )
    else:
        mean_rmse = (summary["metrics"].get("rmse") or {}).get("mean")
        molecule_stats = fold_predictions.groupby("source_row_index", as_index=False).agg(
            y_true=("y_true", "first"), avg_pred=("y_pred", "mean")
        )
        molecule_stats["abs_error"] = (molecule_stats["avg_pred"] - molecule_stats["y_true"]).abs()
        if mean_rmse is not None:
            molecule_stats["outlier"] = molecule_stats["abs_error"] >= (2.0 * float(mean_rmse))
            summary["outlier_threshold_abs_error"] = 2.0 * float(mean_rmse)
            summary["outlier_count"] = int(molecule_stats["outlier"].sum())
    molecule_stats_path = output_dir / "cv_molecule_stats.csv"
    molecule_stats.to_csv(molecule_stats_path, index=False)

    summary_path = output_dir / "cv_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return {
        "fold_predictions_path": str(fold_predictions_path),
        "repeat_metrics_path": str(repeat_metrics_path),
        "fold_metrics_path": str(fold_metrics_path),
        "summary_path": str(summary_path),
        "molecule_stats_path": str(molecule_stats_path),
        "summary": summary,
    }


def write_training_summary(summary_path: Path, payload: Mapping[str, Any]) -> Path:
    """Write a canonical JSON training summary."""
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(dict(payload), indent=2) + "\n")
    return summary_path


def collect_training_bundle_files(
    *,
    train_csv: str,
    summary_path: Path,
    result: Mapping[str, Any],
    split_results: Iterable[Mapping[str, Any]],
    ad_summary: Mapping[str, Any],
    plot_artifacts: Mapping[str, str],
    curation_artifacts: Optional[Mapping[str, Any]] = None,
    activity_cliffs: Optional[Mapping[str, Any]] = None,
    extra_files: Optional[Iterable[Path]] = None,
) -> List[Path]:
    """Collect common training artifacts for a downloadable bundle."""
    files: List[Path] = [Path(train_csv).expanduser(), summary_path]
    for key in (
        "model_path",
        "best_model_path",
        "config_path",
        "splits_path",
        "validation_predictions_path",
        "test_predictions_path",
    ):
        if result.get(key):
            files.append(Path(str(result[key])).expanduser())
    for split_result in split_results:
        for key in (
            "summary_path",
            "model_path",
            "best_model_path",
            "validation_predictions_path",
            "test_predictions_path",
            "splits_path",
        ):
            if split_result.get(key):
                files.append(Path(str(split_result[key])).expanduser())
    for key in (
        "manifest_path",
        "bounds_path",
        "scores_train_path",
        "scores_validation_path",
        "scores_test_path",
    ):
        if ad_summary.get(key):
            files.append(Path(str(ad_summary[key])).expanduser())
    for nested in (ad_summary.get("methods") or {}).values():
        if isinstance(nested, Mapping):
            for key in ("manifest_path", "bounds_path"):
                if nested.get(key):
                    files.append(Path(str(nested[key])).expanduser())
    for artifact_path in plot_artifacts.values():
        files.append(Path(str(artifact_path)).expanduser())
    for artifact_path in ((curation_artifacts or {}).get("artifacts") or {}).values():
        if artifact_path:
            files.append(Path(str(artifact_path)).expanduser())
    curated_dataset_path = (curation_artifacts or {}).get("curated_dataset_path")
    if curated_dataset_path:
        files.append(Path(str(curated_dataset_path)).expanduser())

    cliffs = activity_cliffs or {}
    for key in ("annotated_training_csv", "summary_path", "clean_training_csv"):
        if cliffs.get(key):
            files.append(Path(str(cliffs[key])).expanduser())
    for variant in cliffs.get("variants") or []:
        if variant.get("filtered_training_csv"):
            files.append(Path(str(variant["filtered_training_csv"])).expanduser())
        training_result = variant.get("training_result") or {}
        for split_result in training_result.get("split_results") or []:
            for key in (
                "model_path",
                "best_model_path",
                "validation_predictions_path",
                "test_predictions_path",
                "splits_path",
            ):
                if split_result.get(key):
                    files.append(Path(str(split_result[key])).expanduser())
    for artifact_path in (cliffs.get("plot_artifacts") or {}).values():
        files.append(Path(str(artifact_path)).expanduser())
    for artifact_path in (cliffs.get("loop_comparison_plot_artifacts") or {}).values():
        files.append(Path(str(artifact_path)).expanduser())
    if extra_files:
        files.extend(Path(path).expanduser() for path in extra_files)
    return files
