"""Select a fresh ensemble on each outer training partition using only inner OOF rows."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)

from cs_copilot.storage import S3

from .qsar_contracts import TUNING_METRIC_DIRECTIONS, NestedCVValidation
from .training_orchestration import (
    classification_probabilities_from_frame,
    encode_classification_labels,
    label_key,
)

_SELECTION_STEPS = 20


def member_predictions(frame: pd.DataFrame, labels: list | None) -> np.ndarray:
    """Return a single score vector or a probability matrix in canonical label order."""
    if labels is None:
        values = frame["y_pred"].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Ensemble predictions must be finite.")
        return values
    probabilities = classification_probabilities_from_frame(frame, labels)
    if probabilities is None or len(frame.filter(regex="^probability_").columns) != len(labels):
        raise ValueError("Soft voting requires probabilities for every class from every member.")
    matrix = probabilities.to_numpy(dtype=float)
    if (
        not np.isfinite(matrix).all()
        or (matrix < 0).any()
        or (matrix > 1).any()
        or not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-6, rtol=0)
    ):
        raise ValueError("Invalid member probabilities for soft voting.")
    return matrix


def _verified_inner(
    member: dict, outer: pd.DataFrame, validation: NestedCVValidation, labels: list | None
) -> pd.DataFrame:
    """Bind predictions to a selected trial, its held-out rows, and its source labels."""
    if not member.get("inner_oof_predictions_path") or not member.get("fold_manifest_path"):
        raise ValueError("Missing inner predictions or fold manifest for " + member["candidate_id"])
    with S3.open(member["fold_manifest_path"], "r") as handle:
        manifest = json.load(handle)
    with S3.open(member["inner_oof_predictions_path"], "rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != manifest.get("inner_oof_sha256"):
            raise ValueError("Inner predictions differ from the selected trial's saved artifact.")
        handle.seek(0)
        inner = pd.read_csv(handle).sort_values(["outer_fold", "source_row_index"])
    keys = ["outer_fold", "inner_fold", "source_row_index", "selected_trial"]
    if any(not pd.api.types.is_integer_dtype(inner[key]) for key in keys):
        raise ValueError("Inner predictions require integer row, fold and trial identifiers.")
    expected = []
    folds = manifest["folds"]
    if len(folds) != validation.n_outer_folds:
        raise ValueError("Wrong number of outer folds in the ensemble member manifest.")
    for index, fold in enumerate(folds, 1):
        test = outer["outer_fold"] == index
        train_ids = outer.loc[~test, "source_row_index"].tolist()
        if (
            fold["outer_fold"] != index
            or fold["test"] != outer.loc[test, "source_row_index"].tolist()
            or fold["train"] != train_ids
            or len(fold["inner_folds"]) != validation.n_inner_folds
        ):
            raise ValueError("Unexpected outer split or inner fold count for ensemble selection.")
        assignment = {}
        for k, split in enumerate(fold["inner_folds"], 1):
            val = split["val"]
            if (
                split["inner_fold"] != k
                or not val
                or len(set(val)) != len(val)
                or set(val).intersection(assignment)
                or split["train"] != sorted(set(train_ids).difference(val))
            ):
                raise ValueError("Invalid inner split for ensemble selection.")
            assignment.update(dict.fromkeys(val, k))
        if set(assignment) != set(train_ids):
            raise ValueError("Inner validation rows must cover the outer training partition only.")
        expected.extend((index, assignment[i], i, fold["selected_trial"]) for i in train_ids)
    if inner[keys].to_records(index=False).tolist() != expected:
        raise ValueError("Inner predictions do not match the winning trial's held-out assignments.")
    reference = outer.set_index("source_row_index").loc[inner["source_row_index"], "y_true"]
    if labels is None:
        matches = np.allclose(reference, inner["y_true"], rtol=1e-12, atol=1e-14)
    else:
        matches = reference.map(label_key).tolist() == inner["y_true"].map(label_key).tolist()
    if not matches:
        raise ValueError("Inner observations differ from their source dataset rows.")
    return inner.reset_index(drop=True)


def _forward_selection(
    predictions: np.ndarray, truth: np.ndarray, metric: str
) -> tuple[np.ndarray, float]:
    """Greedy selection with replacement, retaining equal weights on a tie."""
    score = {
        "rmse": root_mean_squared_error,
        "mae": mean_absolute_error,
        "r2": r2_score,
        "balanced_accuracy": balanced_accuracy_score,
        "f1_macro": lambda y, p: f1_score(y, p, average="macro"),
    }[metric]
    sign = 1 if TUNING_METRIC_DIRECTIONS[metric] == "minimize" else -1

    def loss(estimate):
        values = estimate.argmax(axis=1) if estimate.ndim == 2 else estimate
        result = float(score(truth, values))
        if not np.isfinite(result):
            raise ValueError("Nonfinite inner score during ensemble selection.")
        return sign * result

    n = len(predictions)
    best = np.full(n, 1 / n)
    best_loss = loss(predictions.mean(axis=0))
    counts = np.zeros(n, dtype=int)
    total = np.zeros_like(predictions[0])
    for step in range(1, _SELECTION_STEPS + 1):
        losses = [loss((total + candidate) / step) for candidate in predictions]
        index = int(np.argmin(losses))
        counts[index] += 1
        total += predictions[index]
        if losses[index] < best_loss:
            best_loss = losses[index]
            best = counts / step
    return best, sign * best_loss


def select_inner_weights(
    members: Sequence[dict],
    outer: pd.DataFrame,
    validation: NestedCVValidation,
    labels: list | None,
    metric: str,
) -> dict[int, dict]:
    """Choose weights on pooled, aligned inner predictions independently per outer split."""
    inner = [_verified_inner(m, outer, validation, labels) for m in members]
    keys = ["outer_fold", "inner_fold", "source_row_index"]
    if not all(inner[0][keys].equals(frame[keys]) for frame in inner[1:]):
        raise ValueError("Ensemble members have different inner-fold assignments.")
    result = {}
    for fold, rows in inner[0].groupby("outer_fold"):
        predictions = np.stack(
            [member_predictions(frame.loc[rows.index], labels) for frame in inner]
        )
        truth = rows["y_true"]
        if labels is not None:
            truth, _ = encode_classification_labels(truth, labels)
            if truth.nunique() != len(labels):
                raise ValueError("Inner predictions must cover every class.")
        weights, score = _forward_selection(predictions, truth.to_numpy(), metric)
        result[int(fold)] = {
            "weights": dict(
                zip((m["candidate_id"] for m in members), weights.tolist(), strict=True)
            ),
            "inner_selection_score": score,
            "inner_rows": len(rows),
            "selection_steps": _SELECTION_STEPS,
        }
    return result
