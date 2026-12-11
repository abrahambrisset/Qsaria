"""Keep backend predictions paired with the original rows of a molecular table."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from cs_copilot.tools.chemistry.standardize import (
    resolve_smiles_column_name,
    standardize_smiles_column,
)

from .backend import PredictionModelRecord

ROW_ID = "__qsar_row_id"


def prepare_prediction_structures(
    source: pd.DataFrame, smiles_column: str, record: PredictionModelRecord, backend: Any
) -> tuple[pd.DataFrame, str | None]:
    """Normalize supplied structures, or verify a descriptor-only input against the fitted model."""
    try:
        name = resolve_smiles_column_name(source, smiles_column)
    except KeyError as exc:
        accepts = getattr(backend, "accepts_precomputed_input", None)
        if accepts is None:
            raise
        if accepts(record, source):
            return source.copy(), None
        raise ValueError(
            "Prediction requires a SMILES column or a complete set of trained descriptor columns."
        ) from exc
    data = standardize_smiles_column(source.copy(), name)
    if name != "smiles":
        data["smiles"] = data[name]
        data = data.drop(columns=[name])
    return data, name


def _output_name(column: str, targets: Sequence[str]) -> bool:
    return (
        column in {ROW_ID, "prediction", "probability", "positive_probability", "prediction_status"}
        or column.startswith(("ad_", "probability_", "prediction_", "ensemble_"))
        or any(
            column.startswith(
                (f"{target}_prediction", f"{target}_probability", f"{target}_positive_probability")
            )
            or column in {f"{target}_pred", f"predicted_{target}", f"{target}_prob"}
            for target in targets
        )
    )


def prediction_input(data: pd.DataFrame, targets: Sequence[str]) -> pd.DataFrame:
    """Never expose endpoint labels or recycled model outputs to the predictor."""
    data = data.drop(columns=[c for c in data if c in targets or _output_name(c, targets)]).copy()
    data[ROW_ID] = np.arange(len(data))
    return data


def align_rows(source: pd.DataFrame, outputs: pd.DataFrame) -> pd.DataFrame:
    """Require a complete one-to-one mapping; support historical keyed-by-SMILES outputs."""
    if len(outputs) != len(source):
        raise ValueError(
            f"Prediction row count mismatch: expected {len(source)}, got {len(outputs)}."
        )
    key = ROW_ID
    if key not in outputs:
        key = "smiles"
        if (
            key not in outputs
            or key not in source
            or source[key].isna().any()
            or not source[key].is_unique
        ):
            raise ValueError(
                "Prediction rows require unique input-row IDs to establish correspondence."
            )
    if (
        outputs[key].isna().any()
        or not outputs[key].is_unique
        or set(outputs[key]) != set(source[key])
    ):
        raise ValueError(f"Missing, duplicated or unknown prediction row identity in {key}.")
    return outputs.set_index(key, drop=False).loc[source[key].tolist()].reset_index(drop=True)


def merge_fresh_predictions(
    source: pd.DataFrame,
    prepared: pd.DataFrame,
    fresh: pd.DataFrame,
    targets: Sequence[str],
    *,
    observed_targets: Sequence[str] = (),
) -> pd.DataFrame:
    fresh = align_rows(prepared, fresh)
    # Unchanged source features echoed by a backend are already in the original table.
    fresh = fresh.drop(columns=[c for c in fresh if c in prepared and c != ROW_ID])
    for target in observed_targets:
        if target in fresh:
            canonical = f"{target}_prediction"
            if canonical not in fresh:
                fresh = fresh.rename(columns={target: canonical})
            else:
                fresh = fresh.drop(columns=target)
    fresh[ROW_ID] = prepared[ROW_ID].to_numpy()
    supplied = source.reset_index(drop=True).copy()
    for c in source:
        if c in observed_targets:
            continue
        if c in fresh or _output_name(c, targets):
            archived = f"input__{c}"
            while archived in supplied or archived in fresh:
                archived = "input__" + archived
            supplied = supplied.rename(columns={c: archived})
    return pd.concat([supplied, fresh], axis=1)


def attach_domain_scores(frame: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    if ROW_ID in scores:
        scores = align_rows(frame, scores).drop(columns=ROW_ID)
    elif len(scores) != len(frame) or not scores.index.equals(pd.RangeIndex(len(frame))):
        raise ValueError("Applicability-domain scores do not correspond to the input rows.")
    columns = [c for c in scores if c.startswith("ad_")]
    return pd.concat(
        [frame.drop(columns=columns, errors="ignore"), scores[columns].reset_index(drop=True)],
        axis=1,
    )


def prediction_status(output: pd.DataFrame, targets: Sequence[str], task_type: str) -> pd.Series:
    """A successful row carries one usable prediction for each declared endpoint."""
    valid = pd.Series(True, index=output.index)
    for target in targets or ["prediction"]:
        candidates = [f"{target}_prediction", f"predicted_{target}", f"{target}_pred"]
        if len(targets) <= 1:
            candidates.append("prediction")
        candidates.append(target)
        column = next((c for c in candidates if c in output), None)
        if column is None:
            raise ValueError(f"Missing prediction column for target {target}.")
        values = output[column]
        if task_type == "regression":
            valid &= np.isfinite(pd.to_numeric(values, errors="coerce"))
        else:
            valid &= values.notna()
    return valid
