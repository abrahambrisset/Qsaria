"""Nested evaluation of a tabular QSAR training procedure on a prepared molecular table."""

from __future__ import annotations

import errno
import hashlib
import json
import math
import tempfile
from importlib.metadata import version
from pathlib import Path
from typing import Any, Sequence
from uuid import uuid4

import numpy as np
import pandas as pd

from cs_copilot.storage import S3

from .backend import PredictionModelRecord, PredictionTaskSpec
from .hyperparameter_tuning import OptunaTuningAdapter, TuningConfig, normalize_tuning_config
from .lightgbm_backend import LightGBMBackend
from .prediction_rows import ROW_ID, align_rows
from .qsar_contracts import (
    TUNING_METRIC_DIRECTIONS,
    LightGBMRunRequest,
    NestedCVValidation,
    QsariaTrainingRequest,
    SklearnRunRequest,
    sklearn_tuning_parameters,
)
from .qsar_splitters import build_nested_cv_split_payloads
from .training_orchestration import (
    classification_metrics_from_prediction_frame,
    compute_regression_metrics,
    is_classification_task,
    resolve_class_labels,
)

_LIGHTGBM_TUNABLE = {"n_estimators", "max_depth", "learning_rate", "num_leaves"}


def _score(frame: pd.DataFrame, request: QsariaTrainingRequest, labels: list | None) -> dict:
    target = request.target_columns[0]
    if labels is None:
        metrics = compute_regression_metrics(
            frame["y_true"],
            frame["y_pred"],
            target_column=target,
            absolute_error_tolerance=request.absolute_error_tolerance,
        )
    else:
        metrics = classification_metrics_from_prediction_frame(
            frame,
            true_column="y_true",
            prediction_column="y_pred",
            target_column=target,
            class_labels=labels,
        )
    if metrics["n"] != len(frame):
        raise ValueError(
            "Nested CV requires a finite prediction or a known class for every evaluation row."
        )
    return metrics


def _fit_predict(
    *,
    data: pd.DataFrame,
    train: list[int],
    evaluate: list[int],
    features: list[str],
    categorical: list[str],
    target: str,
    task: PredictionTaskSpec,
    backend_name: str,
    params: dict,
    seed: int,
    scratch: Path,
) -> tuple[pd.DataFrame, list | None]:
    """Keep held-out features and labels away from fitting, including category encoders."""
    with tempfile.TemporaryDirectory(dir=scratch) as temporary:
        folder = Path(temporary)
        training_csv, input_csv, output_csv = (
            folder / name for name in ("train.csv", "input.csv", "pred.csv")
        )
        data.iloc[train][[*features, target]].to_csv(training_csv, index=False)
        predict_input = data.iloc[evaluate][[ROW_ID, *features]].reset_index(drop=True)
        predict_input.to_csv(input_csv, index=False)
        run_fields = {
            "train_csv": str(training_csv),
            "output_dir": str(folder / "model"),
            "task_type": task.task_type,
            "smiles_columns": task.smiles_columns,
            "target_columns": [target],
            "feature_columns": features,
            "random_state": seed,
            "final_refit": True,
            "n_jobs": 1,
            **params,
        }
        if backend_name == "sklearn":
            from .sklearn_backend import SklearnBackend

            native = SklearnBackend()
            run = SklearnRunRequest(**run_fields)
        else:
            native = LightGBMBackend()
            run = LightGBMRunRequest(
                **run_fields, categorical_feature_columns=categorical, deterministic=True
            )
        result = native.train_model(run)
        labels = result["class_labels"] if is_classification_task(task.task_type) else None
        record = PredictionModelRecord(
            model_id="nested_fold",
            backend_name=backend_name,
            model_path=result["model_path"],
            task=task,
        )
        native.predict_from_csv(str(input_csv), record, str(output_csv))
        predictions = align_rows(predict_input, pd.read_csv(output_csv))
        columns = [
            c for c in predictions if c.startswith("probability_") or c == "positive_probability"
        ]
        scored = predictions[[ROW_ID, "prediction", *columns]].rename(
            columns={ROW_ID: "source_row_index", "prediction": "y_pred"}
        )
        scored["y_true"] = data[target].iloc[evaluate].to_numpy()
        return scored, labels


def resolve_tabular_tuning(
    request: QsariaTrainingRequest, seed: int
) -> tuple[dict[str, str], dict[str, Any], TuningConfig | None]:
    """Resolve the objective, fixed choices and trial space for one tabular estimator."""
    metric = "balanced_accuracy" if is_classification_task(request.task_type) else "rmse"
    if request.scorecard_presentation:
        metric = request.scorecard_presentation.metric
    objective = {
        "metric": metric,
        "direction": TUNING_METRIC_DIRECTIONS[metric],
        "subset": "all",
    }
    if request.tuning.objective is not None:
        objective = request.tuning.objective.model_dump()
    if objective["subset"] != "all":
        raise ValueError("The selection objective must be evaluated on all validation rows.")
    raw = request.tuning.model_dump(exclude_none=True)
    if raw.get("search_space"):
        raw["search_space"].pop("backend", None)
    raw.update(
        objective=objective, seed=request.tuning.seed if request.tuning.seed is not None else seed
    )
    explicit = request.backend.model_dump(exclude_unset=True, exclude_none=True)
    if request.backend.name == "sklearn":
        tunable = sklearn_tuning_parameters(
            request.backend.estimator, request.task_type, request.backend.kernel
        )
        raw.setdefault("parameters", list(tunable))
    else:
        tunable = _LIGHTGBM_TUNABLE
    fixed = {k: v for k, v in explicit.items() if k in tunable}
    config = normalize_tuning_config(
        raw,
        backend_name=request.backend.name,
        task_type=request.task_type,
        eligible=True,
        fixed_parameters=fixed,
    )
    return objective, fixed, config


def run_nested_cv(
    *,
    train_csv: str,
    request: QsariaTrainingRequest,
    output_dir: str,
    feature_columns: Sequence[str],
) -> dict[str, Any]:
    """Evaluate inner-fold selection and train-only preprocessing on each untouched outer fold."""
    validation = request.validation
    backend_name = request.backend.name
    if not isinstance(validation, NestedCVValidation) or backend_name not in {
        "lightgbm",
        "sklearn",
    }:
        raise ValueError("Nested CV requires a LightGBM or scikit-learn nested_cv request.")
    if len(request.target_columns) != 1:
        raise ValueError("Nested CV supports one target column.")
    if backend_name == "lightgbm" and request.backend.early_stopping_rounds:
        raise ValueError(
            "Nested CV fits the declared n_estimators; early_stopping_rounds must be zero."
        )
    if request.activity_cliffs.feedback:
        raise ValueError("Nested CV does not support activity-cliff feedback.")
    seed = validation.seed if validation.seed is not None else 42
    objective, fixed, config = resolve_tabular_tuning(request, seed)
    if backend_name == "sklearn":
        params = request.backend.model_dump(exclude_none=True, exclude_unset=True, exclude={"name"})
        params["estimator"] = request.backend.estimator
    else:
        params = request.backend.model_dump(exclude_none=True, exclude={"name", "device"})
        if request.backend.device != "auto":
            params["device_type"] = request.backend.device
    target = request.target_columns[0]
    generated = request.representation.kind == "generated"
    smiles_column = "smiles" if generated else request.smiles_column
    if target in {ROW_ID, smiles_column}:
        raise ValueError("The nested CV endpoint must be distinct from row IDs and SMILES.")
    features = list(feature_columns)
    if (
        not features
        or len(set(features)) != len(features)
        or set(features) & {ROW_ID, target, smiles_column}
    ):
        raise ValueError(
            "Nested CV requires unique feature columns separate from the endpoint, SMILES and row IDs."
        )
    categorical = list(getattr(request.representation, "categorical_feature_columns", []))
    with S3.open(train_csv, "rb") as handle:
        prepared_input_hash = hashlib.file_digest(handle, "sha256").hexdigest()
        handle.seek(0)
        data = pd.read_csv(handle)
    if not generated:
        data[ROW_ID] = np.arange(len(data))
    if (
        ROW_ID not in data
        or not pd.api.types.is_integer_dtype(data[ROW_ID])
        or set(data[ROW_ID]) != set(range(len(data)))
    ):
        raise ValueError(
            "Prepared data must preserve one unique source row ID for every input row."
        )
    data = data.sort_values(ROW_ID).reset_index(drop=True)
    if target not in data or data[target].isna().any():
        raise ValueError("Nested CV requires an observed target for every row.")
    if request.task_type == "regression":
        if not np.isfinite(pd.to_numeric(data[target], errors="coerce")).all():
            raise ValueError("Nested regression requires finite numeric measurements.")
    partitions = build_nested_cv_split_payloads(
        df=data,
        n_outer_folds=validation.n_outer_folds,
        n_inner_folds=validation.n_inner_folds,
        split_family=validation.split_family,
        random_state=seed,
        smiles_column=smiles_column,
    )
    task = PredictionTaskSpec(
        task_type=request.task_type, smiles_columns=[smiles_column], target_columns=[target]
    )
    if backend_name == "lightgbm":
        for partition in partitions:
            for fit in [partition, *partition["inner_folds"]]:
                if len(fit["train"]) < 10:
                    raise ValueError(
                        "LightGBM requires at least 10 training rows in every nested fit."
                    )
    folder = Path(output_dir).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    outer_predictions, outer_metrics, fold_records = [], [], []
    n_fits = 0
    with tempfile.TemporaryDirectory(dir=folder) as staging:
        scratch = Path(staging)

        def fit(train, evaluate, selected):
            nonlocal n_fits
            n_fits += 1
            return _fit_predict(
                data=data,
                train=train,
                evaluate=evaluate,
                features=features,
                categorical=categorical,
                target=target,
                task=task,
                backend_name=backend_name,
                params={**params, **selected},
                seed=seed,
                scratch=scratch,
            )

        for partition in partitions:

            def evaluate_candidate(selected, partition=partition):
                folds = []
                for inner in partition["inner_folds"]:
                    frame, trained_labels = fit(inner["train"], inner["val"], selected)
                    value = _score(frame, request, trained_labels).get(objective["metric"])
                    if value is None or not math.isfinite(value):
                        raise ValueError(
                            f"Inner fold {inner['inner_fold']} of outer fold {partition['outer_fold']} "
                            f"has no defined {objective['metric']} for candidate selection."
                        )
                    folds.append(
                        {"inner_fold": inner["inner_fold"], "n": len(frame), "score": value}
                    )
                mean_score = float(np.mean([fold["score"] for fold in folds]))
                return {
                    "objective": mean_score,
                    "metrics": {"all": {objective["metric"]: mean_score}},
                    "diagnostics": {"inner_fold_scores": folds},
                }

            if config is not None and config.parameters:
                study = OptunaTuningAdapter(backend_name).run(
                    config=config, fixed_parameters=fixed, evaluate=evaluate_candidate
                )
                if not study.best_trial or study.failed_trials:
                    raise ValueError(
                        f"Inner search did not complete all requested candidates on outer fold {partition['outer_fold']}."
                    )
                trials, best = list(study.trials), study.best_trial
            else:
                best = {
                    "number": 0,
                    "state": "complete",
                    "params": fixed,
                    **evaluate_candidate(fixed),
                }
                trials = [best]
            # The outer labels are scored only after the inner study commits to its winner.
            prediction, trained_labels = fit(partition["train"], partition["test"], best["params"])
            prediction.insert(0, "outer_fold", partition["outer_fold"])
            outer_predictions.append(prediction)
            outer_metrics.append(
                {
                    "outer_fold": partition["outer_fold"],
                    **_score(prediction, request, trained_labels),
                }
            )
            fold_records.append(
                {
                    **partition,
                    "trials": trials,
                    "selected_trial": best["number"],
                    "selected_parameters": {**params, **best["params"]},
                    "inner_selection_score": best["objective"],
                }
            )

        oof = pd.concat(outer_predictions, ignore_index=True).sort_values("source_row_index")
        if oof["source_row_index"].tolist() != list(range(len(data))):
            raise ValueError("Outer predictions did not cover each source row exactly once.")
        pooled_labels = (
            resolve_class_labels(oof["y_true"])
            if is_classification_task(request.task_type)
            else None
        )
        pooled = _score(oof, request, pooled_labels)
        details = {
            "backend_name": backend_name,
            "split_family": validation.split_family,
            "seed": seed,
            "n_outer_folds": validation.n_outer_folds,
            "n_inner_folds": validation.n_inner_folds,
            "n_rows": len(data),
            "n_fits": n_fits,
            "search_trials_per_outer": [len(f["trials"]) for f in fold_records],
            "inner_objective": objective,
            "inner_aggregation": "unweighted_mean_of_inner_fold_scores",
            "outlier_removal": False,
            "applicability_domain_scoring": False,
            "final_all_data_refit": False,
            "outer_oof_metrics": pooled,
        }
        if backend_name == "sklearn":
            details["estimator"] = request.backend.estimator
        manifest = {
            **details,
            "folds": fold_records,
            "feature_columns": features,
            "categorical_feature_columns": categorical,
            "representation": request.representation.model_dump(mode="json"),
            "task_type": request.task_type,
            "endpoint": target,
            "unit": request.unit,
            "prepared_input_sha256": prepared_input_hash,
            "model_seed": seed,
            "n_jobs": 1,
            "package_versions": {
                name: version(name) for name in ("scikit-learn", "pandas", "rdkit")
            },
            "tuning_engine": config.engine if config and config.parameters else "fixed",
            "tuning_seed": config.seed if config else None,
            "tuning": config.as_dict() if config else {"enabled": False},
        }
        if backend_name == "lightgbm":
            manifest["package_versions"]["lightgbm"] = version("lightgbm")
        if config and config.parameters:
            manifest["package_versions"]["optuna"] = version("optuna")
        artifacts = scratch / "completed"
        artifacts.mkdir()
        names = {
            "outer_oof_predictions_path": "outer_oof_predictions.csv",
            "outer_fold_metrics_path": "outer_fold_metrics.csv",
            "fold_manifest_path": "fold_manifest.json",
        }
        oof.to_csv(artifacts / names["outer_oof_predictions_path"], index=False)
        pd.DataFrame(outer_metrics).to_csv(
            artifacts / names["outer_fold_metrics_path"], index=False
        )
        (artifacts / names["fold_manifest_path"]).write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n"
        )
        destination = folder / "nested_cv"
        try:
            artifacts.rename(destination)
        except OSError as exc:
            if exc.errno not in {errno.EEXIST, errno.ENOTEMPTY}:
                raise
            destination = folder / f"nested_cv_{uuid4().hex[:8]}"
            artifacts.rename(destination)
        details.update({key: str(destination / name) for key, name in names.items()})
    return {
        "status": "success",
        "evaluation_only": True,
        "backend_name": backend_name,
        "validation_strategy_type": "nested_cv",
        "task_type": request.task_type,
        "target_columns": [target],
        "metrics": {"outer_oof": pooled},
        "nested_cv": details,
    }


def run_nested_lightgbm_cv(
    *,
    train_csv: str,
    request: QsariaTrainingRequest,
    output_dir: str,
    feature_columns: Sequence[str],
) -> dict[str, Any]:
    """Run nested validation for callers using the original LightGBM-specific entry point."""
    if request.backend.name != "lightgbm":
        raise ValueError("run_nested_lightgbm_cv requires a LightGBM training request.")
    return run_nested_cv(
        train_csv=train_csv, request=request, output_dir=output_dir, feature_columns=feature_columns
    )
