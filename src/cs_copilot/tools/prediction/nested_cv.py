"""Nested evaluation of tabular and graph QSAR models on a prepared molecular table."""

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
from .inner_ensemble import member_predictions, select_inner_weights
from .lightgbm_backend import LightGBMBackend
from .nested_graph import GraphHeadTuningAdapter, graph_predictions, resolve_graph_tuning
from .prediction_rows import ROW_ID, align_rows
from .qsar_contracts import (
    TUNING_METRIC_DIRECTIONS,
    LightGBMRunRequest,
    NestedCVValidation,
    QsariaBenchmarkRequest,
    QsariaTrainingRequest,
    SklearnRunRequest,
    sklearn_tuning_parameters,
)
from .qsar_splitters import build_nested_cv_split_payloads
from .sklearn_backend import CLIPPED_FEATURE_COUNT, SklearnBackend, clipping_summary
from .training_orchestration import (
    classification_metrics_from_prediction_frame,
    classification_probability_columns,
    compute_regression_metrics,
    is_classification_task,
    resolve_class_labels,
)

_LIGHTGBM_TUNABLE = {"n_estimators", "max_depth", "learning_rate", "num_leaves"}


def _score(
    frame: pd.DataFrame,
    request: QsariaTrainingRequest | QsariaBenchmarkRequest,
    labels: list | None,
) -> dict:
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


def _write_nested_artifacts(
    folder: Path,
    oof: pd.DataFrame,
    outer_metrics: list[dict],
    manifest: dict,
    inner_oof: pd.DataFrame | None = None,
) -> dict[str, str]:
    """Publish the related artifacts atomically, preserving earlier runs."""
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as staging:
        scratch = Path(staging)
        artifacts = scratch / "completed"
        artifacts.mkdir()
        names = {
            "outer_oof_predictions_path": "outer_oof_predictions.csv",
            "outer_fold_metrics_path": "outer_fold_metrics.csv",
            "fold_manifest_path": "fold_manifest.json",
        }
        oof.to_csv(artifacts / names["outer_oof_predictions_path"], index=False)
        if inner_oof is not None:
            names["inner_oof_predictions_path"] = "inner_oof_predictions.csv"
            inner_path = artifacts / names["inner_oof_predictions_path"]
            inner_oof.to_csv(inner_path, index=False)
            with inner_path.open("rb") as handle:
                manifest["inner_oof_sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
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
    return {key: str(destination / name) for key, name in names.items()}


def _aggregate_outer_predictions(
    frames: Sequence[pd.DataFrame], labels: list | None, weights: Sequence[float] | None = None
) -> pd.DataFrame:
    """Combine aligned predictions using weights fixed before outer scoring."""
    oof = frames[0][["outer_fold", "source_row_index", "y_true"]].copy()
    matrices = [member_predictions(frame, labels) for frame in frames]
    averaged = np.average(matrices, axis=0, weights=weights)
    if labels is None:
        oof["y_pred"] = averaged
        return oof

    oof["y_pred"] = [labels[i] for i in averaged.argmax(axis=1)]
    oof[classification_probability_columns(labels)] = averaged
    if len(labels) == 2:
        oof["positive_probability"] = averaged[:, 1]
    return oof


def evaluate_nested_ensemble(
    *,
    candidate: dict,
    verified_members: dict[str, tuple[dict, pd.DataFrame]],
    request: QsariaBenchmarkRequest,
    validation: NestedCVValidation,
    metric: str,
    folder: Path,
) -> dict:
    """Score fixed or inner-selected weights without refitting the member models."""
    missing = [member for member in candidate["member_ids"] if member not in verified_members]
    if missing:
        raise ValueError("Missing verified outer predictions for " + ", ".join(missing))
    members = [verified_members[key][0] for key in candidate["member_ids"]]
    frames = [verified_members[key][1] for key in candidate["member_ids"]]
    digests = {member["outer_fold_assignment_digest"] for member in members}
    if len(digests) != 1:
        raise ValueError("Ensemble members have different outer-fold assignments.")
    if any(type(member["n_fits"]) is not int or member["n_fits"] < 0 for member in members):
        raise ValueError("Every ensemble member must report its fit count.")
    labels = (
        resolve_class_labels(frames[0]["y_true"])
        if is_classification_task(request.task_type)
        else None
    )
    selection = {}
    weighting = candidate.get("weighting", "equal")
    if weighting == "inner_cv":
        selection = select_inner_weights(members, frames[0], validation, labels, metric)
        combined = []
        for fold, choice in selection.items():
            weights = [choice["weights"][key] for key in candidate["member_ids"]]
            combined.append(
                _aggregate_outer_predictions(
                    [frame[frame["outer_fold"] == fold] for frame in frames], labels, weights
                )
            )
        oof = pd.concat(combined, ignore_index=True).sort_values("source_row_index")
    elif weighting == "equal":
        oof = _aggregate_outer_predictions(frames, labels)
    else:
        raise ValueError("Unknown nested ensemble weighting.")
    pooled = _score(oof, request, labels)
    score = pooled.get(metric)
    if score is None or not math.isfinite(score):
        raise ValueError(f"The ensemble has no finite outer {metric} score.")
    outer_metrics = []
    folds = []
    for fold, rows in oof.groupby("outer_fold"):
        outer_metrics.append({"outer_fold": int(fold), **_score(rows, request, labels)})
        folds.append(
            {
                "outer_fold": int(fold),
                "test": rows["source_row_index"].tolist(),
                **selection.get(int(fold), {}),
            }
        )
    details = {
        "n_rows": len(oof),
        "n_fits": 0,
        "member_fits_reused": sum(member["n_fits"] for member in members),
        "n_outer_folds": validation.n_outer_folds,
        "n_inner_folds": validation.n_inner_folds,
        "outer_oof_metrics": pooled,
        "outer_fold_assignment_digest": next(iter(digests)),
        "selection_score": score,
    }
    if selection:
        details["weights_by_outer_fold"] = {
            str(fold): choice["weights"] for fold, choice in selection.items()
        }
        details["weight_selection"] = "greedy_with_replacement_pooled_inner_oof"
    manifest = {
        **candidate,
        **details,
        "folds": folds,
        "split_family": validation.split_family,
        "seed": validation.seed,
        "task_type": request.task_type,
        "endpoint": request.target_columns[0],
        "unit": request.unit,
        "selection_metric": metric,
        "final_all_data_refit": False,
        "members": [
            {
                "candidate_id": member["candidate_id"],
                **(
                    {"inner_oof_predictions_path": member["inner_oof_predictions_path"]}
                    if selection
                    else {"weight": 1 / len(members)}
                ),
                "outer_oof_predictions_path": member["outer_oof_predictions_path"],
                "fold_manifest_path": member.get("fold_manifest_path"),
            }
            for member in members
        ],
    }
    return {**details, **_write_nested_artifacts(folder, oof, outer_metrics, manifest)}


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
    if backend_name == "chemprop":
        smiles = data[task.smiles_columns[0]]
        scored, labels = graph_predictions(
            train_smiles=smiles.iloc[train].tolist(),
            train_target=data[target].iloc[train],
            predict_smiles=smiles.iloc[evaluate].tolist(),
            task_type=task.task_type,
            params=params,
            seed=seed,
        )
        scored.insert(0, "source_row_index", data[ROW_ID].iloc[evaluate].to_numpy())
        scored["y_true"] = data[target].iloc[evaluate].to_numpy()
        return scored, labels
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
            c
            for c in predictions
            if c.startswith("probability_") or c in {"positive_probability", CLIPPED_FEATURE_COUNT}
        ]
        scored = predictions[[ROW_ID, "prediction", *columns]].rename(
            columns={ROW_ID: "source_row_index", "prediction": "y_pred"}
        )
        scored["y_true"] = data[target].iloc[evaluate].to_numpy()
        return scored, labels


def resolve_tabular_tuning(
    request: QsariaTrainingRequest, seed: int
) -> tuple[dict[str, str], dict[str, Any], TuningConfig | None]:
    """Resolve the shared fold objective, fixed choices and estimator-specific trial space."""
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
    if request.backend.name == "chemprop":
        return resolve_graph_tuning(raw, explicit, objective)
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
    capture_inner_oof: bool = False,
    generator_recipe: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate inner-fold selection and train-only preprocessing on each untouched outer fold."""
    validation = request.validation
    backend_name = request.backend.name
    if not isinstance(validation, NestedCVValidation) or backend_name not in {
        "lightgbm",
        "sklearn",
        "chemprop",
    }:
        raise ValueError("Nested CV requires a LightGBM, scikit-learn or Chemprop request.")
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
    graph = backend_name == "chemprop"
    if graph:
        params = request.backend.model_dump(exclude_none=True, exclude={"name"})
    elif backend_name == "sklearn":
        params = request.backend.model_dump(exclude_none=True, exclude_unset=True, exclude={"name"})
        params["estimator"] = request.backend.estimator
    else:
        params = request.backend.model_dump(exclude_none=True, exclude={"name", "device"})
        if request.backend.device != "auto":
            params["device_type"] = request.backend.device
    target = request.target_columns[0]
    generated = request.representation.kind in {"generated", "molecular_graph"}
    smiles_column = "smiles" if generated else request.smiles_column
    if target in {ROW_ID, smiles_column}:
        raise ValueError("The nested CV endpoint must be distinct from row IDs and SMILES.")
    features = list(feature_columns)
    if graph and features:
        raise ValueError("Graph nested CV takes SMILES only, without tabular features.")
    if not graph and (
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
    if graph:
        from cs_copilot.tools.chemistry.standardize import standardize_smiles_column

        # Assign identical scaffold folds to all backends before normalizing model inputs.
        if smiles_column not in data:
            raise ValueError("Nested Chemprop requires SMILES for every source row.")
        data = standardize_smiles_column(data, smiles_column)
        if data[smiles_column].isna().any():
            raise ValueError("Nested Chemprop requires valid SMILES for every source row.")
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
    inner_predictions = []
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
            # Keep only the current winner's OOF predictions. The sequential
            # study resolves exact ties in favour of the earliest trial.
            retained = None

            def evaluate_candidate(selected, partition=partition):
                nonlocal retained
                folds = []
                predictions = []
                for inner in partition["inner_folds"]:
                    frame, trained_labels = fit(inner["train"], inner["val"], selected)
                    if capture_inner_oof:
                        predictions.append(frame.assign(inner_fold=inner["inner_fold"]))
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
                loss = mean_score if objective["direction"] == "minimize" else -mean_score
                if capture_inner_oof and (retained is None or loss < retained[0]):
                    retained = (loss, selected, predictions)
                return {
                    "objective": mean_score,
                    "metrics": {"all": {objective["metric"]: mean_score}},
                    "diagnostics": {"inner_fold_scores": folds},
                }

            if config is not None and config.parameters:
                adapter = GraphHeadTuningAdapter() if graph else OptunaTuningAdapter(backend_name)
                study = adapter.run(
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
            if capture_inner_oof:
                if retained is None or {**fixed, **retained[1]} != {**fixed, **best["params"]}:
                    raise ValueError("Cannot verify inner predictions for the selected trial.")
                inner_predictions.append(
                    pd.concat(retained[2], ignore_index=True).assign(
                        outer_fold=partition["outer_fold"], selected_trial=best["number"]
                    )
                )
            # The outer labels are scored only after the inner study commits to its winner.
            prediction, trained_labels = fit(partition["train"], partition["test"], best["params"])
            prediction.insert(0, "outer_fold", partition["outer_fold"])
            outer_predictions.append(prediction)
            outer_metrics.append(
                {
                    "outer_fold": partition["outer_fold"],
                    **_score(prediction, request, trained_labels),
                    **clipping_summary(prediction),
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
            if request.backend.clip_to_training_range:
                details["feature_clipping"] = {"outer_oof": clipping_summary(oof)}
        elif graph:
            details["epochs_per_fit"] = params["epochs"]
            details["early_stopping"] = False
            details["foundation_model"] = params.get("foundation_model")
            if details["foundation_model"]:
                from .advanced_features import CHEMELEON_SHA256

                details["foundation_checkpoint_sha256"] = CHEMELEON_SHA256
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
        elif graph:
            manifest["package_versions"].update(
                {name: version(name) for name in ("chemprop", "torch", "lightning")}
            )
        if generator_recipe is not None:
            manifest["generator_recipe"] = generator_recipe
            manifest["package_versions"].update(generator_recipe["versions"])
        if config and config.parameters:
            manifest["package_versions"]["optuna"] = version("optuna")
        inner_oof = pd.concat(inner_predictions, ignore_index=True) if capture_inner_oof else None
        details.update(_write_nested_artifacts(folder, oof, outer_metrics, manifest, inner_oof))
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
