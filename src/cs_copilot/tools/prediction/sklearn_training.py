"""Train deployable sklearn pipelines under QSARIA's shared validation policy."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

from cs_copilot.storage import S3

from .hyperparameter_tuning import OptunaTuningAdapter, tuning_metadata_for_catalog
from .nested_cv import resolve_tabular_tuning
from .prediction_rows import ROW_ID
from .qsar_contracts import QsariaTrainingRequest, canonical_validation_strategy
from .qsar_splitters import build_full_train_split_payload, build_qsar_split_payload
from .qsar_training_policy import assess_protocol_results
from .qsar_validation_strategy import resolve_validation_strategy
from .sklearn_backend import SklearnBackend, SklearnRunRequest
from .training_orchestration import write_training_summary


def _select(
    data: pd.DataFrame,
    split: dict,
    request: QsariaTrainingRequest,
    run_args: dict,
    folder: Path,
    seed: int,
) -> tuple[dict, dict, dict, int]:
    """Evaluate every candidate on the same validation rows, with test rows excluded."""
    objective, fixed, config = resolve_tabular_tuning(request, seed)
    search = bool(config and config.parameters)
    train, validation = split["train"], split["val"]
    local_split = [
        {
            "train": list(range(len(train))),
            "val": list(range(len(train), len(train) + len(validation))),
        }
    ]
    predictions_path = folder / "selection_validation_predictions.csv"
    diagnostics = {"train_count": len(train), "validation_count": len(validation)}
    best: dict[str, Any] = {}
    n_fits = 0

    with tempfile.TemporaryDirectory(dir=folder) as temporary:
        candidate_csv = Path(temporary) / "candidates.csv"
        data.iloc[[*train, *validation]].to_csv(candidate_csv, index=False)

        def evaluate(parameters: dict) -> dict:
            nonlocal n_fits
            n_fits += 1
            candidate = SklearnRunRequest(
                **{**run_args, **parameters, "train_csv": str(candidate_csv)},
                split_payload=local_split,
                persist_artifacts=False,
                return_prediction_frames=True,
            )
            result = SklearnBackend().train_model(candidate)
            metrics = result["metrics"]["validation"]
            score = metrics.get(objective["metric"])
            if search and (score is None or not math.isfinite(score)):
                raise ValueError(
                    f"Validation metric {objective['metric']} is undefined for selection."
                )
            if not best or (
                search
                and (
                    score < best["score"]
                    if objective["direction"] == "minimize"
                    else score > best["score"]
                )
            ):
                result["validation_prediction_frame"].to_csv(predictions_path, index=False)
                best.update(
                    score=score,
                    parameters=dict(parameters),
                    metrics={"all": metrics},
                    diagnostics=diagnostics,
                    predictions_path=str(predictions_path),
                )
                if request.backend.clip_to_training_range:
                    best["feature_clipping"] = result["feature_clipping"]["validation"]
            return {"objective": score, "metrics": {"all": metrics}, "diagnostics": diagnostics}

        if search:
            study = OptunaTuningAdapter("sklearn").run(
                config=config, fixed_parameters=fixed, evaluate=evaluate
            )
            if not study.best_trial:
                raise ValueError(
                    study.reason or "No scikit-learn candidate produced a validation score."
                )
            tuning = {
                **study.as_dict(),
                "seed": config.seed,
                "search_space": config.search_space,
                "summary_path": str(folder / "hyperparameter_tuning_summary.json"),
            }
            write_training_summary(Path(tuning["summary_path"]), tuning)
        else:
            evaluate(fixed)
            tuning = {"status": "disabled" if config is None else "fixed", "objective": objective}
    return best["parameters"], best, tuning, n_fits


def _fit_split(
    data: pd.DataFrame,
    request: QsariaTrainingRequest,
    run: dict,
    run_args: dict,
    folder: Path,
) -> dict:
    folder.mkdir()
    run_args = {
        **run_args,
        "split_type": run["backend_split_type"],
        "split_sizes": run["split_sizes"],
    }
    full_train = run["backend_split_type"] == "final_refit"
    if full_train:
        selection = build_full_train_split_payload(df=data)
    else:
        selection = build_qsar_split_payload(
            df=data,
            split_type=run["backend_split_type"],
            split_sizes=run["split_sizes"],
            random_state=run["seed"],
            smiles_column=run_args["smiles_columns"][0],
            feature_columns=run_args["feature_columns"],
        )
    split = selection[0]
    params, validation, tuning, n_fits = {}, {}, {"status": "disabled"}, 0
    deployment = selection
    if split.get("val"):
        params, validation, tuning, n_fits = _select(
            data, split, request, run_args, folder, run["seed"]
        )
        deployment = build_full_train_split_payload(
            df=data, train_indices=split["train"] + split["val"], test_indices=split["test"]
        )
    elif request.tuning.enabled:
        raise ValueError("Hyperparameter tuning requires a validation partition.")
    final_args = {**run_args, **params, "output_dir": str(folder)}
    final = SklearnBackend().train_model(
        SklearnRunRequest(
            **final_args,
            split_payload=deployment,
            final_refit=bool(validation) or full_train,
        )
    )
    final.update(
        strategy=run["backend_split_type"],
        strategy_family=run.get("split_family", run["backend_split_type"]),
        strategy_label=run["label"],
        seed=run["seed"],
        primary=run["primary"],
        selection_split_payload=selection,
        selected_hyperparameters={
            **request.backend.model_dump(exclude={"name"}, exclude_none=True),
            **params,
        },
        hyperparameter_tuning=tuning,
        hyperparameter_tuning_summary_path=tuning.get("summary_path"),
        catalog_hyperparameter_tuning=tuning_metadata_for_catalog(tuning),
        n_fits=n_fits + 1,
    )
    if validation:
        final["selection_validation"] = validation
        final["validation_predictions_path"] = validation["predictions_path"]
        final["metrics"]["validation"] = validation["metrics"]["all"]
        if "feature_clipping" in validation:
            final["feature_clipping"]["validation"] = validation["feature_clipping"]
    write_training_summary(Path(final["summary_path"]), final)
    return final


def run_sklearn_training(
    *,
    train_csv: str,
    request: QsariaTrainingRequest,
    output_dir: str,
    feature_columns: list[str] | None,
) -> dict:
    """Fit one deployment model per holdout, keeping pre-refit selection evidence."""
    if request.backend.name != "sklearn" or request.validation.kind not in {
        "standard_qsar",
        "holdout",
        "repeated_holdout",
        "full_train",
    }:
        raise ValueError(
            "Expected a scikit-learn holdout, repeated holdout or full-training request."
        )
    with S3.open(train_csv, "r") as handle:
        data = pd.read_csv(handle)
    if ROW_ID not in data:
        data[ROW_ID] = range(len(data))
    if data[ROW_ID].isna().any() or data[ROW_ID].duplicated().any():
        raise ValueError("Each QSAR row must have a unique, observed source row ID.")
    smiles = request.smiles_column
    if smiles not in data and "smiles" in data:
        smiles = "smiles"
    policy = resolve_validation_strategy(
        requested_protocol="standard_qsar",
        validation_strategy=canonical_validation_strategy(request.validation),
        training_profile=request.compute.profile,
        base_seed=request.validation.seed,
    )
    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="sklearn_", dir=root))
    run_args = {
        **request.backend.model_dump(exclude={"name"}, exclude_none=True),
        "train_csv": str(train_csv),
        "output_dir": str(folder),
        "task_type": request.task_type,
        "target_columns": request.target_columns,
        "smiles_columns": [smiles],
        "feature_columns": feature_columns,
        "absolute_error_tolerance": request.absolute_error_tolerance,
        "random_state": policy["seed_policy"]["model_seed"],
        "validation_protocol": policy["protocol"],
    }
    results = [
        _fit_split(data, request, run, run_args, folder / run["label"])
        for run in policy["split_runs"]
    ]
    primary = next(item for item in results if item["primary"])
    summary_path = folder / "cs_copilot_training_summary.json"
    result = {
        **primary,
        "summary_path": str(summary_path),
        "canonical_summary_path": str(summary_path),
        "output_dir": str(folder),
        "train_csv": str(train_csv),
        "candidate_train_csv": str(train_csv),
        "validation_strategy": policy.get("validation_strategy", {}),
        "validation_strategy_type": request.validation.kind,
        "seed_policy": policy["seed_policy"],
        "split_runs": policy["split_runs"],
        "split_results": results,
        "validation_assessment": assess_protocol_results(results),
        "n_fits": sum(item["n_fits"] for item in results),
    }
    write_training_summary(summary_path, result)
    return result
