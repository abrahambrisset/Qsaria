"""Fit and reload scikit-learn pipelines using the Qsaria tabular backend contract."""

from __future__ import annotations

import importlib.metadata
import json
import pickle
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.utils.validation import check_is_fitted, validate_data

from cs_copilot.storage import S3

from .backend import (
    InvalidPredictionInputError,
    PredictionBackend,
    PredictionExecutionError,
    PredictionModelRecord,
)
from .backend_capabilities import enrich_backend_environment
from .prediction_rows import ROW_ID
from .qsar_contracts import SklearnRunRequest
from .qsar_splitters import build_full_train_split_payload, build_qsar_split_payload
from .qsar_training_policy import project_now
from .training_orchestration import (
    build_classification_prediction_frame,
    classification_metrics_from_prediction_frame,
    classification_task_kind,
    compute_regression_metrics,
    encode_classification_labels,
    is_classification_task,
    json_safe_label,
    resolve_class_labels,
    strip_unnamed_columns,
    write_training_summary,
)

SKLEARN_ESTIMATORS = ("random_forest", "svm", "ridge", "dummy")
SCALED_ESTIMATORS = {"svm", "ridge"}
CLIPPED_FEATURE_COUNT = "prediction_clipped_feature_count"


class _TrainingRangeClipper(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Bound each imputed descriptor to the range learned on this fit's training rows."""

    def fit(self, X, y=None):
        values = validate_data(self, X)
        self.data_min_ = values.min(axis=0)
        self.data_max_ = values.max(axis=0)
        return self

    def transform(self, X):
        check_is_fitted(self)
        return np.clip(validate_data(self, X, reset=False), self.data_min_, self.data_max_)


def clipping_summary(frame: pd.DataFrame) -> dict[str, int]:
    """Count affected molecules and individual descriptor values in these predictions."""
    if CLIPPED_FEATURE_COUNT not in frame:
        return {}
    counts = frame[CLIPPED_FEATURE_COUNT]
    return {"n_rows_clipped": int(counts.gt(0).sum()), "n_values_clipped": int(counts.sum())}


def _pipeline(run: SklearnRunRequest, classification: bool) -> Pipeline:
    """Build the estimator and its trainable preprocessing as a single pipeline."""
    names = {
        "random_forest": ("n_estimators", "max_depth", "min_samples_leaf", "max_features"),
        "svm": ("C", "gamma", "kernel", "max_iter"),
        "ridge": ("C", "max_iter") if classification else ("alpha",),
        "dummy": (),
    }
    parameters = {k: getattr(run, k) for k in names[run.estimator] if getattr(run, k) is not None}
    if run.class_weight is not None:
        parameters["class_weight"] = run.class_weight
    if run.estimator == "random_forest":
        forest = RandomForestClassifier if classification else RandomForestRegressor
        estimator = forest(random_state=run.random_state, n_jobs=run.n_jobs, **parameters)
    elif run.estimator == "svm":
        if classification:
            estimator = SVC(probability=True, random_state=run.random_state, **parameters)
        else:
            if run.epsilon is not None:
                parameters["epsilon"] = run.epsilon
            estimator = SVR(**parameters)
    elif run.estimator == "ridge":
        estimator = (
            LogisticRegression(random_state=run.random_state, **parameters)
            if classification
            else Ridge(**parameters)
        )
    else:
        estimator = DummyClassifier(strategy="prior") if classification else DummyRegressor()

    # A descriptor with no observed training values cannot contribute at inference.
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if run.clip_to_training_range:
        steps.append(("clipper", _TrainingRangeClipper()))
    if run.estimator in SCALED_ESTIMATORS:
        steps.append(("scaler", StandardScaler()))
    steps.append(("estimator", estimator))
    return Pipeline(steps)


def _feature_names(data: pd.DataFrame, run: SklearnRunRequest) -> list[str]:
    excluded = {ROW_ID, *run.target_columns, *run.smiles_columns}
    requested = run.feature_columns
    columns = (
        list(requested)
        if requested is not None
        else [c for c in data.select_dtypes(include="number").columns if c not in excluded]
    )
    if run.clip_to_training_range and (
        CLIPPED_FEATURE_COUNT in columns or CLIPPED_FEATURE_COUNT in run.target_columns
    ):
        raise InvalidPredictionInputError(
            f"{CLIPPED_FEATURE_COUNT} is reserved for clipping counts."
        )
    if not columns or len(columns) != len(set(columns)) or excluded.intersection(columns):
        raise InvalidPredictionInputError(
            "Provide unique numeric features separate from the target, SMILES and row ID."
        )
    return columns


def _features(data: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    missing = [c for c in columns if c not in data]
    if missing:
        raise InvalidPredictionInputError(f"Missing sklearn feature columns: {missing}")
    try:
        # Molecular descriptors can be undefined. Fold-local median imputation handles
        # these identically in training and inference, without discarding molecules.
        return data[columns].apply(pd.to_numeric, errors="raise").replace([np.inf, -np.inf], np.nan)
    except (TypeError, ValueError) as exc:
        raise InvalidPredictionInputError("Sklearn requires numeric descriptor columns.") from exc


def _split(run: SklearnRunRequest, data: pd.DataFrame, features: list[str]) -> dict[str, Any]:
    splits = run.split_payload
    if splits is None:
        if run.final_refit:
            splits = build_full_train_split_payload(df=data)
        else:
            splits = build_qsar_split_payload(
                df=data,
                split_type=run.split_type,
                split_sizes=run.split_sizes or [0.8, 0.1, 0.1],
                random_state=run.random_state,
                smiles_column=next(iter(run.smiles_columns), None),
                feature_columns=features,
            )
    if len(splits) != 1 or not splits[0].get("train"):
        raise InvalidPredictionInputError("A sklearn fit requires one split with training rows.")
    split = dict(splits[0])
    indices = [i for part in ("train", "val", "test") for i in split.get(part, [])]
    if any(
        isinstance(i, bool) or not isinstance(i, Integral) or i < 0 or i >= len(data)
        for i in indices
    ) or len(indices) != len(set(indices)):
        raise InvalidPredictionInputError(
            "Split indices must be disjoint, unique input row positions."
        )
    for role in ("train", "val", "test"):
        if role in split:
            split[role] = [int(i) for i in split[role]]
    return split


def _predictions(artifact: dict[str, Any], inputs: pd.DataFrame) -> pd.DataFrame:
    features = _features(inputs, artifact["feature_columns"])
    model = artifact["model"]
    target = artifact["target_columns"][0]
    clipper = model.named_steps.get("clipper")
    if clipper is not None:
        # Count changes on the retained columns after imputation. Keep per-batch
        # diagnostics out of the fitted object so concurrent calls stay independent.
        imputed = model["imputer"].transform(features)
        features = clipper.transform(imputed)
        counts = np.count_nonzero(features != imputed, axis=1)
        model = model[2:]
    values = model.predict(features)
    if is_classification_task(artifact["task_type"]):
        predicted = build_classification_prediction_frame(
            predicted_codes=values,
            class_labels=artifact["class_labels"],
            target_column=target,
            probabilities=pd.DataFrame(model.predict_proba(features)),
        )
    else:
        predicted = pd.DataFrame({"prediction": np.asarray(values, dtype=float), target: values})
    if clipper is not None:
        predicted[CLIPPED_FEATURE_COUNT] = counts
    if ROW_ID in inputs:
        predicted.insert(0, ROW_ID, inputs[ROW_ID].to_numpy())
    return predicted


class SklearnBackend(PredictionBackend):
    """Classical scikit-learn models for prepared molecular descriptors and fingerprints."""

    backend_name = "sklearn"

    def is_available(self) -> bool:
        return True  # Importing this backend successfully loads the prediction extra.

    def describe_environment(self) -> dict[str, Any]:
        return enrich_backend_environment(
            self.backend_name,
            {
                "backend_name": self.backend_name,
                "available": True,
                "package_version": importlib.metadata.version("scikit-learn"),
                "supported_estimators": list(SKLEARN_ESTIMATORS),
                "supported_validation": [
                    "standard_qsar",
                    "holdout",
                    "repeated_holdout",
                    "nested_cv",
                    "full_train",
                ],
                "cpu_available": True,
                "supports_gpu_when_available": False,
                "supports_multi_target": False,
                "supports_uncertainty": False,
            },
        )

    def validate_model_path(self, model_path: str) -> Path:
        path = Path(model_path).expanduser()
        if path.is_dir():
            candidates = [path / "best.pkl", path / "model_0" / "best.pkl"]
            path = next((candidate for candidate in candidates if candidate.is_file()), path)
        if not path.is_file() or path.suffix != ".pkl":
            raise InvalidPredictionInputError(f"Expected a saved sklearn .pkl model: {path}")
        return path.resolve()

    def _load_artifact(self, model_record: PredictionModelRecord) -> dict[str, Any]:
        path = self.validate_model_path(model_record.model_path)
        try:
            with path.open("rb") as handle:
                artifact = pickle.load(handle)
        except (OSError, EOFError, pickle.UnpicklingError, AttributeError, ImportError) as exc:
            raise PredictionExecutionError(f"Could not load sklearn model {path}: {exc}") from exc
        if not isinstance(artifact, dict) or artifact.get("backend_name") != self.backend_name:
            raise InvalidPredictionInputError(
                "The model artifact does not contain a sklearn pipeline."
            )
        return artifact

    def accepts_precomputed_input(
        self, model_record: PredictionModelRecord, source_df: pd.DataFrame
    ) -> bool:
        columns = model_record.inference_profile.get("feature_columns")
        if not columns:
            columns = self._load_artifact(model_record)["feature_columns"]
        return bool(columns) and all(column in source_df for column in columns)

    def predict_from_csv(
        self,
        input_csv: str,
        model_record: PredictionModelRecord,
        preds_path: str,
        *,
        return_uncertainty: bool = False,
    ) -> dict[str, Any]:
        if return_uncertainty:
            raise InvalidPredictionInputError("The sklearn backend does not export uncertainty.")
        artifact = self._load_artifact(model_record)
        with S3.open(input_csv, "r") as handle:
            inputs = strip_unnamed_columns(pd.read_csv(handle))
        if ROW_ID not in inputs:
            inputs[ROW_ID] = np.arange(len(inputs))
        if not inputs[ROW_ID].is_unique or inputs[ROW_ID].isna().any():
            raise InvalidPredictionInputError(
                "Prediction input row IDs must be unique and observed."
            )
        if any(c not in inputs for c in artifact["feature_columns"]):
            from .applicability_domain import prepare_tabular_features_for_ad

            # Use the same feature recipe and identity checks as model calibration.
            # A private directory also isolates concurrent and remote CSV predictions.
            with TemporaryDirectory(prefix="qsaria_sklearn_features_") as folder:
                source = Path(folder) / "input.csv"
                smiles_column = next(
                    (c for c in model_record.task.smiles_columns if c in inputs), None
                )
                if smiles_column and smiles_column != "smiles":
                    inputs["smiles"] = inputs[smiles_column]
                inputs.to_csv(source, index=False)
                try:
                    inputs = prepare_tabular_features_for_ad(
                        input_csv=str(source),
                        record=model_record,
                        output_dir=folder,
                        feature_columns=artifact["feature_columns"],
                    )
                except KeyError as exc:
                    raise InvalidPredictionInputError(
                        "Prediction requires the trained feature columns or a SMILES column."
                    ) from exc
        output = _predictions(artifact, inputs)
        with S3.open(preds_path, "w") as handle:
            output.to_csv(handle, index=False)
        result = {
            "preds_path": preds_path,
            "rows": len(output),
            "estimator": artifact["estimator"],
            "feature_columns": artifact["feature_columns"],
        }
        if artifact.get("clip_to_training_range"):
            result["feature_clipping"] = clipping_summary(output)
        return result

    def train_model(self, request: SklearnRunRequest) -> dict[str, Any]:
        run = SklearnRunRequest.model_validate(request)
        if len(run.target_columns) != 1:
            raise InvalidPredictionInputError(
                "Sklearn training requires exactly one target column."
            )
        with S3.open(run.train_csv, "r") as handle:
            data = strip_unnamed_columns(pd.read_csv(handle))
        target = run.target_columns[0]
        if target not in data:
            raise InvalidPredictionInputError(f"Missing target column: {target}.")
        columns = _feature_names(data, run)
        split = _split(run, data, columns)
        train = data.iloc[split["train"]]
        X_train = _features(train, columns)
        observed = X_train.notna().any()
        if not observed.any():
            raise InvalidPredictionInputError(
                "No training feature contains an observed finite value."
            )
        y_train = train[target]
        if y_train.isna().any():
            raise InvalidPredictionInputError("Training labels must be observed.")
        if y_train.nunique() > 1 and any(train[c].eq(y_train).all() for c in columns):
            raise InvalidPredictionInputError(
                "A training feature is a value-for-value copy of the target."
            )

        classification = is_classification_task(run.task_type)
        labels, mapping = [], {}
        if classification:
            labels = resolve_class_labels(y_train)
            if len(labels) < 2:
                raise InvalidPredictionInputError(
                    "Classification requires at least two training classes."
                )
            y_train, mapping = encode_classification_labels(y_train, labels)
        else:
            y_train = pd.to_numeric(y_train, errors="coerce")
            if not np.isfinite(y_train).all():
                raise InvalidPredictionInputError(
                    "Regression requires finite numeric measurements."
                )
        model = _pipeline(run, classification)
        if not observed.all() and any(c.startswith("mordred_") for c in columns):
            # SimpleImputer also drops empty columns but warns with hundreds of
            # descriptor names at every transform. Persist the fold's selection.
            model.set_params(
                imputer=ColumnTransformer(
                    [("median", model["imputer"], observed.index[observed].tolist())]
                )
            )
        started = project_now()
        try:
            model.fit(X_train, y_train)
        except (ValueError, TypeError) as exc:
            raise PredictionExecutionError(
                f"Sklearn {run.estimator} fitting failed: {exc}"
            ) from exc

        labels = [json_safe_label(label) for label in labels]
        artifact = {
            "backend_name": self.backend_name,
            "estimator": run.estimator,
            "model": model,
            "scaled": run.estimator in SCALED_ESTIMATORS,
            "clip_to_training_range": run.clip_to_training_range,
            "task_type": run.task_type,
            "feature_columns": columns,
            "target_columns": [target],
            "class_labels": labels,
            "label_mapping": mapping,
            "sklearn_version": importlib.metadata.version("scikit-learn"),
            "train_csv": run.train_csv,
            "trained_at": started.isoformat(),
        }

        root = Path(run.output_dir).expanduser().resolve()
        model_dir = root / "model_0"
        metrics: dict[str, Any] = {}
        frames: dict[str, pd.DataFrame] = {}
        paths: dict[str, str] = {}
        for role, partition in (("validation", "val"), ("test", "test")):
            indices = split.get(partition, [])
            if not indices:
                continue
            held = data.iloc[indices].copy()
            if held[target].isna().any():
                raise InvalidPredictionInputError(
                    "Evaluation requires an observed target for every row."
                )
            if ROW_ID not in held:
                held[ROW_ID] = indices
            frame = _predictions(artifact, held.drop(columns=[target]))
            frame["y_true"] = held[target].to_numpy()
            frame["y_pred"] = frame["prediction"]
            if classification:
                codes, _ = encode_classification_labels(frame["y_true"], labels)
                if codes.isna().any():
                    raise InvalidPredictionInputError(
                        "The evaluation partition contains an unknown training class."
                    )
                metrics[role] = classification_metrics_from_prediction_frame(
                    frame,
                    true_column="y_true",
                    prediction_column="y_pred",
                    target_column=target,
                    class_labels=labels,
                )
            else:
                metrics[role] = compute_regression_metrics(
                    frame["y_true"],
                    frame["y_pred"],
                    target_column=target,
                    absolute_error_tolerance=run.absolute_error_tolerance,
                )
            if metrics[role].get("n") != len(held):
                raise InvalidPredictionInputError(
                    "Incomplete held-out predictions or observations."
                )
            frames[role] = frame

        if run.persist_artifacts:
            model_dir.mkdir(parents=True, exist_ok=True)
            model_path = model_dir / "best.pkl"
            with model_path.open("wb") as handle:
                pickle.dump(artifact, handle)
            paths.update(
                model_path=str(model_path),
                best_model_path=str(model_path),
                summary_path=str(root / "cs_copilot_training_summary.json"),
                splits_path=str(root / "splits.json"),
            )
            Path(paths["splits_path"]).write_text(json.dumps([split], indent=2) + "\n")
            for role, frame in frames.items():
                filename = model_dir / f"{role}_predictions.csv"
                frame.to_csv(filename, index=False)
                paths[f"{role}_predictions_path"] = str(filename)

        ended = project_now()
        train_args = run.parameter_payload()
        train_args.pop("split_payload", None)  # Already recorded with normalized source positions.
        result = {
            **paths,
            "output_dir": str(root),
            "backend_name": self.backend_name,
            "estimator": run.estimator,
            "task_type": run.task_type,
            "task_kind": (
                classification_task_kind(run.task_type, len(labels))
                if classification
                else "regression"
            ),
            "sklearn_version": artifact["sklearn_version"],
            "estimator_class": type(model["estimator"]).__name__,
            "estimator_parameters": model["estimator"].get_params(deep=False),
            "feature_imputation": "training_median",
            "n_features_missing_in_training": int((~observed).sum()),
            "feature_scaling": "standard_scaler" if artifact["scaled"] else "none",
            "clip_to_training_range": run.clip_to_training_range,
            "feature_columns": columns,
            "feature_count": len(columns),
            "target_column": target,
            "target_columns": [target],
            "class_labels": labels,
            "label_mapping": mapping,
            "class_count": len(labels) if classification else None,
            "positive_class_label": labels[1] if len(labels) == 2 else None,
            "metrics": metrics,
            "metrics_status": "evaluated" if metrics else "not_evaluated",
            "evaluation_required": not bool(metrics),
            "split_payload": [split],
            "effective_split_payload": [split],
            "split_metadata": split.get("metadata", {}),
            "effective_train_count": len(train),
            "validation_count": len(split.get("val", [])),
            "test_count": len(split.get("test", [])),
            "has_validation_split": bool(split.get("val")),
            "validation_protocol": run.validation_protocol,
            "split_type": run.split_type,
            "final_refit": run.final_refit,
            "random_state": run.random_state,
            "effective_train_args": train_args,
            "started_at": started.isoformat(),
            "completed_at": ended.isoformat(),
            "duration_seconds": (ended - started).total_seconds(),
        }
        if run.clip_to_training_range:
            result["feature_clipping"] = {
                role: clipping_summary(frame) for role, frame in frames.items()
            }
        if run.persist_artifacts:
            write_training_summary(Path(paths["summary_path"]), result)
        if run.return_prediction_frames:
            result.update({f"{role}_prediction_frame": frame for role, frame in frames.items()})
        return result
