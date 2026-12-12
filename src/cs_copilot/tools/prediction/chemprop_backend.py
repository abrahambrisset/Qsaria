#!/usr/bin/env python
# coding: utf-8
"""
Chemprop backend adapter.

This adapter intentionally keeps the rest of the codebase insulated from the
specific Chemprop CLI/API.  The initial implementation uses the Chemprop CLI
because it provides a stable operational path for training and prediction over
CSV files, which fits the project's S3/local file abstraction well.
"""

from __future__ import annotations

import csv
import importlib.metadata
import importlib.util
import logging
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import pandas as pd

from .backend import (
    BackendNotAvailableError,
    InvalidPredictionInputError,
    PredictionBackend,
    PredictionExecutionError,
    PredictionModelRecord,
    PredictionTaskSpec,
)
from .backend_capabilities import enrich_backend_environment
from .chemprop_adapter import normalize_chemprop_classification_predictions
from .prediction_rows import ROW_ID
from .qsar_contracts import CHEMELEON_HEAD_PARAMETERS, ChempropHpoptWorkerJob, ChempropRunRequest
from .training_orchestration import is_classification_task, normalize_task_type

logger = logging.getLogger(__name__)

EPOCH_PROGRESS_RE = re.compile(r"\bepoch\b[^0-9]*(\d+)(?:\s*/\s*(\d+))?", re.IGNORECASE)
# Ray Tune writes a periodically refreshed table to the Chemprop CLI stream.  The
# table uses either ASCII or Unicode separators depending on the installed Ray
# version, hence the deliberately small and separator-tolerant expression.
RAY_TUNE_TRIAL_STATUS_RE = re.compile(
    r"(?P<trial>[A-Za-z][\w.-]*_[A-Za-z0-9]+)\s*(?:[|│]\s*|\s{2,})"
    r"(?P<status>PENDING|RUNNING|TERMINATED|ERROR|PAUSED)\b",
    re.IGNORECASE,
)
DEFAULT_CHEMPROP_FINGERPRINT_FFN_BLOCK_INDEX = -1


class _RayTuneTrialTracker:
    """Extract truthful sequential candidate progress from Ray's CLI table.

    Qsaria's native Chemprop HPO configuration deliberately uses FIFO with one
    concurrent trial.  Under that contract, the number of terminal trials plus
    the one active trial is the candidate ordinal.  We only emit a value once
    Ray itself has exposed an active trial, never by examining checkpoints or
    temporary Ray files.
    """

    _ACTIVE_STATUSES = {"RUNNING", "PENDING", "PAUSED"}
    _TERMINAL_STATUSES = {"TERMINATED", "ERROR"}

    def __init__(self, total_trials: Optional[int]) -> None:
        self.total_trials = int(total_trials) if total_trials else None
        self._trial_statuses: Dict[str, str] = {}

    def observe(self, line: str) -> Optional[Dict[str, Any]]:
        """Return a progress event when a Ray table row changes state."""

        match = RAY_TUNE_TRIAL_STATUS_RE.search(line)
        if match is None or self.total_trials is None:
            return None

        trial_id = match.group("trial")
        status = match.group("status").upper()
        if self._trial_statuses.get(trial_id) == status:
            return None
        self._trial_statuses[trial_id] = status

        active_trials = [
            current_id
            for current_id, current_status in self._trial_statuses.items()
            if current_status in self._ACTIVE_STATUSES
        ]
        # HPO is configured sequentially.  If this invariant is ever relaxed,
        # withholding the ordinal is safer than displaying a fabricated one.
        if len(active_trials) != 1:
            return None

        completed_trials = sum(
            current_status == "TERMINATED" for current_status in self._trial_statuses.values()
        )
        failed_trials = sum(
            current_status == "ERROR" for current_status in self._trial_statuses.values()
        )
        candidate_index = completed_trials + failed_trials + 1
        if not 1 <= candidate_index <= self.total_trials:
            return None

        return {
            "event": "ray_tune_trial_status",
            "trial_id": active_trials[0],
            "trial_status": self._trial_statuses[active_trials[0]],
            "candidate_index": candidate_index,
            "total_trials": self.total_trials,
            "completed_trials": completed_trials,
            "failed_trials": failed_trials,
        }


class ChempropBackend(PredictionBackend):
    """Prediction backend built around Chemprop v2 CLI commands."""

    backend_name = "chemprop"
    MODEL_EXTENSIONS = (".ckpt", ".pt")

    @staticmethod
    def _input_smiles_columns(input_path: Path, columns: list[str]) -> list[str]:
        """The inference facade normalizes a single supplied structure column to smiles."""
        if len(columns) == 1 and columns[0] != "smiles":
            header = pd.read_csv(input_path, nrows=0).columns
            if columns[0] not in header and "smiles" in header:
                return ["smiles"]
        return columns

    @staticmethod
    def _foundation_args(request: ChempropRunRequest, args: list[str]) -> dict[str, str]:
        if request.foundation_model is None:
            return {}
        from .advanced_features import CHEMELEON_SHA256, ensure_chemeleon_weights

        # The named Chemprop provider reads ~/.chemprop/chemeleon_mp.pt. Its
        # local-path option instead expects a complete, serialized Chemprop MPNN.
        ensure_chemeleon_weights()
        args.extend(["--from-foundation", request.foundation_model])
        return {
            "foundation_model": request.foundation_model,
            "foundation_checkpoint_sha256": CHEMELEON_SHA256,
        }

    @staticmethod
    def _classification_targets_from_record(
        model_record: PredictionModelRecord,
    ) -> Dict[str, Dict[str, Any]]:
        targets: Dict[str, Dict[str, Any]] = {}
        for source in (
            model_record.inference_profile or {},
            model_record.training_data_summary or {},
        ):
            stored = source.get("classification_targets")
            if isinstance(stored, dict):
                targets.update(
                    {
                        str(target): dict(metadata)
                        for target, metadata in stored.items()
                        if isinstance(metadata, dict)
                    }
                )
        primary_target = (model_record.task.target_columns or [None])[0]
        if primary_target and primary_target not in targets:
            for source in (
                model_record.inference_profile or {},
                model_record.training_data_summary or {},
            ):
                labels = source.get("class_labels")
                if labels:
                    targets[primary_target] = {
                        "class_labels": list(labels),
                        "class_count": int(source.get("class_count") or len(labels)),
                        "label_mapping": source.get("label_mapping") or {},
                    }
                    break
        return targets

    def _find_cli_path(self) -> Optional[str]:
        cli_path = shutil.which("chemprop")
        if cli_path:
            return cli_path

        candidate_roots = []

        venv_root = os.getenv("VIRTUAL_ENV")
        if venv_root:
            candidate_roots.append(Path(venv_root))

        candidate_roots.append(Path(sys.prefix))
        candidate_roots.append(Path("/app/.venv"))

        seen = set()
        for root in candidate_roots:
            if root in seen:
                continue
            seen.add(root)
            venv_cli = root / "bin" / "chemprop"
            if venv_cli.exists():
                return str(venv_cli)

        return None

    def _package_version(self) -> Optional[str]:
        try:
            return importlib.metadata.version("chemprop")
        except importlib.metadata.PackageNotFoundError:
            return None

    def is_available(self) -> bool:
        cli_path = self._find_cli_path()
        if cli_path:
            return True

        if self._package_version() is None:
            return False

        return importlib.util.find_spec("chemprop") is not None

    def describe_environment(self) -> Dict[str, Any]:
        version = self._package_version()

        return enrich_backend_environment(
            self.backend_name,
            {
                "backend_name": self.backend_name,
                "available": self.is_available(),
                "cli_path": self._find_cli_path(),
                "package_version": version,
            },
        )

    def validate_model_path(self, model_path: str) -> Path:
        path = Path(model_path).expanduser()
        if not path.exists():
            raise InvalidPredictionInputError(f"Model path does not exist: {model_path}")

        if path.is_file() and path.suffix not in self.MODEL_EXTENSIONS:
            raise InvalidPredictionInputError(
                f"Chemprop model artifact must end with one of {self.MODEL_EXTENSIONS}: {model_path}"
            )

        return path

    def _ensure_available(self) -> None:
        if not self.is_available():
            env = self.describe_environment()
            raise BackendNotAvailableError(
                "Chemprop backend is not available. "
                "Install the optional dependency and ensure the `chemprop` CLI is on PATH. "
                f"Environment snapshot: {env}"
            )

    def _extract_epoch_progress(self, line: str) -> tuple[Optional[int], Optional[int]]:
        match = EPOCH_PROGRESS_RE.search(line)
        if not match:
            return None, None

        current_epoch = int(match.group(1))
        total_epochs = int(match.group(2)) if match.group(2) else None
        return current_epoch, total_epochs

    def _parse_run_index(self, name: str, prefix: str) -> Optional[int]:
        if not name.startswith(prefix):
            return None
        suffix = name[len(prefix) :]
        if not suffix.isdigit():
            return None
        return int(suffix)

    def _read_last_metrics_row(self, metrics_path: Path) -> Optional[Dict[str, str]]:
        try:
            with metrics_path.open("r", newline="") as fh:
                reader = csv.DictReader(fh)
                last_row: Optional[Dict[str, str]] = None
                for row in reader:
                    if any((value or "").strip() for value in row.values()):
                        last_row = row
                return last_row
        except Exception as exc:
            logger.debug("Could not read metrics CSV %s: %s", metrics_path, exc)
            return None

    def _get_metrics_progress(
        self,
        *,
        output_dir: Path,
        total_epochs: Optional[int],
        total_replicates: Optional[int],
        total_models: Optional[int],
    ) -> Optional[Dict[str, Any]]:
        metrics_candidates = list(output_dir.rglob("metrics.csv"))
        if not metrics_candidates:
            return None

        try:
            latest_metrics = max(metrics_candidates, key=lambda path: path.stat().st_mtime)
        except Exception:
            return None

        last_row = self._read_last_metrics_row(latest_metrics)
        if not last_row:
            return None

        try:
            rel_parts = latest_metrics.relative_to(output_dir).parts
        except Exception:
            rel_parts = latest_metrics.parts

        replicate_idx: Optional[int] = None
        model_idx: Optional[int] = None
        for part in rel_parts:
            if replicate_idx is None:
                replicate_idx = self._parse_run_index(part, "replicate_")
            if model_idx is None:
                model_idx = self._parse_run_index(part, "model_")

        epoch_raw = (last_row.get("epoch") or "").strip()
        epoch = int(float(epoch_raw)) if epoch_raw else None

        return {
            "metrics_path": latest_metrics,
            "replicate_index": replicate_idx,
            "model_index": model_idx,
            "replicate_display": (
                f"{(replicate_idx + 1)}/{total_replicates}"
                if replicate_idx is not None and total_replicates
                else None
            ),
            "model_display": (
                f"{(model_idx + 1)}/{total_models}"
                if model_idx is not None and total_models
                else None
            ),
            "epoch": epoch,
            "epoch_display": (
                f"{epoch}/{total_epochs}" if epoch is not None and total_epochs else None
            ),
            "step": (last_row.get("step") or "").strip() or None,
        }

    def _run_cli(
        self,
        args: list[str],
        *,
        resolve_chemprop_cli: bool = True,
        progress_label: Optional[str] = None,
        heartbeat_seconds: float = 120.0,
        output_dir: Optional[Path] = None,
        total_epochs: Optional[int] = None,
        total_replicates: Optional[int] = None,
        total_models: Optional[int] = None,
        total_trials: Optional[int] = None,
        env_overrides: Optional[Dict[str, str]] = None,
        cwd: Optional[Path] = None,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> subprocess.CompletedProcess:
        self._ensure_available()
        if resolve_chemprop_cli:
            cli_path = self._find_cli_path()
            if cli_path:
                args = [cli_path, *args[1:]]
        logger.info("Running Chemprop command: %s", " ".join(args))

        process_environment = os.environ.copy()
        process_environment.update(env_overrides or {})
        process = subprocess.Popen(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=process_environment,
            cwd=str(cwd) if cwd is not None else None,
        )

        stream_queue: queue.Queue[tuple[str, str]] = queue.Queue()
        stdout_lines: list[str] = []
        stderr_lines: list[str] = []
        last_epoch: Optional[int] = None
        observed_total_epochs: Optional[int] = None
        last_progress_line: Optional[str] = None
        started_at = time.monotonic()
        next_heartbeat_at = started_at + heartbeat_seconds
        ray_trial_tracker = _RayTuneTrialTracker(total_trials)

        def publish_progress(**payload: Any) -> None:
            """Emit best-effort progress without coupling CLI execution to the UI."""
            if progress_callback is None:
                return
            try:
                progress_callback(payload)
            except Exception:  # pragma: no cover - UI telemetry must never stop Chemprop
                pass

        def _pump_stream(stream, source: str) -> None:
            try:
                if stream is None:
                    return
                for line in iter(stream.readline, ""):
                    stream_queue.put((source, line))
            finally:
                if stream is not None:
                    stream.close()

        def _consume_stream_line(source: str, line: str) -> None:
            """Collect a CLI line and forward any observed backend telemetry."""

            nonlocal last_epoch, observed_total_epochs, last_progress_line
            if source == "stdout":
                stdout_lines.append(line)
            else:
                stderr_lines.append(line)

            stripped = line.rstrip()
            if not stripped:
                return

            ray_trial_progress = ray_trial_tracker.observe(stripped)
            if ray_trial_progress is not None:
                publish_progress(**ray_trial_progress)

            current_epoch, observed_total = self._extract_epoch_progress(stripped)
            if current_epoch is None:
                return

            epoch_changed = current_epoch != last_epoch
            last_epoch = current_epoch
            if observed_total is not None:
                observed_total_epochs = observed_total
            last_progress_line = stripped
            if epoch_changed:
                publish_progress(
                    event="epoch",
                    epoch=current_epoch,
                    total_epochs=observed_total_epochs or total_epochs,
                    progress_label=progress_label,
                )

        stdout_thread = threading.Thread(
            target=_pump_stream, args=(process.stdout, "stdout"), daemon=True
        )
        stderr_thread = threading.Thread(
            target=_pump_stream, args=(process.stderr, "stderr"), daemon=True
        )
        stdout_thread.start()
        stderr_thread.start()

        try:
            while True:
                try:
                    source, line = stream_queue.get(timeout=1.0)
                    _consume_stream_line(source, line)
                except queue.Empty:
                    pass

                if process.poll() is not None:
                    while True:
                        try:
                            source, line = stream_queue.get_nowait()
                            _consume_stream_line(source, line)
                        except queue.Empty:
                            break
                    break

                now = time.monotonic()
                if now >= next_heartbeat_at:
                    elapsed_seconds = int(now - started_at)
                    minutes, seconds = divmod(elapsed_seconds, 60)
                    metrics_progress = (
                        self._get_metrics_progress(
                            output_dir=output_dir,
                            total_epochs=total_epochs,
                            total_replicates=total_replicates,
                            total_models=total_models,
                        )
                        if output_dir is not None
                        else None
                    )

                    if metrics_progress is not None:
                        parts = [f"split={progress_label or output_dir.name}"]
                        if metrics_progress.get("replicate_display"):
                            parts.append(f"replicate={metrics_progress['replicate_display']}")
                        if metrics_progress.get("model_display"):
                            parts.append(f"model={metrics_progress['model_display']}")
                        if metrics_progress.get("epoch_display"):
                            parts.append(f"epoch={metrics_progress['epoch_display']}")
                        elif metrics_progress.get("epoch") is not None:
                            parts.append(f"epoch={metrics_progress['epoch']}")
                        if metrics_progress.get("step"):
                            parts.append(f"step={metrics_progress['step']}")
                        logger.info(
                            "Training status: %s (elapsed=%dm%02ds)",
                            ", ".join(parts),
                            minutes,
                            seconds,
                        )
                    elif last_epoch is not None:
                        if observed_total_epochs:
                            percent = min(
                                100.0,
                                max(
                                    0.0, (float(last_epoch) / float(observed_total_epochs)) * 100.0
                                ),
                            )
                            logger.info(
                                "Chemprop status [%s]: still running after %dm%02ds, epoch %s/%s (%.1f%%).",
                                progress_label or "training",
                                minutes,
                                seconds,
                                last_epoch,
                                observed_total_epochs,
                                percent,
                            )
                        else:
                            logger.info(
                                "Chemprop status [%s]: still running after %dm%02ds, latest epoch seen: %s.",
                                progress_label or "training",
                                minutes,
                                seconds,
                                last_epoch,
                            )
                    elif output_dir is not None:
                        logger.info(
                            "Training status: split=%s, waiting for first metrics (elapsed=%dm%02ds)",
                            progress_label or output_dir.name,
                            minutes,
                            seconds,
                        )
                    elif last_progress_line:
                        logger.info(
                            "Chemprop status [%s]: still running after %dm%02ds, last progress line: %s",
                            progress_label or "training",
                            minutes,
                            seconds,
                            last_progress_line,
                        )
                    else:
                        logger.info(
                            "Chemprop status [%s]: still running after %dm%02ds.",
                            progress_label or "training",
                            minutes,
                            seconds,
                        )
                    next_heartbeat_at = now + heartbeat_seconds
        finally:
            stdout_thread.join(timeout=1.0)
            stderr_thread.join(timeout=1.0)

        stdout = "".join(stdout_lines).strip()
        stderr = "".join(stderr_lines).strip()
        if process.returncode != 0:
            details = stderr or stdout or "Chemprop CLI exited with a non-zero status."
            raise PredictionExecutionError(
                f"Chemprop execution failed. Command: {' '.join(args)} | Details: {details}"
            )

        return subprocess.CompletedProcess(
            args=args,
            returncode=process.returncode,
            stdout=stdout,
            stderr=stderr,
        )

    def predict_from_csv(
        self,
        input_csv: str,
        model_record: PredictionModelRecord,
        preds_path: str,
        *,
        return_uncertainty: bool = False,
    ) -> Dict[str, Any]:
        input_path = Path(input_csv).expanduser()
        if not input_path.exists():
            raise InvalidPredictionInputError(f"Input CSV does not exist: {input_csv}")

        model_path = self.validate_model_path(model_record.model_path)
        output_path = Path(preds_path).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        args = [
            "chemprop",
            "predict",
            "--test-path",
            str(input_path),
            "--model-paths",
            str(model_path),
            "--preds-path",
            str(output_path),
        ]

        if model_record.task.smiles_columns:
            args.extend(
                [
                    "--smiles-columns",
                    *self._input_smiles_columns(input_path, model_record.task.smiles_columns),
                ]
            )

        if model_record.task.reaction_columns:
            args.extend(["--reaction-columns", *model_record.task.reaction_columns])

        if return_uncertainty and model_record.task.uncertainty_method:
            args.extend(["--uncertainty-method", model_record.task.uncertainty_method])
            if model_record.task.calibration_method:
                args.extend(["--calibration-method", model_record.task.calibration_method])

        completed = self._run_cli(args)
        prediction_format = "chemprop_native"
        if is_classification_task(model_record.task.task_type):
            native_predictions = pd.read_csv(output_path)
            normalized_predictions = normalize_chemprop_classification_predictions(
                native_predictions,
                task=model_record.task,
                classification_targets=self._classification_targets_from_record(model_record),
            )
            normalized_predictions.to_csv(output_path, index=False)
            prediction_format = "qsaria_classification_canonical"
        return {
            "backend": self.backend_name,
            "command": args,
            "preds_path": str(output_path),
            "prediction_format": prediction_format,
            "stdout": completed.stdout.strip(),
            "stderr": completed.stderr.strip(),
        }

    def fingerprint_from_csv(
        self,
        *,
        input_csv: str,
        model_path: str,
        output_csv: str,
        smiles_columns: Optional[list[str]] = None,
        ffn_block_index: int = DEFAULT_CHEMPROP_FINGERPRINT_FFN_BLOCK_INDEX,
    ) -> Dict[str, Any]:
        """Extract official Chemprop learned representations for AD scoring."""
        input_path = Path(input_csv).expanduser()
        if not input_path.exists():
            raise InvalidPredictionInputError(f"Input CSV does not exist: {input_csv}")

        resolved_model_path = self.validate_model_path(model_path)
        output_path = Path(output_csv).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        args = [
            "chemprop",
            "fingerprint",
            "--test-path",
            str(input_path),
            "--model-paths",
            str(resolved_model_path),
            "--ffn-block-index",
            str(int(ffn_block_index)),
            "--output",
            str(output_path),
            "--num-workers",
            "0",
            "--accelerator",
            "cpu",
        ]
        if smiles_columns:
            args.extend(
                ["--smiles-columns", *self._input_smiles_columns(input_path, smiles_columns)]
            )

        completed = self._run_cli(args, progress_label="chemprop_fingerprint")
        cli_output_path = output_path.with_stem(f"{output_path.stem}_0")
        source_path = cli_output_path if cli_output_path.exists() else output_path
        if not source_path.exists():
            raise PredictionExecutionError(
                "Chemprop fingerprint completed but no fingerprint CSV was produced. "
                f"Expected {cli_output_path} or {output_path}."
            )

        frame = pd.read_csv(source_path)
        rename = {
            column: f"chemprop_{column}"
            for column in frame.columns
            if str(column).startswith("fp_")
        }
        frame = frame.rename(columns=rename)
        feature_columns = [str(column) for column in frame.columns if column != ROW_ID]
        # Chemprop 2.2 fingerprints use an unshuffled test loader with drop_last=False
        # and write only embedding values. Restore the verified positional IDs here.
        input_ids = pd.read_csv(input_path, usecols=lambda c: c == ROW_ID)
        if ROW_ID in input_ids:
            if (
                len(frame) != len(input_ids)
                or input_ids[ROW_ID].isna().any()
                or not input_ids[ROW_ID].is_unique
            ):
                raise PredictionExecutionError("Fingerprint rows do not match the input-row IDs.")
            frame[ROW_ID] = input_ids[ROW_ID].to_numpy()
        frame.to_csv(output_path, index=False)
        return {
            "fingerprints_path": str(output_path),
            "raw_fingerprints_path": str(source_path),
            "feature_columns": feature_columns,
            "row_count": int(len(frame)),
            "feature_count": int(len(feature_columns)),
            "ffn_block_index": int(ffn_block_index),
            "stdout": completed.stdout.strip(),
            "stderr": completed.stderr.strip(),
        }

    def train_model(
        self,
        request: ChempropRunRequest,
        *,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        train_csv = request.train_csv
        output_dir = request.output_dir
        task = PredictionTaskSpec(**request.task_payload())
        input_path = Path(train_csv).expanduser()
        if not input_path.exists():
            raise InvalidPredictionInputError(f"Training CSV does not exist: {train_csv}")

        output_path = Path(output_dir).expanduser()
        output_path.mkdir(parents=True, exist_ok=True)
        started_at = datetime.now().astimezone()

        normalized_task_type = normalize_task_type(task.task_type)
        chemprop_task_type = (
            "multiclass"
            if normalized_task_type == "multiclass_classification"
            else normalized_task_type
        )

        args = [
            "chemprop",
            "train",
            "--data-path",
            str(input_path),
            "--task-type",
            chemprop_task_type,
            "--output-dir",
            str(output_path),
        ]

        if task.smiles_columns:
            args.extend(["--smiles-columns", *task.smiles_columns])

        if task.target_columns:
            args.extend(["--target-columns", *task.target_columns])

        if task.reaction_columns:
            args.extend(["--reaction-columns", *task.reaction_columns])

        foundation = self._foundation_args(request, args)
        train_fields = {
            "depth",
            "message_hidden_dim",
            "ffn_hidden_dim",
            "ffn_num_layers",
            "dropout",
            "epochs",
            "batch_size",
            "num_replicates",
            "ensemble_size",
            "num_workers",
            "metric",
            "multiclass_num_classes",
            "accelerator",
            "devices",
            "init_lr",
            "max_lr",
            "final_lr",
            "warmup_epochs",
            "patience",
            "tracking_metric",
            "splits_file",
            "split_type",
            "split",
            "split_sizes",
            "data_seed",
        }
        sanitized_resolved_parameters = {
            key: value for key, value in request.parameter_payload().items() if key in train_fields
        }
        if sanitized_resolved_parameters.get("splits_file"):
            for conflicting in ("split_type", "split", "split_sizes", "data_seed"):
                sanitized_resolved_parameters.pop(conflicting, None)

        for key, value in sanitized_resolved_parameters.items():
            flag = f"--{key.replace('_', '-')}"
            if isinstance(value, bool):
                if value:
                    args.append(flag)
            elif isinstance(value, (list, tuple)):
                args.extend([flag, *[str(item) for item in value]])
            elif value is not None:
                args.extend([flag, str(value)])

        completed = self._run_cli(
            args,
            progress_label=output_path.name,
            output_dir=output_path,
            total_epochs=(
                int(sanitized_resolved_parameters.get("epochs"))
                if sanitized_resolved_parameters.get("epochs") is not None
                else None
            ),
            total_replicates=(
                int(sanitized_resolved_parameters.get("num_replicates"))
                if sanitized_resolved_parameters.get("num_replicates") is not None
                else None
            ),
            total_models=(
                int(sanitized_resolved_parameters.get("ensemble_size"))
                if sanitized_resolved_parameters.get("ensemble_size") is not None
                else None
            ),
            progress_callback=progress_callback,
        )
        completed_at = datetime.now().astimezone()
        return {
            "backend": self.backend_name,
            **foundation,
            "command": args,
            "output_dir": str(output_path),
            "stdout": completed.stdout.strip(),
            "stderr": completed.stderr.strip(),
            "started_at": started_at.isoformat(),
            "completed_at": completed_at.isoformat(),
            "duration_seconds": round((completed_at - started_at).total_seconds(), 3),
        }

    def hpopt_model(
        self,
        request: ChempropRunRequest,
        *,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """Run Chemprop's native Ray Tune/HyperOpt entry point.

        The caller is responsible for materialising a development CSV whose
        split file has no test rows.  This boundary is intentional: the HPO
        command must never receive Qsaria's held-out test molecules.
        """
        train_csv = request.train_csv
        output_dir = request.output_dir
        task = PredictionTaskSpec(**request.task_payload())
        input_path = Path(train_csv).expanduser()
        if not input_path.exists():
            raise InvalidPredictionInputError(f"Training CSV does not exist: {train_csv}")

        output_path = Path(output_dir).expanduser()
        output_path.mkdir(parents=True, exist_ok=True)
        started_at = datetime.now().astimezone()
        custom_tuning_space = request.custom_tuning_space
        normalized_task_type = normalize_task_type(task.task_type)
        chemprop_task_type = (
            "multiclass"
            if normalized_task_type == "multiclass_classification"
            else normalized_task_type
        )
        args = [
            "chemprop",
            "hpopt",
            "--data-path",
            str(input_path),
            "--task-type",
            chemprop_task_type,
            "--hpopt-save-dir",
            str(output_path),
            # Chemprop HPO also invokes its training split builder, which writes
            # `splits.json` under `output_dir`. Supply the already-created,
            # absolute HPO directory so this remains valid when the subprocess
            # runs from the isolated temporary working directory.
            "--output-dir",
            str(output_path),
        ]
        if task.smiles_columns:
            args.extend(["--smiles-columns", *task.smiles_columns])
        if task.target_columns:
            args.extend(["--target-columns", *task.target_columns])
        if task.reaction_columns:
            args.extend(["--reaction-columns", *task.reaction_columns])

        hpopt_fields = {
            "depth",
            "message_hidden_dim",
            "ffn_hidden_dim",
            "ffn_num_layers",
            "dropout",
            "epochs",
            "batch_size",
            "num_workers",
            "metric",
            "accelerator",
            "devices",
            "init_lr",
            "max_lr",
            "final_lr",
            "warmup_epochs",
            "patience",
            "splits_file",
            "raytune_num_samples",
            "raytune_num_workers",
            "raytune_max_concurrent_trials",
            "raytune_search_algorithm",
            "raytune_trial_scheduler",
            "raytune_use_gpu",
            "raytune_num_gpus",
            "tracking_metric",
            "search_parameter_keywords",
            "hyperopt_random_state_seed",
        }
        sanitized_resolved_parameters = {
            key: value for key, value in request.parameter_payload().items() if key in hpopt_fields
        }
        # HPO must always use the native fixed split, HyperOpt search and FIFO
        # scheduler.  Silently overriding those switches would be misleading.
        required = {
            "raytune_search_algorithm": "hyperopt",
            "raytune_trial_scheduler": "FIFO",
            "tracking_metric": "val_loss",
        }
        for name, expected in required.items():
            supplied = sanitized_resolved_parameters.get(name)
            if supplied is not None and str(supplied).lower() != str(expected).lower():
                raise InvalidPredictionInputError(
                    f"Chemprop HPO V1 requires `{name}={expected}`, got `{supplied}`."
                )
            sanitized_resolved_parameters[name] = expected
        sanitized_resolved_parameters.setdefault("raytune_num_samples", 50)
        if request.foundation_model:
            keywords = sanitized_resolved_parameters.setdefault(
                "search_parameter_keywords", list(CHEMELEON_HEAD_PARAMETERS)
            )
            if not set(keywords).issubset(CHEMELEON_HEAD_PARAMETERS):
                raise ValueError("CheMeleon HPO supports ffn_hidden_dim and ffn_num_layers.")
            if custom_tuning_space is not None:
                requested_space = custom_tuning_space.model_dump(
                    exclude={"backend"}, exclude_none=True
                )
                if not set(requested_space).issubset(keywords):
                    raise ValueError(
                        "CheMeleon search-space fields must be selected head parameters."
                    )
        else:
            sanitized_resolved_parameters.setdefault("search_parameter_keywords", ["basic"])
        foundation = self._foundation_args(request, args)
        # Keep both directories short enough for Ray's 107-character AF_UNIX
        # socket limit and clean them up after HPO. They must be distinct: Ray
        # packages the process cwd for its workers, while it writes sessions and
        # runtime resources under `raytune_temp_dir`. Sharing them makes Ray
        # package its own live session recursively.
        with tempfile.TemporaryDirectory(prefix="r-") as ray_temp_root:
            ray_temp_root_path = Path(ray_temp_root)
            ray_runtime_dir = ray_temp_root_path / "ray"
            ray_working_dir = ray_temp_root_path / "work"
            ray_runtime_dir.mkdir()
            ray_working_dir.mkdir()
            sanitized_resolved_parameters["raytune_temp_dir"] = str(ray_runtime_dir)
            for key, value in sanitized_resolved_parameters.items():
                flag = f"--{key.replace('_', '-')}"
                if isinstance(value, bool):
                    if value:
                        args.append(flag)
                elif isinstance(value, (list, tuple)):
                    args.extend([flag, *[str(item) for item in value]])
                elif value is not None:
                    args.extend([flag, str(value)])

            command = args
            resolve_chemprop_cli = True
            if custom_tuning_space is not None:
                job_path = ray_temp_root_path / "chemprop_hpopt_job.json"
                job = ChempropHpoptWorkerJob(
                    argv=args[1:],
                    search_space=custom_tuning_space,
                )
                job_path.write_text(job.model_dump_json(indent=2) + "\n", encoding="utf-8")
                command = [
                    sys.executable,
                    "-m",
                    "cs_copilot.tools.prediction.chemprop_hpopt_worker",
                    str(job_path),
                ]
                resolve_chemprop_cli = False

            completed = self._run_cli(
                command,
                resolve_chemprop_cli=resolve_chemprop_cli,
                progress_label=f"{output_path.name}_hpopt",
                output_dir=output_path,
                total_epochs=(
                    int(sanitized_resolved_parameters.get("epochs"))
                    if sanitized_resolved_parameters.get("epochs") is not None
                    else None
                ),
                total_trials=int(sanitized_resolved_parameters["raytune_num_samples"]),
                # Chemprop calls ray.init() without an address. Ray otherwise reconnects
                # to its latest local cluster, whose prior runtime environment may package
                # the complete application directory. Start a dedicated local instance.
                #
                # Ray Tune derives its worker working directory from the process cwd.
                # Run the child from the empty sibling directory, never from the Ray runtime
                # directory, to avoid recursive packaging. All Chemprop inputs and outputs
                # above are absolute paths, so this does not change data resolution or the
                # persisted final artifacts.
                env_overrides={"RAY_ADDRESS": "local"},
                cwd=ray_working_dir,
                progress_callback=progress_callback,
            )
        completed_at = datetime.now().astimezone()
        # Chemprop 2.2.x writes the winning search configuration at this exact
        # location.  Expose the path while the caller still owns the transient
        # HPO directory instead of making it infer Ray's internal layout.
        # The file itself remains temporary and is never persisted as a model
        # artifact by this backend.
        best_config_path = output_path / "best_config.toml"
        return {
            "backend": self.backend_name,
            **foundation,
            "command": args,
            "output_dir": str(output_path),
            "best_config_path": str(best_config_path) if best_config_path.is_file() else None,
            "stdout": completed.stdout.strip(),
            "stderr": completed.stderr.strip(),
            "started_at": started_at.isoformat(),
            "completed_at": completed_at.isoformat(),
            "duration_seconds": round((completed_at - started_at).total_seconds(), 3),
        }
