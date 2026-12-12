"""Chemprop fits for the shared nested validation engine.

A fold is an independent training run with a fixed epoch count.  The fitting
function has no access to validation or test labels, including for early stopping.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .hyperparameter_tuning import OptunaTuningAdapter, TuningConfig, TuningObjective
from .training_orchestration import (
    classification_probability_columns,
    encode_classification_labels,
    resolve_class_labels,
)

_HEAD_SPACES = {
    "ffn_hidden_dim": {"type": "int", "low": 128, "high": 512, "step": 64},
    "ffn_num_layers": {"type": "int", "low": 1, "high": 3},
}


class GraphHeadTuningAdapter(OptunaTuningAdapter):
    """Nested selection uses Qsaria scores, independently of the native hpopt CLI."""

    def __init__(self) -> None:
        super().__init__("chemprop")
        self.supported_engine_names = ("optuna_tpe",)


def resolve_graph_tuning(
    raw: dict, explicit: dict, objective: dict
) -> tuple[dict, dict, TuningConfig | None]:
    fixed = {key: value for key, value in explicit.items() if key in _HEAD_SPACES}
    if not raw["enabled"]:
        return objective, fixed, None
    selected = raw.get("parameters", list(_HEAD_SPACES))
    if set(selected) - _HEAD_SPACES.keys():
        raise ValueError("Nested Chemprop tuning supports ffn_hidden_dim and ffn_num_layers.")
    parameters = tuple(key for key in selected if key not in fixed)
    custom = raw.get("search_space", {})
    if custom.keys() - set(parameters):
        raise ValueError("Graph search ranges must select unfixed feed-forward parameters.")
    spaces = {key: custom.get(key, _HEAD_SPACES[key]) for key in parameters}
    if any(space["low"] < 1 or space.get("log") for space in spaces.values()):
        raise ValueError("Nested Chemprop head dimensions require positive linear ranges.")
    config = TuningConfig(
        engine="optuna_tpe",
        n_trials=raw["n_trials"],
        parameters=parameters,
        search_space=spaces,
        objective=TuningObjective(**objective),
        seed=raw["seed"],
    )
    return objective, fixed, config


def _graph_encoder(params: dict):
    """Always construct an independent trainable encoder, including on outer refit."""
    from chemprop import nn

    if params.get("foundation_model") == "CheMeleon":
        from .advanced_features import load_chemeleon_encoder

        return load_chemeleon_encoder(), nn.MeanAggregation()
    return (
        nn.BondMessagePassing(
            d_h=params.get("message_hidden_dim", 300),
            depth=params.get("depth", 3),
            dropout=params.get("dropout", 0.0),
        ),
        nn.NormAggregation(),
    )


def _fit_graph(
    *,
    smiles: list[str],
    target: pd.Series,
    task_type: str,
    params: dict,
    seed: int,
) -> tuple[Any, list | None]:
    """Fit target normalization, a new neural readout and its encoder on training rows only."""
    from chemprop import data, models, nn
    from lightning.pytorch import Trainer

    labels = None
    if task_type != "regression":
        labels = resolve_class_labels(target)
        expected = params.get("multiclass_num_classes")
        if task_type == "classification" and len(labels) != 2:
            raise ValueError("Binary Chemprop training requires two classes in every fit.")
        if task_type == "multiclass_classification" and (
            len(labels) < 3 or (expected is not None and len(labels) != expected)
        ):
            raise ValueError("Each multiclass Chemprop fit requires all classes (at least three).")
        target, _ = encode_classification_labels(target, labels)
        if target.isna().any():
            raise ValueError("Missing class label in a Chemprop training fold.")

    dataset = data.MoleculeDataset(
        [
            data.MoleculeDatapoint.from_smi(smi, y=np.asarray([y], dtype=float))
            for smi, y in zip(smiles, target, strict=True)
        ]
    )
    encoder, aggregation = _graph_encoder(params)
    head = {
        "input_dim": encoder.output_dim,
        "hidden_dim": params.get("ffn_hidden_dim", 300),
        "n_layers": params.get("ffn_num_layers", 1),
        "dropout": params.get("dropout", 0.0),
    }
    if labels is None:
        unscale = nn.UnscaleTransform.from_standard_scaler(dataset.normalize_targets())
        predictor = nn.RegressionFFN(**head, output_transform=unscale)
    elif len(labels) == 2:
        predictor = nn.BinaryClassificationFFN(**head)
    else:
        predictor = nn.MulticlassClassificationFFN(**head, n_classes=len(labels))
    model = models.MPNN(
        encoder,
        aggregation,
        predictor,
        warmup_epochs=params["warmup_epochs"],
        init_lr=params["init_lr"],
        max_lr=params["max_lr"],
        final_lr=params["final_lr"],
    )
    loader = data.build_dataloader(
        dataset, batch_size=params["batch_size"], seed=seed, shuffle=True, drop_last=False
    )
    trainer = Trainer(
        accelerator=params.get("accelerator", "auto"),
        devices=1,
        max_epochs=params["epochs"],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        limit_val_batches=0,
        num_sanity_val_steps=0,
    )
    trainer.fit(model, train_dataloaders=loader)
    return model.eval(), labels


def graph_predictions(
    *,
    train_smiles: list[str],
    train_target: pd.Series,
    predict_smiles: list[str],
    task_type: str,
    params: dict,
    seed: int,
) -> tuple[pd.DataFrame, list | None]:
    """Predict the held-out molecules in source order without discarding singleton batches."""
    import torch
    from chemprop import data

    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model, labels = _fit_graph(
            smiles=train_smiles, target=train_target, task_type=task_type, params=params, seed=seed
        )
        query = data.MoleculeDataset(
            [data.MoleculeDatapoint.from_smi(smi) for smi in predict_smiles]
        )
        batches = data.build_dataloader(
            query, batch_size=params["batch_size"], shuffle=False, drop_last=False
        )
        with torch.inference_mode():
            values = torch.cat([model(batch.bmg).cpu() for batch in batches]).double().numpy()
    if len(values) != len(predict_smiles) or not np.isfinite(values).all():
        raise ValueError("Chemprop requires a finite prediction for every held-out row.")
    if labels is None:
        return pd.DataFrame({"y_pred": values[:, 0]}), None
    if len(labels) == 2:
        probabilities = np.column_stack((1 - values[:, 0], values[:, 0]))
    else:
        probabilities = values[:, 0, :]
        probabilities /= probabilities.sum(axis=1, keepdims=True)
    result = pd.DataFrame(probabilities, columns=classification_probability_columns(labels))
    result["y_pred"] = [labels[i] for i in probabilities.argmax(axis=1)]
    if len(labels) == 2:
        result["positive_probability"] = probabilities[:, 1]
    return result, labels
