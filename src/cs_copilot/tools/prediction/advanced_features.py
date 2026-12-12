"""Target-independent Mordred descriptors and frozen CheMeleon embeddings."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import pandas as pd
from filelock import FileLock

CHEMELEON_SHA256 = "c376624d3407204e780a0ed13a9ac097cc9bb1c13ef89cdbc633c1715c183651"
CHEMELEON_URL = "https://zenodo.org/records/15460715/files/chemeleon_mp.pt"
_EMBEDDING_SIZE = 2048
_BATCH_SIZE = 64


def _verify_weights(path: Path) -> Path:
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != CHEMELEON_SHA256:
        raise ValueError(
            f"CheMeleon SHA-256 mismatch for {path}. Expected {CHEMELEON_SHA256}, got {digest}."
        )
    return path


def ensure_chemeleon_weights() -> Path:
    """Verify the shared Chemprop checkpoint, installing it atomically on first use."""
    path = Path.home() / ".chemprop" / "chemeleon_mp.pt"
    if path.is_file():
        return _verify_weights(path)
    if os.environ.get("QSARIA_OFFLINE", "").strip().lower() in {"1", "true", "yes", "on"}:
        raise FileNotFoundError(
            f"QSARIA_OFFLINE is enabled. Place the CheMeleon weights from {CHEMELEON_URL} "
            f"at {path} with SHA-256 {CHEMELEON_SHA256}."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock", timeout=180):
        if path.is_file():
            return _verify_weights(path)
        with TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp) / path.name
            with urlopen(CHEMELEON_URL, timeout=60) as response, staged.open("wb") as output:
                shutil.copyfileobj(response, output)
            _verify_weights(staged)
            staged.replace(path)
    return path


def _mordred_calculator():
    try:
        from mordred import Calculator, descriptors
    except ImportError as exc:
        raise RuntimeError(
            "Mordred 2D requires mordredcommunity from the prediction extra."
        ) from exc
    return Calculator(descriptors, ignore_3D=True)


def _mordred_columns(calculator) -> list[str]:
    return [f"mordred_{descriptor}" for descriptor in calculator.descriptors]


def _chemeleon_columns() -> list[str]:
    return [f"chemeleon_{index:04d}" for index in range(_EMBEDDING_SIZE)]


def feature_schema_digest(columns) -> str:
    """Fingerprint the exact feature order used for training and inference."""
    return hashlib.sha256(json.dumps(list(columns), separators=(",", ":")).encode()).hexdigest()


def feature_recipe(name: str) -> dict:
    """Describe feature identity without fetching a checkpoint or running an encoder."""
    if name == "mordred_2d":
        columns = _mordred_columns(_mordred_calculator())
        packages = ("rdkit", "numpy", "networkx", "mordredcommunity")
        settings = {"ignore_3D": True, "missing": "nan", "dtype": "float64"}
    elif name == "chemeleon_frozen":
        columns = _chemeleon_columns()
        packages = ("rdkit", "chemprop", "torch")
        settings = {
            "atom_featurizer": "V2",
            "aggregation": "mean",
            "frozen": True,
            "dtype": "float32",
            "batch_size": _BATCH_SIZE,
        }
    else:
        raise ValueError(f"Unknown advanced representation {name!r}.")
    try:
        versions = {package: version(package) for package in packages}
    except PackageNotFoundError as exc:
        raise RuntimeError(f"{name} requires {exc.name} from the prediction extra.") from exc
    return {
        "name": name,
        "versions": versions,
        "settings": settings,
        "standardization": {
            "name": "cs_copilot.tools.chemistry.standardize.standardize_smiles",
            "version": 1,
            "remove_stereochemistry": True,
        },
        "feature_count": len(columns),
        "schema_sha256": feature_schema_digest(columns),
        **({"weights_sha256": CHEMELEON_SHA256} if name == "chemeleon_frozen" else {}),
    }


def _mordred_features(molecules: list) -> pd.DataFrame:
    calculator = _mordred_calculator()
    from mordred.error import Error, Missing

    columns = _mordred_columns(calculator)
    matrix = np.empty((len(molecules), len(columns)), dtype=np.float64)
    kinds = Counter()
    for index, molecule in enumerate(molecules):
        result = calculator(molecule)
        kinds.update(type(value) for value in result)
        matrix[index] = list(result.fill_missing(np.nan))

    # Preserve every descriptor in the schema. Each downstream fit decides how
    # to handle training columns that are partially or wholly unobserved.
    infinite = np.isinf(matrix)
    matrix[infinite] = np.nan
    missing = np.isnan(matrix)
    features = pd.DataFrame(matrix, columns=columns)
    features.attrs["diagnostics"] = {
        "n_missing": kinds[Missing],
        "n_errors": kinds[Error],
        "n_infinite": int(infinite.sum()),
        "n_nan": int(missing.sum()),
        "n_columns_all_missing": int(missing.all(axis=0).sum()),
    }
    return features


def load_chemeleon_encoder():
    """Load a fresh CPU encoder so fine-tuning in one fit cannot affect another."""
    try:
        import torch
        from chemprop import nn
    except ImportError as exc:
        raise RuntimeError(
            "CheMeleon requires Chemprop and PyTorch from the prediction extra."
        ) from exc

    weights = torch.load(ensure_chemeleon_weights(), map_location="cpu", weights_only=True)
    # Encoder construction initializes temporary weights. Preserve the caller's RNG.
    with torch.device("cpu"), torch.random.fork_rng(devices=[]):
        encoder = nn.BondMessagePassing(**weights["hyper_parameters"])
    encoder.load_state_dict(weights["state_dict"])
    return encoder


def _chemeleon_features(molecules: list) -> pd.DataFrame:
    columns = _chemeleon_columns()
    matrix = np.empty((len(molecules), len(columns)), dtype=np.float32)
    if not molecules:
        return pd.DataFrame(matrix, columns=columns)
    encoder = load_chemeleon_encoder().requires_grad_(False).eval()
    import torch
    from chemprop import featurizers, nn
    from chemprop.data import BatchMolGraph

    aggregate = nn.MeanAggregation().eval()
    featurize = featurizers.SimpleMoleculeMolGraphFeaturizer(
        atom_featurizer=featurizers.MultiHotAtomFeaturizer.v2()
    )
    with torch.device("cpu"), torch.inference_mode():
        for start in range(0, len(molecules), _BATCH_SIZE):
            batch = molecules[start : start + _BATCH_SIZE]
            graph = BatchMolGraph([featurize(molecule) for molecule in batch])
            values = aggregate(encoder(graph), graph.batch).cpu().numpy()
            if values.shape != (len(batch), len(columns)) or not np.isfinite(values).all():
                raise ValueError(
                    f"Invalid CheMeleon embeddings in the batch starting at row {start}."
                )
            matrix[start : start + len(batch)] = values
    return pd.DataFrame(matrix, columns=columns)


def generate_features(name: str, smiles: list[str]) -> pd.DataFrame:
    """Return only ordered numeric features, preserving duplicate rows and input order."""
    from rdkit import Chem

    if name not in {"mordred_2d", "chemeleon_frozen"}:
        raise ValueError(f"Unknown advanced representation {name!r}.")
    molecules = []
    for index, value in enumerate(smiles):
        molecule = Chem.MolFromSmiles(value) if isinstance(value, str) else None
        if molecule is None or not molecule.GetNumAtoms():
            raise ValueError(f"Invalid or empty SMILES at source row {index}.")
        molecules.append(molecule)

    frame = _mordred_features(molecules) if name == "mordred_2d" else _chemeleon_features(molecules)
    diagnostics = frame.attrs.setdefault("diagnostics", {})
    diagnostics.update(n_rows=len(frame), n_features=len(frame.columns))
    return frame
