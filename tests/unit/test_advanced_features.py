"""Ordered molecular features and local, verified CheMeleon checkpoint handling."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

from cs_copilot.tools.prediction import advanced_features as features


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.delenv("QSARIA_OFFLINE", raising=False)
    monkeypatch.setattr(
        features, "urlopen", lambda *a, **kw: pytest.fail("unexpected network call")
    )
    return tmp_path / ".chemprop" / "chemeleon_mp.pt"


def test_recipe_covers_schema_versions_and_encoder_without_download(checkpoint, monkeypatch):
    monkeypatch.setattr(features, "version", lambda name: "1.0")
    original = features.feature_recipe("chemeleon_frozen")
    assert original["feature_count"] == 2048
    assert original["settings"]["atom_featurizer"] == "V2"
    assert original["standardization"]["remove_stereochemistry"]
    assert original["weights_sha256"] == features.CHEMELEON_SHA256
    assert original == json.loads(json.dumps(features.feature_recipe("chemeleon_frozen")))
    monkeypatch.setattr(features, "version", lambda name: "2.0" if name == "chemprop" else "1.0")
    assert features.feature_recipe("chemeleon_frozen") != original
    ordered = features._chemeleon_columns()
    monkeypatch.setattr(features, "_chemeleon_columns", lambda: ordered[::-1])
    assert features.feature_recipe("chemeleon_frozen")["schema_sha256"] != original["schema_sha256"]
    assert not checkpoint.parent.exists()


def test_mordred_uses_the_same_numeric_schema_for_duplicates_and_singletons():
    frame = features.generate_features("mordred_2d", ["CCO", "C", "CCO"])
    singleton = features.generate_features("mordred_2d", ["CCO"])
    recipe = features.feature_recipe("mordred_2d")
    assert frame.columns.equals(singleton.columns)
    assert frame.columns.is_unique and frame.columns.str.startswith("mordred_").all()
    assert frame.shape == (3, recipe["feature_count"])
    assert frame.to_numpy().dtype == np.float64
    assert (
        recipe["schema_sha256"]
        == hashlib.sha256(json.dumps(list(frame), separators=(",", ":")).encode()).hexdigest()
    )
    np.testing.assert_allclose(frame.iloc[0], frame.iloc[2], equal_nan=True)
    np.testing.assert_allclose(frame.iloc[0], singleton.iloc[0], equal_nan=True)
    assert frame["mordred_nHeavyAtom"].tolist() == [3, 1, 3]
    assert frame.attrs["diagnostics"]["n_missing"] > 0
    assert frame.attrs["diagnostics"]["n_nan"] == int(frame.isna().sum().sum())


def test_mordred_missing_errors_and_infinities_are_recorded_separately(monkeypatch):
    from mordred import Result
    from mordred.error import Error, Missing

    class BadDescriptors:
        descriptors = ["missing", "error", "positive", "negative", "finite"]

        def __call__(self, mol):
            row = [Missing(ValueError(), []), Error(ValueError(), []), np.inf, -np.inf, 3.0]
            return Result(mol, row, self.descriptors)

    monkeypatch.setattr(features, "_mordred_calculator", BadDescriptors)
    frame = features.generate_features("mordred_2d", ["C"])
    np.testing.assert_allclose(frame.iloc[0], [np.nan] * 4 + [3.0], equal_nan=True)
    assert frame.attrs["diagnostics"] == {
        "n_missing": 1,
        "n_errors": 1,
        "n_infinite": 2,
        "n_nan": 4,
        "n_columns_all_missing": 4,
        "n_rows": 1,
        "n_features": 5,
    }


@pytest.mark.parametrize("name", ["mordred_2d", "chemeleon_frozen"])
def test_bad_smiles_fail_before_encoding(name, checkpoint):
    with pytest.raises(ValueError, match="source row 1"):
        features.generate_features(name, ["CC", "", "CO"])
    assert not checkpoint.exists()


def test_offline_and_invalid_cached_weights_never_download(checkpoint, monkeypatch):
    monkeypatch.setenv("QSARIA_OFFLINE", "1")
    with pytest.raises(FileNotFoundError, match="QSARIA_OFFLINE"):
        features.ensure_chemeleon_weights()
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"invalid")
    monkeypatch.delenv("QSARIA_OFFLINE")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        features.ensure_chemeleon_weights()
    assert checkpoint.read_bytes() == b"invalid"


def test_bad_download_followed_by_concurrent_retry_installs_one_verified_file(
    checkpoint, monkeypatch
):
    payload = b"verified model"
    monkeypatch.setattr(features, "CHEMELEON_SHA256", hashlib.sha256(payload).hexdigest())
    downloads = []

    def download(url, timeout):
        assert url == features.CHEMELEON_URL and timeout > 0
        assert not checkpoint.exists()
        downloads.append(url)
        return BytesIO(b"truncated" if len(downloads) == 1 else payload)

    monkeypatch.setattr(features, "urlopen", download)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        features.ensure_chemeleon_weights()
    assert not checkpoint.exists()
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(features.ensure_chemeleon_weights) for _ in range(3)]
        assert all(job.result() == checkpoint for job in jobs)
    assert len(downloads) == 2
    assert checkpoint.read_bytes() == payload


def test_frozen_encoder_uses_v2_mean_pooling_and_preserves_batch_order(checkpoint, monkeypatch):
    import torch
    from chemprop import featurizers, nn
    from chemprop.data import BatchMolGraph
    from rdkit import Chem

    # Exercise the real CPU inference path with a small, local message-passing checkpoint.
    dimensions = {"d_v": 72, "d_e": 14, "d_h": 8, "depth": 2, "dropout": 0.3}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        encoder = nn.BondMessagePassing(**dimensions).eval()
    checkpoint.parent.mkdir()
    torch.save({"hyper_parameters": dimensions, "state_dict": encoder.state_dict()}, checkpoint)
    monkeypatch.setattr(
        features, "CHEMELEON_SHA256", hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    )
    monkeypatch.setattr(features, "_BATCH_SIZE", 2)
    monkeypatch.setattr(features, "_EMBEDDING_SIZE", 8)
    monkeypatch.setenv("QSARIA_OFFLINE", "1")
    # Fine-tuning a graph model must not change a later fold or the frozen generator.
    first = features.load_chemeleon_encoder()
    assert first.training and all(
        p.requires_grad and p.device.type == "cpu" for p in first.parameters()
    )
    with torch.no_grad():
        next(first.parameters()).add_(1)
    second = features.load_chemeleon_encoder()
    for parameter, original in zip(second.parameters(), encoder.parameters(), strict=True):
        torch.testing.assert_close(parameter, original)

    inputs = ["CCO", "c1ccccc1", "CCO"]
    rng = torch.get_rng_state()
    frame = features.generate_features("chemeleon_frozen", inputs)
    assert torch.equal(torch.get_rng_state(), rng)
    assert list(frame) == [f"chemeleon_{i:04d}" for i in range(8)]
    featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer(
        atom_featurizer=featurizers.MultiHotAtomFeaturizer.v2()
    )
    with torch.inference_mode():
        for index, smiles in enumerate(inputs):
            graph = BatchMolGraph([featurizer(Chem.MolFromSmiles(smiles))])
            np.testing.assert_allclose(
                frame.iloc[index], encoder(graph).mean(dim=0).numpy(), atol=1e-6
            )
