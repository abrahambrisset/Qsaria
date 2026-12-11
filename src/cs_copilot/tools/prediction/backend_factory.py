#!/usr/bin/env python
# coding: utf-8
"""Backend construction helpers for QSAR prediction workflows."""

from __future__ import annotations

from typing import Any, Dict, Optional


def build_default_component_backends(
    *,
    chemprop_backend: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build predictors that can serve as members of a catalog ensemble."""
    from .chemprop_backend import ChempropBackend
    from .lightgbm_backend import LightGBMBackend
    from .sklearn_backend import SklearnBackend
    from .tabicl_backend import TabICLBackend

    components = (
        chemprop_backend or ChempropBackend(),
        TabICLBackend(),
        LightGBMBackend(),
        SklearnBackend(),
    )
    return {backend.backend_name: backend for backend in components}


def build_default_prediction_backends(
    *,
    chemprop_backend: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build the standard backend set without making any toolkit the hub."""
    from .ensemble_backend import EnsembleBackend

    component_backends = build_default_component_backends(chemprop_backend=chemprop_backend)
    ensemble_backend = EnsembleBackend(backends=component_backends)
    return {
        **component_backends,
        ensemble_backend.backend_name: ensemble_backend,
    }
