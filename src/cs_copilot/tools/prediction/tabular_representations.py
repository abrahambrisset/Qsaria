#!/usr/bin/env python
# coding: utf-8
"""Canonical tabular representation registry for QSAR training."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    from .qsar_contracts import QsariaBenchmarkRequest


@dataclass(frozen=True)
class TabularRepresentationSpec:
    """Declarative description of a reusable tabular molecular representation."""

    name: str
    display_name: str
    use_morgan_binary: bool = False
    use_morgan_count: bool = False
    use_rdkit: bool = False
    descriptor_set: Optional[str] = None
    generator: Optional[str] = None
    automatic: bool = False
    description: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


TABULAR_REPRESENTATIONS: Dict[str, TabularRepresentationSpec] = {
    "rdkit_all": TabularRepresentationSpec(
        name="rdkit_all",
        display_name="RDKit all descriptors",
        use_rdkit=True,
        descriptor_set="all",
        automatic=True,
        description="Full RDKit descriptor table.",
    ),
    "morgan_only": TabularRepresentationSpec(
        name="morgan_only",
        display_name="Morgan binary fingerprint",
        use_morgan_binary=True,
        automatic=True,
        description="Binary ECFP/Morgan fingerprint bits.",
    ),
    "morgan_count_only": TabularRepresentationSpec(
        name="morgan_count_only",
        display_name="Morgan count fingerprint",
        use_morgan_count=True,
        automatic=True,
        description="Count-based ECFP/Morgan fingerprint bins.",
    ),
    "mordred_2d": TabularRepresentationSpec(
        name="mordred_2d",
        display_name="Mordred 2D descriptors",
        generator="mordred_2d",
        description="Mordred Community descriptors without conformer generation.",
    ),
    "chemeleon_frozen": TabularRepresentationSpec(
        name="chemeleon_frozen",
        display_name="CheMeleon frozen fingerprint",
        generator="chemeleon_frozen",
        description="Fixed graph embeddings from the pretrained CheMeleon encoder.",
    ),
    "morgan_binary_count_rdkit_all": TabularRepresentationSpec(
        name="morgan_binary_count_rdkit_all",
        display_name="Morgan binary + count + RDKit all",
        use_morgan_binary=True,
        use_morgan_count=True,
        use_rdkit=True,
        descriptor_set="all",
        automatic=False,
        description="Explicit advanced combined representation. Use only when requested.",
    ),
    "morgan_rdkit_all": TabularRepresentationSpec(
        name="morgan_rdkit_all",
        display_name="Morgan binary + RDKit all",
        use_morgan_binary=True,
        use_rdkit=True,
        descriptor_set="all",
        automatic=False,
        description="Historical high-validation combined representation retained for compatibility and explicit use.",
    ),
}

AUTOMATIC_TABULAR_REPRESENTATION_NAMES: Tuple[str, ...] = tuple(
    name for name, spec in TABULAR_REPRESENTATIONS.items() if spec.automatic
)
SUPPORTED_TABULAR_REPRESENTATION_NAMES: Tuple[str, ...] = tuple(TABULAR_REPRESENTATIONS)


def get_tabular_representation(name: str) -> TabularRepresentationSpec:
    """Return a registered tabular representation spec."""
    normalized = str(name or "").strip().lower()
    try:
        return TABULAR_REPRESENTATIONS[normalized]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported representation_name={name!r}. "
            f"Expected one of {sorted(TABULAR_REPRESENTATIONS)}."
        ) from exc


def default_tabular_representation_for_protocol(
    protocol: str, *, training_profile: Optional[str] = None
) -> str:
    """Return the single representation used when a protocol is not comparative."""
    normalized = str(protocol or "").strip().lower()
    if normalized == "standard_qsar":
        return "rdkit_all"
    # Keep the historical strong default for explicit single-model tabular training.
    if training_profile == "heavy_validation":
        return "morgan_rdkit_all"
    return "morgan_only"


def automatic_tabular_representations() -> List[TabularRepresentationSpec]:
    """Return representation specs used by modern comparative tabular campaigns."""
    return [get_tabular_representation(name) for name in AUTOMATIC_TABULAR_REPRESENTATION_NAMES]


def tabular_candidate_id(backend_name: str, representation_name: str) -> str:
    """Return the canonical candidate identifier for a backend/representation pair."""
    return f"{str(backend_name).strip().lower()}_{str(representation_name).strip().lower()}"


def tabular_candidates_for_backend(
    backend_name: str,
    *,
    representation_names: Optional[List[str]] = None,
    single_default_protocol: Optional[str] = None,
    training_profile: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Build candidate dictionaries for a tabular backend."""
    normalized_backend = str(backend_name).strip().lower()
    if representation_names:
        specs = [get_tabular_representation(name) for name in representation_names]
    elif single_default_protocol:
        specs = [
            get_tabular_representation(
                default_tabular_representation_for_protocol(
                    single_default_protocol,
                    training_profile=training_profile,
                )
            )
        ]
    else:
        specs = automatic_tabular_representations()

    return [
        {
            "candidate_id": tabular_candidate_id(normalized_backend, spec.name),
            "backend_name": normalized_backend,
            "representation_name": spec.name,
            "representation_display_name": spec.display_name,
            "representation_automatic": spec.automatic,
        }
        for spec in specs
    ]


def sklearn_benchmark_candidates(
    estimators: List[str],
    *,
    include_candidate_variants: bool,
    clip_estimators: Optional[List[str]] = None,
    representation_names: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Cross the requested estimators with the campaign's tabular representations."""
    representations = tabular_candidates_for_backend(
        "sklearn",
        representation_names=representation_names,
        single_default_protocol=None if include_candidate_variants else "standard_qsar",
    )
    return [
        {
            **row,
            "estimator": estimator,
            **({"clip_to_training_range": True} if estimator in (clip_estimators or []) else {}),
            "candidate_id": tabular_candidate_id(
                f"sklearn_{estimator}", row["representation_name"]
            ),
        }
        for estimator in estimators
        for row in representations
    ]


def sklearn_nested_ensembles(
    estimators: List[str],
    *,
    include_candidate_variants: bool,
    representation_names: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Keep the requested ensemble membership fixed across representations and folds."""
    if not estimators:
        return []
    representations = tabular_candidates_for_backend(
        "sklearn_ensemble",
        representation_names=representation_names,
        single_default_protocol=None if include_candidate_variants else "standard_qsar",
    )
    return [
        {
            **row,
            "backend_name": "ensemble",
            "member_ids": [
                tabular_candidate_id(f"sklearn_{estimator}", row["representation_name"])
                for estimator in estimators
            ],
        }
        for row in representations
    ]


def benchmark_plan(
    request: QsariaBenchmarkRequest,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    """Expand the same campaign for cost previews and execution, before runtime checks."""
    nested = request.validation.kind == "nested_cv"
    variants = request.include_candidate_variants
    names = request.representation_names
    candidates: list[dict[str, Any]] = []
    excluded: dict[str, str] = {}
    for backend in request.backends:
        if nested and len(request.target_columns) != 1:
            excluded[backend] = f"Nested {backend} evaluation requires exactly one target."
        elif nested and backend == "tabicl":
            excluded[backend] = "Nested cross-validation is unavailable for TabICL."
        elif nested and backend == "chemprop" and not request.chemprop_foundation_models:
            # Existing nested requests can list Chemprop implicitly. Require a deliberate
            # choice before spending a full nested search budget on neural fits.
            excluded[backend] = "Select chemprop_foundation_models to budget nested graph fits."
        elif backend == "chemprop":
            for variant in request.chemprop_foundation_models or ["scratch"]:
                candidate = {
                    "backend_name": "chemprop",
                    "candidate_id": (
                        "chemprop_default" if variant == "scratch" else "chemprop_chemeleon"
                    ),
                    "representation_name": "molecular_graph",
                }
                if variant != "scratch":
                    candidate["foundation_model"] = variant
                if request.chemprop_epochs is not None:
                    candidate["epochs"] = request.chemprop_epochs
                if not nested and (request.chemprop_foundation_models or request.chemprop_epochs):
                    candidate["fixed_configuration"] = True
                candidates.append(candidate)
        elif backend == "sklearn":
            candidates.extend(
                sklearn_benchmark_candidates(
                    request.sklearn_estimators,
                    include_candidate_variants=variants,
                    clip_estimators=request.sklearn_clip_estimators,
                    representation_names=names,
                )
            )
        else:
            selected = (
                (request.tabicl_candidate_variants or names) if backend == "tabicl" else names
            )
            candidates.extend(
                tabular_candidates_for_backend(
                    backend,
                    representation_names=selected,
                    single_default_protocol=None if variants else "standard_qsar",
                )
            )

    ensembles = sklearn_nested_ensembles(
        request.nested_ensemble_estimators,
        include_candidate_variants=variants,
        representation_names=names,
    )
    if request.nested_ensemble_members:
        member_ids = request.nested_ensemble_members
        missing = set(member_ids) - {row["candidate_id"] for row in candidates}
        if missing:
            raise ValueError(
                "nested_ensemble_members must name requested individual candidates. "
                f"Unknown candidate IDs: {sorted(missing)}."
            )
        ensembles.append(
            {
                "candidate_id": "mixed_ensemble",
                "backend_name": "ensemble",
                "representation_name": "mixed",
                "member_ids": member_ids,
                "weighting": request.nested_ensemble_weighting,
            }
        )
    for ensemble in ensembles:
        ensemble["aggregation_strategy"] = (
            "mean" if request.task_type == "regression" else "soft_vote"
        )
    return candidates, ensembles, excluded


def describe_tabular_representations() -> Dict[str, Dict[str, Any]]:
    """Return all registered representation specs as dictionaries."""
    return {name: spec.as_dict() for name, spec in TABULAR_REPRESENTATIONS.items()}
