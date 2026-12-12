"""Resolve explicitly selected practices into a reproducible pre-training protocol."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Any, Literal, Self

from filelock import FileLock
from pydantic import (
    AfterValidator,
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_serializer,
    field_validator,
    model_validator,
)

from .catalog import _atomic_write_catalog
from .qsar_contracts import (
    SEED_MAX,
    SEED_MIN,
    CrossValidation,
    FullTrainValidation,
    HoldoutValidation,
    NestedCVValidation,
    RepeatedHoldoutValidation,
    StandardQsarValidation,
    TaskType,
)
from .qsar_contracts import ProtocolMetric as Metric
from .validation_budget import estimate_validation_budget, render_validation_budget

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Direction = Literal["minimize", "maximize"]
Audience = Literal["guided", "expert"]
Tolerance = Annotated[float, Field(ge=0, strict=True, allow_inf_nan=False)]
Revision = Annotated[int, Field(ge=1, strict=True)]


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True)


class _ProtocolHoldout(HoldoutValidation):
    """Use the training contract's split checks and keep frozen snapshots immutable."""

    split_sizes: tuple[float, ...] = (0.8, 0.1, 0.1)

    @field_validator("split_sizes", mode="before")
    @classmethod
    def _freeze_sizes(cls, value):
        return tuple(value) if isinstance(value, list) else value

    @field_validator("split_sizes")
    @classmethod
    def _valid_split_sizes(cls, values):
        return tuple(HoldoutValidation._valid_split_sizes(list(values)))


class _ProtocolRepeatedHoldout(_ProtocolHoldout, RepeatedHoldoutValidation):
    kind: Literal["repeated_holdout"] = "repeated_holdout"


def _check_replay_seed(validation):
    if validation.seed is not None and not SEED_MIN <= validation.seed <= SEED_MAX:
        raise ValueError(f"A replayable validation seed must be between {SEED_MIN} and {SEED_MAX}")
    return validation


Validation = Annotated[
    StandardQsarValidation
    | _ProtocolHoldout
    | _ProtocolRepeatedHoldout
    | CrossValidation
    | NestedCVValidation
    | FullTrainValidation,
    Field(discriminator="kind"),
    AfterValidator(_check_replay_seed),
]


class PaperEvidence(_Contract):
    """A user-accepted scientific suggestion. Its citation is retained for offline replay."""

    source: Text
    rationale: Text
    limitations: Text = Field(validation_alias=AliasChoices("limitations", "limitation"))
    id: Text | None = None
    url: Text | None = None
    title: Text | None = None
    year: int | None = None
    authors: Text | None = None
    doi: Text | None = None
    pmid: Text | None = None
    pmcid: Text | None = None
    access: Text | None = None
    abstract_excerpt: Text | None = None


class PracticeScope(_Contract):
    endpoint: Text | None = None
    task_type: TaskType | None = None
    unit: Text | None = None
    deployment: Text | None = None

    def matches(self, explicit: Mapping[str, Any]) -> bool:
        for field, expected in self.model_dump(exclude_none=True).items():
            actual = explicit.get(field)
            # Units are case sensitive (e.g. mM versus MM).
            if not isinstance(actual, str):
                return False
            actual = actual.strip()
            if field != "unit":
                actual, expected = actual.casefold(), expected.casefold()
            if actual != expected:
                return False
        return True


class PracticeSettings(_Contract):
    audience: Audience | None = None
    metric: Metric | None = None
    direction: Direction | None = None
    validation: Validation | None = None
    tolerance: Tolerance | None = None


def _check_objective(task: TaskType | None, metric: Metric, direction: Direction | None) -> None:
    regression_metric = metric in {"rmse", "mae", "r2"}
    if task is not None and (task == "regression") != regression_metric:
        raise ValueError(f"Metric {metric!r} is incompatible with task {task!r}")
    if direction is not None and direction != _direction(metric):
        raise ValueError(f"Metric {metric!r} requires direction {_direction(metric)!r}")


def _direction(metric: Metric) -> Direction:
    return "minimize" if metric in {"rmse", "mae"} else "maximize"


class PracticeRule(_Contract):
    rule_id: Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")]
    revision: Revision = 1
    level: Literal["personal", "project"] = "personal"
    author: Text | None = None
    scope: PracticeScope
    settings: PracticeSettings
    rationale: Text
    required: bool = False
    evidence: tuple[PaperEvidence, ...] = ()

    @property
    def reference(self) -> str:
        return f"{self.level}:{self.rule_id}@{self.revision}"

    @model_validator(mode="after")
    def _usable_rule(self) -> Self:
        if not self.scope.model_dump(exclude_none=True):
            raise ValueError("Provide an endpoint, task_type, unit or deployment scope")
        if not self.settings.model_dump(exclude_none=True):
            raise ValueError("A practice must supply at least one setting")
        if self.required and self.level != "project":
            raise ValueError("Only project rules can be required")
        if self.settings.direction and not self.settings.metric:
            raise ValueError("A practice setting direction must also specify metric")
        if self.settings.metric:
            _check_objective(self.scope.task_type, self.settings.metric, self.settings.direction)
        if self.settings.tolerance is not None and self.scope.task_type in (
            "classification",
            "multiclass_classification",
        ):
            raise ValueError("An absolute error tolerance requires regression")
        return self


class ModelingProtocol(_Contract):
    question: Text
    endpoint: Text
    unit: Text
    task_type: TaskType
    deployment: Text
    audience: Audience = "guided"
    metric: Metric
    direction: Direction
    validation: Validation = Field(default_factory=StandardQsarValidation)
    tolerance: Tolerance | None = None
    evidence: tuple[PaperEvidence, ...] = ()

    @model_validator(mode="after")
    def _check_task(self) -> Self:
        _check_objective(self.task_type, self.metric, self.direction)
        if self.tolerance is not None and self.task_type != "regression":
            raise ValueError("An absolute error tolerance requires regression")
        return self


def _digest(payload: dict) -> str:
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class ProtocolSnapshot(_Contract):
    schema_version: Literal["1.0"] = "1.0"
    revision: Revision = 1
    parent_snapshot_id: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")] | None = None
    snapshot_id: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    protocol: ModelingProtocol
    provenance: Mapping[str, str]
    applied_rules: tuple[PracticeRule, ...] = ()
    overridden_rules: tuple[PracticeRule, ...] = Field(
        default=(), exclude_if=lambda rules: not rules
    )

    @field_validator("provenance")
    @classmethod
    def _freeze_provenance(cls, value):
        return MappingProxyType(dict(value))

    @field_serializer("provenance")
    def _serialize_provenance(self, value):
        return dict(value)

    @model_validator(mode="after")
    def _verify(self) -> Self:
        payload = self.model_dump(mode="json", exclude={"snapshot_id"})
        if self.snapshot_id != _digest(payload):
            raise ValueError("Protocol snapshot digest does not match its saved content")
        if (self.revision == 1) != (self.parent_snapshot_id is None):
            raise ValueError("Revised protocols must identify their parent snapshot")
        return self


def resolve_protocol(
    explicit: Mapping[str, Any],
    rules: Iterable[PracticeRule | Mapping[str, Any]] = (),
    *,
    previous: ProtocolSnapshot | None = None,
) -> ProtocolSnapshot:
    """Resolve a complete request. Only the supplied rules participate, with exact scope matches."""
    selections = dict(explicit)
    provenance = dict.fromkeys(selections, "current request")
    matched = sorted(
        (
            r
            for r in (PracticeRule.model_validate(raw) for raw in rules)
            if r.scope.matches(selections)
        ),
        key=lambda r: (r.level, r.rule_id),
    )
    if len({(r.level, r.rule_id) for r in matched}) != len(matched):
        raise ValueError("Select each matching practice at most once")
    applied_refs = {r.reference for r in matched if r.required}
    # A validated metric determines its direction. A rule's direction must not
    # leak into an explicit metric override (e.g. MAE -> R²).
    for field in ("audience", "metric", "validation", "tolerance"):
        choices = [
            (r, getattr(r.settings, field))
            for r in matched
            if getattr(r.settings, field) is not None
        ]
        if not choices:
            continue
        if field in selections:
            requested = PracticeSettings.model_validate({field: selections[field]})
            if any(r.required and value != getattr(requested, field) for r, value in choices):
                raise ValueError(f"Explicit {field} conflicts with a required project practice")
            continue
        if any(value != choices[0][1] for _, value in choices[1:]):
            raise ValueError(
                f"Selected practices disagree on {field}; supply an explicit compatible setting"
            )
        selections[field] = choices[0][1]
        provenance[field] = ", ".join(r.reference for r, _ in choices)
        applied_refs.update(r.reference for r, _ in choices)
    if "metric" not in selections:
        selections["metric"] = (
            "rmse" if selections.get("task_type") == "regression" else "balanced_accuracy"
        )
        provenance["metric"] = "task default"
    if "direction" not in selections:
        selections["direction"] = _direction(selections["metric"])
        provenance["direction"] = "metric convention"
    applied = [r for r in matched if r.reference in applied_refs]
    overridden = [r for r in matched if r.reference not in applied_refs]
    if "evidence" not in selections:
        selections["evidence"] = tuple(p for rule in applied for p in rule.evidence)
        evidence_rules = [r.reference for r in applied if r.evidence]
        provenance["evidence"] = ", ".join(evidence_rules) or "default"
    protocol = ModelingProtocol.model_validate(selections)
    for field in ModelingProtocol.model_fields:
        provenance.setdefault(field, "default")
    if protocol.validation.seed is None:
        seeded = protocol.validation.model_copy(update={"seed": 42})
        protocol = protocol.model_copy(update={"validation": seeded})
        provenance["validation.seed"] = "protocol default"
    else:
        provenance["validation.seed"] = provenance["validation"]
    payload = {
        "schema_version": "1.0",
        "revision": previous.revision + 1 if previous else 1,
        "parent_snapshot_id": previous.snapshot_id if previous else None,
        "protocol": protocol.model_dump(mode="json"),
        "provenance": provenance,
        "applied_rules": [r.model_dump(mode="json") for r in applied],
    }
    if overridden:
        payload["overridden_rules"] = [r.model_dump(mode="json") for r in overridden]
    return ProtocolSnapshot.model_validate({**payload, "snapshot_id": _digest(payload)})


def replay_protocol(snapshot: Mapping[str, Any] | str | ProtocolSnapshot) -> ProtocolSnapshot:
    """Verify the frozen plan without consulting saved rules, papers, or current defaults."""
    if isinstance(snapshot, ProtocolSnapshot):
        snapshot = snapshot.model_dump(mode="json")
    if isinstance(snapshot, str):
        return ProtocolSnapshot.model_validate_json(snapshot)
    return ProtocolSnapshot.model_validate(snapshot)


def revise_protocol(snapshot: ProtocolSnapshot, changes: Mapping[str, Any]) -> ProtocolSnapshot:
    """Revise the original choices against the snapshotted rules, preserving the old snapshot."""
    previous = replay_protocol(snapshot)
    inputs = previous.protocol.model_dump(mode="json")
    explicit = {k: v for k, v in inputs.items() if previous.provenance[k] == "current request"}
    if (
        previous.provenance.get("validation.seed") == "protocol default"
        and "validation" in explicit
    ):
        explicit["validation"].pop("seed")
    return resolve_protocol(
        {**explicit, **changes},
        (*previous.applied_rules, *previous.overridden_rules),
        previous=previous,
    )


def render_protocol(snapshot: ProtocolSnapshot, *, budget: Mapping[str, Any] | None = None) -> str:
    """Render the frozen choices and evidence at the user's selected explanation depth."""
    p = snapshot.protocol
    lines = [
        p.question,
        f"Endpoint {p.endpoint} ({p.unit}) for {p.task_type}.",
        f"Deployment population: {p.deployment}.",
        f"Primary metric: {p.metric} ({p.direction}).",
    ]
    split = p.validation
    if isinstance(split, _ProtocolHoldout):
        partitions = (
            ("train", "validation", "test") if len(split.split_sizes) == 3 else ("train", "test")
        )
        sizes = ", ".join(
            f"{size:.0%} {label}" for size, label in zip(split.split_sizes, partitions, strict=True)
        )
        lines.append(
            f"Validation uses a {split.split_family} holdout ({sizes}), seed {split.seed}."
        )
        if isinstance(split, _ProtocolRepeatedHoldout):
            lines.append(f"Repeat the holdout {split.n_repeats} times.")
    elif isinstance(split, NestedCVValidation):
        lines.append(
            f"Nested {split.split_family} cross-validation uses {split.n_outer_folds} outer folds "
            f"and {split.n_inner_folds} inner folds, seed {split.seed}. "
            "Inner folds select settings within each outer training partition. "
            "The held-out outer fold assesses the selected model."
        )
    elif isinstance(split, CrossValidation):
        lines.append(
            f"Random {split.n_folds}-fold cross-validation runs {split.n_repeats} time(s), "
            f"seed {split.seed}. The fold held back in each run is for validation."
        )
        if split.outer_test_size is not None:
            lines.append(
                f"Reserve one fixed {split.outer_test_size:.1%} test set before cross-validation."
            )
        if split.final_refit:
            lines.append("The plan requests a final refit on development rows.")
    elif isinstance(split, FullTrainValidation):
        lines.append(
            f"Fit on all rows, seed {split.seed}. Evaluation requires separate labeled data."
        )
    else:
        lines.append(f"Validation uses standard_qsar, seed {split.seed}.")
    if p.tolerance is not None:
        lines.append(f"Absolute-error tolerance: ±{p.tolerance:g} {p.unit}.")
    if p.audience == "guided":
        descriptions = {
            "mae": "Mean absolute error gives the average size of the prediction error in the endpoint's units.",
            "rmse": "Root mean squared error gives larger errors more weight and is expressed in the endpoint's units.",
            "r2": "R² compares squared prediction errors with a baseline that predicts the observed mean.",
            "balanced_accuracy": "Balanced accuracy gives every class equal weight when averaging the fraction correctly identified.",
            "f1_macro": "Macro F1 balances precision and recall within each class, then gives every class equal weight.",
        }
        verb = "Lower" if p.direction == "minimize" else "Higher"
        lines.append(f"{descriptions[p.metric]} {verb} validation {p.metric} is better.")
        if getattr(split, "split_family", None) == "scaffold":
            lines.append("The scaffold split keeps molecules with the same core together.")
    else:
        lines.append(f"Protocol revision {snapshot.revision}, SHA-256 {snapshot.snapshot_id}.")
    for paper in p.evidence:
        citation = paper.url or paper.doi or paper.id or paper.source
        lines.append(
            f"Evidence from {paper.title or paper.source} ({citation}). {paper.rationale} Limitation: {paper.limitations}"
        )
    for field, source in snapshot.provenance.items():
        if source.startswith(("personal:", "project:")):
            lines.append(f"{field} supplied by {source}.")
    for rule in snapshot.overridden_rules:
        lines.append(f"Explicit choices override {rule.reference}.")
    lines.append(render_validation_budget(budget or estimate_validation_budget(p.validation)))
    return "\n".join(lines)


class _StoreData(_Contract):
    schema_version: Literal["1.0"] = "1.0"
    rules: tuple[PracticeRule, ...] = ()


class PracticeStore:
    """A caller-selected JSON file. Reading a store does not apply any of its practices."""

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser().resolve()

    def list(self) -> list[PracticeRule]:
        if not self.path.exists():
            return []
        return list(_StoreData.model_validate_json(self.path.read_text(encoding="utf-8")).rules)

    def inspect(self, rule_id: str) -> PracticeRule:
        for rule in self.list():
            if rule.rule_id == rule_id:
                return rule
        raise ValueError(f"Unknown practice {rule_id!r}")

    def _lock(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        return FileLock(str(self.path) + ".lock")

    def _write(self, rules):
        _atomic_write_catalog(self.path, _StoreData(rules=rules).model_dump(mode="json"))

    def save(self, payload: PracticeRule | Mapping[str, Any]) -> PracticeRule:
        rule = PracticeRule.model_validate(payload)
        if rule.revision != 1:
            raise ValueError("A new saved practice starts at revision 1")
        with self._lock():
            rules = self.list()
            if any(existing.rule_id == rule.rule_id for existing in rules):
                raise ValueError(f"Practice {rule.rule_id!r} already exists")
            self._write([*rules, rule])
        return rule

    def edit(
        self, rule_id: str, changes: Mapping[str, Any], *, expected_revision: int
    ) -> PracticeRule:
        with self._lock():
            current = self._for_update(rule_id, expected_revision)
            data = current.model_dump(mode="json")
            for key, value in changes.items():
                if key in {"settings", "scope"} and isinstance(value, Mapping):
                    data[key] = {**data[key], **value}
                else:
                    data[key] = value
            if data["rule_id"] != rule_id or data["revision"] != expected_revision:
                raise ValueError("A practice edit must retain its identity and current revision")
            updated = PracticeRule.model_validate({**data, "revision": expected_revision + 1})
            self._write([updated if r.rule_id == rule_id else r for r in self.list()])
        return updated

    def forget(self, rule_id: str, *, expected_revision: int) -> None:
        with self._lock():
            self._for_update(rule_id, expected_revision)
            self._write([r for r in self.list() if r.rule_id != rule_id])

    def _for_update(self, rule_id: str, expected_revision: int) -> PracticeRule:
        current = self.inspect(rule_id)
        if current.revision != expected_revision:
            raise ValueError(f"Practice {rule_id!r} is now at revision {current.revision}")
        return current
