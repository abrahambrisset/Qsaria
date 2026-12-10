from concurrent.futures import ThreadPoolExecutor

import pytest
from pydantic import ValidationError

from cs_copilot.tools.prediction.modeling_protocol import (
    PracticeStore,
    render_protocol,
    replay_protocol,
    resolve_protocol,
    revise_protocol,
)


@pytest.fixture
def explicit():
    return {
        "question": "What solubility should we expect for unfamiliar cores?",
        "endpoint": "solubility",
        "unit": "log10(mol/L)",
        "deployment": "new scaffolds",
        "task_type": "regression",
    }


@pytest.fixture
def rule():
    return {
        "rule_id": "solubility",
        "author": "Assay team",
        "scope": {"endpoint": "solubility", "deployment": "new scaffolds"},
        "rationale": "Evaluate error on scaffold families held out together.",
        "settings": {
            "metric": "mae",
            "tolerance": 0.5,
            "validation": {
                "kind": "holdout",
                "split_family": "scaffold",
                "split_sizes": [0.8, 0.2],
            },
        },
    }


def test_opt_in_scope_override_and_paper_replay(explicit, rule, tmp_path):
    store = PracticeStore(tmp_path / "project" / "practices.json")
    practice = store.save(rule)
    assert store.inspect("solubility") == practice
    assert not resolve_protocol(explicit).applied_rules
    unrelated = resolve_protocol({**explicit, "endpoint": "lipophilicity"}, store.list())
    assert unrelated.protocol.metric == "rmse" and not unrelated.applied_rules
    paper = {
        "source": "Europe PMC",
        "id": "MED:123",
        "title": "A descriptor baseline",
        "rationale": "Compare a low-cost baseline.",
        "limitation": "Overlapping source data.",
    }
    frozen = resolve_protocol({**explicit, "metric": "r2", "evidence": [paper]}, [practice])
    assert frozen.protocol.direction == "maximize"
    assert frozen.protocol.validation.split_family == "scaffold"
    assert frozen.provenance["metric"] == "current request"
    assert frozen.provenance["validation"] == "personal:solubility@1"
    assert frozen.protocol.evidence[0].limitations == paper["limitation"]
    saved = frozen.model_dump_json()
    detached = frozen.model_dump(mode="json")
    detached["protocol"]["validation"]["split_sizes"].reverse()
    with pytest.raises(ValueError, match="digest"):
        replay_protocol(detached)
    with pytest.raises(TypeError):
        frozen.provenance["metric"] = "changed"
    with pytest.raises(TypeError):
        frozen.protocol.validation.split_sizes[0] = 0.1
    store.edit("solubility", {"settings": {"metric": "rmse"}}, expected_revision=1)
    updated = store.list()[0]
    assert updated.revision == 2 and updated.settings.metric == "rmse"
    assert (
        updated.settings.tolerance == 0.5 and updated.settings.validation.split_family == "scaffold"
    )
    with pytest.raises(ValueError, match="revision 2"):
        store.forget("solubility", expected_revision=1)
    store.forget("solubility", expected_revision=2)
    assert store.list() == []
    assert replay_protocol(saved) == frozen
    assert "Overlapping source data" in render_protocol(frozen)
    revised = revise_protocol(frozen, {"audience": "expert"})
    assert revised.parent_snapshot_id == frozen.snapshot_id and revised.revision == 2
    assert revised.protocol.tolerance == frozen.protocol.tolerance
    assert revised.protocol.metric == frozen.protocol.metric
    assert revised.protocol.evidence == frozen.protocol.evidence
    assert revised.snapshot_id in render_protocol(revised)


def test_scoped_conflicts_and_required_settings(explicit, rule):
    project = {**rule, "level": "project", "required": True}
    personal = {**rule, "rule_id": "local", "settings": {"metric": "r2"}}
    with pytest.raises(ValueError, match="disagree on metric"):
        resolve_protocol(explicit, [project, personal])
    with pytest.raises(ValueError, match="required project"):
        resolve_protocol({**explicit, "metric": "r2"}, [project, personal])
    assert (
        resolve_protocol({**explicit, "metric": "mae"}, [project, personal]).protocol.metric
        == "mae"
    )
    mismatched_units = {**rule, "scope": {"unit": "mM"}}
    assert not resolve_protocol({**explicit, "unit": "MM"}, [mismatched_units]).applied_rules


def test_fully_overridden_rule_cannot_supply_evidence(explicit, rule):
    scoped = {
        **rule,
        "settings": {"metric": "mae"},
        "evidence": [
            {"source": "assay paper", "rationale": "measured MAE", "limitations": "one scaffold"}
        ],
    }
    snapshot = resolve_protocol({**explicit, "metric": "rmse"}, [scoped])
    assert not snapshot.applied_rules and not snapshot.protocol.evidence
    assert snapshot.provenance["metric"] == "current request"
    assert snapshot.provenance["evidence"] == "default"
    assert snapshot.overridden_rules[0].rule_id == scoped["rule_id"]
    assert "override personal:solubility@1" in render_protocol(snapshot)
    assert replay_protocol(snapshot.model_dump_json()) == snapshot
    revised = revise_protocol(snapshot, {"audience": "expert"})
    assert revised.overridden_rules == snapshot.overridden_rules
    assert not revised.protocol.evidence
    forced = {**scoped, "level": "project", "required": True}
    enforced = resolve_protocol({**explicit, "metric": "mae"}, [forced])
    assert enforced.applied_rules and not enforced.overridden_rules
    with pytest.raises(ValueError, match="required project"):
        revise_protocol(enforced, {"metric": "rmse"})


@pytest.mark.parametrize(
    "bad",
    [
        {"metric": "accuracy"},
        {"metric": "balanced_accuracy"},
        {"metric": "rmse", "direction": "maximize"},
        {"tolerance": -0.1},
        {"tolerance": float("nan")},
        {"task_type": "classification", "tolerance": 1},
        {"question": " "},
        {"validation": {"kind": "holdout", "split_sizes": [0.4, 0.2]}},
        {"evidence": [{"source": "paper", "rationale": "relevant"}]},
    ],
)
def test_invalid_scientific_requests_raise(explicit, bad):
    with pytest.raises(ValidationError):
        resolve_protocol({**explicit, **bad})


def test_tasks_and_revision_scope(explicit, rule):
    assert (
        resolve_protocol({**explicit, "task_type": "classification"}).protocol.metric
        == "balanced_accuracy"
    )
    reviewed = resolve_protocol(explicit, [rule])
    revised = revise_protocol(reviewed, {"endpoint": "melting temperature", "unit": "K"})
    assert revised.protocol.validation.kind == "standard_qsar"
    assert not revised.applied_rules
    assert reviewed.protocol.tolerance == 0.5


def test_concurrent_saves_and_same_revision_updates(tmp_path, rule):
    path = tmp_path / "settings.json"

    def save(i):
        return PracticeStore(path).save({**rule, "rule_id": f"practice-{i}"})

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(save, range(8)))
    assert len(PracticeStore(path).list()) == 8

    def edit(i):
        try:
            return PracticeStore(path).edit("practice-1", {"author": str(i)}, expected_revision=1)
        except ValueError:
            return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        edits = list(pool.map(edit, range(4)))
    assert sum(r is not None for r in edits) == 1
    assert PracticeStore(path).inspect("practice-1").revision == 2


@pytest.mark.parametrize(
    "validation",
    [
        None,
        {"kind": "standard_qsar", "seed": None},
        {"kind": "holdout", "split_family": "random"},
        {"kind": "holdout", "split_family": "cluster", "seed": 1},
    ],
)
def test_protocol_validation_seed_is_fixed_across_preview_replay_and_revision(explicit, validation):
    if validation:
        explicit["validation"] = validation
    explicit_seed = validation and validation.get("seed") is not None
    snapshot = resolve_protocol(explicit)
    repeated = resolve_protocol(explicit)
    replayed = replay_protocol(snapshot.model_dump_json())
    revised = revise_protocol(snapshot, {"audience": "expert"})
    assert repeated.snapshot_id == snapshot.snapshot_id == replayed.snapshot_id
    for plan in (snapshot, repeated, replayed, revised):
        assert plan.protocol.validation.seed == (validation["seed"] if explicit_seed else 42)
        assert plan.provenance["validation.seed"] == (
            "current request" if explicit_seed else "protocol default"
        )


@pytest.mark.parametrize("kind", ["standard_qsar", "holdout"])
@pytest.mark.parametrize("seed", [0, 2_147_483_648])
def test_native_unreplayable_seed_rejected_at_preview_and_practice_save(
    explicit, rule, tmp_path, kind, seed
):
    invalid = {"kind": kind, "seed": seed}
    with pytest.raises(ValidationError, match="replayable validation seed"):
        resolve_protocol({**explicit, "validation": invalid})
    with pytest.raises(ValidationError, match="replayable validation seed"):
        PracticeStore(tmp_path / "rules.json").save({**rule, "settings": {"validation": invalid}})
