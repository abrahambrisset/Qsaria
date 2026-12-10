"""Exercise the protocol command line with local files and the public contracts."""

import json

from cs_copilot.protocol_cli import main


def test_resolve_show_bind_round_trip_with_selected_practice(tmp_path, capsys):
    def run(*args):
        assert main([str(value) for value in args]) == 0
        return capsys.readouterr().out

    fields = tmp_path / "fields.json"
    fields.write_text(
        json.dumps(
            {
                "question": "How soluble are new scaffolds?",
                "endpoint": "logS",
                "unit": "log10(mol/L)",
                "task_type": "regression",
                "deployment": "new scaffolds",
            }
        )
    )
    store = tmp_path / "practices.json"
    rule = tmp_path / "rule.json"
    rule.write_text(
        json.dumps(
            {
                "rule_id": "scaffold-mae",
                "scope": {"endpoint": "logS"},
                "settings": {
                    "metric": "mae",
                    "tolerance": 0.5,
                    "validation": {"kind": "holdout", "split_family": "scaffold"},
                },
                "rationale": "Compare errors on unfamiliar molecular cores.",
            }
        )
    )
    assert json.loads(run("practice", "list", store)) == []
    saved = json.loads(run("practice", "save", store, rule))
    assert saved["revision"] == 1
    assert json.loads(run("practice", "show", store, "scaffold-mae")) == saved
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text(run("resolve", fields, "--practice", store, "scaffold-mae"))
    frozen = json.loads(snapshot.read_text())
    assert frozen["protocol"]["metric"] == "mae"
    assert frozen["applied_rules"][0]["rule_id"] == "scaffold-mae"

    changes = tmp_path / "changes.json"
    changes.write_text(json.dumps({"settings": {"metric": "rmse"}}))
    changed = json.loads(run("practice", "edit", store, "scaffold-mae", changes, "--revision", 1))
    assert changed["revision"] == 2
    assert main(["practice", "forget", str(store), "scaffold-mae", "--revision", "1"]) == 2
    error = capsys.readouterr()
    assert not error.out and "revision" in error.err
    run("practice", "forget", store, "scaffold-mae", "--revision", 2)
    assert json.loads(run("practice", "list", store)) == []

    preview = run("show", snapshot)
    assert "mae" in preview and "scaffold" in preview and "log10(mol/L)" in preview
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            {
                "backend": {"name": "lightgbm"},
                "representation": {"kind": "generated", "name": "rdkit_all"},
            }
        )
    )
    training = json.loads(run("bind", snapshot, request))
    assert training["target_columns"] == ["logS"]
    assert training["validation"]["split_family"] == "scaffold"
    assert training["tuning"]["objective"]["metric"] == "mae"
    assert training["absolute_error_tolerance"] == 0.5
    request.write_text("{}")
    benchmark = json.loads(run("bind", snapshot, request, "--benchmark"))
    assert benchmark["selection_metric"] == "mae"
    assert benchmark["validation"] == training["validation"]


def test_input_errors_report_to_stderr_without_partial_json(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    for content, message in [
        ("not valid JSON", "Cannot read JSON"),
        ("[]", "Expected a JSON object"),
    ]:
        bad.write_text(content)
        assert main(["resolve", str(bad)]) == 2
        captured = capsys.readouterr()
        assert not captured.out
        assert message in captured.err and str(bad) in captured.err
        assert "Traceback" not in captured.err


def test_papers_exposes_provider_unavailability_as_json(monkeypatch, capsys):
    from cs_copilot.tools.prediction import protocol_literature

    def unavailable(query, limit):
        assert query == "solubility" and limit == 1
        return {"status": "unavailable", "source": "Europe PMC", "papers": [], "error": "Offline"}

    monkeypatch.setattr(protocol_literature, "search_papers", unavailable)
    assert main(["papers", "solubility", "--limit", "1"]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "unavailable"
