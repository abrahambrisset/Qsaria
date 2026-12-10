"""Protocol discovery tests using simulated Europe PMC responses."""

import importlib.util
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests

_PATH = (
    Path(__file__).resolve().parents[2] / "src/cs_copilot/tools/prediction/protocol_literature.py"
)
_SPEC = importlib.util.spec_from_file_location("protocol_literature", _PATH)
assert _SPEC and _SPEC.loader
literature = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(literature)


def search_response(monkeypatch, rows):
    response = Mock()
    response.json.return_value = {"resultList": {"result": rows}}
    request = Mock(return_value=response)
    monkeypatch.setattr(requests, "get", request)
    return request


def test_search_returns_citable_metadata_and_only_real_excerpts(monkeypatch):
    first = {
        "source": "MED",
        "id": "42",
        "title": "A &amp; B",
        "pubYear": "2024",
        "authorString": "Test A.",
        "doi": "10.1234/test",
        "pmcid": "PMC12",
        "abstractText": "<p>Observed: 0 &lt; x &lt; 5 and y > 0.</p>" + " word" * 150,
    }
    metadata = {"source": "PPR", "id": "PPR11", "title": "Another record"}
    request = search_response(monkeypatch, [first, first, {}, metadata])
    result = literature.search_papers(" solubility benchmark ")
    request.assert_called_once_with(
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
        params={
            "query": "solubility benchmark",
            "format": "json",
            "resultType": "core",
            "pageSize": 5,
        },
        timeout=(3.05, 10),
    )
    assert result["query"] == "solubility benchmark"
    assert result["status"] == "ok"
    assert result["source"] == "Europe PMC"
    article, preprint = result["papers"]
    assert article["id"] == "MED:42"
    assert article["title"] == "A & B"
    assert article["year"] == 2024
    assert article["authors"] == "Test A."
    assert article["url"] == "https://europepmc.org/article/MED/42"
    assert (article["doi"], article["pmid"], article["pmcid"]) == ("10.1234/test", "42", "PMC12")
    assert article["access"] == "abstract_excerpt"
    assert article["abstract_excerpt"].startswith("Observed: 0 < x < 5 and y > 0.")
    assert len(article["abstract_excerpt"]) == 500
    assert preprint["access"] == "metadata_only"
    assert preprint["abstract_excerpt"] is None
    assert preprint["pmid"] is None


@pytest.mark.parametrize(
    ("user_query", "provider_query"),
    [
        ("DOI:10.1234/Test", 'DOI:"10.1234/Test"'),
        ("https://doi.org/10.1234/Test", 'DOI:"10.1234/Test"'),
        ("10.1234/Test", 'DOI:"10.1234/Test"'),
        ("PMID: 42", "EXT_ID:42 AND SRC:MED"),
        ("42", "EXT_ID:42 AND SRC:MED"),
    ],
)
def test_identifiers_use_exact_fields_and_filter_wrong_matches(
    monkeypatch, user_query, provider_query
):
    request = search_response(
        monkeypatch,
        [
            {"source": "MED", "id": "31", "title": "Other article", "doi": "10.1234/other"},
            {"source": "MED", "id": "42", "title": "Matching article", "doi": "10.1234/test"},
        ],
    )
    result = literature.search_papers(user_query, limit=2)
    assert request.call_args.kwargs["params"]["query"] == provider_query
    assert [p["id"] for p in result["papers"]] == ["MED:42"]


def test_service_failure_remains_distinct_from_no_matches(monkeypatch):
    request = search_response(monkeypatch, [])
    result = literature.search_papers("water")
    assert result["status"] == "ok" and result["papers"] == []
    request.return_value.json.return_value = {"error": "unexpected response"}
    result = literature.search_papers("water")
    assert result["status"] == "unavailable" and result["papers"] == []
    request.side_effect = requests.Timeout
    result = literature.search_papers("water")
    assert result["status"] == "unavailable" and result["papers"] == []


@pytest.mark.parametrize(
    ("query", "limit"),
    [
        ("", 5),
        ("x" * 501, 5),
        ("DOI: invalid", 1),
        ("PMID: bad", 1),
        ("water", 21),
        ("water", True),
    ],
)
def test_invalid_inputs_do_not_send_requests(monkeypatch, query, limit):
    request = search_response(monkeypatch, [])
    with pytest.raises(ValueError):
        literature.search_papers(query, limit=limit)
    request.assert_not_called()


def test_selection_requires_explanation_and_preserves_source_record(monkeypatch):
    request = search_response(monkeypatch, [{"source": "MED", "id": "42", "title": "A study"}])
    paper = literature.search_papers("solubility")["papers"][0]
    for rationale, limitation in [("", "assay differs"), ("same endpoint", " ")]:
        with pytest.raises(ValueError):
            literature.select_paper(paper, rationale=rationale, limitation=limitation)
    with pytest.raises(ValueError):
        literature.select_paper(
            {**paper, "url": "https://example.org"}, rationale="same endpoint", limitation="overlap"
        )
    selected = literature.select_paper(paper, rationale=" same endpoint ", limitation=" overlap ")
    assert selected == {**paper, "rationale": "same endpoint", "limitation": "overlap"}
    assert "rationale" not in paper
    assert request.call_count == 1
