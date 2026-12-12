"""Opt-in literature discovery for planning a QSAR experiment."""

from __future__ import annotations

import re
from collections.abc import Mapping
from html import unescape
from urllib.parse import quote

import requests

_API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
_SOURCE = "Europe PMC"
_MAX_RESULTS = 20
_EXCERPT_LENGTH = 500
_DOI = re.compile(r'10\.\d{4,9}/[^\s"]+', re.IGNORECASE)
_PMID = re.compile(r"[1-9]\d{0,8}")
_TAG = re.compile(r"</?[A-Za-z][\w:.-]*(?:\s+[^<>]*)?/?>")


def _text(value: object) -> str:
    """Turn bibliographic text with inline XML markup into plain text."""
    if not isinstance(value, str):
        return ""
    return " ".join(unescape(_TAG.sub(" ", value)).split())


def _search_term(query: str) -> tuple[str, str | None, str | None]:
    """Use exact provider fields for identifier lookups; leave keywords intact."""
    doi = re.sub(r"^(?:doi\s*:\s*|https?://(?:dx\.)?doi\.org/)", "", query, flags=re.I)
    if _DOI.fullmatch(doi):
        return f'DOI:"{doi}"', "doi", doi.casefold()
    if doi != query:
        raise ValueError("Enter a valid DOI, for example 10.1021/ci034243x.")
    pmid = re.sub(r"^pmid\s*:\s*", "", query, flags=re.I)
    if _PMID.fullmatch(pmid):
        return f"EXT_ID:{pmid} AND SRC:MED", "pmid", pmid
    if pmid != query:
        raise ValueError("Enter a valid numeric PMID.")
    return query, None, None


def _paper(row: Mapping) -> dict | None:
    source, identifier = str(row.get("source") or ""), str(row.get("id") or "")
    title = _text(row.get("title"))
    if not re.fullmatch(r"[A-Z]+", source) or not identifier or not title:
        return None
    abstract = _text(row.get("abstractText"))
    year = str(row.get("pubYear") or "")
    return {
        "id": f"{source}:{identifier}",
        "source": _SOURCE,
        "url": f"https://europepmc.org/article/{source}/{quote(identifier, safe='')}",
        "title": title,
        "year": int(year) if re.fullmatch(r"\d{4}", year) else None,
        "authors": _text(row.get("authorString")) or None,
        "doi": _text(row.get("doi")) or None,
        "pmid": _text(row.get("pmid")) or (identifier if source == "MED" else None),
        "pmcid": _text(row.get("pmcid")) or None,
        "access": "abstract_excerpt" if abstract else "metadata_only",
        "abstract_excerpt": abstract[:_EXCERPT_LENGTH] or None,
    }


def search_papers(query: str, limit: int = 5) -> dict:
    """Search Europe PMC using only the explicitly supplied public search terms.

    Accepts keywords, a DOI (including doi.org URLs), or a PMID. Network
    failures return status 'unavailable'. An empty successful result has
    status 'ok'. No dataset, session, or experiment state is accessed.
    """
    if not isinstance(query, str) or not query.strip() or len(query.strip()) > 500:
        raise ValueError("Enter a literature query of 1 to 500 characters.")
    if type(limit) is not int or not 1 <= limit <= _MAX_RESULTS:
        raise ValueError(f"limit must be an integer between 1 and {_MAX_RESULTS}.")
    query = query.strip()
    term, id_key, expected_id = _search_term(query)
    result = {"status": "ok", "query": query, "source": _SOURCE, "papers": []}
    try:
        response = requests.get(
            _API,
            params={"query": term, "format": "json", "resultType": "core", "pageSize": limit},
            timeout=(3.05, 10),
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError):
        return {**result, "status": "unavailable", "error": "Europe PMC lookup failed."}
    results = payload.get("resultList") if isinstance(payload, dict) else None
    if not isinstance(results, dict) or not isinstance(results.get("result"), list):
        return {**result, "status": "unavailable", "error": "Invalid Europe PMC response."}
    seen = set()
    for row in results["result"][:limit]:
        paper = _paper(row) if isinstance(row, dict) else None
        if not paper or paper["id"] in seen:
            continue
        if id_key and (paper[id_key] or "").casefold() != expected_id:
            continue
        seen.add(paper["id"])
        result["papers"].append(paper)
    return result


def select_paper(paper: Mapping, *, rationale: str, limitation: str) -> dict:
    """Annotate a discovered paper for a plan; leave persistence to the caller."""
    if not all(isinstance(text, str) and text.strip() for text in (rationale, limitation)):
        raise ValueError("Provide both a rationale and a limitation for this experiment.")
    if not isinstance(paper, Mapping) or paper.get("source") != _SOURCE:
        raise ValueError("Select an identified paper from the Europe PMC search results.")
    source, _, identifier = str(paper.get("id") or "").partition(":")
    expected_url = f"https://europepmc.org/article/{source}/{quote(identifier, safe='')}"
    if (
        not re.fullmatch(r"[A-Z]+", source)
        or not identifier
        or paper.get("url") != expected_url
        or not _text(paper.get("title"))
    ):
        raise ValueError("The selected paper requires a matching record ID, URL, and title.")
    return {**paper, "rationale": rationale.strip(), "limitation": limitation.strip()}
