"""Local command line interface for reviewing and binding QSAR protocols."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from contextlib import redirect_stdout
from pathlib import Path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qsaria-protocol",
        description="Prepare and review a QSAR protocol before starting an experiment.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    resolve = commands.add_parser("resolve", help="Resolve protocol fields into a snapshot")
    resolve.add_argument("fields", type=Path, metavar="FIELDS.json")
    resolve.add_argument(
        "--practice",
        nargs=2,
        action="append",
        default=[],
        metavar=("STORE", "ID"),
        help="Apply a named saved practice if its scope matches (repeatable)",
    )
    show = commands.add_parser("show", help="Read a verified snapshot in its chosen audience mode")
    show.add_argument("snapshot", type=Path, metavar="SNAPSHOT.json")
    bind = commands.add_parser("bind", help="Build an executable request from a reviewed snapshot")
    bind.add_argument("snapshot", type=Path, metavar="SNAPSHOT.json")
    bind.add_argument("request", type=Path, metavar="REQUEST.json")
    bind.add_argument("--benchmark", action="store_true", help="Build a benchmark request")
    papers = commands.add_parser("papers", help="Look up an explicit public query on Europe PMC")
    papers.add_argument("query", metavar="QUERY", help="Keywords, DOI, or PMID")
    papers.add_argument(
        "--limit", type=int, default=5, help="Return up to 1–20 results (default 5)"
    )

    practice = commands.add_parser("practice", help="Manage practices in a chosen local JSON store")
    actions = practice.add_subparsers(dest="action", required=True)
    for name, summary in (
        ("list", "List stored practices"),
        ("show", "Inspect a named practice"),
        ("save", "Save a new practice from JSON"),
        ("edit", "Apply changes to a saved practice"),
        ("forget", "Remove a saved practice at its reviewed revision"),
    ):
        action = actions.add_parser(name, help=summary)
        action.add_argument("store", type=Path, metavar="STORE", help="Path to the practice store")
        if name in ("show", "edit", "forget"):
            action.add_argument("rule_id", metavar="ID")
        if name == "save":
            action.add_argument("rule", type=Path, metavar="RULE.json")
        if name == "edit":
            action.add_argument("changes", type=Path, metavar="CHANGES.json")
        if name in ("edit", "forget"):
            action.add_argument(
                "--revision", required=True, type=int, help="Expected current revision"
            )
    return parser


def _read_object(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError(f"Cannot read JSON in {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return payload


def _dispatch(args: argparse.Namespace) -> dict | list | str:
    if args.command == "papers":
        from .tools.prediction.protocol_literature import search_papers

        return search_papers(args.query, args.limit)
    if args.command == "bind":
        from .tools.prediction.protocol_execution import prepare_protocol_request

        return prepare_protocol_request(
            _read_object(args.snapshot), _read_object(args.request), benchmark=args.benchmark
        )

    from .tools.prediction.modeling_protocol import (
        PracticeStore,
        render_protocol,
        replay_protocol,
        resolve_protocol,
    )

    if args.command == "show":
        return render_protocol(replay_protocol(_read_object(args.snapshot)))
    if args.command == "resolve":
        rules = [PracticeStore(path).inspect(rule_id) for path, rule_id in args.practice]
        return resolve_protocol(_read_object(args.fields), rules).model_dump(mode="json")

    store = PracticeStore(args.store)
    if args.action == "list":
        return [rule.model_dump(mode="json") for rule in store.list()]
    if args.action == "show":
        rule = store.inspect(args.rule_id)
    elif args.action == "save":
        rule = store.save(_read_object(args.rule))
    elif args.action == "edit":
        rule = store.edit(args.rule_id, _read_object(args.changes), expected_revision=args.revision)
    else:
        store.forget(args.rule_id, expected_revision=args.revision)
        return {"forgotten": args.rule_id, "revision": args.revision}
    return rule.model_dump(mode="json")


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        # Scientific dependencies can emit startup messages. Keep stdout usable as a JSON file.
        with redirect_stdout(sys.stderr):
            result = _dispatch(args)
        print(
            result if isinstance(result, str) else json.dumps(result, indent=2, ensure_ascii=False)
        )
    except (OSError, ValueError, ImportError) as exc:
        print(f"qsaria-protocol: {exc}", file=sys.stderr)
        return 2
    return int(args.command == "papers" and result.get("status") == "unavailable")


if __name__ == "__main__":
    raise SystemExit(main())
