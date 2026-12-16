from __future__ import annotations

import argparse
import logging
from pathlib import Path

EXAMPLE_QUERY = (
    '(abs:JEPA OR ti:JEPA OR abs:"joint embedding predictive architecture") '
    "AND (cat:cs.LG OR cat:cs.AI OR cat:cs.CV)"
)


def _add_fetch_parser(subparsers) -> None:
    p = subparsers.add_parser(
        "fetch",
        help="Search arXiv, download open-access PDFs, extract text, write metadata.jsonl",
    )
    p.add_argument(
        "--query",
        required=True,
        help=(
            "arXiv search_query expression (see "
            "https://info.arxiv.org/help/api/user-manual.html#query_details). "
            f'Example: \'{EXAMPLE_QUERY}\''
        ),
    )
    p.add_argument("--max-results", type=int, default=20)
    p.add_argument("--out-dir", default="data")
    p.add_argument("--verbose", action="store_true")


def _run_fetch(args: argparse.Namespace) -> None:
    from oa_harvest.acquisition.pipeline import run_pipeline

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    records = run_pipeline(args.query, args.max_results, Path(args.out_dir))

    ok = sum(1 for r in records if r.status == "ok")
    print(f"Fetched {len(records)} papers, {ok} with text extracted successfully.")
    print(f"Metadata written to {Path(args.out_dir) / 'metadata.jsonl'}")


def _add_synthesize_parser(subparsers) -> None:
    p = subparsers.add_parser(
        "synthesize",
        help="Extract and judge atomic claims from acquired papers (requires the `claude` CLI)",
    )
    p.add_argument("--paper-id", default=None, help="Only run this one paper_id (e.g. arxiv:2307.12698)")
    p.add_argument("--max-chunks", type=int, default=None, help="Limit chunks per paper (cheap trial runs)")


def _run_synthesize(args: argparse.Namespace) -> None:
    from oa_harvest.synthesis.pipeline import print_summary, run

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    paper_ids = [args.paper_id] if args.paper_id else None
    result = run(paper_ids=paper_ids, max_chunks=args.max_chunks)
    print_summary(result)


def main() -> None:
    parser = argparse.ArgumentParser(prog="oa-harvest")
    subparsers = parser.add_subparsers(dest="command", required=True)

    _add_fetch_parser(subparsers)
    _add_synthesize_parser(subparsers)

    args = parser.parse_args()

    if args.command == "fetch":
        _run_fetch(args)
    elif args.command == "synthesize":
        _run_synthesize(args)


if __name__ == "__main__":
    main()
