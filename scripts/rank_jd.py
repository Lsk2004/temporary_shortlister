"""Command-line entrypoint for sourcing and ranking candidates against a JD PDF."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from ranker_pkg.pipeline import export_results, run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Source and rank candidates for a JD PDF.")
    parser.add_argument("--jd", required=True, help="Path to the job-description PDF.")
    parser.add_argument("--company", help="Override the company extracted from the JD.")
    parser.add_argument("--dept", help="Override the department extracted from the JD.")
    parser.add_argument("--top-peers", type=int, default=10, help="Number of peers to search.")
    parser.add_argument("--top-k", type=int, default=20, help="Number to print and include in JSON (CSV is top 20).")
    parser.add_argument("--colleges", help="Strict comma-separated college groups to retain.")
    parser.add_argument("--only-signals", action="store_true", help="Rank only JD-independent Signals.")
    parser.add_argument("--open-to-work", action="store_true", help="Keep only profiles marked open to work.")
    parser.add_argument("--dry-run", action="store_true", help="Use offline JD parsing and sample fixtures.")
    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    logging.basicConfig(
        level=os.getenv("RANKER_LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = build_parser().parse_args(argv)
    jd_path = Path(args.jd)
    if not jd_path.is_file():
        print(f"JD PDF not found: {jd_path}", file=sys.stderr)
        return 2
    filters = {}
    if args.colleges:
        filters["colleges"] = [college.strip() for college in args.colleges.split(",") if college.strip()]
    if args.open_to_work:
        filters["open_to_work_only"] = True
    try:
        result = run_pipeline(
            jd_path,
            company_override=args.company,
            department_override=args.dept,
            top_peers=args.top_peers,
            top_k=args.top_k,
            filters=filters,
            only_signals=args.only_signals,
            dry_run=args.dry_run,
            cache_dir=os.getenv("RANKER_CACHE_DIR", "cache"),
        )
        output_dir = Path(os.getenv("RANKER_OUTPUT_DIR", "outputs"))
        companies_csv, candidates_csv, json_path = export_results(result, output_dir)
    except (RuntimeError, ValueError, OSError) as exc:
        logging.getLogger(__name__).error("%s", exc)
        return 1

    print(
        f"{result.jd.company_name or 'Company'} | {result.peers.industry or 'Industry unknown'} | "
        f"scale: {result.peers.scale_tier or 'unknown'} "
        f"(revenue: {result.peers.estimated_revenue or 'unknown'})"
    )
    print("Top peers: " + ", ".join(peer.name for peer in result.peers.competitors[: args.top_peers]))
    print(f"\nTop {min(args.top_k, len(result.candidates))} candidates:")
    columns = [
        "full_name", "current_company", "current_position_clean",
        "jd_relevance_100", "signals_score", "competitor_bonus_100", "final_score_100",
    ]
    visible = [column for column in columns if column in result.candidates]
    if len(result.candidates):
        print(result.candidates[visible].to_string(index=False))
    else:
        print("No candidates matched the requested filters.")
    print(f"\nCompany CSV: {companies_csv}")
    print(f"Candidate CSV: {candidates_csv}")
    print(f"Detailed JSON: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
