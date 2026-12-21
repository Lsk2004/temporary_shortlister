"""End-to-end orchestration and independent competitor-bonus calculation."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from ranker_pkg.config import DEPARTMENT_LABELS, ROLE_KEYWORDS, SCORING_WEIGHTS
from ranker_pkg.education_signals import add_signals, strict_filter_candidates
from ranker_pkg.jd_scorer import score_candidates
from ranker_pkg.linkedin_sourcer import MonidLinkedInSourcer
from ranker_pkg.pdf_parser import JDDetails, parse_jd_pdf
from ranker_pkg.peer_intel import (
    CompanyPeerIntelligence,
    Competitor,
    PeerIntelligence,
    slugify,
)

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Ranked profiles and the company context used to rank them."""

    candidates: pd.DataFrame
    jd: JDDetails
    peers: PeerIntelligence


def calculate_competitor_bonus(
    candidate: pd.Series | dict[str, Any],
    peers: list[Competitor],
    department: str,
    *,
    top_n: int | None = None,
) -> float:
    """Return rank-weighted peer bonus and strong-department bonus, else exactly zero."""
    peers = sorted(peers, key=lambda peer: peer.rank)
    if top_n is not None:
        peers = peers[: max(0, top_n)]
    if not peers:
        return 0.0
    profile_text = " ".join(
        str(candidate.get(field, "") or "")
        for field in ("current_company", "all_experience", "current_position", "headline")
    )
    matched_peer = next(
        (peer for peer in peers if _phrase_present(profile_text, peer.name)),
        None,
    )
    if matched_peer is None:
        return 0.0
    rank_position = peers.index(matched_peer)
    peer_bonus = SCORING_WEIGHTS["peer_bonus_max"] * (
        (len(peers) - rank_position) / len(peers)
    )
    target_department = department.casefold()
    strong_here = any(
        label.casefold() == target_department for label in matched_peer.strong_departments
    )
    current_company = str(candidate.get("current_company", "") or "")
    if _phrase_present(current_company, matched_peer.name):
        department_text = " ".join(
            str(candidate.get(field, "") or "")
            for field in ("current_position", "current_position_clean", "headline")
        )
    else:
        experience = str(candidate.get("all_experience", "") or "")
        department_text = " | ".join(
            segment for segment in experience.split("|")
            if _phrase_present(segment, matched_peer.name)
        )
    if strong_here and _role_matches_department(department_text, department):
        peer_bonus += SCORING_WEIGHTS["strong_department_bonus"]
    return round(peer_bonus, 2)


def run_pipeline(
    jd_path: str | Path,
    *,
    company_override: str | None = None,
    department_override: str | None = None,
    top_peers: int = 10,
    top_k: int = 20,
    filters: dict[str, Any] | None = None,
    only_signals: bool = False,
    dry_run: bool = False,
    cache_dir: str | Path = "cache",
) -> PipelineResult:
    """Parse a JD, gather peers and profiles, filter, score, and rank."""
    jd = parse_jd_pdf(jd_path, offline=dry_run)
    if company_override:
        jd.company_name = company_override
    if department_override:
        jd.department = department_override
    if not jd.company_name and not dry_run:
        raise ValueError("The JD did not identify a company; provide --company.")
    company = jd.company_name or company_override or "Sample Company"
    department = jd.department or "Other"
    peer_cache = Path(cache_dir) / "peers"

    if dry_run:
        fixture_path = Path(__file__).parents[2] / "tests" / "fixtures" / "peers.json"
        fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
        peer_intelligence = PeerIntelligence.model_validate(fixture)
        peer_intelligence.company_name = company
        peer_intelligence.department = department
    else:
        peer_intelligence = CompanyPeerIntelligence(peer_cache).get(company, department)

    sourcer = MonidLinkedInSourcer(Path(cache_dir) / "linkedin")
    sourced = sourcer.source(
        peer_intelligence.competitors,
        role_title=jd.role_title,
        department=department,
        skills=jd.must_have_skills + jd.nice_to_have_skills,
        preferred_locations=jd.preferred_locations,
        top_peers=top_peers,
        fixture_path=Path(__file__).parents[2] / "tests" / "fixtures" / "candidates.json",
        dry_run=dry_run,
    )
    sourced = add_signals(sourced)
    if filters:
        sourced = strict_filter_candidates(sourced, **filters)
    if only_signals:
        sourced["jd_relevance_100"] = 0.0
        sourced["skill_score"] = 0.0
        sourced["role_domain_score"] = 0.0
        sourced["seniority_fit_score"] = 0.0
        sourced["matched_highlights"] = [[] for _ in range(len(sourced))]
        sourced["gaps_or_flags"] = [[] for _ in range(len(sourced))]
        sourced["signals_boost_100"] = 0.0
        sourced["individual_total_100"] = sourced["signals_score"] * 100
        sourced["competitor_bonus_100"] = 0.0
        sourced["final_score_100"] = sourced["individual_total_100"]
    else:
        sourced = score_candidates(
            sourced,
            jd,
            industry_context=peer_intelligence.industry,
            # Keep candidate reranking disabled for the deterministic baseline.
            # Set to True to restore Gemini reranking and its 55% score contribution.
            use_llm=False,
        )
        sourced["signals_boost_100"] = (
            sourced["signals_score"] * SCORING_WEIGHTS["signals_boost_max"]
        ).round(2)
        sourced["individual_total_100"] = (
            sourced["jd_relevance_100"] + sourced["signals_boost_100"]
        ).round(2)
        sourced["competitor_bonus_100"] = sourced.apply(
            calculate_competitor_bonus,
            axis=1,
            peers=peer_intelligence.competitors[: max(0, top_peers)],
            department=department,
            top_n=top_peers,
        )
        sourced["final_score_100"] = (
            sourced["individual_total_100"] + sourced["competitor_bonus_100"]
        ).round(2)
    sourced = sourced.sort_values(
        ["final_score_100", "jd_relevance_100", "signals_score"],
        ascending=False,
        kind="stable",
    ).head(max(0, top_k)).reset_index(drop=True)
    return PipelineResult(sourced, jd, peer_intelligence)


def export_results(
    result: PipelineResult,
    output_dir: str | Path = "outputs",
) -> tuple[Path, Path, Path]:
    """Export top-20 company and candidate CSVs plus the complete ranked JSON."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stem = slugify(result.jd.company_name or result.jd.role_title or "candidates")
    companies_csv_path = directory / f"{stem}_top20_companies.csv"
    candidates_csv_path = directory / f"{stem}_top20_candidates.csv"
    json_path = directory / f"{stem}_ranked.json"

    department_columns = {
        department: f"strong_{slugify(department).replace('-', '_')}"
        for department in DEPARTMENT_LABELS
    }
    company_columns = [
        "rank",
        "company_name",
        *department_columns.values(),
        "rationale",
    ]
    company_rows: list[dict[str, Any]] = []
    for peer in sorted(result.peers.competitors, key=lambda item: item.rank)[:20]:
        strong_departments = {department.casefold() for department in peer.strong_departments}
        company_rows.append(
            {
                "rank": peer.rank,
                "company_name": peer.name,
                **{
                    column: department.casefold() in strong_departments
                    for department, column in department_columns.items()
                },
                "rationale": peer.rationale,
            }
        )
    pd.DataFrame(company_rows, columns=company_columns).to_csv(companies_csv_path, index=False)

    candidate_columns = [
        "rank",
        "full_name",
        "profile_url",
        "headline",
        "current_company",
        "current_position_clean",
        "all_experience",
        "education",
        "skills",
        "location_effective",
        "jd_relevance_100",
        "final_score_100",
    ]
    candidates = result.candidates.head(20).copy()
    candidates.insert(0, "rank", range(1, len(candidates) + 1))
    for column in candidate_columns:
        if column not in candidates:
            candidates[column] = ""
    candidates[candidate_columns].to_csv(candidates_csv_path, index=False)

    payload = {
        "job_description": result.jd.model_dump(),
        "peer_intelligence": result.peers.model_dump(),
        "candidates": result.candidates.to_dict(orient="records"),
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return companies_csv_path, candidates_csv_path, json_path


def _phrase_present(text: str, phrase: str) -> bool:
    return bool(re.search(rf"(?<!\w){re.escape(phrase.casefold())}(?!\w)", text.casefold()))


def _role_matches_department(text: str, department: str) -> bool:
    keywords = ROLE_KEYWORDS.get(department, (department.casefold(),))
    lowered = text.casefold()
    return any(keyword in lowered for keyword in keywords)
