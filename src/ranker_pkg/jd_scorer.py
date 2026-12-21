"""Pure job-description relevance scoring with optional Gemini reranking."""

from __future__ import annotations

import logging
import os
import re
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from ranker_pkg.config import SCORING_WEIGHTS
from ranker_pkg.pdf_parser import JDDetails

logger = logging.getLogger(__name__)


class CandidateLLMScore(BaseModel):
    """Constrained Gemini scoring response for the three JD dimensions."""

    skill_score: float = Field(ge=0, le=10)
    role_domain_score: float = Field(ge=0, le=10)
    seniority_fit_score: float = Field(ge=0, le=10)


def score_candidates(
    candidates: pd.DataFrame,
    jd: JDDetails,
    *,
    industry_context: str = "",
    use_llm: bool = False,
) -> pd.DataFrame:
    """Add JD-only scores and grounded evidence; Signals are deliberately excluded."""
    result = candidates.copy()
    scored: list[dict[str, Any]] = []
    for _, row in result.iterrows():
        evidence = _deterministic_subscores(row, jd, industry_context)
        llm_scores = _llm_rerank(row, jd, industry_context, evidence) if use_llm else None
        if llm_scores is None:
            llm_scores = {
                "skill_score": evidence["skill_score"],
                "role_domain_score": evidence["role_domain_score"],
                "seniority_fit_score": evidence["seniority_fit_score"],
            }
            total = evidence["deterministic_score"]
        else:
            weighted_llm = (
                llm_scores["skill_score"] * SCORING_WEIGHTS["llm_skill"]
                + llm_scores["role_domain_score"] * SCORING_WEIGHTS["llm_role_domain"]
                + llm_scores["seniority_fit_score"] * SCORING_WEIGHTS["llm_seniority"]
            )
            total = (
                evidence["deterministic_score"] * SCORING_WEIGHTS["deterministic_jd"]
                + weighted_llm
            )
        scored.append(
            {
                "jd_relevance_100": round(max(0.0, min(total * 10, 100.0)), 2),
                "skill_score": round(llm_scores["skill_score"], 2),
                "role_domain_score": round(llm_scores["role_domain_score"], 2),
                "seniority_fit_score": round(llm_scores["seniority_fit_score"], 2),
                "matched_highlights": evidence["matched_highlights"],
                "gaps_or_flags": evidence["gaps_or_flags"],
            }
        )
    for name in scored[0] if scored else (
        "jd_relevance_100", "skill_score", "role_domain_score", "seniority_fit_score",
        "matched_highlights", "gaps_or_flags",
    ):
        result[name] = [row[name] for row in scored] if scored else pd.Series(dtype="object")
    return result


def _deterministic_subscores(
    row: pd.Series,
    jd: JDDetails,
    industry_context: str,
) -> dict[str, Any]:
    profile_text = " ".join(
        str(row.get(field, "") or "")
        for field in (
            "headline", "current_position", "current_position_clean", "all_experience",
            "about", "industry_clean",
        )
    ).casefold()
    skills_text = str(row.get("skills", "") or "").casefold()
    must = _unique(jd.must_have_skills)
    nice = _unique(jd.nice_to_have_skills)
    matched_must = [skill for skill in must if _contains_phrase(skills_text + " " + profile_text, skill)]
    matched_nice = [skill for skill in nice if _contains_phrase(skills_text + " " + profile_text, skill)]
    if not (must or nice):
        skill_score = 10.0
    elif must and nice:
        skill_score = 10 * (
            0.75 * len(matched_must) / len(must)
            + 0.25 * len(matched_nice) / len(nice)
        )
    elif must:
        skill_score = 10 * len(matched_must) / len(must)
    else:
        skill_score = 10 * len(matched_nice) / len(nice)
    title_tokens = _tokens(jd.role_title + " " + jd.department)
    candidate_tokens = _tokens(profile_text)
    role_overlap = len(title_tokens & candidate_tokens) / len(title_tokens) if title_tokens else 0.5
    industry_match = bool(industry_context and _contains_phrase(profile_text, industry_context))
    role_score = min(10.0, 10 * (0.85 * role_overlap + 0.15 * (1.0 if industry_match else 0.5)))
    years = _number(row.get("total_years_clean", 0))
    seniority_score = _seniority_score(years, jd.min_exp_years, jd.max_exp_years)
    deterministic = 0.55 * skill_score + 0.30 * role_score + 0.15 * seniority_score
    flags = [f"Missing must-have skill: {skill}" for skill in must if skill not in matched_must]
    if jd.min_exp_years is not None and years < jd.min_exp_years:
        flags.append(f"Experience below minimum ({years:g} vs {jd.min_exp_years:g} years).")
    if jd.max_exp_years is not None and years > jd.max_exp_years:
        flags.append(f"Experience above maximum ({years:g} vs {jd.max_exp_years:g} years).")
    highlights = [f"Must-have skill present: {skill}" for skill in matched_must]
    highlights.extend(f"Nice-to-have skill present: {skill}" for skill in matched_nice)
    if role_overlap > 0:
        highlights.append(f"Role/title evidence: {str(row.get('headline', '') or row.get('current_position', ''))[:180]}")
    if industry_match:
        highlights.append(f"Industry evidence: {industry_context}")
    return {
        "skill_score": skill_score,
        "role_domain_score": role_score,
        "seniority_fit_score": seniority_score,
        "deterministic_score": deterministic,
        "matched_highlights": highlights,
        "gaps_or_flags": flags,
    }


def _llm_rerank(
    row: pd.Series,
    jd: JDDetails,
    industry_context: str,
    deterministic: dict[str, Any],
) -> dict[str, float] | None:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return None
    from google import genai
    from google.genai import types

    # Explicit field allowlist excludes email/mobile even if the DataFrame has them.
    candidate = {
        key: str(row.get(key, "") or "")
        for key in ("full_name", "headline", "about", "current_position", "current_company",
                    "all_experience", "education", "skills", "location_effective",
                    "industry_clean", "total_years_clean")
    }
    prompt = (
        "Score this candidate against the role using only evidence in the supplied "
        "profile and JD. Do not infer missing qualifications. Return three 0-10 scores "
        "for must/nice-have skills, role/domain alignment, and fit to the stated "
        "experience range. A mismatch in experience should reduce seniority fit whether "
        "under- or over-qualified. Do not return or infer contact details.\n"
        f"JD: {jd.model_dump_json()}\nIndustry context: {industry_context}\n"
        f"Candidate (contact fields omitted): {candidate}\n"
        f"Deterministic evidence: {deterministic['matched_highlights']}; "
        f"gaps: {deterministic['gaps_or_flags']}"
    )
    try:
        with genai.Client(api_key=api_key) as client:
            response = client.models.generate_content(
                model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=CandidateLLMScore,
                ),
            )
        if not response.text:
            raise ValueError("Gemini returned empty score output.")
        return CandidateLLMScore.model_validate_json(response.text).model_dump()
    except Exception:
        logger.exception("Gemini candidate reranking failed; using deterministic JD scores.")
        return None


def _seniority_score(years: float, minimum: float | None, maximum: float | None) -> float:
    if minimum is None and maximum is None:
        return 5.0
    if minimum is not None and years < minimum:
        gap = minimum - years
        return max(0.0, 10.0 - 4.0 * gap / max(minimum, 1.0))
    if maximum is not None and years > maximum:
        gap = years - maximum
        return max(0.0, 10.0 - 4.0 * gap / max(maximum, 1.0))
    return 10.0


def _contains_phrase(text: str, phrase: str) -> bool:
    escaped = re.escape(phrase.strip().casefold())
    return bool(escaped and re.search(rf"(?<!\w){escaped}(?!\w)", text.casefold()))


def _tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9+#.]+", text.casefold()) if len(token) > 1}


def _unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(value.strip() for value in values if value.strip()))


def _number(value: Any) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0
