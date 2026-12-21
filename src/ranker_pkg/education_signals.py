"""Education tagging, explicit strict filters, and JD-independent profile signals."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

import pandas as pd

from ranker_pkg.config import INSTITUTION_PATTERNS, SCORING_WEIGHTS

_DEGREE_LEVELS = (
    ("doctorate", ("ph.d", "phd", "doctor of philosophy", "doctorate", "doctoral")),
    ("masters", ("master", "m.tech", "m.sc", "mba", "m.b.a", "m.e.", "ms ")),
    ("bachelors", ("bachelor", "b.tech", "b.e.", "b.sc", "b.s.", "b.a.")),
    ("diploma", ("diploma", "associate degree")),
)


def tag_education(frame: pd.DataFrame) -> pd.DataFrame:
    """Add canonical college groups, matched institution labels, and degree/year tags."""
    result = frame.copy()
    education = result.get("education", pd.Series("", index=result.index)).fillna("").astype(str)
    tagged = education.map(_tag_education_text)
    result["college_groups"] = tagged.map(lambda item: item[0])
    result["college_matches"] = tagged.map(lambda item: item[1])
    result["highest_degree"] = tagged.map(lambda item: item[2])
    result["latest_grad_year"] = tagged.map(lambda item: item[3])
    return result


def _tag_education_text(text: str) -> tuple[list[str], list[str], str, int | None]:
    manipal_mit_alias = bool(
        re.search(r"\bmanipal institute of technology\b", text, flags=re.IGNORECASE)
        and not re.search(r"\bmassachusetts institute of technology\b", text, flags=re.IGNORECASE)
    )
    groups: list[str] = []
    matches: list[str] = []
    for group, patterns in INSTITUTION_PATTERNS.items():
        for pattern in patterns:
            if manipal_mit_alias and group == "Foreign Universities" and pattern == r"\bmit\b":
                continue
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                if group not in groups:
                    groups.append(group)
                matched_text = match.group(0).strip()
                if matched_text not in matches:
                    matches.append(matched_text)
    lowered = text.casefold()
    degree = next(
        (label for label, terms in _DEGREE_LEVELS if any(term in lowered for term in terms)),
        "",
    )
    years = [int(year) for year in re.findall(r"\b(?:19|20)\d{2}\b", text)]
    return groups, matches, degree, max(years) if years else None


def strict_filter_candidates(
    frame: pd.DataFrame,
    *,
    colleges: list[str] | None = None,
    companies: list[str] | None = None,
    industries: list[str] | None = None,
    cities: list[str] | None = None,
    min_exp_years: float | None = None,
    max_exp_years: float | None = None,
    signals_badge: bool | None = None,
    open_to_work_only: bool = False,
) -> pd.DataFrame:
    """Apply explicitly requested hard filters without relaxing any predicate."""
    result = tag_education(frame)
    mask = pd.Series(True, index=result.index)

    if colleges:
        requested = [item.casefold().strip() for item in colleges]
        mask &= result.apply(
            lambda row: _matches_college_filter(
                row["college_groups"], row["college_matches"], requested
            ),
            axis=1,
        )
    if companies:
        company_set = {item.casefold().strip() for item in companies}
        mask &= _column_contains_any(result, ("current_company", "all_experience"), company_set)
    if industries:
        industry_set = {item.casefold().strip() for item in industries}
        mask &= _column_contains_any(result, ("industry_clean",), industry_set)
    if cities:
        city_set = {item.casefold().strip() for item in cities}
        mask &= _column_contains_any(result, ("location_effective",), city_set)
    if min_exp_years is not None:
        years = pd.to_numeric(
            result.get("total_years_clean", pd.Series(0, index=result.index)), errors="coerce"
        ).fillna(0)
        mask &= years >= min_exp_years
    if max_exp_years is not None:
        years = pd.to_numeric(
            result.get("total_years_clean", pd.Series(0, index=result.index)), errors="coerce"
        ).fillna(0)
        mask &= years <= max_exp_years
    if signals_badge is not None:
        badge = result.get("signals_badge", pd.Series(False, index=result.index)).fillna(False).astype(bool)
        mask &= badge == signals_badge
    if open_to_work_only:
        open_to_work = result.get("open_to_work", pd.Series(False, index=result.index)).fillna(False)
        mask &= open_to_work.astype(bool)
    return result.loc[mask].copy()


def _column_contains_any(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
    values: set[str],
) -> pd.Series:
    combined = pd.Series("", index=frame.index, dtype="object")
    for column in columns:
        if column in frame:
            combined = combined + " " + frame[column].fillna("").astype(str).str.casefold()
    return combined.map(lambda text: any(_phrase_match(value, text) for value in values))


def _phrase_match(value: str, text: str) -> bool:
    return bool(re.search(rf"(?<!\w){re.escape(value)}(?!\w)", text, flags=re.IGNORECASE))


def _matches_college_filter(
    groups: list[str],
    matches: list[str],
    requested: list[str],
) -> bool:
    normalized_matches = {_normalize_institution(match) for match in matches}
    for item in requested:
        if item in {group.casefold() for group in groups}:
            return True
        normalized = _normalize_institution(item)
        if normalized in normalized_matches:
            return True
    return False


def _normalize_institution(value: str) -> str:
    normalized = value.casefold()
    substitutions = (
        (r"\bindian institute of information technology\b", "iiit"),
        (r"\bindian institute of technology\b", "iit"),
        (r"\bindian institute of management\b", "iim"),
        (r"\bnational institute of technology\b", "nit"),
        (r"\bbirla institute of technology and science\b", "bits"),
        (r"\bmassachusetts institute of technology\b", "mit"),
        (r"\bvellore institute of technology\b", "vit"),
    )
    for pattern, replacement in substitutions:
        normalized = re.sub(pattern, replacement, normalized)
    return re.sub(r"[^a-z0-9]+", " ", normalized).strip()


def add_signals(frame: pd.DataFrame) -> pd.DataFrame:
    """Calculate orthogonal profile-quality Signals without using JD content."""
    result = tag_education(frame)
    metrics = result.apply(_signals_for_row, axis=1)
    for column in ("current_tenure_months", "role_count", "skills_count", "timeline_anomaly", "signals_score", "signals_badge"):
        result[column] = metrics.map(lambda item: item[column])
    return result


def _signals_for_row(row: pd.Series) -> dict[str, Any]:
    years = _number(row.get("total_years_clean", 0))
    experience = _text(row.get("all_experience", ""))
    roles = [item.strip() for item in experience.split("|") if item.strip()]
    role_count = len(roles)
    skills = _text(row.get("skills", ""))
    skill_tokens = [item.strip() for item in re.split(r"[,;|]", skills) if item.strip()]
    tenure_months = _tenure_months(row.get("duration"), experience)
    anomaly = _timeline_has_anomaly(experience) or bool(
        years and tenure_months > (years * 12) + 18
    )
    if anomaly:
        tenure_months = 0

    depth = min(years / 12.0, 1.0)
    stability = min(tenure_months / 48.0, 1.0)
    progression = min(max(role_count - 1, 0) / 4.0, 1.0)
    completeness_fields = (
        row.get("full_name"), row.get("headline"), row.get("about"),
        row.get("current_company"), row.get("location_effective"),
    )
    non_sparse = sum(bool(_text(value)) for value in completeness_fields) / len(completeness_fields)
    skills_ready = min(len(skill_tokens) / 10.0, 1.0)
    contact_ready = 1.0 if _text(row.get("email")) or _text(row.get("mobile_number")) else 0.0
    completeness = 0.55 * non_sparse + 0.25 * skills_ready + 0.20 * contact_ready
    score = 0.25 * depth + 0.25 * stability + 0.20 * progression + 0.30 * completeness
    return {
        "current_tenure_months": tenure_months,
        "role_count": role_count,
        "skills_count": len(skill_tokens),
        "timeline_anomaly": anomaly,
        "signals_score": round(max(0.0, min(score, 1.0)), 4),
        "signals_badge": score >= SCORING_WEIGHTS["signals_badge_threshold"],
    }


def _tenure_months(duration: Any, experience: str) -> int:
    text = _text(duration)
    year_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:year|yr)s?", text, re.IGNORECASE)
    month_match = re.search(r"(\d+)\s*(?:month|mo)s?", text, re.IGNORECASE)
    if year_match or month_match:
        return int(float(year_match.group(1) if year_match else 0) * 12) + int(
            month_match.group(1) if month_match else 0
        )
    current_role = next((role for role in experience.split("|") if "present" in role.casefold()), "")
    years = [int(year) for year in re.findall(r"\b(?:19|20)\d{2}\b", current_role)]
    if years:
        return max(0, (datetime.now().year - min(years)) * 12)
    return 0


def _timeline_has_anomaly(experience: str) -> bool:
    current_year = datetime.now().year
    for role in experience.split("|"):
        role_years = [int(year) for year in re.findall(r"\b(?:19|20)\d{2}\b", role)]
        if len(role_years) > 1 and role_years[0] > role_years[-1]:
            return True
        if "present" in role.casefold() and role_years and role_years[0] > current_year:
            return True
    return False


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _number(value: Any) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0
