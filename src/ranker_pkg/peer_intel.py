"""Grounded company and competitor intelligence with a local JSON cache."""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path

from pydantic import BaseModel, Field

from ranker_pkg.config import DEPARTMENT_LABELS

logger = logging.getLogger(__name__)


class Competitor(BaseModel):
    """One same-segment competitor and its target-department relevance."""

    name: str
    rank: int = Field(ge=1)
    rationale: str = ""
    strong_departments: list[str] = Field(default_factory=list)


class PeerIntelligence(BaseModel):
    """Company scale and an ordered peer set."""

    company_name: str
    department: str
    industry: str = ""
    estimated_revenue: str = ""
    scale_tier: str = ""
    competitors: list[Competitor] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)


def slugify(value: str) -> str:
    """Create a stable filesystem-safe company key."""
    slug = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
    return slug or "company"


class CompanyPeerIntelligence:
    """Retrieve Google Search-grounded peer intelligence and cache it by company."""

    def __init__(self, cache_dir: str | Path = "cache/peers") -> None:
        self.cache_dir = Path(cache_dir)

    def get(self, company_name: str, department: str, *, refresh: bool = False) -> PeerIntelligence:
        """Return cached or newly grounded company and competitor intelligence."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = self.cache_dir / f"{slugify(company_name)}.json"
        if cache_path.exists() and not refresh:
            cached = PeerIntelligence.model_validate_json(cache_path.read_text(encoding="utf-8"))
            if cached.department.casefold() == department.casefold():
                return cached
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY is required for grounded company peer research.")

        from google import genai

        prompt = (
            "Research the company using current web sources and Google Search grounding. "
            "Return JSON matching the requested fields. Estimate revenue as a range or "
            "label it unknown; assign a scale tier (startup, small, mid-market, large, "
            "enterprise) using comparable sources. List at most 30 competitors in the "
            "same product segment, sorted by comparable scale first and relevance second "
            "(rank 1 is closest). For each competitor list every department it is notably "
            "strong in; department tags are not exclusive. Use only these exact department "
            f"labels: {', '.join(DEPARTMENT_LABELS)}. Include source URLs when available. "
            "Avoid unsupported precise claims.\n"
            f"Company: {company_name}\nTarget department: {department}\n"
            "Return keys: company_name, department, industry, estimated_revenue, "
            "scale_tier, competitors (name, rank, rationale, strong_departments), sources."
        )
        with genai.Client(api_key=api_key) as client:
            response = client.models.generate_content(
                model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
                contents=prompt,
                config={"tools": [{"google_search": {}}]},
            )
        if not response.text:
            raise ValueError("Gemini returned no grounded competitor intelligence.")
        result = PeerIntelligence.model_validate_json(_extract_json(response.text))
        result.competitors = sorted(result.competitors, key=lambda peer: peer.rank)[:30]
        result.competitors = [
            peer.model_copy(update={"rank": index})
            for index, peer in enumerate(result.competitors, start=1)
        ]
        cache_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        logger.info("Cached peer intelligence for %s at %s", company_name, cache_path)
        return result


def _extract_json(text: str) -> str:
    """Remove a possible Markdown JSON fence from model output."""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError("Grounded peer response did not contain a JSON object.")
    json.loads(match.group(0))
    return match.group(0)
