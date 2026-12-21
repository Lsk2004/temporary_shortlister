"""PDF extraction and structured job-description parsing."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

from pydantic import BaseModel, Field
from pypdf import PdfReader

from ranker_pkg.config import ROLE_KEYWORDS

logger = logging.getLogger(__name__)


class JDDetails(BaseModel):
    """Fields extracted from a job description."""

    company_name: str = ""
    role_title: str = ""
    department: str = ""
    must_have_skills: list[str] = Field(default_factory=list)
    nice_to_have_skills: list[str] = Field(default_factory=list)
    min_exp_years: float | None = None
    max_exp_years: float | None = None
    preferred_locations: list[str] = Field(default_factory=list)
    salary_info: str = ""
    role_summary: str = ""


def extract_pdf_text(pdf_path: str | Path) -> str:
    """Extract text from a text-based PDF, raising a useful error when empty."""
    path = Path(pdf_path)
    reader = PdfReader(str(path))
    text = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
    if not text:
        raise ValueError(f"No extractable text found in JD PDF: {path}")
    return text


def _guess_department(text: str) -> str:
    lowered = text.casefold()
    matches = [
        (sum(keyword in lowered for keyword in keywords), department)
        for department, keywords in ROLE_KEYWORDS.items()
    ]
    return max(matches, default=(0, "Other"))[1] if max(matches, default=(0, ""))[0] else "Other"


def parse_jd_text(text: str, *, offline: bool = False) -> JDDetails:
    """Parse JD text with Gemini; use a clearly limited heuristic in offline mode."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if offline or not api_key:
        if not offline:
            raise RuntimeError("GOOGLE_API_KEY is required to parse a JD with Gemini.")
        lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines() if line.strip()]
        title = next((line for line in lines if len(line) < 100), "")
        known_skills = (
            "Python", "SQL", "Java", "AWS", "Azure", "GCP", "React", "Kubernetes",
            "machine learning", "data analysis", "salesforce", "product management",
        )
        skills = [skill for skill in known_skills if skill.casefold() in text.casefold()]
        return JDDetails(
            role_title=title,
            department=_guess_department(text),
            must_have_skills=skills,
            role_summary=text[:500],
        )

    from google import genai
    from google.genai import types

    with genai.Client(api_key=api_key) as client:
        response = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            contents=(
                "Extract the requested structured job-description fields from the text. "
                "Use empty strings/lists and null experience bounds when not stated. "
                "Do not infer company or salary details.\n\n"
                f"JOB DESCRIPTION:\n{text}"
            ),
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=JDDetails,
            ),
        )
    if not response.text:
        raise ValueError("Gemini returned no structured JD content.")
    return JDDetails.model_validate_json(response.text)


def parse_jd_pdf(pdf_path: str | Path, *, offline: bool = False) -> JDDetails:
    """Extract and parse a JD PDF."""
    return parse_jd_text(extract_pdf_text(pdf_path), offline=offline)
