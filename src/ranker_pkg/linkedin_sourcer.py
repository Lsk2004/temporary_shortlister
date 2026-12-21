"""Live LinkedIn sourcing through Monid's documented discover/inspect/run API."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from ranker_pkg.peer_intel import Competitor

logger = logging.getLogger(__name__)

SEARCH_ENDPOINT = ("apify", "/harvestapi/linkedin-profile-search")
ENRICH_ENDPOINT = ("apify", "/dev_fusion/linkedin-profile-scraper")
CANONICAL_COLUMNS = (
    "profile_url", "full_name", "headline", "about", "current_position",
    "current_position_clean", "current_company", "all_experience", "education",
    "skills", "location_effective", "industry_clean", "total_years_clean",
    "duration", "open_to_work", "email", "mobile_number",
)


class MonidApiError(RuntimeError):
    """Raised when a Monid API request fails or returns an unusable payload."""


class MonidClient:
    """Small HTTP client for Monid's documented API."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("MONID_API_KEY", "")
        self.base_url = (base_url or os.getenv("MONID_API_BASE", "https://api.monid.ai")).rstrip("/")
        self.session = session or requests.Session()
        if not self.api_key:
            raise RuntimeError("MONID_API_KEY is required for live LinkedIn sourcing.")

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        response = self.session.post(
            f"{self.base_url}{path}",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=90,
        )
        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            detail = response.text[:1000]
            raise MonidApiError(f"Monid {path} failed ({response.status_code}): {detail}") from exc
        try:
            data = response.json()
        except requests.JSONDecodeError as exc:
            raise MonidApiError(f"Monid {path} returned non-JSON content.") from exc
        if not isinstance(data, dict):
            raise MonidApiError(f"Monid {path} returned an unexpected response type.")
        return data

    def discover(self, query: str) -> dict[str, Any]:
        """Search the endpoint catalog. Discovery is free according to Monid docs."""
        return self._post("/v1/discover", {"query": query})

    def inspect(self, provider: str, endpoint: str) -> dict[str, Any]:
        """Retrieve the live endpoint schema using Monid's inspect route."""
        return self._post("/v1/inspect", {"provider": provider, "endpoint": endpoint})

    def run(self, provider: str, endpoint: str, inputs: dict[str, Any]) -> dict[str, Any]:
        """Run an inspected Monid endpoint."""
        result = self._post(
            "/v1/run",
            {"provider": provider, "endpoint": endpoint, "input": inputs},
        )
        active_statuses = {"READY", "RUNNING", "STOPPING", "PENDING", "ACCEPTED"}
        if result.get("status") not in active_statuses:
            if result.get("status") not in (None, "COMPLETED"):
                raise MonidApiError(
                    f"Monid run ended with status {result.get('status')}: "
                    f"{result.get('providerResponse', result.get('message', ''))}"
                )
            return result
        run_id = result.get("runId")
        if not run_id:
            raise MonidApiError("Monid accepted an asynchronous run without a runId.")
        for _ in range(60):
            time.sleep(2)
            result = self._get(f"/v1/runs/{run_id}")
            if result.get("status") not in active_statuses:
                if result.get("status") != "COMPLETED":
                    raise MonidApiError(
                        f"Monid run {run_id} ended with status {result.get('status')}."
                    )
                return result
        raise MonidApiError(f"Monid run {run_id} did not finish within 120 seconds.")

    def _get(self, path: str) -> dict[str, Any]:
        response = self.session.get(
            f"{self.base_url}{path}",
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=30,
        )
        try:
            response.raise_for_status()
            data = response.json()
        except (requests.HTTPError, requests.JSONDecodeError) as exc:
            raise MonidApiError(
                f"Monid {path} failed ({response.status_code}): {response.text[:1000]}"
            ) from exc
        if not isinstance(data, dict):
            raise MonidApiError(f"Monid {path} returned an unexpected response type.")
        return data


class MonidLinkedInSourcer:
    """Search competitors, optionally enrich sparse profiles, and normalize records."""

    def __init__(
        self,
        cache_dir: str | Path = "cache/linkedin",
        *,
        client: MonidClient | None = None,
        max_enrich_per_run: int | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.client = client
        self.max_enrich_per_run = (
            int(os.getenv("MONID_MAX_ENRICH_PER_RUN", "10"))
            if max_enrich_per_run is None
            else max_enrich_per_run
        )

    def source(
        self,
        peers: list[Competitor],
        *,
        role_title: str,
        department: str,
        skills: list[str] | None = None,
        preferred_locations: list[str] | None = None,
        top_peers: int = 10,
        strong_company_cap: int = 12,
        other_company_cap: int = 4,
        fixture_path: str | Path | None = None,
        dry_run: bool = False,
    ) -> pd.DataFrame:
        """Fetch, deduplicate, optionally enrich, and normalize candidate profiles."""
        if dry_run:
            if fixture_path is None:
                fixture_path = Path(__file__).parents[2] / "tests" / "fixtures" / "candidates.json"
            fixture = json.loads(Path(fixture_path).read_text(encoding="utf-8"))
            records = _extract_records(fixture)
            return normalize_profiles(records)

        client = self.client or MonidClient()
        selected = sorted(peers, key=lambda peer: peer.rank)[: max(0, top_peers)]
        strong = [peer for peer in selected if _has_department(peer, department)]
        other = [peer for peer in selected if peer not in strong]
        endpoint_cache: dict[tuple[str, str], dict[str, Any]] = {}
        records: list[dict[str, Any]] = []

        # Inspect is authoritative: provider inputs are mapped from this schema,
        # rather than guessed from endpoint names or examples.
        client.discover("LinkedIn profile search by title, company, location, and skills")
        for peer, cap in [
            *((item, strong_company_cap) for item in strong),
            *((item, other_company_cap) for item in other),
        ]:
            endpoint = SEARCH_ENDPOINT
            if endpoint not in endpoint_cache:
                endpoint_cache[endpoint] = client.inspect(*endpoint)
            details = endpoint_cache[endpoint]
            query_inputs = _build_search_input(
                details.get("input", {}),
                company=peer.name,
                role_title=role_title,
                department=department,
                skills=skills or [],
                preferred_locations=preferred_locations or [],
                result_cap=cap,
            )
            raw = self._cached_run(client, endpoint, query_inputs)
            results = _extract_records(raw)
            records.extend(results)
            logger.info("Monid search returned %d profile records for %s", len(results), peer.name)

        deduplicated = _deduplicate(records)
        enrich_count = 0
        for record in deduplicated:
            if enrich_count >= self.max_enrich_per_run:
                break
            if _profile_is_sparse(record):
                url = _first(record, ("profile_url", "linkedin_url", "linkedinUrl", "url", "profileUrl"))
                if not url:
                    continue
                endpoint = ENRICH_ENDPOINT
                if endpoint not in endpoint_cache:
                    endpoint_cache[endpoint] = client.inspect(*endpoint)
                details = endpoint_cache[endpoint]
                enrich_input = _build_profile_input(details.get("input", {}), str(url))
                enriched = self._cached_run(client, endpoint, enrich_input)
                enriched_records = _extract_records(enriched)
                if enriched_records:
                    record.update(enriched_records[0])
                    enrich_count += 1
        return normalize_profiles(deduplicated)

    def _cached_run(
        self,
        client: MonidClient,
        endpoint: tuple[str, str],
        inputs: dict[str, Any],
    ) -> dict[str, Any]:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256(
            json.dumps([*endpoint, inputs], sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        raw = client.run(*endpoint, inputs)
        path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
        return raw


def _input_schema(input_description: Any) -> dict[str, Any]:
    if not isinstance(input_description, dict):
        return {}
    if isinstance(input_description.get("schema"), dict):
        return input_description["schema"]
    return input_description


def _input_sections(input_description: Any) -> list[tuple[str, dict[str, Any]]]:
    """Return inspected Monid path/query/body schemas, or a legacy flat schema."""
    schema = _input_schema(input_description)
    if any(key in schema for key in ("pathParams", "queryParams", "body")):
        return [
            (section, _input_schema(schema[section]))
            for section in ("pathParams", "queryParams", "body")
            if isinstance(schema.get(section), dict)
        ]
    return [("", schema)]


def _map_search_section(
    schema: dict[str, Any],
    *,
    company: str,
    role_title: str,
    department: str,
    skills: list[str],
    preferred_locations: list[str],
    result_cap: int,
) -> tuple[dict[str, Any], bool]:
    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        return {}, False
    values: dict[str, Any] = {}
    required = set(schema.get("required", []))
    has_query = False
    for name, spec in properties.items():
        if not isinstance(spec, dict):
            continue
        label = f"{name} {spec.get('title', '')} {spec.get('description', '')}"
        kind = _field_kind(label)
        value: Any = None
        if kind == "company":
            value = company
        elif kind == "role":
            value = role_title
            has_query = True
        elif kind == "department":
            value = department
        elif kind == "skills":
            value = skills
        elif kind == "query":
            value = " ".join(part for part in (role_title, department, company, *skills) if part)
            has_query = True
        elif kind == "limit":
            value = result_cap
        elif kind == "location":
            value = preferred_locations or None
        if value is not None:
            values[name] = _coerce_schema_value(value, spec)
        elif name in required:
            raise MonidApiError(
                f"Cannot safely map required Monid search input {name!r} from its inspected schema."
            )
    return values, has_query


def _build_search_input(
    input_description: Any,
    *,
    company: str,
    role_title: str,
    department: str,
    skills: list[str],
    preferred_locations: list[str],
    result_cap: int,
) -> dict[str, Any]:
    """Build only fields that exist in the exact inspected provider schema."""
    sections = _input_sections(input_description)
    if not sections or not any(section_schema.get("properties") for _, section_schema in sections):
        raise MonidApiError("Inspected LinkedIn search endpoint has no usable input properties.")
    mapped_sections: dict[str, Any] = {}
    has_query = False
    for section, section_schema in sections:
        values, section_has_query = _map_search_section(
            section_schema,
            company=company,
            role_title=role_title,
            department=department,
            skills=skills,
            preferred_locations=preferred_locations,
            result_cap=result_cap,
        )
        if values:
            mapped_sections[section] = values
        has_query = has_query or section_has_query
    if not has_query:
        raise MonidApiError("Inspected Monid search schema has no recognized query/title field.")
    if "" in mapped_sections:
        return mapped_sections[""]
    return mapped_sections


def _field_kind(label: str) -> str | None:
    compact = re.sub(r"[^a-z0-9]+", " ", _expand_camel_case(label).casefold())
    compact = re.sub(r"\b(maxresults|maxitems|companyname|employername|jobtitle|searchquery|searchterm)\b",
                     lambda match: {
                         "maxresults": "max results",
                         "maxitems": "max items",
                         "companyname": "company name",
                         "employername": "employer name",
                         "jobtitle": "job title",
                         "searchquery": "search query",
                         "searchterm": "search term",
                     }[match.group(1)],
                     compact)
    if re.search(
        r"\b(max results|results limit|result limit|max items|maximum items|limit|count)\b",
        compact,
    ):
        return "limit"
    if re.search(r"\b(company|employer|organization|organisation)\b", compact):
        return "company"
    if re.search(r"\b(job title|title|position|role)\b", compact):
        return "role"
    if re.search(r"\b(department|function)\b", compact):
        return "department"
    if re.search(r"\b(skill|keyword list|keywords|search keyword)\b", compact):
        return "skills" if re.search(r"\b(skill|skills)\b", compact) else "query"
    if re.search(r"\b(location|geography|city|country)\b", compact):
        return "location"
    if re.search(r"\b(query|search term|search query|search text)\b", compact):
        return "query"
    return None


def _expand_camel_case(value: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", value)


def _coerce_schema_value(value: Any, schema: dict[str, Any]) -> Any:
    if schema.get("type") == "array":
        return value if isinstance(value, list) else [value]
    if schema.get("type") == "integer":
        return int(value)
    if schema.get("type") == "string" and isinstance(value, list):
        return ", ".join(str(item) for item in value)
    return value


def _map_profile_section(
    schema: dict[str, Any],
    profile_url: str,
) -> tuple[dict[str, Any], bool]:
    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        return {}, False
    required = set(schema.get("required", []))
    values: dict[str, Any] = {}
    mapped = False
    for name, spec in properties.items():
        if not isinstance(spec, dict):
            continue
        label = _expand_camel_case(f"{name} {spec.get('description', '')}")
        is_url_field = bool(
            re.search(
                r"\b(profile url|linkedin url|profile link|public profile id|public identifier|handle)\b",
                label,
                flags=re.IGNORECASE,
            )
            or re.search(
                r"\b(profileurl|linkedinurl|profilelink|publicid|handle)\b",
                name,
                flags=re.IGNORECASE,
            )
        )
        if is_url_field and spec.get("type", "string") == "string":
            values[name] = profile_url
            mapped = True
        elif name in required:
            raise MonidApiError(
                f"Cannot safely map required Monid enrichment input {name!r} from its inspected schema."
            )
    return values, mapped


def _build_profile_input(input_description: Any, profile_url: str) -> dict[str, Any]:
    """Map a profile URL only to a URL/handle field present in the inspected schema."""
    sections = _input_sections(input_description)
    if not sections or not any(section_schema.get("properties") for _, section_schema in sections):
        raise MonidApiError("Inspected LinkedIn enrichment endpoint has no usable input properties.")
    values: dict[str, Any] = {}
    mapped = False
    for section, section_schema in sections:
        section_values, section_mapped = _map_profile_section(section_schema, profile_url)
        if section_values:
            values[section] = section_values
        mapped = mapped or section_mapped
    if not mapped:
        raise MonidApiError("Inspected Monid enrichment schema has no recognized profile URL field.")
    if "" in values:
        return values[""]
    return values


def _extract_records(payload: Any) -> list[dict[str, Any]]:
    """Find profile records in known Monid/provider response wrappers."""
    if isinstance(payload, list):
        if all(isinstance(item, dict) for item in payload):
            return payload
        return [record for item in payload for record in _extract_records(item)]
    if not isinstance(payload, dict):
        return []
    profile_keys = {
        "profile_url", "linkedin_url", "linkedinUrl", "profileUrl", "full_name",
        "fullName", "firstName", "headline", "currentPosition", "experience",
    }
    if any(key in payload for key in profile_keys):
        return [payload]
    for key in (
        "output", "providerResponse", "data", "results", "items", "profiles",
        "people", "result", "response", "body",
    ):
        if key in payload:
            found = _extract_records(payload[key])
            if found:
                return found
    for value in payload.values():
        if isinstance(value, (dict, list)):
            found = _extract_records(value)
            if found:
                return found
    return []


def normalize_profiles(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Normalize provider-specific LinkedIn profile fields into the canonical schema."""
    rows = [_normalize_profile(record) for record in _deduplicate(records)]
    return pd.DataFrame(rows, columns=CANONICAL_COLUMNS)


def _normalize_profile(record: dict[str, Any]) -> dict[str, Any]:
    experience = _first(record, ("experience", "positions", "workExperience", "work_experience", "experiences"))
    education = _first(record, ("education", "educations", "educationHistory"))
    current_position = _first(
        record, ("current_position", "currentPosition", "current_role", "position", "headline")
    )
    current_company = _first(
        record, ("current_company", "currentCompany", "company", "companyName", "employer")
    )
    if isinstance(experience, list):
        current = next(
            (
                item for item in experience if isinstance(item, dict)
                and (item.get("isCurrent") or item.get("current") or item.get("endDate") in (None, "", "Present"))
            ),
            None,
        )
        if current:
            current_position = _first(current, ("title", "position", "role", "jobTitle")) or current_position
            current_company = _first(
                current, ("companyName", "company", "organization", "employer")
            ) or current_company
    experience_text = [_format_experience(item) for item in experience] if isinstance(experience, list) else []
    education_text = [_format_education(item) for item in education] if isinstance(education, list) else []
    skill_items = _first(record, ("skills", "skillList", "skill_names")) or []
    if isinstance(skill_items, str):
        skill_items = re.split(r"[,;|]", skill_items)
    location = _first(record, ("location_effective", "location", "geoLocation", "geo_location"))
    about = _first(record, ("about", "summary", "description", "bio"))
    tenure = _first(record, ("duration", "currentTenure", "tenure"))
    years = _first(record, ("total_years_clean", "totalExperienceYears", "yearsOfExperience", "totalYearsExperience"))
    if years is None:
        years = _estimate_experience_years(experience if isinstance(experience, list) else [])
    return {
        "profile_url": _as_text(_first(record, ("profile_url", "linkedin_url", "linkedinUrl", "url", "profileUrl"))),
        "full_name": _as_text(_first(record, ("full_name", "fullName", "name", "displayName"))),
        "headline": _as_text(_first(record, ("headline", "occupation", "title"))),
        "about": _as_text(about),
        "current_position": _as_text(current_position),
        "current_position_clean": _as_text(current_position),
        "current_company": _as_text(current_company),
        "all_experience": " | ".join(part for part in experience_text if part),
        "education": " | ".join(part for part in education_text if part),
        "skills": ", ".join(str(skill).strip() for skill in skill_items if str(skill).strip())
        if isinstance(skill_items, list) else _as_text(skill_items),
        "location_effective": _as_text(location),
        "industry_clean": _as_text(_first(record, ("industry_clean", "industry", "industries"))),
        "total_years_clean": _as_float(years),
        "duration": _as_text(tenure),
        "open_to_work": _as_bool(_first(record, ("open_to_work", "openToWork", "open_to_work_status"))),
        "email": _as_text(_first(record, ("email", "emailAddress", "workEmail"))),
        "mobile_number": _as_text(_first(record, ("mobile_number", "phone", "phoneNumber", "mobile"))),
    }


def _format_experience(item: Any) -> str:
    if isinstance(item, str):
        return item.strip()
    if not isinstance(item, dict):
        return ""
    title = _first(item, ("title", "position", "role", "jobTitle"))
    company = _first(item, ("companyName", "company", "organization", "employer"))
    start = _first(item, ("startDate", "start_date", "from"))
    end = _first(item, ("endDate", "end_date", "to")) or ("Present" if item.get("isCurrent") else "")
    dates = f"[{_date_text(start)} - {_date_text(end)}]" if start or end else ""
    return " ".join(part for part in (str(title or ""), f"at {company}" if company else "", dates) if part)


def _format_education(item: Any) -> str:
    if isinstance(item, str):
        return item.strip()
    if not isinstance(item, dict):
        return ""
    school = _first(item, ("schoolName", "school", "institution", "name"))
    degree = _first(item, ("degreeName", "degree", "fieldOfStudy", "field_of_study"))
    start = _first(item, ("startDate", "start_date", "from"))
    end = _first(item, ("endDate", "end_date", "to", "graduationYear"))
    dates = f"[{_date_text(start)} - {_date_text(end)}]" if start or end else ""
    return " ".join(part for part in (str(school or ""), str(degree or ""), dates) if part)


def _date_text(value: Any) -> str:
    if isinstance(value, dict):
        return " ".join(str(value.get(key, "")) for key in ("year", "month") if value.get(key))
    return str(value or "")


def _estimate_experience_years(experience: list[Any]) -> float:
    years: list[int] = []
    for item in experience:
        if not isinstance(item, dict):
            continue
        for key in ("startDate", "start_date"):
            date = item.get(key)
            candidate = date.get("year") if isinstance(date, dict) else None
            candidate = candidate or (re.search(r"\b(19|20)\d{2}\b", str(date or "")) or [None])[0]
            if candidate and str(candidate).isdigit():
                years.append(int(candidate))
                break
    return float(max(0, __import__("datetime").datetime.now().year - min(years))) if years else 0.0


def _profile_is_sparse(record: dict[str, Any]) -> bool:
    return not all(
        _first(record, keys)
        for keys in (
            ("experience", "positions", "workExperience", "work_experience"),
            ("education", "educations"),
            ("skills", "skillList"),
        )
    )


def _deduplicate(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: dict[str, dict[str, Any]] = {}
    for record in records:
        url = _first(record, ("profile_url", "linkedin_url", "linkedinUrl", "url", "profileUrl"))
        key = re.sub(r"[/#?]+$", "", str(url or "")).casefold()
        if not key:
            key = str(_first(record, ("full_name", "fullName", "name")) or "").casefold()
        if key:
            unique.setdefault(key, record)
    return list(unique.values())


def _first(record: Any, keys: tuple[str, ...]) -> Any:
    if not isinstance(record, dict):
        return None
    for key in keys:
        value = record.get(key)
        if value not in (None, "", [], {}):
            return value
    return None


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value).strip()


def _as_float(value: Any) -> float:
    try:
        if isinstance(value, str):
            match = re.search(r"\d+(?:\.\d+)?", value)
            return float(match.group()) if match else 0.0
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().casefold() in {"true", "yes", "1", "open to work"}
    return bool(value)


def _has_department(peer: Competitor, department: str) -> bool:
    return any(department.casefold() == label.casefold() for label in peer.strong_departments)
