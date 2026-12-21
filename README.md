# Competitor-aware candidate ranker

A modular Python pipeline that parses a job-description PDF, researches comparable
competitors, sources current public LinkedIn profiles through Monid, applies optional
strict filters, and ranks candidates using JD relevance, orthogonal profile Signals,
and a bounded competitor/department bonus.

For an easy-language walkthrough of every step, the score factors, API usage,
outputs, and limitations, see [How the Candidate Ranker Works](docs/PIPELINE_GUIDE.md).

## Setup

Use Python 3.10 or newer:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

Set `GOOGLE_API_KEY` for Gemini JD parsing and grounded peer research. Candidate
Gemini reranking remains in the code but is disabled for the current deterministic
baseline. Set `MONID_API_KEY` for live profile searches. Monid endpoint calls are
usage-priced; check the inspected endpoint price and your workspace balance before
running live searches. `MONID_MAX_ENRICH_PER_RUN` limits profile enrichment calls.

## Run

```powershell
python scripts\rank_jd.py --jd path\to\job-description.pdf --company "Example Co" --dept Engineering
```

Optional strict filters and ranking modes:

```powershell
python scripts\rank_jd.py --jd path\to\job-description.pdf --top-peers 8 --top-k 20 --colleges IIT,IIM --open-to-work
python scripts\rank_jd.py --jd path\to\job-description.pdf --dry-run
python scripts\rank_jd.py --jd path\to\job-description.pdf --dry-run --only-signals
```

`--dry-run` uses checked-in sample candidate/peer fixtures and local JD parsing; it
does not call Gemini or Monid. Provide a readable PDF, or test parsing independently
with `ranker_pkg.pdf_parser`.

## What happens for a JD PDF

1. `pypdf` extracts text and Gemini parses the company, role, department, required
   and preferred skills, experience range, locations, salary, and role summary.
2. Gemini with Google Search grounding researches industry, estimated revenue and
   scale tier, then ranks up to 30 comparable competitors. Peer results are cached.
3. Monid searches LinkedIn for matching roles at those peers. Companies marked
   strong in the JD department get a higher per-company search cap. The client
   inspects each Monid endpoint schema before building search/enrichment inputs;
   sparse profiles may be enriched up to `MONID_MAX_ENRICH_PER_RUN`.
4. Profiles are deduplicated and normalized, then optional hard filters are applied.
   Filters are never automatically relaxed.
5. Candidates are sorted by JD relevance, Signals, and the peer/department bonus.
   See [Ranking semantics](#ranking-semantics) for how those components differ.

## Output files

The CLI prints a peer scale summary and the ranked candidates, then writes three
files under `outputs/`:

- `<company>_top20_companies.csv`: up to 20 competitors, with `rank`, `company_name`,
  `rationale`, and boolean strength columns: `strong_engineering`,
  `strong_data_analytics`, `strong_product`, `strong_design`, `strong_sales`,
  `strong_marketing`, `strong_finance`, `strong_human_resources`,
  `strong_operations`, and `strong_legal`.
- `<company>_top20_candidates.csv`: up to 20 people in final-score order, with exactly
  12 columns: `rank`, `full_name`, `profile_url`, `headline`, `current_company`,
  `current_position_clean`, `all_experience`, `education`, `skills`,
  `location_effective`, `jd_relevance_100`, and `final_score_100`. Employment history
  and education are pipe-delimited.
- `<company>_ranked.json`: job details, peer intelligence, and the full candidate
  result set selected by `--top-k`, including score breakdowns and profile fields.

The default `--top-k` is 20. A strict filter can produce fewer than 20 matches.
`--top-peers` controls how many of the researched competitors are queried for people;
the company CSV still lists the top 20 researched peers when available.

Raw Monid run responses and peer intelligence are cached under `cache/linkedin/` and
`cache/peers/`; keep these directories private because profile data may contain
personal information.

## Monid request and schema handling

The client uses Monid's documented `POST /v1/inspect` and `POST /v1/run` API. It
inspects the selected LinkedIn search/enrichment endpoint before constructing
provider inputs. Field names are mapped only to properties present in that live
schema; unsupported required inputs raise an explicit error. The search response
normalizer accepts documented profile records plus common wrapper/property variants
and retains raw response JSON in the local cache.

## Ranking semantics

- `jd_relevance_100` uses role/title, must-have and nice-to-have skills, industry,
  and experience-band fit. It excludes Signals and contact readiness. The current
  baseline uses the deterministic scorer only; optional Gemini reranking code and its
  55% blended-score contribution are retained but disabled.
- `signals_score` (0–1) uses experience depth, non-anomalous tenure, role history,
  and profile completeness/contact readiness. `signals_boost_100` is at most 4.5.
- `individual_total_100` is JD relevance plus the Signals booster.
- `competitor_bonus_100` is zero outside the selected peer set; higher-ranked peers
  receive a larger bonus, with an additional premium for target-department work at
  a peer strong in that department.
- `final_score_100` is the individual total plus competitor bonus.
- `--only-signals` ranks only Signals (0–100) and disables JD and competitor scoring.
- Explicit filters are hard filters: no filter is auto-relaxed when it produces no
  matches.

This tool supports sourcing and prioritization, not automated hiring decisions.
Review profile data and scoring evidence with human judgment.

## Function and class reference

This section is a quick guide to the main Python functions and methods, grouped
by file. Names beginning with `_` are internal helpers used by the functions
around them.

### `scripts/rank_jd.py`

| Function | What it does |
|---|---|
| `build_parser()` | Defines the CLI options, such as the JD path, peer count, filters, and dry-run mode. |
| `main(argv=None)` | Loads settings, runs the pipeline, exports files, and prints a summary. |

### `src/ranker_pkg/pdf_parser.py`

| Function or class | What it does |
|---|---|
| `JDDetails` | Data model for the fields extracted from a JD. |
| `extract_pdf_text(pdf_path)` | Extracts selectable text from the PDF; it does not OCR scanned pages. |
| `_guess_department(text)` | Guesses a department from configured keywords; used by offline parsing. |
| `parse_jd_text(text, offline=False)` | Turns JD text into structured details with Gemini, or a basic heuristic in offline mode. |
| `parse_jd_pdf(pdf_path, offline=False)` | Extracts PDF text, then sends it to the JD parser. |

### `src/ranker_pkg/peer_intel.py`

| Function or class | What it does |
|---|---|
| `Competitor` | Data model for one peer company, its rank, rationale, and strong departments. |
| `PeerIntelligence` | Data model for the target company, industry, scale, sources, and peer list. |
| `slugify(value)` | Makes a company name suitable for a cache filename. |
| `CompanyPeerIntelligence` | Manages grounded competitor research and its local cache. |
| `CompanyPeerIntelligence.__init__(cache_dir)` | Sets the peer-cache folder. |
| `CompanyPeerIntelligence.get(company_name, department, refresh=False)` | Reuses matching cached research or asks Gemini to research peers and saves the result. |
| `_extract_json(text)` | Extracts and checks a JSON object in Gemini's response. |

### `src/ranker_pkg/linkedin_sourcer.py`

| Function or class | What it does |
|---|---|
| `MonidApiError` | Error type for Monid request or response problems. |
| `MonidClient` | Sends requests to Monid's API. |
| `MonidClient.__init__(...)` | Sets up the API key, base URL, and HTTP session. |
| `MonidClient._post(path, payload)` | Sends a POST request and checks the response. |
| `MonidClient.discover(query)` | Finds a suitable Monid endpoint. |
| `MonidClient.inspect(provider, endpoint)` | Gets an endpoint's supported input schema. |
| `MonidClient.run(provider, endpoint, inputs)` | Runs an endpoint and waits for asynchronous results when needed. |
| `MonidClient._get(path)` | Sends a GET request, including while checking an asynchronous run. |
| `MonidLinkedInSourcer` | Searches peer companies, optionally enriches profiles, caches responses, and normalizes results. |
| `MonidLinkedInSourcer.__init__(...)` | Sets its cache folder, client, and enrichment limit. |
| `MonidLinkedInSourcer.source(...)` | Searches selected peers for the JD role, enriches some sparse profiles, and returns normalized records. |
| `MonidLinkedInSourcer._cached_run(...)` | Reuses a saved response for an identical request, or runs and saves it. |
| `_input_schema(input_description)` | Unwraps the schema format returned by Monid. |
| `_input_sections(input_description)` | Finds the schema's body, query, and path sections. |
| `_map_search_section(...)` | Maps company, role, skills, location, and result limit to supported search fields. |
| `_build_search_input(...)` | Builds the complete search request from the inspected schema. |
| `_field_kind(label)` | Identifies whether a field represents a company, role, skill, location, query, or limit. |
| `_expand_camel_case(value)` | Adds spaces to camelCase names so they can be classified. |
| `_coerce_schema_value(value, schema)` | Formats a value to match the type expected by the endpoint. |
| `_map_profile_section(schema, profile_url)` | Maps a profile URL to a supported enrichment input field. |
| `_build_profile_input(input_description, profile_url)` | Builds the enrichment request from the inspected schema. |
| `_extract_records(payload)` | Finds profile records inside Monid's response wrappers. |
| `normalize_profiles(records)` | Deduplicates profiles and returns them as a DataFrame with standard columns. |
| `_normalize_profile(record)` | Converts one provider-specific profile into the standard fields. |
| `_format_experience(item)` | Formats one work-history entry, including dates where available. |
| `_format_education(item)` | Formats one education entry, including dates where available. |
| `_date_text(value)` | Converts a date value into text. |
| `_estimate_experience_years(experience)` | Estimates experience years from work-history start dates if needed. |
| `_profile_is_sparse(record)` | Checks whether key work history, education, or skills are missing. |
| `_deduplicate(records)` | Removes duplicate profiles, usually using profile URLs. |
| `_first(record, keys)` | Returns the first available value from a list of possible provider field names. |
| `_as_text(value)`, `_as_float(value)`, `_as_bool(value)` | Convert provider values into consistent text, number, or boolean forms. |
| `_has_department(peer, department)` | Checks whether the peer is marked strong in the target department. |

### `src/ranker_pkg/education_signals.py`

| Function | What it does |
|---|---|
| `tag_education(frame)` | Adds college group, matched institution, degree, and graduation-year tags. |
| `_tag_education_text(text)` | Identifies institutions, degree level, and the latest year from one education string. |
| `strict_filter_candidates(frame, ...)` | Applies requested filters as hard requirements; it never relaxes them. |
| `_column_contains_any(frame, columns, values)` | Checks whether selected profile fields contain any requested filter value. |
| `_phrase_match(value, text)` | Matches a phrase with word boundaries to avoid partial-word matches. |
| `_matches_college_filter(groups, matches, requested)` | Checks college filters against detected groups and institutions. |
| `_normalize_institution(value)` | Standardizes institution names and aliases before comparing them. |
| `add_signals(frame)` | Adds Signals fields to all candidates. |
| `_signals_for_row(row)` | Calculates one person's Signals score and badge from experience, tenure, progression, and completeness. |
| `_tenure_months(duration, experience)` | Gets current-role tenure from a duration or work-history dates. |
| `_timeline_has_anomaly(experience)` | Flags inconsistent or future work-history dates. |
| `_text(value)` and `_number(value)` | Safely convert values used by filters and scoring. |

### `src/ranker_pkg/jd_scorer.py`

| Function or class | What it does |
|---|---|
| `CandidateLLMScore` | Defines the three optional Gemini score fields and their valid range. |
| `score_candidates(candidates, jd, ...)` | Adds JD relevance scores and evidence; deterministic scoring is the default. |
| `_deterministic_subscores(row, jd, industry_context)` | Calculates skill, role/industry, and seniority subscores with code-based matching. |
| `_llm_rerank(row, jd, industry_context, deterministic)` | Optional Gemini reassessment of JD fit; retained but disabled by default. |
| `_seniority_score(years, minimum, maximum)` | Scores how candidate experience compares with the JD's experience range. |
| `_contains_phrase(text, phrase)` | Checks for a phrase using word boundaries. |
| `_tokens(text)` | Turns text into lowercase word tokens for role-overlap matching. |
| `_unique(values)` | Removes blank and duplicate skill entries while preserving their order. |
| `_number(value)` | Converts a value to a number, using zero if it cannot be converted. |

### `src/ranker_pkg/pipeline.py`

| Function or class | What it does |
|---|---|
| `PipelineResult` | Holds the parsed JD, peer research, and ranked candidates. |
| `calculate_competitor_bonus(candidate, peers, department, ...)` | Calculates the peer-rank bonus and any strong-department role bonus. |
| `run_pipeline(jd_path, ...)` | Coordinates JD parsing, peer research, sourcing, filters, scoring, and sorting. |
| `export_results(result, output_dir)` | Writes the company CSV, candidate CSV, and detailed JSON. |
| `_phrase_present(text, phrase)` | Checks whether a peer company name appears as a complete phrase. |
| `_role_matches_department(text, department)` | Checks whether a role description contains configured keywords for the target function. |

### `src/ranker_pkg/config.py`

This file has no functions. It stores role keywords, scoring weights, department
labels, and institution-matching patterns.

### `tests/test_scoring.py`

| Test function | What it checks |
|---|---|
| `test_college_disambiguation_uses_phrases_and_avoids_mit_collision()` | Institution matching avoids common acronym collisions. |
| `test_monid_inputs_follow_inspected_camel_case_schema()` | Search and enrichment inputs follow the inspected schema, including camelCase fields. |
| `test_monid_inputs_follow_documented_path_query_body_wrapper()` | Inputs are placed in the correct request sections. |
| `test_gemini_clients_stay_open_for_each_request()` | Gemini clients remain available while their requests run. |
| `test_strict_college_filter_can_match_a_specific_campus_without_relaxing()` | Campus filters are strict and are not loosened. |
| `test_signals_attributes_do_not_change_jd_relevance()` | Signals and JD relevance remain separate scores. |
| `test_deterministic_baseline_uses_only_deterministic_jd_score()` | The default score path does not call Gemini reranking. |
| `test_candidate_outside_top_competitors_gets_zero_bonus()` | A candidate outside the selected peers receives no peer bonus. |
| `test_competitor_bonus_is_rank_weighted_with_department_premium()` | Peer rank and department strength affect the bonus as intended. |
| `test_exports_top20_company_strengths_and_12_column_candidate_shortlist()` | The company and candidate CSVs have the expected row and column limits. |

## Tests

```powershell
pytest
```
