# How the Candidate Ranker Works

This guide explains the project in everyday language: what goes in, what the
program does with it, how it ranks people, and what files it produces.

## The short version

Give the program a job-description (JD) PDF. It reads the role requirements,
researches similar companies, finds public LinkedIn profiles at those companies
through Monid, scores the profiles, and saves a shortlist and a competitor list.

The current default uses a **deterministic JD score**: the same information and
settings produce the same score. Gemini is still used to understand the JD and
research competitors, but Gemini candidate reranking is turned off. Signals are
calculated separately in Python and do not use the JD.

The ranking helps organize profiles for human review. It is not a hiring decision.

## What you provide

### Required input

- **A readable JD PDF**, supplied with `--jd`.

The PDF needs selectable text. The current reader extracts text from the PDF; it
does not run OCR on scanned pages.

### Optional command-line inputs

- `--company`: use this company name instead of the one identified in the JD.
- `--dept`: use this department instead of the one identified in the JD.
- `--top-peers`: how many researched companies to search for profiles (default: 10).
- `--top-k`: how many ranked candidates to print and include in the JSON file
  (default: 20; the candidate CSV is capped at 20).
- `--colleges`: keep candidates matching one or more named college groups or
  institutions. This is a strict filter.
- `--open-to-work`: keep only profiles marked open to work. This is a strict filter.
- `--only-signals`: rank using Signals alone, not JD relevance or competitor bonus.
- `--dry-run`: use local example profiles and peer data, and a simple local JD
  parser instead of Gemini and Monid.

`--company` is optional only when the company can be identified in the JD. If a
live run cannot identify the employer, the program asks for `--company` by
stopping with an error: company-specific competitor research needs a company to
research. If no department is identified, the program uses `Other`.

The filtering module supports additional strict filters (companies, industries,
cities, experience limits, and Signals badge) when called directly from Python.
The current command-line tool exposes college and open-to-work filters only.
Filters never silently loosen themselves if they remove everyone.

## What happens, step by step

### 1. Read and understand the JD

The program extracts the text from the PDF and sends it to Gemini. Gemini turns
the text into structured details:

- company name, role title, and department;
- must-have and nice-to-have skills;
- minimum and maximum years of experience;
- preferred locations;
- salary information and a short role summary.

If a field is not clear or is not in the JD, it may be left blank. The parser is
specifically told not to invent company or salary details. A company override
can be supplied with `--company`.

In `--dry-run` mode, a small local heuristic is used instead. It is suitable for
testing the pipeline, not for reliably understanding arbitrary JDs.

### 2. Research the employer's peer companies

For a live run, Gemini uses Google Search grounding to research the employer's
industry, estimated revenue, and scale tier (for example, startup, mid-market,
or enterprise). It then proposes up to 30 companies in the same segment, ordered
by closeness of scale and relevance. Each company can have multiple department
strengths; the strengths are not exclusive.

This step needs a company name. It is intended to keep comparisons within a
roughly similar market and company scale, rather than treating every large firm
as an equally relevant peer.

Peer results are saved in `cache/peers/` and reused when the company and
department match. A different department can require fresh research.

### 3. Search for public candidate profiles

Here, **department** means the broad job function (for example, Operations or
Marketing); the **role title** is the specific title from the JD (for example,
Head of Operations). Monid searches LinkedIn at each selected peer company using
the JD role title. Where Monid's inspected search fields support them, the
request also includes the department, skills, and preferred locations.

Companies tagged as strong in the JD's department get a higher maximum number
of requested profiles:

- up to 12 profiles per strong-department company;
- up to 4 profiles per other selected company.

So the 12 are **intended to be profiles matching the JD role at that competitor**,
not 12 random employees. The higher cap is assigned because the competitor is
strong in the role's broader department. The cap is a maximum search result
request, not a guarantee: Monid's matching determines what it returns, and some
results may not be an exact fit.

With the default 10 peers, this is a maximum requested volume of roughly 120
profiles before duplicates and actual provider results are considered. It is
not a promise that 120 distinct profiles will be returned.

The program checks Monid's endpoint input schema before building requests, so it
uses fields that the endpoint actually supports rather than assuming provider
field names. It deduplicates results by profile URL (and uses the name only when
a URL is missing).

Profiles missing important information may be enriched through Monid, up to 10
profiles by default. `MONID_MAX_ENRICH_PER_RUN` can change this limit. Searches
and enrichment are **not necessarily free**. Monid's public catalog lists the
profile-search endpoint used here as usage-priced, and the enrichment endpoint
at **$0.01 per result**. Prices can change and the search price depends on usage,
so inspect the live endpoint prices before running. Monid says new accounts
start with $1 in free credit; that can cover some initial usage, but it does not
make these endpoint runs permanently free.

The free actions are catalog discovery and endpoint inspection. The actual
search and enrichment runs are separate from those free actions and may draw
from the Monid wallet.

Raw Monid responses are cached in `cache/linkedin/` based on the endpoint and
request inputs. Repeating the same search can reuse its cached response.

### 4. Normalize profile information

Provider-specific profile fields are converted to a common structure, including:

- name, profile link, headline, and summary;
- current position and company;
- employment history, with dates where available;
- education and graduation years where available;
- skills, location, industry, and estimated years of experience;
- open-to-work status and contact fields if the provider returns them.

Employment and education entries are joined with ` | ` in the exported fields.
Information missing from a profile remains missing; the program cannot verify
facts that a profile does not contain.

### 5. Tag education and calculate Signals

Education text is checked against configured institution patterns. Matching is
grouped into labels such as IIT, IIM, NIT, IIIT, BITS, Manipal, VIT, other top
Indian institutes, and selected foreign universities. The patterns use word
and phrase boundaries to reduce accidental matches. The program also tries to
identify the highest degree and latest graduation year.

Signals describe profile depth and completeness, **not fit for this particular
JD**. The Signals score ranges from 0 to 1 and combines:

| Signal component | Share of Signals | What it measures |
|---|---:|---|
| Experience depth | 25% | Years of experience, reaching full credit at 12 years |
| Stability | 25% | Current-role tenure, reaching full credit at 48 months |
| Career progression | 20% | Number of work-history entries, reaching full credit at five roles |
| Profile completeness and contact readiness | 30% | Presence of basic profile fields, skill count, and whether email or phone is present |

Within completeness, the code gives 55% to the presence of basic profile details,
25% to the number of listed skills (up to 10), and 20% to contact information.
If the work-history dates appear inconsistent, tenure is treated as zero for the
stability part of Signals.

A `signals_badge` is set when the score is at least 0.65. Signals do not use
skills from the JD, role-title matching, industry fit, or seniority fit. Signals
contribute at most **4.5 points** to the individual total in the normal ranking.

### 6. Apply any strict filters

Requested filters remove candidates who do not meet them. Examples include a
college, company, location, experience range, or open-to-work status. A filter
does not improve a candidate's score; it only decides whether that candidate is
kept. If no one matches, the result stays empty rather than automatically
relaxing the filter.

The CLI currently provides `--colleges` and `--open-to-work`. Other filters are
available to code that calls the filtering function directly.

### 7. Calculate the JD relevance score

The score is from 0 to 100. In the current default baseline it is calculated in
Python using three parts:

| JD-fit part | Share | How the current baseline calculates it |
|---|---:|---|
| Skills | 55% | Checks whether must-have and nice-to-have skill phrases appear in the candidate's skills or profile text. If both lists exist, must-haves make up 75% of this part and nice-to-haves 25%. If only one list exists, that list is used. If the JD lists no skills, this part receives 10/10. |
| Role and industry | 30% | Compares words in the JD role title and department with words in the candidate's headline, roles, work history, summary, and industry. It also checks for the researched industry. |
| Seniority fit | 15% | Compares the candidate's years of experience with the JD's minimum and maximum. Being within the stated range gets 10/10. Being below or above it reduces the score as the gap grows. If no range is stated, it uses 5/10. |

The three parts are first scored from 0 to 10 and combined as:

`JD score out of 10 = (skills × 0.55) + (role/industry × 0.30) + (seniority × 0.15)`

That result is multiplied by 10 to give `jd_relevance_100`. Matching is based on
the profile details available to the system. The score is therefore a useful
sorting aid, not proof that someone has a skill or lacks it.

More precisely:

- **Skills:** matching must-have and nice-to-have phrases are counted against
  their respective lists. If both lists exist, the must-have match rate is
  weighted 75% and the nice-to-have match rate 25%. A skill phrase can match in
  the skills field or the profile text (headline, roles, history, summary, or
  industry). If neither skill list has entries, the skills subscore is 10/10.
- **Role and industry:** the program compares words from the JD's role title and
  department with words from the candidate's profile text. The role-word
  overlap makes up 85% of this subscore. The remaining 15% checks whether the
  researched industry phrase appears in that text. If it does not, that part
  receives half credit. If the JD has no role/department words to compare, role
  overlap defaults to 0.5.
- **Seniority:** being within the stated range gets 10/10. Below the minimum,
  the score is `max(0, 10 - 4 × (minimum - candidate years) / minimum)`.
  Above the maximum, it is `max(0, 10 - 4 × (candidate years - maximum) / maximum)`.
  (The code protects against dividing by zero.) If neither boundary is given,
  the subscore is 5/10.

The code also records matching skill highlights and simple flags, such as a
missing listed must-have skill or experience outside the JD's range.

#### Score fields in the detailed JSON

The candidate entries in the detailed JSON include these fields:

| Field | Meaning |
|---|---|
| `skill_score` | Skill-fit subscore, from 0 to 10. In the current baseline, Python calculates it from skill matches. |
| `role_domain_score` | Role and industry subscore, from 0 to 10. In the current baseline, Python calculates it from text overlap and industry matching. |
| `seniority_fit_score` | Experience-range subscore, from 0 to 10. In the current baseline, Python calculates it from the candidate's experience years and the JD's range. |
| `jd_relevance_100` | The three JD-fit subscores combined into a score from 0 to 100. |
| `matched_highlights` | Profile evidence that matched JD skills, role, or industry. This is supporting evidence, not an extra score. |
| `gaps_or_flags` | Noted gaps, such as a missing must-have skill or experience outside the JD range. These are not extra deductions beyond the JD scoring formula. |
| `signals_score` | JD-independent profile Signals, from 0 to 1. |
| `signals_badge` | `true` when `signals_score` is at least 0.65; otherwise `false`. |
| `signals_boost_100` | The Signals score converted into an added score of up to 4.5 points. |
| `individual_total_100` | `jd_relevance_100 + signals_boost_100`. |
| `competitor_bonus_100` | Added credit for matching work history at a selected peer and, when applicable, the target department. |
| `final_score_100` | `individual_total_100 + competitor_bonus_100`; used for the normal final ordering. |

`current_tenure_months`, `role_count`, `skills_count`, and `timeline_anomaly`
are supporting Signals details used to calculate or explain the Signals result.
They are not separate score bonuses. The candidate CSV contains only JD relevance
and final score; the detailed JSON contains the additional fields above.

#### Gemini reranking is preserved but off

There is an optional Gemini reranking implementation in the code, but the normal
pipeline currently turns it off to test the deterministic baseline. When enabled,
Gemini would reassess skills, role/domain fit, and seniority for each candidate.
The retained combined mode gives 45% of the JD score to Python's deterministic
score and 55% to Gemini's three subscores (27.5% skills, 11% role/domain, 16.5%
seniority). This can make a separate API request per candidate. It does **not**
calculate Signals.

### 8. Add competitor experience credit and sort

The final ranking combines:

1. `jd_relevance_100`: match to the JD, out of 100.
2. `signals_boost_100`: up to 4.5 points for profile depth and completeness.
3. `competitor_bonus_100`: experience at one of the selected peer companies.

The individual score is:

`individual_total_100 = jd_relevance_100 + signals_boost_100`

A candidate with no work experience at a selected peer receives **zero**
competitor bonus. When a peer is matched, the peer portion is worth up to 3
points and is larger for peers nearer the top of the selected peer list. An
additional 1.5 points can be added when the candidate's role at that peer
matches the target department and that peer was tagged strong in that
department.

The final score is:

`final_score_100 = individual_total_100 + competitor_bonus_100`

For the competitor part, if `n` selected peers were searched and a candidate is
matched to peer position `p` (counting the first position as zero), the peer
portion is `3 × (n - p) / n`. The extra department credit is 1.5 points when
the candidate's role at that peer matches the target department and the peer is
tagged strong in it.

Final scores are not capped at 100 because Signals and competitor points are
added to the JD score. Candidates are sorted by final score, then JD relevance,
then Signals.

`--only-signals` is a different ranking mode: it ranks on Signals alone, sets JD
relevance and competitor bonus to zero, and does not run candidate Gemini
reranking.

## Gemini and Monid usage

### Google Gemini API (`GOOGLE_API_KEY`)

In a normal live run, Gemini is used for:

1. parsing the JD PDF (one request each run);
2. researching peer companies (one request when there is no matching peer cache);
3. candidate reranking only if the optional reranking mode is enabled (currently
   disabled in the default pipeline).

JD parsing is not cached at present. Peer research is cached. Gemini usage and
charges depend on the active model, input/output size, and applicable Google
quotas/pricing. A quota error can stop the run before sourcing or export.

### Monid API (`MONID_API_KEY`)

Monid is used for LinkedIn search and, when needed, profile enrichment. Repeated
identical endpoint requests can use the local response cache. Discovery and
inspection are free; running the LinkedIn search or enrichment endpoint can
cost Monid credits. The public catalog currently lists the search endpoint as
usage-priced and profile enrichment at $0.01 per result. Check the live price
before a run because rates can change. New accounts start with $1 in free
credit, so some use may be covered by that credit, but Monid is not inherently
free for ongoing use. Google Gemini usage and Monid usage are separate.

References: [Monid LinkedIn endpoint catalog](https://monid.ai/tools/linkedin.md)
and [Monid pricing and run guide](https://monid.ai/docs/guide/how-it-works.md).

### Dry run

`--dry-run` uses checked-in sample candidates and peer intelligence plus the
local JD heuristic. It makes no Gemini or Monid API requests and is meant to
check the mechanics, not to produce live candidate results.

## Files produced

The program writes files under `outputs/` (or the folder set by
`RANKER_OUTPUT_DIR`):

- **Company CSV:** up to 20 peers, their order, rationale, and true/false columns
  indicating department strengths.
- **Candidate CSV:** up to 20 candidates, with 12 columns: rank, name, profile
  URL, headline, current company and position, employment history, education,
  skills, location, JD relevance, and final score.
- **Detailed JSON:** parsed JD, peer research, and candidate details and score
  breakdowns for the top `--top-k` result set.

CSV columns do not include every field. The JSON is the more detailed output.
Output file names are based on the company name (or another available JD label).

## Running it

From the project directory in PowerShell:

```powershell
python scripts\rank_jd.py --jd ".\path\to\job-description.pdf"
```

If the employer is not identified in the JD, supply it explicitly:

```powershell
python scripts\rank_jd.py --jd ".\path\to\job-description.pdf" --company "Example Co"
```

For an offline fixture run:

```powershell
python scripts\rank_jd.py --jd ".\path\to\job-description.pdf" --dry-run
```

The live run needs `GOOGLE_API_KEY` and `MONID_API_KEY` in `.env`. `.env.example`
is a template; the program loads `.env`. Never put API keys in the template,
source files, or shared documentation.

## Project map

- `scripts/rank_jd.py`: reads command-line options and starts the run.
- `src/ranker_pkg/pdf_parser.py`: extracts PDF text and creates structured JD details.
- `src/ranker_pkg/peer_intel.py`: researches and caches peer-company information.
- `src/ranker_pkg/linkedin_sourcer.py`: calls Monid, caches responses, and normalizes profiles.
- `src/ranker_pkg/education_signals.py`: education tags, strict filters, and Signals.
- `src/ranker_pkg/jd_scorer.py`: deterministic JD score and retained optional Gemini reranking.
- `src/ranker_pkg/pipeline.py`: runs the steps, calculates bonuses, sorts, and exports.
- `src/ranker_pkg/config.py`: department labels, institution matching patterns, and scoring weights.
- `tests/`: offline tests and example profile/peer data.
- `cache/`: local peer and raw LinkedIn response caches.
- `outputs/`: generated CSV and JSON files.

## Important limitations

- LinkedIn profiles can be incomplete or out of date; the program cannot confirm
  that every returned profile is current or factually correct.
- Role, skill, institution, and department matching are based on text and
  configured patterns. Similar language may be missed, and broad wording may
  match imperfectly.
- If the JD does not name its employer, the current live flow cannot research
  that specific employer's competitors without `--company`.
- A scanned PDF with no extractable text needs OCR before this pipeline can read it.
- Scores are prioritization signals for a recruiter. Review the underlying
  evidence and make decisions with human judgment.
