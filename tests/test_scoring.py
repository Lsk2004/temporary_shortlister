from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from ranker_pkg.education_signals import add_signals, strict_filter_candidates, tag_education
from ranker_pkg.jd_scorer import _llm_rerank, score_candidates
from ranker_pkg.linkedin_sourcer import _build_profile_input, _build_search_input
from ranker_pkg.pdf_parser import JDDetails
from ranker_pkg.peer_intel import CompanyPeerIntelligence, Competitor, PeerIntelligence
from ranker_pkg.pipeline import PipelineResult, calculate_competitor_bonus, export_results


def test_college_disambiguation_uses_phrases_and_avoids_mit_collision() -> None:
    frame = pd.DataFrame(
        {
            "education": [
                "Indian Institute of Technology Bombay, B.Tech [2018]",
                "Manipal Institute of Technology (MIT), B.E. [2021]",
                "Massachusetts Institute of Technology, M.S. [2022]",
                "MIT, M.S. [2022]",
                "Vellore Institute of Technology Chennai, B.Tech [2020]",
            ]
        }
    )

    tagged = tag_education(frame)

    assert tagged.loc[0, "college_groups"] == ["IIT"]
    assert tagged.loc[1, "college_groups"] == ["Manipal"]
    assert tagged.loc[2, "college_groups"] == ["Foreign Universities"]
    assert tagged.loc[3, "college_groups"] == ["Foreign Universities"]
    assert tagged.loc[4, "college_groups"] == ["VIT"]
    assert tagged.loc[1, "latest_grad_year"] == 2021


def test_monid_inputs_follow_inspected_camel_case_schema() -> None:
    search_input = _build_search_input(
        {
            "type": "object",
            "properties": {
                "companyName": {"type": "string"},
                "jobTitle": {"type": "string"},
                "maxResults": {"type": "integer"},
                "location": {"type": "string"},
            },
            "required": ["companyName", "jobTitle"],
        },
        company="Acme",
        role_title="Software Engineer",
        department="Engineering",
        skills=["Python"],
        preferred_locations=["Bengaluru"],
        result_cap=7,
    )
    profile_input = _build_profile_input(
        {
            "type": "object",
            "properties": {"profileUrl": {"type": "string"}},
            "required": ["profileUrl"],
        },
        "https://linkedin.com/in/person",
    )

    assert search_input == {
        "companyName": "Acme",
        "jobTitle": "Software Engineer",
        "maxResults": 7,
        "location": "Bengaluru",
    }
    assert profile_input == {"profileUrl": "https://linkedin.com/in/person"}


def test_monid_inputs_follow_documented_path_query_body_wrapper() -> None:
    search_input = _build_search_input(
        {
            "body": {
                "type": "object",
                "properties": {
                    "companyName": {"type": "string"},
                    "jobTitle": {"type": "string"},
                    "maxResults": {"type": "integer"},
                },
                "required": ["companyName", "jobTitle"],
            },
            "queryParams": {"type": "object", "properties": {}},
            "pathParams": {"type": "object", "properties": {}},
            "bodyType": "json",
        },
        company="Acme",
        role_title="Software Engineer",
        department="Engineering",
        skills=["Python"],
        preferred_locations=[],
        result_cap=6,
    )
    profile_input = _build_profile_input(
        {
            "body": {
                "type": "object",
                "properties": {
                    "profileUrl": {
                        "type": "string",
                        "description": "LinkedIn profile URL to enrich",
                    }
                },
                "required": ["profileUrl"],
            },
            "bodyType": "json",
        },
        "https://linkedin.com/in/person",
    )

    assert search_input == {
        "body": {"companyName": "Acme", "jobTitle": "Software Engineer", "maxResults": 6}
    }
    assert profile_input == {
        "body": {"profileUrl": "https://linkedin.com/in/person"}
    }


def test_gemini_clients_stay_open_for_each_request(monkeypatch, tmp_path: Path) -> None:
    from google import genai

    states: list[dict[str, object]] = []

    class FakeModels:
        def __init__(self, state: dict[str, object], response_text: str) -> None:
            self.state = state
            self.response_text = response_text

        def generate_content(self, **_kwargs):
            assert not self.state["closed"]
            return SimpleNamespace(text=self.response_text)

    class FakeClient:
        response_text = ""

        def __init__(self, **_kwargs) -> None:
            self.state: dict[str, object] = {"closed": False}
            states.append(self.state)
            self.models = FakeModels(self.state, self.response_text)

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            self.state["closed"] = True

        def __del__(self) -> None:
            self.state["closed"] = True

    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setattr(genai, "Client", FakeClient)
    FakeClient.response_text = json.dumps(
        {"company_name": "Acme", "department": "Operations", "competitors": []}
    )
    peer_result = CompanyPeerIntelligence(tmp_path).get("Acme", "Operations")
    assert peer_result.company_name == "Acme"

    FakeClient.response_text = json.dumps(
        {"skill_score": 8, "role_domain_score": 7, "seniority_fit_score": 6}
    )
    reranked = _llm_rerank(
        pd.Series({"full_name": "Candidate", "skills": "Operations"}),
        JDDetails(company_name="Acme", role_title="Operations Manager"),
        "",
        {"matched_highlights": [], "gaps_or_flags": []},
    )

    assert reranked == {
        "skill_score": 8.0,
        "role_domain_score": 7.0,
        "seniority_fit_score": 6.0,
    }
    assert len(states) == 2
    assert all(state["closed"] for state in states)


def test_strict_college_filter_can_match_a_specific_campus_without_relaxing() -> None:
    candidates = pd.DataFrame(
        {
            "education": [
                "Indian Institute of Technology Bombay, B.Tech",
                "Indian Institute of Technology Delhi, B.Tech",
            ]
        }
    )

    filtered = strict_filter_candidates(candidates, colleges=["IIT Bombay"])
    no_matches = strict_filter_candidates(candidates, colleges=["Harvard"])

    assert filtered.index.tolist() == [0]
    assert no_matches.empty


def test_signals_attributes_do_not_change_jd_relevance() -> None:
    jd = JDDetails(
        role_title="Software Engineer",
        department="Engineering",
        must_have_skills=["Python"],
        min_exp_years=5,
        max_exp_years=10,
    )
    profiles = pd.DataFrame(
        [
            {
                "profile_url": "https://linkedin.com/in/person",
                "headline": "Software Engineer",
                "current_position": "Software Engineer",
                "current_company": "Example Co",
                "all_experience": "Software Engineer at Example Co [2021 - Present]",
                "education": "",
                "skills": "Python, SQL",
                "total_years_clean": 7,
                "duration": "3 yrs",
                "email": "",
                "mobile_number": "",
            },
            {
                "profile_url": "https://linkedin.com/in/person",
                "headline": "Software Engineer",
                "current_position": "Software Engineer",
                "current_company": "Example Co",
                "all_experience": "Software Engineer at Example Co [2021 - Present]",
                "education": "",
                "skills": "Python, SQL",
                "total_years_clean": 7,
                "duration": "3 yrs",
                "email": "person@example.invalid",
                "mobile_number": "+10000000000",
            },
        ]
    )

    signaled = add_signals(profiles)
    scored = score_candidates(signaled, jd, use_llm=False)

    assert scored.loc[0, "signals_score"] < scored.loc[1, "signals_score"]
    assert scored.loc[0, "jd_relevance_100"] == scored.loc[1, "jd_relevance_100"]


def test_deterministic_baseline_uses_only_deterministic_jd_score(monkeypatch) -> None:
    import ranker_pkg.jd_scorer as jd_scorer

    def unexpected_rerank(*args, **kwargs):
        raise AssertionError("Gemini reranking should be disabled for the baseline.")

    monkeypatch.setattr(jd_scorer, "_llm_rerank", unexpected_rerank)
    jd = JDDetails(
        role_title="Software Engineer",
        department="Engineering",
        must_have_skills=["Python"],
        min_exp_years=5,
        max_exp_years=10,
    )
    profiles = pd.DataFrame(
        [
            {
                "headline": "Software Engineer",
                "current_position": "Software Engineer",
                "skills": "Python, SQL",
                "total_years_clean": 7,
            }
        ]
    )

    scored = score_candidates(profiles, jd)

    assert scored.loc[0, "jd_relevance_100"] == 89.25


def test_candidate_outside_top_competitors_gets_zero_bonus() -> None:
    peers = [Competitor(name="Acme Systems", rank=1, strong_departments=["Engineering"])]

    bonus = calculate_competitor_bonus(
        {
            "current_company": "Unrelated Company",
            "all_experience": "Developer at Another Employer",
            "current_position": "Software Engineer",
        },
        peers,
        "Engineering",
    )

    assert bonus == 0.0


def test_competitor_bonus_is_rank_weighted_with_department_premium() -> None:
    peers = [
        Competitor(name="Acme Systems", rank=1, strong_departments=["Engineering"]),
        Competitor(name="Globex Analytics", rank=2, strong_departments=["Data & Analytics"]),
    ]

    top_peer_bonus = calculate_competitor_bonus(
        {"current_company": "Acme Systems", "current_position": "Software Engineer"},
        peers,
        "Engineering",
    )
    next_peer_bonus = calculate_competitor_bonus(
        {"current_company": "Globex Analytics", "current_position": "Data Analyst"},
        peers,
        "Engineering",
    )

    assert top_peer_bonus == 4.5
    assert next_peer_bonus == 1.5


def test_exports_top20_company_strengths_and_12_column_candidate_shortlist(tmp_path: Path) -> None:
    candidates = pd.DataFrame(
        [
            {
                "full_name": f"Candidate {index}",
                "profile_url": f"https://linkedin.com/in/candidate-{index}",
                "headline": "Software Engineer",
                "current_company": "Example Co",
                "current_position_clean": "Software Engineer",
                "all_experience": "Software Engineer at Example Co [2020 - Present]",
                "education": "IIT Bombay [2016 - 2020]",
                "skills": "Python, SQL",
                "location_effective": "Bengaluru",
                "jd_relevance_100": 100 - index,
                "final_score_100": 100 - index,
            }
            for index in range(21)
        ]
    )
    competitors = [
        Competitor(
            name=f"Peer {index}",
            rank=index,
            strong_departments=["Marketing"] if index == 1 else ["Engineering"],
            rationale=f"Peer rationale {index}",
        )
        for index in range(1, 23)
    ]
    result = PipelineResult(
        candidates=candidates,
        jd=JDDetails(company_name="Example Co"),
        peers=PeerIntelligence(
            company_name="Example Co",
            department="Engineering",
            competitors=competitors,
        ),
    )

    companies_csv, candidates_csv, detailed_json = export_results(result, tmp_path)
    company_frame = pd.read_csv(companies_csv)
    candidate_frame = pd.read_csv(candidates_csv)

    assert len(company_frame) == 20
    assert "strong_marketing" in company_frame.columns
    assert company_frame.loc[0, "strong_marketing"]
    assert len(candidate_frame) == 20
    assert len(candidate_frame.columns) == 12
    assert candidate_frame.loc[0, "rank"] == 1
    assert "all_experience" in candidate_frame.columns
    assert "skills" in candidate_frame.columns
    assert detailed_json.is_file()
