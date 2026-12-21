"""Shared configuration for scoring, role classification, and institution matching."""

from __future__ import annotations

ROLE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Engineering": (
        "software engineer", "developer", "engineering", "devops", "platform",
        "site reliability", "sre", "architect", "quality assurance", "qa engineer",
        "machine learning engineer", "data engineer",
    ),
    "Data & Analytics": (
        "data scientist", "data analyst", "analytics", "business intelligence",
        "machine learning", "artificial intelligence", "research scientist",
    ),
    "Product": ("product manager", "product management", "product owner", "product lead"),
    "Design": ("designer", "user experience", "ux", "ui", "visual design"),
    "Sales": ("sales", "account executive", "business development", "revenue"),
    "Marketing": ("marketing", "growth", "brand", "communications", "demand generation"),
    "Finance": ("finance", "accounting", "controller", "financial planning", "fp&a"),
    "Human Resources": ("human resources", "talent acquisition", "recruiter", "people operations"),
    "Operations": ("operations", "supply chain", "logistics", "program management"),
    "Legal": ("legal", "counsel", "compliance", "privacy"),
}

SCORING_WEIGHTS: dict[str, float] = {
    # Gemini reranking weights are retained for optional comparison mode.
    # The current deterministic baseline does not apply the 55% LLM contribution.
    "deterministic_jd": 0.45,
    "llm_skill": 0.275,
    "llm_role_domain": 0.11,
    "llm_seniority": 0.165,
    "signals_boost_max": 4.5,
    "peer_bonus_max": 3.0,
    "strong_department_bonus": 1.5,
    "signals_badge_threshold": 0.65,
}

# Each pattern is matched as a word/phrase, never as an unbounded substring.
# "MIT" is intentionally not an acronym alias: Manipal Institute of Technology
# commonly uses those initials and must not be mislabeled as Massachusetts Institute.
INSTITUTION_PATTERNS: dict[str, tuple[str, ...]] = {
    "IIT": (
        r"\bindian institute of technology(?:\s+(?:bombay|delhi|madras|kanpur|kharagpur|"
        r"roorkee|guwahati|hyderabad|indore|dhanbad|bhubaneswar|patna|jodhpur|"
        r"mandi|palakkad|tirupati|goa|bhilai|dharwad))?\b",
        r"\biit(?:\s+(?:bombay|delhi|madras|kanpur|kharagpur|roorkee|guwahati|"
        r"hyderabad|indore|dhanbad|bhubaneswar|patna|jodhpur|mandi|palakkad|"
        r"tirupati|goa|bhilai| Jammu|dharwad))?\b",
    ),
    "IIM": (
        r"\bindian institute of management(?:\s+(?:ahmedabad|bangalore|calcutta|lucknow|"
        r"kozhikode|indore|mumbai|raipur|rohtak|ranchi|udaipur|trichy|tiruchirappalli|"
        r"nagpur|visakhapatnam|sambalpur|amritsar|bodh gaya|jammu))?\b",
        r"\biim(?:\s+(?:ahmedabad|bangalore|calcutta|lucknow|kozhikode|indore|"
        r"mumbai|raipur|rohtak|ranchi| udaipur|trichy|tiruchirappalli|nagpur|"
        r"visakhapatnam|sambalpur|amritsar|bodh gaya|jammu))?\b",
    ),
    "NIT": (
        r"\bnational institute of technology(?:\s+(?:trichy|tiruchirappalli|surathkal|"
        r"warangal|calicut|rourkela|kurukshetra|silchar|durgapur|jaipur|all?h?abad|"
        r"hamirpur|patna|srinagar|bhopal|raipur|jalandhar|agartala|meghalaya|goa|"
        r"delhi|manipur|mizoram|nagaland|sikkim|arunachal pradesh|uttarakhand))?\b",
        r"\bnit(?:\s+(?:trichy|tiruchirappalli|surathkal|warangal|calicut|"
        r"rourkela|kurukshetra|silchar|durgapur|jaipur|all?h?abad|"
        r"hamirpur|patna|srinagar|bhopal|raipur|jalandhar|agartala|"
        r"meghalaya|goa|delhi|manipur|mizoram|nagaland|sikkim|"
        r"arunachal pradesh|uttarakhand))?\b",
    ),
    "IIIT": (
        r"\bindian institute of information technology(?:\s+(?:hyderabad|allahabad|delhi|"
        r"bangalore|gwalior|jabalpur|kota|lucknow|guwahati|kalyani|una|sri city|"
        r"vadodara|pune|ranchi|nagpur|bhagalpur|dharwad|kottayam))?\b",
        r"\biiit(?:\s+(?:hyderabad|allahabad|delhi|bangalore|gwalior|"
        r"jabalpur|kota|lucknow|guwahati|kalyani|una|sri city|"
        r"vadodara|pune|ranchi|nagpur|bhagalpur|dharwad|kottayam))?\b",
    ),
    "BITS": (r"\bbirla institute of technology and science\b", r"\bbits(?:\s+(?:pilani|goa|hyderabad))?\b"),
    "Manipal": (
        r"\bmanipal(?: academy of higher education| institute of technology| university)?\b",
        r"\bmahe\b",
    ),
    "VIT": (
        r"\bvellore institute of technology(?:\s+(?:vellore|chennai|ap|bhopal))?\b",
        r"\bvit(?:\s+(?:vellore|chennai|ap|bhopal))?\b",
    ),
    "Top Indian Institutes": (
        r"\bdelhi technological university\b", r"\bdtu\b", r"\bnetaji subhas university of technology\b",
        r"\bnsut\b", r"\bjadavpur university\b", r"\banna university\b",
        r"\buniversity of hyderabad\b", r"\bbanaras hindu university\b", r"\bbhu\b",
        r"\bjamia millia islamia\b", r"\baligarh muslim university\b", r"\bamu\b",
        r"\bashoka university\b", r"\bshiv nadar university\b",
        r"\bthapar institute of engineering and technology\b", r"\bthapar university\b",
        r"\bteri school of advanced studies\b", r"\bsp jain institute of management\b",
        r"\bxlri\b", r"\bxavier school of management\b",
    ),
    "Foreign Universities": (
        r"\bmassachusetts institute of technology\b", r"\bmit\b", r"\bharvard university\b",
        r"\bstanford university\b", r"\buniversity of oxford\b", r"\buniversity of cambridge\b",
        r"\bimperial college london\b", r"\buniversity college london\b", r"\bucl\b",
        r"\bprinceton university\b", r"\byale university\b", r"\bcolumbia university\b",
        r"\buniversity of california(?:,\s*)?(?:berkeley|los angeles|san diego)?\b",
        r"\bcarnegie mellon university\b", r"\bcalifornia institute of technology\b",
        r"\bcaltech\b", r"\beth zurich\b", r"\bnational university of singapore\b",
        r"\bnanyang technological university\b", r"\buniversity of toronto\b",
        r"\buniversity of melbourne\b", r"\buniversity of sydney\b",
        r"\bthe university of tokyo\b", r"\buniversity of tokyo\b",
    ),
}

DEPARTMENT_LABELS = tuple(ROLE_KEYWORDS)
