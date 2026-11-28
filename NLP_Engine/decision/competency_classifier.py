"""
Canonical Competency Classification & Evidence Verification (Single Source of Truth).

Every evaluated competency is assigned exactly ONE canonical classification:
  1. DIRECT_PROVEN   — Demonstrated in Experience / Projects / Internship with concrete action/details (1.00 credit).
  2. PARTIAL         — Secondary, tutorial, or transferable evidence without full production depth (0.60 credit).
  3. MENTIONED_ONLY  — Listed in Skills / Keywords / Certifications without practical project proof (0.40 credit).
  4. NOT_EVIDENCED   — No verified resume evidence found (0.00 credit).

All downstream outputs (Proven Skills, Partial Skills, Mentioned-Only Skills, Missing Required,
Competency Evidence Table, Strengths, Weaknesses, and Recommendations) MUST be
derived from this canonical classification.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from NLP_Engine.experience_extractor import split_resume_into_sections
from NLP_Engine.skill_db import MASTER_SKILLS
from NLP_Engine.skill_synonyms import DISTINCT_TECH_SIBLING_GROUPS, normalize_skills


class EvidenceClassification(str, Enum):
    DIRECT_PROVEN = "DIRECT_PROVEN"
    PARTIAL = "PARTIAL"
    MENTIONED_ONLY = "MENTIONED_ONLY"
    NOT_EVIDENCED = "NOT_EVIDENCED"


SOFT_SKILLS_SET = {s.lower().strip() for s in MASTER_SKILLS.get("soft_skills", set())}

ACTION_VERBS_RE = re.compile(
    r"\b(?:built|developed|implemented|architected|designed|engineered|deployed|optimized|"
    r"created|led|managed|automated|integrated|tested|debugged|configured|maintained|"
    r"reduced|improved|scaled|migrated|refactored|analyzed|researched|delivered|launched|"
    r"collaborated|mentored|coordinated|presented)\b",
    re.IGNORECASE,
)

GENERIC_CLAIM_RE = re.compile(
    r"\b(?:familiar with|knowledge of|basic knowledge|exposure to|good at|passionate about|"
    r"team player|hardworking|quick learner|strong communication|problem[\s\-]solving skills)\b",
    re.IGNORECASE,
)

PROFICIENCY_CLAIM_PATTERNS = [
    (re.compile(r"\b(?:expert|mastery|advanced|senior|extensive|proficient)\b", re.IGNORECASE), "advanced"),
    (re.compile(r"\b(?:intermediate|working knowledge|solid|hands[\s\-]on|experienced)\b", re.IGNORECASE), "intermediate"),
    (re.compile(r"\b(?:beginner|basic|familiar|foundational|introductory|learning)\b", re.IGNORECASE), "beginner"),
]

# Genuine aliases ONLY (distinct sibling technologies are never aliases of each other)
GENUINE_TECH_ALIASES: Dict[str, List[str]] = {
    "postgresql": ["postgres", "postgresql", "psql"],
    "mysql": ["mysql"],
    "mongodb": ["mongodb", "mongo"],
    "redis": ["redis"],
    "sqlite": ["sqlite", "sqlite3"],
    "aws": ["aws", "amazon web services", "ec2", "s3", "lambda", "rds", "ecs", "eks"],
    "gcp": ["gcp", "google cloud", "google cloud platform", "bigquery", "cloud run", "gke"],
    "azure": ["azure", "microsoft azure", "azure functions", "aks"],
    "react": ["react", "react.js", "reactjs"],
    "next.js": ["next.js", "nextjs"],
    "node.js": ["node.js", "nodejs", "node"],
    "kubernetes": ["kubernetes", "k8s"],
    "git": ["git", "github", "gitlab", "bitbucket", "version control"],
    "version control (git)": ["git", "github", "gitlab", "bitbucket", "version control"],
    "ci/cd": ["ci/cd", "continuous integration", "continuous delivery", "github actions", "gitlab ci", "jenkins"],
    "javascript": ["javascript", "js", "es6", "ecmascript"],
    "typescript": ["typescript", "ts"],
    "c++": ["c++", "cpp"],
    "c#": ["c#", "csharp", ".net"],
    "c": ["c"],
    "java": ["java"],
    "python": ["python", "python3"],
    "go": ["go", "golang"],
    "rest api": ["rest api", "rest apis", "restful", "rest", "api", "endpoints"],
    "restful apis & microservices": ["rest api", "rest apis", "restful", "microservices", "fastapi", "django", "flask", "grpc"],
    "automated testing": ["automated testing", "pytest", "unittest", "jest", "cypress", "selenium", "playwright", "unit test", "integration test", "test suite", "testing"],
    "machine learning": ["machine learning", "ml", "scikit-learn", "pytorch", "tensorflow"],
    "natural language processing": ["natural language processing", "nlp", "spacy", "transformers", "llm"],
    "computer vision": ["computer vision", "opencv", "yolo", "image processing"],
}

# Taxonomy aliases that denote the exact same competency (must NOT merge distinct competencies like DSA vs Problem Solving)
TAXONOMY_ALIAS_GROUPS = [
    {"git", "version control (git)", "version control"},
    {"communication", "communication & teamwork"},
]

AGGREGATE_COMPETENCIES = {
    "programming fundamentals",
    "containerization & cloud infrastructure",
    "ci/cd & engineering best practices",
    "database design & query optimization",
    "computer science fundamentals",
    "data structures & algorithms",
    "real projects & applied development",
}

TECH_ROLE_CUES: Dict[str, List[str]] = {
    "redis": ["cache", "caching", "pub/sub", "pubsub", "queue", "broker", "session", "store", "stream", "ttl", "rate limit", "in-memory", "cluster", "sentinel"],
    "docker": ["container", "containeriz", "dockerfile", "compose", "image", "multi-stage", "deploy"],
    "kubernetes": ["pod", "cluster", "helm", "ingress", "orchestrat", "deployment", "namespace", "autoscal"],
    "postgresql": ["schema", "table", "query", "index", "migration", "sql", "relational", "acid", "join", "latency", "pool"],
    "mysql": ["schema", "table", "query", "index", "migration", "sql", "relational", "join", "replication"],
    "mongodb": ["collection", "document", "aggregation", "index", "schema", "nosql", "sharding"],
    "kafka": ["topic", "consumer", "producer", "partition", "stream", "event", "broker", "throughput"],
}


def is_shallow_tech_mention(comp_name: str, quote: str) -> bool:
    """
    Returns True if a concrete technology (e.g. Redis) is only enumerated alongside
    multiple other tools in a pipeline/stack phrase without explaining what that
    technology specifically does (preventing automatic 3/4 Proficient credit).
    """
    c_lower = comp_name.lower().strip()
    if c_lower not in TECH_ROLE_CUES:
        return False
    q_low = quote.lower()
    # If any technology-specific role cue is present, it is NOT a shallow mention
    if any(cue in q_low for cue in TECH_ROLE_CUES[c_lower]):
        return False
    # Check if quote enumerates multiple technologies (comma/slash list or parenthetical stack)
    sibling_hits = sum(1 for tech in ALL_SIBLING_TECHS if _term_in_text(tech, q_low))
    if sibling_hits >= 3 or quote.count(",") >= 2:
        return True
    return False


def has_substantial_aggregate_evidence(comp_name: str, quote: str) -> bool:
    """Validates that broad aggregate competencies have concrete depth rather than shallow mentions."""
    c_lower = comp_name.lower().strip()
    if not ACTION_VERBS_RE.search(quote):
        return False
    if c_lower == "data structures & algorithms":
        dsa_core = ["algorithm", "algorithms", "data structure", "data structures", "complexity", "tree", "graph", "hash", "heap", "sweep", "dynamic programming", "leetcode", "codeforces", "hackerrank", "sorting", "binary search"]
        return any(_term_in_text(k, quote) for k in dsa_core) and len(quote.split()) >= 6
    if c_lower == "real projects & applied development":
        arch_terms = ["pipeline", "architecture", "architected", "system", "service", "api", "platform", "deployed", "latency", "throughput", "users", "node", "database", "schema"]
        return len(quote.split()) >= 7 and any(t in quote.lower() for t in arch_terms)
    return True

ABSTRACT_DOMAIN_INDICATORS: Dict[str, List[str]] = {
    "data structures & algorithms": [
        "algorithm", "algorithms", "data structure", "data structures", "dsa", "complexity",
        "tree", "graph", "hash", "heap", "sort", "sorting", "search", "sweep", "dynamic programming",
        "leetcode", "hackerrank", "codeforces", "interval", "bfs", "dfs", "recursion",
    ],
    "real projects & applied development": [
        "built", "architected", "developed", "implemented", "deployed", "pipeline", "system",
        "service", "application", "platform", "api", "dashboard", "project", "end-to-end",
    ],
    "problem solving & learning velocity": [
        "debug", "resolved", "solved", "optimized", "investigated", "troubleshot",
        "hackathon", "adopted", "learned", "self-taught", "root cause", "bottleneck",
    ],
    "communication & teamwork": [
        "collaborated", "mentored", "documented", "documentation", "presented", "led",
        "team", "cross-functional", "review", "coordinated", "stakeholder", "agile",
    ],
    "communication": [
        "collaborated", "mentored", "documented", "documentation", "presented", "led",
        "team", "cross-functional", "review", "coordinated", "stakeholder",
    ],
    "programming fundamentals": [
        "python", "java", "c++", "c", "go", "golang", "javascript", "typescript", "oop",
        "modular", "code", "script", "function", "class",
    ],
    "computer science fundamentals": [
        "oop", "object-oriented", "operating system", "os", "dbms", "database", "sql",
        "concurrency", "threads", "memory", "network", "tcp", "http",
    ],
    "database design & query optimization": [
        "sql", "postgresql", "mysql", "schema", "query", "index", "migration", "table",
        "database", "redis", "mongodb", "orm", "latency",
    ],
    "containerization & cloud infrastructure": [
        "docker", "kubernetes", "k8s", "aws", "gcp", "azure", "terraform", "container",
        "cloud", "deploy", "helm",
    ],
    "ci/cd & engineering best practices": [
        "ci/cd", "github actions", "gitlab ci", "jenkins", "pipeline", "pytest", "linter",
        "automated test", "code review", "testing",
    ],
}

ALL_SIBLING_TECHS = {t for grp in DISTINCT_TECH_SIBLING_GROUPS for t in grp}


def _term_in_text(term: str, text: str) -> bool:
    """Boundary-aware check that handles special symbols like C, C++, C#, Node.js safely."""
    t = term.lower().strip()
    txt = text.lower()
    if not t:
        return False
    # Prevent 'c' matching inside 'c++', 'c#', 'css', or words; prevent 'java' matching 'javascript'
    pattern = r"(?<![a-z0-9_+#.])" + re.escape(t) + r"(?![a-z0-9_+#])"
    return bool(re.search(pattern, txt))


def verify_evidence_supports_competency(
    comp_name: str,
    quote: str,
    acceptable_alternatives: Optional[List[str]] = None,
    match_level: str = "",
) -> Tuple[str, str]:
    """
    Verifies whether `quote` genuinely supports `comp_name`.

    Returns (status, reason):
      - ("direct", "")             — quote directly evidences `comp_name` or a genuine alias.
      - ("transferable", alt_name) — quote evidences an explicitly acceptable sibling/alternative technology.
      - ("unrelated", reason)      — quote does NOT support `comp_name` (e.g. PostgreSQL evidence attributed to MySQL).
    """
    if not quote or not quote.strip():
        return "unrelated", "Empty evidence quote."

    c_lower = comp_name.lower().strip()
    alts = [a.lower().strip() for a in (acceptable_alternatives or []) if a and a.strip()]

    # 1. Check abstract / domain competencies
    if c_lower in ABSTRACT_DOMAIN_INDICATORS:
        indicators = ABSTRACT_DOMAIN_INDICATORS[c_lower] + alts
        if any(_term_in_text(ind, quote) for ind in indicators):
            return "direct", ""
        return "unrelated", f"Quote lacks domain evidence supporting '{comp_name}'."

    # 2. Check concrete technologies & genuine aliases
    aliases = GENUINE_TECH_ALIASES.get(c_lower, [c_lower])
    if any(_term_in_text(alias, quote) for alias in aliases):
        return "direct", ""

    # 3. Check sibling technologies (cross-technology attribution guard)
    for grp in DISTINCT_TECH_SIBLING_GROUPS:
        if c_lower in grp:
            siblings_in_quote = [s for s in grp if s != c_lower and _term_in_text(s, quote)]
            if siblings_in_quote:
                # Only allow transferable partial credit if explicitly listed in acceptable_alternatives
                # or explicitly flagged transferable with a related sibling
                matched_alt = next((s for s in siblings_in_quote if s in alts), None)
                if matched_alt:
                    return "transferable", matched_alt
                return (
                    "unrelated",
                    f"Quote references distinct technology ({', '.join(siblings_in_quote)}) rather than '{comp_name}'.",
                )

    # 4. Check explicit acceptable_alternatives for non-sibling competencies
    matched_alt = next((a for a in alts if _term_in_text(a, quote)), None)
    if matched_alt:
        return "transferable", matched_alt

    # 5. If it's a specific concrete technology not mentioned anywhere in quote, reject cross-attribution
    if c_lower in ALL_SIBLING_TECHS:
        return "unrelated", f"Competency '{comp_name}' is not referenced in the supporting quote."

    # 6. Fallback token check for general stated competencies (including simple plural/singular stems)
    tokens = [t for t in re.split(r"[\s/,&()\-]+", c_lower) if len(t) >= 3]
    expanded_tokens = list(tokens)
    for tok in tokens:
        if tok.endswith("s") and len(tok) > 3:
            expanded_tokens.append(tok[:-1])
    if expanded_tokens and any(_term_in_text(tok, quote) for tok in expanded_tokens):
        return "direct", ""
    if match_level == "transferable":
        return "transferable", "related domain experience"

    return "unrelated", f"Quote does not reference '{comp_name}' or supporting technical indicators."


def canonical_taxonomy_key(comp_name: str) -> str:
    """Normalizes genuine taxonomy aliases to one key while preserving distinct competencies."""
    c_lower = (comp_name or "").lower().strip()
    for idx, grp in enumerate(TAXONOMY_ALIAS_GROUPS):
        if c_lower in grp:
            return f"__alias_group_{idx}"
    return c_lower


def detect_source_location(quote: str, resume_text: str, quote_span: Optional[Tuple[int, int]] = None) -> str:
    """Determines which resume section a quote originates from."""
    if not quote or not resume_text:
        return "Unknown"

    sections = split_resume_into_sections(resume_text)
    q_clean = " ".join(quote.lower().split())

    section_labels = {
        "EXPERIENCE": "Experience Section",
        "PROJECTS": "Projects Section",
        "INTERNSHIP": "Internship Section",
        "RESEARCH": "Research Section",
        "SKILLS": "Skills Section",
        "CERTIFICATIONS": "Certifications Section",
        "KEYWORDS": "Keywords / Tech Stack Section",
        "SUMMARY": "Summary Section",
        "EDU": "Education Section",
        "HEADER": "Header",
        "UNKNOWN": "Resume Body",
    }

    for tag, content in sections.items():
        if tag == "EDUCATION":
            continue
        c_clean = " ".join(content.lower().split())
        if q_clean in c_clean:
            return section_labels.get(tag, tag.title())

    return "Resume Body"


def is_skills_list_quote(quote: str, source_location: str) -> bool:
    """Returns True if the quote is merely a skills-section list without practical action context."""
    if source_location in ("Skills Section", "Keywords / Tech Stack Section", "Certifications Section"):
        if not ACTION_VERBS_RE.search(quote):
            return True

    # Comma-separated list heuristic (e.g. "Languages: Python, C, Flask, SQL")
    comma_count = quote.count(",")
    if comma_count >= 3 and not ACTION_VERBS_RE.search(quote):
        return True
    if re.match(r"^(?:skills|technical skills|languages|frameworks|tools|technologies|stack)\s*[:\-]", quote.strip(), re.IGNORECASE):
        if not ACTION_VERBS_RE.search(quote):
            return True
    return False


def infer_claimed_proficiency(quote: str, source_location: str, match_level: str) -> str:
    """
    Infers the proficiency level explicitly claimed or implied by the resume text.
    Returns 'unknown' when the resume does not state or imply a proficiency level.
    """
    if not quote or match_level == "not_evidenced":
        return "unknown"

    for pattern, level in PROFICIENCY_CLAIM_PATTERNS:
        if pattern.search(quote):
            return level

    if source_location in ("Skills Section", "Keywords / Tech Stack Section"):
        return "listed"
    if ACTION_VERBS_RE.search(quote):
        return "applied"
    return "unknown"


def infer_scored_proficiency(classification: EvidenceClassification, depth: int) -> str:
    """
    Maps canonical evidence classification and verified depth (0-4) to a
    proficiency level supported by evidence (distinct from evidence strength!).
    """
    if classification == EvidenceClassification.NOT_EVIDENCED or depth <= 0:
        return "none"
    if classification == EvidenceClassification.MENTIONED_ONLY or depth == 1:
        return "foundational"
    if classification == EvidenceClassification.PARTIAL or depth == 2:
        return "developing"
    if depth >= 4:
        return "expert"
    return "proficient"


def evidence_strength_label(classification: EvidenceClassification) -> str:
    """Human-readable evidence strength label (kept separate from proficiency level)."""
    return {
        EvidenceClassification.DIRECT_PROVEN: "Strong Evidence",
        EvidenceClassification.PARTIAL: "Partial Evidence",
        EvidenceClassification.MENTIONED_ONLY: "Mentioned-Only",
        EvidenceClassification.NOT_EVIDENCED: "Not Evidenced",
    }[classification]


def canonical_credit(classification: EvidenceClassification, match_level: str = "") -> float:
    """
    Canonical requirement credit policy:
      DIRECT_PROVEN  = 1.00
      PARTIAL        = 0.60
      MENTIONED_ONLY = 0.40
      NOT_EVIDENCED  = 0.00
    """
    if classification == EvidenceClassification.DIRECT_PROVEN:
        return 1.00
    if classification == EvidenceClassification.PARTIAL:
        return 0.60
    if classification == EvidenceClassification.MENTIONED_ONLY:
        return 0.40
    return 0.00


def build_rationale(
    classification: EvidenceClassification,
    credit: float,
    depth: int,
    source_location: str,
    transfer_note: str = "",
) -> str:
    """Generates classification rationale strictly from the finalized canonical state."""
    if classification == EvidenceClassification.DIRECT_PROVEN:
        return (
            f"Classified as Direct Proven ({credit:.2f} credit, depth {depth}/4): "
            f"supported by verified implementation evidence in {source_location}."
        )
    if classification == EvidenceClassification.PARTIAL:
        if transfer_note:
            return (
                f"Classified as Partial / Transferable ({credit:.2f} credit, depth {depth}/4): "
                f"transferable experience via {transfer_note} in {source_location}, not direct proof."
            )
        return (
            f"Classified as Partial ({credit:.2f} credit, depth {depth}/4): "
            f"secondary or limited implementation evidence in {source_location}."
        )
    if classification == EvidenceClassification.MENTIONED_ONLY:
        return (
            f"Classified as Mentioned-Only ({credit:.2f} credit, depth {depth}/4): "
            f"listed in {source_location} without practical project or work proof."
        )
    return "Classified as Not Evidenced (0.00 credit, depth 0/4): no supporting resume evidence found."


def validate_assessment_object(record: Dict[str, Any]) -> None:
    """
    Validates that a finalized competency assessment object contains zero internal
    contradictions across classification, credit, depth, scored_level, quote, and rationale.
    """
    cls = record.get("classification")
    credit = float(record.get("credit", -1.0))
    depth = int(record.get("depth", -1))
    quote = (record.get("evidence_quote") or "").strip()
    rationale = (record.get("rationale") or "").lower()
    scored_level = record.get("scored_level")

    expected_credit = {
        EvidenceClassification.DIRECT_PROVEN.value: 1.00,
        EvidenceClassification.PARTIAL.value: 0.60,
        EvidenceClassification.MENTIONED_ONLY.value: 0.40,
        EvidenceClassification.NOT_EVIDENCED.value: 0.00,
    }.get(cls)

    if expected_credit is None:
        raise ValueError(f"Invalid canonical classification: {cls}")
    if abs(credit - expected_credit) > 1e-6:
        raise ValueError(f"Contradictory credit {credit} for classification {cls} (expected {expected_credit})")

    if cls == EvidenceClassification.DIRECT_PROVEN.value:
        if depth < 3 or not quote or "not evidenced" in rationale or scored_level not in ("proficient", "expert"):
            raise ValueError(f"Contradictory DIRECT_PROVEN record: {record}")
    elif cls == EvidenceClassification.PARTIAL.value:
        if depth < 1 or depth > 3 or not quote or "not evidenced" in rationale or scored_level == "none":
            raise ValueError(f"Contradictory PARTIAL record: {record}")
    elif cls == EvidenceClassification.MENTIONED_ONLY.value:
        if depth != 1 or not quote or "not evidenced" in rationale or scored_level != "foundational":
            raise ValueError(f"Contradictory MENTIONED_ONLY record: {record}")
    elif cls == EvidenceClassification.NOT_EVIDENCED.value:
        if depth != 0 or quote or scored_level not in ("none", "not_evidenced") or "not evidenced" not in rationale:
            raise ValueError(f"Contradictory NOT_EVIDENCED record: {record}")


def classify_single_competency(
    comp_name: str,
    match_level: str,
    depth: int,
    evidence_quote: str,
    quote_verified: bool,
    resume_text: str = "",
    importance: str = "standard",
    source: str = "stated",
    quote_span: Optional[Tuple[int, int]] = None,
    verification_source: Optional[str] = None,
    acceptable_alternatives: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Produces and validates the single canonical classification record for one competency.
    """
    ml = (match_level or "not_evidenced").lower().strip()
    quote = (evidence_quote or "").strip()
    c_lower = comp_name.lower().strip()
    is_soft = c_lower in SOFT_SKILLS_SET
    is_aggregate = c_lower in AGGREGATE_COMPETENCIES
    transfer_note = ""

    if ml == "not_evidenced" or not quote_verified or not quote:
        classification = EvidenceClassification.NOT_EVIDENCED
        final_depth = 0
        final_ml = "not_evidenced"
        src_loc = "Not Found"
        quote = ""
    else:
        src_loc = detect_source_location(quote, resume_text, quote_span) if resume_text else "Resume Body"
        skills_only = is_skills_list_quote(quote, src_loc)
        generic_only = bool(GENERIC_CLAIM_RE.search(quote)) and not ACTION_VERBS_RE.search(quote)

        support_status, support_detail = verify_evidence_supports_competency(
            comp_name=comp_name,
            quote=quote,
            acceptable_alternatives=acceptable_alternatives,
            match_level=ml,
        )

        if support_status == "unrelated":
            classification = EvidenceClassification.NOT_EVIDENCED
            final_depth = 0
            final_ml = "not_evidenced"
            src_loc = "Not Found"
            quote = ""
        elif support_status == "transferable":
            transfer_note = support_detail
            if skills_only or depth <= 1:
                classification = EvidenceClassification.MENTIONED_ONLY
                final_depth = 1
                final_ml = "mentioned_only"
            else:
                classification = EvidenceClassification.PARTIAL
                final_depth = max(2, min(3, int(depth)))
                final_ml = "transferable"
        elif skills_only or ml == "mentioned_only" or depth <= 1:
            classification = EvidenceClassification.MENTIONED_ONLY
            final_depth = 1
            final_ml = "mentioned_only"
        elif is_soft and generic_only:
            classification = EvidenceClassification.MENTIONED_ONLY
            final_depth = 1
            final_ml = "mentioned_only"
        elif is_shallow_tech_mention(comp_name, quote):
            # Concrete technology enumerated in a pipeline/stack without role-specific usage
            classification = EvidenceClassification.PARTIAL
            final_depth = 2
            final_ml = "partial"
        elif is_aggregate and not has_substantial_aggregate_evidence(comp_name, quote):
            # Aggregate competencies require concrete engineering depth, not a brief/shallow mention
            classification = EvidenceClassification.PARTIAL
            final_depth = 2
            final_ml = "partial"
        elif ml in ("transferable", "partial") or depth == 2 or generic_only:
            classification = EvidenceClassification.PARTIAL
            final_depth = 2 if generic_only else max(1, min(3, int(depth)))
            final_ml = "transferable" if ml == "transferable" else "partial"
        else:
            classification = EvidenceClassification.DIRECT_PROVEN
            final_depth = max(3, min(4, int(depth)))
            final_ml = "strong"

    credit = canonical_credit(classification, final_ml)
    claimed_lvl = infer_claimed_proficiency(quote, src_loc, final_ml)
    proficiency_lvl = infer_scored_proficiency(classification, final_depth)
    # Use "not_evidenced" for NOT_EVIDENCED scored_level so downstream consumers never treat missing skills as covered
    scored_lvl = "not_evidenced" if classification == EvidenceClassification.NOT_EVIDENCED else proficiency_lvl
    rationale = build_rationale(classification, credit, final_depth, src_loc, transfer_note)

    record = {
        "name": comp_name,
        "source": source,
        "importance": importance,
        "classification": classification.value,
        "match_level": final_ml,
        "evidence_strength": evidence_strength_label(classification),
        "claimed_level": claimed_lvl,
        "scored_level": scored_lvl,
        "proficiency_level": "insufficient_evidence" if proficiency_lvl == "none" else proficiency_lvl,
        "depth": final_depth,
        "credit": round(credit, 2),
        "rationale": rationale,
        "evidence_quote": quote,
        "quote_verified": bool(quote_verified and classification != EvidenceClassification.NOT_EVIDENCED),
        "quote_span": quote_span if classification != EvidenceClassification.NOT_EVIDENCED else None,
        "verification_source": verification_source if classification != EvidenceClassification.NOT_EVIDENCED else None,
        "source_location": src_loc,
        "section": src_loc,
    }
    validate_assessment_object(record)
    return record


def deduplicate_canonical_competencies(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Deduplicates genuine taxonomy aliases (e.g., 'git' vs 'Version Control (Git)',
    'Communication' vs 'Communication & Teamwork') without merging distinct competencies
    (e.g., 'Problem Solving & Learning Velocity' vs 'Data Structures & Algorithms').
    """
    by_key: Dict[str, Dict[str, Any]] = {}
    ordered_keys: List[str] = []

    for rec in records:
        key = canonical_taxonomy_key(rec["name"])
        if key not in by_key:
            by_key[key] = rec
            ordered_keys.append(key)
        else:
            prev = by_key[key]
            prev_rank = (1 if prev.get("source") == "stated" else 0, prev.get("credit", 0.0), prev.get("depth", 0))
            curr_rank = (1 if rec.get("source") == "stated" else 0, rec.get("credit", 0.0), rec.get("depth", 0))
            if curr_rank > prev_rank:
                by_key[key] = rec

    return [by_key[k] for k in ordered_keys]


def build_canonical_competencies_from_evaluations(
    merged_competencies: List[Dict[str, Any]],
    candidate_evaluations: List[Any],
    resume_text: str = "",
    legacy_demonstrated: Optional[Dict[str, str]] = None,
    legacy_mentioned: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    """Builds deduplicated canonical competency records from LLM/verified evaluations + merged JD competencies."""
    eval_map: Dict[str, Any] = {}
    tax_eval_map: Dict[str, Any] = {}
    for ev in candidate_evaluations or []:
        name = getattr(ev, "name", ev.get("name", "") if isinstance(ev, dict) else "")
        if name:
            n_low = name.lower().strip()
            eval_map[n_low] = ev
            tax_eval_map[canonical_taxonomy_key(n_low)] = ev
            for norm_k in normalize_skills([n_low]):
                eval_map.setdefault(norm_k.lower().strip(), ev)

    demo_norm = {k.lower().strip(): v for k, v in (legacy_demonstrated or {}).items()}
    ment_norm = {k.lower().strip(): v for k, v in (legacy_mentioned or {}).items()}

    canonical_list: List[Dict[str, Any]] = []

    for comp in merged_competencies or []:
        c_name = comp.get("name", "").strip()
        if not c_name:
            continue
        c_lower = c_name.lower()

        ev = eval_map.get(c_lower) or tax_eval_map.get(canonical_taxonomy_key(c_lower))
        if ev is None:
            for norm_k in normalize_skills([c_lower]):
                if norm_k.lower().strip() in eval_map:
                    ev = eval_map[norm_k.lower().strip()]
                    break

        if ev is not None:
            ml = getattr(ev, "match_level", ev.get("match_level", "not_evidenced") if isinstance(ev, dict) else "not_evidenced")
            depth = int(getattr(ev, "depth", ev.get("depth", 0) if isinstance(ev, dict) else 0))
            quote = getattr(ev, "evidence_quote", ev.get("evidence_quote", "") if isinstance(ev, dict) else "")
            q_ver = bool(getattr(ev, "quote_verified", ev.get("quote_verified", False) if isinstance(ev, dict) else False))
            q_span = getattr(ev, "quote_span", ev.get("quote_span", None) if isinstance(ev, dict) else None)
            v_src = getattr(ev, "verification_source", ev.get("verification_source", None) if isinstance(ev, dict) else None)
            m_claimed = getattr(ev, "model_claimed_level", ev.get("model_claimed_level", None) if isinstance(ev, dict) else None)
        else:
            # Recover deterministic evidence if competency was beyond LLM top-N cap or omitted
            ml, depth, quote, q_ver, q_span, v_src, m_claimed = "not_evidenced", 0, "", False, None, None, None
            lookup_keys = [c_lower] + [nk.lower().strip() for nk in normalize_skills([c_lower])]
            for lk in lookup_keys:
                if lk in demo_norm and demo_norm[lk]:
                    quote = demo_norm[lk]
                    ml = "partial" if ("(semantic match" in quote.lower() or not ACTION_VERBS_RE.search(quote)) else "strong"
                    depth = 2 if ml == "partial" else 3
                    q_ver = True
                    v_src = "ingest_verifier"
                    break
                if lk in ment_norm and ment_norm[lk]:
                    quote = ment_norm[lk]
                    ml = "mentioned_only"
                    depth = 1
                    q_ver = True
                    v_src = "ingest_verifier"
                    break

        rec = classify_single_competency(
            comp_name=c_name,
            match_level=ml,
            depth=depth,
            evidence_quote=quote,
            quote_verified=q_ver,
            resume_text=resume_text,
            importance=comp.get("importance", "standard"),
            source=comp.get("source", "stated"),
            quote_span=q_span,
            verification_source=v_src,
            acceptable_alternatives=comp.get("acceptable_alternatives", []),
        )
        if m_claimed:
            rec["model_claimed_level"] = m_claimed
        canonical_list.append(rec)

    return deduplicate_canonical_competencies(canonical_list)


def build_canonical_competencies_from_legacy(
    merged_competencies: List[Dict[str, Any]],
    demonstrated_skills: Dict[str, str],
    mentioned_only_skills: Dict[str, str],
    resume_text: str = "",
) -> List[Dict[str, Any]]:
    """
    Builds deduplicated canonical competency records in legacy (non-LLM) mode using
    section-classified resume evidence, ensuring a single source of truth.
    """
    demo_norm = {k.lower().strip(): (k, v) for k, v in (demonstrated_skills or {}).items()}
    ment_norm = {k.lower().strip(): (k, v) for k, v in (mentioned_only_skills or {}).items()}

    canonical_list: List[Dict[str, Any]] = []
    for comp in merged_competencies or []:
        c_name = comp.get("name", "").strip()
        if not c_name:
            continue
        c_lower = c_name.lower()
        norm_set = set(normalize_skills([c_lower]))
        keys_to_check = [c_lower] + list(norm_set)

        matched_demo = None
        for k in keys_to_check:
            if k in demo_norm:
                matched_demo = demo_norm[k]
                break

        matched_ment = None
        if not matched_demo:
            for k in keys_to_check:
                if k in ment_norm:
                    matched_ment = ment_norm[k]
                    break

        if matched_demo:
            _, quote = matched_demo
            is_sem = "(semantic match" in quote.lower()
            has_action = bool(ACTION_VERBS_RE.search(quote))
            if is_sem or not has_action:
                ml, depth = "partial", 2
            else:
                ml, depth = "strong", 3
            rec = classify_single_competency(
                comp_name=c_name,
                match_level=ml,
                depth=depth,
                evidence_quote=quote,
                quote_verified=True,
                resume_text=resume_text,
                importance=comp.get("importance", "standard"),
                source=comp.get("source", "stated"),
                verification_source="legacy_section_classifier",
                acceptable_alternatives=comp.get("acceptable_alternatives", []),
            )
        elif matched_ment:
            _, quote = matched_ment
            rec = classify_single_competency(
                comp_name=c_name,
                match_level="mentioned_only",
                depth=1,
                evidence_quote=quote,
                quote_verified=True,
                resume_text=resume_text,
                importance=comp.get("importance", "standard"),
                source=comp.get("source", "stated"),
                verification_source="legacy_section_classifier",
                acceptable_alternatives=comp.get("acceptable_alternatives", []),
            )
        else:
            rec = classify_single_competency(
                comp_name=c_name,
                match_level="not_evidenced",
                depth=0,
                evidence_quote="",
                quote_verified=False,
                resume_text=resume_text,
                importance=comp.get("importance", "standard"),
                source=comp.get("source", "stated"),
                acceptable_alternatives=comp.get("acceptable_alternatives", []),
            )
        canonical_list.append(rec)

    return deduplicate_canonical_competencies(canonical_list)


def derive_skill_buckets(canonical_competencies: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Derives strictly disjoint skill buckets from canonical classifications:
      - demonstrated_skills (PROVEN): ONLY DIRECT_PROVEN (1.00 credit)
      - partial_skills: PARTIAL (0.60 credit) — never labeled PROVEN or missing
      - mentioned_only_skills: MENTIONED_ONLY (0.40 credit)
      - missing_required: NOT_EVIDENCED (0.00 credit) stated competencies
    """
    demonstrated: Dict[str, str] = {}
    partial: Dict[str, str] = {}
    mentioned_only: Dict[str, str] = {}
    missing_required: List[str] = []

    for c in canonical_competencies:
        name = c["name"]
        cls = c["classification"]
        quote = c.get("evidence_quote") or ""
        if cls == EvidenceClassification.DIRECT_PROVEN.value:
            demonstrated[name] = quote or "Demonstrated in project or work experience."
        elif cls == EvidenceClassification.PARTIAL.value:
            partial[name] = quote or "Partially demonstrated in resume."
        elif cls == EvidenceClassification.MENTIONED_ONLY.value:
            mentioned_only[name] = quote or "Listed in Skills section without project or work proof."
        elif cls == EvidenceClassification.NOT_EVIDENCED.value:
            if c.get("source", "stated") == "stated":
                missing_required.append(name)

    evidenced_keys = set()
    for k in list(demonstrated.keys()) + list(partial.keys()) + list(mentioned_only.keys()):
        k_low = k.lower().strip()
        evidenced_keys.add(k_low)
        evidenced_keys.add(canonical_taxonomy_key(k_low))
        for nk in normalize_skills([k_low]):
            evidenced_keys.add(nk.lower().strip())

    clean_missing = []
    for m_name in missing_required:
        m_low = m_name.lower().strip()
        m_norms = {m_low, canonical_taxonomy_key(m_low)} | {nk.lower().strip() for nk in normalize_skills([m_low])}
        if m_norms & evidenced_keys:
            continue
        clean_missing.append(m_name)

    return {
        "demonstrated_skills": demonstrated,
        "partial_skills": partial,
        "mentioned_only_skills": mentioned_only,
        "missing_required": clean_missing,
    }


def derive_insights_from_canonical(
    canonical_competencies: List[Dict[str, Any]],
    role_title: str = "Target Role",
    seniority: str = "mid",
    merged_competencies: Optional[List[Dict[str, Any]]] = None,
    experience_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, List[str]]:
    """
    Synthesizes candidate-specific, evidence-driven Strengths, Weaknesses, and
    Recommendations strictly from finalized canonical competency results, JD context,
    and verified experience facts.
    """
    deduped = deduplicate_canonical_competencies(canonical_competencies)
    comp_meta = {
        (m.get("name") or "").lower().strip(): m
        for m in (merged_competencies or [])
        if m.get("name")
    }

    proven = [c for c in deduped if c["classification"] == EvidenceClassification.DIRECT_PROVEN.value]
    partial = [c for c in deduped if c["classification"] == EvidenceClassification.PARTIAL.value]
    mentioned = [c for c in deduped if c["classification"] == EvidenceClassification.MENTIONED_ONLY.value]
    missing = [
        c for c in deduped
        if c["classification"] == EvidenceClassification.NOT_EVIDENCED.value and c.get("source", "stated") == "stated"
    ]

    # 1. STRENGTHS: individual evidence-backed competencies (or unified snippet only when truly same contribution)
    strengths: List[str] = []
    seen_strength_keys = set()
    for c in sorted(proven, key=lambda x: (1 if x.get("importance") == "must" else 0, x.get("depth", 0)), reverse=True):
        t_key = canonical_taxonomy_key(c["name"])
        if t_key in seen_strength_keys:
            continue
        seen_strength_keys.add(t_key)

        snippet = (c.get("evidence_quote") or "").strip()
        loc = c.get("source_location") or "Resume"
        meta = comp_meta.get(c["name"].lower().strip(), {})
        jd_ctx = (meta.get("jd_context") or "").strip()
        role_relevance = (
            f"supporting the required {role_title} expectation ({jd_ctx[:70]})"
            if jd_ctx
            else (
                f"directly supporting core {role_title} requirements"
                if c.get("importance") == "must"
                else f"aligning with {role_title} technical needs"
            )
        )
        if snippet:
            short_snip = snippet[:130] + ("..." if len(snippet) > 130 else "")
            strengths.append(
                f"{c['name']}: Applied in {loc} (depth {c.get('depth', 0)}/4) — \"{short_snip}\", {role_relevance}."
            )
        else:
            strengths.append(
                f"{c['name']}: Evidenced in {loc} (depth {c.get('depth', 0)}/4), {role_relevance}."
            )
        if len(strengths) >= 4:
            break

    if not strengths:
        if partial:
            part_items = [f"{c['name']} ({c.get('source_location', 'Resume')})" for c in partial[:3]]
            strengths.append(
                f"Limited to partial or transferable evidence in {', '.join(part_items)}; no fully proven {role_title} competencies verified."
            )
        else:
            strengths.append(
                f"Insufficient verified project or work evidence in the resume to establish {role_title} strengths."
            )

    # 2. WEAKNESSES: non-overlapping, clearly distinguishing completely missing vs partial vs mentioned-only
    weaknesses: List[str] = []
    missing_must = [c for c in missing if c.get("importance") == "must"]
    missing_std = [c for c in missing if c.get("importance") != "must"]

    if missing_must:
        names = ", ".join(c["name"] for c in missing_must[:4])
        weaknesses.append(
            f"No resume evidence found for mandatory {role_title} requirement(s): {names} — a critical gap for this role."
        )
    if missing_std:
        names = ", ".join(c["name"] for c in missing_std[:4])
        weaknesses.append(
            f"Completely missing resume evidence for required {role_title} skill(s): {names}."
        )

    if mentioned:
        ment_names = ", ".join(c["name"] for c in mentioned[:4])
        weaknesses.append(
            f"Listed in Skills/Keywords without practical project or work proof: {ment_names} — implementation proficiency for {role_title} remains unverified."
        )

    if partial:
        part_names = ", ".join(c["name"] for c in partial[:3])
        weaknesses.append(
            f"Partially evidenced (0.60 credit, not fully proven): {part_names} — requires validation against {seniority}-level {role_title} depth."
        )

    overclaimed = [
        c for c in deduped
        if c.get("claimed_level") == "advanced" and c["classification"] in (
            EvidenceClassification.MENTIONED_ONLY.value, EvidenceClassification.PARTIAL.value
        )
    ]
    if overclaimed:
        oc_names = ", ".join(c["name"] for c in overclaimed[:3])
        weaknesses.append(
            f"Claimed advanced proficiency in {oc_names} is not backed by corresponding production or project depth."
        )

    if experience_info:
        total_exp = float(experience_info.get("total_experience", experience_info.get("years", 0.0)) or 0.0)
        is_intern_only = bool(experience_info.get("is_internship_only", False))
        sen_l = seniority.lower().strip()
        if is_intern_only and sen_l not in ("intern", "entry"):
            weaknesses.append(
                f"Detected {total_exp:.1f} years of internship-only experience, below full-time expectations for a {seniority}-level {role_title}."
            )
        elif sen_l == "mid" and total_exp < 2.0 and experience_info.get("source") != "none":
            weaknesses.append(
                f"Detected {total_exp:.1f} years of experience, below typical mid-level {role_title} tenure (2+ years)."
            )
        elif sen_l in ("senior", "lead") and total_exp < 5.0 and experience_info.get("source") != "none":
            weaknesses.append(
                f"Detected {total_exp:.1f} years of experience, below {sen_l}-level {role_title} expectations."
            )

    if not weaknesses:
        weaknesses.append(f"No critical competency or experience gaps identified against evaluated {role_title} requirements.")

    # 3. RECOMMENDATIONS: derived strictly from finalized assessment & actual gaps
    recommendations: List[str] = []

    proven_with_quote = [c for c in proven if (c.get("evidence_quote") or "").strip()]
    if proven_with_quote:
        top_c = proven_with_quote[0]
        short_s = top_c["evidence_quote"].strip()[:90]
        if len(top_c["evidence_quote"].strip()) > 90:
            short_s += "..."
        recommendations.append(
            f"Ask candidate to walk through architectural decisions and trade-offs in \"{short_s}\" ({top_c['name']})."
        )

    if mentioned:
        ment_names = ", ".join(c["name"] for c in mentioned[:3])
        recommendations.append(
            f"Probe practical hands-on implementation with coding/design follow-ups for mentioned-only skills: {ment_names}."
        )

    if partial:
        part_names = ", ".join(c["name"] for c in partial[:3])
        recommendations.append(
            f"Validate production depth and direct transferability for partially evidenced skills: {part_names}."
        )

    if missing_must or missing_std:
        gap_list = [c["name"] for c in (missing_must + missing_std)[:3]]
        recommendations.append(
            f"Assess foundational knowledge and ramp-up readiness for missing {role_title} requirements: {', '.join(gap_list)}."
        )

    if overclaimed:
        recommendations.append(
            f"Verify claimed advanced proficiency against limited resume evidence for: {', '.join(c['name'] for c in overclaimed[:3])}."
        )

    if not recommendations:
        recommendations.append(
            f"Insufficient resume evidence for targeted technical probing; conduct an initial screening to establish baseline {role_title} project history."
        )

    return {
        "strengths": strengths,
        "weaknesses": weaknesses,
        "recommendations": recommendations,
    }
