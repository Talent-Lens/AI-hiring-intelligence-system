# NLP_Engine/jd/sufficiency.py
import re
from typing import Tuple, List
from NLP_Engine.core.ambiguous_guard import validate_ambiguous_skill, is_stoplisted

TECH_INDICATORS = [
    "python", "java", "c++", "c#", "golang", "go", "rust", "typescript", "javascript",
    "fastapi", "django", "flask", "react", "node", "angular", "vue", "spring",
    "sql", "postgresql", "mysql", "mongodb", "redis", "elasticsearch",
    "docker", "kubernetes", "aws", "gcp", "azure", "ci/cd", "git", "linux",
    "pytorch", "tensorflow", "scikit-learn", "spark", "kafka", "pandas", "numpy"
]

DOMAIN_INDICATORS = [
    "microservices", "distributed systems", "rest api", "graphql", "system design",
    "deep learning", "machine learning", "natural language processing", "computer vision",
    "data pipeline", "etl", "object-oriented", "data structures", "algorithms",
    "cloud infrastructure", "database optimization", "scalability", "concurrency"
]

def compute_jd_sufficiency(job_text: str, concrete_skill_count: int = 0) -> Tuple[int, str]:
    """
    Computes a deterministic heuristic sufficiency score (0-100) indicating
    whether a Job Description is detailed and concrete enough for strict screening.
    Routes stack detection through the ambiguous token guard and stoplist.
    """
    text_lower = job_text.lower()
    score = 0
    reasons: List[str] = []

    # 1. Concrete Skill Count (0-35 points)
    if concrete_skill_count >= 6:
        score += 35
        reasons.append(f"{concrete_skill_count} concrete skills found (+35)")
    elif concrete_skill_count >= 4:
        score += 25
        reasons.append(f"{concrete_skill_count} concrete skills found (+25)")
    elif concrete_skill_count >= 1:
        score += 10
        reasons.append(f"{concrete_skill_count} concrete skills found (+10)")
    else:
        reasons.append("0 concrete technical skills detected (0)")

    # 2. Section Structure (0-15 points)
    has_resp = bool(re.search(r'\b(responsibilities|what you(?:\'ll| will) do|duties)\b', text_lower))
    has_req = bool(re.search(r'\b(requirements|qualifications|what we(?:\'re| are) looking for|skills)\b', text_lower))

    if has_resp and has_req:
        score += 15
        reasons.append("structured responsibilities and requirements (+15)")
    elif has_resp or has_req:
        score += 5
        reasons.append("partial section structure (+5)")
    else:
        reasons.append("no standard section headers (0)")

    # 3. Stack Specificity Guarded (0-20 points)
    stack_matches = []
    sentences = re.split(r"[.\n]", text_lower)
    for t in TECH_INDICATORS:
        if is_stoplisted(t):
            continue
        pattern = r'\b' + re.escape(t) + r'\b'
        for s in sentences:
            if re.search(pattern, s):
                # Validate ambiguous token context (e.g. 'go', 'rust', 'swift', 'c')
                if validate_ambiguous_skill(t, text_lower, s):
                    stack_matches.append(t)
                    break

    if len(stack_matches) >= 3:
        score += 20
        reasons.append(f"concrete stack mentioned ({', '.join(stack_matches)}) (+20)")
    elif len(stack_matches) >= 1:
        score += 10
        reasons.append(f"minimal stack mentioned ({', '.join(stack_matches[:2])}) (+10)")
    else:
        reasons.append("no concrete tech stack named (0)")

    # 4. Domain Competencies (0-20 points)
    domain_matches = [d for d in DOMAIN_INDICATORS if d in text_lower]
    if len(domain_matches) >= 2:
        score += 20
        reasons.append(f"technical domain concepts found ({', '.join(domain_matches[:3])}) (+20)")
    elif len(domain_matches) >= 1:
        score += 10
        reasons.append(f"single domain concept found ({domain_matches[0]}) (+10)")
    else:
        reasons.append("lacks explicit domain competency concepts (0)")

    # 5. Seniority Signals (0-10 points)
    has_seniority = bool(re.search(r'\b(intern|internship|entry|junior|mid|senior|lead|architect|\d+\+?\s*years?)\b', text_lower))
    if has_seniority:
        score += 10
        reasons.append("seniority/experience guidance stated (+10)")

    score = min(max(score, 0), 100)
    summary_reason = "; ".join(reasons)
    return score, summary_reason
