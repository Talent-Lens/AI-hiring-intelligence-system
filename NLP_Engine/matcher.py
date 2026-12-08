import hashlib
import os
import threading
import yaml
import logging
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from Backend.redis_client import BoundedInMemoryTTL, redis_get_json, redis_set_json
from NLP_Engine.skill_synonyms import normalize_skills
from NLP_Engine.skill_similarity import find_semantic_skill_matches
from NLP_Engine.explanation_engine import generate_candidate_insights
from NLP_Engine.skill_extractor import classify_skills_by_section
from NLP_Engine.evidence_mapper import extract_semantic_evidence
from NLP_Engine.skill_db import MASTER_SKILLS
from NLP_Engine.experience_extractor import extract_required_experience
from NLP_Engine.jd.jd_profile import CONCEPT_PHRASES
SOFT_SKILLS = MASTER_SKILLS["soft_skills"]
CONCEPT_SKILLS = set(s.lower().strip() for s in CONCEPT_PHRASES)

logger = logging.getLogger(__name__)

_CONFIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "config"))

def load_scoring_config():
    path = os.path.join(_CONFIG_DIR, "scoring.yaml")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        except Exception as e:
            logger.warning(f"[Matcher] Error reading scoring.yaml: {e}")
    return {"thresholds": {"min_concrete_skills_for_rule_score": 4}}

_SCORING_CFG = load_scoring_config()
MIN_CONCRETE_SKILLS = _SCORING_CFG.get("thresholds", {}).get("min_concrete_skills_for_rule_score", 4)
JD_SUFFICIENCY_THRESHOLD = _SCORING_CFG.get("thresholds", {}).get("jd_sufficiency_threshold", 40)
from NLP_Engine.jd.sufficiency import compute_jd_sufficiency
# ----------------------------
# LOAD MODEL (Lazy Singleton)
# ----------------------------
from NLP_Engine.model_singleton import get_model

# ----------------------------
# SEMANTIC SCORE (Chunked + Redis TTL Cached)
# ----------------------------
_local_embedding_cache = BoundedInMemoryTTL(maxsize=512)
_embedding_cache_lock = threading.Lock()
_EMB_CACHE_TTL_SECONDS = 7 * 86400


def _chunk_for_embedding(text: str, chunk_words: int = 120, overlap_words: int = 25):
    """Splits long text into overlapping ~120-word windows so content past 256 tokens is never truncated."""
    words = str(text or "").split()
    if not words:
        return [""]
    if len(words) <= chunk_words:
        return [" ".join(words)]
    stride = max(1, chunk_words - overlap_words)
    chunks = []
    for start in range(0, len(words), stride):
        window = words[start : start + chunk_words]
        if window:
            chunks.append(" ".join(window))
        if start + chunk_words >= len(words):
            break
    return chunks


def _get_chunk_embeddings(text: str):
    norm_text = str(text or "")
    digest = hashlib.sha256(norm_text.encode("utf-8")).hexdigest()
    cache_key = f"emb:v2:{digest}"

    cached = redis_get_json(cache_key)
    if cached is not None:
        return np.asarray(cached, dtype=np.float32)

    with _embedding_cache_lock:
        mem_hit = _local_embedding_cache.get(cache_key)
    if mem_hit is not None:
        return mem_hit

    model = get_model()
    chunks = _chunk_for_embedding(norm_text)
    embeddings = np.asarray(
        model.encode(chunks, batch_size=32, convert_to_tensor=False, show_progress_bar=False),
        dtype=np.float32,
    )
    if embeddings.ndim == 1:
        embeddings = embeddings.reshape(1, -1)

    with _embedding_cache_lock:
        _local_embedding_cache.set(cache_key, embeddings, ttl_seconds=_EMB_CACHE_TTL_SECONDS)
    redis_set_json(cache_key, embeddings.tolist(), ttl_seconds=_EMB_CACHE_TTL_SECONDS)
    return embeddings


def compute_semantic_score(job_text, resume_text):
    job_embeddings = _get_chunk_embeddings(job_text)
    resume_embeddings = _get_chunk_embeddings(resume_text)

    sim_matrix = np.asarray(cosine_similarity(job_embeddings, resume_embeddings), dtype=np.float32)
    if sim_matrix.size == 0:
        return 0.0
    if sim_matrix.shape == (1, 1):
        similarity = float(sim_matrix[0][0])
    else:
        # Per-JD-chunk best alignment across ALL resume chunks (captures page 2+ skills cleanly)
        row_maxes = np.max(sim_matrix, axis=1)
        top_k = max(1, (len(row_maxes) + 1) // 2)
        top_sorted = np.sort(row_maxes)[::-1][:top_k]
        similarity = float(0.35 * float(np.max(row_maxes)) + 0.65 * float(np.mean(top_sorted)))

    return float(max(0.0, min(1.0, similarity)))


# ----------------------------
# RULE-BASED SCORE
# ----------------------------
def compute_rule_score(required_skills, resume_skills, skill_weights):

    if not required_skills:
        return 0.0, [], [], {}, 0

    matched_required = required_skills.intersection(resume_skills)
    missing_required = required_skills.difference(resume_skills)

    # ---------------- SEMANTIC SKILL MATCH ----------------
    semantic_skill_matches = find_semantic_skill_matches(
        missing_required,
        resume_skills
    )

    for req_skill, res_skill in semantic_skill_matches.items():
        matched_required.add(req_skill)
        if req_skill in missing_required:
            missing_required.discard(req_skill)

    total_required = len(required_skills)
    if total_required > 0:
        skill_coverage = len(matched_required) / total_required
    else:
        skill_coverage = 0

    matched_required = sorted(matched_required)
    missing_required = sorted(missing_required)

    total_weight = sum(skill_weights.get(skill, 1) for skill in required_skills)

    if total_weight == 0:
        return 0.0, list(matched_required), list(missing_required), semantic_skill_matches, skill_coverage

    matched_weight = sum(skill_weights.get(skill, 1) for skill in matched_required)

    rule_score = matched_weight / total_weight

    return rule_score, list(matched_required), list(missing_required), semantic_skill_matches, skill_coverage



# ----------------------------
# MATCH FUNCTION
# ----------------------------
def match_resume_to_job(
    job_data,
    resume_data,
    semantic_weight=0.4,
    rule_weight=0.6,
    fast_mode=False,
):

    job_text = job_data["text"]
    skill_weights = job_data.get("skill_weights", {})
    required_skills = set(normalize_skills(skill_weights))

    resume_text = resume_data["text"]
    resume_skills = set(normalize_skills(resume_data["skills"]))

    scoring_cfg = load_scoring_config()
    legacy_include_concepts = scoring_cfg.get("legacy_include_concepts", False)

    if not legacy_include_concepts:
        # Exclude high-level architecture/concept phrases from rule score and penalties
        rule_skill_weights = {
            s: w for s, w in skill_weights.items()
            if s.lower().strip() not in CONCEPT_SKILLS
        }
        rule_required_skills = set(normalize_skills(rule_skill_weights))
    else:
        rule_skill_weights = skill_weights
        rule_required_skills = required_skills

    # 1️⃣ Rule Score
    rule_score, matched_rule, missing_rule, semantic_skill_matches, rule_coverage = compute_rule_score(
        rule_required_skills,
        resume_skills,
        rule_skill_weights,
    )

    # Concrete skill count check (threshold from config/scoring.yaml)
    concrete_skills = [s for s in rule_skill_weights if s not in SOFT_SKILLS]
    concrete_skill_count = len(concrete_skills)
    rule_score_applicable = (concrete_skill_count >= MIN_CONCRETE_SKILLS)

    score_basis = "rule+semantic" if rule_score_applicable else "semantic_only"

    # Compute deterministic JD sufficiency
    jd_sufficiency_score, jd_sufficiency_reason = compute_jd_sufficiency(
        job_data.get("text", ""), concrete_skill_count
    )
    low_confidence = (score_basis == "semantic_only" or jd_sufficiency_score < JD_SUFFICIENCY_THRESHOLD)

    if not rule_score_applicable:
        semantic_weight, rule_weight = 1.0, 0.0
        rule_score_display = "N/A"
        rule_score_note = f"Not applicable: fewer than {MIN_CONCRETE_SKILLS} concrete skills found in JD; weight redistributed to semantic score"
    else:
        rule_score_display = f"{int(round(rule_score, 2) * 100)}%"
        rule_score_note = "Applicable"
        if len(rule_skill_weights) >= 15:
            semantic_weight, rule_weight = 0.25, 0.75
        elif len(rule_skill_weights) >= 8:
            semantic_weight, rule_weight = 0.35, 0.65
        else:
            semantic_weight, rule_weight = 0.50, 0.50

    # Safety check
    if round(semantic_weight + rule_weight, 2) != 1.0:
        raise ValueError("semantic_weight + rule_weight must equal 1.0")

    # Keep concepts visible elsewhere (display lists, insights, full coverage)
    matched_required = set(normalize_skills(skill_weights)).intersection(resume_skills)
    missing_required = set(normalize_skills(skill_weights)).difference(resume_skills)
    for req_s, res_s in semantic_skill_matches.items():
        matched_required.add(req_s)
        missing_required.discard(req_s)
    skill_coverage = len(matched_required) / len(skill_weights) if skill_weights else 0.0

    matched_required = sorted(matched_required)
    missing_required = sorted(missing_required)

    # Classified Skills & Evidence Mapping (skip heavy sentence-level semantic evidence in fast_mode when LLM decision layer provides canonical evidence)
    categorized_skills = classify_skills_by_section(resume_text, required_skills, semantic_skill_matches)
    semantic_evidence = [] if fast_mode else extract_semantic_evidence(job_text, resume_text)
    skill_gap = {
        "matched_skills": matched_required,
        "missing_skills": missing_required,
        "critical_skill_gaps": [s for s in missing_required if job_data["skill_weights"].get(s, 0) >= 3],
        "moderate_skill_gaps": [s for s in missing_required if 2 <= job_data["skill_weights"].get(s, 0) < 3],
        "minor_skill_gaps": [s for s in missing_required if job_data["skill_weights"].get(s, 0) < 2],
    }

    # 2️⃣ Semantic Score
    semantic_score = float(max(0.0, min(1.0, compute_semantic_score(job_text, resume_text))))

    # 3️⃣ Hybrid Base Score
    base_score = min(1.0, max(0.0, (semantic_weight * semantic_score) + (rule_weight * rule_score)))

    # ---------------- EXPERIENCE BONUS ----------------
    experience = resume_data.get("total_experience", 0)
    experience_source = resume_data.get("experience_source", "calculated")
    required_experience = extract_required_experience(job_data["text"])["years"]

    # exp_ratio = 1.0 → candidate meets bar exactly
    # exp_ratio > 1.0 → overqualified (capped at 1.5x)
    # exp_ratio < 1.0 → under the bar → no bonus
    exp_ratio = min(experience / max(required_experience, 1), 1.5)

    if exp_ratio >= 1.0:
        full_bonus = min((exp_ratio - 1.0) * 0.08, 0.08)
    # "unknown" or "none" source means no real signal was found at all — don't reward it.
    # "claimed" (a stated "X years experience" with no date ranges) gets a
    # reduced bonus since it's unverified. "calculated" (real date ranges
    # found in the resume) gets the full bonus.
        if experience_source in ("unknown", "none"):
            experience_bonus = 0.0
        elif experience_source == "claimed":
            experience_bonus = full_bonus * 0.5
        else:
            experience_bonus = full_bonus
    else:
        experience_bonus = 0.0

    pre_penalty_score = min(1.0, max(0.0, base_score + experience_bonus))

    # ---------------- MANDATORY SKILL LOGIC ----------------
    mandatory_skills = [
        skill for skill, weight in rule_skill_weights.items()
        if weight == 3
    ]

    mandatory_missing = [
        skill for skill in missing_rule
        if skill in mandatory_skills
    ]

    # Mandatory Match Bonus
    if mandatory_skills and len(mandatory_missing) == 0:
        pre_penalty_score = min(1.0, max(0.0, pre_penalty_score + 0.05))

    # ---------------- TIERED PENALTY SYSTEM ----------------
    penalty_multiplier = 1.0

    if mandatory_skills and rule_score_applicable:
        penalty_ratio = len(mandatory_missing) / len(mandatory_skills)

        if penalty_ratio >= 0.75:
            penalty_multiplier = 0.4
        elif penalty_ratio >= 0.5:
            penalty_multiplier = 0.6
        elif penalty_ratio > 0:
            penalty_multiplier = 0.8

    if rule_score < 0.20 and semantic_score > 0.30 and rule_score_applicable:
        penalty_multiplier = max(penalty_multiplier, 0.75)

    final_score = min(1.0, max(0.0, pre_penalty_score * penalty_multiplier))

    # ---------------- MATCH CATEGORY ----------------
    if final_score >= 0.75:
        category = "Strong Match"
    elif final_score >= 0.50:
        category = "Moderate Match"
    elif final_score >= 0.30:
        category = "Weak Match"
    else:
        category = "Very Weak Match"

    # ---------------- EXPLANATION METRICS ----------------
    mandatory_match_percentage = (
        (len(mandatory_skills) - len(mandatory_missing)) / len(mandatory_skills)
        if mandatory_skills and rule_score_applicable else 1.0
    )
    # ---------------- RELIABILITY FLAG ----------------
    reliability_flag = None
    if rule_score < 0.2 and semantic_score > 0.3 and rule_score_applicable:
        reliability_flag = "low_keyword_overlap_possible_vocabulary_mismatch"
    elif len(job_data.get("skill_weights", {})) < 5:
        reliability_flag = "sparse_job_description_low_confidence"

    # Filter soft skills and strictly exclude any evidenced/matched skills from missing lists
    evidenced_norm = {
        s.lower().strip()
        for s in (
            list(categorized_skills["Demonstrated"].keys())
            + list(categorized_skills["Mentioned Only"].keys())
            + list(matched_required)
        )
    }
    evidenced_norm.update(normalize_skills(evidenced_norm))

    missing_required_display = [
        skill for skill in missing_required
        if skill not in SOFT_SKILLS and skill.lower().strip() not in evidenced_norm
    ]
    missing_skills_clean = [
        skill for skill in categorized_skills["Not Found"]
        if skill not in SOFT_SKILLS and skill.lower().strip() not in evidenced_norm
    ]

    matched_required_display = matched_required

    candidate_insights = {} if fast_mode else generate_candidate_insights(
        {
            "semantic_score": semantic_score,
            "total_experience": experience,
            "rule_score": rule_score if rule_score_applicable else 0.5,
            "demonstrated_skills": categorized_skills["Demonstrated"],
            "mentioned_only_skills": categorized_skills["Mentioned Only"],
            "role_level": job_data.get("role_level", "mid")
        },
        {
            "matched_skills": list(matched_required) if isinstance(matched_required, set) else matched_required,
            "missing_skills": missing_required_display
        },
        job_data=job_data
    )

    return {
        "final_score": round(final_score, 4),
        "score_basis": score_basis,
        "low_confidence": low_confidence,
        "jd_sufficiency_score": jd_sufficiency_score,
        "jd_sufficiency_reason": jd_sufficiency_reason,
        "reliability_flag": reliability_flag,
        "base_score": round(base_score, 4),
        "experience_bonus": round(experience_bonus, 4),
        "pre_penalty_score": round(pre_penalty_score, 4),
        "rule_score": round(rule_score, 4) if rule_score_applicable else 0.0,
        "rule_score_applicable": rule_score_applicable,
        "rule_score_display": rule_score_display,
        "rule_score_note": rule_score_note,
        "semantic_score": round(semantic_score, 4),
        "matched_required": matched_required_display,
        "missing_required": missing_required_display,
        "skill_coverage": skill_coverage,
        "skill_gap_analysis": skill_gap,
        "semantic_skill_matches": semantic_skill_matches,
        "match_category": category,
        "demonstrated_skills": categorized_skills["Demonstrated"],
        "mentioned_only_skills": categorized_skills["Mentioned Only"],
        "missing_skills": missing_skills_clean,
        "semantic_evidence": semantic_evidence,
        "candidate_insights": candidate_insights,
        "skill_evidence": {**categorized_skills["Demonstrated"], **categorized_skills["Mentioned Only"]},
        "explanation": {
            "semantic_contribution": round(semantic_weight * semantic_score, 4),
            "rule_contribution": round(rule_weight * rule_score, 4) if rule_score_applicable else 0.0,
            "rule_score_applicable": rule_score_applicable,
            "experience_bonus": round(experience_bonus, 4),
            "candidate_experience_years": experience,
            "experience_source": experience_source, 
            "required_experience_years": required_experience,
            "mandatory_missing_count": len(mandatory_missing) if rule_score_applicable else 0,
            "mandatory_match_percentage": round(mandatory_match_percentage, 2) if rule_score_applicable else 1.0,
            "penalty_multiplier": round(penalty_multiplier, 4)
        }
    }