import threading
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from NLP_Engine.model_singleton import get_model
from NLP_Engine.skill_synonyms import are_distinct_siblings

# Load embedding model
model = get_model()

# Thread-safe cache for skill embeddings
_skill_cache = {}
_skill_cache_lock = threading.Lock()

SEMANTIC_MATCH_BLACKLIST = {("sql", "sap"), ("sales", "scala"), ("r", "c"), ("go", "c")}


def _ensure_skill_embeddings(skills):
    unique = [s for s in dict.fromkeys(skills) if s]
    with _skill_cache_lock:
        missing = [s for s in unique if s not in _skill_cache]
    if missing:
        encoded = np.asarray(
            model.encode(missing, convert_to_tensor=False, show_progress_bar=False),
            dtype=np.float32,
        )
        with _skill_cache_lock:
            for sk, emb in zip(missing, encoded):
                _skill_cache[sk] = emb


def are_skills_similar(skill1, skill2, threshold=0.65):
    """
    Check semantic similarity between two skills.
    Returns True if similarity >= threshold
    """
    _ensure_skill_embeddings([skill1, skill2])
    with _skill_cache_lock:
        emb1 = _skill_cache[skill1]
        emb2 = _skill_cache[skill2]

    similarity = cosine_similarity([emb1], [emb2])[0][0]
    return similarity >= threshold


def find_semantic_skill_matches(required_skills, resume_skills, threshold=0.70):  # raise to 0.70
    req_list = [s for s in required_skills if len(s) >= 4]
    res_list = [s for s in resume_skills if len(s) >= 4]
    if not req_list or not res_list:
        return {}

    _ensure_skill_embeddings(req_list + res_list)
    with _skill_cache_lock:
        req_mat = np.vstack([_skill_cache[s] for s in req_list]).astype(np.float32)
        res_mat = np.vstack([_skill_cache[s] for s in res_list]).astype(np.float32)

    req_norms = np.linalg.norm(req_mat, axis=1, keepdims=True)
    req_norms = np.where(req_norms == 0, 1.0, req_norms)
    res_norms = np.linalg.norm(res_mat, axis=1, keepdims=True)
    res_norms = np.where(res_norms == 0, 1.0, res_norms)

    sim_matrix = np.dot(req_mat / req_norms, (res_mat / res_norms).T)

    semantic_matches = {}
    for i, req_skill in enumerate(req_list):
        best_res = None
        best_sim = threshold
        for j, res_skill in enumerate(res_list):
            if req_skill == res_skill:
                continue
            sim = float(sim_matrix[i, j])
            if sim < best_sim:
                continue
            pair = tuple(sorted([req_skill, res_skill]))
            if pair in SEMANTIC_MATCH_BLACKLIST or are_distinct_siblings(req_skill, res_skill):
                continue
            best_sim = sim
            best_res = res_skill
        if best_res is not None:
            semantic_matches[req_skill] = best_res
    return semantic_matches