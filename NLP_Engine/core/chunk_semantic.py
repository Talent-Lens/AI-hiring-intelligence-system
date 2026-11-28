# NLP_Engine/core/chunk_semantic.py
import re
import threading
import numpy as np
from typing import List, Dict, Any
from NLP_Engine.model_singleton import get_model

_COMP_EMB_CACHE: Dict[str, np.ndarray] = {}
_COMP_CACHE_LOCK = threading.Lock()


def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(np.dot(v1, v2) / (norm1 * norm2))


def chunk_text(text: str) -> List[str]:
    """Splits resume text into meaningful sentence and bullet chunks."""
    raw_lines = re.split(r'[\n•*·-]', text)
    chunks = []
    for l in raw_lines:
        line_clean = re.sub(r'\s+', ' ', l).strip()
        if len(line_clean) >= 15:
            # Further split very long paragraphs into sentences
            if len(line_clean) > 200:
                sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', line_clean) if len(s.strip()) >= 15]
                chunks.extend(sentences)
            else:
                chunks.append(line_clean)
    return chunks


def compute_chunk_semantic_matches(
    resume_text: str,
    competencies: List[Dict[str, Any]]
) -> Dict[str, Dict[str, Any]]:
    """
    Computes max-pooled sentence-level semantic match for each competency.
    Batches and caches competency description embeddings to avoid repeated model.encode() overhead.
    """
    chunks = chunk_text(resume_text)
    if not chunks or not competencies:
        return {}

    model = get_model()
    chunk_embeddings = np.asarray(
        model.encode(chunks, convert_to_tensor=False, show_progress_bar=False),
        dtype=np.float32,
    )

    descs = [
        comp.get("description") or f"{comp['name']} technical skills and engineering experience"
        for comp in competencies
    ]

    with _COMP_CACHE_LOCK:
        missing_descs = [d for d in dict.fromkeys(descs) if d not in _COMP_EMB_CACHE]

    if missing_descs:
        encoded = np.asarray(
            model.encode(missing_descs, convert_to_tensor=False, show_progress_bar=False),
            dtype=np.float32,
        )
        with _COMP_CACHE_LOCK:
            for d, emb in zip(missing_descs, encoded):
                _COMP_EMB_CACHE[d] = emb

    with _COMP_CACHE_LOCK:
        comp_embeddings = np.vstack([_COMP_EMB_CACHE[d] for d in descs])

    # Vectorized cosine similarity matrix: (num_comps, num_chunks)
    c_norms = np.linalg.norm(chunk_embeddings, axis=1, keepdims=True)
    c_norms = np.where(c_norms == 0, 1.0, c_norms)
    chunk_unit = chunk_embeddings / c_norms

    k_norms = np.linalg.norm(comp_embeddings, axis=1, keepdims=True)
    k_norms = np.where(k_norms == 0, 1.0, k_norms)
    comp_unit = comp_embeddings / k_norms

    sim_matrix = np.dot(comp_unit, chunk_unit.T)

    results = {}
    for comp_idx, comp in enumerate(competencies):
        row = sim_matrix[comp_idx]
        best_idx = int(np.argmax(row))
        best_sim = float(row[best_idx])
        results[comp["name"]] = {
            "best_chunk": chunks[best_idx],
            "similarity": max(0.0, round(best_sim, 4))
        }

    return results
