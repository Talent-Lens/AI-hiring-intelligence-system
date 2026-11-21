# NLP_Engine/core/chunk_semantic.py
import re
import numpy as np
from typing import List, Dict, Any, Tuple
from NLP_Engine.model_singleton import get_model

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
    Returns:
        Dict mapping competency name -> {
            'best_chunk': str,
            'similarity': float (0.0 - 1.0)
        }
    """
    chunks = chunk_text(resume_text)
    if not chunks or not competencies:
        return {}

    model = get_model()
    # Batch encode all resume chunks
    chunk_embeddings = model.encode(chunks, convert_to_tensor=False, show_progress_bar=False)

    results = {}
    for comp in competencies:
        comp_name = comp["name"]
        desc = comp.get("description") or f"{comp_name} technical skills and engineering experience"
        comp_embedding = model.encode(desc, convert_to_tensor=False, show_progress_bar=False)

        best_sim = -1.0
        best_chunk = ""

        for idx, c_emb in enumerate(chunk_embeddings):
            sim = cosine_similarity(comp_embedding, c_emb)
            if sim > best_sim:
                best_sim = sim
                best_chunk = chunks[idx]

        results[comp_name] = {
            "best_chunk": best_chunk,
            "similarity": max(0.0, round(best_sim, 4))
        }

    return results
