# NLP_Engine/model_singleton.py
import threading

_model = None
_model_lock = threading.Lock()
_spacy_nlp = None
_spacy_lock = threading.Lock()


def get_model():
    """Thread-safe lazy singleton loader for the SentenceTransformer embedding model."""
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                from sentence_transformers import SentenceTransformer

                try:
                    _model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
                except Exception:
                    _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def get_spacy_nlp():
    """Thread-safe lazy singleton loader for SpaCy en_core_web_sm."""
    global _spacy_nlp
    if _spacy_nlp is None:
        with _spacy_lock:
            if _spacy_nlp is None:
                import spacy

                _spacy_nlp = spacy.load("en_core_web_sm")
    return _spacy_nlp