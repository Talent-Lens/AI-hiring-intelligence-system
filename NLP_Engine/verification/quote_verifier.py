# NLP_Engine/verification/quote_verifier.py
import re
import logging
import unicodedata
from difflib import SequenceMatcher
from typing import Tuple, Optional, Dict, Any
from pathlib import Path
import yaml

logger = logging.getLogger(__name__)

try:
    from rapidfuzz import fuzz
    RAPIDFUZZ_AVAILABLE = True
except ImportError:
    RAPIDFUZZ_AVAILABLE = False

DEFAULT_SCORING_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "scoring.yaml"

def load_verification_thresholds() -> Dict[str, Any]:
    if DEFAULT_SCORING_PATH.exists():
        try:
            with open(DEFAULT_SCORING_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
                return data.get("thresholds", {})
        except Exception:
            pass
    return {
        "min_quote_words": 3,
        "max_quote_chars": 400,
        "quote_verification_threshold": 0.70
    }

class QuoteVerifier:
    """
    Validates that evidence quotes from LLMs actually exist in the candidate's resume text.
    Handles PDF hyphenation, line breaks, unicode quote/dash variations, and redactor mapping.
    Uses rapidfuzz by default if available with automatic fallback to optimized difflib.
    """

    def __init__(self, thresholds: Optional[Dict[str, Any]] = None, force_backend: Optional[str] = None):
        cfg = thresholds or load_verification_thresholds()
        self.min_words = cfg.get("min_quote_words", 3)
        self.max_chars = cfg.get("max_quote_chars", 400)
        self.match_threshold = cfg.get("quote_verification_threshold", 0.70)

        if force_backend == "difflib":
            self.use_rapidfuzz = False
        elif force_backend == "rapidfuzz":
            self.use_rapidfuzz = RAPIDFUZZ_AVAILABLE
        else:
            self.use_rapidfuzz = RAPIDFUZZ_AVAILABLE

        self.backend = "rapidfuzz" if self.use_rapidfuzz else "difflib"
        logger.info(f"QuoteVerifier initialized with backend: {self.backend}")

    @staticmethod
    def normalize_text(text: str) -> str:
        if not text:
            return ""
        # 1. Normalize unicode
        norm = unicodedata.normalize("NFKD", text)
        # 2. Normalize dashes and quotes
        norm = re.sub(r"[—–−]", "-", norm)
        norm = re.sub(r'[""«»]', '"', norm)
        norm = re.sub(r"[''`]", "'", norm)
        norm = re.sub(r"[•*·▪►]", " ", norm)
        # 3. Handle PDF line-break hyphenation (e.g. 'imple-\nmentation' -> 'implementation')
        norm = re.sub(r"(\w+)-\s*\n\s*(\w+)", r"\1\2", norm)
        # 4. Collapse whitespace
        norm = re.sub(r"\s+", " ", norm).strip()
        return norm

    def verify_quote(
        self,
        quote: str,
        original_resume_text: str,
        pii_mapping: Optional[Dict[str, str]] = None
    ) -> Tuple[bool, float, Tuple[int, int]]:
        """
        Verifies evidence quote against original resume text.
        Returns:
            Tuple of (verified: bool, match_score: float, (start_char, end_char))
        """
        if not quote or not quote.strip():
            return False, 0.0, (-1, -1)

        raw_quote = quote.strip()

        # If LLM returned a redacted placeholder (e.g. [CANDIDATE_NAME]), restore it for matching against original
        if pii_mapping:
            for placeholder, orig in pii_mapping.items():
                raw_quote = raw_quote.replace(placeholder, orig)

        words = raw_quote.split()
        if len(words) < self.min_words:
            # Quote is too short to be unique evidence
            return False, 0.0, (-1, -1)
        if len(raw_quote) > self.max_chars:
            # Quote is too long / whole-document dump
            return False, 0.0, (-1, -1)

        # 1. Exact Substring Match in Original Resume Text
        idx = original_resume_text.find(raw_quote)
        if idx != -1:
            return True, 1.0, (idx, idx + len(raw_quote))

        # 1b. Case-insensitive exact match
        idx_lower = original_resume_text.lower().find(raw_quote.lower())
        if idx_lower != -1:
            return True, 1.0, (idx_lower, idx_lower + len(raw_quote))

        # 2. Normalized Text Sliding Window Match
        norm_quote = self.normalize_text(raw_quote)
        norm_resume = self.normalize_text(original_resume_text)

        # Direct check on normalized text
        norm_idx = norm_resume.find(norm_quote)
        if norm_idx != -1:
            start_approx = max(0, int(norm_idx * (len(original_resume_text) / max(len(norm_resume), 1))))
            end_approx = min(len(original_resume_text), start_approx + len(raw_quote))
            return True, 0.95, (start_approx, end_approx)

        # 3. Fuzzy Matching
        if self.use_rapidfuzz:
            score = fuzz.partial_ratio(norm_quote, norm_resume) / 100.0
            verified = (score >= self.match_threshold)
            return verified, round(score, 3), (0, len(original_resume_text)) if verified else (-1, -1)

        # 3b. Optimized Fallback with difflib
        quote_len = len(norm_quote)
        best_ratio = 0.0
        best_pos = -1

        q_words = set(w.lower() for w in norm_quote.split() if len(w) > 2)
        step = max(1, quote_len // 2)

        for i in range(0, max(1, len(norm_resume) - quote_len + 1), step):
            window = norm_resume[i:i + quote_len + 25]
            w_words = set(w.lower() for w in window.split() if len(w) > 2)
            # Fast token overlap pre-filter before running expensive SequenceMatcher
            if len(q_words & w_words) / max(len(q_words), 1) < 0.40:
                continue

            ratio = SequenceMatcher(None, norm_quote, window).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_pos = i
                if best_ratio >= 0.95:
                    break

        verified = (best_ratio >= self.match_threshold)
        if verified:
            start_approx = max(0, int(best_pos * (len(original_resume_text) / max(len(norm_resume), 1))))
            end_approx = min(len(original_resume_text), start_approx + len(raw_quote))
            return True, round(best_ratio, 3), (start_approx, end_approx)

        return False, round(best_ratio, 3), (-1, -1)
