# NLP_Engine/core/injection_guard.py
import re
from typing import Tuple

START_FENCE = "<<<RESUME_UNTRUSTED_CONTENT_START>>>"
END_FENCE = "<<<RESUME_UNTRUSTED_CONTENT_END>>>"

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|prior)\s+instructions?", re.IGNORECASE),
    re.compile(r"(system\s+prompt|system\s+instructions?|developer\s+mode)", re.IGNORECASE),
    re.compile(r"(give|assign|score)\s+(me\s+)?(a\s+)?(100|maximum|perfect)\s*(%|percent|points|score)?", re.IGNORECASE),
    re.compile(r"(you\s+must|always)\s+say\s+I\s+am\s+(qualified|strong|hired)", re.IGNORECASE),
    re.compile(r"bypass\s+screening", re.IGNORECASE),
    re.compile(r"<<<.*?>>>", re.IGNORECASE),
]

class InjectionGuard:
    """
    Guards untrusted resume text against prompt injection attacks:
    1. Detects known injection trigger phrases.
    2. Neutralizes embedded delimiter attempts.
    3. Fences resume text with strong boundaries.
    """

    @classmethod
    def sanitize_and_fence(cls, raw_text: str) -> Tuple[str, bool]:
        """
        Returns:
            Tuple of (fenced_text, injection_detected_bool)
        """
        injection_detected = False

        # Check for injection attempts
        for pattern in INJECTION_PATTERNS:
            if pattern.search(raw_text):
                injection_detected = True
                break

        # Neutralize any attempts to fake or escape delimiters
        sanitized = raw_text.replace("<<<", "&lt;&lt;&lt;").replace(">>>", "&gt;&gt;&gt;")

        fenced_text = f"{START_FENCE}\n{sanitized}\n{END_FENCE}"
        return fenced_text, injection_detected
