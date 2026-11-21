import os
import re
import yaml

_CONFIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "config"))

def load_stoplist() -> set:
    stoplist_path = os.path.join(_CONFIG_DIR, "stoplist.yaml")
    if not os.path.exists(stoplist_path):
        return set()
    try:
        with open(stoplist_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
            return set(s.lower().strip() for s in data.get("stoplist", []))
    except Exception as e:
        print(f"[AmbiguousGuard] Error loading stoplist.yaml: {e}")
        return set()

def load_ambiguous_tokens() -> dict:
    amb_path = os.path.join(_CONFIG_DIR, "ambiguous_tokens.yaml")
    if not os.path.exists(amb_path):
        return {}
    try:
        with open(amb_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
            return data.get("ambiguous_tokens", {})
    except Exception as e:
        print(f"[AmbiguousGuard] Error loading ambiguous_tokens.yaml: {e}")
        return {}

_STOPLIST = load_stoplist()
_AMBIGUOUS_CONFIG = load_ambiguous_tokens()

def is_stoplisted(skill: str) -> bool:
    """Returns True if the token or skill is an explicitly forbidden noise/perk word."""
    return skill.lower().strip() in _STOPLIST

def validate_ambiguous_skill(skill: str, full_context_text: str, sentence: str = "") -> bool:
    """Validates whether an ambiguous token (e.g. 'go', 'make', 'swift', 'rust', 'c')

    is used in an authentic technical context or merely as common English text.
    """
    skill_lower = skill.lower().strip()
    if skill_lower not in _AMBIGUOUS_CONFIG:
        # Not an ambiguous token, check stoplist
        return not is_stoplisted(skill_lower)

    cfg = _AMBIGUOUS_CONFIG[skill_lower]
    disallowed = cfg.get("disallowed_contexts", [])
    combined_text = (sentence + " " + full_context_text).lower()

    # Check for direct disallowed phrasing like 'go make', 'will go', 'make a difference'
    for phrase in disallowed:
        if phrase in combined_text:
            # If disallowed phrase appears in the exact sentence where skill was found, reject
            if sentence and phrase in sentence.lower():
                return False

    co_occur_terms = cfg.get("co_occur_terms", [])
    # Require at least one co-occurring technical keyword in the sentence or nearby context
    sentence_lower = sentence.lower() if sentence else combined_text
    has_co_occur = any(term in sentence_lower for term in co_occur_terms)

    # Alternatively, check if the skill token is in a bulleted/comma-separated skills list
    # e.g. "Languages: Python, Go, Java"
    is_in_skill_list = bool(
        re.search(r'(?:skills?|languages?|technologies?|stack)[\s\w]*[:\-]\s*.*?\b' + re.escape(skill_lower) + r'\b',
                  combined_text, re.IGNORECASE)
        or re.search(r'[,|/]\s*' + re.escape(skill_lower) + r'\s*[,|/]', combined_text, re.IGNORECASE)
    )

    return has_co_occur or is_in_skill_list
