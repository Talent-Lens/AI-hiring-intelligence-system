# NLP_Engine/core/pii_redactor.py
import re
import os
from typing import Tuple, Dict, List, Set, Optional

# Preserve these technical acronyms/keywords if uppercase or short
TECH_PRESERVE = {
    "GO", "R", "C", "C++", "C#", "SQL", "AWS", "GCP", "AZURE",
    "PYTHON", "JAVA", "SPARK", "KAFKA", "REACT", "NODE", "DOCKER",
    "KUBERNETES", "HTML", "CSS", "REST", "GIT", "LINUX", "AI", "ML",
    "NLP", "CV", "LLM", "API", "SDK", "FASTAPI", "OPENCV", "POSTGRESQL",
    "REDIS", "MONGODB", "GRAPHQL", "TYPESCRIPT", "JAVASCRIPT"
}

ROLE_AND_DOC_STOPWORDS = {
    "RESUME", "CV", "FINAL", "UPDATED", "EXAMPLE", "INTERN", "INTERNSHIP",
    "SDE", "HACKERRANK", "MACHINE", "LEARNING", "ENGINEER", "DEVELOPER",
    "ARCHITECT", "STUDENT", "TECH", "AI", "ML", "DL", "NLP", "DATA",
    "SCIENCE", "SYSTEMS", "APEXAI", "NOVACORE", "CLOUDSYS", "TECHLABS",
    "CORP", "ENTERPRISE", "GLOBALAIR", "WORK", "EXPERIENCE", "EDUCATION",
    "PROJECTS", "SKILLS", "SUMMARY", "OBJECTIVE", "PHONE", "EMAIL",
    "GITHUB", "LINKEDIN", "LEAD", "MANAGER", "ANALYST", "SOFTWARE",
    "SENIOR", "JUNIOR", "ASSOCIATE", "CURRICULUM", "VITAE", "PROFILE",
    "ABOUT", "COURSEWORK", "BACHELOR", "MASTER", "TECHNOLOGY", "DEGREE",
    "CANDIDATE", "TEXT", "SAMPLE", "TEST", "FILE", "DOC", "DOCX", "PDF", "UNTITLED",
    "BACKEND", "FRONTEND", "FULLSTACK", "FULL-STACK", "FULL", "STACK", "DEVELOPMENT",
    "DISTRIBUTED", "CONCURRENCY", "CONCURRENCY-SAFE", "HYBRID", "POWERED", "LLM-POWERED",
    "PRODUCTS", "PRODUCT", "CLOUD", "PLATFORM", "DEVOPS", "MOBILE", "WEB", "SERVICES",
    "MICROSERVICES", "SECURITY", "INTELLIGENCE", "HIRING", "AUTONOMOUS", "SERVER",
    "DATABASE", "SEARCH", "PIPELINES", "PIPELINE", "AGENT", "AGENTS", "MULTI-AGENT",
    "EXECUTIVE", "ACCOUNT", "PARTNER", "BUSINESS", "HR", "HRBP", "RECRUITER", "TALENT",
    "OPERATIONS", "SUPPLY", "CHAIN", "SALES", "MARKETING", "FINANCE", "DIRECTOR",
    "VP", "PRESIDENT", "HEAD", "OFFICER", "SPECIALIST", "COORDINATOR", "CONSULTANT",
    "REPRESENTATIVE", "B2B", "SAAS", "GROWTH", "CUSTOMER", "SUCCESS", "RELATIONS",
    "PEOPLE", "ADMIN", "ADMINISTRATOR", "GENERALIST", "STRATEGIC", "STRATEGY"
}

EMAIL_REGEX = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
PHONE_REGEX = re.compile(
    r'(?:\+\(?\d{1,3}\)?[-.\s]*)?'
    r'(?:\(?\d{2,5}\)?[-.\s]*)?'
    r'\d{3,5}[-.\s]?\d{3,5}\b'
)
URL_REGEX = re.compile(
    r'mailto:[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|'
    r'https?://[^\s<>"]+|'
    r'www\.[^\s<>"]+|'
    r'(?:linkedin\.com|github\.com)/[A-Za-z0-9_\-\./]+'
)

import threading as _threading

class PIIRedactor:
    """
    Redacts emails, phone numbers, URLs, and prominent candidate names from resumes
    prior to sending to LLM providers, while strictly preserving technical tokens.
    """
    _spacy_nlp = None
    _spacy_lock = _threading.Lock()

    @classmethod
    def _get_spacy_nlp(cls):
        if cls._spacy_nlp is not None:
            return cls._spacy_nlp
        with cls._spacy_lock:
            if cls._spacy_nlp is None:
                import spacy
                cls._spacy_nlp = spacy.load("en_core_web_sm")
            return cls._spacy_nlp

    @classmethod
    def derive_name_tokens(
        cls,
        text: str,
        filename: str = "",
        candidate_name: str = ""
    ) -> List[str]:
        """
        Derives candidate name tokens and full-name phrases from header block,
        filename, explicit candidate name, and spaCy PERSON entities.
        """
        name_tokens: Set[str] = set()
        phrases: List[str] = []

        # 1. From Explicit Candidate Name
        if candidate_name and len(candidate_name.strip()) > 2:
            clean_cn = candidate_name.strip()
            phrases.append(clean_cn)
            for t in re.split(r'[\s_.-]+', clean_cn):
                if t.upper() not in TECH_PRESERVE and t.upper() not in ROLE_AND_DOC_STOPWORDS and len(t) >= 2:
                    name_tokens.add(t)

        # 2. From File Name
        if filename:
            base_fn = os.path.splitext(os.path.basename(filename))[0]
            clean_fn = re.sub(r'[\d_().-]+', ' ', base_fn)
            fn_words = [
                w for w in clean_fn.split()
                if w.upper() not in ROLE_AND_DOC_STOPWORDS
                and w.upper() not in TECH_PRESERVE
                and len(w) >= 2
            ]
            if fn_words and len(fn_words) <= 3:
                phrases.append(" ".join(fn_words))
            for w in fn_words:
                name_tokens.add(w)

        # 3. From Header Block (first non-empty lines before email/phone/section headers/taglines)
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        header_lines = []
        for line in lines[:4]:
            line_upper = line.upper()
            if EMAIL_REGEX.search(line) or PHONE_REGEX.search(line) or "GITHUB" in line_upper or "LINKEDIN" in line_upper:
                break
            
            # Check if line contains section keyword
            has_section = any(sec in line_upper for sec in ["EXPERIENCE", "EDUCATION", "SUMMARY", "PROJECTS", "SKILLS", "OBJECTIVE"])
            has_role = any(role_w in line_upper for role_w in ["ENGINEER", "DEVELOPER", "ARCHITECT", "ANALYST", "SCIENTIST", "INTERN"])
            
            # If line is purely a section header, stop
            if line_upper.strip() in ["EXPERIENCE", "WORK EXPERIENCE", "EDUCATION", "SUMMARY", "PROJECTS", "SKILLS", "OBJECTIVE"]:
                break
                
            header_lines.append(line)
            if has_section or has_role:
                break
            if len(header_lines) >= 2:
                break

        for h_line in header_lines:
            # Check for name with initials or full name (e.g. "ARJUN MEHTA", "ROHAN SHARMA", "Octavia Blackwood")
            # Split out section headers or role words that might be attached on same line (e.g. "ATTICUS WORK EXPERIENCE")
            h_clean = re.sub(r'[,|•]+', ' ', h_line)
            raw_words = [w for w in re.split(r'\s+', h_clean) if w]
            name_words = []
            for w in raw_words:
                w_clean = re.sub(r'[^A-Za-z\.\'\-]+', '', w)
                if not w_clean:
                    continue
                w_upper = w_clean.upper().rstrip('.')
                if w_upper in ROLE_AND_DOC_STOPWORDS or w_upper in TECH_PRESERVE:
                    continue
                if len(w_clean) >= 2:
                    name_words.append(w_clean)

            if name_words and len(name_words) <= 4:
                phrase = " ".join(name_words)
                phrases.append(phrase)
                for w in name_words:
                    w_token = w.rstrip('.')
                    if len(w_token) >= 2 and w_token.upper() not in ROLE_AND_DOC_STOPWORDS and w_token.upper() not in TECH_PRESERVE:
                        name_tokens.add(w_token)

        # 4. spaCy PERSON entities (restricted strictly to header text)
        if header_lines:
            try:
                nlp = cls._get_spacy_nlp()
                if nlp is not None:
                    with cls._spacy_lock:
                        doc = nlp("\n".join(header_lines))
                    for ent in doc.ents:
                        if ent.label_ == "PERSON":
                            ent_text = ent.text.strip()
                            if ent_text.upper() not in TECH_PRESERVE and ent_text.upper() not in ROLE_AND_DOC_STOPWORDS:
                                phrases.append(ent_text)
                                for w in ent_text.split():
                                    w_t = w.rstrip('.')
                                    if w_t.upper() not in TECH_PRESERVE and w_t.upper() not in ROLE_AND_DOC_STOPWORDS and len(w_t) >= 2:
                                        name_tokens.add(w_t)
            except Exception:
                pass

        # Combine phrases and tokens, sorted longest first so phrases match before individual tokens
        all_candidates = set(phrases).union(name_tokens)
        sorted_candidates = sorted(
            [c for c in all_candidates if c.upper() not in TECH_PRESERVE and c.upper() not in ROLE_AND_DOC_STOPWORDS and len(c) >= 2],
            key=lambda x: len(x),
            reverse=True
        )
        return sorted_candidates

    @classmethod
    def redact(
        cls,
        text: str,
        candidate_name: str = "",
        filename: str = "",
        embedded_urls: Optional[List[str]] = None
    ) -> Tuple[str, Dict[str, str]]:
        mapping: Dict[str, str] = {}
        redacted = text

        # 1. Redact Emails FIRST so name tokens inside email addresses don't break email detection
        email_idx = 1
        for match in EMAIL_REGEX.finditer(redacted):
            raw_email = match.group(0)
            placeholder = f"[EMAIL_{email_idx}]"
            mapping[placeholder] = raw_email
            redacted = redacted.replace(raw_email, placeholder)
            email_idx += 1

        # 2. Redact URLs & Handles (including any embedded URLs passed)
        url_idx = 1
        if embedded_urls:
            for emb_url in sorted(embedded_urls, key=len, reverse=True):
                if emb_url in redacted:
                    placeholder = f"[URL_{url_idx}]"
                    mapping[placeholder] = emb_url
                    redacted = redacted.replace(emb_url, placeholder)
                    url_idx += 1

        for match in URL_REGEX.finditer(redacted):
            raw_url = match.group(0)
            placeholder = f"[URL_{url_idx}]"
            mapping[placeholder] = raw_url
            redacted = redacted.replace(raw_url, placeholder)
            url_idx += 1

        # 3. Redact Phone numbers
        phone_idx = 1
        for match in PHONE_REGEX.finditer(redacted):
            raw_phone = match.group(0).strip()
            digits = re.sub(r'\D', '', raw_phone)
            if len(digits) >= 10:
                placeholder = f"[PHONE_{phone_idx}]"
                mapping[placeholder] = raw_phone
                redacted = redacted.replace(raw_phone, placeholder)
                phone_idx += 1

        # 4. Redact Candidate Names & Possessives
        name_candidates = cls.derive_name_tokens(text, filename=filename, candidate_name=candidate_name)
        name_idx = 1
        for name in name_candidates:
            esc_name = re.escape(name)
            pattern = re.compile(rf'\b{esc_name}(?:\'s|’s)?\b', re.IGNORECASE)
            
            def replace_name(m: re.Match) -> str:
                nonlocal name_idx
                original = m.group(0)
                if original.upper() in TECH_PRESERVE:
                    return original
                placeholder = "[CANDIDATE_NAME]" if name_idx == 1 else f"[CANDIDATE_NAME_{name_idx}]"
                mapping[placeholder] = original
                name_idx += 1
                return placeholder

            redacted = pattern.sub(replace_name, redacted)

        return redacted, mapping

    @staticmethod
    def restore(text: str, mapping: Dict[str, str]) -> str:
        restored = text
        # Restore in reverse order of replacement
        for placeholder, original in reversed(list(mapping.items())):
            restored = restored.replace(placeholder, original)
        return restored
