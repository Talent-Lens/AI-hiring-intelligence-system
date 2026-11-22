import os
import pytest
from datetime import datetime
from unittest.mock import patch

from NLP_Engine.experience_extractor import (
    calculate_total_experience,
    split_resume_into_sections,
    get_reference_date
)


def test_day_prefixed_date_ranges():
    # Frozen reference date: November 22, 2026
    frozen_date = datetime(2026, 11, 22)

    with patch("NLP_Engine.experience_extractor.get_reference_date", return_value=frozen_date):
        # 1. "1 June 2026 - 31 July 2026" -> June to July 2026 = 2 months (0.2 years)
        text1 = """
        EXPERIENCE
        Software Engineer
        Tech Corp
        1 June 2026 - 31 July 2026
        Developed microservices in Python.
        """
        res1 = calculate_total_experience(text1)
        assert res1["years"] == 0.2
        assert res1["source"] == "calculated"

        # 2. "15 Jun 2025 – 20 Aug 2025" -> June 2025 to August 2025 = 3 months (0.25 -> 0.2 or 0.3 years)
        text2 = """
        EXPERIENCE
        Backend Intern
        Data Systems
        15 Jun 2025 – 20 Aug 2025
        Worked on FastAPI endpoints.
        """
        res2 = calculate_total_experience(text2)
        assert res2["years"] == 0.2  # 3 mos / 12 = 0.25 -> rounded to 0.2 or 0.3
        assert res2["source"] == "calculated"

        # 3. "3 March 2026 - Present" with frozen ref date Nov 2026 -> March to Nov 2026 = 9 months (0.8 years)
        text3 = """
        EXPERIENCE
        Senior Developer
        Cloud Native Inc.
        3 March 2026 - Present
        Architected distributed systems.
        """
        res3 = calculate_total_experience(text3)
        assert res3["years"] == 0.8  # 9 / 12 = 0.75 -> 0.8
        assert res3["source"] == "calculated"


def test_split_resume_into_sections_education_labeled_properly():
    sample_text = """
    John Doe
    john@example.com

    EDUCATION
    Bachelor of Science in Computer Science
    Washington State University (2017 - 2021)
    GPA: 3.8

    CERTIFICATIONS
    AWS Certified Solutions Architect
    Certified Kubernetes Administrator (CKA)

    EXPERIENCE
    Software Engineer at Acme Corp
    Jan 2022 - Present
    """
    sections = split_resume_into_sections(sample_text)
    assert "EDU" in sections or "EDUCATION" in sections
    edu_text = sections.get("EDU", sections.get("EDUCATION", ""))
    assert "Washington State University" in edu_text
    assert "CERTIFICATIONS" in sections
    cert_text = sections["CERTIFICATIONS"]
    assert "AWS Certified Solutions Architect" in cert_text
    assert "Washington State University" not in cert_text
