import pytest
import os
import sys

# Ensure workspace root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from NLP_Engine.job_parser import build_job_data
from NLP_Engine.matcher import match_resume_to_job
from NLP_Engine.parsers.resume_parser import parse_resume
from NLP_Engine.explanation_engine import generate_candidate_insights


class TestPhase1Deterministic:

    def test_ordinary_words_and_perks_not_skills(self):
        """Ordinary words ('go', 'make', 'benefits', 'dental', etc.) from perks text

        must NOT become required skills.
        """
        jd_text = (
            "Software Engineering Intern\n"
            "About the company:\n"
            "We offer great benefits, dental coverage, vision plans, 401k matching, and paid time off.\n"
            "You will go make a difference every day.\n"
            "Requirements:\n"
            "- Strong programming fundamentals\n"
            "- Good communication skills"
        )
        job_data = build_job_data(jd_text)
        # Note: matcher.py treats all keys in skill_weights as the required skills
        required_skills = set(job_data.get("skill_weights", {}).keys())

        forbidden_words = {"go", "make", "benefits", "dental", "vision", "perks", "401k", "paid time off"}
        extracted_forbidden = required_skills.intersection(forbidden_words)
        
        assert not extracted_forbidden, f"Ordinary words/perks incorrectly extracted as skills: {extracted_forbidden}"

    def test_logistics_and_eligibility_not_skills(self):
        """Logistics/eligibility lines (location, availability, duration) must NOT

        become required skills or competency requirements or evidence snippets.
        """
        jd_text = (
            "Software Engineering Intern\n"
            "Requirements:\n"
            "- Python\n"
            "- Location: Remote or Bangalore office with mandatory physical attendance\n"
            "- Availability: Must be available full-time for 6 months starting immediately\n"
            "- Duration: 6 months internship\n"
            "- Work Authorization: Must be authorized to work in India"
        )
        job_data = build_job_data(jd_text)
        required_skills = [s.lower() for s in job_data.get("skill_weights", {}).keys()]

        for s in required_skills:
            assert "remote" not in s, f"Location line treated as skill: {s}"
            assert "bangalore" not in s, f"Location line treated as skill: {s}"
            assert "available" not in s, f"Availability treated as skill: {s}"
            assert "duration" not in s, f"Duration treated as skill: {s}"
            assert "authorization" not in s, f"Work authorization treated as skill: {s}"

        # Evidence mapper must not treat logistics/eligibility lines as competency requirements
        from NLP_Engine.evidence_mapper import extract_semantic_evidence
        mock_resume_text = "Available full-time for 6 months starting immediately in Bangalore office."
        evidence = extract_semantic_evidence(jd_text, mock_resume_text, threshold=0.50)
        for item in evidence:
            req = item.get("job_requirement", "").lower()
            assert "location:" not in req, f"Location requirement appeared in evidence: {req}"
            assert "availability:" not in req, f"Availability requirement appeared in evidence: {req}"

    def test_intern_entry_level_no_senior_weakness(self):
        """An intern or entry-level candidate must not be flagged with 'senior-level expectations' weakness."""
        jd_text = (
            "Software Engineering Intern\n"
            "Responsibilities:\n"
            "- Assist senior developers with Python bug fixes\n"
            "Requirements:\n"
            "- Basic Python knowledge"
        )
        job_data = build_job_data(jd_text)
        
        mock_resume_data = {
            "text": "Computer science student with 0.8 years experience in Git and web development.",
            "skills": ["git"],
            "total_experience": 0.8,
            "experience_source": "calculated"
        }
        
        match_result = match_resume_to_job(job_data, mock_resume_data)
        insights = match_result.get("candidate_insights", {})
        weaknesses_text = " ".join(insights.get("weaknesses", []))
        
        assert "senior-level" not in weaknesses_text.lower(), (
            f"Intern candidate incorrectly evaluated against senior expectations: {weaknesses_text}"
        )

    def test_rule_score_not_applicable_when_few_skills(self):
        """Rule score must be 'not applicable' (not 0%) when fewer than 4 concrete required skills exist,

        and its weight must be redistributed to semantic score.
        """
        jd_text = (
            "Software Engineering Intern\n"
            "Requirements:\n"
            "- Passion for technology\n"
            "- Python"
        )
        job_data = build_job_data(jd_text)
        
        # Job data has fewer than 4 skills
        mock_resume_data = {
            "text": "Software engineer proficient in C++ and Java with web project experience.",
            "skills": ["c++", "java"],
            "total_experience": 1.0,
            "experience_source": "calculated"
        }
        
        match_result = match_resume_to_job(job_data, mock_resume_data)
        
        assert match_result.get("rule_score_applicable") is False, (
            "Expected rule_score_applicable to be False when fewer than 4 required skills exist"
        )
        assert match_result.get("rule_score_display") == "N/A", (
            f"Expected rule_score_display to be 'N/A', got {match_result.get('rule_score_display')}"
        )
        # Weight redistributed: rule score should NOT drag down base_score to 0
        # If semantic_score > 0, base_score must equal semantic_score (semantic_weight redistributed to 1.0)
        assert match_result["base_score"] == pytest.approx(match_result["semantic_score"], abs=1e-3), (
            f"Base score ({match_result['base_score']}) should equal semantic score ({match_result['semantic_score']}) "
            "when rule weight is redistributed"
        )

    def test_positive_ambiguous_skills_extracted_in_technical_context(self):
        """JD: 'Experience with Go, Rust and Apache Spark' -> go, rust, spark ARE extracted."""
        jd_text = (
            "Backend Systems Engineer\n"
            "Requirements:\n"
            "- Strong experience with Go, Rust and Apache Spark\n"
            "- Solid foundation in distributed systems and Docker"
        )
        job_data = build_job_data(jd_text)
        required_skills = {s.lower() for s in job_data.get("skill_weights", {}).keys()}
        
        # Check canonicalized / normalized forms
        assert any(k in required_skills for k in ["go", "golang"]), f"Expected Go in {required_skills}"
        assert "rust" in required_skills, f"Expected Rust in {required_skills}"
        assert any(k in required_skills for k in ["spark", "apache spark"]), f"Expected Spark in {required_skills}"

    def test_resume_skills_list_vs_narrative_sentences(self):
        """Resume skills list 'Python, Go, C, R, Swift' -> detected;

        resume sentence 'I want to go and make things better' -> NOT detected.
        """
        from NLP_Engine.skill_extractor import extract_skills

        # 1. Technical skills list
        tech_list_text = "SKILLS:\nLanguages: Python, Go, C, R, Swift\nTools: Git, Docker"
        extracted_tech = {s.lower() for s in extract_skills(tech_list_text)}
        
        assert "python" in extracted_tech, f"Expected python in {extracted_tech}"
        assert any(s in extracted_tech for s in ["go", "golang"]), f"Expected go in {extracted_tech}"
        assert "c" in extracted_tech, f"Expected c in {extracted_tech}"
        assert "r" in extracted_tech, f"Expected r in {extracted_tech}"
        assert "swift" in extracted_tech, f"Expected swift in {extracted_tech}"

        # 2. Ordinary narrative sentence
        narrative_text = "ABOUT ME:\nI am passionate about collaboration. I want to go and make things better for customers."
        extracted_narrative = {s.lower() for s in extract_skills(narrative_text)}
        
        assert not any(s in extracted_narrative for s in ["go", "golang"]), f"Go falsely detected in narrative: {extracted_narrative}"
        assert "make" not in extracted_narrative, f"Make falsely detected in narrative: {extracted_narrative}"

    def test_location_and_real_skill_in_same_line(self):
        """JD requirement line with location + real skill:

        'Work from our Bengaluru office; strong Python and SQL required'
        -> python and sql ARE extracted as requirements; the location part goes to eligibility.
        """
        jd_text = (
            "Software Engineer\n"
            "Requirements:\n"
            "- Work from our Bengaluru office; strong Python and SQL required\n"
            "- Experience building REST APIs"
        )
        job_data = build_job_data(jd_text)
        required_skills = {s.lower() for s in job_data.get("skill_weights", {}).keys()}
        
        assert "python" in required_skills, f"Expected Python extracted: {required_skills}"
        assert "sql" in required_skills, f"Expected SQL extracted: {required_skills}"
        
        # Location goes to eligibility
        eligibility = " ".join(job_data.get("eligibility_constraints", [])).lower()
        assert "bengaluru" in eligibility or "office" in eligibility, f"Expected location in eligibility: {eligibility}"

    def test_technical_backend_jd_matches_baseline(self):
        """A fully technical, non-sparse JD (e.g. backend_engineer) must produce
        the expected core technical skills without spurious drops.
        """
        jd_path = os.path.join(os.path.dirname(__file__), "fixtures", "jds", "backend_engineer.txt")
        with open(jd_path, "r", encoding="utf-8") as f:
            jd_text = f.read()
        job_data = build_job_data(jd_text)
        required_skills = {s.lower() for s in job_data.get("skill_weights", {}).keys()}
        
        expected_core = {"python", "fastapi", "django", "postgresql", "redis", "git", "docker"}
        for skill in expected_core:
            assert skill in required_skills, f"Core skill '{skill}' missing from backend JD extraction: {required_skills}"

    def test_computer_vision_extracted_in_requirement_line(self):
        """Test that 'computer vision' IS extracted as a required competency from an authentic requirement line."""
        jd_text = (
            "Machine Learning Engineer\n"
            "Requirements:\n"
            "- Hands-on experience with PyTorch and Python\n"
            "- Experience with large language models (LLMs) and computer vision"
        )
        job_data = build_job_data(jd_text)
        assert "computer vision" in job_data["required_skills"]
