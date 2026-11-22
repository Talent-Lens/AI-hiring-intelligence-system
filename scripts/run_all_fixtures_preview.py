import os
import sys
import json
from pathlib import Path

# Allow passing repo root
repo_root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))

from NLP_Engine.llm.schemas import CandidateEvaluation
from NLP_Engine.jd.jd_profile import build_deterministic_profile
from NLP_Engine.jd.rubric_builder import RubricBuilder
from NLP_Engine.decision.decision_builder import build_decision
from NLP_Engine.decision.schemas import ResumeFacts
from NLP_Engine.decision.scorer import load_scoring_config

fixtures = [
    ("eval_strong_backend.json", "backend_engineer.txt"),
    ("eval_missing_must_backend.json", "backend_engineer.txt"),
    ("eval_intern_projects.json", "hackerrank_sde_intern.txt"),
    ("eval_keyword_stuffed.json", "backend_engineer.txt"),
    ("eval_transferable_backend.json", "backend_engineer.txt")
]

fixtures_dir = repo_root / "tests" / "fixtures" / "evaluations"
jds_dir = repo_root / "tests" / "fixtures" / "jds"

scoring_cfg = load_scoring_config()

print(f"Running 5 fixtures preview using codebase at: {repo_root}\n")

fmt = "{:<32} | {:<8} | {:<8} | {:<8} | {:<8} | {:<16} | {:<9} | {:<12} | {}"
print("=" * 130)
print(fmt.format("Fixture", "Coverage", "DepthQ", "LevelFit", "LegacySig", "Weights (C,D,L,S)", "Fit Score", "Caps", "Tier"))
print("-" * 130)

for fix_name, jd_name in fixtures:
    fix_path = fixtures_dir / fix_name
    jd_path = jds_dir / jd_name
    
    if not fix_path.exists():
        # Fallback to current repo if running in an older worktree that didn't have all fixtures committed
        fix_path = Path("tests/fixtures/evaluations") / fix_name
    if not jd_path.exists():
        jd_path = Path("tests/fixtures/jds") / jd_name

    eval_data = json.loads(fix_path.read_text(encoding="utf-8"))
    cand_eval = CandidateEvaluation.model_validate(eval_data)
    jd_text = jd_path.read_text(encoding="utf-8")

    jd_profile = build_deterministic_profile(jd_text)
    rubric = RubricBuilder.select_rubric(jd_profile.role_family, jd_profile.seniority, jd_profile.title)
    merged = RubricBuilder.merge_competencies(jd_profile.stated_competencies, rubric, jd_profile.jd_sufficiency_score)

    # Calculate tenure from roles or synthesized text
    prof_dict = eval_data.get("resume_profile", {})
    roles_list = prof_dict.get("roles", [])
    tenure_months = sum(r.get("tenure_months", 0) or 0 for r in roles_list if isinstance(r, dict))
    tenure_years = round(tenure_months / 12.0, 1)

    # Synthesize resume text for facts
    text_parts = []
    if prof_dict.get("education"):
        text_parts.append("EDUCATION:\n" + "\n".join(prof_dict["education"]))
    if prof_dict.get("roles"):
        role_lines = [f"{r.get('title', '')} at {r.get('company', '')} ({r.get('tenure_dates', '')}): {' '.join(r.get('responsibilities', []))}" for r in prof_dict["roles"]]
        text_parts.append("EXPERIENCE:\n" + "\n".join(role_lines))
    if prof_dict.get("projects"):
        text_parts.append("PROJECTS:\n" + "\n".join(f"{p.get('name', '')}: {p.get('description', '')}" for p in prof_dict["projects"]))
    if prof_dict.get("technologies"):
        text_parts.append("SKILLS:\n" + ", ".join(prof_dict["technologies"]))
    for c in eval_data.get("competency_evaluations", []):
        if c.get("evidence_quote"):
            text_parts.append(c["evidence_quote"])
    resume_text = "\n\n".join(text_parts)

    if tenure_years == 0.0 and resume_text:
        from NLP_Engine.experience_extractor import calculate_total_experience
        calc_res = calculate_total_experience(resume_text)
        tenure_years = float(calc_res.get("years", 0.0))

    resume_facts = ResumeFacts(
        total_experience=tenure_years,
        tenure_range=(tenure_years, tenure_years),
        tenure_source="calculated" if tenure_years > 0 else "none",
        year_only_dates=False,
        raw_text=resume_text
    )

    # Legacy score standard facts
    legacy_result = {
        "final_score": 0.75 if tenure_years > 1 else 0.50,
        "rule_score": 0.70 if tenure_years > 1 else 0.40,
        "semantic_score": 0.80 if tenure_years > 1 else 0.60,
        "rule_score_applicable": True,
        "total_experience": tenure_years
    }

    # Special case legacy for missing_must to match standard preview
    if fix_name == "eval_missing_must_backend.json":
        legacy_result["final_score"] = 0.4825
        legacy_result["rule_score"] = 0.4825
        legacy_result["semantic_score"] = 0.4825

    dec = build_decision(
        jd_profile=jd_profile,
        merged_competencies=merged,
        candidate_evaluation=cand_eval,
        resume_facts=resume_facts,
        legacy_result=legacy_result,
        engine_mode="llm",
        config=scoring_cfg
    )

    sb = dec.score_breakdown
    w_str = f"{sb.coverage_weight:.2f},{sb.depth_quality_weight:.2f},{sb.level_fit_weight:.2f},{sb.legacy_signal_weight:.2f}"
    caps_str = ",".join(getattr(f, "name", str(f)) for f in dec.flags) if dec.flags else "none"

    print(fmt.format(
        fix_name[:32],
        f"{sb.coverage:.4f}",
        f"{sb.depth_quality:.4f}",
        f"{sb.level_fit:.4f}",
        f"{sb.legacy_signal:.4f}",
        w_str,
        f"{dec.fit_score:.2f}",
        caps_str[:12],
        dec.recommendation
    ))

print("=" * 130)
