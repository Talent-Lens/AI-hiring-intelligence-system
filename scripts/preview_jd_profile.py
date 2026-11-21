# scripts/preview_jd_profile.py
import os
import sys
import argparse
from pathlib import Path

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from NLP_Engine.core.jd_segmenter import segment_jd_llm, segment_jd
from NLP_Engine.jd.jd_profile import build_jd_profile
from NLP_Engine.jd.rubric_builder import RubricBuilder
from NLP_Engine.jd.sufficiency import compute_jd_sufficiency
from NLP_Engine.llm.orchestrator import LLMOrchestrator

def preview_jd(file_path: str, force_deterministic: bool = False, show_importance: bool = False):
    p = Path(file_path)
    if not p.exists():
        print(f"Error: JD file '{file_path}' does not exist.")
        sys.exit(1)

    with open(p, "r", encoding="utf-8") as f:
        jd_text = f.read()

    print("=" * 80)
    print(f"HIREVISION JD INTELLIGENCE PREVIEW: {p.name}")
    print("=" * 80)

    is_live = bool(os.getenv("GEMINI_API_KEY") or os.getenv("GROQ_API_KEY")) and not force_deterministic
    orchestrator = LLMOrchestrator() if is_live else None

    print(f"\n[Mode]: {'Live LLM Provider API' if is_live else 'Deterministic / Heuristic Mode'}\n")

    # 1. Segmentation
    print("--- 1. SEGMENTATION ---")
    if force_deterministic or not is_live:
        seg = segment_jd(jd_text)
    else:
        seg = segment_jd_llm(jd_text, orchestrator=orchestrator)
    print(f"Inferred Role Level: {seg.get('role_level')}")
    print(f"Logistics / Eligibility lines ({len(seg.get('logistics_lines', []))}):")
    for l in seg.get("logistics_lines", []):
        print(f"  * {l}")
    print(f"Benefits / Perks lines ({len(seg.get('perks_lines', []))}):")
    for p_line in seg.get("perks_lines", []):
        print(f"  * {p_line}")

    # 2. JD Profile
    print("\n--- 2. JD PROFILE ---")
    if is_live and orchestrator and orchestrator.is_enabled():
        profile = build_jd_profile(jd_text, orchestrator=orchestrator)
    else:
        from NLP_Engine.jd.jd_profile import build_deterministic_profile
        profile = build_deterministic_profile(jd_text)

    print(f"Title: {profile.title}")
    print(f"Role Family: {profile.role_family}")
    print(f"Seniority: {profile.seniority}")
    print(f"Profile Sufficiency: {profile.jd_sufficiency_score}/100 ({profile.reason})")
    print(f"Stated Competencies ({len(profile.stated_competencies)}):")
    for c in profile.stated_competencies:
        alts = f" [alts: {', '.join(c.acceptable_alternatives)}]" if c.acceptable_alternatives else ""
        print(f"  - [{c.importance.upper()}] {c.name} ({c.category}){alts}")
    print(f"Eligibility Constraints ({len(profile.eligibility_constraints)}):")
    for ec in profile.eligibility_constraints:
        print(f"  - [{ec.constraint_type}] {ec.value} (Hard constraint: {ec.is_hard})")

    # 3. Sufficiency Summary
    print("\n--- 3. DETERMINISTIC SUFFICIENCY ---")
    concrete_count = len(profile.stated_competencies) + len(profile.alternatives)
    suff_score, suff_reason = compute_jd_sufficiency(jd_text, concrete_skill_count=concrete_count)
    print(f"Sufficiency Score: {suff_score} / 100")
    print(f"Sufficiency Reason: {suff_reason}")

    # 4. Rubric Selection
    print("\n--- 4. ROLE RUBRIC SELECTION ---")
    rubric = RubricBuilder.select_rubric(
        role_family=profile.role_family,
        seniority=profile.seniority,
        title=profile.title,
        orchestrator=orchestrator
    )
    print(f"Selected Rubric: {rubric.title} (ID: {rubric.rubric_id}, Family: {rubric.role_family}, Seniority: {rubric.seniority})")

    # 5. Merged Competency List
    print("\n--- 5. ENRICHMENT MERGE (STATED + INFERRED) ---")
    merged = RubricBuilder.merge_competencies(
        stated_competencies=profile.stated_competencies,
        rubric=rubric,
        sufficiency_score=profile.jd_sufficiency_score
    )
    for idx, comp in enumerate(merged, 1):
        source_tag = f"[{comp['source'].upper()}]"
        overlaps = f" (overlaps: {', '.join(comp.get('overlaps_with', []))})" if comp.get("overlaps_with") else ""
        print(f"{idx:2d}. {source_tag:<11} {comp['name']:<32} Weight: {comp['weight']:<5} Category: {comp['category']}{overlaps}")

    # 6. Importance Table (if requested)
    if show_importance:
        print("\n--- 6. STATED COMPETENCY IMPORTANCE TABLE ---")
        if not profile.stated_competencies:
            print("No stated competencies found in this JD.")
        else:
            header_fmt = "{:<20} | {:<12} | {:<50} | {}"
            print(header_fmt.format("Competency", "Importance", "Deciding Cue / Context", "Exact JD Line"))
            print("-" * 120)
            for c in profile.stated_competencies:
                cue_val = getattr(c, "cue", "") or "default"
                print(header_fmt.format(c.name, c.importance, cue_val[:50], c.jd_context[:60]))

    print("\n" + "=" * 80)
    print("END PREVIEW")
    print("=" * 80)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preview HireVision JD Intelligence pipeline")
    parser.add_argument("file", help="Path to raw job description text file")
    parser.add_argument("--deterministic", action="store_true", help="Force deterministic heuristic mode")
    parser.add_argument("--show-importance", action="store_true", help="Print detailed stated competency importance table")
    args = parser.parse_args()
    preview_jd(args.file, force_deterministic=args.deterministic, show_importance=args.show_importance)
