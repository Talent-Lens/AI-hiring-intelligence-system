import subprocess
import sys
import json
import re
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

fixtures = [
    ("eval_strong_backend.json", "backend_engineer.txt"),
    ("eval_missing_must_backend.json", "backend_engineer.txt"),
    ("eval_intern_projects.json", "hackerrank_sde_intern.txt"),
    ("eval_keyword_stuffed.json", "backend_engineer.txt"),
    ("eval_transferable_backend.json", "backend_engineer.txt")
]

def run_preview_on_tree(repo_path: Path):
    print("=" * 140)
    print(f"FIXTURE PREVIEW RUN AT: {repo_path}")
    print("=" * 140)
    fmt = "{:<32} | {:<8} | {:<8} | {:<8} | {:<8} | {:<15} | {:<9} | {:<12} | {}"
    print(fmt.format("Fixture", "Coverage", "DepthQ", "LevelFit", "LegacySig", "Weights (C,D,L,S)", "Fit Score", "Caps", "Tier"))
    print("-" * 140)

    for fix_name, jd_name in fixtures:
        fix_path = repo_path / "tests" / "fixtures" / "evaluations" / fix_name
        if not fix_path.exists():
            fix_path = ROOT_DIR / "tests" / "fixtures" / "evaluations" / fix_name
        jd_path = repo_path / "tests" / "fixtures" / "jds" / jd_name
        if not jd_path.exists():
            jd_path = ROOT_DIR / "tests" / "fixtures" / "jds" / jd_name

        script_path = repo_path / "scripts" / "preview_decision.py"
        
        cmd = [sys.executable, str(script_path), "--json", str(fix_path), str(jd_path)]
        try:
            res = subprocess.check_output(cmd, cwd=str(repo_path), text=True, stderr=subprocess.STDOUT)
            data = json.loads(res)
            sb = data.get("score_breakdown", {})
            cov = sb.get("coverage", 0.0)
            dq = sb.get("depth_quality", 0.0)
            lf = sb.get("level_fit", 0.0)
            leg = sb.get("legacy_signal", 0.0)
            w_str = f"{sb.get('coverage_weight', 0.55):.2f},{sb.get('depth_quality_weight', 0.20):.2f},{sb.get('level_fit_weight', 0.15):.2f},{sb.get('legacy_signal_weight', 0.10):.2f}"
            fit = data.get("fit_score", 0.0)
            flags = data.get("flags", [])
            caps_str = ",".join(f.get("name", str(f)) if isinstance(f, dict) else str(f) for f in flags) if flags else "none"
            tier = data.get("recommendation", "unknown")
            print(fmt.format(fix_name[:32], f"{cov:.4f}", f"{dq:.4f}", f"{lf:.4f}", f"{leg:.4f}", w_str, f"{fit:.2f}", caps_str[:12], tier))
        except Exception as e:
            print(f"{fix_name[:32]}: ERROR -> {e}")

    print("=" * 140)
    print()

def main():
    # 1. Run at HEAD
    run_preview_on_tree(ROOT_DIR)

    # 2. Run at 153b8cf using worktree
    wt_dir = Path("d:/temp_wt_153_fix")
    try:
        subprocess.check_call(["git", "worktree", "add", "--detach", str(wt_dir), "153b8cf"], stdout=subprocess.DEVNULL)
        run_preview_on_tree(wt_dir)
    finally:
        if wt_dir.exists():
            subprocess.call(["git", "worktree", "remove", "--force", str(wt_dir)], stdout=subprocess.DEVNULL)

if __name__ == "__main__":
    main()
