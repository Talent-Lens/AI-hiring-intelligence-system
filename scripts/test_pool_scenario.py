import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from NLP_Engine.decision.schemas import CandidateDecision, Recommendation, ScoreBreakdown, EligibilityResult
from NLP_Engine.decision.pool import rank_pool, calculate_percentile, find_near_misses, generate_why_not, summarize_pool

# Build 8 synthetic decisions
scores = [92.0, 84.5, 78.0, 74.0, 68.0, 58.5, 52.0, 41.0]
tiers = [
    Recommendation.ADVANCE,
    Recommendation.ADVANCE,
    Recommendation.ADVANCE,
    Recommendation.CONSIDER, # 74.0 near miss
    Recommendation.CONSIDER,
    Recommendation.CONSIDER,
    Recommendation.HOLD,     # 52.0 near miss
    Recommendation.HOLD
]
needs_reviews = [False, False, False, False, True, False, False, True]

decisions = []
for i in range(8):
    dec = CandidateDecision(
        fit_score=scores[i],
        recommendation=tiers[i],
        confidence_score=0.90 if not needs_reviews[i] else 0.65,
        confidence_label='high' if not needs_reviews[i] else 'medium',
        needs_review=needs_reviews[i],
        score_breakdown=ScoreBreakdown(
            coverage=scores[i]/100, coverage_weight=0.55,
            depth_quality=scores[i]/100, depth_quality_weight=0.20,
            level_fit=1.0, level_fit_weight=0.15,
            legacy_signal=0.8, legacy_signal_weight=0.10,
            fit_score=scores[i], tenure_midpoint=3.0, tenure_range=(3.0, 3.0),
            year_only_dates=False, per_competency_credit={}, weights_used={}, overlap_discounts_applied={}, scoring_version='1.0.0'
        ),
        eligibility=EligibilityResult(passed=True),
        strengths=[], concerns=[],
        verdict=f'Verdict for candidate {i+1}', flags=[], engine_mode='llm'
    )
    decisions.append({
        'filename': f'candidate_{i+1:02d}.pdf',
        'decision': dec
    })

# Add duplicate candidate
decisions.append({
    'filename': 'candidate_01_duplicate.pdf',
    'decision': decisions[0]['decision']
})

# Summarize pool
pool_summary = summarize_pool(decisions)
ps_dict = pool_summary.model_dump()

print('=== 6b. POOL ANALYSIS OF 8 SYNTHETIC CANDIDATES ===')
print('Funnel Counts per Tier:', ps_dict['counts_by_tier'])
print('Total Candidates (deduplicated):', ps_dict['total_candidates'])
print('Duplicate Count:', ps_dict['duplicate_count'])
print('Duplicate Groups:', ps_dict['duplicate_groups'])
print('Needs Review Count:', ps_dict['needs_review_count'])

ranked = rank_pool(decisions)
print('\nRanking Order with Percentiles:')
for rank_idx, item in enumerate(ranked):
    fn = item['filename']
    d = item['decision']
    pct = calculate_percentile(d, [x['decision'] for x in ranked])
    why = generate_why_not(d, target_recommendation='advance') if d.recommendation != Recommendation.ADVANCE else 'N/A (Advanced)'
    print(f"  Rank {rank_idx+1}: {fn} | Score: {d.fit_score:.1f} | Tier: {d.recommendation.value} | Percentile: {pct} | Why Not: {why}")

print('\nNear Miss Candidates:')
near_misses = find_near_misses([x['decision'] for x in decisions])
for nm in near_misses:
    print(f"  - Missed {nm['target_tier']} by {nm['points_away']:.1f} pts (score: {nm['fit_score']:.1f}). Note: {nm['note']}")

# Percentile test under 5 candidates
small_pool = [x['decision'] for x in decisions[:3]]
print('\nPercentile for small pool (3 candidates < 5 threshold):')
for d in small_pool:
    print(f"  Candidate score {d.fit_score}: percentile={calculate_percentile(d, small_pool)}")
