import React, { useEffect, useMemo, useRef, useState } from 'react';
import { getConvergenceZone } from '../../data/samples';
import {
  CandidateRecord,
  CompetencyEvaluation,
  DecisionFlag,
  ParseFailure,
  PoolSummary,
  RankedCandidate,
  RecruiterDecisionState,
} from '../../types/hiring';

type TabKey = 'overview' | 'skills' | 'evidence' | 'notes';

interface StageConvergenceProps {
  ranked: RankedCandidate[];
  selectedIndex: number | null;
  multiSelectedIndices: number[];
  weights: [number, number, number, number];
  weightsAreDefault: boolean;
  weightsOpen: boolean;
  compareTop2: boolean;
  blindMode: boolean;
  poolSummary: PoolSummary | null;
  parseFailures: ParseFailure[];
  candidateActions: Record<string, RecruiterDecisionState>;
  nodeRefs: React.MutableRefObject<Record<number, HTMLButtonElement | null>>;
  onSelectCandidate: (index: number | null, shiftKey?: boolean) => void;
  onToggleMultiSelect: (index: number) => void;
  onWeightChange: (slot: 0 | 1 | 2 | 3, value: number) => void;
  onResetWeights: () => void;
  onCloseWeights: () => void;
  onToggleCompare: () => void;
  onSaveDecision: (candidateId: string, decision: RecruiterDecisionState) => void;
  onBatchDecision: (indices: number[], action: 'shortlist' | 'reject') => void;
  onOpenInvite: (targetIndices?: number[]) => void;
  onBack: () => void;
  onNext: () => void;
}

const WEIGHT_META: readonly { label: string; hint: string }[] = [
  { label: 'Coverage', hint: 'Required skills & competencies' },
  { label: 'Depth & quality', hint: 'Verified project depth' },
  { label: 'Level fit', hint: 'Role seniority alignment' },
  { label: 'Experience', hint: 'Tenure & legacy signal' },
];

const MISSING_CATEGORY_RULES: { label: string; keywords: string[] }[] = [
  {
    label: 'Languages',
    keywords: [
      'python', 'java', 'c++', 'c#', 'c', 'go', 'golang', 'rust', 'javascript',
      'typescript', 'sql', 'ruby', 'php', 'scala', 'kotlin', 'swift', 'r', 'bash',
    ],
  },
  {
    label: 'Backend',
    keywords: [
      'django', 'fastapi', 'flask', 'spring', 'spring boot', 'node', 'node.js',
      'express', 'graphql', 'rest', 'rest api', 'restful', 'microservices', 'grpc',
      'celery', 'sqlalchemy', 'hibernate', '.net', 'asp.net',
    ],
  },
  {
    label: 'Cloud',
    keywords: [
      'aws', 'azure', 'gcp', 'google cloud', 's3', 'ec2', 'lambda', 'eks', 'ecs',
      'cloud', 'serverless', 'iam', 'cloudfront', 'bigquery',
    ],
  },
  {
    label: 'DevOps & data',
    keywords: [
      'docker', 'kubernetes', 'k8s', 'ci/cd', 'terraform', 'jenkins', 'github actions',
      'git', 'linux', 'nginx', 'postgresql', 'postgres', 'mysql', 'mongodb', 'redis',
      'sqlite', 'kafka', 'rabbitmq', 'spark', 'airflow', 'elasticsearch', 'snowflake',
      'prometheus', 'grafana',
    ],
  },
];

const NOISE_WORDS_RE = /^(?:hackerrank|resume|cv|final|updated|latest|draft|intern|internship|v\d+)$/i;
const TRAILING_ROLE_RE = /^(?:sde|engineer|developer)$/i;

function maskPii(text: string, blindMode: boolean): string {
  if (!text || !blindMode) return text || '';
  return text
    .replace(/[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/g, '<EMAIL>')
    .replace(/(?:\+\d[\d\s\-().]{6,}\d|\b\d{10,}\b)/g, '<PHONE>')
    .replace(/(?:github\.com|linkedin\.com)[^\s<>"')]+/gi, '<URL>');
}

/** Condense long backend insight strings into crisp 1-line recruiter bullets. */
function condenseInsight(rawText: string): string {
  if (!rawText) return '';
  let text = rawText
    .replace(/:\s*"[^"]{35,}"/g, '')
    .replace(/"[^"]{35,}"/g, '')
    .replace(/\s+/g, ' ')
    .trim();
  if (text.length > 105) {
    text = `${text.slice(0, 102).replace(/[,\s;:-]+$/, '')}…`;
  }
  return text;
}

function splitInsight(rawText: string): { skill: string; reason: string } {
  const clean = condenseInsight(rawText);
  if (!clean) return { skill: '', reason: '' };
  const match = clean.match(/^([^:·—–-]{1,36}?)\s*(?::|·|—|–|-)\s+(.+)$/);
  if (match) {
    return { skill: match[1].trim(), reason: match[2].trim() };
  }
  return { skill: '', reason: clean };
}

function getBlindLabel(rankZeroBased: number): string {
  const letters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ';
  if (rankZeroBased < 26) return `Candidate ${letters[rankZeroBased]}`;
  return `Candidate ${letters[Math.floor(rankZeroBased / 26) - 1]}${letters[rankZeroBased % 26]}`;
}

function extractReadableNameBase(
  c: CandidateRecord,
  rankPos: number
): { base: string; dupTag: string | null } {
  const rawSource = (c.name || c.filename || `Candidate ${rankPos + 1}`).trim();
  const dupMatch = (c.filename || rawSource).match(/\((\d+)\)/);
  const dupTag = dupMatch ? dupMatch[1] : null;

  const stripped = rawSource
    .replace(/\.(pdf|docx?|txt|rtf)$/gi, '')
    .replace(/\s*\(\d+\)\s*/g, ' ')
    .replace(/[_-]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();

  const tokens = stripped.split(' ').filter(Boolean);
  const kept = tokens.filter((tok, idx) => !(idx >= 1 && NOISE_WORDS_RE.test(tok)));
  while (kept.length >= 3 && TRAILING_ROLE_RE.test(kept[kept.length - 1])) {
    kept.pop();
  }
  const base = (kept.length ? kept : tokens).join(' ').trim() || `Candidate ${rankPos + 1}`;
  return { base, dupTag };
}

function getTierBadgeClass(tier: string): string {
  const t = tier.toLowerCase();
  if (t === 'advance' || t === 'shortlist') return 'tier-badge advance';
  if (t === 'consider') return 'tier-badge consider';
  if (t === 'not_eligible') return 'tier-badge not-eligible';
  if (t === 'not_a_fit' || t === 'reject') return 'tier-badge not-a-fit';
  return 'tier-badge hold';
}

function getConfBadgeClass(conf: string): string {
  const c = conf.toLowerCase();
  if (c === 'high') return 'conf-badge high';
  if (c === 'low') return 'conf-badge low';
  return 'conf-badge medium';
}

function getMatchBadgeClass(cat: string): string {
  const c = cat.toLowerCase();
  if (c.includes('strong') || c.includes('good')) return 'match-badge strong';
  if (c.includes('moderate')) return 'match-badge moderate';
  if (c.includes('weak') && !c.includes('very')) return 'match-badge weak';
  return 'match-badge poor';
}

function formatClaimedLevel(val: unknown): string {
  const s = String(val || 'unknown').toLowerCase();
  if (s === 'explicit' || s === 'applied') return 'Applied';
  if (s === 'listed' || s === 'mentioned') return 'Listed';
  return s.charAt(0).toUpperCase() + s.slice(1);
}

function formatScoredLevel(comp: CompetencyEvaluation): string {
  const cls = String(comp.classification || comp.scored_level || '').toUpperCase();
  if (cls === 'DIRECT_PROVEN' || cls === 'STRONG' || cls === 'DIRECT_EVIDENCE') {
    return (comp.depth ?? 0) >= 4 ? 'Expert' : 'Proficient';
  }
  if (cls === 'PARTIAL') return 'Developing';
  if (cls === 'MENTIONED_ONLY') return 'Mentioned';
  if (cls === 'NOT_EVIDENCED') return 'Not Evidenced';
  return String(comp.scored_level || '—').replace(/_/g, ' ');
}

function groupMissingSkills(skills: string[]): { label: string; items: string[] }[] {
  const groups: Record<string, string[]> = {
    Languages: [],
    Backend: [],
    Cloud: [],
    'DevOps & data': [],
    Practices: [],
  };
  skills.forEach((sk) => {
    const low = sk.toLowerCase().trim();
    let placed = false;
    for (const rule of MISSING_CATEGORY_RULES) {
      if (
        rule.keywords.some(
          (kw) => low === kw || (kw.length > 2 && low.includes(kw))
        )
      ) {
        groups[rule.label].push(sk);
        placed = true;
        break;
      }
    }
    if (!placed) groups.Practices.push(sk);
  });
  return Object.entries(groups)
    .filter(([, items]) => items.length > 0)
    .map(([label, items]) => ({ label, items }));
}

function extractRadarAxes(c: CandidateRecord): [number, number, number, number] {
  const raw = c.raw || {};
  const decision = (raw.decision as Record<string, unknown> | undefined) || {};
  const sb = (decision.score_breakdown as Record<string, unknown> | undefined) || {};
  const sc = (decision.score_components as Record<string, unknown> | undefined) || {};

  const cov = Number(
    sb.coverage ?? sc.coverage ?? raw.skill_coverage ?? (c.scores[1] / 100)
  );
  const depth = Number(
    sb.depth_quality ?? sc.depth_quality ?? raw.semantic_score ?? (c.scores[0] / 100)
  );
  const level = Number(
    sb.level_fit ?? sc.level_fit ?? raw.rule_score ?? (c.scores[2] / 100)
  );
  const exp = Number(
    sb.legacy_signal ?? sc.legacy_signal ?? raw.final_score ?? (c.scores[2] / 100)
  );
  return [
    Math.max(0, Math.min(1, cov)),
    Math.max(0, Math.min(1, depth)),
    Math.max(0, Math.min(1, level)),
    Math.max(0, Math.min(1, exp)),
  ];
}

export const StageConvergence: React.FC<StageConvergenceProps> = ({
  ranked,
  selectedIndex,
  multiSelectedIndices,
  weights,
  weightsAreDefault,
  weightsOpen,
  blindMode,
  poolSummary,
  parseFailures,
  candidateActions,
  nodeRefs,
  onSelectCandidate,
  onToggleMultiSelect,
  onWeightChange,
  onResetWeights,
  onCloseWeights,
  onSaveDecision,
  onBatchDecision,
  onOpenInvite,
  onBack,
  onNext,
}) => {
  const activePos =
    selectedIndex !== null ? ranked.findIndex((r) => r.index === selectedIndex) : -1;
  const active = activePos >= 0 ? ranked[activePos] : null;
  const c = active?.candidate || null;

  const [activeTab, setActiveTab] = useState<TabKey>('overview');
  const [hoveredSegment, setHoveredSegment] = useState<string | null>(null);
  const [showNotEvidenced, setShowNotEvidenced] = useState(false);
  const [expandedCompIdx, setExpandedCompIdx] = useState<number | null>(0);
  const [quoteExpanded, setQuoteExpanded] = useState(false);
  const [allOpen, setAllOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const [sheetExpanded, setSheetExpanded] = useState(true);
  const [sheetHeightVh, setSheetHeightVh] = useState(60);
  const dragStartRef = useRef<{ y: number; h: number; moved: boolean } | null>(null);

  const [draftAction, setDraftAction] = useState<RecruiterDecisionState>({
    action: 'pending',
    reason_tag: '',
    notes: '',
  });
  const [savedNotice, setSavedNotice] = useState<string | null>(null);

  // Build clean, readable candidate names with disambiguators on collisions
  const displayNamesById = useMemo(() => {
    const map = new Map<string, string>();
    if (blindMode) {
      ranked.forEach((o, rankPos) => {
        map.set(o.candidate.candidate_id, getBlindLabel(rankPos));
      });
      return map;
    }

    const parsed = ranked.map((o, rankPos) => ({
      id: o.candidate.candidate_id,
      ...extractReadableNameBase(o.candidate, rankPos),
    }));

    const counts = new Map<string, number>();
    parsed.forEach(({ base }) => {
      const key = base.toLowerCase();
      counts.set(key, (counts.get(key) || 0) + 1);
    });

    const seen = new Map<string, number>();
    const usedFinal = new Set<string>();
    parsed.forEach(({ id, base, dupTag }) => {
      const key = base.toLowerCase();
      if ((counts.get(key) || 0) <= 1) {
        map.set(id, base);
        return;
      }
      const nextOcc = (seen.get(key) || 0) + 1;
      seen.set(key, nextOcc);
      let candidateLabel = dupTag ? `${base} (${dupTag})` : `${base} (${nextOcc})`;
      if (usedFinal.has(candidateLabel.toLowerCase())) {
        candidateLabel = `${base} (${nextOcc})`;
      }
      usedFinal.add(candidateLabel.toLowerCase());
      map.set(id, candidateLabel);
    });

    return map;
  }, [ranked, blindMode]);

  const getDisplayName = (cand: CandidateRecord, rankPos: number) =>
    displayNamesById.get(cand.candidate_id) ||
    (blindMode ? getBlindLabel(rankPos) : extractReadableNameBase(cand, rankPos).base);

  useEffect(() => {
    setHoveredSegment(null);
    setShowNotEvidenced(false);
    setExpandedCompIdx(0);
    setQuoteExpanded(false);
    setSavedNotice(null);
    setSheetExpanded(true);
    setSheetHeightVh(60);
    if (c) {
      setDraftAction(
        candidateActions[c.candidate_id] || {
          action: 'pending',
          reason_tag: '',
          notes: '',
        }
      );
    }
  }, [c?.candidate_id, candidateActions]);

  useEffect(() => {
    window.dispatchEvent(new Event('resize'));
  }, [sheetExpanded, sheetHeightVh]);

  // Esc key priority: Weights popover -> All Candidates -> Deselect candidate
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      if (weightsOpen) {
        e.stopPropagation();
        onCloseWeights();
        return;
      }
      if (allOpen) {
        e.stopPropagation();
        setAllOpen(false);
        return;
      }
      if (selectedIndex !== null) {
        onSelectCandidate(null);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [weightsOpen, allOpen, selectedIndex, onCloseWeights, onSelectCandidate]);

  const exportCsv = (subsetIndices?: number[]) => {
    const targetList = subsetIndices?.length
      ? ranked.filter((o) => subsetIndices.includes(o.index))
      : ranked;
    if (!targetList.length) return;

    const headers = blindMode
      ? [
          'rank',
          'blind_id',
          'tier',
          'displayed_score',
          'fit_score',
          'score_source',
          'confidence_label',
          'tenure_years',
          'action',
        ]
      : [
          'rank',
          'candidate_id',
          'display_name',
          'filename',
          'tier',
          'displayed_score',
          'fit_score',
          'score_source',
          'confidence_label',
          'tenure_years',
          'action',
        ];
    const rows = [headers.join(',')];

    targetList.forEach((o) => {
      const rankPos = ranked.findIndex((r) => r.index === o.index);
      const cand = o.candidate;
      const tierVal = cand.tier || 'hold';
      const dispS = o.matchScore.toFixed(2);
      const fitS = (cand.fitScore ?? o.matchScore).toFixed(2);
      const src = cand.scoreSource || 'legacy';
      const confVal = cand.confidenceLabel || 'medium';
      const exp = (cand.experienceYears ?? 0).toFixed(1);
      const act = candidateActions[cand.candidate_id]?.action || 'pending';

      if (blindMode) {
        rows.push(
          [
            rankPos + 1,
            `"${getBlindLabel(rankPos)}"`,
            tierVal,
            dispS,
            fitS,
            src,
            confVal,
            exp,
            act,
          ].join(',')
        );
      } else {
        const dName = getDisplayName(cand, rankPos).replace(/"/g, '""');
        const fName = (cand.filename || '').replace(/"/g, '""');
        rows.push(
          [
            rankPos + 1,
            cand.candidate_id,
            `"${dName}"`,
            `"${fName}"`,
            tierVal,
            dispS,
            fitS,
            src,
            confVal,
            exp,
            act,
          ].join(',')
        );
      }
    });

    const blob = new Blob([rows.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = blindMode ? 'hirevision_blind_ranking.csv' : 'hirevision_ranking.csv';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  // Selected candidate derived fields (unified with canvas score)
  const raw = c?.raw || {};
  const decision = (raw.decision as Record<string, unknown> | undefined) || {};
  const sb = (decision.score_breakdown as Record<string, unknown> | undefined) || {};
  const sc = (decision.score_components as Record<string, unknown> | undefined) || {};

  const fitVal = active ? Math.round(active.matchScore) : 0;

  const totalW = weights[0] + weights[1] + weights[2] + weights[3] || 1;
  const covEarned = Number(sb.coverage ?? sc.coverage ?? raw.skill_coverage ?? 0);
  const depthEarned = Number(sb.depth_quality ?? sc.depth_quality ?? raw.semantic_score ?? 0);
  const levelEarned = Number(sb.level_fit ?? sc.level_fit ?? raw.rule_score ?? 0);
  const expEarned = Number(
    sb.legacy_signal ?? sc.legacy_signal ?? raw.final_score ?? (fitVal / 100)
  );

  const covWeight = weightsAreDefault ? Number(sb.coverage_weight ?? 0.55) : weights[0] / totalW;
  const depthWeight = weightsAreDefault
    ? Number(sb.depth_quality_weight ?? 0.2)
    : weights[1] / totalW;
  const levelWeight = weightsAreDefault
    ? Number(sb.level_fit_weight ?? 0.15)
    : weights[2] / totalW;
  const expWeight = weightsAreDefault
    ? Number(sb.legacy_signal_weight ?? 0.1)
    : weights[3] / totalW;

  const scoreSegments = [
    {
      key: 'coverage',
      label: 'Coverage',
      color: '#7fd1c7',
      earned: Math.max(0, Math.min(1, covEarned)),
      weight: covWeight,
      pts: Number((Math.max(0, Math.min(1, covEarned)) * covWeight * 100).toFixed(1)),
    },
    {
      key: 'depth',
      label: 'Depth & quality',
      color: '#5fb0d8',
      earned: Math.max(0, Math.min(1, depthEarned)),
      weight: depthWeight,
      pts: Number((Math.max(0, Math.min(1, depthEarned)) * depthWeight * 100).toFixed(1)),
    },
    {
      key: 'level',
      label: 'Level fit',
      color: '#8c82d8',
      earned: Math.max(0, Math.min(1, levelEarned)),
      weight: levelWeight,
      pts: Number((Math.max(0, Math.min(1, levelEarned)) * levelWeight * 100).toFixed(1)),
    },
    {
      key: 'experience',
      label: 'Experience',
      color: '#e8a06a',
      earned: Math.max(0, Math.min(1, expEarned)),
      weight: expWeight,
      pts: Number((Math.max(0, Math.min(1, expEarned)) * expWeight * 100).toFixed(1)),
    },
  ];

  const totalSegPts = scoreSegments.reduce((sum, seg) => sum + seg.pts, 0);
  const activeSegment = scoreSegments.find((s) => s.key === hoveredSegment) || null;
  const scoreExplanation = String(raw.score_explanation || decision.score_explanation || '').trim();
  const capsApplied = ((decision.caps_applied as string[] | undefined) || []).filter(Boolean);

  const tier = (c?.tier || String(decision.recommendation || 'hold')).toLowerCase();
  const conf = (
    c?.confidenceLabel || String(decision.confidence_label || 'medium')
  ).toLowerCase();
  const matchCat = c?.matchCategory || 'Match';

  const flags = (
    (decision.flags as DecisionFlag[] | undefined) ||
    (raw.flags as DecisionFlag[] | undefined) ||
    []
  );

  const provenSkills = c?.provenSkills || [];
  const partialSkills = c?.partialSkills || [];
  const mentionedOnlySkills = c?.mentionedOnlySkills || [];
  const missingSkills = c?.missingSkills || [];
  const missingGroups = useMemo(() => groupMissingSkills(missingSkills), [missingSkills]);

  const rawInsights = c?.candidateInsights || {};
  const decisionStrengths = (decision.strengths as Record<string, unknown>[] | undefined) || [];
  const decisionConcerns = (decision.concerns as Record<string, unknown>[] | undefined) || [];

  const strengthsList: { skill: string; reason: string }[] = (
    decisionStrengths.length
      ? decisionStrengths.map((s) => {
          const name = String(s.competency_name || '').trim();
          const summary = String(s.summary || s.reasoning || '').trim();
          const depthStr = s.rating_or_depth ? `, ${s.rating_or_depth}` : '';
          if (name) {
            return { skill: name, reason: condenseInsight(`${summary}${depthStr}`) };
          }
          return splitInsight(summary);
        })
      : (rawInsights.strengths || []).map(splitInsight)
  )
    .filter((item) => item.skill || item.reason)
    .slice(0, 3);

  const risksList: { skill: string; reason: string }[] = (
    decisionConcerns.length
      ? decisionConcerns.map((s) => {
          const name = String(s.competency_name || '').trim();
          const summary = String(s.summary || s.reasoning || '').trim();
          if (name) {
            return { skill: name, reason: condenseInsight(summary) };
          }
          return splitInsight(summary);
        })
      : (rawInsights.weaknesses || []).map(splitInsight)
  )
    .filter((item) => item.skill || item.reason)
    .slice(0, 3);

  const compEvaluations = (
    (decision.competency_evaluations as CompetencyEvaluation[] | undefined) ||
    (raw.competencies as CompetencyEvaluation[] | undefined) ||
    []
  );
  const notEvidencedCount = compEvaluations.filter(
    (ce) =>
      String(ce.classification || ce.scored_level || '').toUpperCase() === 'NOT_EVIDENCED'
  ).length;
  const visibleEvaluations = showNotEvidenced
    ? compEvaluations
    : compEvaluations.filter(
        (ce) =>
          String(ce.classification || ce.scored_level || '').toUpperCase() !== 'NOT_EVIDENCED'
      );

  const currentAction = c ? candidateActions[c.candidate_id]?.action || 'pending' : 'pending';

  // Radar comparison: selected vs next-best (or top 2 when none selected)
  const radarData = useMemo(() => {
    if (ranked.length < 2) return null;
    const primaryRankPos = activePos >= 0 ? activePos : 0;
    const compareRankPos = primaryRankPos === 0 ? 1 : 0;
    const primaryItem = ranked[primaryRankPos];
    const compareItem = ranked[compareRankPos];

    const selAxes = extractRadarAxes(primaryItem.candidate);
    const cmpAxes = extractRadarAxes(compareItem.candidate);
    const toPoints = (axes: [number, number, number, number]) => {
      const cx = 70;
      const cy = 62;
      const maxR = 42;
      const coords = [
        [cx, cy - axes[0] * maxR],
        [cx + axes[1] * maxR, cy],
        [cx, cy + axes[2] * maxR],
        [cx - axes[3] * maxR, cy],
      ];
      return coords.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' ');
    };

    return {
      selPoly: toPoints(selAxes),
      cmpPoly: toPoints(cmpAxes),
      selLabel: getDisplayName(primaryItem.candidate, primaryRankPos),
      selScore: Math.round(primaryItem.matchScore),
      cmpLabel: getDisplayName(compareItem.candidate, compareRankPos),
      cmpScore: Math.round(compareItem.matchScore),
      cmpIndex: compareItem.index,
    };
  }, [ranked, activePos, displayNamesById, blindMode]);

  const filteredCandidates = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return ranked
      .map((o, rankPos) => ({ o, rankPos }))
      .filter(({ o, rankPos }) => {
        if (!q) return true;
        const name = getDisplayName(o.candidate, rankPos).toLowerCase();
        const tierTxt = String(o.candidate.tier || '').toLowerCase();
        return name.includes(q) || tierTxt.includes(q);
      });
  }, [ranked, searchQuery, displayNamesById, blindMode]);

  // 74px circular score gauge (r=32, 4px stroke)
  const ringR = 32;
  const ringC = 2 * Math.PI * ringR;
  const ringOffset = ringC * (1 - Math.max(0, Math.min(100, fitVal)) / 100);

  const fullQuote = c ? maskPii(c.quote, blindMode) : '';
  const isLongQuote = fullQuote.length > 165;
  const shownQuote =
    isLongQuote && !quoteExpanded
      ? `${fullQuote.slice(0, 160).replace(/[,\s;:-]+$/, '')}…`
      : fullQuote;

  const auditReasons = flags
    .map((f) => maskPii(f.message || f.flag || f.name || f.code || 'Review flag', blindMode))
    .join(' · ');

  const handleNodeKeyDown = (
    e: React.KeyboardEvent<HTMLButtonElement>,
    rankIdx: number
  ) => {
    if (
      e.key === 'ArrowRight' ||
      e.key === 'ArrowDown' ||
      e.key === 'ArrowLeft' ||
      e.key === 'ArrowUp'
    ) {
      e.preventDefault();
      e.nativeEvent.stopPropagation();
      if (!ranked.length) return;
      const delta = e.key === 'ArrowRight' || e.key === 'ArrowDown' ? 1 : -1;
      const targetPos = (rankIdx + delta + ranked.length) % ranked.length;
      const targetIdx = ranked[targetPos].index;
      nodeRefs.current[targetIdx]?.focus();
    }
  };

  const handleTabKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const tabs: TabKey[] = ['overview', 'skills', 'evidence', 'notes'];
    const cur = tabs.indexOf(activeTab);
    if (e.key === 'ArrowRight') {
      e.preventDefault();
      e.nativeEvent.stopPropagation();
      setActiveTab(tabs[(cur + 1) % tabs.length]);
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault();
      e.nativeEvent.stopPropagation();
      setActiveTab(tabs[(cur - 1 + tabs.length) % tabs.length]);
    }
  };

  return (
    <>
      {/* Top-bar Adjust Weights Popover */}
      {weightsOpen && (
        <div
          className="conv-weights-popover"
          role="dialog"
          aria-label="Adjust scoring component weights"
        >
          <div className="conv-block-head">
            <span>Adjust scoring weights</span>
            <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
              {!weightsAreDefault && (
                <button
                  type="button"
                  className="pool-clear-btn"
                  onClick={onResetWeights}
                >
                  Reset defaults
                </button>
              )}
              <button
                type="button"
                className="conv-icon-btn conv-icon-sm"
                aria-label="Close weights popover"
                onClick={onCloseWeights}
              >
                ✕
              </button>
            </div>
          </div>

          <div className="conv-weights-list">
            {WEIGHT_META.map((meta, idx) => {
              const slot = idx as 0 | 1 | 2 | 3;
              const pct = Math.round((weights[slot] / totalW) * 100);
              return (
                <label key={meta.label}>
                  <span>
                    <span>
                      {meta.label}{' '}
                      <small className="conv-muted" style={{ fontSize: 11 }}>
                        ({meta.hint})
                      </small>
                    </span>
                    <b style={{ color: 'var(--acc)' }}>{pct}%</b>
                  </span>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={weights[slot]}
                    onChange={(e) => onWeightChange(slot, Number(e.target.value))}
                  />
                </label>
              );
            })}
          </div>
        </div>
      )}

      {/* Accessible clickable & keyboard-navigable node overlay synced with canvas */}
      <div className="conv-nodes-layer" aria-label="Candidate spatial constellation">
        {ranked.map((o, rankIdx) => {
          const isSelected = selectedIndex !== null && o.index === selectedIndex;
          const isMulti = multiSelectedIndices.includes(o.index);
          const readableName = getDisplayName(o.candidate, rankIdx);
          const scoreInt = Math.round(o.matchScore);
          const zone = getConvergenceZone(o.matchScore);

          return (
            <button
              key={o.candidate.candidate_id}
              ref={(el) => {
                nodeRefs.current[o.index] = el;
              }}
              type="button"
              className={`conv-node-btn ${isSelected ? 'selected' : ''} ${isMulti ? 'multi' : ''}`}
              style={{ ['--node-zone-color' as string]: zone.color }}
              aria-label={`Rank ${rankIdx + 1}, ${readableName}, score ${scoreInt}, ${zone.fitText}`}
              aria-pressed={isSelected}
              onKeyDown={(e) => handleNodeKeyDown(e, rankIdx)}
              onClick={(e) => {
                e.stopPropagation();
                onSelectCandidate(o.index, e.shiftKey);
              }}
            >
              <span className="conv-node-lbl">
                <span className="conv-node-rank">{rankIdx + 1} ·</span>
                <span className="conv-node-name">{readableName}</span>
                <b className="conv-node-score">{scoreInt}</b>
              </span>
            </button>
          );
        })}
      </div>

      {/* Empty state prompt when nothing is selected */}
      {!c && (
        <div className="conv-empty-pill" role="status">
          Select a candidate in the space to see their results
        </div>
      )}

      {/* Single Glass Right Candidate Panel (bottom sheet under 1100px) */}
      {c && (
        <aside
          className={`card conv-results-panel ${sheetExpanded ? 'sheet-open' : 'sheet-collapsed'}`}
          id="nocturne-side"
          aria-label="Selected candidate results"
          style={
            sheetExpanded
              ? ({ '--sheet-h': `${sheetHeightVh}vh` } as React.CSSProperties)
              : undefined
          }
        >
          {/* Mobile/Tablet Bottom Sheet Handle (<= 1100px only) */}
          <button
            type="button"
            className="conv-sheet-handle"
            aria-label={sheetExpanded ? 'Minimize candidate panel' : 'Expand candidate panel'}
            aria-expanded={sheetExpanded}
            onPointerDown={(e) => {
              dragStartRef.current = {
                y: e.clientY,
                h: sheetExpanded ? sheetHeightVh : 20,
                moved: false,
              };
              e.currentTarget.setPointerCapture(e.pointerId);
            }}
            onPointerMove={(e) => {
              if (!dragStartRef.current) return;
              const dy = dragStartRef.current.y - e.clientY;
              if (Math.abs(dy) > 6) dragStartRef.current.moved = true;
              const deltaVh = (dy / Math.max(320, window.innerHeight)) * 100;
              const nextVh = Math.max(24, Math.min(82, dragStartRef.current.h + deltaVh));
              if (nextVh > 30) {
                setSheetExpanded(true);
                setSheetHeightVh(Math.round(nextVh));
              }
            }}
            onPointerUp={(e) => {
              const st = dragStartRef.current;
              dragStartRef.current = null;
              if (!st) return;
              if (!st.moved) {
                setSheetExpanded((v) => !v);
                return;
              }
              const dy = st.y - e.clientY;
              const nextVh = st.h + (dy / Math.max(320, window.innerHeight)) * 100;
              if (nextVh < 32) {
                setSheetExpanded(false);
              } else {
                setSheetExpanded(true);
                setSheetHeightVh(nextVh > 70 ? 78 : 60);
              }
            }}
          >
            <span className="conv-sheet-bar" aria-hidden="true" />
          </button>

          {/* Header Row */}
          <div className="conv-panel-head">
            <div className="conv-verdict-top">
              <div className="conv-ring-wrap" aria-label={`Fit score ${fitVal} out of 100`}>
                <svg viewBox="0 0 74 74" className="conv-ring-svg" aria-hidden="true">
                  <circle cx="37" cy="37" r={ringR} className="conv-ring-bg" />
                  <circle
                    cx="37"
                    cy="37"
                    r={ringR}
                    className="conv-ring-fg"
                    style={{
                      strokeDasharray: ringC,
                      strokeDashoffset: ringOffset,
                    }}
                  />
                </svg>
                <div className="conv-ring-text">
                  <strong>{fitVal}</strong>
                  <span>/ 100</span>
                </div>
              </div>

              <div className="conv-verdict-info">
                <div className="conv-rank-eyebrow">
                  Rank {activePos + 1} of {ranked.length}
                </div>
                <h2
                  className="conv-verdict-name"
                  title={getDisplayName(c, activePos)}
                >
                  {getDisplayName(c, activePos)}
                </h2>
                {!blindMode && (c.filename || c.name) && (
                  <div className="conv-verdict-file" title={c.filename || c.name}>
                    {c.filename || c.name}
                  </div>
                )}
              </div>

              <div className="conv-nav-pager">
                {ranked.length > 1 && (
                  <>
                    <span className="sr-only">
                      {activePos + 1}/{ranked.length}
                    </span>
                    <button
                      type="button"
                      className="conv-icon-btn"
                      aria-label={`Previous ranked candidate (${activePos + 1} of ${ranked.length})`}
                      title={`Previous candidate (${activePos + 1}/${ranked.length})`}
                      onClick={() => {
                        const prevPos = (activePos - 1 + ranked.length) % ranked.length;
                        onSelectCandidate(ranked[prevPos].index);
                      }}
                    >
                      ‹
                    </button>
                    <button
                      type="button"
                      className="conv-icon-btn"
                      aria-label={`Next ranked candidate (${activePos + 1} of ${ranked.length})`}
                      title={`Next candidate (${activePos + 1}/${ranked.length})`}
                      onClick={() => {
                        const nextPos = (activePos + 1) % ranked.length;
                        onSelectCandidate(ranked[nextPos].index);
                      }}
                    >
                      ›
                    </button>
                  </>
                )}
                <button
                  type="button"
                  className="conv-icon-btn"
                  aria-label="Close candidate panel"
                  title="Close (Esc)"
                  onClick={() => onSelectCandidate(null)}
                >
                  ✕
                </button>
              </div>
            </div>

            <div className="conv-verdict-badges">
              <span className={getTierBadgeClass(tier)}>{tier.replace('_', ' ')}</span>
              <span className={getConfBadgeClass(conf)}>{conf} confidence</span>
              <span className={getMatchBadgeClass(matchCat)}>{matchCat}</span>
            </div>

            <p className="conv-verdict-summary" title={fullQuote}>
              {shownQuote}
              {isLongQuote && (
                <button
                  type="button"
                  className="conv-more-btn"
                  onClick={() => setQuoteExpanded((v) => !v)}
                >
                  {quoteExpanded ? 'Less' : 'More'}
                </button>
              )}
            </p>

            <div className="conv-verdict-actions">
              <button
                type="button"
                className="conv-btn-primary"
                onClick={() => onOpenInvite([active!.index])}
              >
                Invite to interview
              </button>
              <button
                type="button"
                className={`conv-btn-ghost ${currentAction === 'shortlist' ? 'active-teal' : ''}`}
                aria-pressed={currentAction === 'shortlist'}
                onClick={() =>
                  onSaveDecision(c.candidate_id, {
                    ...draftAction,
                    action: currentAction === 'shortlist' ? 'pending' : 'shortlist',
                    reason_tag: draftAction.reason_tag || 'shortlisted',
                  })
                }
              >
                {currentAction === 'shortlist' ? '✓ Shortlisted' : 'Shortlist'}
              </button>
              <button
                type="button"
                className={`conv-btn-rose ${currentAction === 'reject' ? 'active-rose' : ''}`}
                aria-pressed={currentAction === 'reject'}
                onClick={() =>
                  onSaveDecision(c.candidate_id, {
                    ...draftAction,
                    action: currentAction === 'reject' ? 'pending' : 'reject',
                    reason_tag: draftAction.reason_tag || 'rejected',
                  })
                }
              >
                {currentAction === 'reject' ? '✕ Rejected' : 'Reject'}
              </button>
            </div>

            {/* Panel Tabs */}
            <div
              className="conv-tabs"
              role="tablist"
              aria-label="Candidate analysis sections"
              onKeyDown={handleTabKeyDown}
            >
              {(
                [
                  ['overview', 'Overview'],
                  ['skills', 'Skills'],
                  ['evidence', 'Evidence'],
                  ['notes', 'Notes'],
                ] as const
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  role="tab"
                  id={`tab-${key}`}
                  aria-selected={activeTab === key}
                  aria-controls={`panel-${key}`}
                  className={activeTab === key ? 'on' : ''}
                  onClick={() => setActiveTab(key)}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          {/* Scrollable Tab Body */}
          <div className="conv-panel-scroll dark-scroll">
            {activeTab === 'overview' && (
              <div
                role="tabpanel"
                id="panel-overview"
                aria-labelledby="tab-overview"
                className="conv-tab-pane"
              >
                <div className="conv-block">
                  <div className="conv-block-head">
                    <span>How the score is built</span>
                    <span className="conv-muted" style={{ fontSize: 12 }}>
                      {activeSegment
                        ? `${Math.round(activeSegment.earned * 100)}% earned × ${Math.round(activeSegment.weight * 100)}% = ${activeSegment.pts} pts`
                        : 'Hover a segment to inspect'}
                    </span>
                  </div>

                  <div className="conv-stacked-bar" aria-label="Score contribution breakdown">
                    {scoreSegments.map((seg) => (
                      <button
                        key={seg.key}
                        type="button"
                        className={`conv-stack-seg ${hoveredSegment === seg.key ? 'active' : ''}`}
                        style={{
                          width: `${
                            totalSegPts > 0
                              ? Math.max(2, (seg.pts / totalSegPts) * 100)
                              : 25
                          }%`,
                          background: seg.color,
                        }}
                        aria-label={`${seg.label}: ${Math.round(seg.earned * 100)}% earned times ${Math.round(seg.weight * 100)}% weight equals ${seg.pts} points`}
                        onMouseEnter={() => setHoveredSegment(seg.key)}
                        onMouseLeave={() => setHoveredSegment(null)}
                        onFocus={() => setHoveredSegment(seg.key)}
                        onBlur={() => setHoveredSegment(null)}
                      />
                    ))}
                  </div>

                  <div className="conv-legend-list">
                    {scoreSegments.map((seg) => (
                      <div
                        key={seg.key}
                        className={`conv-legend-row ${hoveredSegment === seg.key ? 'active' : ''}`}
                        onMouseEnter={() => setHoveredSegment(seg.key)}
                        onMouseLeave={() => setHoveredSegment(null)}
                      >
                        <span className="conv-legend-name">
                          <i style={{ background: seg.color }} />
                          {seg.label}
                        </span>
                        <span className="conv-muted">{Math.round(seg.weight * 100)}% weight</span>
                        <b>{seg.pts.toFixed(1)} pts</b>
                      </div>
                    ))}
                  </div>
                  {(scoreExplanation || capsApplied.length > 0) && (
                    <p
                      className="conv-muted"
                      style={{
                        margin: '10px 0 0',
                        fontSize: 12,
                        lineHeight: 1.45,
                        borderTop: '1px solid rgba(255,255,255,.07)',
                        paddingTop: 8,
                      }}
                    >
                      {scoreExplanation}
                      {capsApplied.length > 0 && (
                        <span>
                          {scoreExplanation ? ' · ' : ''}
                          Policy cap: {capsApplied.join(', ')}
                        </span>
                      )}
                    </p>
                  )}
                </div>

                <div className="conv-insights-split">
                  <div className="conv-insight-col conv-insight-strengths">
                    <h4 className="conv-eyebrow-teal">Strengths</h4>
                    {strengthsList.length ? (
                      <>
                        <ul className="conv-insight-list">
                          {strengthsList.map((item, i) => (
                            <li key={i}>
                              {item.skill && <strong>{maskPii(item.skill, blindMode)}</strong>}
                              {item.skill && item.reason && (
                                <span className="conv-muted"> · </span>
                              )}
                              {item.reason && (
                                <span className="conv-muted">
                                  {maskPii(item.reason, blindMode)}
                                </span>
                              )}
                            </li>
                          ))}
                        </ul>
                        {compEvaluations.length > 0 && (
                          <button
                            type="button"
                            className="conv-see-evidence"
                            onClick={() => setActiveTab('evidence')}
                          >
                            See evidence →
                          </button>
                        )}
                      </>
                    ) : (
                      <p className="conv-muted" style={{ fontSize: 12.5 }}>
                        No standout strengths recorded.
                      </p>
                    )}
                  </div>

                  <div className="conv-insight-col conv-insight-risks">
                    <h4 className="conv-eyebrow-orange">Risks</h4>
                    {risksList.length ? (
                      <ul className="conv-insight-list">
                        {risksList.map((item, i) => (
                          <li key={i}>
                            {item.skill && <strong>{maskPii(item.skill, blindMode)}</strong>}
                            {item.skill && item.reason && (
                              <span className="conv-muted"> · </span>
                            )}
                            {item.reason && (
                              <span className="conv-muted">
                                {maskPii(item.reason, blindMode)}
                              </span>
                            )}
                          </li>
                        ))}
                      </ul>
                    ) : (
                      <p className="conv-muted" style={{ fontSize: 12.5 }}>
                        No major gaps or risks flagged.
                      </p>
                    )}
                  </div>
                </div>
              </div>
            )}

            {activeTab === 'skills' && (
              <div
                role="tabpanel"
                id="panel-skills"
                aria-labelledby="tab-skills"
                className="conv-tab-pane"
              >
                <div className="conv-skill-row">
                  <div className="conv-block-head">
                    <span>Proven skills ({provenSkills.length})</span>
                  </div>
                  <div className="skills-wrap">
                    {provenSkills.length > 0 ? (
                      provenSkills.map((sk) => (
                        <span className="skill-chip ok" key={sk}>
                          ✓ {sk}
                        </span>
                      ))
                    ) : (
                      <span className="conv-muted">No proven skills detected.</span>
                    )}
                  </div>
                </div>

                {partialSkills.length > 0 && (
                  <div className="conv-skill-row">
                    <div className="conv-block-head">
                      <span>Partial / transferable ({partialSkills.length})</span>
                    </div>
                    <div className="skills-wrap">
                      {partialSkills.map((sk) => (
                        <span className="skill-chip partial" key={sk}>
                          ◐ {sk}
                        </span>
                      ))}
                    </div>
                  </div>
                )}

                <div className="conv-skill-row">
                  <div className="conv-block-head">
                    <span>Mentioned-only ({mentionedOnlySkills.length})</span>
                  </div>
                  <div className="skills-wrap">
                    {mentionedOnlySkills.length > 0 ? (
                      mentionedOnlySkills.map((sk) => (
                        <span className="skill-chip warn" key={sk}>
                          • {sk}
                        </span>
                      ))
                    ) : (
                      <span style={{ color: 'var(--conv-teal-light, #8fe0d6)', fontSize: 12.5 }}>
                        ✓ All matched skills are backed by evidence.
                      </span>
                    )}
                  </div>
                </div>

                <div className="conv-skill-row">
                  <div className="conv-block-head">
                    <span>Missing skills ({missingSkills.length})</span>
                  </div>
                  {missingGroups.length > 0 ? (
                    <div className="conv-missing-groups">
                      {missingGroups.map((grp) => (
                        <div key={grp.label} className="conv-missing-group">
                          <div className="conv-muted" style={{ fontSize: 11.5 }}>
                            {grp.label} ({grp.items.length})
                          </div>
                          <div className="skills-wrap">
                            {grp.items.map((sk) => (
                              <span className="skill-chip miss-dashed" key={sk}>
                                {sk}
                              </span>
                            ))}
                          </div>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <span style={{ color: 'var(--conv-teal-light, #8fe0d6)', fontSize: 12.5 }}>
                      No missing required skills.
                    </span>
                  )}
                </div>
              </div>
            )}

            {activeTab === 'evidence' && (
              <div
                role="tabpanel"
                id="panel-evidence"
                aria-labelledby="tab-evidence"
                className="conv-tab-pane"
              >
                <div className="conv-block-head">
                  <span>Competency evidence</span>
                  {notEvidencedCount > 0 && (
                    <button
                      type="button"
                      className="conv-toggle-link"
                      onClick={() => {
                        setShowNotEvidenced((v) => !v);
                        setExpandedCompIdx(0);
                      }}
                    >
                      {showNotEvidenced
                        ? `Hide not evidenced (${notEvidencedCount})`
                        : `Show not evidenced (${notEvidencedCount})`}
                    </button>
                  )}
                </div>

                {visibleEvaluations.length > 0 ? (
                  <div className="conv-ev-list">
                    {visibleEvaluations.map((ce, i) => {
                      const depthVal = Math.max(0, Math.min(4, Number(ce.depth ?? 0)));
                      const creditVal = ce.credit != null ? Number(ce.credit).toFixed(2) : '0.00';
                      const isExpanded = expandedCompIdx === i;

                      return (
                        <div
                          key={`${ce.name}-${i}`}
                          className={`conv-ev-item ${isExpanded ? 'open' : ''}`}
                        >
                          <button
                            type="button"
                            className="conv-ev-trigger"
                            aria-expanded={isExpanded}
                            onClick={() => setExpandedCompIdx(isExpanded ? null : i)}
                          >
                            <span className="conv-ev-left">
                              <strong className="conv-ev-name">{ce.name}</strong>
                              <span className="conv-credit-pill">{creditVal} credit</span>
                            </span>
                            <span className="conv-ev-right">
                              <span className="conv-ev-level">
                                {formatClaimedLevel(ce.claimed_level)} → {formatScoredLevel(ce)}
                              </span>
                              <span
                                className="conv-depth-dots"
                                title={`Depth ${depthVal} of 4`}
                                aria-label={`Depth ${depthVal} of 4`}
                              >
                                {[1, 2, 3, 4].map((d) => (
                                  <i key={d} className={d <= depthVal ? 'on' : ''} />
                                ))}
                              </span>
                            </span>
                          </button>

                          <div className="conv-ev-collapse" aria-hidden={!isExpanded}>
                            <div className="conv-ev-collapse-inner">
                              <div className="conv-ev-body">
                                <blockquote className="conv-ev-quote">
                                  {ce.evidence_quote
                                    ? `“${maskPii(ce.evidence_quote, blindMode)}”`
                                    : 'No verbatim resume snippet extracted for this competency.'}
                                </blockquote>

                                <div className="conv-ev-meta">
                                  <span className="conv-muted">
                                    Source: {ce.source_section || ce.section || 'Resume Text'}
                                  </span>
                                  <span
                                    className={
                                      ce.quote_verified
                                        ? 'conv-ev-verified'
                                        : ce.verification_source === 'contradicted'
                                          ? 'conv-ev-contradicted'
                                          : 'conv-muted'
                                    }
                                  >
                                    {ce.quote_verified
                                      ? '✓ Verbatim verified'
                                      : ce.verification_source === 'contradicted'
                                        ? '✕ Contradicted'
                                        : 'Inferred'}
                                  </span>
                                </div>

                                {(ce.rationale || ce.reasoning) && (
                                  <p className="conv-ev-why">
                                    <strong>Why:</strong>{' '}
                                    {maskPii(ce.rationale || ce.reasoning || '', blindMode)}
                                  </p>
                                )}
                              </div>
                            </div>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                ) : (
                  <p className="conv-muted" style={{ fontSize: 13 }}>
                    No competency evaluations available for this candidate.
                  </p>
                )}
              </div>
            )}

            {activeTab === 'notes' && (
              <div
                role="tabpanel"
                id="panel-notes"
                aria-labelledby="tab-notes"
                className="conv-tab-pane conv-notes-pane"
              >
                <div className="conv-notes-field">
                  <label>
                    <span>Recruiter decision</span>
                    <select
                      className="conv-select"
                      value={draftAction.action}
                      onChange={(e) =>
                        setDraftAction((prev) => ({
                          ...prev,
                          action: e.target.value as RecruiterDecisionState['action'],
                        }))
                      }
                    >
                      <option value="pending">Pending Review</option>
                      <option value="shortlist">Shortlist for Interview</option>
                      <option value="hold">Hold for Later Review</option>
                      <option value="reject">Reject</option>
                    </select>
                  </label>
                </div>

                <div className="conv-notes-field">
                  <label>
                    <span>Reason tag</span>
                    <input
                      type="text"
                      placeholder="e.g. strong_evidence, missing_cloud"
                      value={draftAction.reason_tag}
                      onChange={(e) =>
                        setDraftAction((prev) => ({ ...prev, reason_tag: e.target.value }))
                      }
                    />
                  </label>
                </div>

                <div className="conv-notes-field">
                  <label>
                    <span>Recruiter notes</span>
                    <textarea
                      rows={5}
                      placeholder="Add interview focus areas or hiring committee notes..."
                      value={draftAction.notes}
                      onChange={(e) =>
                        setDraftAction((prev) => ({ ...prev, notes: e.target.value }))
                      }
                    />
                  </label>
                </div>

                <div className="conv-notes-actions">
                  <button
                    type="button"
                    className="conv-btn-primary"
                    onClick={() => {
                      onSaveDecision(c.candidate_id, {
                        ...draftAction,
                        reason_tag: draftAction.reason_tag.trim() || 'recruiter_review',
                      });
                      setSavedNotice(`Saved "${draftAction.action.toUpperCase()}" decision.`);
                    }}
                  >
                    Save decision
                  </button>
                  {savedNotice && (
                    <span style={{ color: '#8fe0d6', fontSize: 12.5 }}>{savedNotice}</span>
                  )}
                </div>
              </div>
            )}
          </div>

          {/* One-line Panel Footer */}
          <div className="conv-audit-footer" title={flags.length ? auditReasons : undefined}>
            {flags.length === 0 ? (
              <span className="conv-audit-ok">
                ✓ No audit flags triggered (automated check only).
              </span>
            ) : (
              <span className="conv-audit-flag">
                ⚑ {flags.length} audit flag{flags.length > 1 ? 's' : ''}: {auditReasons}
              </span>
            )}
          </div>
        </aside>
      )}

      {/* Bottom-Left Compare Profiles Radar Card (desktop) */}
      {radarData && (
        <div
          className="conv-radar-card"
          aria-label={`Compare profiles radar: ${radarData.selLabel} and ${radarData.cmpLabel}`}
        >
          <div className="conv-radar-title">Compare profiles</div>
          <svg
            viewBox="0 0 140 124"
            className="conv-radar-svg"
            role="img"
            aria-label={`Radar chart comparing ${radarData.selLabel} (score ${radarData.selScore}) and ${radarData.cmpLabel} (score ${radarData.cmpScore}) across Coverage, Depth, Level, and Experience`}
          >
            <polygon points="70,20 112,62 70,104 28,62" className="radar-grid" />
            <polygon points="70,41 91,62 70,83 49,62" className="radar-grid" />
            <line x1="70" y1="20" x2="70" y2="104" className="radar-axis" />
            <line x1="28" y1="62" x2="112" y2="62" className="radar-axis" />
            <polygon points={radarData.cmpPoly} className="radar-poly-cmp" />
            <polygon points={radarData.selPoly} className="radar-poly-sel" />
            <text x="70" y="12" textAnchor="middle" className="radar-lbl">
              Coverage
            </text>
            <text x="116" y="65" textAnchor="start" className="radar-lbl">
              Depth
            </text>
            <text x="70" y="118" textAnchor="middle" className="radar-lbl">
              Level
            </text>
            <text x="24" y="65" textAnchor="end" className="radar-lbl">
              Exp
            </text>
          </svg>
          <div className="conv-radar-legend">
            <span className="conv-radar-item" title={`${radarData.selLabel} · ${radarData.selScore}`}>
              <i style={{ background: '#7fd1c7' }} />
              <span>{radarData.selLabel}</span>
            </span>
            <button
              type="button"
              className="conv-radar-cmp-btn"
              title={`Inspect ${radarData.cmpLabel} (${radarData.cmpScore})`}
              onClick={() => onSelectCandidate(radarData.cmpIndex)}
            >
              <i style={{ background: '#8c82d8' }} />
              <span>{radarData.cmpLabel}</span>
            </button>
          </div>
        </div>
      )}

      {/* Bottom Glass Dock Pill */}
      <div className="conv-float-bar">
        {allOpen && (
          <div className="conv-all-popover" role="dialog" aria-label="All candidates list">
            <div className="conv-all-head">
              <input
                type="text"
                placeholder="Search candidates by name or tier..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
              />
              <button
                type="button"
                className="conv-icon-btn conv-icon-sm"
                aria-label="Close all candidates list"
                onClick={() => setAllOpen(false)}
              >
                ✕
              </button>
            </div>

            <div className="conv-all-list dark-scroll">
              {filteredCandidates.map(({ o, rankPos }) => {
                const cand = o.candidate;
                const isMulti = multiSelectedIndices.includes(o.index);
                const isSelected = selectedIndex === o.index;
                const candTier = (cand.tier || 'hold').toLowerCase();
                const savedAct = candidateActions[cand.candidate_id]?.action || 'pending';
                const labelName = getDisplayName(cand, rankPos);
                return (
                  <div
                    key={cand.candidate_id}
                    className={`conv-all-row ${isSelected ? 'on' : ''}`}
                  >
                    <input
                      type="checkbox"
                      checked={isMulti}
                      aria-label={`Select ${labelName} for batch action`}
                      onChange={() => onToggleMultiSelect(o.index)}
                    />
                    <button
                      type="button"
                      className="conv-all-pick"
                      onClick={() => {
                        onSelectCandidate(o.index);
                        setAllOpen(false);
                      }}
                    >
                      <span className="conv-all-name">
                        {rankPos + 1}. {labelName}
                      </span>
                      {savedAct === 'shortlist' && (
                        <span className="conv-act-chip shortlist">Shortlisted</span>
                      )}
                      {savedAct === 'reject' && (
                        <span className="conv-act-chip reject">Rejected</span>
                      )}
                      {savedAct === 'hold' && (
                        <span className="conv-act-chip hold">Hold</span>
                      )}
                      <span className={getTierBadgeClass(candTier)}>
                        {candTier.replace('_', ' ')}
                      </span>
                      <b>{Math.round(o.matchScore)}</b>
                    </button>
                  </div>
                );
              })}
            </div>

            <div className="conv-all-batch">
              <span className="conv-muted" style={{ fontSize: 12 }}>
                {multiSelectedIndices.length
                  ? `${multiSelectedIndices.length} selected`
                  : 'Shift+click nodes or check boxes for batch'}
              </span>
              <div className="dock-actions">
                {(() => {
                  const shortlistedIdxs = ranked
                    .filter((item) => candidateActions[item.candidate.candidate_id]?.action === 'shortlist')
                    .map((item) => item.index);
                  return shortlistedIdxs.length > 0 ? (
                    <button
                      type="button"
                      className="btn pill conv-mini-btn"
                      onClick={() => onOpenInvite(shortlistedIdxs)}
                    >
                      Invite shortlisted ({shortlistedIdxs.length})
                    </button>
                  ) : null;
                })()}
                <button
                  type="button"
                  className="btn pill conv-mini-btn"
                  disabled={!multiSelectedIndices.length}
                  onClick={() => onOpenInvite(multiSelectedIndices)}
                >
                  Invite selected
                </button>
                <button
                  type="button"
                  className="btn pill conv-mini-btn"
                  disabled={!multiSelectedIndices.length}
                  onClick={() => onBatchDecision(multiSelectedIndices, 'shortlist')}
                >
                  Shortlist selected
                </button>
                <button
                  type="button"
                  className="btn pill conv-mini-btn"
                  disabled={!multiSelectedIndices.length}
                  onClick={() => onBatchDecision(multiSelectedIndices, 'reject')}
                >
                  Reject selected
                </button>
                <button
                  type="button"
                  className="btn pill conv-mini-btn"
                  onClick={() =>
                    exportCsv(
                      multiSelectedIndices.length ? multiSelectedIndices : undefined
                    )
                  }
                >
                  Export CSV
                </button>
              </div>
            </div>
          </div>
        )}

        {(poolSummary?.sparse_jd_detected || parseFailures.length > 0) && (
          <div className="conv-dock-warn">
            {poolSummary?.sparse_jd_detected && 'Sparse JD detected · '}
            {parseFailures.length > 0 &&
              `${parseFailures.length} file(s) skipped during parsing`}
          </div>
        )}

        <div className="conv-float-dock">
          <button type="button" className="conv-dock-ghost" onClick={onBack}>
            ← Intake
          </button>
          <button
            type="button"
            className={`conv-dock-ghost ${allOpen ? 'active' : ''}`}
            aria-expanded={allOpen}
            onClick={() => setAllOpen((v) => !v)}
          >
            All candidates ({ranked.length}) {allOpen ? '▴' : '▾'}
          </button>
          <button
            type="button"
            className="conv-dock-teal"
            onClick={onNext}
            disabled={!ranked.length}
          >
            Proceed to Verdict →
          </button>
        </div>
      </div>
    </>
  );
};
