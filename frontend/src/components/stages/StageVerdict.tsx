import React, { useEffect, useMemo, useState } from 'react';
import {
  CandidateRecord,
  InterviewAnalysisResponse,
  RankedCandidate,
  StoredInterviewSummary,
} from '../../types/hiring';
import {
  formatCandidateName,
  formatRoleTitle,
  formatShortDate,
  getInterviewScoreRounded,
  getViolationFlags,
  isFlagged,
  normalizeDecisionKey,
} from '../../utils/candidateFormat';

interface StageVerdictProps {
  candidate: CandidateRecord;
  ranked: RankedCandidate[];
  verdict: InterviewAnalysisResponse | null;
  storedInterviews: StoredInterviewSummary[];
  selectedInterviewToken: string | null;
  refreshing: boolean;
  threshold: number;
  onThresholdChange: (value: number) => void;
  onSelectInterview: (token: string | null) => void;
  onRefreshInterviews: () => void;
  onSaveFinalDecision: (
    token: string,
    decision: string,
    notes: string
  ) => Promise<void>;
  onBackToConvergence: () => void;
  onOpenDossier: () => void;
}

type DetailTab = 'questions' | 'transcript' | 'proctoring';

function getStatusLabel(status: string): string {
  const s = (status || 'invited').toLowerCase();
  if (s === 'completed') return 'Completed';
  if (s === 'processing') return 'Evaluating';
  if (s === 'in_progress') return 'In progress';
  return 'Invited';
}

function getVerdictBadgeTone(verdictText: string, aboveThreshold: boolean): 'mint' | 'peach' | 'rose' {
  const u = (verdictText || '').toUpperCase();
  if (u.includes('STRONG') || u.includes('PROCEED') || u.includes('HIRE')) {
    return aboveThreshold ? 'mint' : 'peach';
  }
  if (u.includes('SHORTLIST') || u.includes('GOOD') || u.includes('CONSIDER')) return 'peach';
  if (u.includes('WEAK') || u.includes('REJECT') || u.includes('FLAG') || u.includes('BELOW')) {
    return 'rose';
  }
  return aboveThreshold ? 'mint' : 'rose';
}

export const StageVerdict: React.FC<StageVerdictProps> = ({
  candidate,
  ranked,
  storedInterviews,
  selectedInterviewToken,
  refreshing,
  threshold,
  onThresholdChange,
  onSelectInterview,
  onRefreshInterviews,
  onSaveFinalDecision,
  onBackToConvergence,
  onOpenDossier,
}) => {
  const sortedInterviews = useMemo(() => {
    return [...storedInterviews].sort((a, b) => {
      const sa = getInterviewScoreRounded(a);
      const sb = getInterviewScoreRounded(b);
      if (sa != null && sb != null) return sb - sa;
      if (sa != null) return -1;
      if (sb != null) return 1;
      return (a.candidate_name || '').localeCompare(b.candidate_name || '');
    });
  }, [storedInterviews]);

  const activeInterview =
    sortedInterviews.find((iv) => iv.token === selectedInterviewToken) ||
    sortedInterviews[0] ||
    null;

  const [finalDecision, setFinalDecision] = useState<'proceed' | 'hold' | 'reject'>('proceed');
  const [finalNotes, setFinalNotes] = useState('');
  const [savingDecision, setSavingDecision] = useState(false);
  const [savedNotice, setSavedNotice] = useState<string | null>(null);
  const [copiedToken, setCopiedToken] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<DetailTab>('questions');
  const [expandedQ, setExpandedQ] = useState<number | null>(0);

  useEffect(() => {
    setSavedNotice(null);
    setExpandedQ(0);
    setActiveTab('questions');
    if (activeInterview) {
      const norm = normalizeDecisionKey(activeInterview.recruiter_decision);
      setFinalDecision(norm === 'hold' || norm === 'reject' ? norm : 'proceed');
      setFinalNotes(activeInterview.recruiter_notes || '');
    }
  }, [activeInterview?.token, activeInterview?.recruiter_decision, activeInterview?.recruiter_notes]);

  const copyInviteUrl = async (token: string) => {
    const url = `${window.location.origin}/?interview=${token}`;
    try {
      await navigator.clipboard.writeText(url);
      setCopiedToken(token);
      window.setTimeout(() => setCopiedToken((t) => (t === token ? null : t)), 1800);
    } catch {
      // ignore clipboard restrictions
    }
  };

  // Chart items derived from real interviews, with shared isFlagged() and duplicate-name disambiguator
  const chartItems = useMemo(() => {
    if (sortedInterviews.length > 0) {
      const baseNames = sortedInterviews.map((iv) => formatCandidateName(iv.candidate_name));
      const nameCounts = new Map<string, number>();
      baseNames.forEach((n) => nameCounts.set(n, (nameCounts.get(n) || 0) + 1));
      const seenCounts = new Map<string, number>();

      return sortedInterviews.map((iv, idx) => {
        const cleanName = baseNames[idx];
        const totalWithSameName = nameCounts.get(cleanName) || 1;
        const occ = (seenCounts.get(cleanName) || 0) + 1;
        seenCounts.set(cleanName, occ);

        const sc = getInterviewScoreRounded(iv);
        const flagged = isFlagged(iv);
        const roleClean = formatRoleTitle(iv.role_title);
        const shortDate = formatShortDate(iv.completed_at || iv.created_at);
        const disambig =
          totalWithSameName > 1 ? (shortDate ? ` · ${shortDate}` : ` · #${occ}`) : '';

        const subline = flagged
          ? `Flagged${disambig}`
          : sc == null
            ? `${getStatusLabel(iv.status)}${disambig}`
            : `${roleClean}${disambig}`;

        return {
          key: iv.token,
          token: iv.token as string | null,
          name: cleanName,
          fullName: iv.candidate_name || cleanName,
          subline,
          score: sc,
          flagged,
          isPending: sc == null,
          selectable: true,
        };
      });
    }

    return ranked.map((r) => {
      const cleanName = formatCandidateName(r.candidate.name);
      return {
        key: r.candidate.candidate_id,
        token: null as string | null,
        name: cleanName,
        fullName: r.candidate.name || cleanName,
        subline: 'Screened · not invited',
        score: Math.round(r.matchScore),
        flagged: false,
        isPending: false,
        selectable: false,
      };
    });
  }, [sortedInterviews, ranked]);

  const aboveCount = chartItems.filter((it) => it.score != null && it.score >= threshold).length;
  const belowCount = chartItems.filter((it) => it.score != null && it.score < threshold).length;
  const pendingCount = chartItems.filter((it) => it.isPending).length;

  const fv = activeInterview?.final_verdict;
  const cvm = activeInterview?.cv_metrics;
  const isCompleted = activeInterview?.status === 'completed' && Boolean(fv);

  const finalScore =
    fv?.final_hiring_score != null ? Math.round(fv.final_hiring_score) : null;
  const rawFinalDisplay =
    fv?.final_hiring_score != null ? Number(fv.final_hiring_score.toFixed(1)) : null;
  const ok = finalScore != null ? finalScore >= threshold : false;

  const nlpPct =
    fv?.signal_breakdown?.resume_nlp_score_pct != null
      ? Math.round(fv.signal_breakdown.resume_nlp_score_pct)
      : fv?.pre_interview_nlp_score != null
        ? Math.round(fv.pre_interview_nlp_score)
        : 0;
  const spkPct =
    fv?.signal_breakdown?.spoken_answer_score_pct != null
      ? Math.round(fv.signal_breakdown.spoken_answer_score_pct)
      : 0;
  const visPct =
    fv?.signal_breakdown?.visual_confidence_score_pct != null
      ? Math.round(fv.signal_breakdown.visual_confidence_score_pct)
      : Math.round(cvm?.confidence_score ?? 85);

  const activeFlagged = isFlagged(activeInterview);
  const activeViolationFlags = getViolationFlags(activeInterview);
  const savedKey = normalizeDecisionKey(activeInterview?.recruiter_decision);
  const currentDecKey = savedKey || (finalDecision === 'proceed' ? '' : finalDecision);

  const handleDecisionAction = async (dec: 'shortlist' | 'hold' | 'reject') => {
    if (!activeInterview || savingDecision) return;
    const mapped = dec === 'shortlist' ? 'proceed' : dec;
    setFinalDecision(mapped);
    setSavingDecision(true);
    setSavedNotice(null);
    try {
      await onSaveFinalDecision(activeInterview.token, dec, finalNotes);
      setSavedNotice(`Saved: ${dec.toUpperCase()}`);
    } finally {
      setSavingDecision(false);
    }
  };

  const handleSaveNotesOnly = async () => {
    if (!activeInterview || savingDecision) return;
    setSavingDecision(true);
    setSavedNotice(null);
    try {
      const decToSend =
        savedKey === 'shortlist'
          ? 'shortlist'
          : finalDecision === 'proceed'
            ? 'shortlist'
            : finalDecision;
      await onSaveFinalDecision(activeInterview.token, decToSend, finalNotes);
      setSavedNotice('Notes saved');
    } finally {
      setSavingDecision(false);
    }
  };

  const rawVerdictText = fv?.verdict || (ok ? 'STRONG HIRE' : 'BELOW THRESHOLD');
  const verdictChipText =
    !activeFlagged && rawVerdictText.toUpperCase().includes('FLAGGED')
      ? ok
        ? 'STRONG HIRE'
        : 'CONSIDER'
      : rawVerdictText;
  const verdictTone = activeFlagged
    ? 'rose'
    : getVerdictBadgeTone(verdictChipText, ok);
  const scoreDelta =
    fv?.score_delta != null
      ? Number(fv.score_delta.toFixed(1))
      : rawFinalDisplay != null
        ? Number((rawFinalDisplay - nlpPct).toFixed(1))
        : 0;

  const sliderPct = ((threshold - 50) / (95 - 50)) * 100;
  const gaugeRadius = 56;
  const gaugeCircumference = 2 * Math.PI * gaugeRadius;
  const gaugeOffset =
    finalScore != null
      ? gaugeCircumference * (1 - Math.max(0, Math.min(100, finalScore)) / 100)
      : gaugeCircumference;

  const responses = activeInterview?.responses || [];
  const wpmList = responses
    .map((r) => r.wpm)
    .filter((w): w is number => typeof w === 'number' && w > 0);
  const avgWpm = wpmList.length
    ? Math.round(wpmList.reduce((a, b) => a + b, 0) / wpmList.length)
    : null;

  return (
    <div className="vd-page">
      <div className="vd-layout">
        {/* LEFT COLUMN: Headline + Lollipop Threshold Chart + Glass Control Dock */}
        <section className="vd-left" aria-label="Hiring threshold comparison chart">
          <div className="vd-headline-row">
            <div>
              <h1 className="vd-title">Decide where your bar sits.</h1>
              <p className="vd-sub">
                Move the threshold. Everyone standing above your bar catches the light.
              </p>
            </div>

            <div className="vd-legend" aria-live="polite">
              <span className="vd-legend-item">
                <i className="vd-leg-dot above" aria-hidden="true" />
                <span>{aboveCount} above</span>
              </span>
              <span className="vd-legend-item">
                <i className="vd-leg-dot below" aria-hidden="true" />
                <span>{belowCount} below</span>
              </span>
              <span className="vd-legend-item">
                <i className="vd-leg-dot pending" aria-hidden="true" />
                <span>{pendingCount} pending</span>
              </span>
            </div>
          </div>

          <div className="vd-chart-shell">
            <div className="vd-y-axis" aria-hidden="true">
              <span>100</span>
              <span>75</span>
              <span>50</span>
              <span>25</span>
              <span>0</span>
            </div>

            <div className="vd-chart-scroll">
              <div
                className="vd-plot-area"
                style={{ ['--vd-cols' as string]: Math.max(4, chartItems.length) }}
              >
                <div className="vd-plot-inner">
                  {/* Warm horizon light above threshold */}
                  <div
                    className="vd-threshold-light"
                    style={{ height: `${100 - threshold}%` }}
                    aria-hidden="true"
                  />

                  {/* Grid guide lines */}
                  {[25, 50, 75, 100].map((tick) => (
                    <div
                      key={tick}
                      className="vd-grid-line"
                      style={{ bottom: `${tick}%` }}
                      aria-hidden="true"
                    />
                  ))}

                  {/* Full-width peach threshold bar */}
                  <div
                    className="vd-threshold-line"
                    style={{ bottom: `${threshold}%` }}
                    aria-hidden="true"
                  >
                    <span className="vd-threshold-pill">Bar · {threshold}</span>
                  </div>

                  {/* Candidate Lollipop Columns */}
                  <div className="vd-columns">
                    {chartItems.map((item) => {
                      const isAbove = item.score != null && item.score >= threshold;
                      const isSelected = Boolean(item.token && activeInterview?.token === item.token);
                      const stateClass = item.isPending
                        ? 'pending'
                        : isAbove
                          ? 'above'
                          : 'below';

                      return (
                        <button
                          type="button"
                          key={item.key}
                          className={`vd-col ${stateClass} ${isSelected ? 'selected' : ''}`}
                          disabled={!item.selectable}
                          aria-pressed={isSelected}
                          aria-label={`${item.name}: ${item.isPending
                              ? 'Pending submission'
                              : `score ${item.score}, ${isAbove ? 'above bar' : 'below bar'}`
                            }${item.flagged ? ', flagged' : ''}`}
                          onClick={() => item.token && onSelectInterview(item.token)}
                        >
                          <div className="vd-stem-zone">
                            {item.isPending ? (
                              <div className="vd-orb-anchor" style={{ bottom: '8%' }}>
                                <span className="vd-col-score pending-txt">Pending</span>
                                <span className="vd-orb pending" aria-hidden="true" />
                              </div>
                            ) : (
                              <>
                                <span
                                  className="vd-stem"
                                  style={{ height: `${Math.max(4, item.score || 0)}%` }}
                                  aria-hidden="true"
                                />
                                <div
                                  className="vd-orb-anchor"
                                  style={{ bottom: `${Math.max(4, item.score || 0)}%` }}
                                >
                                  <span className="vd-col-score">{item.score}</span>
                                  <span className="vd-orb" aria-hidden="true" />
                                </div>
                              </>
                            )}
                          </div>

                          <div className="vd-col-labels">
                            <span className="vd-col-name" title={item.fullName}>
                              {item.name}
                            </span>
                            <span
                              className={`vd-col-sub ${item.flagged ? 'flagged' : ''}`}
                              title={item.subline}
                            >
                              {item.subline}
                            </span>
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Bottom Control Dock */}
          <div className="vd-control-dock">
            <div className="vd-slider-block">
              <div className="vd-slider-head">
                <label htmlFor="vd-threshold-range">Hiring threshold</label>
                <span className="vd-threshold-val">{threshold}</span>
              </div>
              <input
                id="vd-threshold-range"
                className="vd-range"
                type="range"
                min={50}
                max={95}
                value={threshold}
                style={{ ['--pct' as string]: `${sliderPct}%` }}
                onChange={(e) => onThresholdChange(Number(e.target.value))}
              />
            </div>

            <div className="vd-dock-btns">
              <button type="button" className="vd-btn-ghost" onClick={onBackToConvergence}>
                ← Convergence
              </button>
              <button type="button" className="vd-btn-peach" onClick={onOpenDossier}>
                Export dossier →
              </button>
            </div>
          </div>
        </section>

        {/* RIGHT COLUMN: Wider Full-Height Selected Candidate Panel */}
        <aside className="vd-panel" aria-label="Selected candidate verdict details">
          {!activeInterview ? (
            <div className="vd-panel-empty">
              <div className="vd-viewing-eyebrow">VIEWING</div>
              <h2 className="vd-panel-name">No interviews invited yet</h2>
              <p className="vd-muted">
                Invite shortlisted candidates from <strong>02 · Convergence</strong> to email their
                personal interview link. Completed results and proctoring signals appear here.
              </p>
              <div className="vd-empty-actions">
                <button type="button" className="vd-btn-ghost" onClick={onBackToConvergence}>
                  ← Return to Convergence
                </button>
                <button
                  type="button"
                  className="vd-btn-icon"
                  disabled={refreshing}
                  aria-label="Refresh interview submissions"
                  onClick={onRefreshInterviews}
                >
                  <span className={refreshing ? 'vd-spin' : ''}>↻</span>
                </button>
              </div>
              {ranked.length > 0 && (
                <p className="vd-muted" style={{ fontSize: 12.5 }}>
                  Showing {ranked.length} screened resume{ranked.length === 1 ? '' : 's'} on the
                  chart (active in Convergence: {formatCandidateName(candidate.name)}).
                </p>
              )}
            </div>
          ) : (
            <>
              {/* 1. Viewing Header */}
              <div className="vd-panel-head">
                <div className="vd-panel-head-text">
                  <div className="vd-viewing-eyebrow">VIEWING</div>
                  <h2 className="vd-panel-name" title={activeInterview.candidate_name}>
                    {formatCandidateName(activeInterview.candidate_name)}
                  </h2>
                  <div className="vd-panel-meta-row">
                    <span className="vd-panel-role">{formatRoleTitle(activeInterview.role_title)}</span>
                    <span className={`vd-status-chip ${(activeInterview.status || 'invited').toLowerCase()}`}>
                      {getStatusLabel(activeInterview.status)}
                    </span>
                  </div>
                </div>
                <button
                  type="button"
                  className="vd-btn-icon"
                  disabled={refreshing}
                  aria-label="Refresh interview submissions"
                  title="Refresh interview submissions"
                  onClick={onRefreshInterviews}
                >
                  <span className={refreshing ? 'vd-spin' : ''}>↻</span>
                </button>
              </div>

              {!isCompleted || finalScore == null ? (
                <div className="vd-pending-body">
                  <div className="vd-pending-badge">
                    {activeInterview.status === 'processing'
                      ? 'AI & CV Evaluation Running'
                      : activeInterview.status === 'in_progress'
                        ? 'Interview In Progress'
                        : 'Awaiting Candidate Submission'}
                  </div>
                  <p className="vd-muted">
                    {activeInterview.status === 'processing'
                      ? 'The candidate has submitted their recording. Speech and CV analysis are running—click Refresh shortly.'
                      : activeInterview.status === 'in_progress'
                        ? 'Candidate has opened their portal and is completing the session.'
                        : 'Personal link is ready for the candidate.'}
                    {activeInterview.deadline_iso
                      ? ` Deadline: ${activeInterview.deadline_iso}.`
                      : ''}
                  </p>
                  <div className="vd-link-copy-row">
                    <input
                      type="text"
                      readOnly
                      value={`${window.location.origin}/?interview=${activeInterview.token}`}
                      onClick={(e) => (e.target as HTMLInputElement).select()}
                    />
                    <button
                      type="button"
                      className="vd-btn-ghost"
                      onClick={() => copyInviteUrl(activeInterview.token)}
                    >
                      {copiedToken === activeInterview.token ? 'Copied!' : 'Copy Link'}
                    </button>
                  </div>
                </div>
              ) : (
                <>
                  {/* 2. Score Gauge & 3 Signal Bars */}
                  <div className="vd-score-block">
                    <div className="vd-gauge-wrap">
                      <svg viewBox="0 0 132 132" className="vd-gauge-svg" aria-hidden="true">
                        <defs>
                          <linearGradient id="vdPeachArc" x1="0%" y1="0%" x2="100%" y2="100%">
                            <stop offset="0%" stopColor="#f6c29a" />
                            <stop offset="100%" stopColor="#d98557" />
                          </linearGradient>
                        </defs>
                        <circle cx="66" cy="66" r={gaugeRadius} className="vd-gauge-track" />
                        <circle
                          cx="66"
                          cy="66"
                          r={gaugeRadius}
                          className="vd-gauge-fill"
                          stroke="url(#vdPeachArc)"
                          strokeDasharray={gaugeCircumference}
                          strokeDashoffset={gaugeOffset}
                        />
                      </svg>
                      <div className="vd-gauge-center">
                        <strong>{finalScore}</strong>
                        <span>/ 100</span>
                      </div>
                    </div>

                    <div className="vd-signals">
                      <div className="vd-sig-row">
                        <div className="vd-sig-head">
                          <span>Resume match</span>
                          <b>{nlpPct}%</b>
                        </div>
                        <div className="vd-sig-bar">
                          <i style={{ width: `${nlpPct}%` }} />
                        </div>
                      </div>

                      <div className="vd-sig-row">
                        <div className="vd-sig-head">
                          <span>Spoken answers</span>
                          <b>{spkPct}%</b>
                        </div>
                        <div className="vd-sig-bar">
                          <i style={{ width: `${spkPct}%` }} />
                        </div>
                      </div>

                      <div className="vd-sig-row">
                        <div className="vd-sig-head">
                          <span>Visual confidence</span>
                          <b>{fv?.is_written_mode ? 'Written' : `${visPct}%`}</b>
                        </div>
                        <div className="vd-sig-bar">
                          <i style={{ width: `${fv?.is_written_mode ? 85 : visPct}%` }} />
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* 3. Verdict Chip + Delta */}
                  <div className="vd-verdict-row">
                    <span className={`vd-verdict-chip ${verdictTone}`}>{verdictChipText}</span>
                    <span className="vd-delta-text">
                      Resume {nlpPct} → Final {rawFinalDisplay} ({scoreDelta >= 0 ? '+' : ''}
                      {scoreDelta})
                    </span>
                  </div>

                  {/* 4. Single Proctoring Line between hairlines (uses shared isFlagged helper) */}
                  <div className={`vd-proctor-line ${activeFlagged ? 'flagged' : 'clean'}`}>
                    <span className="vd-proctor-icon" aria-hidden="true">
                      {activeFlagged ? '!' : '✓'}
                    </span>
                    <div className="vd-proctor-copy">
                      {activeFlagged ? (
                        <>
                          <strong>Flagged</strong>{' '}
                          <span>
                            {activeViolationFlags.length
                              ? activeViolationFlags.join(' · ')
                              : 'Proctoring signals require review.'}
                          </span>
                        </>
                      ) : (
                        <>
                          <strong>Proctoring clean.</strong>{' '}
                          <span>
                            Single face {Math.round(cvm?.face_presence_pct ?? 100)}% · eye contact{' '}
                            {Math.round(cvm?.eye_contact_score ?? 88)}% · posture{' '}
                            {Math.round(cvm?.head_posture_score ?? 90)}%
                          </span>
                        </>
                      )}
                    </div>
                  </div>

                  {/* 5. Tabs (flex: 1 body scrolls internally cleanly with thin dark scrollbar) */}
                  <div className="vd-tabs" role="tablist" aria-label="Candidate evaluation details">
                    <button
                      type="button"
                      role="tab"
                      aria-selected={activeTab === 'questions'}
                      className={activeTab === 'questions' ? 'active' : ''}
                      onClick={() => setActiveTab('questions')}
                    >
                      Questions · {responses.length}
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={activeTab === 'transcript'}
                      className={activeTab === 'transcript' ? 'active' : ''}
                      onClick={() => setActiveTab('transcript')}
                    >
                      Transcript
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={activeTab === 'proctoring'}
                      className={activeTab === 'proctoring' ? 'active' : ''}
                      onClick={() => setActiveTab('proctoring')}
                    >
                      Proctoring
                    </button>
                  </div>

                  <div className="vd-tab-body dark-scroll" role="tabpanel">
                    {activeTab === 'questions' && (
                      <div className="vd-q-list">
                        {responses.length === 0 ? (
                          <p className="vd-muted">No recorded responses on file.</p>
                        ) : (
                          responses.map((r, idx) => {
                            const isOpen = expandedQ === idx;
                            const depth = Math.max(0, Math.min(4, Math.round(r.depth_score ?? 0)));
                            const qPct = Math.round(
                              r.relevance_percentage ?? r.spoken_answer_score ?? 0
                            );
                            return (
                              <div className="vd-q-item" key={r.question_id || idx}>
                                <button
                                  type="button"
                                  className="vd-q-trigger"
                                  aria-expanded={isOpen}
                                  onClick={() => setExpandedQ(isOpen ? null : idx)}
                                >
                                  <span className="vd-q-id">Q{idx + 1}</span>
                                  <span className="vd-q-topic">
                                    {r.target_competency || 'Assessment'}
                                  </span>
                                  <span
                                    className="vd-depth-pips"
                                    aria-label={`Depth ${depth} of 4`}
                                  >
                                    {[1, 2, 3, 4].map((p) => (
                                      <i key={p} className={p <= depth ? 'on' : ''} />
                                    ))}
                                  </span>
                                  <span className="vd-q-pct">{qPct}%</span>
                                </button>

                                {isOpen && (
                                  <div className="vd-q-detail">
                                    {r.question && <div className="vd-q-prompt">{r.question}</div>}
                                    <blockquote className="vd-q-quote">
                                      “{r.transcript || 'No spoken response recorded.'}”
                                    </blockquote>
                                    {r.evaluation_feedback && (
                                      <p className="vd-q-feedback">{r.evaluation_feedback}</p>
                                    )}
                                  </div>
                                )}
                              </div>
                            );
                          })
                        )}
                      </div>
                    )}

                    {activeTab === 'transcript' && (
                      <div className="vd-tr-list">
                        <div className="vd-tr-metrics">
                          <span>Mode: {fv?.is_written_mode ? 'Written' : 'Spoken + Camera'}</span>
                          <span>
                            Speaking pace: {avgWpm != null ? `${avgWpm} WPM` : 'Unavailable'}
                          </span>
                        </div>
                        {responses.length === 0 ? (
                          <p className="vd-muted">No speech-to-text transcripts recorded.</p>
                        ) : (
                          responses.map((r, idx) => (
                            <div className="vd-tr-item" key={r.question_id || idx}>
                              <div className="vd-tr-head">
                                <span>
                                  Q{idx + 1} · {r.target_competency || 'Assessment'}
                                </span>
                                {r.wpm != null && <span>{Math.round(r.wpm)} WPM</span>}
                              </div>
                              <p className="vd-tr-text">
                                {r.transcript || 'No spoken transcript captured.'}
                              </p>
                            </div>
                          ))
                        )}
                      </div>
                    )}

                    {activeTab === 'proctoring' && (
                      <div className="vd-proc-audit">
                        <div className="vd-proc-row">
                          <span>Integrity status</span>
                          <strong>{activeFlagged ? 'FLAGGED' : cvm?.integrity_status || 'VERIFIED'}</strong>
                        </div>
                        <div className="vd-proc-row">
                          <span>Single face presence</span>
                          <strong>
                            {cvm?.face_presence_pct != null
                              ? `${Math.round(cvm.face_presence_pct)}%`
                              : '—'}
                          </strong>
                        </div>
                        <div className="vd-proc-row">
                          <span>Eye contact</span>
                          <strong>
                            {cvm?.eye_contact_score != null
                              ? `${Math.round(cvm.eye_contact_score)}%`
                              : '—'}
                          </strong>
                        </div>
                        <div className="vd-proc-row">
                          <span>Head posture</span>
                          <strong>
                            {cvm?.head_posture_score != null
                              ? `${Math.round(cvm.head_posture_score)}%`
                              : '—'}
                          </strong>
                        </div>
                        <div className="vd-proc-row">
                          <span>Tab switches</span>
                          <strong>{cvm?.tab_switches ?? 0}</strong>
                        </div>
                        <div className="vd-proc-row">
                          <span>Camera drops</span>
                          <strong>{cvm?.camera_drops ?? 0}</strong>
                        </div>
                        {cvm?.proctoring_evidence && cvm.proctoring_evidence.length > 0 ? (
                          <div className="vd-proc-flags">
                            {cvm.proctoring_evidence.map((ev, idx) => (
                              <div key={`${ev.code || 'ev'}-${idx}`} style={{ marginBottom: 4 }}>
                                <strong>{ev.severity === 'high' ? 'Verified violation' : 'Notice'}:</strong>{' '}
                                {ev.verified_reason || ev.code}
                              </div>
                            ))}
                          </div>
                        ) : activeFlagged && activeViolationFlags.length > 0 ? (
                          <div className="vd-proc-flags">
                            Flags: {activeViolationFlags.join(' · ')}
                          </div>
                        ) : (
                          <div className="vd-muted" style={{ fontSize: 12.5 }}>
                            No proctoring anomalies triggered during session.
                          </div>
                        )}
                      </div>
                    )}
                  </div>

                  {/* 6. Pinned Decision Footer */}
                  <div className="vd-decision-footer">
                    <div className="vd-decision-pills">
                      <button
                        type="button"
                        disabled={savingDecision}
                        className={`vd-dec-pill shortlist ${currentDecKey === 'shortlist' ? 'active' : ''
                          }`}
                        onClick={() => handleDecisionAction('shortlist')}
                      >
                        Shortlist
                      </button>
                      <button
                        type="button"
                        disabled={savingDecision}
                        className={`vd-dec-pill hold ${currentDecKey === 'hold' ? 'active' : ''}`}
                        onClick={() => handleDecisionAction('hold')}
                      >
                        Hold
                      </button>
                      <button
                        type="button"
                        disabled={savingDecision}
                        className={`vd-dec-pill reject ${currentDecKey === 'reject' ? 'active' : ''
                          }`}
                        onClick={() => handleDecisionAction('reject')}
                      >
                        Reject
                      </button>
                    </div>

                    <div className="vd-notes-row">
                      <input
                        type="text"
                        aria-label="Recruiter notes"
                        placeholder="Proceed to final round..."
                        value={finalNotes}
                        onChange={(e) => setFinalNotes(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter') void handleSaveNotesOnly();
                        }}
                      />
                      <button
                        type="button"
                        className="vd-notes-save"
                        disabled={savingDecision}
                        onClick={handleSaveNotesOnly}
                      >
                        {savingDecision ? '…' : 'Save'}
                      </button>
                    </div>
                    {savedNotice && <div className="vd-saved-note">{savedNotice}</div>}
                  </div>
                </>
              )}
            </>
          )}
        </aside>
      </div>
    </div>
  );
};
