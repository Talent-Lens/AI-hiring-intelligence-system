import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AuthUser,
  CandidateRecord,
  InterviewAnalysisResponse,
  InviteResult,
  RecruiterDecisionState,
  StoredInterviewSummary,
} from '../../types/hiring';
import {
  confirmPasswordReset,
  createInterviewInvite,
  loginOrSignup,
  requestPasswordReset,
  saveInterviewDecision,
} from '../../services/api';
import {
  formatCandidateName,
  formatRoleTitle,
  formatShortDate,
  getCandidateInitial,
  getInterviewScoreRounded,
  getViolationFlags,
  isFlagged,
  normalizeDecisionKey,
  sanitizeRecommendation,
} from '../../utils/candidateFormat';

/* -------------------- RECRUITER AUTH MODAL -------------------- */
interface AuthModalProps {
  open: boolean;
  onAuthenticated: (token: string, user: AuthUser) => void;
}

export const AuthModal: React.FC<AuthModalProps> = ({ open, onAuthenticated }) => {
  const [mode, setMode] = useState<'login' | 'signup' | 'forgot'>('login');
  const [name, setName] = useState('');
  const [company, setCompany] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [challengeToken, setChallengeToken] = useState<string | null>(null);
  const [resetCode, setResetCode] = useState('');
  const [newPassword, setNewPassword] = useState('');
  const [resetMessage, setResetMessage] = useState<string | null>(null);
  const [devPreviewCode, setDevPreviewCode] = useState<string | null>(null);
  const [legalNotice, setLegalNotice] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!open) return null;

  const switchMode = (next: 'login' | 'signup' | 'forgot') => {
    setMode(next);
    setError(null);
    setChallengeToken(null);
    setResetCode('');
    setNewPassword('');
    setResetMessage(null);
    setDevPreviewCode(null);
  };

  const submit = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    setError(null);
    setLoading(true);
    try {
      if (mode === 'forgot') {
        if (!challengeToken) {
          const r = await requestPasswordReset(email.trim());
          setResetMessage(r.message || 'Check your email for the 6-digit verification code.');
          setChallengeToken(r.challenge_token || null);
          setDevPreviewCode(r.dev_preview_code || null);
          if (!r.challenge_token && r.email_error) {
            setError(r.email_error);
          }
        } else {
          const res = await confirmPasswordReset({
            email: email.trim(),
            code: resetCode.trim(),
            challenge_token: challengeToken,
            new_password: newPassword,
          });
          onAuthenticated(res.token, res.user);
        }
        return;
      }

      const res = await loginOrSignup(mode, {
        email: email.trim(),
        password,
        ...(mode === 'signup' ? { name: name.trim(), company: company.trim() } : {}),
      });
      onAuthenticated(res.token, res.user);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  const hasError = Boolean(error);

  return (
    <div
      className="auth-shell"
      role="dialog"
      aria-modal="true"
      aria-label={mode === 'login' ? 'Sign in to HireVision' : 'Create a HireVision account'}
    >
      {/* Left Indigo Constellation Panel */}
      <div className="auth-left">
        <svg
          className="auth-rings-svg"
          viewBox="0 0 800 900"
          preserveAspectRatio="xMinYMax slice"
          aria-hidden="true"
        >
          {[140, 210, 285, 365, 450, 540, 635, 735, 840].map((r) => (
            <circle
              key={r}
              cx="110"
              cy="690"
              r={r}
              fill="none"
              stroke="rgba(255,255,255,0.08)"
              strokeWidth="1"
            />
          ))}
          {/* Ambient sand constellation dots */}
          <circle cx="290" cy="450" r="14" fill="rgba(224,207,166,0.12)" />
          <circle cx="290" cy="450" r="4" fill="#e0cfa6" />
          <circle cx="465" cy="505" r="12" fill="rgba(224,207,166,0.1)" />
          <circle cx="465" cy="505" r="3.5" fill="#e0cfa6" opacity="0.85" />
          <circle cx="110" cy="630" r="11" fill="rgba(224,207,166,0.12)" />
          <circle cx="110" cy="630" r="3.5" fill="#e0cfa6" opacity="0.8" />
          <circle cx="400" cy="660" r="24" fill="rgba(224,207,166,0.16)" />
          <circle cx="400" cy="660" r="6" fill="#f1e2c0" />
          <circle cx="360" cy="760" r="10" fill="rgba(224,207,166,0.1)" />
          <circle cx="360" cy="760" r="3" fill="#e0cfa6" opacity="0.7" />
        </svg>

        <div className="auth-left-inner">
          <div className="auth-wordmark">HireVision</div>

          <div className="auth-left-copy">
            <div className="auth-left-rule" aria-hidden="true" />
            <h1 className="auth-tagline">
              Every candidate, <em>seen clearly.</em>
            </h1>
            <p className="auth-left-sub">
              Screen resumes, run proctored interviews and review objective hiring dossiers in one
              workspace.
            </p>
          </div>
        </div>
      </div>

      {/* Right Dark Recruiter Workspace Panel */}
      <div className="auth-right">
        <div className="auth-top-bar">
          <span className="auth-switch-prompt">
            {mode === 'login'
              ? 'New to HireVision?'
              : mode === 'forgot'
                ? 'Remembered your password?'
                : 'Already have an account?'}
          </span>
          <button
            type="button"
            className="auth-switch-pill"
            onClick={() => switchMode(mode === 'login' ? 'signup' : 'login')}
          >
            {mode === 'login' ? 'Create account' : 'Sign in'}
          </button>
        </div>

        <form className="auth-form" onSubmit={submit} noValidate>
          <div className="auth-eyebrow">Recruiter workspace</div>
          <h2 className="auth-title">
            {mode === 'login'
              ? 'Welcome back'
              : mode === 'forgot'
                ? 'Reset password'
                : 'Create account'}
          </h2>
          <p className="auth-subtitle">
            {mode === 'login'
              ? 'Sign in to screen resumes and review interviews.'
              : mode === 'forgot'
                ? 'Verify your work email with a 6-digit code and choose a new password.'
                : 'Set up your recruiter workspace to screen resumes and review interviews.'}
          </p>

          <div className="auth-fields">
            {mode === 'signup' && (
              <>
                <div className={`auth-field ${hasError ? 'has-error' : ''}`}>
                  <label htmlFor="auth-name">Full name</label>
                  <input
                    id="auth-name"
                    type="text"
                    autoComplete="name"
                    placeholder="Jane Doe"
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                  />
                </div>
                <div className={`auth-field ${hasError ? 'has-error' : ''}`}>
                  <label htmlFor="auth-company">Company (optional)</label>
                  <input
                    id="auth-company"
                    type="text"
                    autoComplete="organization"
                    placeholder="Acme Corp"
                    value={company}
                    onChange={(e) => setCompany(e.target.value)}
                  />
                </div>
              </>
            )}

            <div className={`auth-field ${hasError ? 'has-error' : ''}`}>
              <label htmlFor="auth-email">Work email</label>
              <input
                id="auth-email"
                type="email"
                autoComplete="email"
                placeholder="name@company.com"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
              />
            </div>

            {mode === 'forgot' ? (
              challengeToken && (
                <>
                  <div className={`auth-field ${hasError ? 'has-error' : ''}`}>
                    <label htmlFor="auth-reset-code">6-digit verification code</label>
                    <input
                      id="auth-reset-code"
                      type="text"
                      inputMode="numeric"
                      autoComplete="one-time-code"
                      placeholder="123456"
                      value={resetCode}
                      onChange={(e) => setResetCode(e.target.value)}
                    />
                  </div>
                  <div className={`auth-field ${hasError ? 'has-error' : ''}`}>
                    <label htmlFor="auth-new-password">New password</label>
                    <div className="auth-pw-wrap">
                      <input
                        id="auth-new-password"
                        type={showPassword ? 'text' : 'password'}
                        autoComplete="new-password"
                        placeholder="Min 6 characters"
                        value={newPassword}
                        onChange={(e) => setNewPassword(e.target.value)}
                      />
                      <button
                        type="button"
                        className="auth-show-btn"
                        aria-label={showPassword ? 'Hide password' : 'Show password'}
                        aria-pressed={showPassword}
                        onClick={() => setShowPassword((v) => !v)}
                      >
                        {showPassword ? 'Hide' : 'Show'}
                      </button>
                    </div>
                  </div>
                </>
              )
            ) : (
              <div className={`auth-field ${hasError ? 'has-error' : ''}`}>
                <div className="auth-field-row">
                  <label htmlFor="auth-password">Password</label>
                  {mode === 'login' && (
                    <button
                      type="button"
                      className="auth-forgot-btn"
                      onClick={() => switchMode('forgot')}
                    >
                      Forgot password?
                    </button>
                  )}
                </div>
                <div className="auth-pw-wrap">
                  <input
                    id="auth-password"
                    type={showPassword ? 'text' : 'password'}
                    autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
                    placeholder={mode === 'signup' ? 'Min 6 characters' : '••••••••'}
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                  />
                  <button
                    type="button"
                    className="auth-show-btn"
                    aria-label={showPassword ? 'Hide password' : 'Show password'}
                    aria-pressed={showPassword}
                    onClick={() => setShowPassword((v) => !v)}
                  >
                    {showPassword ? 'Hide' : 'Show'}
                  </button>
                </div>
              </div>
            )}
          </div>

          {resetMessage && (
            <p className="auth-forgot-note" role="status">
              {resetMessage}
              {devPreviewCode && (
                <>
                  {' '}
                  <strong>Code: {devPreviewCode}</strong>
                </>
              )}
            </p>
          )}

          {error && (
            <div className="auth-error" role="alert">
              {error}
            </div>
          )}

          <button type="submit" className="auth-submit-btn" disabled={loading}>
            {loading
              ? mode === 'signup'
                ? 'Creating account…'
                : mode === 'forgot'
                  ? challengeToken
                    ? 'Updating password…'
                    : 'Sending code…'
                  : 'Signing in…'
              : mode === 'signup'
                ? 'Create account →'
                : mode === 'forgot'
                  ? challengeToken
                    ? 'Reset password & sign in →'
                    : 'Send reset code →'
                  : 'Sign in →'}
          </button>

          <p className="auth-legal">
            By signing in you agree to the HireVision terms and privacy policy.
          </p>
        </form>

        <div className="auth-footer">
          <span>© HireVision</span>
          <div className="auth-footer-links">
            <button
              type="button"
              onClick={() =>
                setLegalNotice((prev) =>
                  prev?.startsWith('Terms')
                    ? null
                    : 'Terms: HireVision recruiter workspaces are intended for authorized hiring teams.'
                )
              }
            >
              Terms
            </button>
            <button
              type="button"
              onClick={() =>
                setLegalNotice((prev) =>
                  prev?.startsWith('Privacy')
                    ? null
                    : 'Privacy: Candidate resumes and interview recordings are processed strictly for role evaluation.'
                )
              }
            >
              Privacy
            </button>
          </div>
        </div>
        {legalNotice && (
          <div className="auth-legal-toast" role="status">
            {legalNotice}
          </div>
        )}
      </div>
    </div>
  );
};

/* -------------------- CANDIDATE DOSSIER (FULL-WIDTH READING PAGE) -------------------- */
interface DossierModalProps {
  open: boolean;
  candidate: CandidateRecord;
  finalScore: number;
  verdict: InterviewAnalysisResponse | null;
  threshold: number;
  activeInterview?: StoredInterviewSummary | null;
  convergenceAction?: RecruiterDecisionState | null;
  onSaveFinalDecision?: (token: string, decision: string, notes: string) => Promise<void>;
  onStartOver?: () => void;
  onClose: () => void;
}

export const DossierModal: React.FC<DossierModalProps> = ({
  open,
  candidate,
  finalScore,
  verdict,
  threshold,
  activeInterview,
  convergenceAction,
  onSaveFinalDecision,
  onStartOver,
  onClose,
}) => {
  const [notes, setNotes] = useState('');
  const [selectedDec, setSelectedDec] = useState<'shortlist' | 'hold' | 'reject'>('shortlist');
  const [saving, setSaving] = useState(false);
  const [savedMsg, setSavedMsg] = useState<string | null>(null);
  const [copiedSummary, setCopiedSummary] = useState(false);
  const [recExpanded, setRecExpanded] = useState(false);

  useEffect(() => {
    if (!open) return;
    setSavedMsg(null);
    setRecExpanded(false);
    const norm = normalizeDecisionKey(activeInterview?.recruiter_decision);
    setSelectedDec(norm || 'shortlist');
    setNotes(activeInterview?.recruiter_notes || '');

    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, activeInterview?.token, activeInterview?.recruiter_decision, activeInterview?.recruiter_notes, onClose]);

  if (!open) return null;

  const mf = verdict?.multifactor_verdict || activeInterview?.final_verdict;
  const cv = verdict?.cv_analysis || activeInterview?.cv_metrics;
  const responses = activeInterview?.responses || [];
  const displayName = formatCandidateName(activeInterview?.candidate_name || candidate.name);
  const roleLabel = formatRoleTitle(activeInterview?.role_title);

  const nlpPct =
    mf?.signal_breakdown?.resume_nlp_score_pct != null
      ? Math.round(mf.signal_breakdown.resume_nlp_score_pct)
      : Math.round(candidate.scores[0] || 0);
  const spkPct =
    mf?.signal_breakdown?.spoken_answer_score_pct != null
      ? Math.round(mf.signal_breakdown.spoken_answer_score_pct)
      : Math.round(candidate.interviewScore || 0);
  const visPct =
    mf?.signal_breakdown?.visual_confidence_score_pct != null
      ? Math.round(mf.signal_breakdown.visual_confidence_score_pct)
      : Math.round(cv?.confidence_score ?? candidate.visualScore ?? 85);

  const rawFinal =
    mf?.final_hiring_score != null ? Number(mf.final_hiring_score.toFixed(1)) : finalScore;
  const deltaVal =
    activeInterview?.final_verdict?.score_delta != null
      ? Number(activeInterview.final_verdict.score_delta.toFixed(1))
      : Number((rawFinal - nlpPct).toFixed(1));

  const flagged = activeInterview
    ? isFlagged(activeInterview)
    : isFlagged({ cv_metrics: cv, final_verdict: mf });
  const violationFlags = activeInterview
    ? getViolationFlags(activeInterview)
    : getViolationFlags({ cv_metrics: cv, final_verdict: mf });

  const rawVerdictLabel = mf?.verdict || (finalScore >= threshold ? 'STRONG HIRE' : 'HOLD');
  const verdictLabel =
    !flagged && rawVerdictLabel.toUpperCase().includes('FLAGGED')
      ? finalScore >= threshold
        ? 'STRONG HIRE'
        : 'CONSIDER'
      : rawVerdictLabel;

  const recommendationText = sanitizeRecommendation(
    mf?.recommendation || candidate.quote || 'Review signals below.',
    flagged
  );
  const isLongRec = recommendationText.length > 110;

  const wpmList = responses.map((r) => r.wpm).filter((w): w is number => typeof w === 'number' && w > 0);
  const avgWpm = wpmList.length ? Math.round(wpmList.reduce((a, b) => a + b, 0) / wpmList.length) : null;

  const radius = 64;
  const circ = 2 * Math.PI * radius;
  const dashOffset = circ * (1 - Math.max(0, Math.min(100, finalScore)) / 100);

  const handleSave = async () => {
    if (!activeInterview || !onSaveFinalDecision) return;
    setSaving(true);
    setSavedMsg(null);
    try {
      await onSaveFinalDecision(activeInterview.token, selectedDec, notes);
      setSavedMsg(`Decision saved: ${selectedDec.toUpperCase()}`);
    } finally {
      setSaving(false);
    }
  };

  const preInterviewNote =
    activeInterview?.nlp_snapshot?.convergence_notes ||
    convergenceAction?.notes ||
    '';

  const copySummary = async () => {
    const lines = [
      `HireVision Candidate Dossier: ${displayName} (${roleLabel})`,
      `Verdict: ${verdictLabel} | Final Score: ${rawFinal}/100 (Resume ${nlpPct} -> Final ${rawFinal}, ${deltaVal >= 0 ? '+' : ''}${deltaVal})`,
      `Signals: Resume ${nlpPct}% (45%) · Spoken ${spkPct}% (35%) · Visual ${visPct}% (20%)`,
      `Recommendation: ${mf?.recommendation || candidate.quote || '—'}`,
      `Recruiter Decision: ${selectedDec.toUpperCase()}`,
      ...(notes.trim() ? [`Recruiter Notes: ${notes.trim()}`] : []),
      ...(preInterviewNote && preInterviewNote.trim() !== notes.trim()
        ? [`Pre-Interview Screening Notes: ${preInterviewNote.trim()}`]
        : []),
    ];
    try {
      await navigator.clipboard.writeText(lines.join('\n'));
      setCopiedSummary(true);
      window.setTimeout(() => setCopiedSummary(false), 1800);
    } catch {
      // ignore
    }
  };

  return (
    <div className="ds-overlay" role="dialog" aria-modal="true" aria-label={`Candidate dossier for ${displayName}`}>
      <div className="ds-shell">
        <div className="ds-topbar no-print">
          <div className="ds-topbar-left">
            <button type="button" className="vd-btn-ghost" onClick={onClose}>
              ← Back to verdict
            </button>
            <div className="brand">HireVision</div>
          </div>
          <div className="ds-topbar-right">
            <button type="button" className="vd-btn-ghost" onClick={copySummary}>
              {copiedSummary ? 'Copied!' : 'Copy summary'}
            </button>
            {onStartOver && (
              <button type="button" className="vd-btn-ghost" onClick={onStartOver}>
                Start over
              </button>
            )}
            <button type="button" className="vd-btn-peach" onClick={() => window.print()}>
              Download PDF report
            </button>
          </div>
        </div>

        <section className="ds-hero">
          <div className="ds-hero-left">
            <div className="ds-eyebrow">
              CANDIDATE DOSSIER · {roleLabel.toUpperCase()}
            </div>
            <h1 className="ds-name">{displayName}</h1>
            <div className="ds-verdict-line">
              <span className={`vd-verdict-chip ${flagged ? 'rose' : finalScore >= threshold ? 'mint' : 'peach'}`}>
                {verdictLabel}
              </span>
              <div className="ds-rec-wrap">
                <span className={`ds-rec-text ${!recExpanded ? 'clamped' : ''}`}>
                  Recommendation: {recommendationText}
                </span>
                {isLongRec && (
                  <button
                    type="button"
                    className="ds-rec-toggle no-print"
                    onClick={() => setRecExpanded((v) => !v)}
                  >
                    {recExpanded ? 'Show less' : 'Show more'}
                  </button>
                )}
              </div>
            </div>
          </div>

          <div className="ds-hero-right">
            <div className="ds-gauge-wrap">
              <svg viewBox="0 0 150 150" className="ds-gauge-svg" aria-hidden="true">
                <defs>
                  <linearGradient id="dsPeachArc" x1="0%" y1="0%" x2="100%" y2="100%">
                    <stop offset="0%" stopColor="#f6c29a" />
                    <stop offset="100%" stopColor="#d98557" />
                  </linearGradient>
                </defs>
                <circle cx="75" cy="75" r={radius} className="ds-gauge-track" />
                <circle
                  cx="75"
                  cy="75"
                  r={radius}
                  className="ds-gauge-fill"
                  stroke="url(#dsPeachArc)"
                  strokeDasharray={circ}
                  strokeDashoffset={dashOffset}
                />
              </svg>
              <div className="ds-gauge-center">
                <strong>{finalScore}</strong>
                <span>/ 100</span>
              </div>
            </div>

            <div className="ds-delta-stack">
              <div>Resume match {nlpPct}</div>
              <div>Final score {rawFinal}</div>
              <div className={deltaVal >= 0 ? 'pos' : 'neg'}>
                {deltaVal >= 0 ? `+${deltaVal}` : deltaVal} after interview
              </div>
            </div>
          </div>
        </section>

        <div className="ds-columns">
          <aside className="ds-left-panel">
            <div className="ds-section">
              <div className="ds-sec-label">SCORE SIGNALS</div>
              <div className="vd-signals">
                <div className="vd-sig-row">
                  <div className="vd-sig-head">
                    <span>Resume match · 45%</span>
                    <b>{nlpPct}%</b>
                  </div>
                  <div className="vd-sig-bar">
                    <i style={{ width: `${nlpPct}%` }} />
                  </div>
                </div>
                <div className="vd-sig-row">
                  <div className="vd-sig-head">
                    <span>Spoken answer relevance · 35%</span>
                    <b>{spkPct}%</b>
                  </div>
                  <div className="vd-sig-bar">
                    <i style={{ width: `${spkPct}%` }} />
                  </div>
                </div>
                <div className="vd-sig-row">
                  <div className="vd-sig-head">
                    <span>Visual confidence · 20%</span>
                    <b>{mf?.is_written_mode ? 'Written' : `${visPct}%`}</b>
                  </div>
                  <div className="vd-sig-bar">
                    <i style={{ width: `${mf?.is_written_mode ? 85 : visPct}%` }} />
                  </div>
                </div>
              </div>

              <div className="ds-cv-chips">
                <span className="ds-cv-chip">
                  Eye contact {Math.round(cv?.eye_contact_score ?? 88)}%
                </span>
                <span className="ds-cv-chip">
                  Head posture {Math.round(cv?.head_posture_score ?? 90)}%
                </span>
              </div>
            </div>

            <div className="ds-section">
              <div className="ds-sec-label">PROCTORING</div>
              <div className={`vd-proctor-line clean-flat ${flagged ? 'flagged' : 'clean'}`}>
                <span className="vd-proctor-icon" aria-hidden="true">
                  {flagged ? '!' : '✓'}
                </span>
                <div className="vd-proctor-copy">
                  {flagged ? (
                    <>
                      <strong>Flagged.</strong>{' '}
                      <span>
                        {violationFlags.length
                          ? violationFlags.join(' · ')
                          : 'Integrity flags triggered.'}
                      </span>
                    </>
                  ) : (
                    <>
                      <strong>Integrity verified.</strong>{' '}
                      <span>
                        Clean session: no multi-face, phone or tab-switch violations. Single face
                        present {Math.round((cv as { face_presence_pct?: number })?.face_presence_pct ?? 100)}%.
                      </span>
                    </>
                  )}
                </div>
              </div>

              <div className="ds-proctor-meta">
                <span>
                  Tab switches <strong>{cv?.tab_switches ?? 0}</strong>
                </span>
                <span>
                  Drops <strong>{(cv as { camera_drops?: number })?.camera_drops ?? 0}</strong>
                </span>
                <span>
                  Speech <strong>{avgWpm != null ? `${avgWpm} WPM` : '—'}</strong>
                </span>
              </div>
            </div>

            {(notes.trim() || preInterviewNote.trim() || activeInterview?.recruiter_decision) && (
              <div className="ds-section ds-notes-print">
                <div className="ds-sec-label">RECRUITER ASSESSMENT & NOTES</div>
                <div className="ds-notes-print-body">
                  <div>
                    <strong>Decision:</strong>{' '}
                    {(activeInterview?.recruiter_decision || selectedDec || 'Pending').toUpperCase()}
                  </div>
                  {notes.trim() && (
                    <div style={{ marginTop: 6 }}>
                      <strong>Verdict Notes:</strong> {notes.trim()}
                    </div>
                  )}
                  {preInterviewNote.trim() && preInterviewNote.trim() !== notes.trim() && (
                    <div style={{ marginTop: 6 }}>
                      <strong>Pre-Interview Notes:</strong> {preInterviewNote.trim()}
                    </div>
                  )}
                </div>
              </div>
            )}

            <div className="ds-section no-print">
              <div className="ds-sec-label">YOUR DECISION</div>
              <div className="vd-decision-pills">
                <button
                  type="button"
                  className={`vd-dec-pill shortlist ${selectedDec === 'shortlist' ? 'active' : ''}`}
                  onClick={() => setSelectedDec('shortlist')}
                >
                  Shortlist
                </button>
                <button
                  type="button"
                  className={`vd-dec-pill hold ${selectedDec === 'hold' ? 'active' : ''}`}
                  onClick={() => setSelectedDec('hold')}
                >
                  Hold
                </button>
                <button
                  type="button"
                  className={`vd-dec-pill reject ${selectedDec === 'reject' ? 'active' : ''}`}
                  onClick={() => setSelectedDec('reject')}
                >
                  Reject
                </button>
              </div>
              <label className="ds-notes-lbl">
                <span>Recruiter notes</span>
                <textarea
                  rows={2}
                  placeholder="Proceed to final round..."
                  value={notes}
                  onChange={(e) => setNotes(e.target.value)}
                />
              </label>
              {activeInterview && onSaveFinalDecision && (
                <button
                  type="button"
                  className="vd-btn-peach"
                  style={{ width: '100%' }}
                  disabled={saving}
                  onClick={handleSave}
                >
                  {saving ? 'Saving…' : 'Save final decision'}
                </button>
              )}
              {savedMsg && <div className="vd-saved-note">{savedMsg}</div>}
            </div>
          </aside>

          <main className="ds-right-col">
            <div className="ds-sec-label">QUESTION BY QUESTION</div>

            {responses.length === 0 ? (
              <p className="vd-muted" style={{ marginTop: 12 }}>
                No multi-question interview transcript recorded yet.
              </p>
            ) : (
              <div className="ds-qa-articles">
                {responses.map((r, idx) => {
                  const depth = Math.max(0, Math.min(4, Math.round(r.depth_score ?? 0)));
                  const qPct = Math.round(r.relevance_percentage ?? r.spoken_answer_score ?? 0);
                  return (
                    <article className="ds-qa-article" key={r.question_id || idx}>
                      <div className="ds-qa-head">
                        <div className="ds-qa-topic-row">
                          <span className="ds-qa-q">Q{idx + 1}</span>
                          <span className="ds-qa-topic">
                            {r.target_competency || 'Assessment'}
                          </span>
                        </div>
                        <div className="ds-qa-score-row">
                          <span className="vd-depth-pips" aria-label={`Depth ${depth} of 4`}>
                            {[1, 2, 3, 4].map((p) => (
                              <i key={p} className={p <= depth ? 'on' : ''} />
                            ))}
                          </span>
                          <span className="ds-qa-pct">{qPct}%</span>
                        </div>
                      </div>

                      <h3 className="ds-qa-prompt">{r.question}</h3>

                      <blockquote className="ds-qa-quote">
                        {r.transcript || 'No spoken response recorded.'}
                      </blockquote>

                      {r.evaluation_feedback && (
                        <p className="ds-qa-feedback">
                          <strong>Feedback · </strong>
                          {r.evaluation_feedback}
                        </p>
                      )}
                    </article>
                  );
                })}
              </div>
            )}

            {responses.some((r) => r.transcript) && (
              <div className="ds-stt-box">
                <div className="ds-sec-label">WHISPER STT VERBATIM TRANSCRIPT</div>
                {responses.map((r, idx) => (
                  <p key={r.question_id || idx} className="ds-stt-line">
                    <strong>Q{idx + 1}:</strong> {r.transcript || '—'}
                    {r.wpm != null ? ` (${Math.round(r.wpm)} WPM)` : ''}
                  </p>
                ))}
              </div>
            )}
          </main>
        </div>
      </div>
    </div>
  );
};

/* -------------------- INVITE MODAL -------------------- */
interface InviteModalProps {
  open: boolean;
  candidates: CandidateRecord[];
  blindMode?: boolean;
  jobText: string;
  matchScore: number;
  candidateActions?: Record<string, RecruiterDecisionState>;
  onClose: () => void;
  onInviteCreated?: () => void;
  onGoToVerdict?: () => void;
}

function inferRoleTitle(jobText: string): string {
  const firstLine = (jobText || '')
    .split(/\r?\n/)
    .map((l) => l.replace(/^(?:job\s*title|role|position)\s*[:\-]\s*/i, '').trim())
    .find(Boolean);
  if (firstLine && firstLine.split(/\s+/).length <= 8 && firstLine.length <= 64) {
    return firstLine.replace(/[.:]+$/, '');
  }
  return 'Target Role';
}

export const InviteModal: React.FC<InviteModalProps> = ({
  open,
  candidates,
  blindMode = false,
  jobText,
  matchScore,
  candidateActions,
  onClose,
  onInviteCreated,
  onGoToVerdict,
}) => {
  const [roleTitle, setRoleTitle] = useState('Target Role');
  const [email, setEmail] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copiedToken, setCopiedToken] = useState<string | null>(null);
  const [results, setResults] = useState<{ label: string; email?: string; invite: InviteResult }[]>([]);
  const initKeyRef = useRef<string | null>(null);
  const candidateKey = candidates.map((c) => c.candidate_id).join('|');

  useEffect(() => {
    if (!open) {
      initKeyRef.current = null;
      return;
    }
    const nextKey = `${candidateKey}::${jobText}`;
    if (initKeyRef.current === nextKey) return;
    initKeyRef.current = nextKey;

    setError(null);
    setResults([]);
    setCopiedToken(null);
    setRoleTitle(inferRoleTitle(jobText));
    const rawEmail = candidates.length === 1 ? candidates[0].candidateEmail || '' : '';
    setEmail(rawEmail.split('|')[0].trim());
  }, [open, jobText, candidateKey, candidates]);

  if (!open || !candidates.length) return null;

  const isBatch = candidates.length > 1;
  const primary = candidates[0];
  const displayTarget = isBatch
    ? `${candidates.length} selected candidates`
    : blindMode
      ? `Candidate (${primary.candidate_id})`
      : primary.name;

  const send = async () => {
    setError(null);
    const trimmedInput = email.trim();
    if (!isBatch && trimmedInput && !/^[^\s@|]+@[^\s@|]+\.[^\s@|]+$/.test(trimmedInput)) {
      setError('Please enter a valid candidate email address (e.g. candidate@gmail.com).');
      return;
    }
    setLoading(true);
    try {
      const created: { label: string; email?: string; invite: InviteResult }[] = [];
      for (let i = 0; i < candidates.length; i++) {
        const cand = candidates[i];
        const act = candidateActions?.[cand.candidate_id];
        const rawFallback = (cand.candidateEmail || '').split('|')[0].trim();
        const candEmail = !isBatch && trimmedInput ? trimmedInput : rawFallback || undefined;
        const res = await createInterviewInvite({
          candidate_id: cand.candidate_id,
          candidate_name: cand.name,
          candidate_email: candEmail,
          role_title: roleTitle.trim() || 'Target Role',
          jd_text: jobText,
          nlp_result: cand.raw || {
            fit_score: matchScore,
            total_experience: cand.experienceYears,
          },
          recruiter_notes: act?.notes || undefined,
          convergence_action: act?.action || undefined,
          base_url: window.location.origin,
        });
        created.push({
          label: blindMode ? `Candidate #${cand.rank || i + 1}` : cand.name,
          email: candEmail,
          invite: res,
        });
      }
      setResults(created);
      onInviteCreated?.();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  };

  const copyLink = async (token: string, url: string) => {
    try {
      await navigator.clipboard.writeText(url);
      setCopiedToken(token);
      window.setTimeout(() => setCopiedToken((t) => (t === token ? null : t)), 1800);
    } catch {
      // fallback handled by readonly input select
    }
  };

  return (
    <div className="modal-bg" onClick={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal-panel">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <h2>Send Async AI Interview</h2>
          <button type="button" className="btn" style={{ padding: '7px 14px' }} onClick={onClose}>
            ✕
          </button>
        </div>
        <p className="soft">
          Generate a proctored AI interview link and send the invitation email to{' '}
          <strong style={{ color: 'var(--moon)' }}>{displayTarget}</strong>.
        </p>
        <label>
          <span>Role title</span>
          <input
            type="text"
            placeholder="Role title"
            value={roleTitle}
            onChange={(e) => setRoleTitle(e.target.value)}
          />
        </label>
        {!isBatch && (
          <label>
            <span>Candidate email</span>
            <input
              type="email"
              placeholder="candidate@example.com"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
            />
          </label>
        )}
        {error && <div className="err-box">{error}</div>}
        {results.length > 0 && (
          <div className="tools-well" role="status" aria-live="polite">
            {results.every((r) => r.invite.email_sent) ? (
              <div className="badge" style={{ width: '100%', justifyContent: 'center', fontWeight: 600 }}>
                ✓ Email sent
                {results.length === 1 && results[0].email ? ` to ${results[0].email}` : ''}
              </div>
            ) : (
              <div className="warn-box">
                <div>
                  Invitation link created, but automated email delivery failed or was skipped. Copy the link below to share manually.
                </div>
                {results.find((r) => r.invite.email_error)?.invite.email_error && (
                  <div style={{ marginTop: 6, fontSize: 12, opacity: 0.9 }}>
                    Reason: <code>{results.find((r) => r.invite.email_error)?.invite.email_error}</code>
                  </div>
                )}
              </div>
            )}
            <span className="dim">
              Invitation{results.length > 1 ? 's' : ''} created (deadline{' '}
              {results[0].invite.deadline_iso}):
            </span>
            {results.map(({ label, email: sentTo, invite }) => {
              const url =
                invite.invite_url || `${window.location.origin}/?interview=${invite.token}`;
              return (
                <div
                  key={invite.token}
                  style={{
                    display: 'grid',
                    gap: 6,
                    paddingTop: results.length > 1 ? 8 : 0,
                    borderTop:
                      results.length > 1 ? '1px solid rgba(236, 230, 218, .08)' : 'none',
                  }}
                >
                  <div
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      gap: 8,
                      fontSize: 12.5,
                    }}
                  >
                    <strong>{label}</strong>
                    {invite.email_sent ? (
                      <span style={{ color: 'var(--ok)', fontWeight: 600 }}>
                        ✓ Email sent{sentTo ? ` · ${sentTo}` : ''} ({invite.email_provider || 'smtp'})
                      </span>
                    ) : (
                      <span style={{ color: 'var(--warn)' }}>
                        Link ready · {invite.email_error || 'No email sent'}
                      </span>
                    )}
                  </div>
                  <div style={{ display: 'flex', gap: 8 }}>
                    <input
                      type="text"
                      readOnly
                      value={url}
                      onClick={(e) => (e.target as HTMLInputElement).select()}
                    />
                    <button
                      type="button"
                      className="btn pill"
                      style={{ padding: '8px 14px', fontSize: 12.5 }}
                      onClick={() => copyLink(invite.token, url)}
                    >
                      {copiedToken === invite.token ? 'Copied!' : 'Copy'}
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
        <div className="dock-actions" style={{ justifyContent: 'flex-end' }}>
          {results.length > 0 && onGoToVerdict && (
            <button
              type="button"
              className="btn pill"
              onClick={() => {
                onClose();
                onGoToVerdict();
              }}
            >
              View Status in Verdict →
            </button>
          )}
          {results.length > 0 && results.every((r) => r.invite.email_sent) ? (
            <button type="button" className="btn main" onClick={onClose}>
              Done
            </button>
          ) : (
            <button type="button" className="btn main" disabled={loading} onClick={send}>
              {loading
                ? 'Sending…'
                : results.length > 0
                  ? 'Retry Send Email →'
                  : isBatch
                    ? `Generate & Email ${candidates.length} Invites →`
                    : 'Generate & Send Email Invite →'}
            </button>
          )}
        </div>
      </div>
    </div>
  );
};

/* -------------------- INTERVIEW SUBMISSIONS REVIEW DRAWER -------------------- */
interface ReviewModalProps {
  open: boolean;
  interviews: StoredInterviewSummary[];
  threshold?: number;
  onSelectInterview?: (token: string) => void;
  onSaveFinalDecision?: (token: string, decision: string, notes: string) => Promise<void>;
  onClose: () => void;
  onRefresh: () => void;
}

type ReviewFilter = 'all' | 'unreviewed' | 'shortlist' | 'reject';

export const ReviewModal: React.FC<ReviewModalProps> = ({
  open,
  interviews,
  threshold = 70,
  onSelectInterview,
  onSaveFinalDecision,
  onClose,
  onRefresh,
}) => {
  const [savingToken, setSavingToken] = useState<string | null>(null);
  const [filter, setFilter] = useState<ReviewFilter>('all');

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  const counts = useMemo(() => {
    let aboveBar = 0;
    let pending = 0;
    let decided = 0;
    let unreviewed = 0;
    let shortlisted = 0;
    let rejected = 0;

    interviews.forEach((iv) => {
      const sc = getInterviewScoreRounded(iv);
      if (sc != null && sc >= threshold) aboveBar += 1;
      if (sc == null) pending += 1;
      const dec = normalizeDecisionKey(iv.recruiter_decision);
      if (dec) {
        decided += 1;
        if (dec === 'shortlist') shortlisted += 1;
        if (dec === 'reject') rejected += 1;
      } else {
        unreviewed += 1;
      }
    });

    return {
      total: interviews.length,
      aboveBar,
      pending,
      decided,
      unreviewed,
      shortlisted,
      rejected,
    };
  }, [interviews, threshold]);

  const filtered = useMemo(() => {
    const sorted = [...interviews].sort((a, b) => {
      const sa = getInterviewScoreRounded(a);
      const sb = getInterviewScoreRounded(b);
      if (sa != null && sb != null) return sb - sa;
      if (sa != null) return -1;
      if (sb != null) return 1;
      return (a.candidate_name || '').localeCompare(b.candidate_name || '');
    });
    if (filter === 'all') return sorted;
    return sorted.filter((iv) => {
      const dec = normalizeDecisionKey(iv.recruiter_decision);
      if (filter === 'unreviewed') return !dec;
      return dec === filter;
    });
  }, [interviews, filter]);

  if (!open) return null;

  const markDecision = async (token: string, decision: 'shortlist' | 'hold' | 'reject') => {
    setSavingToken(token);
    try {
      const iv = interviews.find((x) => x.token === token);
      if (onSaveFinalDecision) {
        await onSaveFinalDecision(token, decision, iv?.recruiter_notes || '');
      } else {
        await saveInterviewDecision(token, decision, iv?.recruiter_notes || '');
        onRefresh();
      }
    } finally {
      setSavingToken(null);
    }
  };

  return (
    <div
      className="rv-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Interview submissions review drawer"
      onClick={(e) => e.target === e.currentTarget && onClose()}
    >
      <div className="rv-left-summary">
        <div className="rv-eyebrow">REVIEWS</div>
        <h2 className="rv-left-title">Every interview, one decision at a time.</h2>

        <div className="rv-stats-row">
          <div className="rv-stat">
            <strong>{counts.total}</strong>
            <span>submissions</span>
          </div>
          <div className="rv-stat">
            <strong className="peach">{counts.aboveBar}</strong>
            <span>above your bar ({threshold})</span>
          </div>
          <div className="rv-stat">
            <strong>{counts.pending}</strong>
            <span>still pending</span>
          </div>
          <div className="rv-stat">
            <strong>{counts.decided}</strong>
            <span>decided so far</span>
          </div>
        </div>
      </div>

      <aside className="rv-drawer">
        <div className="rv-drawer-head">
          <h2>Interview submissions</h2>
          <button
            type="button"
            className="vd-btn-icon"
            aria-label="Close reviews drawer"
            onClick={onClose}
          >
            ✕
          </button>
        </div>

        <div className="rv-filter-chips" role="tablist" aria-label="Filter interview submissions">
          {(
            [
              ['all', `All ${counts.total}`],
              ['unreviewed', `Unreviewed ${counts.unreviewed}`],
              ['shortlist', `Shortlisted ${counts.shortlisted}`],
              ['reject', `Rejected ${counts.rejected}`],
            ] as const
          ).map(([key, label]) => (
            <button
              type="button"
              role="tab"
              aria-selected={filter === key}
              key={key}
              className={`rv-filter-chip ${filter === key ? 'active' : ''}`}
              onClick={() => setFilter(key)}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="rv-list dark-scroll">
          {filtered.length === 0 ? (
            <p className="vd-muted" style={{ padding: '20px 0' }}>
              No matching interview submissions.
            </p>
          ) : (
            (() => {
              const nameCounts = new Map<string, number>();
              filtered.forEach((row) => {
                const n = formatCandidateName(row.candidate_name);
                nameCounts.set(n, (nameCounts.get(n) || 0) + 1);
              });
              const seenCounts = new Map<string, number>();

              return filtered.map((iv) => {
                const sc = getInterviewScoreRounded(iv);
                const aboveBar = sc != null && sc >= threshold;
                const flagged = isFlagged(iv);
                const dec = normalizeDecisionKey(iv.recruiter_decision);
                const nameClean = formatCandidateName(iv.candidate_name);
                const totalDup = nameCounts.get(nameClean) || 1;
                const occ = (seenCounts.get(nameClean) || 0) + 1;
                seenCounts.set(nameClean, occ);

                const shortDate = formatShortDate(iv.completed_at || iv.created_at);
                const disambig =
                  totalDup > 1 ? (shortDate ? ` · ${shortDate}` : ` · #${occ}`) : '';
                const roleClean = formatRoleTitle(iv.role_title);
                const statusTxt =
                  (iv.status || 'invited').toLowerCase() === 'completed'
                    ? 'Completed'
                    : (iv.status || 'invited').toLowerCase() === 'processing'
                      ? 'Evaluating'
                      : (iv.status || 'invited').toLowerCase() === 'in_progress'
                        ? 'In progress'
                        : 'Invited';
                const isDemo = (iv.token || '').startsWith('demo_') || (iv.job_id || '').includes('demo');

                return (
                  <div className="rv-row" key={iv.token}>
                    <button
                      type="button"
                      className="rv-row-main"
                      onClick={() => onSelectInterview?.(iv.token)}
                    >
                      <span className={`rv-avatar ${aboveBar ? 'peach' : ''}`} aria-hidden="true">
                        {getCandidateInitial(iv.candidate_name)}
                      </span>
                      <div className="rv-row-info">
                        <div className="rv-row-name-line">
                          <strong title={iv.candidate_name}>{nameClean}</strong>
                          {flagged && <span className="rv-tag rose">Flagged</span>}
                          {isDemo && !flagged && <span className="rv-tag">Demo</span>}
                        </div>
                        <div className="rv-row-sub" title={`${roleClean} · ${statusTxt}${disambig}`}>
                          {roleClean} · {statusTxt}
                          {disambig}
                        </div>
                      </div>
                    </button>

                    <div className="rv-row-score-col">
                      <strong className={aboveBar ? 'peach' : sc == null ? 'pending' : ''}>
                        {sc != null ? sc : 'Pending'}
                      </strong>
                      <span>{dec || 'unreviewed'}</span>
                    </div>

                    <div className="rv-row-actions">
                      <button
                        type="button"
                        disabled={savingToken === iv.token}
                        className={`rv-act-btn shortlist ${dec === 'shortlist' ? 'active' : ''}`}
                        onClick={() => markDecision(iv.token, 'shortlist')}
                      >
                        Shortlist
                      </button>
                      <div className="rv-act-subrow">
                        <button
                          type="button"
                          disabled={savingToken === iv.token}
                          className={`rv-act-btn hold ${dec === 'hold' ? 'active' : ''}`}
                          onClick={() => markDecision(iv.token, 'hold')}
                        >
                          Hold
                        </button>
                        <button
                          type="button"
                          disabled={savingToken === iv.token}
                          className={`rv-act-btn reject ${dec === 'reject' ? 'active' : ''}`}
                          onClick={() => markDecision(iv.token, 'reject')}
                        >
                          Reject
                        </button>
                      </div>
                    </div>
                  </div>
                );
              });
            })()
          )}
        </div>
      </aside>
    </div>
  );
};

/* -------------------- HOW IT WORKS MODAL -------------------- */
export { HowItWorksModal } from './HowItWorksModal';
