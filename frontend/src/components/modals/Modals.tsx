import React, { useState } from 'react';
import {
  AuthUser,
  CandidateRecord,
  InterviewAnalysisResponse,
  InviteResult,
  StoredInterviewSummary,
} from '../../types/hiring';
import {
  createInterviewInvite,
  loginOrSignup,
  saveInterviewDecision,
} from '../../services/api';

/* -------------------- RECRUITER AUTH MODAL -------------------- */
interface AuthModalProps {
  open: boolean;
  onAuthenticated: (token: string, user: AuthUser) => void;
}

export const AuthModal: React.FC<AuthModalProps> = ({ open, onAuthenticated }) => {
  const [mode, setMode] = useState<'login' | 'signup'>('login');
  const [name, setName] = useState('');
  const [company, setCompany] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!open) return null;

  const submit = async () => {
    setError(null);
    setLoading(true);
    try {
      const res = await loginOrSignup(mode, {
        email: email.trim(),
        password,
        ...(mode === 'signup' ? { name: name.trim(), company: company.trim() } : {}),
      });
      onAuthenticated(res.token, res.user);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="modal-bg">
      <div className="modal-panel">
        <div>
          <div className="brand" style={{ fontSize: 26 }}>
            Talent-Lens
          </div>
          <p className="soft" style={{ marginTop: 4 }}>
            Sign in to your recruiter workspace to screen resumes and review interviews.
          </p>
        </div>

        <div className="tabs">
          <button
            type="button"
            className={mode === 'login' ? 'on' : ''}
            onClick={() => setMode('login')}
          >
            Sign In
          </button>
          <button
            type="button"
            className={mode === 'signup' ? 'on' : ''}
            onClick={() => setMode('signup')}
          >
            Create Account
          </button>
        </div>

        {mode === 'signup' && (
          <>
            <input
              type="text"
              placeholder="Full name"
              value={name}
              onChange={(e) => setName(e.target.value)}
            />
            <input
              type="text"
              placeholder="Company (optional)"
              value={company}
              onChange={(e) => setCompany(e.target.value)}
            />
          </>
        )}

        <input
          type="email"
          placeholder="Work email"
          value={email}
          onChange={(e) => setEmail(e.target.value)}
        />
        <input
          type="password"
          placeholder="Password (min 6 characters)"
          value={password}
          onChange={(e) => setPassword(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && submit()}
        />

        {error && <div className="err-box">{error}</div>}

        <button type="button" className="btn main" disabled={loading} onClick={submit}>
          {loading ? 'Signing in…' : mode === 'signup' ? 'Create Account →' : 'Sign In →'}
        </button>
      </div>
    </div>
  );
};

/* -------------------- EXECUTIVE DOSSIER MODAL -------------------- */
interface DossierModalProps {
  open: boolean;
  candidate: CandidateRecord;
  finalScore: number;
  verdict: InterviewAnalysisResponse | null;
  threshold: number;
  onClose: () => void;
}

export const DossierModal: React.FC<DossierModalProps> = ({
  open,
  candidate,
  finalScore,
  verdict,
  threshold,
  onClose,
}) => {
  if (!open) return null;
  const mf = verdict?.multifactor_verdict;
  const cv = verdict?.cv_analysis;

  return (
    <div className="modal-bg" onClick={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal-panel">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
          <div>
            <span className="dim" style={{ textTransform: 'uppercase', letterSpacing: '0.12em' }}>
              Executive Dossier
            </span>
            <h2 style={{ marginTop: 4 }}>{candidate.name}</h2>
          </div>
          <button
            type="button"
            className="btn no-print"
            style={{ padding: '7px 14px' }}
            onClick={onClose}
          >
            ✕
          </button>
        </div>

        <div className="tools-well">
          <div className="row">
            <span>Final Hiring Score</span>
            <b style={{ color: 'var(--acc)' }}>{finalScore} / 100</b>
          </div>
          <div className="row">
            <span>Verdict</span>
            <b>{mf?.verdict || (finalScore >= threshold ? 'STRONG HIRE' : 'HOLD')}</b>
          </div>
          <div className="row">
            <span>Proctoring Audit</span>
            <b style={{ color: 'var(--ok)' }}>{cv?.integrity_status || 'VERIFIED'}</b>
          </div>
        </div>

        <p className="soft" style={{ lineHeight: 1.6 }}>
          {mf?.recommendation || candidate.quote}
        </p>

        <div className="dock-actions no-print" style={{ justifyContent: 'flex-end' }}>
          <button type="button" className="btn" onClick={onClose}>
            Close
          </button>
          <button type="button" className="btn main" onClick={() => window.print()}>
            Print / Save PDF
          </button>
        </div>
      </div>
    </div>
  );
};

/* -------------------- INVITE MODAL -------------------- */
interface InviteModalProps {
  open: boolean;
  candidate: CandidateRecord;
  jobText: string;
  matchScore: number;
  onClose: () => void;
}

export const InviteModal: React.FC<InviteModalProps> = ({
  open,
  candidate,
  jobText,
  matchScore,
  onClose,
}) => {
  const [roleTitle, setRoleTitle] = useState('Staff ML Engineer');
  const [email, setEmail] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<InviteResult | null>(null);

  if (!open) return null;

  const send = async () => {
    setError(null);
    setLoading(true);
    try {
      const res = await createInterviewInvite({
        candidate_id: candidate.candidate_id,
        candidate_name: candidate.name,
        candidate_email: email.trim() || undefined,
        role_title: roleTitle.trim() || 'Target Role',
        jd_text: jobText,
        nlp_result: candidate.raw || {
          fit_score: matchScore,
          total_experience: candidate.experienceYears,
        },
      });
      setResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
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
        <p className="soft">Generate an async AI interview link for {candidate.name}.</p>
        <input
          type="text"
          placeholder="Role title"
          value={roleTitle}
          onChange={(e) => setRoleTitle(e.target.value)}
        />
        <input
          type="email"
          placeholder="Candidate email (optional)"
          value={email}
          onChange={(e) => setEmail(e.target.value)}
        />
        {error && <div className="err-box">{error}</div>}
        {result && (
          <div className="tools-well">
            <span className="dim">Shareable Candidate Link:</span>
            <input
              type="text"
              readOnly
              value={result.invite_url || `${window.location.origin}/?interview=${result.token}`}
              onClick={(e) => (e.target as HTMLInputElement).select()}
            />
          </div>
        )}
        <div className="dock-actions" style={{ justifyContent: 'flex-end' }}>
          <button type="button" className="btn main" disabled={loading} onClick={send}>
            {loading ? 'Sending…' : 'Generate & Send Invite →'}
          </button>
        </div>
      </div>
    </div>
  );
};

/* -------------------- INTERVIEW SUBMISSIONS REVIEW MODAL -------------------- */
interface ReviewModalProps {
  open: boolean;
  interviews: StoredInterviewSummary[];
  onClose: () => void;
  onRefresh: () => void;
}

export const ReviewModal: React.FC<ReviewModalProps> = ({
  open,
  interviews,
  onClose,
  onRefresh,
}) => {
  const [savingToken, setSavingToken] = useState<string | null>(null);

  if (!open) return null;

  const markDecision = async (token: string, decision: string) => {
    setSavingToken(token);
    try {
      await saveInterviewDecision(token, decision, '');
      onRefresh();
    } finally {
      setSavingToken(null);
    }
  };

  return (
    <div className="modal-bg" onClick={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal-panel" style={{ maxWidth: 640 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <h2>Interview Submissions</h2>
          <button type="button" className="btn" style={{ padding: '7px 14px' }} onClick={onClose}>
            ✕
          </button>
        </div>
        {interviews.length === 0 ? (
          <p className="soft">No submitted interviews recorded yet.</p>
        ) : (
          <div className="rows">
            {interviews.map((iv) => (
              <div className="tools-well" key={iv.token}>
                <div style={{ display: 'flex', justifyContent: 'space-between', gap: 10 }}>
                  <div>
                    <strong>{iv.candidate_name}</strong>
                    <div className="dim">
                      {iv.role_title} · {iv.status}
                    </div>
                  </div>
                  <div style={{ textAlign: 'right' }}>
                    <b style={{ color: 'var(--acc)' }}>
                      {iv.final_verdict?.final_hiring_score != null
                        ? `${Math.round(iv.final_verdict.final_hiring_score)} / 100`
                        : 'Pending'}
                    </b>
                    <div className="dim">{iv.recruiter_decision || 'unreviewed'}</div>
                  </div>
                </div>
                <div className="dock-actions">
                  {(['shortlist', 'hold', 'reject'] as const).map((dec) => (
                    <button
                      type="button"
                      key={dec}
                      className={`btn pill ${iv.recruiter_decision === dec ? 'on-pill' : ''}`}
                      style={{ padding: '7px 14px', fontSize: 12.5 }}
                      disabled={savingToken === iv.token}
                      onClick={() => markDecision(iv.token, dec)}
                    >
                      {dec.toUpperCase()}
                    </button>
                  ))}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
