const SUFFIX_STOP_RE = /^(?:hackerrank|resume|cv|final|updated|latest|draft|sde|intern|engineer|developer|v\d+|\d+)$/i;
const BENIGN_PROCTOR_FLAG_RE = /^(?:clean\s*session(?:\b.*)?|written\s+response\s+mode|no\s+(?:flags|violations|issues|anomalies)(?:\b.*)?|none|ok|verified)$/i;
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

/**
 * Formats a candidate name for display, converting raw resume filenames
 * (e.g. "Pranjal_Dalal_HackerRank_SDE_Intern_Resume_Final.pdf") into a clean readable name.
 */
export function formatCandidateName(raw?: string): string {
  const val = (raw || '').trim();
  if (!val) return 'Candidate';

  const looksLikeFile = /\.(pdf|docx?|txt|rtf)$/i.test(val) || (!val.includes(' ') && val.includes('_'));
  if (!looksLikeFile) return val;

  const noExt = val.replace(/\.(pdf|docx?|txt|rtf)$/i, '').replace(/[_-]+/g, ' ').trim();
  const tokens = noExt.split(/\s+/).filter(Boolean);
  if (!tokens.length) return 'Candidate';

  const cleaned: string[] = [];
  for (let i = 0; i < tokens.length; i++) {
    if (i >= 1 && SUFFIX_STOP_RE.test(tokens[i])) break;
    cleaned.push(tokens[i]);
  }
  return (cleaned.length ? cleaned : tokens.slice(0, 2)).join(' ');
}

/**
 * Strips leading markdown headings ("# ") and "Job Description:" / "Role:" prefixes
 * from role titles shown in charts, drawers, panels, and dossiers.
 */
export function formatRoleTitle(raw?: string): string {
  const cleaned = (raw || '')
    .replace(/^#+\s*/g, '')
    .replace(/^(?:job\s*description|role\s*title|role|position)\s*[:\-–]\s*/i, '')
    .trim();
  return cleaned || 'Target Role';
}

export function formatShortDate(iso?: string): string {
  if (!iso) return '';
  const m = iso.trim().match(/^(\d{4})-(\d{2})-(\d{2})/);
  if (!m) return '';
  const monthIdx = Math.max(0, Math.min(11, Number(m[2]) - 1));
  return `${Number(m[3])} ${MONTHS[monthIdx]}`;
}

export function getCandidateInitial(raw?: string): string {
  const clean = formatCandidateName(raw);
  return clean.charAt(0).toUpperCase() || 'C';
}

export function normalizeDecisionKey(dec?: string | null): 'shortlist' | 'hold' | 'reject' | '' {
  const d = (dec || '').toLowerCase().trim();
  if (d === 'shortlist' || d === 'proceed') return 'shortlist';
  if (d === 'hold') return 'hold';
  if (d === 'reject') return 'reject';
  return '';
}

export function getInterviewScoreRounded(iv: {
  status?: string;
  final_verdict?: { final_hiring_score?: number };
}): number | null {
  if (iv.final_verdict?.final_hiring_score == null) return null;
  return Math.round(iv.final_verdict.final_hiring_score);
}

export type FlagCheckCandidate = {
  flagged?: boolean;
  cv_metrics?: {
    integrity_status?: string;
    proctoring_flags?: string[];
    multi_face_detected?: boolean;
    phone_detected?: boolean;
    tab_switches?: number;
    camera_drops?: number;
  } | null;
  final_verdict?: {
    integrity_status?: string;
    integrity_flagged?: boolean;
    proctoring_flags?: string[];
  } | null;
};

/**
 * Returns only real proctoring violation strings (filtering out benign messages
 * like "Clean session" or "Written response mode").
 */
export function getViolationFlags(cand?: FlagCheckCandidate | null): string[] {
  if (!cand) return [];
  const raw = cand.cv_metrics?.proctoring_flags || cand.final_verdict?.proctoring_flags || [];
  return raw
    .map((f) => String(f || '').trim())
    .filter((f) => f.length > 0 && !BENIGN_PROCTOR_FLAG_RE.test(f));
}

/**
 * Single shared proctoring flag check across Verdict chart, right panel,
 * Reviews drawer, and Candidate Dossier.
 */
export function isFlagged(cand?: FlagCheckCandidate | null): boolean {
  if (!cand) return false;
  if (cand.flagged === true || cand.final_verdict?.integrity_flagged === true) return true;
  if (cand.cv_metrics?.multi_face_detected === true || cand.cv_metrics?.phone_detected === true) return true;

  const status = String(
    cand.cv_metrics?.integrity_status || cand.final_verdict?.integrity_status || ''
  ).toUpperCase();
  if (status === 'FLAGGED') return true;

  const camDrops = Number(cand.cv_metrics?.camera_drops || 0);
  const tabSw = Number(cand.cv_metrics?.tab_switches || 0);
  if (camDrops > 0 || tabSw >= 2) return true;

  return getViolationFlags(cand).length > 0;
}

export const isInterviewFlagged = isFlagged;

/**
 * Ensures stale "INTEGRITY ALERT (...)" prefixes are only shown when the candidate is genuinely flagged.
 */
export function sanitizeRecommendation(rec?: string, flagged?: boolean): string {
  const txt = (rec || '').trim();
  if (!txt) return '';
  if (flagged) return txt;
  return txt.replace(/^INTEGRITY\s+ALERT\s*(?:\([^)]*\))?\s*[.:–-]?\s*/i, '').trim() || txt;
}
