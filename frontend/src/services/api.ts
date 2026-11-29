import {
  AuthUser,
  CandidateInsights,
  CandidateRecord,
  InterviewAnalysisResponse,
  InviteResult,
  ParseFailure,
  PoolSummary,
  PortalInterviewData,
  ScreeningResponse,
  StoredInterviewSummary,
} from '../types/hiring';

const COORDS: readonly [number, number][] = [
  [0.5, 0.5],
  [0.27, 0.36],
  [0.75, 0.4],
  [0.34, 0.74],
  [0.68, 0.8],
  [0.46, 0.26],
];

function getAuthHeaders(): Record<string, string> {
  const token = typeof localStorage !== 'undefined' ? localStorage.getItem('hv_auth_token') : null;
  return token ? { Authorization: `Bearer ${token}` } : {};
}

async function readJsonSafe<T>(res: Response): Promise<T> {
  const text = await res.text();
  try {
    return JSON.parse(text) as T;
  } catch {
    throw new Error(`Invalid JSON (${res.status}): ${text.slice(0, 140)}`);
  }
}

export function normalizeCandidates(rawList: Record<string, unknown>[]): CandidateRecord[] {
  return rawList.map((c, idx) => {
    const rawFinal = c.final_score !== undefined ? Number(c.final_score) : undefined;
    const rawFit =
      c.fit_score !== undefined
        ? Number(c.fit_score)
        : rawFinal !== undefined
          ? rawFinal <= 1
            ? rawFinal * 100
            : rawFinal
          : 0;
    const fit = Math.round(rawFit * 100) / 100;
    const finalScore = rawFinal !== undefined ? rawFinal : Math.round((fit / 100) * 10000) / 10000;

    const rawSem = c.semantic_score !== undefined ? Number(c.semantic_score) : fit;
    const sem = Math.round(rawSem <= 1 ? rawSem * 100 : rawSem);

    const ruleApplicable = c.rule_score_applicable !== false;
    const rawRule =
      ruleApplicable && c.rule_score !== undefined ? Number(c.rule_score) : fit;
    const rule = Math.round(rawRule <= 1 ? rawRule * 100 : rawRule);

    const exp = c.total_experience != null ? Number(c.total_experience) : 0;
    const decision = (c.decision as Record<string, unknown> | undefined) || {};
    const scoreComponents = (decision.score_components as Record<string, unknown> | undefined) || {};
    const expScore =
      scoreComponents.level_fit != null
        ? Math.round(Number(scoreComponents.level_fit) * 100)
        : Math.min(98, Math.round(50 + exp * 6));
    const [x, z] = COORDS[idx % COORDS.length];

    const demoSkills = (c.demonstrated_skills as Record<string, string> | undefined) || {};
    const partialMap = (c.partial_skills as Record<string, string> | undefined) || {};
    const mentionedMap = (c.mentioned_only_skills as Record<string, string> | undefined) || {};
    const skillEvidenceMap = (c.skill_evidence as Record<string, string> | undefined) || {};

    const evalComps =
      (decision.competency_evaluations as Record<string, unknown>[] | undefined) || [];

    const derivedProven: Record<string, string> = { ...demoSkills };
    const derivedPartial: Record<string, string> = { ...partialMap };
    const derivedMentioned: Record<string, string> = { ...mentionedMap };
    const derivedMissing: string[] = [];

    if (evalComps.length > 0) {
      evalComps.forEach((ec) => {
        const compName = String(ec.name || '').trim();
        if (!compName) return;
        const cls = String(ec.classification || ec.scored_level || '').toUpperCase();
        const quote = String(ec.evidence_quote || ec.reasoning || '');
        if (cls === 'DIRECT_PROVEN' || cls === 'STRONG' || cls === 'DIRECT_EVIDENCE') {
          if (!derivedProven[compName]) derivedProven[compName] = quote;
        } else if (cls === 'PARTIAL') {
          if (!derivedPartial[compName]) derivedPartial[compName] = quote;
        } else if (cls === 'MENTIONED_ONLY') {
          if (!derivedMentioned[compName]) derivedMentioned[compName] = quote;
        } else if (cls === 'NOT_EVIDENCED') {
          derivedMissing.push(compName);
        }
      });
    }

    const matchedReq = (c.matched_required as string[] | undefined) || [];
    const matchedAll = (c.matched_skills as string[] | undefined) || [];
    const provenSkills = Object.keys(derivedProven).length
      ? Object.keys(derivedProven)
      : matchedReq.length
        ? matchedReq
        : matchedAll;

    const partialSkills = Object.keys(derivedPartial);
    const mentionedOnlySkills = Object.keys(derivedMentioned);

    const evidencedLower = new Set(
      [...provenSkills, ...partialSkills, ...mentionedOnlySkills].map((s) => s.toLowerCase().trim())
    );

    const rawMissing =
      (c.missing_required as string[] | undefined) ||
      (c.missing_skills as string[] | undefined) ||
      derivedMissing;
    const missingSkills = rawMissing.filter(
      (sk) => !evidencedLower.has(String(sk || '').toLowerCase().trim())
    );

    const mergedEvidence: Record<string, string> = {
      ...skillEvidenceMap,
      ...derivedMentioned,
      ...derivedPartial,
      ...derivedProven,
    };

    const rawInsights = c.candidate_insights as CandidateInsights | undefined;
    const legacyInsights = (c.insights as string[] | undefined) || [];
    const decisionStrengths = (decision.strengths as Record<string, unknown>[] | undefined) || [];
    const firstStrengthText =
      rawInsights?.strengths?.[0] ||
      (decisionStrengths[0]
        ? String(decisionStrengths[0].summary || decisionStrengths[0].quote || '')
        : '') ||
      legacyInsights[0] ||
      '';

    const quote =
      String(decision.verdict || decision.summary || '') ||
      firstStrengthText ||
      `Matched ${provenSkills.length} verified skills (${Math.round(fit)}% fit).`;

    return {
      candidate_id: String(c.candidate_id || `cand_${idx + 1}`),
      name: String(c.candidate_name || c.filename || `Candidate ${idx + 1}`),
      scores: [sem, rule, expScore],
      interviewScore: 84,
      visualScore: 85,
      x,
      z,
      experienceYears: exp,
      provenSkills,
      partialSkills,
      mentionedOnlySkills,
      missingSkills,
      skillEvidence: mergedEvidence,
      semanticEvidence: (c.semantic_evidence as Record<string, unknown>[] | undefined) || [],
      candidateInsights: rawInsights,
      quote,
      tier: String(c.nlp_tier || c.tier || decision.recommendation || ''),
      confidenceLabel: c.nlp_confidence_label
        ? String(c.nlp_confidence_label)
        : decision.confidence_label
          ? String(decision.confidence_label)
          : undefined,
      scoreSource: c.score_source ? String(c.score_source) : undefined,
      matchCategory: c.match_category ? String(c.match_category) : undefined,
      fitScore: fit,
      finalScore,
      rank: c.rank != null ? Number(c.rank) : idx + 1,
      candidateEmail: c.candidate_email ? String(c.candidate_email) : null,
      filename: c.filename ? String(c.filename) : undefined,
      raw: c,
    };
  });
}

export async function loginOrSignup(
  mode: 'login' | 'signup',
  payload: { email: string; password: string; name?: string; company?: string }
): Promise<{ token: string; user: AuthUser }> {
  const endpoint = mode === 'signup' ? '/auth/signup' : '/auth/login';
  const res = await fetch(endpoint, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const data = await readJsonSafe<{ token?: string; user?: AuthUser; error?: string }>(res);
  if (!res.ok || !data.token || !data.user) {
    throw new Error(data.error || `Authentication failed (${res.status})`);
  }
  return { token: data.token, user: data.user };
}

export async function fetchCurrentUser(token: string): Promise<AuthUser | null> {
  const res = await fetch('/auth/me', {
    headers: { Authorization: `Bearer ${token}` },
  });
  if (!res.ok) return null;
  const data = await readJsonSafe<{ user?: AuthUser }>(res);
  return data.user || null;
}

export async function requestPasswordReset(email: string): Promise<{
  status: string;
  challenge_token?: string | null;
  email_sent?: boolean;
  message?: string;
  dev_preview_code?: string;
  email_error?: string;
}> {
  const res = await fetch('/auth/forgot-password', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email: email.trim().toLowerCase() }),
  });
  const data = await readJsonSafe<{
    status?: string;
    challenge_token?: string | null;
    email_sent?: boolean;
    message?: string;
    dev_preview_code?: string;
    email_error?: string;
    error?: string;
  }>(res);
  if (!res.ok || data.error) {
    throw new Error(data.error || `Failed to initiate password reset (${res.status})`);
  }
  return {
    status: data.status || 'ok',
    challenge_token: data.challenge_token,
    email_sent: data.email_sent,
    message: data.message,
    dev_preview_code: data.dev_preview_code,
    email_error: data.email_error,
  };
}

export async function confirmPasswordReset(payload: {
  email: string;
  code: string;
  challenge_token: string;
  new_password: string;
}): Promise<{ token: string; user: AuthUser }> {
  const res = await fetch('/auth/reset-password', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const data = await readJsonSafe<{ token?: string; user?: AuthUser; error?: string }>(res);
  if (!res.ok || !data.token || !data.user) {
    throw new Error(data.error || `Password reset failed (${res.status})`);
  }
  return { token: data.token, user: data.user };
}

export async function scoreResumes(
  files: File[],
  jobText: string
): Promise<ScreeningResponse> {
  const fd = new FormData();
  files.forEach((f) => fd.append('resumes', f));
  fd.append('job_text', jobText.trim());

  const res = await fetch('/resume-scoring/', {
    method: 'POST',
    headers: getAuthHeaders(),
    body: fd,
  });
  const data = await readJsonSafe<{
    results?: Record<string, unknown>[];
    ranked_candidates?: Record<string, unknown>[];
    nlp_analysis?: Record<string, unknown>;
    question?: string;
    pool?: PoolSummary;
    parse_failures?: ParseFailure[];
    message?: string;
    error?: string;
  }>(res);

  if (!res.ok || data.error) {
    throw new Error(data.error || `Server error ${res.status}`);
  }

  const parseFailures = data.parse_failures || data.pool?.parse_failures || [];
  const raw =
    (data.results && data.results.length ? data.results : null) ||
    (data.ranked_candidates && data.ranked_candidates.length ? data.ranked_candidates : null) ||
    (data.nlp_analysis ? [data.nlp_analysis] : []);

  if (!raw.length) {
    const failureDetail = parseFailures.length
      ? ` (${parseFailures.map((pf) => `${pf.filename}: ${pf.reason}`).join('; ')})`
      : '';
    throw new Error((data.message || 'No valid resumes could be parsed.') + failureDetail);
  }

  return {
    candidates: normalizeCandidates(raw),
    question: data.question,
    pool: data.pool || null,
    parseFailures,
  };
}

export async function analyzeInterviewResponse(params: {
  resumeScoreNormalized: number;
  questionText: string;
  isWritten: boolean;
  spokenText?: string;
  audioBlob?: Blob | null;
}): Promise<InterviewAnalysisResponse> {
  const fd = new FormData();
  fd.append('duration', params.isWritten ? '2' : '15');
  fd.append('resume_score', String(Math.max(0, Math.min(1, params.resumeScoreNormalized))));
  fd.append('question_text', params.questionText);
  fd.append('is_written', params.isWritten ? 'true' : 'false');
  fd.append('interview_mode', params.isWritten ? 'written' : 'spoken');
  if (params.spokenText) fd.append('spoken_text', params.spokenText);
  if (!params.isWritten && params.audioBlob) {
    fd.append('audio', params.audioBlob, 'candidate_audio.webm');
  }

  const res = await fetch('/analyze-video-interview/', { method: 'POST', body: fd });
  const data = await readJsonSafe<InterviewAnalysisResponse & { error?: string }>(res);
  if (!res.ok || data.error) {
    throw new Error(data.error || `Interview evaluation failed (${res.status})`);
  }
  return data;
}

export async function createInterviewInvite(payload: {
  candidate_id: string;
  candidate_name: string;
  candidate_email?: string;
  role_title: string;
  jd_text: string;
  nlp_result?: Record<string, unknown>;
  recruiter_notes?: string;
  convergence_action?: string;
  base_url?: string;
}): Promise<InviteResult> {
  const res = await fetch('/interviews/invite', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
    body: JSON.stringify({
      ...payload,
      base_url: payload.base_url || window.location.origin,
    }),
  });
  const data = await readJsonSafe<InviteResult & { error?: string }>(res);
  if (!res.ok || data.error) {
    throw new Error(data.error || `Failed to create invite (${res.status})`);
  }
  return data;
}

export async function fetchPortalInterview(token: string): Promise<PortalInterviewData> {
  const res = await fetch(`/interviews/${encodeURIComponent(token)}`);
  const data = await readJsonSafe<PortalInterviewData & { error?: string }>(res);
  if (!res.ok || data.error) {
    throw new Error(data.error || `Invitation unavailable (${res.status})`);
  }
  return data;
}

export async function submitPortalInterview(
  token: string,
  params: {
    transcripts: string[];
    isWritten: boolean;
    proctoringEvents: Record<string, unknown>;
    recordings: (Blob | null)[];
  }
): Promise<{ status: string; final_verdict?: Record<string, unknown> }> {
  const fd = new FormData();
  fd.append('transcripts_json', JSON.stringify(params.transcripts));
  fd.append('is_written', params.isWritten ? 'true' : 'false');
  fd.append('proctoring_events_json', JSON.stringify(params.proctoringEvents));
  params.recordings.forEach((blob, idx) => {
    if (blob) fd.append('videos', blob, `q_${idx + 1}.webm`);
  });

  const res = await fetch(`/interviews/${encodeURIComponent(token)}/submit`, {
    method: 'POST',
    body: fd,
  });
  const data = await readJsonSafe<{ status: string; final_verdict?: Record<string, unknown>; error?: string }>(res);
  if (!res.ok || data.error) {
    throw new Error(data.error || `Portal submission failed (${res.status})`);
  }
  return data;
}

export async function fetchAllInterviews(): Promise<StoredInterviewSummary[]> {
  const res = await fetch('/interviews/all', { headers: getAuthHeaders() });
  const data = await readJsonSafe<{ interviews?: StoredInterviewSummary[] }>(res);
  return data.interviews || [];
}

export async function saveInterviewDecision(
  token: string,
  decision: string,
  notes: string
): Promise<void> {
  const res = await fetch(`/interviews/${encodeURIComponent(token)}/decision`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
    body: JSON.stringify({ decision, notes }),
  });
  if (!res.ok) throw new Error(`Failed to save decision (${res.status})`);
}
