import {
  AuthUser,
  CandidateRecord,
  InterviewAnalysisResponse,
  InviteResult,
  PortalInterviewData,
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
    const rawFit =
      c.fit_score !== undefined
        ? Number(c.fit_score)
        : Math.round(Number(c.final_score || 0.7) * 100);
    const fit = rawFit <= 1 && c.fit_score === undefined ? rawFit * 100 : rawFit;

    const rawSem = c.semantic_score !== undefined ? Number(c.semantic_score) : fit;
    const sem = Math.round(rawSem <= 1 ? rawSem * 100 : rawSem);

    const rawRule = c.rule_score !== undefined ? Number(c.rule_score) : fit;
    const rule = Math.round(rawRule <= 1 ? rawRule * 100 : rawRule);

    const exp = Number(c.total_experience || 4);
    const expScore = Math.min(98, Math.round(50 + exp * 6));
    const [x, z] = COORDS[idx % COORDS.length];

    const demoSkills = (c.demonstrated_skills as Record<string, unknown> | undefined) || {};
    const matchedReq = (c.matched_required as string[] | undefined) || [];
    const matchedAll = (c.matched_skills as string[] | undefined) || [];
    const provenSkills = Object.keys(demoSkills).length
      ? Object.keys(demoSkills)
      : matchedReq.length
        ? matchedReq
        : matchedAll;

    const missingSkills =
      (c.missing_required as string[] | undefined) ||
      (c.missing_skills as string[] | undefined) ||
      [];

    const decision = (c.decision as Record<string, unknown> | undefined) || {};
    const insights = (c.insights as string[] | undefined) || [];
    const quote =
      String(decision.summary || '') ||
      insights[0] ||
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
      missingSkills,
      quote,
      tier: String(c.tier || decision.tier || ''),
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

export async function scoreResumes(
  files: File[],
  jobText: string
): Promise<{ candidates: CandidateRecord[]; question?: string }> {
  const fd = new FormData();
  files.forEach((f) => fd.append('resumes', f));
  fd.append('job_text', jobText);

  const res = await fetch('/resume-scoring/', { method: 'POST', body: fd });
  const data = await readJsonSafe<{
    results?: Record<string, unknown>[];
    ranked_candidates?: Record<string, unknown>[];
    nlp_analysis?: Record<string, unknown>;
    question?: string;
    message?: string;
    error?: string;
  }>(res);

  if (!res.ok || data.error) {
    throw new Error(data.error || `Server error ${res.status}`);
  }
  const raw =
    data.results ||
    data.ranked_candidates ||
    (data.nlp_analysis ? [data.nlp_analysis] : []);
  if (!raw.length) {
    throw new Error(data.message || 'No valid resumes parsed.');
  }
  return {
    candidates: normalizeCandidates(raw),
    question: data.question,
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
}): Promise<InviteResult> {
  const res = await fetch('/interviews/invite', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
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
  const res = await fetch('/interviews/all');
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
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ decision, notes }),
  });
  if (!res.ok) throw new Error(`Failed to save decision (${res.status})`);
}
