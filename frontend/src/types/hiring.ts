export type StageIndex = 0 | 1 | 2 | 3;

export interface AuthUser {
  id: string;
  name: string;
  email: string;
  company?: string;
}

export interface ParseFailure {
  filename: string;
  reason: string;
  error_type?: string;
}

export interface PoolSummary {
  total_candidates: number;
  uploaded_count?: number;
  unique_count?: number;
  counts_by_tier?: Record<string, number>;
  needs_review_count?: number;
  parse_failure_count?: number;
  parse_failures?: ParseFailure[];
  duplicate_count?: number;
  duplicate_groups?: Record<string, unknown>[];
  near_misses?: Record<string, unknown>[];
  legacy_count?: number;
  mixed_pool_banner?: string | null;
  sparse_jd_detected?: boolean;
}

export interface CandidateInsights {
  strengths?: string[];
  weaknesses?: string[];
  recommendations?: string[];
}

export interface DecisionFlag {
  id?: string;
  severity?: 'critical' | 'warning' | 'info' | string;
  message?: string;
  evidence?: string;
  flag?: string;
  name?: string;
  code?: string;
}

export interface CompetencyEvaluation {
  name: string;
  importance?: string;
  classification?: string;
  claimed_level?: string;
  scored_level?: string;
  match_level?: string;
  depth?: number;
  credit?: number;
  weight?: number;
  quote_verified?: boolean;
  verification_source?: string;
  evidence_quote?: string;
  source_section?: string;
  section?: string;
  rationale?: string;
  reasoning?: string;
}

export interface RecruiterDecisionState {
  action: 'pending' | 'shortlist' | 'hold' | 'reject';
  reason_tag: string;
  notes: string;
}

export interface CandidateRecord {
  candidate_id: string;
  name: string;
  scores: [number, number, number]; // [meaning/semantic, proven/rule, experience]
  interviewScore: number;
  visualScore: number;
  x: number;
  z: number;
  experienceYears: number;
  provenSkills: string[];
  partialSkills?: string[];
  mentionedOnlySkills?: string[];
  missingSkills: string[];
  skillEvidence?: Record<string, string>;
  semanticEvidence?: Record<string, unknown>[];
  candidateInsights?: CandidateInsights;
  quote: string;
  tier?: string;
  confidenceLabel?: string;
  scoreSource?: string;
  matchCategory?: string;
  fitScore?: number;
  finalScore?: number;
  rank?: number;
  candidateEmail?: string | null;
  filename?: string;
  raw?: Record<string, unknown>;
}

export interface RankedCandidate {
  candidate: CandidateRecord;
  index: number;
  matchScore: number;
}

export interface ScreeningResponse {
  candidates: CandidateRecord[];
  question?: string;
  pool?: PoolSummary | null;
  parseFailures?: ParseFailure[];
}

export interface InterviewAnalysisResponse {
  cv_analysis?: {
    eye_contact_score?: number | null;
    head_posture_score?: number | null;
    confidence_score?: number | null;
    integrity_status?: string;
    proctoring_flags?: string[];
    multi_face_detected?: boolean;
    phone_detected?: boolean;
    tab_switches?: number;
  };
  speech_transcription?: {
    transcript?: string;
    word_count?: number;
    wpm?: number;
    pace_rating?: string;
    transcription_accuracy?: number;
  };
  spoken_evaluation?: {
    spoken_answer_score?: number;
    relevance_percentage?: number;
    matched_concepts?: string[];
  };
  multifactor_verdict?: {
    final_hiring_score?: number;
    verdict?: string;
    recommendation?: string;
    is_written_mode?: boolean;
    integrity_status?: string;
    signal_breakdown?: {
      resume_nlp_score_pct?: number;
      spoken_answer_score_pct?: number;
      visual_confidence_score_pct?: number | null;
    };
  };
}

export interface PortalQuestion {
  id?: string;
  question: string;
  type?: string;
  target_competency?: string;
}

export interface PortalInterviewData {
  token: string;
  role_title: string;
  candidate_name: string;
  deadline_iso: string;
  status: string;
  questions: (string | PortalQuestion)[];
}

export interface InviteResult {
  status: string;
  token: string;
  invite_url: string;
  deadline_iso: string;
  email_sent?: boolean;
  email_status?: string;
  email_provider?: string;
  email_error?: string;
  email_preview?: string;
}

export interface StoredInterviewResponse {
  question_id?: string;
  type?: string;
  target_competency?: string;
  question?: string;
  transcript?: string;
  wpm?: number;
  spoken_answer_score?: number;
  relevance_percentage?: number;
  depth_score?: number;
  evaluation_feedback?: string;
}

export interface StoredInterviewSummary {
  token: string;
  job_id?: string;
  candidate_id?: string;
  candidate_name: string;
  candidate_email?: string;
  role_title: string;
  status: string;
  deadline_iso?: string;
  created_at?: string;
  completed_at?: string;
  recruiter_decision?: string;
  recruiter_notes?: string;
  nlp_snapshot?: {
    convergence_notes?: string;
    convergence_action?: string;
    fit_score?: number;
    final_score?: number;
    [key: string]: unknown;
  };
  responses?: StoredInterviewResponse[];
  final_verdict?: {
    final_hiring_score?: number;
    verdict?: string;
    recommendation?: string;
    pre_interview_nlp_score?: number;
    score_delta?: number;
    is_written_mode?: boolean;
    integrity_status?: string;
    signal_breakdown?: {
      resume_nlp_score_pct?: number;
      spoken_answer_score_pct?: number;
      visual_confidence_score_pct?: number | null;
    };
  };
  cv_metrics?: {
    integrity_status?: string;
    confidence_score?: number | null;
    eye_contact_score?: number | null;
    head_posture_score?: number | null;
    face_presence_pct?: number | null;
    proctoring_flags?: string[];
    proctoring_evidence?: Array<{
      code?: string;
      severity?: string;
      frames_observed?: number;
      total_frames?: number;
      verified_reason?: string;
    }>;
    tab_switches?: number;
    camera_drops?: number;
  };
}
