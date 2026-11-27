export type StageIndex = 0 | 1 | 2 | 3;

export interface AuthUser {
  id: string;
  name: string;
  email: string;
  company?: string;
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
  missingSkills: string[];
  quote: string;
  tier?: string;
  filename?: string;
  raw?: Record<string, unknown>;
}

export interface RankedCandidate {
  candidate: CandidateRecord;
  index: number;
  matchScore: number;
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
  email_error?: string;
}

export interface StoredInterviewSummary {
  token: string;
  candidate_name: string;
  role_title: string;
  status: string;
  completed_at?: string;
  recruiter_decision?: string;
  final_verdict?: {
    final_hiring_score?: number;
    verdict?: string;
  };
  cv_metrics?: {
    integrity_status?: string;
    confidence_score?: number;
  };
}
