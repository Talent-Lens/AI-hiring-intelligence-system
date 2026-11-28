import { CandidateRecord } from '../types/hiring';

export const STAGE_LABELS: readonly string[] = [
  '01 · Intake',
  '02 · Convergence',
  '03 · Interview',
  '04 · Verdict',
];

export const STAGE_PALETTES: readonly (readonly string[])[] = [
  ['#e0cfa6', '#7886b8'],
  ['#7fd1c7', '#8c82d8'],
  ['#a592d0', '#72c6ab', '#d79a78'],
  ['#e6a574', '#b86b86'],
];

export const STAGE_COPY: readonly [string, string][] = [
  [
    'Every resume, read with the same care.',
    'Upload resumes and a job description to distill semantic fit, proven skills, and verified tenure.',
  ],
  [
    'See who sits closest to the role.',
    'The better the fit, the more space bends toward a candidate. Adjust weights to re-rank instantly.',
  ],
  [
    'Hear how they explain it.',
    'The aurora swells with live voice energy. Record a camera answer or switch to written response.',
  ],
  [
    'Decide where your bar sits.',
    'Move the threshold. Everyone standing above your bar catches the light.',
  ],
];

export const SAMPLE_FILES: readonly string[] = [
  'Elena_Vance.pdf',
  'Marcus_Chen.pdf',
  'Priya_Nair.pdf',
  'Lucas_Meyer.pdf',
];

export const DEFAULT_JOB_TEXT =
  'Staff ML & Backend Engineer requiring Python, FastAPI, PyTorch, Kubernetes, and production RAG experience (4+ years).';

// Single adjustable threshold array driving Convergence rings, shading, and node zones
export const ZONES = [75, 55, 35, 15] as const;

export interface ConvergenceZoneMeta {
  cutoff: number;
  label: string;
  fitText: string;
  color: string;
  rgb: readonly [number, number, number];
  ringAlpha: number;
}

export const CONVERGENCE_ZONES: readonly ConvergenceZoneMeta[] = [
  {
    cutoff: ZONES[0],
    label: `STRONG FIT · ${ZONES[0]}+`,
    fitText: 'strong fit',
    color: '#aef4e6',
    rgb: [174, 244, 230],
    ringAlpha: 0.8,
  },
  {
    cutoff: ZONES[1],
    label: `GOOD · ${ZONES[1]} to ${ZONES[0]}`,
    fitText: 'good fit',
    color: '#94e0d6',
    rgb: [148, 224, 214],
    ringAlpha: 0.7,
  },
  {
    cutoff: ZONES[2],
    label: `POSSIBLE · ${ZONES[2]} to ${ZONES[1]}`,
    fitText: 'possible fit',
    color: '#86cbd8',
    rgb: [134, 203, 216],
    ringAlpha: 0.6,
  },
  {
    cutoff: ZONES[3],
    label: `WEAK · ${ZONES[3]} to ${ZONES[2]}`,
    fitText: 'weak fit',
    color: '#7db2d4',
    rgb: [125, 178, 212],
    ringAlpha: 0.5,
  },
];

export function getConvergenceZone(score: number): ConvergenceZoneMeta {
  if (score >= ZONES[0]) return CONVERGENCE_ZONES[0];
  if (score >= ZONES[1]) return CONVERGENCE_ZONES[1];
  if (score >= ZONES[2]) return CONVERGENCE_ZONES[2];
  return CONVERGENCE_ZONES[3];
}

export const DEFAULT_QUESTION =
  'How did you keep response times under 20 ms when part of the system failed?';

export const SAMPLE_CANDIDATES: CandidateRecord[] = [
  {
    candidate_id: 'cand_1',
    name: 'Elena Vance',
    scores: [93, 91, 86],
    interviewScore: 88,
    visualScore: 89,
    x: 0.5,
    z: 0.5,
    experienceYears: 8,
    provenSkills: ['PyTorch', 'FastAPI', 'Kubernetes', 'RAG'],
    missingSkills: ['Rust'],
    quote: 'Architected low-latency PyTorch & FastAPI inference serving 18K RPS across Kubernetes.',
  },
  {
    candidate_id: 'cand_2',
    name: 'Marcus Chen',
    scores: [88, 85, 80],
    interviewScore: 82,
    visualScore: 84,
    x: 0.27,
    z: 0.36,
    experienceYears: 6,
    provenSkills: ['FastAPI', 'Kubernetes', 'Kafka'],
    missingSkills: ['RAG'],
    quote: 'Built idempotent Kafka pipelines streaming 45K msg/sec with automated failover.',
  },
  {
    candidate_id: 'cand_3',
    name: 'Priya Nair',
    scores: [80, 78, 74],
    interviewScore: 80,
    visualScore: 81,
    x: 0.75,
    z: 0.4,
    experienceYears: 5,
    provenSkills: ['PyTorch', 'RAG', 'FastAPI'],
    missingSkills: ['Kubernetes'],
    quote: 'Designed hybrid dense-sparse RAG retrieval cutting citation hallucination by 38%.',
  },
  {
    candidate_id: 'cand_4',
    name: 'Lucas Meyer',
    scores: [74, 70, 72],
    interviewScore: 70,
    visualScore: 72,
    x: 0.34,
    z: 0.74,
    experienceYears: 4,
    provenSkills: ['FastAPI', 'PostgreSQL'],
    missingSkills: ['PyTorch', 'Kubernetes'],
    quote: 'Built internal FastAPI REST services backed by PostgreSQL vector search.',
  },
  {
    candidate_id: 'cand_5',
    name: 'Nina Rossi',
    scores: [66, 60, 66],
    interviewScore: 60,
    visualScore: 62,
    x: 0.68,
    z: 0.8,
    experienceYears: 3,
    provenSkills: ['Python'],
    missingSkills: ['PyTorch', 'FastAPI'],
    quote: 'Developed Python ETL scripts and batch analytics dashboards.',
  },
];
