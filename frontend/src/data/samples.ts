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
