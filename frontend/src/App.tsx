import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  DEFAULT_QUESTION,
  STAGE_COPY,
  STAGE_PALETTES,
} from './data/samples';
import {
  analyzeInterviewResponse,
  clearAuthTokens,
  fetchAllInterviews,
  fetchCurrentUser,
  fetchPortalInterview,
  logoutSession,
  saveInterviewDecision,
  scoreResumes,
  submitPortalInterview,
} from './services/api';
import type { PortalProctoringState } from './components/stages/StageInterview';
import {
  AuthUser,
  CandidateRecord,
  InterviewAnalysisResponse,
  ParseFailure,
  PoolSummary,
  PortalInterviewData,
  RankedCandidate,
  RecruiterDecisionState,
  StageIndex,
  StoredInterviewSummary,
} from './types/hiring';
import { NocturneCanvas, CanvasRenderState } from './components/NocturneCanvas';
import { StageIntake } from './components/stages/StageIntake';
import { StageConvergence } from './components/stages/StageConvergence';
import { StageInterview } from './components/stages/StageInterview';
import { StageVerdict } from './components/stages/StageVerdict';
import {
  AuthModal,
  DossierModal,
  HowItWorksModal,
  InviteModal,
  ReviewModal,
} from './components/modals/Modals';

const STAGE_BACKGROUNDS = [
  'radial-gradient(ellipse at 40% 45%,#1d1c33 0,#0d0c1a 45%,#06060c 85%)',
  'radial-gradient(ellipse at 40% 50%,#0f2a30 0,#0a1620 45%,#05080d 85%)',
  'linear-gradient(#05060f,#171233 55%,#0a0a14)',
  'linear-gradient(#120d1f 0,#3a1d34 40%,#8a4a4a 62%,#150c14 63%)',
] as const;

const DEFAULT_COMPONENT_WEIGHTS: [number, number, number, number] = [0.55, 0.2, 0.15, 0.1];

const RECRUITER_STEPS: readonly { stage: StageIndex; label: string }[] = [
  { stage: 0, label: '01 · Intake' },
  { stage: 1, label: '02 · Convergence' },
  { stage: 3, label: '03 · Verdict' },
];

export const App: React.FC = () => {
  const [stage, setStage] = useState<StageIndex>(0);
  const [candidates, setCandidates] = useState<CandidateRecord[]>([]);
  const [isLivePool, setIsLivePool] = useState(false);
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  const [multiSelectedIndices, setMultiSelectedIndices] = useState<number[]>([]);
  const [weights, setWeights] = useState<[number, number, number, number]>(
    DEFAULT_COMPONENT_WEIGHTS
  );
  const [weightsOpen, setWeightsOpen] = useState(false);
  const [threshold, setThreshold] = useState(70);
  const [compareTop2, setCompareTop2] = useState(false);
  const [blindMode, setBlindMode] = useState(false);
  const [candidateActions, setCandidateActions] = useState<
    Record<string, RecruiterDecisionState>
  >(() => {
    try {
      const saved = localStorage.getItem('hv_convergence_actions_v1');
      return saved ? JSON.parse(saved) : {};
    } catch {
      return {};
    }
  });

  const [files, setFiles] = useState<File[]>([]);
  const [jobText, setJobText] = useState('');
  const [question, setQuestion] = useState(DEFAULT_QUESTION);

  const [scoringLoading, setScoringLoading] = useState(false);
  const [scoringError, setScoringError] = useState<string | null>(null);
  const [poolSummary, setPoolSummary] = useState<PoolSummary | null>(null);
  const [parseFailures, setParseFailures] = useState<ParseFailure[]>([]);
  const [interviewSubmitting, setInterviewSubmitting] = useState(false);
  const [interviewError, setInterviewError] = useState<string | null>(null);
  const [verdict, setVerdict] = useState<InterviewAnalysisResponse | null>(null);

  const [authUser, setAuthUser] = useState<AuthUser | null>(null);
  const [authOpen, setAuthOpen] = useState(false);
  const [dossierOpen, setDossierOpen] = useState(false);
  const [inviteOpen, setInviteOpen] = useState(false);
  const [inviteIndices, setInviteIndices] = useState<number[] | null>(null);
  const [reviewOpen, setReviewOpen] = useState(false);
  const [howItWorksOpen, setHowItWorksOpen] = useState(false);
  const [storedInterviews, setStoredInterviews] = useState<StoredInterviewSummary[]>([]);
  const [selectedInterviewToken, setSelectedInterviewToken] = useState<string | null>(null);
  const [interviewsRefreshing, setInterviewsRefreshing] = useState(false);

  const [isPortalMode, setIsPortalMode] = useState(false);
  const [portalData, setPortalData] = useState<PortalInterviewData | null>(null);
  const [portalError, setPortalError] = useState<string | null>(null);
  const [portalQIdx, setPortalQIdx] = useState(0);
  const [portalTranscripts, setPortalTranscripts] = useState<string[]>([]);
  const [portalRecordings, setPortalRecordings] = useState<(Blob | null)[]>([]);
  const [portalCompleted, setPortalCompleted] = useState(false);

  const [recording, setRecording] = useState(false);
  const micLevelRef = useRef<number>(0);
  const stage0NodeRefs = useRef<Record<number, HTMLDivElement | null>>({});
  const stage1NodeRefs = useRef<Record<number, HTMLButtonElement | null>>({});

  // Keep CSS accent variable synced with active stage palette
  useEffect(() => {
    document.documentElement.style.setProperty('--acc', STAGE_PALETTES[stage][0]);
  }, [stage]);

  const refreshStoredInterviews = useCallback(async () => {
    setInterviewsRefreshing(true);
    try {
      const list = await fetchAllInterviews();
      setStoredInterviews(list);
    } catch {
      // keep existing list if fetch fails
    } finally {
      setInterviewsRefreshing(false);
    }
  }, []);

  // Boot auth gate or candidate portal token
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const tok = params.get('interview');
    if (tok) {
      setIsPortalMode(true);
      setStage(2);
      fetchPortalInterview(tok)
        .then((data) => {
          setPortalData(data);
          setPortalError(null);
        })
        .catch((err) => {
          setPortalError(err instanceof Error ? err.message : String(err));
        });
      return;
    }

    const saved = localStorage.getItem('hv_auth_token');
    if (!saved) {
      setAuthOpen(true);
      return;
    }
    fetchCurrentUser(saved)
      .then((user) => {
        if (user) {
          setAuthUser(user);
          void refreshStoredInterviews();
        } else {
          clearAuthTokens();
          setAuthOpen(true);
        }
      })
      .catch(() => {
        clearAuthTokens();
        setAuthOpen(true);
      });
  }, [refreshStoredInterviews]);

  // Refresh stored interviews when opening Verdict; auto-poll while any interview is processing/in-progress
  useEffect(() => {
    if (stage !== 3 || isPortalMode) return;
    void refreshStoredInterviews();
  }, [stage, isPortalMode, refreshStoredInterviews]);

  useEffect(() => {
    if (stage !== 3 || isPortalMode) return;
    const hasActive = storedInterviews.some(
      (iv) => iv.status === 'processing' || iv.status === 'in_progress'
    );
    if (!hasActive) return;
    const timer = window.setInterval(() => {
      void refreshStoredInterviews();
    }, 6000);
    return () => window.clearInterval(timer);
  }, [stage, isPortalMode, storedInterviews, refreshStoredInterviews]);

  // Keyboard stage navigation (3 recruiter stages: 0 -> 1 -> 3)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName;
      if (
        tag === 'INPUT' ||
        tag === 'TEXTAREA' ||
        tag === 'SELECT' ||
        target?.closest('.conv-nodes-layer, [role="tablist"]') ||
        isPortalMode
      ) {
        return;
      }
      if (e.key === 'ArrowRight') {
        setStage((prev) => (prev === 0 && candidates.length > 0 ? 1 : prev === 1 ? 3 : prev));
      }
      if (e.key === 'ArrowLeft') {
        setStage((prev) => (prev === 3 ? (candidates.length > 0 ? 1 : 0) : prev === 1 ? 0 : prev));
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [isPortalMode, candidates.length]);

  const weightsAreDefault =
    Math.abs(weights[0] - DEFAULT_COMPONENT_WEIGHTS[0]) < 1e-4 &&
    Math.abs(weights[1] - DEFAULT_COMPONENT_WEIGHTS[1]) < 1e-4 &&
    Math.abs(weights[2] - DEFAULT_COMPONENT_WEIGHTS[2]) < 1e-4 &&
    Math.abs(weights[3] - DEFAULT_COMPONENT_WEIGHTS[3]) < 1e-4;

  const ranked = useMemo<RankedCandidate[]>(() => {
    const totalW = weights[0] + weights[1] + weights[2] + weights[3] || 1;
    return candidates
      .map((candidate, index) => {
        const raw = candidate.raw || {};
        const dec = (raw.decision as Record<string, unknown> | undefined) || {};
        const sb = (dec.score_breakdown as Record<string, unknown> | undefined) || {};
        const sc = (dec.score_components as Record<string, unknown> | undefined) || {};

        const baseFit =
          candidate.fitScore != null
            ? candidate.fitScore
            : candidate.finalScore != null
              ? candidate.finalScore <= 1
                ? candidate.finalScore * 100
                : candidate.finalScore
              : candidate.scores[0];

        if (weightsAreDefault) {
          return { candidate, index, matchScore: baseFit };
        }

        const cov = Number(sb.coverage ?? sc.coverage ?? raw.skill_coverage ?? candidate.scores[1] / 100) * 100;
        const depth = Number(sb.depth_quality ?? sc.depth_quality ?? raw.semantic_score ?? candidate.scores[0] / 100) * 100;
        const level = Number(sb.level_fit ?? sc.level_fit ?? raw.rule_score ?? candidate.scores[2] / 100) * 100;
        const expSig = Number(sb.legacy_signal ?? sc.legacy_signal ?? baseFit / 100) * 100;

        const matchScore =
          (cov * weights[0] + depth * weights[1] + level * weights[2] + expSig * weights[3]) /
          totalW;

        return { candidate, index, matchScore };
      })
      .sort((a, b) => b.matchScore - a.matchScore);
  }, [candidates, weights, weightsAreDefault]);

  const activeRank =
    (selectedIndex !== null ? ranked.find((r) => r.index === selectedIndex) : undefined) ||
    ranked[0];
  const activeCandidate: CandidateRecord = activeRank?.candidate ||
    candidates[0] || {
    candidate_id: 'portal_candidate',
    name: portalData?.candidate_name || 'Candidate',
    scores: [0, 0, 0],
    interviewScore: 0,
    visualScore: 0,
    x: 0.5,
    z: 0.5,
    experienceYears: 0,
    provenSkills: [],
    missingSkills: [],
    quote: '',
  };

  const activeQuestion = useMemo(() => {
    if (portalData && portalData.questions[portalQIdx]) {
      const qObj = portalData.questions[portalQIdx];
      return typeof qObj === 'string' ? qObj : qObj.question || question;
    }
    return question;
  }, [portalData, portalQIdx, question]);

  const verdictRanked = useMemo<RankedCandidate[]>(() => {
    return ranked.map((r) => {
      const iv = storedInterviews.find(
        (item) =>
          item.status === 'completed' &&
          item.final_verdict?.signal_breakdown &&
          (item.candidate_id === r.candidate.candidate_id ||
            item.candidate_name === r.candidate.name)
      );
      if (!iv?.final_verdict?.signal_breakdown) return r;
      const sb = iv.final_verdict.signal_breakdown;
      return {
        ...r,
        candidate: {
          ...r.candidate,
          interviewScore: sb.spoken_answer_score_pct ?? r.candidate.interviewScore,
          visualScore: sb.visual_confidence_score_pct ?? r.candidate.visualScore,
        },
      };
    });
  }, [ranked, storedInterviews]);

  const canvasState = useMemo<CanvasRenderState>(
    () => ({
      stage,
      selectedIndex,
      ranked: stage === 3 ? verdictRanked : ranked,
      threshold,
      compareTop2,
      blindMode,
      multiSelectedIndices,
      fileNames: files.map((f) => f.name),
      hasUploadedFiles: files.length > 0,
      scoringLoading,
      recording,
      micLevelRef,
    }),
    [
      stage,
      selectedIndex,
      ranked,
      verdictRanked,
      threshold,
      compareTop2,
      blindMode,
      multiSelectedIndices,
      files,
      scoringLoading,
      recording,
    ]
  );

  const handleToggleMultiSelect = useCallback((idx: number) => {
    setMultiSelectedIndices((prev) =>
      prev.includes(idx) ? prev.filter((i) => i !== idx) : [...prev, idx]
    );
  }, []);

  const handleSelectCandidate = useCallback(
    (idx: number | null, shiftKey = false) => {
      if (idx !== null && shiftKey) {
        handleToggleMultiSelect(idx);
        return;
      }
      setSelectedIndex(idx);
    },
    [handleToggleMultiSelect]
  );

  const handleWeightChange = useCallback((slot: 0 | 1 | 2 | 3, val: number) => {
    setWeights((prev) => {
      const next: [number, number, number, number] = [...prev] as [
        number,
        number,
        number,
        number,
      ];
      next[slot] = val;
      return next;
    });
  }, []);

  const handleResetWeights = useCallback(() => {
    setWeights(DEFAULT_COMPONENT_WEIGHTS);
  }, []);

  const handleFilesChange = useCallback((nextFiles: File[]) => {
    setFiles(nextFiles);
    setScoringError(null);
    setParseFailures([]);
  }, []);

  const handleJobTextChange = useCallback((nextText: string) => {
    setJobText(nextText);
    if (scoringError) setScoringError(null);
  }, [scoringError]);

  const handleSaveDecision = useCallback(
    (candidateId: string, decision: RecruiterDecisionState) => {
      setCandidateActions((prev) => {
        const next = { ...prev, [candidateId]: decision };
        try {
          localStorage.setItem('hv_convergence_actions_v1', JSON.stringify(next));
        } catch {
          // ignore storage quota errors
        }
        return next;
      });
    },
    []
  );

  const handleBatchDecision = useCallback(
    (indices: number[], action: 'shortlist' | 'reject') => {
      setCandidateActions((prev) => {
        const next = { ...prev };
        indices.forEach((idx) => {
          const cand = candidates[idx];
          if (cand) {
            next[cand.candidate_id] = {
              action,
              reason_tag: `batch_${action}`,
              notes: prev[cand.candidate_id]?.notes || '',
            };
          }
        });
        try {
          localStorage.setItem('hv_convergence_actions_v1', JSON.stringify(next));
        } catch {
          // ignore storage quota errors
        }
        return next;
      });
    },
    [candidates]
  );

  const handleScoreResumes = async () => {
    if (scoringLoading) return;
    setScoringError(null);
    setParseFailures([]);

    if (!files.length) {
      setScoringError('Please upload at least one PDF, DOCX, or TXT resume.');
      return;
    }
    if (!jobText.trim()) {
      setScoringError('Please enter a job description before scoring.');
      return;
    }

    setScoringLoading(true);
    try {
      const res = await scoreResumes(files, jobText);
      setCandidates(res.candidates);
      setSelectedIndex(null);
      setMultiSelectedIndices([]);
      setIsLivePool(true);
      setPoolSummary(res.pool || null);
      setParseFailures(res.parseFailures || []);
      setVerdict(null);
      if (res.question) setQuestion(res.question);
      setStage(1);
    } catch (e) {
      setScoringError(e instanceof Error ? e.message : String(e));
    } finally {
      setScoringLoading(false);
    }
  };

  const handleSubmitSpoken = async (transcript: string, audioBlob: Blob | null) => {
    setInterviewError(null);
    setInterviewSubmitting(true);
    try {
      const res = await analyzeInterviewResponse({
        resumeScoreNormalized: (activeRank?.matchScore || 75) / 100,
        questionText: activeQuestion,
        isWritten: false,
        spokenText: transcript,
        audioBlob,
      });
      setVerdict(res);
      setStage(3);
    } catch (e) {
      setInterviewError(e instanceof Error ? e.message : String(e));
    } finally {
      setInterviewSubmitting(false);
    }
  };

  const handleSubmitWritten = async (writtenText: string) => {
    setInterviewError(null);
    setInterviewSubmitting(true);
    try {
      const res = await analyzeInterviewResponse({
        resumeScoreNormalized: (activeRank?.matchScore || 75) / 100,
        questionText: activeQuestion,
        isWritten: true,
        spokenText: writtenText,
      });
      setVerdict(res);
      setStage(3);
    } catch (e) {
      setInterviewError(e instanceof Error ? e.message : String(e));
    } finally {
      setInterviewSubmitting(false);
    }
  };

  const handlePortalNext = async (
    transcript: string,
    blob: Blob | null,
    isWritten: boolean,
    proctoring: PortalProctoringState
  ) => {
    if (!portalData) return;
    const nextTranscripts = [...portalTranscripts, transcript];
    const nextRecordings = [...portalRecordings, blob];
    setPortalTranscripts(nextTranscripts);
    setPortalRecordings(nextRecordings);

    if (portalQIdx + 1 < portalData.questions.length) {
      setPortalQIdx((q) => q + 1);
      return;
    }

    setInterviewSubmitting(true);
    setInterviewError(null);
    try {
      await submitPortalInterview(portalData.token, {
        transcripts: nextTranscripts,
        isWritten,
        proctoringEvents: {
          mic_verified: proctoring.mic_verified,
          tab_switches: proctoring.tab_switches,
          camera_drops: proctoring.camera_drops,
        },
        recordings: nextRecordings,
      });
      setPortalCompleted(true);
    } catch (e) {
      setInterviewError(e instanceof Error ? e.message : String(e));
    } finally {
      setInterviewSubmitting(false);
    }
  };

  const handleSaveFinalInterviewDecision = useCallback(
    async (token: string, decision: string, notes: string) => {
      await saveInterviewDecision(token, decision, notes);
      await refreshStoredInterviews();
    },
    [refreshStoredInterviews]
  );

  const openReviews = async () => {
    setReviewOpen(true);
    await refreshStoredInterviews();
  };

  const activeInterview =
    storedInterviews.find((iv) => iv.token === selectedInterviewToken) ||
    storedInterviews[0] ||
    null;

  const dossierCandidate: CandidateRecord = activeInterview
    ? {
        ...activeCandidate,
        candidate_id: activeInterview.candidate_id || activeCandidate.candidate_id,
        name: activeInterview.candidate_name || activeCandidate.name,
        quote:
          activeInterview.final_verdict?.recommendation ||
          activeCandidate.quote,
      }
    : activeCandidate;

  const dossierVerdict: InterviewAnalysisResponse | null =
    activeInterview?.status === 'completed' && activeInterview.final_verdict
      ? {
          cv_analysis: activeInterview.cv_metrics,
          multifactor_verdict: activeInterview.final_verdict,
        }
      : verdict;

  const finalScore =
    dossierVerdict?.multifactor_verdict?.final_hiring_score != null
      ? Math.round(dossierVerdict.multifactor_verdict.final_hiring_score)
      : Math.round(
          0.45 * (activeRank?.matchScore || 85) +
            0.35 * activeCandidate.interviewScore +
            0.2 * activeCandidate.visualScore
        );

  const inviteModalCandidates = useMemo(
    () =>
      inviteIndices?.length
        ? inviteIndices.map((idx) => candidates[idx]).filter(Boolean)
        : [activeCandidate],
    [inviteIndices, candidates, activeCandidate]
  );

  return (
    <div className="stage">
      {STAGE_BACKGROUNDS.map((bg, i) => (
        <div
          key={i}
          className={`bg ${stage === i ? 'on' : ''}`}
          style={{ background: bg }}
        />
      ))}

      <NocturneCanvas
        state={canvasState}
        onSelectCandidate={handleSelectCandidate}
        stage0NodeRefs={stage0NodeRefs}
        stage1NodeRefs={stage1NodeRefs}
      />

      {stage !== 2 && (
        <header>
          <div className="brand-wrap">
            <div className="brand">HireVision</div>
            {(isPortalMode ||
              isLivePool ||
              (storedInterviews.length > 0 && stage === 3) ||
              files.length > 0) && (
              <span className="pool-pill">
                {isPortalMode
                  ? `Candidate Portal · ${portalData?.role_title || 'Async Interview'}`
                  : isLivePool
                    ? `Live pool · ${candidates.length} ranked`
                    : storedInterviews.length > 0 && stage === 3
                      ? `Live pool · ${storedInterviews.length} tracked`
                      : `${files.length} ${files.length === 1 ? 'resume' : 'resumes'} queued`}
              </span>
            )}
          </div>

          {!isPortalMode && (
            <nav aria-label="Hiring stages">
              {RECRUITER_STEPS.map((step) => {
                const isDisabled = step.stage === 1 && candidates.length === 0;
                return (
                  <button
                    type="button"
                    key={step.label}
                    disabled={isDisabled}
                    title={isDisabled ? 'Analyze resumes first' : undefined}
                    aria-current={stage === step.stage ? 'true' : undefined}
                    onClick={() => setStage(step.stage)}
                  >
                    {step.label}
                  </button>
                );
              })}
            </nav>
          )}

          <div className="user-bar">
            {!isPortalMode && candidates.length > 0 && stage === 1 && (
              <button
                type="button"
                className={`btn pill ${blindMode ? 'on-pill' : ''}`}
                style={{ padding: '7px 14px', fontSize: 12.5 }}
                aria-pressed={blindMode}
                title="Mask candidate names, emails, and filenames"
                onClick={() => setBlindMode((v) => !v)}
              >
                {blindMode ? 'Blind mode: On' : 'Blind mode'}
              </button>
            )}
            {!isPortalMode && candidates.length > 0 && stage === 1 && (
              <button
                type="button"
                className={`btn pill ${weightsOpen ? 'on-pill' : ''}`}
                style={{ padding: '7px 14px', fontSize: 12.5 }}
                aria-expanded={weightsOpen}
                onClick={() => setWeightsOpen((v) => !v)}
              >
                Adjust weights
              </button>
            )}
            {!isPortalMode && (
              <button
                type="button"
                className="btn pill"
                style={{ padding: '7px 14px', fontSize: 12.5 }}
                onClick={() => setHowItWorksOpen(true)}
              >
                How it works
              </button>
            )}
            {!isPortalMode && (
              <button
                type="button"
                className="btn pill"
                style={{ padding: '7px 14px', fontSize: 12.5 }}
                onClick={openReviews}
              >
                Reviews{storedInterviews.length > 0 ? ` ${storedInterviews.length}` : ''}
              </button>
            )}
            {authUser && !isPortalMode && (
              <div className="user-chip">
                <span>
                  {authUser.name}
                  {authUser.company ? ` · ${authUser.company}` : ''}
                </span>
                <button
                  type="button"
                  onClick={() => {
                    void logoutSession();
                    setAuthUser(null);
                    setAuthOpen(true);
                  }}
                >
                  Sign out
                </button>
              </div>
            )}
          </div>
        </header>
      )}

      {stage !== 2 && stage !== 3 && (
        <div className="hero">
          <h1>{STAGE_COPY[stage][0]}</h1>
          <p>{STAGE_COPY[stage][1]}</p>
        </div>
      )}

      {stage === 0 && (
        <StageIntake
          files={files}
          jobText={jobText}
          loading={scoringLoading}
          error={scoringError}
          parseFailures={parseFailures}
          nodeRefs={stage0NodeRefs}
          onFilesChange={handleFilesChange}
          onJobTextChange={handleJobTextChange}
          onScoreResumes={handleScoreResumes}
        />
      )}

      {stage === 1 && (
        <StageConvergence
          ranked={ranked}
          selectedIndex={selectedIndex}
          multiSelectedIndices={multiSelectedIndices}
          weights={weights}
          weightsAreDefault={weightsAreDefault}
          weightsOpen={weightsOpen}
          compareTop2={compareTop2}
          blindMode={blindMode}
          poolSummary={poolSummary}
          parseFailures={parseFailures}
          candidateActions={candidateActions}
          nodeRefs={stage1NodeRefs}
          onSelectCandidate={handleSelectCandidate}
          onToggleMultiSelect={handleToggleMultiSelect}
          onWeightChange={handleWeightChange}
          onResetWeights={handleResetWeights}
          onCloseWeights={() => setWeightsOpen(false)}
          onToggleCompare={() => setCompareTop2((v) => !v)}
          onSaveDecision={handleSaveDecision}
          onBatchDecision={handleBatchDecision}
          onOpenInvite={(targetIndices) => {
            setInviteIndices(targetIndices && targetIndices.length ? targetIndices : null);
            setInviteOpen(true);
          }}
          onBack={() => setStage(0)}
          onNext={() => setStage(3)}
        />
      )}

      {stage === 2 && (
        <StageInterview
          candidate={activeCandidate}
          question={activeQuestion}
          portalData={portalData}
          portalError={portalError}
          portalQIdx={portalQIdx}
          portalCompleted={portalCompleted}
          submitting={interviewSubmitting}
          error={interviewError}
          micLevelRef={micLevelRef}
          onRecordingStateChange={setRecording}
          onSubmitSpoken={handleSubmitSpoken}
          onSubmitWritten={handleSubmitWritten}
          onPortalNextQuestion={handlePortalNext}
          onBack={() => setStage(1)}
        />
      )}

      {stage === 3 && (
        <StageVerdict
          candidate={activeCandidate}
          ranked={ranked}
          verdict={verdict}
          storedInterviews={storedInterviews}
          selectedInterviewToken={selectedInterviewToken}
          refreshing={interviewsRefreshing}
          threshold={threshold}
          onThresholdChange={setThreshold}
          onSelectInterview={setSelectedInterviewToken}
          onRefreshInterviews={refreshStoredInterviews}
          onSaveFinalDecision={handleSaveFinalInterviewDecision}
          onBackToConvergence={() => setStage(candidates.length > 0 ? 1 : 0)}
          onOpenDossier={() => setDossierOpen(true)}
        />
      )}

      <AuthModal
        open={authOpen && !isPortalMode}
        onAuthenticated={(token, user) => {
          localStorage.setItem('hv_auth_token', token);
          setAuthUser(user);
          setAuthOpen(false);
          void refreshStoredInterviews();
        }}
      />

      <DossierModal
        open={dossierOpen}
        candidate={dossierCandidate}
        finalScore={finalScore}
        verdict={dossierVerdict}
        threshold={threshold}
        activeInterview={activeInterview}
        convergenceAction={candidateActions[dossierCandidate.candidate_id] || null}
        onSaveFinalDecision={handleSaveFinalInterviewDecision}
        onStartOver={() => {
          setDossierOpen(false);
          setStage(0);
        }}
        onClose={() => setDossierOpen(false)}
      />

      <InviteModal
        open={inviteOpen}
        candidates={inviteModalCandidates}
        blindMode={blindMode}
        jobText={jobText}
        matchScore={activeRank?.matchScore || 85}
        candidateActions={candidateActions}
        onClose={() => {
          setInviteOpen(false);
          setInviteIndices(null);
        }}
        onInviteCreated={() => {
          void refreshStoredInterviews();
        }}
        onGoToVerdict={() => setStage(3)}
      />

      <HowItWorksModal
        open={howItWorksOpen}
        onClose={() => setHowItWorksOpen(false)}
      />

      <ReviewModal
        open={reviewOpen}
        interviews={storedInterviews}
        threshold={threshold}
        onSelectInterview={(tok) => {
          setSelectedInterviewToken(tok);
          setReviewOpen(false);
          setStage(3);
        }}
        onSaveFinalDecision={handleSaveFinalInterviewDecision}
        onClose={() => setReviewOpen(false)}
        onRefresh={openReviews}
      />
    </div>
  );
};

export default App;
