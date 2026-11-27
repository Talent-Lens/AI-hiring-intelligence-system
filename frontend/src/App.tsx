import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  DEFAULT_JOB_TEXT,
  DEFAULT_QUESTION,
  SAMPLE_CANDIDATES,
  STAGE_COPY,
  STAGE_LABELS,
  STAGE_PALETTES,
} from './data/samples';
import {
  analyzeInterviewResponse,
  fetchAllInterviews,
  fetchCurrentUser,
  fetchPortalInterview,
  scoreResumes,
  submitPortalInterview,
} from './services/api';
import {
  AuthUser,
  CandidateRecord,
  InterviewAnalysisResponse,
  PortalInterviewData,
  RankedCandidate,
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
  InviteModal,
  ReviewModal,
} from './components/modals/Modals';

const STAGE_BACKGROUNDS = [
  'radial-gradient(ellipse at 40% 45%,#1d1c33 0,#0d0c1a 45%,#06060c 85%)',
  'radial-gradient(ellipse at 40% 50%,#0f2a30 0,#0a1620 45%,#05080d 85%)',
  'linear-gradient(#05060f,#171233 55%,#0a0a14)',
  'linear-gradient(#120d1f 0,#3a1d34 40%,#8a4a4a 62%,#150c14 63%)',
] as const;

export const App: React.FC = () => {
  const [stage, setStage] = useState<StageIndex>(0);
  const [candidates, setCandidates] = useState<CandidateRecord[]>(SAMPLE_CANDIDATES);
  const [isLivePool, setIsLivePool] = useState(false);
  const [selectedIndex, setSelectedIndex] = useState(0);
  const [weights, setWeights] = useState<[number, number, number]>([1, 1, 0.6]);
  const [threshold, setThreshold] = useState(78);
  const [compareTop2, setCompareTop2] = useState(false);

  const [files, setFiles] = useState<File[]>([]);
  const [jobText, setJobText] = useState(DEFAULT_JOB_TEXT);
  const [question, setQuestion] = useState(DEFAULT_QUESTION);

  const [scoringLoading, setScoringLoading] = useState(false);
  const [scoringError, setScoringError] = useState<string | null>(null);
  const [interviewSubmitting, setInterviewSubmitting] = useState(false);
  const [interviewError, setInterviewError] = useState<string | null>(null);
  const [verdict, setVerdict] = useState<InterviewAnalysisResponse | null>(null);

  const [authUser, setAuthUser] = useState<AuthUser | null>(null);
  const [authOpen, setAuthOpen] = useState(false);
  const [dossierOpen, setDossierOpen] = useState(false);
  const [inviteOpen, setInviteOpen] = useState(false);
  const [reviewOpen, setReviewOpen] = useState(false);
  const [storedInterviews, setStoredInterviews] = useState<StoredInterviewSummary[]>([]);

  const [portalData, setPortalData] = useState<PortalInterviewData | null>(null);
  const [portalQIdx, setPortalQIdx] = useState(0);
  const [portalTranscripts, setPortalTranscripts] = useState<string[]>([]);
  const [portalRecordings, setPortalRecordings] = useState<(Blob | null)[]>([]);
  const [portalCompleted, setPortalCompleted] = useState(false);

  const [recording, setRecording] = useState(false);
  const micLevelRef = useRef<number>(0);

  // Keep CSS accent variable synced with active stage palette
  useEffect(() => {
    document.documentElement.style.setProperty('--acc', STAGE_PALETTES[stage][0]);
  }, [stage]);

  // Boot auth gate or candidate portal token
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const tok = params.get('interview');
    if (tok) {
      fetchPortalInterview(tok)
        .then((data) => {
          setPortalData(data);
          setStage(2);
        })
        .catch((err) => {
          setInterviewError(err instanceof Error ? err.message : String(err));
          setStage(2);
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
        } else {
          localStorage.removeItem('hv_auth_token');
          setAuthOpen(true);
        }
      })
      .catch(() => {
        localStorage.removeItem('hv_auth_token');
        setAuthOpen(true);
      });
  }, []);

  // Keyboard stage navigation
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || portalData) return;
      if (e.key === 'ArrowRight') setStage((prev) => Math.min(3, prev + 1) as StageIndex);
      if (e.key === 'ArrowLeft') setStage((prev) => Math.max(0, prev - 1) as StageIndex);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [portalData]);

  const ranked = useMemo<RankedCandidate[]>(() => {
    const totalW = weights[0] + weights[1] + weights[2];
    return candidates
      .map((candidate, index) => ({
        candidate,
        index,
        matchScore:
          (candidate.scores[0] * weights[0] +
            candidate.scores[1] * weights[1] +
            candidate.scores[2] * weights[2]) /
          totalW,
      }))
      .sort((a, b) => b.matchScore - a.matchScore);
  }, [candidates, weights]);

  const activeRank = ranked.find((r) => r.index === selectedIndex) || ranked[0];
  const activeCandidate = activeRank?.candidate || candidates[0];

  const activeQuestion = useMemo(() => {
    if (portalData && portalData.questions[portalQIdx]) {
      const qObj = portalData.questions[portalQIdx];
      return typeof qObj === 'string' ? qObj : qObj.question || question;
    }
    return question;
  }, [portalData, portalQIdx, question]);

  const canvasState = useMemo<CanvasRenderState>(
    () => ({
      stage,
      selectedIndex,
      ranked,
      threshold,
      compareTop2,
      fileNames: files.map((f) => f.name),
      recording,
      micLevelRef,
    }),
    [stage, selectedIndex, ranked, threshold, compareTop2, files, recording]
  );

  const handleSelectCandidate = useCallback((idx: number) => {
    setSelectedIndex(idx);
  }, []);

  const handleWeightChange = useCallback((slot: 0 | 1 | 2, val: number) => {
    setWeights((prev) => {
      const next: [number, number, number] = [...prev] as [number, number, number];
      next[slot] = val;
      return next;
    });
  }, []);

  const handleScoreResumes = async () => {
    setScoringError(null);
    if (!files.length) {
      setStage(1);
      return;
    }
    setScoringLoading(true);
    try {
      const res = await scoreResumes(files, jobText);
      setCandidates(res.candidates);
      setSelectedIndex(0);
      setIsLivePool(true);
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
    isWritten: boolean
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
        proctoringEvents: { mic_verified: !isWritten, tab_switches: 0, camera_drops: 0 },
        recordings: nextRecordings,
      });
      setPortalCompleted(true);
    } catch (e) {
      setInterviewError(e instanceof Error ? e.message : String(e));
    } finally {
      setInterviewSubmitting(false);
    }
  };

  const openReviews = async () => {
    setReviewOpen(true);
    try {
      setStoredInterviews(await fetchAllInterviews());
    } catch {
      // keep existing list if fetch fails
    }
  };

  const finalScore =
    verdict?.multifactor_verdict?.final_hiring_score != null
      ? Math.round(verdict.multifactor_verdict.final_hiring_score)
      : Math.round(
          0.45 * (activeRank?.matchScore || 85) +
            0.35 * activeCandidate.interviewScore +
            0.2 * activeCandidate.visualScore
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

      <NocturneCanvas state={canvasState} onSelectCandidate={handleSelectCandidate} />

      <header>
        <div className="brand-wrap">
          <div className="brand">Talent-Lens</div>
          <span className="pool-pill">
            {portalData
              ? `Candidate Portal · ${portalData.role_title}`
              : isLivePool
                ? `Live Pool · ${candidates.length} Ranked`
                : 'Sample Pool'}
          </span>
        </div>

        {!portalData && (
          <nav aria-label="Hiring stages">
            {STAGE_LABELS.map((label, idx) => (
              <button
                type="button"
                key={label}
                aria-current={stage === idx ? 'true' : undefined}
                onClick={() => setStage(idx as StageIndex)}
              >
                {label}
              </button>
            ))}
          </nav>
        )}

        <div className="user-bar">
          {!portalData && (
            <button
              type="button"
              className="btn pill"
              style={{ padding: '7px 14px', fontSize: 12.5 }}
              onClick={openReviews}
            >
              Reviews
            </button>
          )}
          {authUser && !portalData && (
            <div className="user-chip">
              <span>
                {authUser.name}
                {authUser.company ? ` · ${authUser.company}` : ''}
              </span>
              <button
                type="button"
                onClick={() => {
                  localStorage.removeItem('hv_auth_token');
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

      <div className="hero">
        <h1>{STAGE_COPY[stage][0]}</h1>
        <p>{STAGE_COPY[stage][1]}</p>
      </div>

      {stage === 0 && (
        <StageIntake
          files={files}
          jobText={jobText}
          loading={scoringLoading}
          error={scoringError}
          onFilesChange={setFiles}
          onJobTextChange={setJobText}
          onScoreResumes={handleScoreResumes}
        />
      )}

      {stage === 1 && (
        <StageConvergence
          ranked={ranked}
          selectedIndex={selectedIndex}
          weights={weights}
          compareTop2={compareTop2}
          onSelectCandidate={handleSelectCandidate}
          onWeightChange={handleWeightChange}
          onToggleCompare={() => setCompareTop2((v) => !v)}
          onOpenInvite={() => setInviteOpen(true)}
          onBack={() => setStage(0)}
          onNext={() => setStage(2)}
        />
      )}

      {stage === 2 && (
        <StageInterview
          candidate={activeCandidate}
          question={activeQuestion}
          portalData={portalData}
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
          threshold={threshold}
          onThresholdChange={setThreshold}
          onBackToDial={() => setStage(1)}
          onOpenDossier={() => setDossierOpen(true)}
        />
      )}

      <AuthModal
        open={authOpen && !portalData}
        onAuthenticated={(token, user) => {
          localStorage.setItem('hv_auth_token', token);
          setAuthUser(user);
          setAuthOpen(false);
        }}
      />

      <DossierModal
        open={dossierOpen}
        candidate={activeCandidate}
        finalScore={finalScore}
        verdict={verdict}
        threshold={threshold}
        onClose={() => setDossierOpen(false)}
      />

      <InviteModal
        open={inviteOpen}
        candidate={activeCandidate}
        jobText={jobText}
        matchScore={activeRank?.matchScore || 85}
        onClose={() => setInviteOpen(false)}
      />

      <ReviewModal
        open={reviewOpen}
        interviews={storedInterviews}
        onClose={() => setReviewOpen(false)}
        onRefresh={openReviews}
      />
    </div>
  );
};

export default App;
