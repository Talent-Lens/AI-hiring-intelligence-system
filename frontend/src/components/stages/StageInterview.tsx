import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { CandidateRecord, PortalInterviewData } from '../../types/hiring';

interface SpeechRecognitionLike {
  continuous: boolean;
  interimResults: boolean;
  onresult: ((ev: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void) | null;
  start: () => void;
  stop: () => void;
}

export interface PortalProctoringState {
  mic_verified: boolean;
  tab_switches: number;
  camera_drops: number;
}

interface StageInterviewProps {
  candidate: CandidateRecord;
  question: string;
  portalData: PortalInterviewData | null;
  portalError: string | null;
  portalQIdx: number;
  portalCompleted: boolean;
  submitting: boolean;
  error: string | null;
  micLevelRef: React.MutableRefObject<number>;
  onRecordingStateChange: (recording: boolean) => void;
  onSubmitSpoken: (transcript: string, audioBlob: Blob | null) => void;
  onSubmitWritten: (writtenText: string) => void;
  onPortalNextQuestion: (
    transcript: string,
    blob: Blob | null,
    isWritten: boolean,
    proctoring: PortalProctoringState
  ) => void;
  onBack: () => void;
}

const VOICE_BAR_COUNT = 28;
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

function formatDeadlineDisplay(raw?: string): string {
  if (!raw) return 'the deadline';
  const m = raw.trim().match(/^(\d{4})-(\d{2})-(\d{2})(?:[T\s](\d{2}:\d{2}))?/);
  if (!m) return raw;
  const year = m[1];
  const monthIdx = Math.max(0, Math.min(11, Number(m[2]) - 1));
  const day = Number(m[3]);
  const time = m[4] ? `, ${m[4]}` : '';
  return `${day} ${MONTHS[monthIdx]} ${year}${time}`;
}

function cleanCandidateDisplayName(raw?: string): string {
  const val = (raw || '').trim();
  if (!val) return 'Candidate';
  if (/\.(pdf|docx?|txt|rtf)$/i.test(val) || (!val.includes(' ') && val.includes('_'))) {
    const stripped = val.replace(/\.(pdf|docx?|txt|rtf)$/i, '').replace(/[_-]+/g, ' ').trim();
    return stripped || 'Candidate';
  }
  return val;
}

function getCandidateFirstName(raw?: string): string {
  const cleaned = cleanCandidateDisplayName(raw);
  const first = cleaned.split(/\s+/).find(Boolean);
  return first || 'Candidate';
}

function formatElapsed(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

export const StageInterview: React.FC<StageInterviewProps> = ({
  candidate,
  question,
  portalData,
  portalError,
  portalQIdx,
  portalCompleted,
  submitting,
  error,
  micLevelRef,
  onRecordingStateChange,
  onSubmitSpoken,
  onSubmitWritten,
  onPortalNextQuestion,
  onBack,
}) => {
  const isPortal = Boolean(portalData || portalError);
  const [mode, setMode] = useState<'cam' | 'written'>('cam');
  const [streamReady, setStreamReady] = useState(false);
  const [recording, setRecording] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [transcript, setTranscript] = useState('');
  const [writtenText, setWrittenText] = useState('');
  const [localError, setLocalError] = useState<string | null>(null);

  // Candidate Portal Pre-Flight & Proctoring State
  const [portalEntered, setPortalEntered] = useState(false);
  const [preflightBusy, setPreflightBusy] = useState(false);
  const [preflightFailed, setPreflightFailed] = useState(false);
  const [camVerified, setCamVerified] = useState(false);
  const [micConnected, setMicConnected] = useState(false);
  const [voiceVerified, setVoiceVerified] = useState(false);
  const [voiceStatus, setVoiceStatus] = useState('Not checked');
  const [voiceLevelPct, setVoiceLevelPct] = useState(0);
  const [tabSwitches, setTabSwitches] = useState(0);
  const [cameraDrops, setCameraDrops] = useState(0);

  // AI Voice Interviewer State
  const [aiSpeaking, setAiSpeaking] = useState(false);
  const [aiStatus, setAiStatus] = useState('Ready to ask question…');

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const speechRef = useRef<SpeechRecognitionLike | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const meterRafRef = useRef<number>(0);
  const voiceTimerRef = useRef<number>(0);
  const lastBlurRef = useRef<number>(0);
  const portalEnteredRef = useRef(false);
  const vizBarRefs = useRef<(HTMLSpanElement | null)[]>([]);

  portalEnteredRef.current = portalEntered;

  const stopHardware = useCallback(() => {
    window.clearInterval(voiceTimerRef.current);
    cancelAnimationFrame(meterRafRef.current);
    micLevelRef.current = 0;
    if (typeof window !== 'undefined' && window.speechSynthesis) {
      try {
        window.speechSynthesis.cancel();
      } catch {
        // ignore
      }
    }
    if (speechRef.current) {
      try {
        speechRef.current.stop();
      } catch {
        // ignore
      }
      speechRef.current = null;
    }
    if (recorderRef.current && recorderRef.current.state !== 'inactive') {
      try {
        recorderRef.current.stop();
      } catch {
        // ignore
      }
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((tr) => tr.stop());
      streamRef.current = null;
    }
    if (audioCtxRef.current) {
      audioCtxRef.current.close().catch(() => {});
      audioCtxRef.current = null;
    }
    setStreamReady(false);
    setRecording(false);
    onRecordingStateChange(false);
  }, [micLevelRef, onRecordingStateChange]);

  useEffect(() => {
    return () => {
      stopHardware();
    };
  }, [stopHardware]);

  // Stop hardware once portal interview completes
  useEffect(() => {
    if (portalCompleted) {
      stopHardware();
    }
  }, [portalCompleted, stopHardware]);

  // Reset elapsed recording timer when moving between questions
  useEffect(() => {
    setElapsedSec(0);
  }, [portalQIdx]);

  const isWritingActive =
    mode === 'written' && (!isPortal || portalEntered) && !portalCompleted && !submitting;

  // Recording & written response elapsed timer
  useEffect(() => {
    if (!recording && !isWritingActive) return;
    const id = window.setInterval(() => {
      setElapsedSec((prev) => prev + 1);
    }, 1000);
    return () => window.clearInterval(id);
  }, [recording, isWritingActive]);

  // Re-attach live MediaStream whenever video element mounts (e.g. preflight -> studio)
  useEffect(() => {
    if (videoRef.current && streamRef.current && videoRef.current.srcObject !== streamRef.current) {
      videoRef.current.srcObject = streamRef.current;
    }
  }, [portalEntered, streamReady, mode]);

  // Anti-cheat tab-switch & copy/paste monitoring during active proctored portal
  useEffect(() => {
    if (!portalEntered || portalCompleted) return;

    const recordBlur = () => {
      if (!portalEnteredRef.current) return;
      const now = Date.now();
      if (now - lastBlurRef.current < 1000) return;
      lastBlurRef.current = now;
      setTabSwitches((n) => n + 1);
    };

    const onVisibility = () => {
      if (document.hidden) recordBlur();
    };
    const onBlockClipboard = (e: ClipboardEvent) => {
      if (portalEnteredRef.current) e.preventDefault();
    };

    document.addEventListener('visibilitychange', onVisibility);
    window.addEventListener('blur', recordBlur);
    document.addEventListener('copy', onBlockClipboard);
    document.addEventListener('paste', onBlockClipboard);
    return () => {
      document.removeEventListener('visibilitychange', onVisibility);
      window.removeEventListener('blur', recordBlur);
      document.removeEventListener('copy', onBlockClipboard);
      document.removeEventListener('paste', onBlockClipboard);
    };
  }, [portalEntered, portalCompleted]);

  const speakQuestion = useCallback((text: string) => {
    if (!text || typeof window === 'undefined' || !window.speechSynthesis) {
      setAiSpeaking(false);
      setAiStatus('Your turn — start recording when ready');
      return;
    }
    try {
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(text);
      utter.lang = 'en-US';
      utter.rate = 0.98;
      utter.pitch = 1.0;
      const voices = window.speechSynthesis.getVoices ? window.speechSynthesis.getVoices() : [];
      const pref =
        voices.find(
          (v) => /en/i.test(v.lang) && /natural|google|samantha|aria|jenny/i.test(v.name)
        ) || voices.find((v) => /en/i.test(v.lang));
      if (pref) utter.voice = pref;
      utter.onstart = () => {
        setAiSpeaking(true);
        setAiStatus('HireVision AI is speaking');
      };
      utter.onend = () => {
        setAiSpeaking(false);
        setAiStatus('Your turn — start recording when ready');
      };
      utter.onerror = () => {
        setAiSpeaking(false);
        setAiStatus('Your turn — start recording when ready');
      };
      window.speechSynthesis.speak(utter);
    } catch {
      setAiSpeaking(false);
      setAiStatus('Your turn — start recording when ready');
    }
  }, []);

  // Automatically read each portal question aloud once candidate enters proctored mode
  useEffect(() => {
    if (portalData && portalEntered && !portalCompleted && question) {
      speakQuestion(question);
    }
  }, [portalData, portalEntered, portalCompleted, portalQIdx, question, speakQuestion]);

  const startMediaStream = async () => {
    if (streamRef.current) return streamRef.current;
    const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: true });
    streamRef.current = stream;
    if (videoRef.current) {
      videoRef.current.srcObject = stream;
    }

    const AC =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    const ctx = new AC();
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 256;
    ctx.createMediaStreamSource(stream).connect(analyser);
    const buf = new Uint8Array(analyser.frequencyBinCount);
    const freqBuf = new Uint8Array(analyser.frequencyBinCount);
    audioCtxRef.current = ctx;

    const sample = () => {
      if (!streamRef.current) return;
      analyser.getByteTimeDomainData(buf);
      let sum = 0;
      for (let i = 0; i < buf.length; i++) {
        const d = buf[i] - 128;
        sum += d * d;
      }
      const level = Math.min(1, Math.sqrt(sum / buf.length) / 38);
      micLevelRef.current = level;

      // Drive the 28-bar audio visualizer directly from live AnalyserNode spectrum
      analyser.getByteFrequencyData(freqBuf);
      for (let bi = 0; bi < VOICE_BAR_COUNT; bi++) {
        const barEl = vizBarRefs.current[bi];
        if (!barEl) continue;
        const binIdx = 2 + Math.floor((bi * 32) / VOICE_BAR_COUNT);
        const energy = Math.min(1, (freqBuf[binIdx] || 0) / 180);
        const hPx = Math.round(10 + Math.max(energy, level * 0.45) * 26);
        barEl.style.height = `${hPx}px`;
      }

      meterRafRef.current = requestAnimationFrame(sample);
    };
    meterRafRef.current = requestAnimationFrame(sample);
    setStreamReady(true);
    return stream;
  };

  const runPortalPreflight = async () => {
    setLocalError(null);
    setPreflightFailed(false);
    setPreflightBusy(true);
    setVoiceVerified(false);
    setVoiceStatus('Calibrating ambient noise…');
    try {
      const stream = await startMediaStream();
      const vTracks = stream.getVideoTracks();
      const aTracks = stream.getAudioTracks();

      if (vTracks.length > 0 && vTracks[0].readyState === 'live') {
        setCamVerified(true);
        vTracks[0].onended = () => {
          if (portalEnteredRef.current) {
            setCameraDrops((n) => n + 1);
          }
        };
      }

      if (aTracks.length > 0 && aTracks[0].readyState === 'live' && audioCtxRef.current) {
        setMicConnected(true);
        const ctx = audioCtxRef.current;
        const an = ctx.createAnalyser();
        an.fftSize = 256;
        ctx.createMediaStreamSource(stream).connect(an);
        const freqBuf = new Uint8Array(an.frequencyBinCount);
        const samples: number[] = [];
        let baseline: number | null = null;
        let voiceHits = 0;

        window.clearInterval(voiceTimerRef.current);
        voiceTimerRef.current = window.setInterval(() => {
          if (!streamRef.current) {
            window.clearInterval(voiceTimerRef.current);
            return;
          }
          an.getByteFrequencyData(freqBuf);
          let sum = 0;
          let count = 0;
          for (let bi = 2; bi < Math.min(40, freqBuf.length); bi++) {
            sum += freqBuf[bi];
            count++;
          }
          const speechAvg = count > 0 ? sum / count : 0;

          if (baseline === null) {
            samples.push(speechAvg);
            if (samples.length >= 4) {
              baseline = samples.reduce((a, b) => a + b, 0) / samples.length;
              setVoiceStatus('Speak a short test phrase aloud…');
            }
            return;
          }

          const thresh = Math.max(30, baseline + 18);
          const pct = Math.min(100, Math.round((speechAvg / Math.max(thresh * 1.4, 50)) * 100));
          setVoiceLevelPct(pct);

          if (speechAvg >= thresh) voiceHits += 1;
          else voiceHits = Math.max(0, voiceHits - 1);

          if (voiceHits >= 4) {
            setVoiceVerified(true);
            setVoiceStatus('Verified');
            setVoiceLevelPct(100);
            window.clearInterval(voiceTimerRef.current);
          }
        }, 150);
      }
    } catch (e) {
      setPreflightFailed(true);
      setVoiceStatus('Failed');
      setLocalError(
        `Camera & Microphone are required for this proctored interview: ${
          e instanceof Error ? e.message : String(e)
        }`
      );
    } finally {
      setPreflightBusy(false);
    }
  };

  const enableCameraMic = async () => {
    setLocalError(null);
    try {
      await startMediaStream();
    } catch (e) {
      setLocalError(
        `Camera/Microphone unavailable: ${e instanceof Error ? e.message : String(e)}`
      );
    }
  };

  const startRecording = () => {
    chunksRef.current = [];
    setTranscript('');
    setElapsedSec(0);
    if (streamRef.current) {
      const mimeType = MediaRecorder.isTypeSupported('video/webm;codecs=vp8,opus')
        ? 'video/webm;codecs=vp8,opus'
        : MediaRecorder.isTypeSupported('video/webm')
          ? 'video/webm'
          : '';
      const mr = mimeType
        ? new MediaRecorder(streamRef.current, { mimeType })
        : new MediaRecorder(streamRef.current);
      mr.ondataavailable = (ev) => {
        if (ev.data.size > 0) chunksRef.current.push(ev.data);
      };
      mr.start(250);
      recorderRef.current = mr;
    }

    const w = window as unknown as {
      SpeechRecognition?: new () => SpeechRecognitionLike;
      webkitSpeechRecognition?: new () => SpeechRecognitionLike;
    };
    const SR = w.SpeechRecognition || w.webkitSpeechRecognition;
    if (SR) {
      const rec = new SR();
      rec.continuous = true;
      rec.interimResults = true;
      rec.onresult = (ev) => {
        let joined = '';
        for (let i = 0; i < ev.results.length; i++) {
          joined += `${ev.results[i][0].transcript} `;
        }
        setTranscript(joined.trim());
      };
      rec.start();
      speechRef.current = rec;
    }
    setRecording(true);
    onRecordingStateChange(true);
  };

  const stopRecorderAsync = async (): Promise<Blob | null> => {
    setRecording(false);
    onRecordingStateChange(false);
    if (speechRef.current) {
      try {
        speechRef.current.stop();
      } catch {
        // ignore
      }
      speechRef.current = null;
    }

    const mr = recorderRef.current;
    if (mr && mr.state !== 'inactive') {
      await new Promise<void>((resolve) => {
        mr.addEventListener('stop', () => resolve(), { once: true });
        try {
          mr.stop();
        } catch {
          resolve();
        }
      });
    }
    recorderRef.current = null;
    if (!chunksRef.current.length) return null;
    return new Blob(chunksRef.current, { type: 'video/webm' });
  };

  const toggleRecording = () => {
    if (!recording) {
      startRecording();
    } else {
      void stopRecorderAsync();
    }
  };

  const toggleWrittenMode = async () => {
    setLocalError(null);
    if (mode === 'cam') {
      if (recording) {
        await stopRecorderAsync();
      }
      setElapsedSec(0);
      setMode('written');
    } else {
      setElapsedSec(0);
      setMode('cam');
    }
  };

  const handleAnalyzeClick = async () => {
    setLocalError(null);
    let recordedBlob: Blob | null = null;
    if (recording) {
      recordedBlob = await stopRecorderAsync();
    } else if (chunksRef.current.length) {
      recordedBlob = new Blob(chunksRef.current, { type: 'video/webm' });
    }

    if (portalData) {
      if (mode === 'written') {
        if (!writtenText.trim()) {
          setLocalError('Please type your written response before continuing.');
          return;
        }
        onPortalNextQuestion(writtenText.trim(), recordedBlob, true, {
          mic_verified: voiceVerified,
          tab_switches: tabSwitches,
          camera_drops: cameraDrops,
        });
        setWrittenText('');
        setTranscript('');
        chunksRef.current = [];
        setMode('cam');
        return;
      }

      if (!transcript.trim() && !recordedBlob) {
        setLocalError('Please record your spoken video response before continuing.');
        return;
      }
      onPortalNextQuestion(transcript.trim(), recordedBlob, false, {
        mic_verified: voiceVerified,
        tab_switches: tabSwitches,
        camera_drops: cameraDrops,
      });
      setTranscript('');
      chunksRef.current = [];
      return;
    }

    if (mode === 'written') {
      if (!writtenText.trim()) {
        setLocalError('Please enter your written response before submitting.');
        return;
      }
      onSubmitWritten(writtenText.trim());
    } else {
      stopHardware();
      onSubmitSpoken(transcript, recordedBlob);
    }
  };

  const totalQ = portalData?.questions.length || 1;
  const activeQObj = portalData?.questions[portalQIdx];
  const targetCompetency =
    activeQObj && typeof activeQObj === 'object' ? activeQObj.target_competency : undefined;
  const activeError = error || localError;
  const portalRoleLabel = portalData?.role_title || 'Async Interview';
  const candidateDisplayName = cleanCandidateDisplayName(
    portalData ? portalData.candidate_name : candidate.name
  );
  const candidateFirstName = getCandidateFirstName(
    portalData ? portalData.candidate_name : candidate.name
  );
  const formattedDeadline = formatDeadlineDisplay(portalData?.deadline_iso);

  const visibleTranscript = useMemo(() => {
    const trimmed = transcript.trim();
    if (!trimmed) return '';
    return trimmed.length > 260 ? `…${trimmed.slice(-259)}` : trimmed;
  }, [transcript]);

  const camState = camVerified
    ? { label: 'Ready', dot: 'ready' as const }
    : preflightFailed
      ? { label: 'Failed', dot: 'failed' as const }
      : { label: 'Waiting', dot: 'waiting' as const };

  const micState = micConnected
    ? { label: 'Ready', dot: 'ready' as const }
    : preflightFailed
      ? { label: 'Failed', dot: 'failed' as const }
      : { label: 'Waiting', dot: 'waiting' as const };

  const voiceState = voiceVerified
    ? { label: 'Ready', dot: 'ready' as const }
    : preflightFailed
      ? { label: 'Failed', dot: 'failed' as const }
      : micConnected
        ? { label: voiceStatus, dot: 'waiting' as const }
        : { label: 'Not checked', dot: 'unchecked' as const };

  const renderConstellation = (allFilled = false) => (
    <div className="iv-constellation" aria-label={`Question ${portalQIdx + 1} of ${totalQ}`}>
      {Array.from({ length: totalQ }, (_, i) => {
        const isDone = allFilled || i < portalQIdx;
        const isCurrent = !allFilled && i === portalQIdx;
        return (
          <React.Fragment key={i}>
            <span
              className={`iv-dot ${isDone ? 'done' : ''} ${isCurrent ? 'current' : ''}`}
              aria-hidden="true"
            />
            {i < totalQ - 1 && (
              <span
                className={`iv-dot-line ${allFilled || i < portalQIdx ? 'lit' : ''}`}
                aria-hidden="true"
              />
            )}
          </React.Fragment>
        );
      })}
    </div>
  );

  // Invalid or expired portal invitation
  if (portalError && !portalData) {
    return (
      <div className="iv-scene">
        <header className="iv-header">
          <div className="iv-brand-wrap">
            <div className="iv-brand">HireVision</div>
            <span className="iv-portal-pill">Candidate Portal</span>
          </div>
        </header>
        <main className="iv-submitted-main">
          <div className="iv-chip iv-chip-err">Invitation Unavailable</div>
          <h1 className="iv-submitted-title" style={{ fontSize: 'clamp(32px, 4vw, 48px)' }}>
            Unable to open interview.
          </h1>
          <p className="iv-submitted-sub">{portalError}</p>
          <p className="iv-helper-text">Please contact the recruiting team for a fresh invitation link.</p>
        </main>
        <div />
      </div>
    );
  }

  // SCREEN 1: DEVICE CHECK (Candidate Portal Pre-Flight Gate)
  if (portalData && !portalEntered && !portalCompleted) {
    return (
      <div className="iv-scene">
        <header className="iv-header">
          <div className="iv-brand-wrap">
            <div className="iv-brand">HireVision</div>
            <span className="iv-portal-pill" title={portalRoleLabel}>
              Candidate Portal · {portalRoleLabel}
            </span>
          </div>
        </header>

        <main className="iv-main iv-preflight-main">
          <div className="iv-preflight-left">
            <div className="iv-eyebrow-row">
              <span className="iv-eyebrow">BEFORE WE BEGIN</span>
              {candidateDisplayName !== 'Candidate' && (
                <span className="iv-cand-name-pill" title={portalData.candidate_name}>
                  {candidateDisplayName}
                </span>
              )}
            </div>

            <h1 className="iv-hero-title">Hear how they explain it.</h1>

            <p className="iv-subtitle">
              {totalQ === 4 ? 'Four' : totalQ} proctored questions, answered out loud on camera.
              Complete them before <strong>{formattedDeadline}</strong>.
            </p>

            <div className="iv-chips-row" aria-label="Device check statuses">
              <div className="iv-device-chip">
                <span className={`iv-status-dot ${camState.dot}`} aria-hidden="true" />
                <div className="iv-device-chip-text">
                  <strong>Camera</strong>
                  <span>{camState.label}</span>
                </div>
              </div>

              <div className="iv-device-chip">
                <span className={`iv-status-dot ${micState.dot}`} aria-hidden="true" />
                <div className="iv-device-chip-text">
                  <strong>Microphone</strong>
                  <span>{micState.label}</span>
                </div>
              </div>

              <div className="iv-device-chip">
                <span className={`iv-status-dot ${voiceState.dot}`} aria-hidden="true" />
                <div className="iv-device-chip-text">
                  <strong>Voice calibration</strong>
                  <span>{voiceState.label}</span>
                </div>
              </div>
            </div>

            {micConnected && !voiceVerified && (
              <div className="iv-calib-meter" aria-label="Microphone calibration input level">
                <div className="iv-calib-meter-fill" style={{ width: `${voiceLevelPct}%` }} />
              </div>
            )}
          </div>

          <div className="iv-cam-col">
            <div className="iv-cam-porthole-wrap">
              <div className="iv-cam-dashed-ring" aria-hidden="true" />
              <div className="iv-cam-circle">
                <video
                  ref={videoRef}
                  autoPlay
                  muted
                  playsInline
                  style={{ display: streamReady ? 'block' : 'none' }}
                />
                {!streamReady && (
                  <p className="iv-cam-placeholder">
                    Your camera preview appears here during the device check
                  </p>
                )}
              </div>
              {camVerified && (
                <div className="iv-cam-chip" role="status">
                  <span className="iv-mint-dot" aria-hidden="true" />
                  <span>Camera ready</span>
                </div>
              )}
            </div>
          </div>
        </main>

        <footer className="iv-bottom-stage">
          {activeError && (
            <div className="iv-error-pill" role="alert">
              {activeError}
            </div>
          )}

          <div className="iv-dock">
            <button
              type="button"
              className="iv-btn-primary"
              disabled={preflightBusy}
              onClick={runPortalPreflight}
            >
              {preflightBusy
                ? 'Checking devices…'
                : camVerified
                  ? 'Re-run device check'
                  : 'Run camera & voice check'}
            </button>

            <button
              type="button"
              className="iv-btn-secondary"
              disabled={!camVerified || !voiceVerified}
              onClick={() => setPortalEntered(true)}
            >
              Start proctored interview →
            </button>
          </div>
        </footer>
      </div>
    );
  }

  // SCREEN 3: SUBMITTED
  if (portalCompleted) {
    return (
      <div className="iv-scene">
        <header className="iv-header">
          <div className="iv-brand-wrap">
            <div className="iv-brand">HireVision</div>
            <span className="iv-portal-pill" title={portalRoleLabel}>
              Candidate Portal · {portalRoleLabel}
            </span>
          </div>
        </header>

        <main className="iv-submitted-main">
          {renderConstellation(true)}

          <div className="iv-submitted-check-ring" aria-hidden="true">
            <svg viewBox="0 0 24 24" className="iv-submitted-check-svg">
              <path
                d="M5.5 12.5l4.2 4.2L18.5 7.5"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.4"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </div>

          <h1 className="iv-submitted-title">Interview submitted.</h1>

          <p className="iv-submitted-sub">
            Thank you, {candidateFirstName}. All {totalQ} responses and proctoring signals have been
            securely sent for recruiter evaluation. You can close this window.
          </p>
        </main>

        <div />
      </div>
    );
  }

  // SCREEN 2: LIVE QUESTION
  return (
    <div className="iv-scene">
      <header className="iv-header">
        <div className="iv-brand-wrap">
          <div className="iv-brand">HireVision</div>
          <span className="iv-portal-pill" title={portalData ? portalRoleLabel : candidateDisplayName}>
            Candidate Portal · {portalData ? portalRoleLabel : candidateDisplayName}
          </span>
        </div>

        {portalData && (
          <div className="iv-header-center">
            <span className="iv-q-label">
              QUESTION {portalQIdx + 1} OF {totalQ}
            </span>
            {renderConstellation(false)}
          </div>
        )}

        {portalData && (
          <div className="iv-proctor-pill" role="status">
            <span className="iv-mint-dot" aria-hidden="true" />
            <span>
              Proctoring active · Tab switches {tabSwitches} · Drops {cameraDrops}
            </span>
          </div>
        )}
      </header>

      <main className="iv-main iv-live-main">
        <div className="iv-q-col">
          <div className="iv-q-meta-row">
            <span className="iv-skill-pill">{targetCompetency || 'technical'}</span>

            <div className="iv-speaking-status" aria-live="polite">
              <span className={`iv-ai-eq ${aiSpeaking ? 'speaking' : ''}`} aria-hidden="true">
                <i />
                <i />
                <i />
                <i />
              </span>
              <span>{aiSpeaking ? 'HireVision AI is speaking' : aiStatus}</span>
            </div>

            <button
              type="button"
              className="iv-btn-ghost iv-btn-replay"
              onClick={() => speakQuestion(question)}
            >
              Replay
            </button>
          </div>

          <h1 key={portalQIdx} className="iv-question-text">
            {question}
          </h1>

          <p className="iv-helper-text">
            Take your time. Record a camera answer, or switch to a written response.
          </p>
        </div>

        <div className="iv-cam-col">
          <div className="iv-cam-porthole-wrap">
            <div className="iv-cam-glow-ring" aria-hidden="true" />
            <div className="iv-cam-circle">
              <video
                ref={videoRef}
                autoPlay
                muted
                playsInline
                style={{ display: streamReady ? 'block' : 'none' }}
              />
              {!streamReady && (
                <p className="iv-cam-placeholder">Camera preview starts when enabled</p>
              )}
            </div>
            <div className="iv-cam-chip" role="status">
              <span
                className={streamReady ? 'iv-mint-dot' : 'iv-status-dot waiting'}
                aria-hidden="true"
              />
              <span>{streamReady ? 'Camera ready' : 'Camera standby'}</span>
            </div>
          </div>

          <div
            className={`iv-voice-bars ${!streamReady && !recording ? 'idle' : ''}`}
            aria-hidden="true"
          >
            {Array.from({ length: VOICE_BAR_COUNT }, (_, i) => (
              <span
                key={i}
                ref={(el) => {
                  vizBarRefs.current[i] = el;
                }}
                className="iv-voice-bar"
              />
            ))}
          </div>
        </div>
      </main>

      <footer className="iv-bottom-stage">
        {mode === 'cam' ? (
          <p className="iv-transcript-caption" aria-live="polite">
            {visibleTranscript || 'Your words will appear here as you speak…'}
          </p>
        ) : (
          <textarea
            className="iv-written-input"
            rows={3}
            value={writtenText}
            onChange={(e) => setWrittenText(e.target.value)}
            placeholder="Type your written response here…"
            aria-label="Written interview answer"
          />
        )}

        {activeError && (
          <div className="iv-error-pill" role="alert">
            {activeError}
          </div>
        )}

        <div className="iv-dock">
          {!isPortal && (
            <button type="button" className="iv-btn-ghost" onClick={onBack}>
              ← Convergence
            </button>
          )}

          {mode === 'cam' && !streamReady && !isPortal && (
            <button type="button" className="iv-btn-primary" onClick={enableCameraMic}>
              <span className="iv-rec-dot" aria-hidden="true" />
              <span>Enable camera</span>
            </button>
          )}

          {mode === 'cam' && (streamReady || isPortal) && (
            <button type="button" className="iv-btn-primary" onClick={toggleRecording}>
              <span
                className={`iv-rec-dot ${recording ? 'recording' : ''}`}
                aria-hidden="true"
              />
              <span>{recording ? 'Stop' : 'Start recording'}</span>
            </button>
          )}

          <span
            className="iv-timer"
            aria-label={mode === 'written' ? 'Written response elapsed time' : 'Recording elapsed time'}
          >
            {formatElapsed(elapsedSec)}
          </span>

          <button type="button" className="iv-btn-ghost" onClick={toggleWrittenMode}>
            {mode === 'cam' ? 'Type instead' : 'Use voice instead'}
          </button>

          <button
            type="button"
            className="iv-btn-secondary"
            disabled={submitting}
            onClick={handleAnalyzeClick}
          >
            {submitting
              ? 'Submitting…'
              : portalData && portalQIdx + 1 < totalQ
                ? 'Save & next question →'
                : portalData
                  ? 'Submit interview'
                  : 'Analyze & score answer →'}
          </button>
        </div>
      </footer>
    </div>
  );
};
