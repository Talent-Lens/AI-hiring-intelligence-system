import React, { useEffect, useRef, useState } from 'react';
import { CandidateRecord, PortalInterviewData } from '../../types/hiring';

interface SpeechRecognitionLike {
  continuous: boolean;
  interimResults: boolean;
  onresult: ((ev: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void) | null;
  start: () => void;
  stop: () => void;
}

interface StageInterviewProps {
  candidate: CandidateRecord;
  question: string;
  portalData: PortalInterviewData | null;
  portalQIdx: number;
  portalCompleted: boolean;
  submitting: boolean;
  error: string | null;
  micLevelRef: React.MutableRefObject<number>;
  onRecordingStateChange: (recording: boolean) => void;
  onSubmitSpoken: (transcript: string, audioBlob: Blob | null) => void;
  onSubmitWritten: (writtenText: string) => void;
  onPortalNextQuestion: (transcript: string, blob: Blob | null, isWritten: boolean) => void;
  onBack: () => void;
}

export const StageInterview: React.FC<StageInterviewProps> = ({
  candidate,
  question,
  portalData,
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
  const [mode, setMode] = useState<'cam' | 'written'>('cam');
  const [streamReady, setStreamReady] = useState(false);
  const [recording, setRecording] = useState(false);
  const [transcript, setTranscript] = useState('');
  const [writtenText, setWrittenText] = useState('');
  const [localError, setLocalError] = useState<string | null>(null);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const speechRef = useRef<SpeechRecognitionLike | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const meterRafRef = useRef<number>(0);

  const stopHardware = () => {
    cancelAnimationFrame(meterRafRef.current);
    micLevelRef.current = 0;
    if (speechRef.current) {
      try {
        speechRef.current.stop();
      } catch {
        // ignore stop errors when already inactive
      }
      speechRef.current = null;
    }
    if (recorderRef.current && recorderRef.current.state !== 'inactive') {
      recorderRef.current.stop();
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
  };

  useEffect(() => {
    return () => {
      stopHardware();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const enableCameraMic = async () => {
    setLocalError(null);
    try {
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
      audioCtxRef.current = ctx;

      const sample = () => {
        if (!streamRef.current) return;
        analyser.getByteTimeDomainData(buf);
        let sum = 0;
        for (let i = 0; i < buf.length; i++) {
          const d = buf[i] - 128;
          sum += d * d;
        }
        micLevelRef.current = Math.min(1, Math.sqrt(sum / buf.length) / 38);
        meterRafRef.current = requestAnimationFrame(sample);
      };
      meterRafRef.current = requestAnimationFrame(sample);
      setStreamReady(true);
    } catch (e) {
      setLocalError(
        `Camera/Microphone unavailable: ${e instanceof Error ? e.message : String(e)}`
      );
    }
  };

  const toggleRecording = () => {
    if (!recording) {
      chunksRef.current = [];
      setTranscript('');
      if (streamRef.current) {
        const mr = new MediaRecorder(streamRef.current);
        mr.ondataavailable = (ev) => {
          if (ev.data.size > 0) chunksRef.current.push(ev.data);
        };
        mr.start();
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
    } else {
      setRecording(false);
      onRecordingStateChange(false);
      if (recorderRef.current && recorderRef.current.state !== 'inactive') {
        recorderRef.current.stop();
      }
      if (speechRef.current) {
        try {
          speechRef.current.stop();
        } catch {
          // ignore
        }
      }
    }
  };

  const handleAnalyzeClick = () => {
    if (recording) toggleRecording();
    const blob = chunksRef.current.length
      ? new Blob(chunksRef.current, { type: 'audio/webm' })
      : null;

    if (portalData) {
      const answerText = mode === 'written' ? writtenText : transcript;
      onPortalNextQuestion(answerText, blob, mode === 'written');
      setTranscript('');
      setWrittenText('');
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
      onSubmitSpoken(transcript, blob);
    }
  };

  const totalQ = portalData?.questions.length || 1;
  const activeError = error || localError;

  return (
    <>
      <aside className="card" id="nocturne-side">
        <span className="badge">
          ✓ Proctoring Ready · {portalData ? portalData.candidate_name : candidate.name}
        </span>

        {portalCompleted ? (
          <div className="tools-well">
            <h2>Interview Submitted</h2>
            <p className="soft">
              Thank you for completing your responses. Your evaluator has received the encrypted
              submission.
            </p>
          </div>
        ) : (
          <>
            {portalData && (
              <div className="dim">
                Question {portalQIdx + 1} of {totalQ}
              </div>
            )}
            <p className="q">{question}</p>

            <div className="tabs">
              <button
                type="button"
                className={mode === 'cam' ? 'on' : ''}
                onClick={() => setMode('cam')}
              >
                Camera + Voice
              </button>
              <button
                type="button"
                className={mode === 'written' ? 'on' : ''}
                onClick={() => setMode('written')}
              >
                Written
              </button>
            </div>

            {mode === 'cam' ? (
              <>
                <div className="cam-box">
                  <video
                    ref={videoRef}
                    autoPlay
                    muted
                    playsInline
                    style={{ display: streamReady ? 'block' : 'none' }}
                  />
                  {!streamReady && (
                    <span className="dim">Camera preview starts when you enable stream</span>
                  )}
                </div>
                <div className="tr">
                  {transcript || 'Live transcript will appear here as you speak...'}
                </div>
              </>
            ) : (
              <textarea
                rows={7}
                value={writtenText}
                onChange={(e) => setWrittenText(e.target.value)}
                placeholder="Type your technical answer here..."
              />
            )}

            {activeError && <div className="err-box">{activeError}</div>}
          </>
        )}
      </aside>

      {!portalCompleted && (
        <div className="dock">
          <div className="dock-actions">
            {!portalData && (
              <button type="button" className="btn" onClick={onBack}>
                ← Pool Dial
              </button>
            )}
            {mode === 'cam' && !streamReady && (
              <button type="button" className="btn pill" onClick={enableCameraMic}>
                ● Enable Camera &amp; Mic
              </button>
            )}
            {mode === 'cam' && streamReady && (
              <button type="button" className="btn main" onClick={toggleRecording}>
                {recording ? '⏹ Stop Recording' : '● Start Recording'}
              </button>
            )}
          </div>

          <div className="dock-actions">
            <button
              type="button"
              className="btn main"
              disabled={submitting}
              onClick={handleAnalyzeClick}
            >
              {submitting
                ? 'Evaluating…'
                : portalData && portalQIdx + 1 < totalQ
                  ? 'Save & Next Question →'
                  : 'Analyze & Score Answer →'}
            </button>
          </div>
        </div>
      )}
    </>
  );
};
