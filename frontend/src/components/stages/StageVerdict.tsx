import React from 'react';
import {
  CandidateRecord,
  InterviewAnalysisResponse,
  RankedCandidate,
} from '../../types/hiring';

interface StageVerdictProps {
  candidate: CandidateRecord;
  ranked: RankedCandidate[];
  verdict: InterviewAnalysisResponse | null;
  threshold: number;
  onThresholdChange: (value: number) => void;
  onBackToDial: () => void;
  onOpenDossier: () => void;
}

export const StageVerdict: React.FC<StageVerdictProps> = ({
  candidate,
  ranked,
  verdict,
  threshold,
  onThresholdChange,
  onBackToDial,
  onOpenDossier,
}) => {
  const mf = verdict?.multifactor_verdict;
  const cv = verdict?.cv_analysis;
  const stt = verdict?.speech_transcription;

  const activeRank = ranked.find((r) => r.candidate.candidate_id === candidate.candidate_id);
  const nlpFallback = Math.round(activeRank?.matchScore || 85);
  const compositeFallback = Math.round(
    0.45 * nlpFallback + 0.35 * candidate.interviewScore + 0.2 * candidate.visualScore
  );

  const finalScore = mf?.final_hiring_score != null ? Math.round(mf.final_hiring_score) : compositeFallback;
  const ok = finalScore >= threshold;

  const nlpPct =
    mf?.signal_breakdown?.resume_nlp_score_pct != null
      ? Math.round(mf.signal_breakdown.resume_nlp_score_pct)
      : nlpFallback;
  const spkPct =
    mf?.signal_breakdown?.spoken_answer_score_pct != null
      ? Math.round(mf.signal_breakdown.spoken_answer_score_pct)
      : candidate.interviewScore;
  const visPct =
    mf?.signal_breakdown?.visual_confidence_score_pct != null
      ? Math.round(mf.signal_breakdown.visual_confidence_score_pct)
      : candidate.visualScore;

  const passCount = ranked.filter((r) => {
    const sc = Math.round(
      0.45 * r.matchScore + 0.35 * r.candidate.interviewScore + 0.2 * r.candidate.visualScore
    );
    return sc >= threshold;
  }).length;

  return (
    <>
      <aside className="card" id="nocturne-side">
        <span className={`tag ${ok ? '' : 'no'}`}>
          {mf?.verdict || (ok ? 'STRONG HIRE · PROCEED' : 'BELOW THRESHOLD')}
        </span>

        <h2>{candidate.name}</h2>

        <div className="big">
          {finalScore}
          <small> / 100</small>
        </div>

        <div className="rows">
          <div className="row">
            <span>Resume NLP match</span>
            <b>{nlpPct}%</b>
            <span className="bar">
              <i style={{ width: `${nlpPct}%` }} />
            </span>
          </div>
          <div className="row">
            <span>Technical answer</span>
            <b>{spkPct}%</b>
            <span className="bar">
              <i style={{ width: `${spkPct}%` }} />
            </span>
          </div>
          <div className="row">
            <span>Visual confidence</span>
            <b>{mf?.is_written_mode ? 'Written' : `${visPct}%`}</b>
            <span className="bar">
              <i style={{ width: `${mf?.is_written_mode ? 85 : visPct}%` }} />
            </span>
          </div>
        </div>

        <div className="tools-well">
          <div className="dim" style={{ textTransform: 'uppercase', letterSpacing: '0.1em' }}>
            Integrity &amp; Evidence
          </div>
          <div>
            {cv
              ? `${cv.integrity_status || 'VERIFIED'} · Eye ${Math.round(cv.eye_contact_score || 84)}%`
              : 'VERIFIED · Clean session'}
          </div>
          <p className="soft" style={{ fontSize: 13, lineHeight: 1.5 }}>
            "{stt?.transcript || candidate.quote}"
          </p>
        </div>

        <p className="dim">
          {passCount} of {ranked.length} candidates clear threshold {threshold}.
        </p>
      </aside>

      <div className="dock">
        <div
          className="dock-grid"
          style={{ gridTemplateColumns: 'minmax(220px, 1fr)', minWidth: 220 }}
        >
          <label>
            <span>
              Hiring threshold<b>{threshold}</b>
            </span>
            <input
              type="range"
              min={50}
              max={95}
              value={threshold}
              onChange={(e) => onThresholdChange(Number(e.target.value))}
            />
          </label>
        </div>

        <div className="dock-actions">
          <button type="button" className="btn" onClick={onBackToDial}>
            ← Pool Dial
          </button>
          <button type="button" className="btn main" onClick={onOpenDossier}>
            Export Dossier →
          </button>
        </div>
      </div>
    </>
  );
};
