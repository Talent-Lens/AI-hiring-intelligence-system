import React from 'react';
import { RankedCandidate } from '../../types/hiring';

interface StageConvergenceProps {
  ranked: RankedCandidate[];
  selectedIndex: number;
  weights: [number, number, number];
  compareTop2: boolean;
  onSelectCandidate: (index: number) => void;
  onWeightChange: (slot: 0 | 1 | 2, value: number) => void;
  onToggleCompare: () => void;
  onOpenInvite: () => void;
  onBack: () => void;
  onNext: () => void;
}

const WEIGHT_LABELS: readonly string[] = [
  'Meaning of work',
  'Skills with proof',
  'Years & recency',
];

export const StageConvergence: React.FC<StageConvergenceProps> = ({
  ranked,
  selectedIndex,
  weights,
  compareTop2,
  onSelectCandidate,
  onWeightChange,
  onToggleCompare,
  onOpenInvite,
  onBack,
  onNext,
}) => {
  const active = ranked.find((r) => r.index === selectedIndex) || ranked[0];
  const c = active?.candidate;

  return (
    <>
      <aside className="card" id="nocturne-side">
        <h2>Closest to the role</h2>

        <div className="rows">
          {ranked.map((o) => (
            <button
              type="button"
              key={o.candidate.candidate_id}
              className={`row ${o.index === selectedIndex ? 'on' : ''}`}
              onClick={() => onSelectCandidate(o.index)}
            >
              <span>{o.candidate.name}</span>
              <b>{Math.round(o.matchScore)}</b>
              <span className="bar">
                <i style={{ width: `${Math.min(100, o.matchScore)}%` }} />
              </span>
            </button>
          ))}
        </div>

        {c && (
          <div className="tools-well">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <strong>{c.name}</strong>
              <span className="dim">
                {c.experienceYears ? `${c.experienceYears.toFixed(1)} yrs` : 'Verified'}
              </span>
            </div>
            <div className="skills-wrap">
              {c.provenSkills.slice(0, 6).map((sk) => (
                <span className="skill-chip ok" key={sk}>
                  ✓ {sk}
                </span>
              ))}
              {c.missingSkills.slice(0, 3).map((sk) => (
                <span className="skill-chip miss" key={sk}>
                  ✕ {sk}
                </span>
              ))}
            </div>
            <p className="soft" style={{ fontSize: 13, lineHeight: 1.5 }}>
              {c.quote}
            </p>
          </div>
        )}

        {compareTop2 && ranked.length >= 2 && (
          <div className="tools-well">
            <div className="dim">
              {ranked[0].candidate.name.split(' ')[0]} vs{' '}
              {ranked[1].candidate.name.split(' ')[0]}
            </div>
            {(['Meaning', 'Proof', 'Experience'] as const).map((label, i) => (
              <div className="row" key={label}>
                <span>{label}</span>
                <b>
                  {Math.round(ranked[0].candidate.scores[i])} vs{' '}
                  {Math.round(ranked[1].candidate.scores[i])}
                </b>
              </div>
            ))}
          </div>
        )}
      </aside>

      <div className="dock">
        <div className="dock-grid">
          {WEIGHT_LABELS.map((label, idx) => {
            const slot = idx as 0 | 1 | 2;
            return (
              <label key={label}>
                <span>
                  {label}
                  <b>{weights[slot].toFixed(1)}×</b>
                </span>
                <input
                  type="range"
                  min={0.1}
                  max={1.5}
                  step={0.1}
                  value={weights[slot]}
                  onChange={(e) => onWeightChange(slot, Number(e.target.value))}
                />
              </label>
            );
          })}
        </div>

        <div className="dock-actions">
          <button type="button" className="btn" onClick={onBack}>
            ← Intake
          </button>
          <button
            type="button"
            className={`btn pill ${compareTop2 ? 'on-pill' : ''}`}
            onClick={onToggleCompare}
          >
            Compare Top 2
          </button>
          <button type="button" className="btn pill" onClick={onOpenInvite}>
            ✉ Send Invite
          </button>
          <button type="button" className="btn main" onClick={onNext}>
            Launch Live Interview →
          </button>
        </div>
      </div>
    </>
  );
};
