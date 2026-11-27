import React, { useRef, useState } from 'react';
import { SAMPLE_FILES } from '../../data/samples';

interface StageIntakeProps {
  files: File[];
  jobText: string;
  loading: boolean;
  error: string | null;
  onFilesChange: (files: File[]) => void;
  onJobTextChange: (text: string) => void;
  onScoreResumes: () => void;
}

export const StageIntake: React.FC<StageIntakeProps> = ({
  files,
  jobText,
  loading,
  error,
  onFilesChange,
  onJobTextChange,
  onScoreResumes,
}) => {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);

  return (
    <>
      <aside className="card" id="nocturne-side">
        <h2>Resume Pool</h2>
        <div
          className={`dropzone ${dragging ? 'drag' : ''}`}
          onClick={() => inputRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            if (e.dataTransfer.files.length) {
              onFilesChange(Array.from(e.dataTransfer.files));
            }
          }}
        >
          <input
            ref={inputRef}
            type="file"
            multiple
            accept=".pdf,.docx,.txt"
            style={{ display: 'none' }}
            onChange={(e) => onFilesChange(Array.from(e.target.files || []))}
          />
          <div style={{ fontWeight: 500 }}>Drop PDF, DOCX, or TXT resumes</div>
          <div className="dim" style={{ marginTop: 3 }}>
            or click to browse multiple files
          </div>
        </div>

        <label>
          <span>Target Role / Job Description</span>
          <textarea
            rows={4}
            value={jobText}
            onChange={(e) => onJobTextChange(e.target.value)}
            placeholder="Paste job description or required skills..."
          />
        </label>

        <div className="tools-well">
          <div className="rows">
            {files.length
              ? files.map((f) => (
                  <div className="row" key={`${f.name}-${f.size}`}>
                    <span>{f.name}</span>
                    <b style={{ color: 'var(--acc)' }}>
                      {Math.max(1, Math.round(f.size / 1024))} KB
                    </b>
                  </div>
                ))
              : SAMPLE_FILES.map((name) => (
                  <div className="row" key={name}>
                    <span>{name}</span>
                    <b style={{ color: 'var(--dim)' }}>Sample</b>
                  </div>
                ))}
          </div>
        </div>

        {error && <div className="err-box">{error}</div>}
      </aside>

      <div className="dock">
        <div className="dock-actions">
          <span className="soft">
            {files.length ? (
              <>
                <strong style={{ color: 'var(--moon)' }}>{files.length} file(s)</strong> ready to
                score
              </>
            ) : (
              'Upload resumes or explore sample pool'
            )}
          </span>
        </div>
        <div className="dock-actions">
          <button
            type="button"
            className="btn pill"
            onClick={() => inputRef.current?.click()}
          >
            + Select Files
          </button>
          <button
            type="button"
            className="btn main"
            disabled={loading}
            onClick={onScoreResumes}
          >
            {loading ? 'Scoring…' : 'Score & Rank Resumes →'}
          </button>
        </div>
      </div>
    </>
  );
};
