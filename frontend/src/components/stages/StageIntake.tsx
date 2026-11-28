import React, { useMemo, useRef, useState } from 'react';
import { ParseFailure } from '../../types/hiring';

const ALLOWED_EXTENSIONS = ['.pdf', '.docx', '.txt'] as const;
const NOISE_WORDS_RE = /^(?:hackerrank|resume|cv|final|updated|latest|draft|intern|internship|v\d+)$/i;
const TRAILING_ROLE_RE = /^(?:sde|engineer|developer)$/i;

interface StageIntakeProps {
  files: File[];
  jobText: string;
  loading: boolean;
  error: string | null;
  parseFailures: ParseFailure[];
  nodeRefs?: React.MutableRefObject<Record<number, HTMLDivElement | null>>;
  onFilesChange: (files: File[]) => void;
  onJobTextChange: (text: string) => void;
  onScoreResumes: () => void;
}

function getExtension(filename: string): string {
  const dot = filename.lastIndexOf('.');
  return dot >= 0 ? filename.slice(dot).toLowerCase() : '';
}

function getFileTypeBadge(filename: string): string {
  const ext = getExtension(filename);
  if (ext === '.pdf') return 'PDF';
  if (ext === '.docx' || ext === '.doc') return 'DOC';
  return 'TXT';
}

function formatFileSize(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

function toTitleWord(word: string): string {
  if (!word) return '';
  if (/^[A-Z]{2,5}$/.test(word)) return word;
  return word.charAt(0).toUpperCase() + word.slice(1).toLowerCase();
}

function extractReadableFileName(filename: string, idx: number): { base: string; dupTag: string | null } {
  const dupMatch = filename.match(/\((\d+)\)/);
  const dupTag = dupMatch ? dupMatch[1] : null;
  const cleaned = filename
    .replace(/\.(pdf|docx?|txt|rtf)$/i, '')
    .replace(/\s*\(\d+\)\s*/g, ' ')
    .replace(/[_-]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();

  const tokens = cleaned.split(' ').filter(Boolean);
  const kept = tokens.filter((tok, pos) => !(pos >= 1 && NOISE_WORDS_RE.test(tok)));
  while (kept.length >= 3 && TRAILING_ROLE_RE.test(kept[kept.length - 1])) {
    kept.pop();
  }
  const finalTokens = (kept.length ? kept : tokens).map(toTitleWord);
  const base = finalTokens.join(' ').trim() || `Candidate ${idx + 1}`;
  return { base, dupTag };
}

function detectRoleFromJd(jdText: string): string {
  const lines = jdText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  if (!lines.length) return '';
  const cleaned = lines[0]
    .replace(/^#+\s*/g, '')
    .replace(/^(?:job\s*description|role\s*title|role|position|title)\s*[:\-–]\s*/i, '')
    .replace(/\s+/g, ' ')
    .trim();
  if (!cleaned) return '';
  return cleaned.length > 56 ? `${cleaned.slice(0, 53).replace(/[,\s;:-]+$/, '')}…` : cleaned;
}

export const StageIntake: React.FC<StageIntakeProps> = ({
  files,
  jobText,
  loading,
  error,
  parseFailures,
  nodeRefs,
  onFilesChange,
  onJobTextChange,
  onScoreResumes,
}) => {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [uploadNotice, setUploadNotice] = useState<string | null>(null);

  const readableNames = useMemo(() => {
    const parsed = files.map((f, idx) => extractReadableFileName(f.name, idx));
    const counts = new Map<string, number>();
    parsed.forEach(({ base }) => {
      const k = base.toLowerCase();
      counts.set(k, (counts.get(k) || 0) + 1);
    });
    const seen = new Map<string, number>();
    const used = new Set<string>();
    return parsed.map(({ base, dupTag }) => {
      const k = base.toLowerCase();
      if ((counts.get(k) || 0) <= 1) return base;
      const occ = (seen.get(k) || 0) + 1;
      seen.set(k, occ);
      let label = dupTag ? `${base} (${dupTag})` : `${base} (${occ})`;
      if (used.has(label.toLowerCase())) label = `${base} (${occ})`;
      used.add(label.toLowerCase());
      return label;
    });
  }, [files]);

  const failureMap = useMemo(() => {
    const map = new Map<string, ParseFailure>();
    parseFailures.forEach((pf) => map.set(pf.filename, pf));
    return map;
  }, [parseFailures]);

  const addIncomingFiles = (incoming: FileList | File[]) => {
    if (loading) return;
    const list = Array.from(incoming);
    if (!list.length) return;

    const next = [...files];
    const rejected: string[] = [];
    const duplicates: string[] = [];
    const emptyFiles: string[] = [];

    for (const file of list) {
      const ext = getExtension(file.name);
      if (!ALLOWED_EXTENSIONS.includes(ext as (typeof ALLOWED_EXTENSIONS)[number])) {
        rejected.push(file.name);
        continue;
      }
      if (file.size === 0) {
        emptyFiles.push(file.name);
        continue;
      }
      const exists = next.some((f) => f.name === file.name && f.size === file.size);
      if (exists) {
        duplicates.push(file.name);
        continue;
      }
      next.push(file);
    }

    const notices: string[] = [];
    if (rejected.length) {
      notices.push(`Unsupported format (use PDF, DOCX, or TXT): ${rejected.join(', ')}`);
    }
    if (emptyFiles.length) {
      notices.push(`Empty file skipped: ${emptyFiles.join(', ')}`);
    }
    if (duplicates.length) {
      notices.push(`Duplicate file skipped: ${duplicates.join(', ')}`);
    }

    setUploadNotice(notices.length ? notices.join(' · ') : null);
    if (next.length !== files.length) {
      onFilesChange(next);
    }
  };

  const removeFileAt = (idx: number) => {
    if (loading) return;
    setUploadNotice(null);
    onFilesChange(files.filter((_, i) => i !== idx));
  };

  const clearAllFiles = () => {
    if (loading) return;
    setUploadNotice(null);
    onFilesChange([]);
  };

  const jdChars = jobText.trim().length;
  const jdComplete = jdChars >= 300;
  const detectedRole = useMemo(() => detectRoleFromJd(jobText), [jobText]);
  const hasFiles = files.length > 0;
  const hasJd = jdChars > 0;
  const canSubmit = hasFiles && hasJd;
  const missingTip = !hasFiles && !hasJd
    ? 'Add at least 1 resume and a job description to analyze'
    : !hasFiles
      ? 'Add at least 1 resume to analyze'
      : !hasJd
        ? 'Add a job description to analyze'
        : undefined;

  const orbitFiles = files.slice(0, 8);
  const extraCount = Math.max(0, files.length - 8);

  return (
    <>
      {/* Orbiting Resume Nodes synced around the eclipse */}
      <div
        className={`intake-nodes-layer ${loading ? 'analysing' : ''}`}
        aria-hidden="true"
      >
        {orbitFiles.map((f, idx) => (
          <div
            key={`${f.name}-${f.size}`}
            ref={(el) => {
              if (nodeRefs) nodeRefs.current[idx] = el;
            }}
            className="intake-node-anchor"
          >
            <div
              className="intake-node-float"
              style={{ animationDelay: `${(idx % 4) * -1.4}s` }}
            >
              <span className="intake-node-dot" />
              <span className="intake-node-lbl">{readableNames[idx]}</span>
            </div>
          </div>
        ))}
        {extraCount > 0 && (
          <div
            key="intake-extra-more"
            ref={(el) => {
              if (nodeRefs) nodeRefs.current[8] = el;
            }}
            className="intake-node-anchor"
          >
            <div className="intake-node-float" style={{ animationDelay: '-2.2s' }}>
              <span className="intake-node-dot" />
              <span className="intake-node-lbl intake-node-more">+{extraCount} more</span>
            </div>
          </div>
        )}
      </div>

      {/* Bottom-left informational step pills */}
      <div className="intake-steps-pills" aria-label="Workflow steps">
        <span className="intake-step-pill active">1 · Upload</span>
        <span className="intake-step-pill">2 · Rank and compare</span>
        <span className="intake-step-pill">3 · Invite to interview</span>
      </div>

      {/* Right Glass Intake Panel */}
      <aside className="card intake-card" id="nocturne-side">
        <div className="intake-head">
          <div>
            <div className="intake-eyebrow">Step 01 · Intake</div>
            <h2>Screen candidates</h2>
          </div>
          {hasFiles && (
            <button
              type="button"
              className="intake-clear-pill"
              disabled={loading}
              onClick={clearAllFiles}
            >
              Clear all
            </button>
          )}
        </div>

        <div className="intake-body">
          <div
            className={`dropzone intake-dropzone ${dragging ? 'drag' : ''}`}
            role="button"
            tabIndex={0}
            aria-label="Upload resumes: drop resumes here or click to browse PDF, DOCX, or TXT files"
            aria-disabled={loading}
            onClick={() => !loading && inputRef.current?.click()}
            onKeyDown={(e) => {
              if (!loading && (e.key === 'Enter' || e.key === ' ')) {
                e.preventDefault();
                inputRef.current?.click();
              }
            }}
            onDragOver={(e) => {
              e.preventDefault();
              if (!loading) setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              if (!loading && e.dataTransfer.files.length) {
                addIncomingFiles(e.dataTransfer.files);
              }
            }}
          >
            <input
              ref={inputRef}
              type="file"
              multiple
              accept=".pdf,.docx,.txt"
              disabled={loading}
              style={{ display: 'none' }}
              onChange={(e) => {
                if (e.target.files?.length) {
                  addIncomingFiles(e.target.files);
                }
                e.target.value = '';
              }}
            />
            <span className="intake-drop-icon" aria-hidden="true">
              ↑
            </span>
            <div className="intake-drop-copy">
              <div className="intake-drop-title">Drop resumes here or click to browse</div>
              <div className="intake-drop-sub">PDF or DOCX · add one or many</div>
            </div>
          </div>

          {hasFiles && (
            <div
              className="intake-queue dark-scroll"
              aria-live="polite"
              aria-label="Uploaded resumes"
            >
              {files.map((f, idx) => {
                const readable = readableNames[idx] || f.name;
                const fail = failureMap.get(f.name);
                return (
                  <div className="intake-file-row" key={`${f.name}-${f.size}`}>
                    <span className="intake-file-badge" aria-hidden="true">
                      {getFileTypeBadge(f.name)}
                    </span>
                    <div className="intake-file-info">
                      <div className="intake-file-name" title={readable}>
                        {readable}
                      </div>
                      <div className="intake-file-sub" title={f.name}>
                        {f.name} · {formatFileSize(f.size)}
                      </div>
                    </div>
                    <div className="intake-file-status">
                      {loading ? (
                        <span className="intake-status-reading">
                          <span className="intake-spinner" aria-hidden="true" />
                          Reading…
                        </span>
                      ) : fail ? (
                        <span className="intake-status-failed" title={fail.reason}>
                          Failed
                          <button
                            type="button"
                            className="intake-retry-inline"
                            onClick={onScoreResumes}
                          >
                            Retry
                          </button>
                        </span>
                      ) : (
                        <span className="intake-status-ready">
                          <i aria-hidden="true" />
                          Ready
                        </span>
                      )}
                    </div>
                    <button
                      type="button"
                      className="intake-remove-btn"
                      aria-label={`Remove ${readable}`}
                      title={`Remove ${f.name}`}
                      disabled={loading}
                      onClick={() => removeFileAt(idx)}
                    >
                      ✕
                    </button>
                  </div>
                );
              })}
            </div>
          )}

          <div className="intake-jd-block">
            <div className="intake-jd-head">
              <label htmlFor="intake-jd-input" className="intake-jd-label">
                Job description
              </label>
              <span
                className={`intake-jd-count ${jdComplete ? 'complete' : ''}`}
                aria-live="polite"
              >
                {jdComplete
                  ? `${jdChars.toLocaleString()} characters · looks complete`
                  : 'Add more detail for better ranking'}
              </span>
            </div>
            {detectedRole && (
              <div className="intake-role-line">
                Detected role: <span className="intake-role-val">{detectedRole}</span>
              </div>
            )}
            <textarea
              id="intake-jd-input"
              className="intake-jd dark-scroll"
              value={jobText}
              disabled={loading}
              onChange={(e) => onJobTextChange(e.target.value)}
              placeholder="Paste the full job description, required skills, and experience expectations..."
            />
          </div>
        </div>

        <div className="intake-footer">
          <div className="intake-checklist">
            <span className={hasFiles ? 'ok' : ''}>
              {hasFiles ? '✓' : '○'} {files.length} {files.length === 1 ? 'resume' : 'resumes'}
            </span>
            <span className={hasJd ? 'ok' : ''}>
              {hasJd ? '✓' : '○'} Job description added
            </span>
          </div>

          {uploadNotice && (
            <div className="warn-box" role="status" aria-live="polite">
              {uploadNotice}
            </div>
          )}

          {parseFailures.length > 0 && (
            <div className="warn-box" role="status" aria-live="polite">
              {parseFailures.length} file(s) skipped during parsing:{' '}
              {parseFailures.map((pf) => `${pf.filename} (${pf.reason})`).join('; ')}
            </div>
          )}

          {error && (
            <div className="intake-error-row" role="alert">
              <span>{error}</span>
              <button
                type="button"
                className="intake-error-retry"
                disabled={loading || !canSubmit}
                onClick={onScoreResumes}
              >
                Retry
              </button>
            </div>
          )}

          <button
            type="button"
            className="intake-submit-btn"
            disabled={loading || !canSubmit}
            title={missingTip}
            onClick={onScoreResumes}
          >
            {loading ? (
              <>
                <span className="intake-spinner intake-spinner-dark" aria-hidden="true" />
                Analysing…
              </>
            ) : (
              'Analyze & rank resumes →'
            )}
          </button>

          <p className="intake-helper-note">
            Takes about a minute. You review the ranking before anyone is invited.
          </p>
        </div>
      </aside>
    </>
  );
};
