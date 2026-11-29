import React, { useEffect, useRef, useState } from 'react';

interface HowItWorksModalProps {
  open: boolean;
  onClose: () => void;
}

interface Chapter {
  id: number;
  startMs: number;
  endMs: number;
  shortTitle: string;
  badge: string;
  headline: string;
  caption: string;
}

const TOTAL_DURATION_MS = 38000;

const CHAPTERS: readonly Chapter[] = [
  {
    id: 0,
    startMs: 0,
    endMs: 6000,
    shortTitle: '1 · Intake',
    badge: 'STEP 01 · INTAKE',
    headline: 'Upload resumes & JD -> Click Analyze & rank',
    caption:
      'Add PDF/DOCX/TXT resumes and paste the job description. Resumes orbit the Intake eclipse until you click Analyze & rank resumes ->.',
  },
  {
    id: 1,
    startMs: 6000,
    endMs: 12000,
    shortTitle: '2 · Space Map',
    badge: 'STEP 02 · CONVERGENCE SPACE',
    headline: 'Explore ranked nodes around the role -> Click a candidate',
    caption:
      'Convergence renders the warped space, smooth fit glow, and four dotted rings (Strong 75+, Good 55-75, Possible 35-55, Weak 15-35). Click any node to inspect.',
  },
  {
    id: 2,
    startMs: 12000,
    endMs: 19000,
    shortTitle: '3 · NLP & Invite',
    badge: 'CONVERGENCE · NLP PROOF & INVITE',
    headline: 'Inspect NLP proof, Shortlist, add Notes -> Invite candidate',
    caption:
      'Clicking a candidate opens exact 55/20/15/10 score breakdown, verbatim verified quotes, Shortlist/Reject & persistent Notes, then Invite to interview emails a unique portal link.',
  },
  {
    id: 3,
    startMs: 19000,
    endMs: 26000,
    shortTitle: '4 · Interview',
    badge: 'CANDIDATE PORTAL · INTERVIEW STUDIO',
    headline: 'Candidate answers via Voice/Camera or Written mode',
    caption:
      'From the candidate end, /?interview=token opens the aurora interview studio: live mic/written timer, Whisper STT transcription, and full-.webm OpenCV proctoring (allows natural sideways gaze, flags 2nd face/phones).',
  },
  {
    id: 4,
    startMs: 26000,
    endMs: 32000,
    shortTitle: '5 · Verdict',
    badge: 'STEP 03 · VERDICT & THRESHOLD',
    headline: 'Slide Hiring threshold bar & inspect proctoring proof',
    caption:
      'Combined Resume (40%) + Answers (40%) + Visual (20%) lift candidates into glowing peach ridge peaks above your threshold bar (70 recommended), with verified CV proctoring reasons.',
  },
  {
    id: 5,
    startMs: 32000,
    endMs: 38000,
    shortTitle: '6 · Dossier',
    badge: 'VERDICT · EXPORT DOSSIER',
    headline: 'Review Q&A transcripts, Recruiter Notes & Export PDF',
    caption:
      'Open Export dossier -> for a printable hiring report containing signal bars, verbatim Q&A transcripts with WPM, CV proctoring summary, and your saved Recruiter Notes.',
  },
];

function formatClock(ms: number): string {
  const sec = Math.max(0, Math.floor(ms / 1000));
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${m}:${String(s).padStart(2, '0')}`;
}

function rrect(
  g: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
) {
  const rr = Math.min(r, w * 0.5, h * 0.5);
  g.beginPath();
  g.moveTo(x + rr, y);
  g.lineTo(x + w - rr, y);
  g.quadraticCurveTo(x + w, y, x + w, y + rr);
  g.lineTo(x + w, y + h - rr);
  g.quadraticCurveTo(x + w, y + h, x + w - rr, y + h);
  g.lineTo(x + rr, y + h);
  g.quadraticCurveTo(x, y + h, x, y + h - rr);
  g.lineTo(x, y + rr);
  g.quadraticCurveTo(x, y, x + rr, y);
  g.closePath();
}

const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
const clamp01 = (v: number) => Math.max(0, Math.min(1, v));
const smoothstep = (t: number) => {
  const x = clamp01(t);
  return x * x * (3 - 2 * x);
};

function drawCursor(g: CanvasRenderingContext2D, x: number, y: number, pressing: boolean) {
  g.save();
  if (pressing) {
    g.strokeStyle = 'rgba(255,255,255,0.65)';
    g.lineWidth = 1.5;
    g.beginPath();
    g.arc(x, y, 12, 0, Math.PI * 2);
    g.stroke();
  }
  g.fillStyle = '#ffffff';
  g.strokeStyle = '#0a0c14';
  g.lineWidth = 1.6;
  g.beginPath();
  g.moveTo(x, y);
  g.lineTo(x, y + 15);
  g.lineTo(x + 4.5, y + 11.5);
  g.lineTo(x + 8.5, y + 18);
  g.lineTo(x + 11, y + 16.5);
  g.lineTo(x + 7, y + 10);
  g.lineTo(x + 12, y + 9.5);
  g.closePath();
  g.fill();
  g.stroke();
  g.restore();
}

export const HowItWorksModal: React.FC<HowItWorksModalProps> = ({ open, onClose }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const prefersReduced =
    typeof window !== 'undefined' &&
    Boolean(window.matchMedia?.('(prefers-reduced-motion: reduce)').matches);

  const [playing, setPlaying] = useState(!prefersReduced);
  const [timeMs, setTimeMs] = useState(0);
  const [speed, setSpeed] = useState<1 | 1.25 | 1.5>(1);
  const [showCaptions, setShowCaptions] = useState(true);

  const playStateRef = useRef({ playing: !prefersReduced, timeMs: 0, speed: 1 });
  playStateRef.current = { playing, timeMs, speed };

  const activeChapter =
    CHAPTERS.find((ch) => timeMs >= ch.startMs && timeMs < ch.endMs) ||
    CHAPTERS[CHAPTERS.length - 1];

  useEffect(() => {
    if (open) {
      setTimeMs(0);
      setPlaying(!prefersReduced);
    }
  }, [open, prefersReduced]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onClose();
      } else if (e.key === ' ') {
        const tag = (e.target as HTMLElement)?.tagName;
        if (tag !== 'BUTTON' && tag !== 'INPUT') {
          e.preventDefault();
          setPlaying((p) => !p);
        }
      } else if (e.key === 'ArrowRight') {
        setTimeMs((cur) => {
          const idx = CHAPTERS.findIndex((c) => cur >= c.startMs && cur < c.endMs);
          const next = CHAPTERS[Math.min(CHAPTERS.length - 1, Math.max(0, idx) + 1)];
          return next.startMs + 40;
        });
      } else if (e.key === 'ArrowLeft') {
        setTimeMs((cur) => {
          const idx = CHAPTERS.findIndex((c) => cur >= c.startMs && cur < c.endMs);
          const prev = CHAPTERS[Math.max(0, (idx < 0 ? 0 : idx) - 1)];
          return prev.startMs + 40;
        });
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  useEffect(() => {
    if (!open) return;
    const cv = canvasRef.current;
    if (!cv) return;
    const g = cv.getContext('2d', { alpha: false });
    if (!g) return;

    const W = 960;
    const H = 540;
    const DPR = Math.min(window.devicePixelRatio || 1, 2);
    cv.width = W * DPR;
    cv.height = H * DPR;
    g.setTransform(DPR, 0, 0, DPR, 0, 0);

    let raf = 0;
    let lastTs = performance.now();

    const drawStageChrome = (activeNav: number | null, portalMode: boolean) => {
      if (portalMode) return;
      g.fillStyle = '#f4f0e8';
      g.font = '300 17px "Fraunces", Georgia, serif';
      g.textAlign = 'left';
      g.textBaseline = 'middle';
      g.fillText('HireVision', 26, 26);

      const pills = ['01 · Intake', '02 · Convergence', '03 · Verdict'];
      pills.forEach((lbl, idx) => {
        const px = W * 0.5 - 156 + idx * 108;
        const on = idx === activeNav;
        rrect(g, px, 14, 100, 24, 12);
        g.fillStyle = on
          ? idx === 0
            ? '#e0cfa6'
            : idx === 1
              ? '#7fd1c7'
              : '#eca77a'
          : 'rgba(255,255,255,0.06)';
        g.fill();
        g.font = '600 10.5px "Instrument Sans", sans-serif';
        g.fillStyle = on ? '#0e1018' : 'rgba(240,236,245,0.65)';
        g.textAlign = 'center';
        g.fillText(lbl, px + 50, 26);
      });
    };

    const drawConvergenceSpace = (
      cur: number,
      cx: number,
      cy: number,
      selectedAarav: boolean,
      weightShift: number
    ) => {
      // 1) Shaded glow circle behind grid & rings
      const bgR = 212;
      const bgGrad = g.createRadialGradient(cx, cy, 0, cx, cy, bgR);
      bgGrad.addColorStop(0, 'rgba(138,245,224,0.34)');
      bgGrad.addColorStop(0.28, 'rgba(111,221,208,0.22)');
      bgGrad.addColorStop(0.52, 'rgba(95,188,210,0.15)');
      bgGrad.addColorStop(0.76, 'rgba(106,147,210,0.09)');
      bgGrad.addColorStop(1, 'rgba(138,130,210,0)');
      g.fillStyle = bgGrad;
      g.beginPath();
      g.arc(cx, cy, bgR, 0, Math.PI * 2);
      g.fill();

      // 2) Warped subtle grid lines bending gently toward the role
      g.strokeStyle = 'rgba(140,130,216,0.16)';
      g.lineWidth = 1;
      for (let gx = 40; gx <= cx * 2 - 20; gx += 52) {
        g.beginPath();
        for (let gy = 55; gy <= H - 30; gy += 28) {
          const dx = cx - gx;
          const dy = cy - gy;
          const f = 1400 / (dx * dx + dy * dy + 2600);
          const wx = gx + dx * f * 0.45;
          const wy = gy + dy * f * 0.45;
          if (gy === 55) g.moveTo(wx, wy);
          else g.lineTo(wx, wy);
        }
        g.stroke();
      }
      for (let gy = 70; gy <= H - 30; gy += 48) {
        g.beginPath();
        for (let gx = 20; gx <= cx * 2 - 10; gx += 32) {
          const dx = cx - gx;
          const dy = cy - gy;
          const f = 1400 / (dx * dx + dy * dy + 2600);
          const wx = gx + dx * f * 0.45;
          const wy = gy + dy * f * 0.45;
          if (gx === 20) g.moveTo(wx, wy);
          else g.lineTo(wx, wy);
        }
        g.stroke();
      }

      // 3) Four dotted rings
      const rings = [
        { r: 58, lbl: 'STRONG FIT · 75+', c: '#aef4e6', a: 0.8 },
        { r: 102, lbl: 'GOOD · 55 to 75', c: '#94e0d6', a: 0.7 },
        { r: 146, lbl: 'POSSIBLE · 35 to 55', c: '#86cbd8', a: 0.6 },
        { r: 190, lbl: 'WEAK · 15 to 35', c: '#7db2d4', a: 0.5 },
      ];
      g.save();
      g.lineWidth = 2;
      g.lineCap = 'round';
      g.setLineDash([0.1, 7]);
      rings.forEach((rg) => {
        g.strokeStyle = rg.c;
        g.globalAlpha = rg.a;
        g.beginPath();
        g.arc(cx, cy, rg.r, 0, Math.PI * 2);
        g.stroke();
        g.fillStyle = rg.c;
        g.font = '500 9px "Instrument Sans", sans-serif';
        g.textAlign = 'left';
        g.fillText(rg.lbl, cx + 12, cy - rg.r + 11);
      });
      g.restore();

      // Role center glow
      const coreG = g.createRadialGradient(cx, cy, 0, cx, cy, 34);
      coreG.addColorStop(0, 'rgba(127,209,199,0.55)');
      coreG.addColorStop(1, 'transparent');
      g.fillStyle = coreG;
      g.beginPath();
      g.arc(cx, cy, 34, 0, 6.283);
      g.fill();
      g.fillStyle = '#ffffff';
      g.beginPath();
      g.arc(cx, cy, 4, 0, 6.283);
      g.fill();
      g.fillStyle = '#8fe0d6';
      g.font = '500 10.5px "Instrument Sans", sans-serif';
      g.textAlign = 'center';
      g.fillText('The role', cx, cy + 16);

      // Candidate nodes
      const aaravScore = Math.round(lerp(72, 82, weightShift));
      const nodes = [
        { id: 'aarav', rank: 1, name: 'Aarav Mehta', s: aaravScore, ang: 0.25 + cur * 0.00004 },
        { id: 'sneha', rank: 2, name: 'Sneha Nair', s: 65, ang: 2.38 + cur * 0.00003 },
        { id: 'rohan', rank: 3, name: 'Rohan Verma', s: 48, ang: -1.12 + cur * 0.000025 },
        { id: 'pranjal', rank: 4, name: 'Pranjal SDE', s: 37, ang: 1.56 + cur * 0.00002 },
      ];

      let aaravPos: [number, number] = [cx + 50, cy];

      nodes.forEach((nd) => {
        const r = Math.max(36, Math.min(202, 58 + ((75 - nd.s) / 20) * 44));
        const nx = cx + Math.cos(nd.ang) * r;
        const ny = cy + Math.sin(nd.ang) * r;
        if (nd.id === 'aarav') aaravPos = [nx, ny];
        const isSel = selectedAarav && nd.id === 'aarav';
        const col =
          nd.s >= 75 ? '#aef4e6' : nd.s >= 55 ? '#94e0d6' : nd.s >= 35 ? '#86cbd8' : '#7db2d4';

        if (isSel) {
          g.save();
          g.setLineDash([4, 5]);
          g.strokeStyle = 'rgba(127,209,199,0.72)';
          g.lineWidth = 1;
          g.beginPath();
          g.moveTo(cx, cy);
          g.lineTo(nx, ny);
          g.stroke();
          g.restore();

          g.fillStyle = 'rgba(174,244,230,0.18)';
          g.beginPath();
          g.arc(nx, ny, 21, 0, 6.283);
          g.fill();
          g.strokeStyle = '#bdf3ea';
          g.lineWidth = 1.5;
          g.beginPath();
          g.arc(nx, ny, 8, 0, 6.283);
          g.stroke();
          g.fillStyle = '#ffffff';
        } else {
          g.fillStyle = `${col}22`;
          g.beginPath();
          g.arc(nx, ny, 12, 0, 6.283);
          g.fill();
          g.fillStyle = col;
        }
        g.beginPath();
        g.arc(nx, ny, 4.5, 0, 6.283);
        g.fill();

        const lblTxt = `${nd.rank} · ${nd.name} ${nd.s}`;
        const pillW = lblTxt.length * 6.2 + 18;
        const flipLeft = nx < cx;
        const px = flipLeft ? nx - pillW - 10 : nx + 10;
        rrect(g, px, ny - 11, pillW, 22, 11);
        g.fillStyle = 'rgba(8,24,30,0.88)';
        g.fill();
        g.strokeStyle = isSel ? '#7fd1c7' : 'rgba(255,255,255,0.15)';
        g.lineWidth = 1;
        g.stroke();

        g.font = '600 10.5px "Instrument Sans", sans-serif';
        g.textAlign = 'left';
        g.fillStyle = '#eef6f5';
        g.fillText(`${nd.rank} · ${nd.name}`, px + 8, ny);
        g.fillStyle = col;
        g.textAlign = 'right';
        g.fillText(String(nd.s), px + pillW - 8, ny);
      });

      return aaravPos;
    };

    const drawScene = (nowMs: number) => {
      const dt = Math.min(80, Math.max(0, nowMs - lastTs));
      lastTs = nowMs;

      if (playStateRef.current.playing) {
        const nextMs =
          (playStateRef.current.timeMs + dt * playStateRef.current.speed) % TOTAL_DURATION_MS;
        playStateRef.current.timeMs = nextMs;
        setTimeMs(nextMs);
      }

      const cur = playStateRef.current.timeMs;
      const chap = CHAPTERS.find((c) => cur >= c.startMs && cur < c.endMs) || CHAPTERS[0];
      const elapsedInChap = cur - chap.startMs;
      const p = clamp01(elapsedInChap / (chap.endMs - chap.startMs));

      // Background gradient per stage
      if (chap.id === 0) {
        const bg = g.createRadialGradient(W * 0.38, H * 0.48, 20, W * 0.38, H * 0.48, W * 0.72);
        bg.addColorStop(0, '#1e1c3a');
        bg.addColorStop(0.55, '#0e0d1d');
        bg.addColorStop(1, '#06060c');
        g.fillStyle = bg;
      } else if (chap.id === 1 || chap.id === 2) {
        const bg = g.createRadialGradient(W * 0.38, H * 0.5, 20, W * 0.38, H * 0.5, W * 0.75);
        bg.addColorStop(0, '#0f2b31');
        bg.addColorStop(0.55, '#09151e');
        bg.addColorStop(1, '#05080d');
        g.fillStyle = bg;
      } else if (chap.id === 3) {
        const bg = g.createLinearGradient(0, 0, 0, H);
        bg.addColorStop(0, '#05060f');
        bg.addColorStop(0.55, '#171233');
        bg.addColorStop(1, '#0a0a14');
        g.fillStyle = bg;
      } else {
        const bg = g.createLinearGradient(0, 0, 0, H);
        bg.addColorStop(0, '#120d1f');
        bg.addColorStop(0.45, '#3a1d34');
        bg.addColorStop(0.65, '#7e4346');
        bg.addColorStop(0.67, '#0b0710');
        bg.addColorStop(1, '#0b0710');
        g.fillStyle = bg;
      }
      g.fillRect(0, 0, W, H);

      // Stars (Intake, Convergence, Interview)
      if (chap.id <= 3) {
        g.fillStyle = '#ece6da';
        for (let s = 0; s < 42; s++) {
          const sx = (s * 173 + 41) % W;
          const sy = (s * 97 + 23) % (H * 0.8);
          g.globalAlpha = (0.14 + (s % 4) * 0.08) * (chap.id === 3 ? 0.65 : 1);
          g.beginPath();
          g.arc(sx, sy, (s % 2) + 0.6, 0, 6.283);
          g.fill();
        }
        g.globalAlpha = 1;
      }

      // Smooth fade transition on scene entry
      const entryFade = smoothstep(elapsedInChap / 280);
      g.save();
      g.globalAlpha = entryFade;

      if (chap.id === 0) {
        // SCENE 1: STEP 01 INTAKE
        drawStageChrome(0, false);
        const cx = 278;
        const cy = 290;
        const R = 74;
        const pulse = 0.7 + 0.3 * Math.sin(cur * 0.004);

        const glowG = g.createRadialGradient(cx, cy, R * 0.4, cx, cy, R * 2.6);
        glowG.addColorStop(0, 'rgba(224,207,166,0.34)');
        glowG.addColorStop(0.5, 'rgba(120,134,184,0.2)');
        glowG.addColorStop(1, 'transparent');
        g.fillStyle = glowG;
        g.beginPath();
        g.arc(cx, cy, R * 2.6, 0, 6.283);
        g.fill();

        g.strokeStyle = '#e0cfa6';
        g.lineWidth = 1;
        g.globalAlpha = 0.22 * entryFade;
        g.beginPath();
        for (let i = 0; i < 64; i++) {
          const th = (i / 64) * 6.283;
          const len = R * (1.13 + 0.35 * Math.abs(Math.sin(i * 2.2 + cur * 0.001)) * pulse);
          g.moveTo(cx + Math.cos(th) * R * 1.04, cy + Math.sin(th) * R * 1.04);
          g.lineTo(cx + Math.cos(th) * len, cy + Math.sin(th) * len);
        }
        g.stroke();
        g.globalAlpha = entryFade;

        g.fillStyle = '#04040a';
        g.beginPath();
        g.arc(cx, cy, R, 0, 6.283);
        g.fill();
        g.strokeStyle = '#e0cfa6';
        g.lineWidth = 1.5;
        g.stroke();

        const beams = [
          ['Meaning of the work', -0.46],
          ['Skills with proof', 0],
          ['Dates that check out', 0.46],
        ] as const;
        beams.forEach(([txtLbl, ang]) => {
          const x0 = cx + Math.cos(ang) * R * 1.05;
          const y0 = cy + Math.sin(ang) * R * 1.05;
          const x1 = cx + Math.cos(ang) * R * 2.15;
          const y1 = cy + Math.sin(ang) * R * 2.15;
          g.strokeStyle = 'rgba(224,207,166,0.45)';
          g.lineWidth = 1.2;
          g.beginPath();
          g.moveTo(x0, y0);
          g.lineTo(x1, y1);
          g.stroke();
          g.fillStyle = '#ece6da';
          g.font = '11px "Instrument Sans", sans-serif';
          g.textAlign = 'left';
          g.fillText(txtLbl, x1 + 8, y1);
        });

        g.fillStyle = '#efeaf5';
        g.font = '300 24px "Fraunces", Georgia, serif';
        g.textAlign = 'left';
        g.fillText('Every resume, read with the same care.', 26, 78);

        const uploads = ['Aarav_Backend.pdf', 'Sneha_ML.pdf', 'Pranjal_SDE.pdf'];
        const count = Math.min(3, 1 + Math.floor(p * 3.1));
        for (let i = 0; i < count; i++) {
          const a = 2.1 + i * 0.65 - (p > 0.72 ? (p - 0.72) * 2.0 : 0);
          const dist = lerp(R * 2.35, R * 1.15, p > 0.72 ? (p - 0.72) * 3.2 : 0.2);
          const fx = cx + Math.cos(a) * dist;
          const fy = cy + Math.sin(a) * dist;
          g.fillStyle = '#ece6da';
          g.beginPath();
          g.arc(fx, fy, 2.3, 0, 6.283);
          g.fill();
          g.fillStyle = 'rgba(236,230,218,0.72)';
          g.font = '10.5px "Instrument Sans", sans-serif';
          g.fillText(uploads[i], fx + 7, fy);
        }

        // Right Screen candidates glass panel
        rrect(g, 598, 56, 330, 444, 22);
        g.fillStyle = 'rgba(14,13,32,0.86)';
        g.fill();
        g.strokeStyle = 'rgba(255,255,255,0.12)';
        g.stroke();
        g.fillStyle = '#e0cfa6';
        g.font = '600 10px "Instrument Sans", sans-serif';
        g.fillText('STEP 01 · INTAKE', 622, 86);
        g.fillStyle = '#efeaf5';
        g.font = '300 21px "Fraunces", Georgia, serif';
        g.fillText('Screen candidates', 622, 112);

        for (let i = 0; i < count; i++) {
          const ry = 140 + i * 38;
          rrect(g, 622, ry, 282, 30, 8);
          g.fillStyle = 'rgba(255,255,255,0.045)';
          g.fill();
          g.fillStyle = '#efeaf5';
          g.font = '500 11.5px "Instrument Sans", sans-serif';
          g.fillText(uploads[i], 634, ry + 15);
          g.fillStyle = '#8fe0b8';
          g.textAlign = 'right';
          g.fillText('● Ready', 894, ry + 15);
          g.textAlign = 'left';
        }

        rrect(g, 622, 270, 282, 128, 12);
        g.fillStyle = 'rgba(255,255,255,0.03)';
        g.fill();
        g.strokeStyle = 'rgba(255,255,255,0.1)';
        g.stroke();
        g.fillStyle = '#b9b2c9';
        g.font = '11px "Instrument Sans", sans-serif';
        g.fillText('Backend Engineer (Python, FastAPI,', 634, 294);
        g.fillText('PostgreSQL, Redis, Docker, Pytest)', 634, 312);
        g.fillStyle = '#8fe0b8';
        g.fillText('✓ 3 resumes   ✓ Job description added', 634, 378);

        const clicked = p > 0.68;
        rrect(g, 622, 424, 282, 44, 22);
        g.fillStyle = clicked ? '#f1e2c0' : '#e0cfa6';
        g.fill();
        g.fillStyle = '#181423';
        g.font = '600 13px "Instrument Sans", sans-serif';
        g.textAlign = 'center';
        g.fillText(clicked ? 'Ranking candidates…' : 'Analyze & rank resumes →', 763, 446);

        const curX = lerp(470, 763, smoothstep(p / 0.65));
        const curY = lerp(220, 446, smoothstep(p / 0.65));
        drawCursor(g, curX, curY, p > 0.66 && p < 0.82);
      } else if (chap.id === 1) {
        // SCENE 2: CONVERGENCE SPACE ANIMATION FIRST -> CLICK A POINT
        drawStageChrome(1, false);
        g.fillStyle = '#eef6f5';
        g.font = '300 24px "Fraunces", Georgia, serif';
        g.textAlign = 'left';
        g.fillText('See who sits closest to the role.', 26, 78);

        // Full left/center space without panel yet, matching real app before selecting a node
        const cx = W * 0.5;
        const cy = 296;
        const aaravPos = drawConvergenceSpace(cur, cx, cy, p > 0.78, 0);

        // Compare profiles preview card bottom-left
        rrect(g, 26, 404, 152, 110, 14);
        g.fillStyle = 'rgba(8,24,30,0.78)';
        g.fill();
        g.strokeStyle = 'rgba(255,255,255,0.12)';
        g.stroke();
        g.fillStyle = '#9cb8b5';
        g.font = '600 10px "Instrument Sans", sans-serif';
        g.fillText('Compare profiles', 40, 424);
        g.strokeStyle = 'rgba(127,209,199,0.5)';
        g.beginPath();
        g.moveTo(102, 438);
        g.lineTo(132, 468);
        g.lineTo(102, 496);
        g.lineTo(72, 468);
        g.closePath();
        g.stroke();

        // Empty selection prompt top-right before click
        if (p <= 0.78) {
          rrect(g, 616, 72, 312, 36, 18);
          g.fillStyle = 'rgba(8,24,30,0.82)';
          g.fill();
          g.strokeStyle = 'rgba(255,255,255,0.12)';
          g.stroke();
          g.fillStyle = '#b9d4d1';
          g.font = '11.5px "Instrument Sans", sans-serif';
          g.textAlign = 'center';
          g.fillText('Click any candidate node to inspect NLP fit', 772, 90);
        }

        // Bottom float dock
        rrect(g, 300, 480, 360, 40, 20);
        g.fillStyle = 'rgba(8,24,30,0.84)';
        g.fill();
        g.strokeStyle = 'rgba(255,255,255,0.12)';
        g.stroke();
        g.fillStyle = '#eef6f5';
        g.font = '500 11.5px "Instrument Sans", sans-serif';
        g.textAlign = 'center';
        g.fillText('← Intake     All candidates (4) ▾     Proceed to Verdict →', 480, 500);

        // Cursor moves smoothly to Aarav Mehta's node and clicks at p ~ 0.78
        const moveT = smoothstep(p / 0.75);
        const curX = lerp(310, aaravPos[0], moveT);
        const curY = lerp(190, aaravPos[1], moveT);
        drawCursor(g, curX, curY, p > 0.76 && p < 0.92);
      } else if (chap.id === 2) {
        // SCENE 3: CONVERGENCE SELECTED NODE -> NLP RESULTS PANEL -> SHORTLIST/NOTES -> INVITE POPUP
        drawStageChrome(1, false);
        g.fillStyle = '#eef6f5';
        g.font = '300 22px "Fraunces", Georgia, serif';
        g.textAlign = 'left';
        g.fillText('See who sits closest to the role.', 26, 76);

        const weightShift = p > 0.12 && p < 0.55 ? smoothstep((p - 0.12) / 0.35) : p >= 0.55 ? 1 : 0;
        drawConvergenceSpace(cur, 290, 294, true, weightShift);

        // Right-hand NLP Results Panel sliding in
        const panelSlide = smoothstep(p / 0.18);
        const px = lerp(960, 588, panelSlide);
        rrect(g, px, 56, 344, 452, 22);
        g.fillStyle = 'rgba(8,24,30,0.9)';
        g.fill();
        g.strokeStyle = 'rgba(127,209,199,0.28)';
        g.stroke();

        const scShown = Math.round(lerp(72, 82, weightShift));
        g.fillStyle = '#eef6f5';
        g.font = '300 22px "Fraunces", Georgia, serif';
        g.textAlign = 'left';
        g.fillText(`Aarav Mehta · ${scShown}`, px + 22, 92);
        g.fillStyle = '#8fe0d6';
        g.font = '600 10.5px "Instrument Sans", sans-serif';
        g.fillText('ADVANCE · HIGH CONFIDENCE · STRONG MATCH', px + 22, 118);

        // Action row: Invite, Shortlist, Reject
        const invClick = p > 0.62;
        rrect(g, px + 22, 138, 134, 32, 16);
        g.fillStyle = invClick ? '#aef4e6' : '#7fd1c7';
        g.fill();
        g.fillStyle = '#071a1e';
        g.font = '600 11.5px "Instrument Sans", sans-serif';
        g.textAlign = 'center';
        g.fillText('Invite to interview', px + 89, 154);

        rrect(g, px + 164, 138, 80, 32, 16);
        g.fillStyle = 'rgba(127,209,199,0.22)';
        g.fill();
        g.fillStyle = '#8fe0d6';
        g.fillText('✓ Shortlisted', px + 204, 154);

        rrect(g, px + 252, 138, 66, 32, 16);
        g.fillStyle = 'rgba(240,138,162,0.14)';
        g.fill();
        g.fillStyle = '#f08aa2';
        g.fillText('Reject', px + 285, 154);

        // NLP Score breakdown + Verbatim quote evidence
        g.textAlign = 'left';
        g.fillStyle = '#eef6f5';
        g.font = '600 11.5px "Instrument Sans", sans-serif';
        g.fillText('How the score is built (55 / 20 / 15 / 10)', px + 22, 198);

        const bars = [
          { lbl: 'Coverage 55%', pct: 0.86, c: '#7fd1c7' },
          { lbl: 'Depth & quality 20%', pct: 0.82, c: '#5fb0d8' },
          { lbl: 'Level fit 15%', pct: 0.85, c: '#8c82d8' },
          { lbl: 'Experience 10%', pct: 0.74, c: '#e8a06a' },
        ];
        bars.forEach((b, bi) => {
          const by = 220 + bi * 24;
          g.fillStyle = '#b9d4d1';
          g.font = '11px "Instrument Sans", sans-serif';
          g.fillText(b.lbl, px + 22, by);
          rrect(g, px + 150, by - 4, 168, 7, 3.5);
          g.fillStyle = 'rgba(255,255,255,0.08)';
          g.fill();
          rrect(g, px + 150, by - 4, 168 * b.pct, 7, 3.5);
          g.fillStyle = b.c;
          g.fill();
        });

        // Evidence proof box
        rrect(g, px + 22, 322, 298, 86, 12);
        g.fillStyle = 'rgba(255,255,255,0.04)';
        g.fill();
        g.fillStyle = '#8fe0b8';
        g.font = '600 10.5px "Instrument Sans", sans-serif';
        g.fillText('✓ Verbatim verified · FastAPI & PostgreSQL', px + 34, 342);
        g.fillStyle = '#dcebeb';
        g.font = 'italic 11px "Instrument Sans", sans-serif';
        g.fillText('“Built resilient FastAPI streaming backends', px + 34, 364);
        g.fillText('backed by Postgres indexes.” (Alias resolved)', px + 34, 382);

        // Recruiter note preview
        g.fillStyle = '#9cb8b5';
        g.font = '11px "Instrument Sans", sans-serif';
        g.fillText('Note saved: “Probe Redis lock design in interview.”', px + 22, 434);

        // Invite modal popup when cursor clicks Invite to interview
        if (p > 0.65) {
          const popScale = smoothstep((p - 0.65) / 0.15);
          g.save();
          g.globalAlpha = popScale * entryFade;
          rrect(g, 240, 145, 480, 245, 22);
          g.fillStyle = 'rgba(10,20,26,0.96)';
          g.fill();
          g.strokeStyle = '#7fd1c7';
          g.lineWidth = 1.5;
          g.stroke();
          g.fillStyle = '#eef6f5';
          g.font = '300 20px "Fraunces", Georgia, serif';
          g.fillText('Send Async AI Interview', 268, 184);
          g.fillStyle = '#8fe0b8';
          g.font = '600 12.5px "Instrument Sans", sans-serif';
          g.fillText('✓ Email sent to aarav@example.com (Resend/Brevo HTTPS)', 268, 224);
          rrect(g, 268, 250, 424, 38, 10);
          g.fillStyle = 'rgba(255,255,255,0.05)';
          g.fill();
          g.fillStyle = '#aef4e6';
          g.font = '12px "Instrument Sans", sans-serif';
          g.fillText('https://hirevision.app/?interview=66868b75907a4c94', 282, 269);
          g.fillStyle = '#b9d4d1';
          g.fillText('Convergence notes carried into Verdict & Dossier automatically.', 268, 316);
          g.restore();
        }

        const curX = lerp(650, px + 89, smoothstep((p - 0.35) / 0.25));
        const curY = lerp(230, 154, smoothstep((p - 0.35) / 0.25));
        drawCursor(g, curX, curY, p > 0.60 && p < 0.70);
      } else if (chap.id === 3) {
        // SCENE 4: EXACT INTERVIEW PORTAL ANIMATION (drawStage2 aurora + StageInterview layout!)
        drawStageChrome(null, true);
        const P = ['#a592d0', '#72c6ab', '#d79a78'];
        const e = 0.55 + 0.35 * Math.sin(cur * 0.004);
        const base = H * 0.62;

        // Moon glow & moon dot (exact drawStage2 top-right moon)
        const mG = g.createRadialGradient(W * 0.78, H * 0.22, 0, W * 0.78, H * 0.22, 68);
        mG.addColorStop(0, 'rgba(236,230,218,0.35)');
        mG.addColorStop(1, 'transparent');
        g.fillStyle = mG;
        g.beginPath();
        g.arc(W * 0.78, H * 0.22, 68, 0, 6.283);
        g.fill();
        g.fillStyle = 'rgba(243,238,228,0.88)';
        g.beginPath();
        g.arc(W * 0.78, H * 0.22, 14, 0, 6.283);
        g.fill();

        // 3 additive aurora curtains (exact drawStage2 equations)
        g.save();
        g.globalCompositeOperation = 'lighter';
        for (let k = 0; k < 3; k++) {
          const by = base - k * H * 0.055;
          const gr = g.createLinearGradient(0, by - H * 0.34, 0, by);
          gr.addColorStop(0, 'transparent');
          gr.addColorStop(1, P[k]);
          g.fillStyle = gr;
          g.globalAlpha = (0.16 + 0.09 * e) * entryFade;
          g.beginPath();
          g.moveTo(0, by);
          for (let x = 0; x <= W; x += 14) {
            const n = 0.5 + 0.5 * Math.sin(x * 0.006 * (1 + k * 0.4) + cur * 0.0005 * (k + 1));
            const n2 = Math.sin(x * 0.017 - cur * 0.0011 + k) * 0.5 + 0.5;
            const h = H * (0.06 + 0.19 * n * n2 * e * (1 + k * 0.14));
            const w = Math.sin(x * 0.004 + cur * 0.0004 + k * 2) * H * 0.035;
            g.lineTo(x, by - h + w);
          }
          g.lineTo(W, by);
          g.closePath();
          g.fill();
        }
        g.restore();

        // Two dark mountain ridges (#05050b)
        g.fillStyle = '#05050b';
        for (let l = 0; l < 2; l++) {
          g.beginPath();
          g.moveTo(0, H);
          for (let x = 0; x <= W; x += 16) {
            g.lineTo(
              x,
              base +
              H * (0.06 + l * 0.06) +
              Math.sin(x * 0.004 + l * 3) * H * 0.03 +
              Math.sin(x * 0.013 + l) * H * 0.012
            );
          }
          g.lineTo(W, H);
          g.fill();
        }

        // Top StageInterview pills (Competency pill + status + Replay)
        rrect(g, 38, 28, 200, 26, 13);
        g.fillStyle = 'rgba(185,164,236,0.22)';
        g.fill();
        g.fillStyle = '#e8e0fa';
        g.font = '600 10.5px "Instrument Sans", sans-serif';
        g.textAlign = 'center';
        g.fillText('Role Execution & Problem Solving', 138, 41);

        g.textAlign = 'left';
        g.fillStyle = '#c4bfe0';
        g.font = '11.5px "Instrument Sans", sans-serif';
        g.fillText('||||  Your turn — start recording when ready', 252, 41);

        // Left Question Headline (exact StageInterview serif typography)
        g.fillStyle = '#f4f1fc';
        g.font = '300 28px "Fraunces", Georgia, serif';
        g.fillText('For Backend Engineer, imagine you', 38, 128);
        g.fillText('are handed an ambiguous, high-priority', 38, 162);
        g.fillText('deliverable with a tight deadline. How', 38, 196);
        g.fillText('do you scope, execute, and verify quality?', 38, 230);

        g.fillStyle = '#a9a4c4';
        g.font = '12px "Instrument Sans", sans-serif';
        g.fillText('Take your time. Record a camera answer, or switch to a written response.', 38, 268);

        // Right Circular Webcam preview + "Camera ready" + Vertical Audio Bars (exact Image 4!)
        const camX = 760;
        const camY = 186;
        g.save();
        g.fillStyle = 'rgba(28,24,48,0.85)';
        g.beginPath();
        g.arc(camX, camY, 96, 0, 6.283);
        g.fill();
        g.strokeStyle = 'rgba(185,164,236,0.45)';
        g.lineWidth = 2;
        g.stroke();

        // Candidate inside circular webcam glancing naturally
        const glance = Math.sin(cur * 0.0025) * 10;
        g.fillStyle = '#d7cfe8';
        g.beginPath();
        g.arc(camX + glance, camY - 18, 26, 0, 6.283);
        g.fill();
        g.beginPath();
        g.arc(camX, camY + 62, 46, Math.PI, 0);
        g.fill();

        // Green proctoring verification tag on camera
        rrect(g, camX - 54, camY + 66, 108, 22, 11);
        g.fillStyle = 'rgba(12,24,20,0.9)';
        g.fill();
        g.fillStyle = '#8be0b8';
        g.font = '600 10.5px "Instrument Sans", sans-serif';
        g.textAlign = 'center';
        g.fillText('● Camera ready', camX, camY + 77);
        g.restore();

        // 32 vertical audio spectrum bars below webcam circle
        for (let b = 0; b < 32; b++) {
          const bx = camX - 96 + b * 6.1;
          const bh = 6 + 18 * Math.abs(Math.sin(cur * 0.008 + b * 0.45)) * e;
          g.fillStyle = 'rgba(185,164,236,0.75)';
          g.fillRect(bx, camY + 122 - bh * 0.5, 2.5, bh);
        }

        // Proctoring integrity callout pill on bottom left
        rrect(g, 38, 314, 520, 66, 14);
        g.fillStyle = 'rgba(16,14,34,0.72)';
        g.fill();
        g.strokeStyle = 'rgba(139,224,184,0.3)';
        g.stroke();
        g.fillStyle = '#8be0b8';
        g.font = '600 11px "Instrument Sans", sans-serif';
        g.textAlign = 'left';
        g.fillText('CV PROCTORING + WHISPER STT ACTIVE ACROSS FULL RECORDING', 56, 336);
        g.fillStyle = '#d9d3eb';
        g.font = '11.5px "Instrument Sans", sans-serif';
        g.fillText('• Natural thinking glances stay VERIFIED   • 2nd face / phones / tab-switches flagged', 56, 358);

        // Bottom pill dock (exact Image 4 bottom capsule: Timer + Toggle + Submit)
        const sec = Math.floor(p * 18) + 1;
        rrect(g, 290, 446, 380, 50, 25);
        g.fillStyle = 'rgba(16,14,34,0.88)';
        g.fill();
        g.strokeStyle = 'rgba(255,255,255,0.14)';
        g.stroke();
        g.fillStyle = '#c4bfe0';
        g.font = '500 12.5px "Instrument Sans", sans-serif';
        g.textAlign = 'left';
        g.fillText(`00:${String(sec).padStart(2, '0')}`, 318, 471);

        rrect(g, 376, 455, 134, 32, 16);
        g.fillStyle = 'rgba(255,255,255,0.06)';
        g.fill();
        g.fillStyle = '#ece9f8';
        g.font = '500 11.5px "Instrument Sans", sans-serif';
        g.textAlign = 'center';
        g.fillText('Use written response', 443, 471);

        rrect(g, 520, 455, 136, 32, 16);
        g.fillStyle = p > 0.72 ? '#d7c8f8' : 'rgba(185,164,236,0.28)';
        g.fill();
        g.fillStyle = p > 0.72 ? '#14102e' : '#f4f1fc';
        g.font = '600 12px "Instrument Sans", sans-serif';
        g.fillText('Submit interview', 588, 471);
      } else if (chap.id === 4) {
        // SCENE 5: STEP 03 VERDICT & RIDGE TERRAIN + RIGHT VERDICT PANEL
        drawStageChrome(2, false);
        const thr = Math.round(lerp(62, 70, smoothstep(p / 0.65)));

        g.fillStyle = '#f0e8ee';
        g.font = '300 24px "Fraunces", Georgia, serif';
        g.textAlign = 'left';
        g.fillText('Decide where your bar sits.', 26, 78);

        g.fillStyle = '#f6c29a';
        g.font = '500 11px "Instrument Sans", sans-serif';
        g.fillText(`● 2 above   ● 2 below   ○ 0 pending`, 26, 102);

        const Z = 16;
        const X = 48;
        const T = 205;
        const SP = 185;
        const kScale = 2.05;
        const peaks = [
          { name: 'Aarav', s: 91, cx: 0.44, cz: 0.28 },
          { name: 'Sneha', s: 79, cx: 0.19, cz: 0.34 },
          { name: 'Rohan', s: 64, cx: 0.72, cz: 0.5 },
          { name: 'Kavya', s: 48, cx: 0.87, cz: 0.68 },
        ];
        const field = (x: number, z: number) => {
          let v = 6 + 2.5 * Math.sin(x * 8 + z * 5 + cur * 0.0005);
          peaks.forEach((pk) => {
            const dx = x - pk.cx;
            const dz = (z - pk.cz) * 0.8;
            v += (pk.s - 6) * Math.exp(-(dx * dx + dz * dz) / 0.022);
          });
          return v;
        };

        const sy = T + SP * 0.9 - ((thr - 50) / 45) * SP * 0.82;
        const sunG = g.createRadialGradient(300, sy, 0, 300, sy, 160);
        sunG.addColorStop(0, 'rgba(230,165,116,0.52)');
        sunG.addColorStop(1, 'transparent');
        g.fillStyle = sunG;
        g.beginPath();
        g.arc(300, sy, 160, 0, 6.283);
        g.fill();

        for (let j = 0; j < Z; j++) {
          const z = j / (Z - 1);
          const pts: [number, number, number][] = [];
          for (let i = 0; i <= X; i++) {
            const x = i / X;
            const v = field(x, z);
            pts.push([24 + x * 540, T + z * SP - v * kScale * (0.75 + 0.25 * z), v]);
          }
          g.beginPath();
          g.moveTo(24, 444);
          pts.forEach((pt) => g.lineTo(pt[0], pt[1]));
          g.lineTo(564, 444);
          g.closePath();
          g.fillStyle = '#0b0710';
          g.fill();

          g.lineWidth = 1.2;
          for (let i = 0; i < X; i++) {
            const hi = (pts[i][2] + pts[i + 1][2]) * 0.5 >= thr;
            g.strokeStyle = hi ? '#e6a574' : '#b86b86';
            g.globalAlpha = (hi ? 0.9 : 0.25 + z * 0.3) * entryFade;
            g.beginPath();
            g.moveTo(pts[i][0], pts[i][1]);
            g.lineTo(pts[i + 1][0], pts[i + 1][1]);
            g.stroke();
          }
        }
        g.globalAlpha = entryFade;

        peaks.forEach((pk) => {
          const px = 24 + pk.cx * 540;
          const py = T + pk.cz * SP - field(pk.cx, pk.cz) * kScale * (0.75 + 0.25 * pk.cz) - 12;
          const above = pk.s >= thr;
          g.fillStyle = above ? '#f6dcc0' : '#a9a0b4';
          g.font = '600 11px "Instrument Sans", sans-serif';
          g.textAlign = 'center';
          g.fillText(`${pk.name} ${pk.s}`, px, py);
        });

        // Bottom threshold dock
        rrect(g, 24, 454, 540, 50, 16);
        g.fillStyle = 'rgba(18,12,22,0.88)';
        g.fill();
        g.strokeStyle = 'rgba(255,255,255,0.12)';
        g.stroke();
        g.textAlign = 'left';
        g.fillStyle = '#f0e8ee';
        g.font = '600 11.5px "Instrument Sans", sans-serif';
        g.fillText(`Hiring threshold: ${thr}`, 42, 479);
        g.fillStyle = '#eca77a';
        const sliderX = 185 + 150 * ((thr - 50) / 45);
        g.fillRect(185, 476, sliderX - 185, 5);

        rrect(g, 412, 464, 136, 30, 15);
        g.fillStyle = p > 0.74 ? '#f6c29a' : '#eca77a';
        g.fill();
        g.fillStyle = '#170f1b';
        g.font = '600 11.5px "Instrument Sans", sans-serif';
        g.textAlign = 'center';
        g.fillText('Export dossier →', 480, 479);

        // Right Verdict Panel
        rrect(g, 588, 56, 344, 448, 22);
        g.fillStyle = 'rgba(18,12,22,0.9)';
        g.fill();
        g.strokeStyle = 'rgba(236,167,122,0.3)';
        g.stroke();
        g.textAlign = 'left';
        g.fillStyle = '#f6c29a';
        g.font = '600 10px "Instrument Sans", sans-serif';
        g.fillText('VIEWING · VERDICT', 612, 84);
        g.fillStyle = '#f0e8ee';
        g.font = '300 22px "Fraunces", Georgia, serif';
        g.fillText('Aarav Mehta · 91 / 100', 612, 112);

        const sigs = [
          { lbl: 'Resume match (40%)', v: '89%' },
          { lbl: 'Spoken answers (40%)', v: '91%' },
          { lbl: 'Visual confidence (20%)', v: '92%' },
        ];
        sigs.forEach((sg, si) => {
          const sy2 = 152 + si * 36;
          g.fillStyle = '#d4c8d4';
          g.font = '11.5px "Instrument Sans", sans-serif';
          g.fillText(sg.lbl, 612, sy2);
          g.textAlign = 'right';
          g.fillStyle = '#f6c29a';
          g.fillText(sg.v, 906, sy2);
          g.textAlign = 'left';
          rrect(g, 612, sy2 + 8, 294, 6, 3);
          g.fillStyle = 'rgba(255,255,255,0.08)';
          g.fill();
          rrect(g, 612, sy2 + 8, 294 * (parseInt(sg.v, 10) / 100), 6, 3);
          g.fillStyle = '#eca77a';
          g.fill();
        });

        rrect(g, 612, 272, 294, 48, 12);
        g.fillStyle = 'rgba(16,48,36,0.45)';
        g.fill();
        g.fillStyle = '#8be0b8';
        g.font = '600 11px "Instrument Sans", sans-serif';
        g.fillText('✓ Verified Session · 100% single face · 0 tab switches', 624, 296);

        g.fillStyle = '#c8bec9';
        g.font = '11.5px "Instrument Sans", sans-serif';
        g.fillText('Note: “Top distributed systems depth; fast-track.”', 612, 352);

        const curX = lerp(sliderX, 480, smoothstep((p - 0.65) / 0.22));
        const curY = lerp(479, 479, smoothstep((p - 0.65) / 0.22));
        drawCursor(g, curX, curY, p > 0.85);
      } else {
        // SCENE 6: FULL PRINTABLE CANDIDATE DOSSIER VIEW
        drawStageChrome(2, false);
        rrect(g, 42, 56, 876, 452, 20);
        g.fillStyle = 'rgba(16,11,21,0.94)';
        g.fill();
        g.strokeStyle = 'rgba(236,167,122,0.35)';
        g.stroke();

        g.textAlign = 'left';
        g.fillStyle = '#f6c29a';
        g.font = '600 10.5px "Instrument Sans", sans-serif';
        g.fillText('CANDIDATE DOSSIER · SOFTWARE DEVELOPMENT ENGINEER', 74, 92);
        g.fillStyle = '#f0e8ee';
        g.font = '300 28px "Fraunces", Georgia, serif';
        g.fillText('Aarav Mehta', 74, 126);

        rrect(g, 74, 146, 118, 24, 12);
        g.fillStyle = 'rgba(16,48,36,0.6)';
        g.fill();
        g.fillStyle = '#8be0b8';
        g.font = '600 10.5px "Instrument Sans", sans-serif';
        g.textAlign = 'center';
        g.fillText('STRONG HIRE · 91/100', 133, 158);

        // Download PDF button top-right
        rrect(g, 738, 84, 154, 34, 17);
        g.fillStyle = p > 0.55 ? '#f6c29a' : '#eca77a';
        g.fill();
        g.fillStyle = '#170f1b';
        g.font = '600 12px "Instrument Sans", sans-serif';
        g.fillText('Download PDF report', 815, 101);

        // Left Dossier Column: Signals + Verified Proctoring + Printable Recruiter Notes
        g.textAlign = 'left';
        rrect(g, 74, 196, 356, 286, 16);
        g.fillStyle = 'rgba(255,255,255,0.035)';
        g.fill();
        g.fillStyle = '#a99aa8';
        g.font = '600 10px "Instrument Sans", sans-serif';
        g.fillText('SCORE SIGNALS & PROCTORING', 94, 222);
        g.fillStyle = '#f0e8ee';
        g.font = '12px "Instrument Sans", sans-serif';
        g.fillText('Resume 89% (40%) · Spoken 91% (40%) · Visual 92% (20%)', 94, 250);
        g.fillStyle = '#8be0b8';
        g.fillText('✓ Verified: Clean session · 100% single face · 144 WPM', 94, 276);

        rrect(g, 94, 306, 316, 152, 12);
        g.fillStyle = 'rgba(236,167,122,0.08)';
        g.fill();
        g.strokeStyle = 'rgba(236,167,122,0.35)';
        g.stroke();
        g.fillStyle = '#f6c29a';
        g.font = '600 10.5px "Instrument Sans", sans-serif';
        g.fillText('RECRUITER ASSESSMENT & NOTES (INCLUDED IN PDF)', 110, 328);
        g.fillStyle = '#f0e8ee';
        g.font = '12px "Instrument Sans", sans-serif';
        g.fillText('Decision: SHORTLIST', 110, 356);
        g.fillText('Pre-Interview: “Probe Redis lock design.”', 110, 380);
        g.fillText('Verdict Note: “Top systems depth; fast-track.”', 110, 404);

        // Right Dossier Column: Q&A + Whisper STT Transcript
        rrect(g, 452, 196, 440, 286, 16);
        g.fillStyle = 'rgba(255,255,255,0.035)';
        g.fill();
        g.fillStyle = '#a99aa8';
        g.font = '600 10px "Instrument Sans", sans-serif';
        g.fillText('QUESTION BY QUESTION & WHISPER STT', 472, 222);
        g.fillStyle = '#f6c29a';
        g.font = '600 12px "Instrument Sans", sans-serif';
        g.fillText('Q1 · Distributed Systems & Caching (92% · Depth 4/4)', 472, 252);
        g.fillStyle = '#f0e8ee';
        g.font = 'italic 11.5px "Instrument Sans", sans-serif';
        g.fillText('“Implemented Redis SET NX EX locks with TTLs and', 472, 278);
        g.fillText('PostgreSQL idempotency keys under concurrency.”', 472, 296);

        g.fillStyle = '#f6c29a';
        g.font = '600 12px "Instrument Sans", sans-serif';
        g.fillText('Q2 · FastAPI & Database Performance (90% · Depth 4/4)', 472, 344);
        g.fillStyle = '#f0e8ee';
        g.font = 'italic 11.5px "Instrument Sans", sans-serif';
        g.fillText('“Replaced N+1 queries with batched joins and partial', 472, 370);
        g.fillText('indexes, cutting p95 latency from 420ms to 38ms.”', 472, 388);

        drawCursor(g, lerp(620, 815, smoothstep(p / 0.55)), lerp(260, 101, smoothstep(p / 0.55)), p > 0.58 && p < 0.72);
      }
      g.restore();

      raf = requestAnimationFrame(drawScene);
    };

    raf = requestAnimationFrame(drawScene);
    return () => cancelAnimationFrame(raf);
  }, [open]);

  if (!open) return null;

  const progressPct = (timeMs / TOTAL_DURATION_MS) * 100;

  return (
    <div
      className="modal-bg"
      role="dialog"
      aria-modal="true"
      aria-label="How HireVision works interactive video walkthrough"
      onClick={(e) => e.target === e.currentTarget && onClose()}
    >
      <div className="modal-panel how-modal-panel dark-scroll">
        <div className="how-head">
          <div>
            <div className="how-eyebrow">{activeChapter.badge}</div>
            <h2 className="how-title">How HireVision Works — End-to-End Demo</h2>
          </div>
          <button
            type="button"
            className="btn"
            style={{ padding: '6px 13px' }}
            aria-label="Close How It Works"
            onClick={onClose}
          >
            ✕
          </button>
        </div>

        {/* Clean 16:9 viewport-fitted player box with unobstructed controls underneath */}
        <div className="how-player-wrap">
          <div className="how-video-box">
            <canvas
              ref={canvasRef}
              className="how-video-canvas"
              onClick={() => setPlaying((p) => !p)}
            />
            {!playing && (
              <button
                type="button"
                className="how-center-play"
                aria-label="Play walkthrough video"
                onClick={() => setPlaying(true)}
              >
                ▶
              </button>
            )}
          </div>

          <div className="how-controls">
            <button
              type="button"
              className="how-ctrl-btn"
              aria-label={playing ? 'Pause walkthrough' : 'Play walkthrough'}
              onClick={() => setPlaying((p) => !p)}
            >
              {playing ? '❚❚' : '▶'}
            </button>
            <button
              type="button"
              className="how-ctrl-btn"
              aria-label="Restart walkthrough"
              title="Restart from 0:00"
              onClick={() => {
                setTimeMs(0);
                setPlaying(true);
              }}
            >
              ↺
            </button>
            <span className="how-time">
              {formatClock(timeMs)} / {formatClock(TOTAL_DURATION_MS)}
            </span>

            <input
              type="range"
              className="how-scrubber"
              aria-label="Walkthrough timeline"
              min={0}
              max={TOTAL_DURATION_MS - 1}
              step={50}
              value={Math.round(timeMs)}
              style={{ ['--pct' as string]: `${progressPct}%` }}
              onChange={(e) => setTimeMs(Number(e.target.value))}
            />

            <button
              type="button"
              className={`how-ctrl-pill ${showCaptions ? 'on' : ''}`}
              aria-pressed={showCaptions}
              onClick={() => setShowCaptions((c) => !c)}
            >
              CC
            </button>
            <button
              type="button"
              className="how-ctrl-pill"
              title="Playback speed"
              onClick={() =>
                setSpeed((sp) => (sp === 1 ? 1.25 : sp === 1.25 ? 1.5 : 1))
              }
            >
              {speed}x
            </button>
          </div>
        </div>

        {/* Dedicated non-overlapping caption bar below the player */}
        {showCaptions && (
          <div className="how-caption-bar" aria-live="polite">
            <strong>{activeChapter.headline}:</strong> {activeChapter.caption}
          </div>
        )}

        {/* Clickable 6-stage chronological chapter bar */}
        <div className="how-chapters" role="tablist" aria-label="Walkthrough chapters">
          {CHAPTERS.map((ch) => {
            const isCurrent = ch.id === activeChapter.id;
            return (
              <button
                key={ch.id}
                type="button"
                role="tab"
                aria-selected={isCurrent}
                className={`how-chapter-btn ${isCurrent ? 'active' : ''}`}
                onClick={() => {
                  setTimeMs(ch.startMs + 40);
                  setPlaying(!prefersReduced);
                }}
              >
                <span className="how-ch-title">{ch.shortTitle}</span>
                <span className="how-ch-time">{formatClock(ch.startMs)}</span>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
};
