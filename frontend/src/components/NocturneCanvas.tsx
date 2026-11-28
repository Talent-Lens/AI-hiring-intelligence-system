import React, { useEffect, useRef } from 'react';
import { STAGE_PALETTES } from '../data/samples';
import { RankedCandidate, StageIndex } from '../types/hiring';

export interface CanvasRenderState {
  stage: StageIndex;
  selectedIndex: number | null;
  ranked: RankedCandidate[];
  threshold: number;
  compareTop2: boolean;
  blindMode?: boolean;
  multiSelectedIndices?: number[];
  fileNames: string[];
  hasUploadedFiles?: boolean;
  scoringLoading?: boolean;
  recording: boolean;
  micLevelRef: React.MutableRefObject<number>;
}

interface NocturneCanvasProps {
  state: CanvasRenderState;
  onSelectCandidate: (index: number | null, shiftKey?: boolean) => void;
  stage0NodeRefs?: React.MutableRefObject<Record<number, HTMLDivElement | null>>;
  stage1NodeRefs?: React.MutableRefObject<Record<number, HTMLButtonElement | null>>;
}

const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

export const NocturneCanvas: React.FC<NocturneCanvasProps> = React.memo(
  ({ state, onSelectCandidate, stage0NodeRefs, stage1NodeRefs }) => {
    const canvasRef = useRef<HTMLCanvasElement | null>(null);
    const renderRef = useRef<CanvasRenderState>(state);
    const selectCbRef = useRef(onSelectCandidate);
    const stage0RefsObjRef = useRef(stage0NodeRefs);
    const nodeRefsObjRef = useRef(stage1NodeRefs);
    const prevStageRef = useRef<StageIndex>(state.stage);
    const prevSelectedRef = useRef<number | null>(state.selectedIndex);
    const nodePosRef = useRef<Record<number, [number, number]>>({});
    const intakeDriftRef = useRef<number>(0);

    renderRef.current = state;
    selectCbRef.current = onSelectCandidate;
    stage0RefsObjRef.current = stage0NodeRefs;
    nodeRefsObjRef.current = stage1NodeRefs;

    useEffect(() => {
      const cv = canvasRef.current;
      if (!cv) return;
      if (prevStageRef.current !== state.stage) {
        prevStageRef.current = state.stage;
        cv.style.transition = 'none';
        cv.style.opacity = '0';
        cv.style.transform = 'scale(1.04)';
        void cv.offsetWidth;
        cv.style.transition = '';
        cv.style.opacity = '1';
        cv.style.transform = 'none';
        window.dispatchEvent(new Event('resize'));
      }
    }, [state.stage]);

    useEffect(() => {
      if (prevSelectedRef.current !== state.selectedIndex) {
        prevSelectedRef.current = state.selectedIndex;
        const id = window.setTimeout(() => {
          window.dispatchEvent(new Event('resize'));
        }, 60);
        return () => window.clearTimeout(id);
      }
    }, [state.selectedIndex]);

    useEffect(() => {
      const cv = canvasRef.current;
      if (!cv) return;
      const g = cv.getContext('2d', { alpha: true });
      if (!g) return;

      let W = window.innerWidth;
      let H = window.innerHeight;
      let DPR = 1;
      let SX = 820;
      let CY = 320;
      let MOB = false;

      const stars = Array.from({ length: 80 }, () => ({
        x: Math.random(),
        y: Math.random(),
        r: Math.random() * 1.1 + 0.25,
        s: Math.random() * 1.8e-5 + 7e-6,
        a: Math.random() * 0.48 + 0.14,
      }));

      const mp = { x: 0.5, y: 0.5, tx: 0.5, ty: 0.5 };

      const resize = () => {
        DPR = Math.min(window.devicePixelRatio || 1, 1.5);
        W = cv.clientWidth || window.innerWidth;
        H = cv.clientHeight || window.innerHeight;
        cv.width = Math.round(W * DPR);
        cv.height = Math.round(H * DPR);
        g.setTransform(DPR, 0, 0, DPR, 0, 0);
        const isStage0 = renderRef.current.stage === 0;
        const isStage1 = renderRef.current.stage === 1;
        MOB = isStage0 || isStage1 ? window.innerWidth < 1100 : window.innerWidth < 900;
        const sideEl = document.getElementById('nocturne-side');
        const cw = MOB ? 0 : sideEl && sideEl.offsetWidth > 0 ? sideEl.offsetWidth + 36 : 0;
        SX = Math.max(360, W - cw);
        CY = isStage0
          ? MOB
            ? H * 0.52
            : H * 0.53
          : isStage1
            ? MOB
              ? sideEl && sideEl.offsetHeight > 140
                ? H * 0.34
                : H * 0.56
              : H * 0.51
            : MOB
              ? H * 0.52
              : H * 0.47;
        const overlayParent0 = stage0RefsObjRef.current?.current
          ? Object.values(stage0RefsObjRef.current.current).find(Boolean)?.parentElement
          : null;
        if (overlayParent0) {
          overlayParent0.style.top = MOB && isStage0 ? `${cv.offsetTop}px` : '0px';
        }
        const overlayParent = nodeRefsObjRef.current?.current
          ? Object.values(nodeRefsObjRef.current.current).find(Boolean)?.parentElement
          : null;
        if (overlayParent) {
          overlayParent.style.top = '0px';
        }
      };

      const ro = new ResizeObserver(resize);
      ro.observe(document.body);
      window.addEventListener('resize', resize);
      resize();

      const onPointerMove = (e: PointerEvent) => {
        mp.tx = e.clientX / Math.max(1, window.innerWidth);
        mp.ty = e.clientY / Math.max(1, window.innerHeight);
      };
      window.addEventListener('pointermove', onPointerMove, { passive: true });

      const txt = (
        s: string,
        x: number,
        y: number,
        opts: { f?: string; c?: string; a?: CanvasTextAlign } = {}
      ) => {
        g.font = opts.f || '13px "Instrument Sans", sans-serif';
        g.fillStyle = opts.c || '#aaa7b6';
        g.textAlign = opts.a || 'left';
        g.textBaseline = 'middle';
        g.fillText(s, x, y);
      };

      const dot = (x: number, y: number, r: number, c: string, a = 1) => {
        g.globalAlpha = a;
        g.fillStyle = c;
        g.beginPath();
        g.arc(x, y, r, 0, 6.283);
        g.fill();
        g.globalAlpha = 1;
      };

      const glow = (x: number, y: number, r: number, c: string, a = 1) => {
        g.globalAlpha = a;
        const q = g.createRadialGradient(x, y, 0, x, y, r);
        q.addColorStop(0, c);
        q.addColorStop(1, 'transparent');
        g.fillStyle = q;
        g.beginPath();
        g.arc(x, y, r, 0, 6.283);
        g.fill();
        g.globalAlpha = 1;
      };

      const ring = (x: number, y: number, r: number, c: string, w = 1, a = 1) => {
        g.globalAlpha = a;
        g.strokeStyle = c;
        g.lineWidth = w;
        g.beginPath();
        g.arc(x, y, r, 0, 6.283);
        g.stroke();
        g.globalAlpha = 1;
      };

      const drawStage0 = (t: number, s: CanvasRenderState) => {
        const [A, B] = STAGE_PALETTES[0];
        const prefersReduced =
          typeof window !== 'undefined' &&
          window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
        const isNarrow = W < 700;
        const cx = (isNarrow ? SX * 0.37 : SX * 0.49) + (mp.x - 0.5) * (prefersReduced ? 0 : 24);
        const cy = CY + (mp.y - 0.5) * (prefersReduced ? 0 : 16);
        const R = Math.min(SX, H) * (MOB ? (isNarrow ? 0.175 : 0.19) : 0.148);
        const isScoring = Boolean(s.scoringLoading);
        const hasUploads = Boolean(s.hasUploadedFiles && s.fileNames.length);
        const pulseSpeed = isScoring ? 0.0046 : 0.0012;
        const pulse = prefersReduced ? 0.85 : 0.6 + 0.4 * Math.sin(t * pulseSpeed);

        glow(cx, cy, R * (isScoring ? 3.5 : 3.2), B, (isScoring ? 0.46 : 0.34) * pulse);
        glow(cx, cy, R * 1.85, A, isScoring ? 0.58 : 0.44);

        g.lineWidth = 1;
        g.strokeStyle = A;
        g.globalAlpha = isScoring ? 0.36 : 0.22;
        g.beginPath();
        for (let i = 0; i < 84; i++) {
          const th = (i / 84) * 6.283;
          const wave = prefersReduced
            ? 0.25
            : Math.abs(Math.sin(i * 2.3 + t * (isScoring ? 0.0024 : 0.0007))) * pulse;
          const l = R * (1.12 + 0.42 * wave);
          g.moveTo(cx + Math.cos(th) * R * 1.03, cy + Math.sin(th) * R * 1.03);
          g.lineTo(cx + Math.cos(th) * l, cy + Math.sin(th) * l);
        }
        g.stroke();
        g.globalAlpha = 1;

        // Deep indigo radial disc fill (94% opacity so stars/sky show faintly through)
        const discGrad = g.createRadialGradient(
          cx,
          cy - R * 0.12,
          0,
          cx,
          cy - R * 0.12,
          R * 1.24
        );
        discGrad.addColorStop(0, '#1d1a46');
        discGrad.addColorStop(0.62, '#121030');
        discGrad.addColorStop(1, '#2b2347');
        g.save();
        g.globalAlpha = 0.94;
        g.fillStyle = discGrad;
        g.beginPath();
        g.arc(cx, cy, R, 0, Math.PI * 2);
        g.fill();

        // Limb glow on top (transparent at 70% -> rgba(232,216,180,.24) at 100%)
        g.globalAlpha = 1;
        const limbGrad = g.createRadialGradient(cx, cy, 0, cx, cy, R);
        limbGrad.addColorStop(0, 'transparent');
        limbGrad.addColorStop(0.7, 'transparent');
        limbGrad.addColorStop(1, 'rgba(232, 216, 180, 0.24)');
        g.fillStyle = limbGrad;
        g.beginPath();
        g.arc(cx, cy, R, 0, Math.PI * 2);
        g.fill();

        // 2px sand gradient rim (#f1e2c0 to #9c8a63)
        const rimGrad = g.createLinearGradient(cx - R, cy - R, cx + R, cy + R);
        rimGrad.addColorStop(0, '#f1e2c0');
        rimGrad.addColorStop(1, '#9c8a63');
        g.strokeStyle = rimGrad;
        g.lineWidth = 2;
        g.globalAlpha = 0.96;
        g.beginPath();
        g.arc(cx, cy, R, 0, Math.PI * 2);
        g.stroke();
        g.restore();

        if (isScoring) {
          ring(cx, cy, R * (1.18 + 0.08 * pulse), A, 1, 0.45);
          txt('Analysing…', cx, cy, {
            a: 'center',
            c: '#f1e2c0',
            f: '300 22px "Fraunces", Georgia, serif',
          });
        } else if (hasUploads) {
          const count = s.fileNames.length;
          txt(String(count), cx, cy - 11, {
            a: 'center',
            c: '#f1e2c0',
            f: '300 40px "Fraunces", Georgia, serif',
          });
          txt(count === 1 ? 'resume ready to read' : 'resumes ready to read', cx, cy + 20, {
            a: 'center',
            c: '#b9b2c9',
            f: '400 12.5px "Instrument Sans", sans-serif',
          });
        } else {
          txt('Add resumes to begin', cx, cy, {
            a: 'center',
            c: '#b9b2c9',
            f: '400 13px "Instrument Sans", sans-serif',
          });
        }

        // Subtle ambient dust particles around the disc (no overlapping filenames)
        const orbitSpeed = isScoring ? 0.00032 : 0.00011;
        if (!prefersReduced) {
          for (let i = 0; i < 4; i++) {
            for (let k = 0; k < 4; k++) {
              const p = (t * orbitSpeed + k * 0.25 + i * 0.25) % 1;
              const r = lerp(R * 2.9, R * 1.05, Math.pow(p, 1.4));
              const a = i * 1.57 + k * 0.7 + p * 3.1;
              const x = cx + Math.cos(a) * r;
              const y = cy + Math.sin(a) * r;
              dot(x, y, 1.8, '#e0cfa6', 0.32 * Math.min(1, p * 3) * (1 - p * 0.3));
            }
          }
        }

        // Smooth drift toward disc center when analysing
        const targetDrift = isScoring ? 1 : 0;
        intakeDriftRef.current = prefersReduced
          ? targetDrift
          : lerp(intakeDriftRef.current, targetDrift, 0.055);
        const drift = intakeDriftRef.current;

        // Orbiting resume nodes (up to 8 + optional "+N more" pill) avoiding headline & criteria
        const slotAngles = [2.82, -1.52, 2.28, 1.56, -2.24, 1.92, -1.08, 1.08, 2.55];
        const slotDistMult = [1.85, 1.84, 1.92, 1.88, 1.98, 2.15, 2.02, 2.02, 2.25];
        const nodeRefs = stage0RefsObjRef.current?.current;
        if (nodeRefs) {
          const keys = Object.keys(nodeRefs)
            .map(Number)
            .filter((k) => !Number.isNaN(k))
            .sort((a, b) => a - b);
          keys.forEach((slotIdx) => {
            const el = nodeRefs[slotIdx];
            if (!el) return;
            if (slotIdx === keys[0] && el.parentElement) {
              const targetTop = MOB ? `${cv.offsetTop}px` : '0px';
              if (el.parentElement.style.top !== targetTop) {
                el.parentElement.style.top = targetTop;
              }
            }
            const ang = slotAngles[slotIdx % slotAngles.length];
            const dist = R * slotDistMult[slotIdx % slotDistMult.length];
            const baseX = cx + Math.cos(ang) * dist;
            const baseY = cy + Math.sin(ang) * dist;
            const x = lerp(baseX, cx, drift * 0.88);
            const y = lerp(baseY, cy, drift * 0.88);
            const clampedY = MOB
              ? Math.max(24, Math.min(H - 24, y))
              : Math.max(76, Math.min(H - 72, y));
            el.style.transform = `translate3d(${x.toFixed(1)}px, ${clampedY.toFixed(1)}px, 0)`;
            el.style.opacity = String(Math.max(0, 1 - drift * 1.15));

            const lblEl = el.querySelector('.intake-node-lbl') as HTMLElement | null;
            if (lblEl) {
              const lblW = lblEl.offsetWidth || 120;
              const preferLeft = x < cx;
              const flipLeft =
                (preferLeft && x - lblW - 18 >= 10) || (!preferLeft && x + lblW + 18 > SX - 10);
              lblEl.dataset.side = flipLeft ? 'left' : 'right';
            }
          });
        }

        // Three criteria leader lines, dots, titles & muted subtitles
        const beams: [string, string, number][] = [
          ['Meaning of the work', 'Semantic fit to the role', -0.52],
          ['Skills with proof', 'Evidence quoted from the resume', 0],
          ['Dates that check out', 'Tenure and timeline checks', 0.52],
        ];
        beams.forEach(([label, sub, th], i) => {
          const x0 = cx + Math.cos(th) * R * 1.04;
          const y0 = cy + Math.sin(th) * R * 1.04;
          const x1 = cx + Math.cos(th) * R * (isNarrow ? 1.55 : 2.15);
          const y1 = cy + Math.sin(th) * R * (isNarrow ? 1.55 : 2.15);
          const q = g.createLinearGradient(x0, y0, x1, y1);
          q.addColorStop(0, A);
          q.addColorStop(1, 'transparent');
          g.strokeStyle = q;
          g.lineWidth = 1.5;
          g.beginPath();
          g.moveTo(x0, y0);
          g.lineTo(x1, y1);
          g.stroke();

          dot(x0, y0, 3, '#f1e2c0', 0.92);
          if (!prefersReduced) {
            const u = (t * (isScoring ? 0.00075 : 0.0003) + i * 0.3) % 1;
            dot(lerp(x0, x1, u), lerp(y0, y1, u), 2.4, '#fff', 1 - u);
          }
          const tx = x0 + 16;
          const ty = isNarrow ? y0 : y0 - 8;
          txt(label, tx, ty, {
            c: '#f1e2c0',
            f: isNarrow
              ? '600 13px "Instrument Sans", sans-serif'
              : '600 15px "Instrument Sans", sans-serif',
          });
          if (!isNarrow) {
            txt(sub, tx, y0 + 11, {
              c: '#b9b2c9',
              f: '400 12.5px "Instrument Sans", sans-serif',
            });
          }
        });
      };

      const drawStage1 = (t: number, s: CanvasRenderState) => {
        const [A, B] = STAGE_PALETTES[1];
        const prefersReduced =
          typeof window !== 'undefined' &&
          window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
        const cx = SX * 0.5;
        const cy = CY;
        const M = Math.min(SX * 0.42, H * (MOB ? 0.3 : 0.36));
        const radiusForScore = (score: number) => {
          const scoreFrac = Math.max(0.05, Math.min(0.99, score / 100));
          return M * (1 - scoreFrac * 0.82) + 18;
        };

        const ms: { x: number; y: number; m: number }[] = [{ x: cx, y: cy, m: 2.5 }];
        const nextPos: Record<number, [number, number]> = {};

        s.ranked.forEach((o) => {
          const r = radiusForScore(o.matchScore);
          const th = o.index * 1.26 + (t * 0.00007) / (0.4 + r / M);
          const p: [number, number] = [cx + Math.cos(th) * r, cy + Math.sin(th) * r];
          nextPos[o.index] = p;
          ms.push({ x: p[0], y: p[1], m: Math.max(0.45, o.matchScore / 70) });
        });
        nodePosRef.current = nextPos;
        ms.push({ x: mp.x * W, y: mp.y * H, m: 1.05 });

        const warp = (x: number, y: number): [number, number] => {
          let dx = 0;
          let dy = 0;
          for (let k = 0; k < ms.length; k++) {
            const ex = ms[k].x - x;
            const ey = ms[k].y - y;
            const d2 = ex * ex + ey * ey + 1900;
            const f = (ms[k].m * 2400) / d2;
            dx += (ex * f) / (1 + f * 0.02);
            dy += (ey * f) / (1 + f * 0.02);
          }
          const L = Math.hypot(dx, dy);
          const c = Math.min(L, 42) / (L || 1);
          return [x + dx * c, y + dy * c];
        };

        g.lineWidth = 1;
        g.strokeStyle = B;
        const gx = 20;
        const gy = MOB ? 12 : 14;
        for (let j = 0; j <= gy; j++) {
          g.globalAlpha = 0.09 + 0.18 * Math.sin((j / gy) * 3.14);
          g.beginPath();
          for (let i = 0; i <= 42; i++) {
            const p = warp((i / 42) * SX * 1.04 - SX * 0.02, (j / gy) * H);
            if (i === 0) g.moveTo(p[0], p[1]);
            else g.lineTo(p[0], p[1]);
          }
          g.stroke();
        }
        for (let j = 0; j <= gx; j++) {
          g.globalAlpha = 0.09 + 0.18 * Math.sin((j / gx) * 3.14);
          g.beginPath();
          for (let i = 0; i <= 32; i++) {
            const p = warp((j / gx) * SX, (i / 32) * H);
            if (i === 0) g.moveTo(p[0], p[1]);
            else g.lineTo(p[0], p[1]);
          }
          g.stroke();
        }
        g.globalAlpha = 1;

        // Concentric score rings centred on "The role" with slow 6s opacity pulse (.75..1)
        const ringPulse = prefersReduced ? 1 : 0.875 + 0.125 * Math.sin((t / 6000) * Math.PI * 2);
        const scoreRings = [
          { score: 80, label: '80 · strong fit', alpha: 0.6, width: 1.45, dashed: false },
          { score: 60, label: '60 · possible', alpha: 0.5, width: 1.35, dashed: false },
          { score: 40, label: '40 · weak', alpha: 0.4, width: 1.25, dashed: false },
          { score: 20, label: '20', alpha: 0.3, width: 1.2, dashed: true },
        ];
        scoreRings.forEach((sr) => {
          const r = radiusForScore(sr.score);
          g.save();
          g.strokeStyle = '#7fd1c7';
          g.lineWidth = sr.width;
          g.globalAlpha = sr.alpha * ringPulse;
          if (sr.dashed) g.setLineDash([3, 7]);
          g.beginPath();
          g.arc(cx, cy, r, 0, Math.PI * 2);
          g.stroke();
          g.setLineDash([]);
          g.globalAlpha = Math.min(1, (sr.alpha + 0.28) * ringPulse);
          txt(sr.label, cx + 8, cy - r - 8, {
            a: 'left',
            c: '#8fe0d6',
            f: '500 11px "Instrument Sans", sans-serif',
          });
          g.restore();
        });

        glow(mp.x * W, mp.y * H, 38, B, 0.32);
        glow(cx, cy, 56, A, 0.48);
        dot(cx, cy, 5, '#fff');
        txt('The role', cx, cy + 24, { a: 'center', c: A });

        // Thin dashed line from "The role" to currently selected candidate
        if (s.selectedIndex !== null && nextPos[s.selectedIndex]) {
          const [sxNode, syNode] = nextPos[s.selectedIndex];
          g.save();
          g.strokeStyle = '#7fd1c7';
          g.lineWidth = 1;
          g.globalAlpha = 0.7;
          g.setLineDash([4, 6]);
          g.beginPath();
          g.moveTo(cx, cy);
          g.lineTo(sxNode, syNode);
          g.stroke();
          g.restore();
        }

        const multiSet = new Set(s.multiSelectedIndices || []);
        const placedLabels: { x: number; y: number }[] = [];

        s.ranked.forEach((o, rankIdx) => {
          const pos = nextPos[o.index];
          if (!pos) return;
          const [x, y] = pos;
          const on = s.selectedIndex !== null && o.index === s.selectedIndex;
          const isMulti = multiSet.has(o.index);

          if (on) {
            const haloScale = prefersReduced
              ? 1
              : 1 + 0.18 * Math.sin((t / 4000) * Math.PI * 2);
            glow(x, y, 28 * haloScale, '#7fd1c7', 0.68);
            ring(x, y, 8, '#7fd1c7', 1.5, 0.88);
            dot(x, y, 4.5, '#ffffff');
          } else {
            glow(x, y, 16, '#f6efe2', 0.28);
            if (isMulti) {
              ring(x, y, 7.5, '#f2c9a0', 1.2, 0.72);
            }
            dot(x, y, 3.8, '#f4ede1', 0.94);
          }

          // Position accessible overlay button + flip label left on left half so it never clips
          const btnEl = nodeRefsObjRef.current?.current?.[o.index];
          if (btnEl) {
            btnEl.style.transform = `translate3d(${x.toFixed(1)}px, ${y.toFixed(1)}px, 0)`;
            let lblOffsetY = 0;
            for (let pIdx = 0; pIdx < placedLabels.length; pIdx++) {
              const prev = placedLabels[pIdx];
              if (Math.abs(prev.x - x) < 150 && Math.abs(prev.y - (y + lblOffsetY)) < 26) {
                lblOffsetY += prev.y <= y + lblOffsetY ? 26 : -26;
              }
            }
            placedLabels.push({ x, y: y + lblOffsetY });
            const lblEl = btnEl.firstElementChild as HTMLElement | null;
            if (lblEl) {
              const lblW = lblEl.offsetWidth || 130;
              const preferLeft = x < cx;
              const flipLeft =
                (preferLeft && x - lblW - 18 >= 8) || (!preferLeft && x + lblW + 18 > SX - 8);
              lblEl.style.transform = flipLeft
                ? `translate3d(calc(-100% - 14px), calc(-50% + ${lblOffsetY}px), 0)`
                : `translate3d(14px, calc(-50% + ${lblOffsetY}px), 0)`;
            }
          } else {
            const nodeLabel = s.blindMode
              ? `Candidate ${String.fromCharCode(65 + (rankIdx % 26))}`
              : o.candidate.name.split(' ')[0];
            txt(`${rankIdx + 1} · ${nodeLabel} ${Math.round(o.matchScore)}`, x + 12, y, {
              c: on ? A : '#c9c6d2',
            });
          }
        });

        if (s.compareTop2 && s.ranked.length >= 2) {
          const a = nextPos[s.ranked[0].index];
          const b = nextPos[s.ranked[1].index];
          if (a && b) {
            g.strokeStyle = A;
            g.globalAlpha = 0.78;
            g.setLineDash([4, 6]);
            g.beginPath();
            g.moveTo(a[0], a[1]);
            g.lineTo(b[0], b[1]);
            g.stroke();
            g.setLineDash([]);
            g.globalAlpha = 1;
          }
        }
      };

      const drawStage2 = (t: number, s: CanvasRenderState) => {
        const P = STAGE_PALETTES[2];
        const prefersReduced =
          typeof window !== 'undefined' &&
          window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
        const animT = prefersReduced ? t * 0.25 : t;
        const micLvl = s.micLevelRef.current;
        const e =
          micLvl > 0.02
            ? 0.25 + micLvl * 1.7
            : s.recording && !prefersReduced
              ? 0.65 + 0.35 * Math.sin(animT * 0.004)
              : 0.45 + 0.32 * Math.sin(animT * 0.0011) ** 2;
        const base = H * (MOB ? 0.4 : 0.6);

        glow(SX * 0.78, H * 0.22, 68, '#ece6da', 0.35);
        dot(SX * 0.78, H * 0.22, 15, '#f3eee4', 0.88);

        g.globalCompositeOperation = 'lighter';
        for (let k = 0; k < 3; k++) {
          const by = base - k * H * 0.055;
          const gr = g.createLinearGradient(0, by - H * 0.34, 0, by);
          gr.addColorStop(0, 'transparent');
          gr.addColorStop(1, P[k]);
          g.fillStyle = gr;
          g.globalAlpha = 0.16 + 0.09 * e;
          g.beginPath();
          g.moveTo(0, by);
          for (let x = 0; x <= W; x += 14) {
            const n =
              0.5 + 0.5 * Math.sin(x * 0.006 * (1 + k * 0.4) + animT * 0.0005 * (k + 1) + mp.x * 2.5);
            const n2 = Math.sin(x * 0.017 - animT * 0.0011 + k) * 0.5 + 0.5;
            const h = H * (0.06 + 0.19 * n * n2 * e * (1 + k * 0.14));
            const w = Math.sin(x * 0.004 + animT * 0.0004 + k * 2) * H * 0.035;
            g.lineTo(x, by - h + w);
          }
          g.lineTo(W, by);
          g.closePath();
          g.fill();
        }
        g.globalCompositeOperation = 'source-over';
        g.globalAlpha = 1;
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
      };

      const drawStage3 = (t: number, s: CanvasRenderState) => {
        const [A, B] = STAGE_PALETTES[3];
        const T = MOB ? H * 0.16 : H * 0.25;
        const SP = MOB ? H * 0.72 : H * 0.78;
        const kScale = MOB ? H * 0.0018 : H * 0.0026;
        const Z = 22;
        const X = 76;
        const sy = T + SP * 0.52 - ((s.threshold - 50) / 45) * SP * 0.42;

        glow(W * 0.44, sy, Math.min(W, H) * 0.48, A, 0.52);
        dot(W * 0.44, sy, Math.min(W, H) * 0.042, '#f6dcc0');

        const X_ = (x: number) => -W * 0.04 + x * W * 1.08 + Math.sin(t * 0.0003) * W * 0.018;
        const Y_ = (z: number, v: number) => T + z * SP - v * kScale * (0.75 + 0.25 * z);
        const field = (x: number, z: number) => {
          let v = 6 + 3 * Math.sin(x * 9 + z * 6 + t * 0.0004);
          for (let i = 0; i < s.ranked.length; i++) {
            const r = s.ranked[i];
            const c = r.candidate;
            const sc = 0.45 * r.matchScore + 0.35 * c.interviewScore + 0.2 * c.visualScore;
            const dx = x - c.x;
            const dz = (z - c.z) * 0.8;
            v += (sc - 6) * Math.exp(-(dx * dx + dz * dz) / 0.021);
          }
          return v;
        };

        for (let j = 0; j < Z; j++) {
          const z = j / (Z - 1);
          const pts: [number, number, number][] = [];
          for (let i = 0; i <= X; i++) {
            const x = i / X;
            const v = field(x, z);
            pts.push([X_(x), Y_(z, v), v]);
          }
          g.beginPath();
          g.moveTo(0, H);
          g.lineTo(pts[0][0], pts[0][1]);
          for (let i = 1; i <= X; i++) g.lineTo(pts[i][0], pts[i][1]);
          g.lineTo(W, H);
          g.closePath();
          g.fillStyle = '#0b0710';
          g.fill();

          g.lineWidth = 1.2;
          for (let i = 0; i < X; i++) {
            const a = pts[i];
            const b = pts[i + 1];
            const hi = (a[2] + b[2]) * 0.5 >= s.threshold;
            g.strokeStyle = hi ? A : B;
            g.globalAlpha = hi ? 0.92 : 0.22 + z * 0.3;
            g.beginPath();
            g.moveTo(a[0], a[1]);
            g.lineTo(b[0], b[1]);
            g.stroke();
          }
        }
        g.globalAlpha = 1;
      };

      let raf = 0;
      const frame = (t: number) => {
        if (!document.hidden) {
          mp.x += (mp.tx - mp.x) * 0.06;
          mp.y += (mp.ty - mp.y) * 0.06;
          g.clearRect(0, 0, W, H);
          const s = renderRef.current;
          if (s.stage !== 3) {
            stars.forEach((stItem) =>
              dot(
                stItem.x * W + (mp.x - 0.5) * stItem.r * 22,
                ((stItem.y + t * stItem.s) % 1) * H + (mp.y - 0.5) * stItem.r * 14,
                stItem.r,
                '#ece6da',
                stItem.a * (s.stage === 2 ? 0.6 : 1)
              )
            );
          }
          if (s.stage === 0) drawStage0(t, s);
          else if (s.stage === 1) drawStage1(t, s);
          else if (s.stage === 2) drawStage2(t, s);
          else drawStage3(t, s);
        }
        raf = requestAnimationFrame(frame);
      };

      raf = requestAnimationFrame(frame);

      const onClick = (e: MouseEvent) => {
        if (renderRef.current.stage !== 1) return;
        const rect = cv.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;
        let best = -1;
        let dist = 44;
        Object.entries(nodePosRef.current).forEach(([idxStr, [nx, ny]]) => {
          const d = Math.hypot(nx - x, ny - y);
          if (d < dist) {
            dist = d;
            best = Number(idxStr);
          }
        });
        if (best >= 0) selectCbRef.current(best, e.shiftKey);
        else selectCbRef.current(null, false);
      };
      cv.addEventListener('click', onClick);

      return () => {
        cancelAnimationFrame(raf);
        ro.disconnect();
        window.removeEventListener('resize', resize);
        window.removeEventListener('pointermove', onPointerMove);
        cv.removeEventListener('click', onClick);
      };
    }, []);

    return (
      <canvas
        ref={canvasRef}
        className="nocturne-canvas"
        role="img"
        aria-label="Nocturne animated stage visualization"
      />
    );
  }
);
