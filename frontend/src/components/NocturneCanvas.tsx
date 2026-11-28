import React, { useEffect, useRef } from 'react';
import {
  CONVERGENCE_ZONES,
  STAGE_PALETTES,
  ZONES,
  getConvergenceZone,
} from '../data/samples';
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
  ({ state, onSelectCandidate, stage0NodeRefs: _stage0NodeRefs, stage1NodeRefs }) => {
    const canvasRef = useRef<HTMLCanvasElement | null>(null);
    const renderRef = useRef<CanvasRenderState>(state);
    const selectCbRef = useRef(onSelectCandidate);
    const nodeRefsObjRef = useRef(stage1NodeRefs);
    const prevStageRef = useRef<StageIndex>(state.stage);
    const prevSelectedRef = useRef<number | null>(state.selectedIndex);
    const nodePosRef = useRef<Record<number, [number, number]>>({});
    const nodeAnimRef = useRef<
      Record<string, { score: number; r: number; g: number; b: number; lastTs: number }>
    >({});

    renderRef.current = state;
    selectCbRef.current = onSelectCandidate;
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

      // Subtle 64x64 micro-dither pattern to prevent 8-bit radial gradient banding on dark monitors
      let ditherPattern: CanvasPattern | null = null;
      try {
        const dc = document.createElement('canvas');
        dc.width = 64;
        dc.height = 64;
        const dctx = dc.getContext('2d');
        if (dctx) {
          const img = dctx.createImageData(64, 64);
          let seed = 1337;
          for (let p = 0; p < img.data.length; p += 4) {
            seed = (seed * 1664525 + 1013904223) >>> 0;
            const v = (seed & 1) ? 255 : 0;
            img.data[p] = v;
            img.data[p + 1] = v;
            img.data[p + 2] = v;
            img.data[p + 3] = 3;
          }
          dctx.putImageData(img, 0, 0);
          ditherPattern = g.createPattern(dc, 'repeat');
        }
      } catch {
        ditherPattern = null;
      }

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
            ? H * 0.5
            : H * 0.48
          : isStage1
            ? MOB
              ? sideEl && sideEl.offsetHeight > 140
                ? H * 0.34
                : H * 0.56
              : H * 0.51
            : MOB
              ? H * 0.52
              : H * 0.47;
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
        const isScoring = Boolean(s.scoringLoading);
        const cx =
          SX * (isNarrow ? 0.28 : 0.455) + (mp.x - 0.5) * (prefersReduced ? 0 : 30);
        const cy = CY + (mp.y - 0.5) * (prefersReduced ? 0 : 20);
        const R = Math.min(SX, H) * (MOB ? 0.16 : 0.145);
        const pulseSpeed = isScoring ? 0.0028 : 0.0012;
        const animT = prefersReduced ? 0 : t;
        const pulse = prefersReduced ? 0.78 : 0.6 + 0.4 * Math.sin(animT * pulseSpeed);

        glow(cx, cy, R * 3.2, B, (isScoring ? 0.42 : 0.34) * pulse);
        glow(cx, cy, R * 1.85, A, isScoring ? 0.52 : 0.44);

        g.lineWidth = 1;
        g.strokeStyle = A;
        g.globalAlpha = isScoring ? 0.28 : 0.2;
        g.beginPath();
        for (let i = 0; i < 84; i++) {
          const th = (i / 84) * 6.283;
          const wave = Math.abs(Math.sin(i * 2.3 + animT * (isScoring ? 0.0016 : 0.0007)));
          const l = R * (1.12 + 0.42 * wave * pulse);
          g.moveTo(cx + Math.cos(th) * R * 1.03, cy + Math.sin(th) * R * 1.03);
          g.lineTo(cx + Math.cos(th) * l, cy + Math.sin(th) * l);
        }
        g.stroke();
        g.globalAlpha = 1;

        dot(cx, cy, R, '#04040a');
        ring(cx, cy, R, A, 1.5, 0.9);

        const files = s.fileNames || [];
        const visibleFiles = files.slice(0, 8);
        const orbitSpeed = isScoring ? 0.00042 : 0.00011;
        visibleFiles.forEach((f, i) => {
          const count = visibleFiles.length;
          const dotCount = prefersReduced ? 1 : count > 4 ? 4 : 6;
          for (let k = 0; k < dotCount; k++) {
            const p = prefersReduced
              ? 0.45
              : (t * orbitSpeed + k * (1 / dotCount) + (count === 1 ? i * 0.25 : i / count)) % 1;
            const r = lerp(R * (isNarrow ? 2.55 : 3.4), R * 1.02, Math.pow(p, 1.4));
            const a =
              count === 1
                ? i * 1.57 + k * 0.7 + (prefersReduced ? 2.4 : p * 3.4)
                : 0.95 + (i / count) * 2.85 + k * 0.35 + (prefersReduced ? 0.55 : p * 1.1);
            const rawX = cx + Math.cos(a) * r;
            const rawY = cy + Math.sin(a) * r;
            const padY = MOB ? 18 : 74;
            const x = Math.max(14, Math.min(SX - 14, rawX));
            const y = Math.max(padY, Math.min(H - padY, rawY));
            const fadeOut = isScoring ? Math.max(0.15, 1 - p * 0.75) : 1 - p * 0.3;
            dot(x, y, 2.2, '#ece6da', Math.min(1, p * 3) * fadeOut);
            if (k === 0) {
              const alignRight = x > SX - 170;
              const labelX = alignRight ? Math.max(12, x - 8) : Math.min(SX - 12, x + 8);
              const labelAlpha = Math.max(0.2, (0.65 - p * 0.4) * (isScoring ? 0.85 : 1));
              txt(f, labelX, y, {
                a: alignRight ? 'right' : 'left',
                c: `rgba(236,230,218,${labelAlpha.toFixed(2)})`,
                f: '12px "Instrument Sans", sans-serif',
              });
            }
          }
        });

        const beamOuterR = Math.min(R * 2.55, Math.max(R * 1.28, SX - cx - (isNarrow ? 128 : 150)));
        const beams: [string, number][] = [
          ['Meaning of the work', -0.52],
          ['Skills with proof', 0],
          ['Dates that check out', 0.52],
        ];
        beams.forEach(([label, th], i) => {
          const x0 = cx + Math.cos(th) * R * 1.05;
          const y0 = cy + Math.sin(th) * R * 1.05;
          const x1 = cx + Math.cos(th) * beamOuterR;
          const y1 = cy + Math.sin(th) * beamOuterR;
          const q = g.createLinearGradient(x0, y0, x1, y1);
          q.addColorStop(0, A);
          q.addColorStop(1, 'transparent');
          g.strokeStyle = q;
          g.lineWidth = 1.5;
          g.beginPath();
          g.moveTo(x0, y0);
          g.lineTo(x1, y1);
          g.stroke();

          const u = prefersReduced ? 0.55 : (t * (isScoring ? 0.0007 : 0.0003) + i * 0.3) % 1;
          dot(lerp(x0, x1, u), lerp(y0, y1, u), 2.5, '#fff', 1 - u);
          txt(label, x1 + 10, y1, {
            c: '#ece6da',
            f: isNarrow
              ? '11.5px "Instrument Sans", sans-serif'
              : '13px "Instrument Sans", sans-serif',
          });
        });
      };

      const drawStage1 = (t: number, s: CanvasRenderState) => {
        const [A, B] = STAGE_PALETTES[1];
        const prefersReduced =
          typeof window !== 'undefined' &&
          window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
        const cx = SX * 0.5;
        const cy = CY;
        const stageScale = Math.min(1.08, Math.max(0.45, Math.min(SX, H) / 900));
        const radiusForScore = (score: number) => {
          const rawR = 120 + (ZONES[0] - score) * 4.5;
          return Math.max(60, Math.min(420, rawR)) * stageScale;
        };

        const animT = prefersReduced ? 0 : t;
        const ms: { x: number; y: number; m: number }[] = [{ x: cx, y: cy, m: 2.5 }];
        const nextPos: Record<number, [number, number]> = {};
        const nodeStates: Record<string, { score: number; r: number; g: number; b: number }> = {};

        s.ranked.forEach((o) => {
          const cid = o.candidate.candidate_id;
          const targetScore = o.matchScore;
          const targetZone = getConvergenceZone(targetScore);
          const [tr, tg, tb] = targetZone.rgb;
          let st = nodeAnimRef.current[cid];
          if (!st || prefersReduced) {
            st = { score: targetScore, r: tr, g: tg, b: tb, lastTs: t };
            nodeAnimRef.current[cid] = st;
          } else {
            const dt = Math.max(0, Math.min(60, t - st.lastTs));
            st.lastTs = t;
            const ease = 1 - Math.exp(-dt / 105);
            st.score += (targetScore - st.score) * ease;
            st.r += (tr - st.r) * ease;
            st.g += (tg - st.g) * ease;
            st.b += (tb - st.b) * ease;
          }
          nodeStates[cid] = { score: st.score, r: st.r, g: st.g, b: st.b };

          const r = radiusForScore(st.score);
          const th = o.index * 1.26 + (animT * 0.00007) / (0.4 + r / (420 * stageScale));
          const p: [number, number] = [cx + Math.cos(th) * r, cy + Math.sin(th) * r];
          nextPos[o.index] = p;
          ms.push({ x: p[0], y: p[1], m: Math.max(0.45, st.score / 70) });
        });
        nodePosRef.current = nextPos;
        ms.push({ x: mp.x * W, y: mp.y * H, m: 1.05 });

        // 1) Smooth shaded continuous background behind grid, rings, and nodes
        const bgR = 430 * stageScale;
        const shadeGrad = g.createRadialGradient(cx, cy, 0, cx, cy, bgR);
        shadeGrad.addColorStop(0, 'rgba(138, 245, 224, 0.34)');
        shadeGrad.addColorStop(0.28, 'rgba(111, 221, 208, 0.22)');
        shadeGrad.addColorStop(0.52, 'rgba(95, 188, 210, 0.15)');
        shadeGrad.addColorStop(0.76, 'rgba(106, 147, 210, 0.09)');
        shadeGrad.addColorStop(1, 'rgba(138, 130, 210, 0)');
        g.save();
        g.fillStyle = shadeGrad;
        g.beginPath();
        g.arc(cx, cy, bgR, 0, Math.PI * 2);
        g.fill();
        if (ditherPattern) {
          g.clip();
          g.fillStyle = ditherPattern;
          g.fillRect(cx - bgR, cy - bgR, bgR * 2, bgR * 2);
        }
        g.restore();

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

        const heroEl = document.querySelector('.stage:has(.conv-float-bar) .hero');
        const heroRect = heroEl ? heroEl.getBoundingClientRect() : null;

        const drawSpacedText = (label: string, sx: number, sy: number, color: string, alpha: number) => {
          g.save();
          g.font = '500 11.5px "Instrument Sans", sans-serif';
          g.fillStyle = color;
          g.globalAlpha = alpha;
          g.textAlign = 'left';
          g.textBaseline = 'middle';
          const spacing = 11.5 * 0.04;
          let cursorX = sx;
          for (let ci = 0; ci < label.length; ci++) {
            const ch = label[ci];
            g.fillText(ch, cursorX, sy);
            cursorX += g.measureText(ch).width + spacing;
          }
          g.restore();
        };

        // 2) Four dotted concentric rings + uppercase zone labels just inside each ring
        const ringPulse = prefersReduced ? 1 : 0.875 + 0.125 * Math.sin((t / 6000) * Math.PI * 2);
        CONVERGENCE_ZONES.forEach((zone) => {
          const r = radiusForScore(zone.cutoff);
          g.save();
          g.strokeStyle = zone.color;
          g.lineWidth = 2;
          g.lineCap = 'round';
          g.globalAlpha = zone.ringAlpha * ringPulse;
          g.setLineDash([0.1, 8]);
          g.beginPath();
          g.arc(cx, cy, r, 0, Math.PI * 2);
          g.stroke();
          g.restore();

          const ly = cy - r + 14;
          if (ly >= 18) {
            let lx = cx + 20;
            if (heroRect && ly >= heroRect.top - 10 && ly <= heroRect.bottom + 14 && lx < heroRect.right + 16) {
              lx = Math.min(SX - 130, Math.max(lx, heroRect.right + 18));
            }
            drawSpacedText(zone.label, lx, ly, zone.color, Math.min(1, (zone.ringAlpha + 0.16) * ringPulse));
          }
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
          const nst = nodeStates[o.candidate.candidate_id];
          const zoneRgb = nst
            ? `rgb(${Math.round(nst.r)}, ${Math.round(nst.g)}, ${Math.round(nst.b)})`
            : getConvergenceZone(o.matchScore).color;

          if (on) {
            const haloScale = prefersReduced
              ? 1
              : 1 + 0.1 * Math.sin((t / 4000) * Math.PI * 2);
            dot(x, y, 26 * haloScale, zoneRgb, 0.16);
            ring(x, y, 8, '#bdf3ea', 1.5, 0.92);
            dot(x, y, 4.6, '#ffffff');
          } else {
            dot(x, y, 13, zoneRgb, 0.12);
            if (isMulti) {
              ring(x, y, 8, '#f2c9a0', 1.2, 0.72);
            }
            dot(x, y, 5, zoneRgb, 0.96);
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

      let raf = 0;
      const frame = (t: number) => {
        if (!document.hidden) {
          mp.x += (mp.tx - mp.x) * 0.06;
          mp.y += (mp.ty - mp.y) * 0.06;
          g.clearRect(0, 0, W, H);
          const s = renderRef.current;
          const starsReduced =
            typeof window !== 'undefined' &&
            window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
          const starT = starsReduced ? 0 : t;
          if (s.stage !== 3) {
            stars.forEach((stItem) =>
              dot(
                stItem.x * W + (mp.x - 0.5) * stItem.r * 22 * (starsReduced ? 0 : 1),
                ((stItem.y + starT * stItem.s) % 1) * H +
                (mp.y - 0.5) * stItem.r * 14 * (starsReduced ? 0 : 1),
                stItem.r,
                '#ece6da',
                stItem.a * (s.stage === 2 ? 0.6 : 1)
              )
            );
          }
          if (s.stage === 0) drawStage0(t, s);
          else if (s.stage === 1) drawStage1(t, s);
          else if (s.stage === 2) drawStage2(t, s);
          // Stage 3 Verdict renders its interactive ridge terrain inside VerdictRidgeChart.tsx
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
