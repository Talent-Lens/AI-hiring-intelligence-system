import React, { useEffect, useRef } from 'react';
import { STAGE_PALETTES, SAMPLE_FILES } from '../data/samples';
import { RankedCandidate, StageIndex } from '../types/hiring';

export interface CanvasRenderState {
  stage: StageIndex;
  selectedIndex: number;
  ranked: RankedCandidate[];
  threshold: number;
  compareTop2: boolean;
  fileNames: string[];
  recording: boolean;
  micLevelRef: React.MutableRefObject<number>;
}

interface NocturneCanvasProps {
  state: CanvasRenderState;
  onSelectCandidate: (index: number) => void;
}

const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

export const NocturneCanvas: React.FC<NocturneCanvasProps> = React.memo(
  ({ state, onSelectCandidate }) => {
    const canvasRef = useRef<HTMLCanvasElement | null>(null);
    const renderRef = useRef<CanvasRenderState>(state);
    const selectCbRef = useRef(onSelectCandidate);
    const prevStageRef = useRef<StageIndex>(state.stage);
    const nodePosRef = useRef<Record<number, [number, number]>>({});

    renderRef.current = state;
    selectCbRef.current = onSelectCandidate;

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
      }
    }, [state.stage]);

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
        W = window.innerWidth;
        H = window.innerHeight;
        cv.width = Math.round(W * DPR);
        cv.height = Math.round(H * DPR);
        g.setTransform(DPR, 0, 0, DPR, 0, 0);
        MOB = W < 980;
        const sideEl = document.getElementById('nocturne-side');
        const cw = MOB ? 0 : (sideEl?.offsetWidth || 410) + 56;
        SX = Math.max(320, W - cw);
        CY = MOB ? H * 0.28 : H * 0.44;
      };

      const ro = new ResizeObserver(resize);
      ro.observe(document.body);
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
        const cx = SX * 0.52 + (mp.x - 0.5) * 30;
        const cy = CY + (mp.y - 0.5) * 20;
        const R = Math.min(SX, H) * (MOB ? 0.16 : 0.145);
        const pulse = 0.6 + 0.4 * Math.sin(t * 0.0012);

        glow(cx, cy, R * 3.2, B, 0.34 * pulse);
        glow(cx, cy, R * 1.85, A, 0.44);

        g.lineWidth = 1;
        g.strokeStyle = A;
        g.globalAlpha = 0.2;
        g.beginPath();
        for (let i = 0; i < 84; i++) {
          const th = (i / 84) * 6.283;
          const l = R * (1.12 + 0.42 * Math.abs(Math.sin(i * 2.3 + t * 0.0007)) * pulse);
          g.moveTo(cx + Math.cos(th) * R * 1.03, cy + Math.sin(th) * R * 1.03);
          g.lineTo(cx + Math.cos(th) * l, cy + Math.sin(th) * l);
        }
        g.stroke();
        g.globalAlpha = 1;

        dot(cx, cy, R, '#04040a');
        ring(cx, cy, R, A, 1.5, 0.9);

        const files = s.fileNames.length ? s.fileNames : SAMPLE_FILES;
        files.slice(0, 6).forEach((f, i) => {
          for (let k = 0; k < 6; k++) {
            const p = (t * 0.00011 + k * 0.166 + i * 0.25) % 1;
            const r = lerp(R * 3.4, R * 1.02, Math.pow(p, 1.4));
            const a = i * 1.57 + k * 0.7 + p * 3.4;
            const x = cx + Math.cos(a) * r;
            const y = cy + Math.sin(a) * r;
            dot(x, y, 2.2, '#ece6da', Math.min(1, p * 3) * (1 - p * 0.3));
            if (k === 0) {
              txt(f, x + 8, y, {
                c: `rgba(236,230,218,${(0.65 - p * 0.4).toFixed(2)})`,
                f: '12px "Instrument Sans"',
              });
            }
          }
        });

        const beams: [string, number][] = [
          ['Meaning of the work', -0.52],
          ['Skills with proof', 0],
          ['Dates that check out', 0.52],
        ];
        beams.forEach(([label, th], i) => {
          const x0 = cx + Math.cos(th) * R * 1.05;
          const y0 = cy + Math.sin(th) * R * 1.05;
          const x1 = cx + Math.cos(th) * R * 2.55;
          const y1 = cy + Math.sin(th) * R * 2.55;
          const q = g.createLinearGradient(x0, y0, x1, y1);
          q.addColorStop(0, A);
          q.addColorStop(1, 'transparent');
          g.strokeStyle = q;
          g.lineWidth = 1.5;
          g.beginPath();
          g.moveTo(x0, y0);
          g.lineTo(x1, y1);
          g.stroke();

          const u = (t * 0.0003 + i * 0.3) % 1;
          dot(lerp(x0, x1, u), lerp(y0, y1, u), 2.5, '#fff', 1 - u);
          txt(label, x1 + 10, y1, { c: '#ece6da', f: '13px "Instrument Sans"' });
        });
      };

      const drawStage1 = (t: number, s: CanvasRenderState) => {
        const [A, B] = STAGE_PALETTES[1];
        const cx = SX * 0.52;
        const cy = CY;
        const M = Math.min(SX, H * 0.65) * 0.42;
        const ms: { x: number; y: number; m: number }[] = [{ x: cx, y: cy, m: 2.5 }];
        const nextPos: Record<number, [number, number]> = {};

        s.ranked.forEach((o) => {
          const r =
            M * (1 - ((Math.max(40, Math.min(99, o.matchScore)) - 45) / 55) * 0.85) + 12;
          ring(cx, cy, r, B, 1, 0.13);
          const th = o.index * 1.26 + (t * 0.00007) / (0.4 + r / M);
          const p: [number, number] = [cx + Math.cos(th) * r, cy + Math.sin(th) * r];
          nextPos[o.index] = p;
          ms.push({ x: p[0], y: p[1], m: o.matchScore / 70 });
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
        glow(mp.x * W, mp.y * H, 38, B, 0.32);
        glow(cx, cy, 56, A, 0.48);
        dot(cx, cy, 5, '#fff');
        txt('The role', cx, cy + 24, { a: 'center', c: A });

        s.ranked.forEach((o) => {
          const pos = nextPos[o.index];
          if (!pos) return;
          const [x, y] = pos;
          const on = o.index === s.selectedIndex;
          glow(x, y, on ? 42 : 24, on ? A : B, on ? 0.68 : 0.38);
          dot(x, y, on ? 6 : 4.5, on ? '#fff' : '#ece6da');
          txt(`${o.candidate.name.split(' ')[0]} ${Math.round(o.matchScore)}`, x + 12, y, {
            c: on ? A : '#c9c6d2',
          });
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
        const micLvl = s.micLevelRef.current;
        const e =
          micLvl > 0.02
            ? 0.25 + micLvl * 1.7
            : s.recording
              ? 0.65 + 0.35 * Math.sin(t * 0.004)
              : 0.45 + 0.32 * Math.sin(t * 0.0011) ** 2;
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
              0.5 + 0.5 * Math.sin(x * 0.006 * (1 + k * 0.4) + t * 0.0005 * (k + 1) + mp.x * 2.5);
            const n2 = Math.sin(x * 0.017 - t * 0.0011 + k) * 0.5 + 0.5;
            const h = H * (0.06 + 0.19 * n * n2 * e * (1 + k * 0.14));
            const w = Math.sin(x * 0.004 + t * 0.0004 + k * 2) * H * 0.035;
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
        const T = MOB ? H * 0.08 : H * 0.28;
        const SP = MOB ? H * 0.28 : H * 0.44;
        const kScale = MOB ? H * 0.002 : H * 0.0032;
        const Z = 22;
        const X = 76;
        const sy = T + SP * 0.95 - ((s.threshold - 50) / 45) * SP * 0.85;

        glow(SX * 0.52, sy, Math.min(SX, H) * 0.48, A, 0.52);
        dot(SX * 0.52, sy, Math.min(SX, H) * 0.045, '#f6dcc0');

        const X_ = (x: number) => SX * 0.07 + x * SX * 0.86 + Math.sin(t * 0.0003) * SX * 0.025;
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
          g.moveTo(pts[0][0], H);
          for (let i = 0; i <= X; i++) g.lineTo(pts[i][0], pts[i][1]);
          g.lineTo(pts[X][0], H);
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
        s.ranked.forEach((r) => {
          const c = r.candidate;
          const sc = Math.round(0.45 * r.matchScore + 0.35 * c.interviewScore + 0.2 * c.visualScore);
          const x = X_(c.x);
          const y = Y_(c.z, field(c.x, c.z)) - 16;
          const ok = sc >= s.threshold;
          txt(`${c.name.split(' ')[0]} ${sc}`, x, y, {
            a: 'center',
            c: ok ? '#f6dcc0' : '#a9a0b4',
            f: '500 13px "Instrument Sans"',
          });
          if (ok) {
            const q = g.createLinearGradient(x, y + 8, x, y + 82);
            q.addColorStop(0, A);
            q.addColorStop(1, 'transparent');
            g.strokeStyle = q;
            g.globalAlpha = 0.48;
            g.beginPath();
            g.moveTo(x, y + 8);
            g.lineTo(x, y + 82);
            g.stroke();
            g.globalAlpha = 1;
          }
        });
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
        if (best >= 0) selectCbRef.current(best);
      };
      cv.addEventListener('click', onClick);

      return () => {
        cancelAnimationFrame(raf);
        ro.disconnect();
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
