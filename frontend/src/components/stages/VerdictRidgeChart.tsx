import React, { useEffect, useMemo, useRef } from 'react';
import { STAGE_PALETTES } from '../../data/samples';

export interface VerdictChartItem {
  key: string;
  token: string | null;
  name: string;
  shortLabel: string;
  fullName: string;
  subline: string;
  score: number | null;
  flagged: boolean;
  isPending: boolean;
  selectable: boolean;
}

interface VerdictRidgeChartProps {
  items: VerdictChartItem[];
  threshold: number;
  selectedToken: string | null;
  onSelectInterview: (token: string | null) => void;
}

interface TerrainNode {
  item: VerdictChartItem;
  cx: number;
  cz: number;
  score: number;
}

const SCENIC_X_SLOTS = [0.49, 0.22, 0.76, 0.34, 0.63];
const SCENIC_Z_SLOTS = [0.3, 0.25, 0.34, 0.56, 0.64];
const DEPTH_BANDS = [0.26, 0.44, 0.31, 0.58, 0.68, 0.38, 0.52];

function distributeScoredNodes(items: VerdictChartItem[]): TerrainNode[] {
  const scored = items.filter((it) => !it.isPending && it.score != null);
  const n = scored.length;
  if (n === 0) return [];
  if (n === 1) {
    return [{ item: scored[0], cx: 0.5, cz: 0.32, score: scored[0].score! }];
  }
  if (n <= 5) {
    return scored.map((it, idx) => ({
      item: it,
      cx: SCENIC_X_SLOTS[idx],
      cz: SCENIC_Z_SLOTS[idx],
      score: it.score!,
    }));
  }

  // Spread ranked peaks outward from center across evenly spaced horizontal slots
  const slots: number[] = [];
  const half = Math.floor(n / 2);
  slots.push(half);
  for (let d = 1; d <= n; d++) {
    if (half - d >= 0) slots.push(half - d);
    if (half + d < n) slots.push(half + d);
  }

  return scored.map((it, idx) => {
    const slot = slots[idx] ?? idx;
    const xFrac = 0.08 + (slot / Math.max(1, n - 1)) * 0.84;
    const zBand = DEPTH_BANDS[idx % DEPTH_BANDS.length];
    return {
      item: it,
      cx: xFrac,
      cz: zBand,
      score: it.score!,
    };
  });
}

function distributePendingNodes(items: VerdictChartItem[]): TerrainNode[] {
  const pending = items.filter((it) => it.isPending || it.score == null);
  const n = pending.length;
  if (n === 0) return [];
  return pending.map((it, idx) => ({
    item: it,
    cx: n === 1 ? 0.5 : 0.14 + (idx / Math.max(1, n - 1)) * 0.72,
    cz: 0.9,
    score: 0,
  }));
}

export const VerdictRidgeChart: React.FC<VerdictRidgeChartProps> = ({
  items,
  threshold,
  selectedToken,
  onSelectInterview,
}) => {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const btnRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const hitPosRef = useRef<{ token: string; x: number; y: number }[]>([]);

  const scoredNodes = useMemo(() => distributeScoredNodes(items), [items]);
  const pendingNodes = useMemo(() => distributePendingNodes(items), [items]);

  // Tab order follows horizontal left-to-right peak position for natural keyboard navigation
  const tabOrderedNodes = useMemo(() => {
    return [...scoredNodes, ...pendingNodes].sort((a, b) => a.cx - b.cx);
  }, [scoredNodes, pendingNodes]);

  const dataRef = useRef({
    scoredNodes,
    pendingNodes,
    threshold,
    selectedToken,
  });
  dataRef.current = { scoredNodes, pendingNodes, threshold, selectedToken };

  const targetThresholdRef = useRef(threshold);
  const displayThresholdRef = useRef(threshold);
  targetThresholdRef.current = threshold;

  const selectCbRef = useRef(onSelectInterview);
  selectCbRef.current = onSelectInterview;

  useEffect(() => {
    const wrap = wrapRef.current;
    const cv = canvasRef.current;
    if (!wrap || !cv) return;
    const g = cv.getContext('2d', { alpha: true });
    if (!g) return;

    const media = window.matchMedia?.('(prefers-reduced-motion: reduce)');
    let reducedMotion = Boolean(media?.matches);
    const onMotionChange = (e: MediaQueryListEvent) => {
      reducedMotion = e.matches;
    };
    media?.addEventListener?.('change', onMotionChange);

    let W = wrap.clientWidth || 720;
    let H = wrap.clientHeight || 440;
    let DPR = Math.min(window.devicePixelRatio || 1, 1.5);

    const resize = () => {
      DPR = Math.min(window.devicePixelRatio || 1, 1.5);
      W = Math.max(240, wrap.clientWidth || 720);
      H = Math.max(240, wrap.clientHeight || 440);
      cv.width = Math.round(W * DPR);
      cv.height = Math.round(H * DPR);
      g.setTransform(DPR, 0, 0, DPR, 0, 0);
    };

    const ro = new ResizeObserver(resize);
    ro.observe(wrap);
    resize();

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

    const [A, B] = STAGE_PALETTES[3];

    let raf = 0;
    const renderFrame = (t: number) => {
      if (!document.hidden) {
        if (reducedMotion) {
          displayThresholdRef.current = targetThresholdRef.current;
        } else {
          displayThresholdRef.current +=
            (targetThresholdRef.current - displayThresholdRef.current) * 0.18;
        }
        const thr = displayThresholdRef.current;
        const animT = reducedMotion ? 0 : t;
        const { scoredNodes: sNodes, pendingNodes: pNodes } = dataRef.current;
        const nScored = sNodes.length;
        const isNarrow = W < 560;

        g.clearRect(0, 0, W, H);

        // Exact origin/dev ridge geometry adapted smoothly to left column aspect
        const T = isNarrow ? H * 0.34 : H * 0.37;
        const SP = isNarrow ? H * 0.48 : H * 0.47;
        const kScale = isNarrow ? H * 0.0044 : H * 0.0048;
        const Z = 22;
        const X = 76;
        const sy = T + SP * 0.95 - ((thr - 50) / 45) * SP * 0.85;

        glow(W * 0.5, sy, Math.min(W, H) * 0.52, A, 0.52);
        dot(W * 0.5, sy, Math.min(W, H) * 0.05, '#f6dcc0');

        const sigma2 = nScored <= 6 ? 0.021 : nScored <= 12 ? 0.014 : 0.0085;
        const xSpanPad = 0.04;
        const X_ = (x: number) =>
          -W * xSpanPad +
          x * W * (1 + 2 * xSpanPad) +
          Math.sin(animT * 0.0003) * W * 0.022;
        const Y_ = (z: number, v: number) => T + z * SP - v * kScale * (0.75 + 0.25 * z);
        const field = (x: number, z: number) => {
          let v = 6 + 3 * Math.sin(x * 9 + z * 6 + animT * 0.0004);
          for (let i = 0; i < nScored; i++) {
            const node = sNodes[i];
            const dx = x - node.cx;
            const dz = (z - node.cz) * 0.8;
            v += (node.score - 6) * Math.exp(-(dx * dx + dz * dz) / sigma2);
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
            const hi = (a[2] + b[2]) * 0.5 >= thr;
            g.strokeStyle = hi ? A : B;
            g.globalAlpha = hi ? 0.92 : 0.22 + z * 0.3;
            g.beginPath();
            g.moveTo(a[0], a[1]);
            g.lineTo(b[0], b[1]);
            g.stroke();
          }
        }
        g.globalAlpha = 1;

        // Compute peak positions, draw vertical peach rays for above-threshold peaks, and nudge colliding labels
        const nextHits: { token: string; x: number; y: number }[] = [];
        const labelTargets = sNodes.map((node) => {
          const px = X_(node.cx);
          const peakY = Y_(node.cz, field(node.cx, node.cz));
          const py = peakY - 14;
          const ok = node.score >= thr;

          if (ok) {
            const q = g.createLinearGradient(px, py + 8, px, Math.min(H - 12, py + 82));
            q.addColorStop(0, A);
            q.addColorStop(1, 'transparent');
            g.strokeStyle = q;
            g.lineWidth = 1.2;
            g.globalAlpha = 0.48;
            g.beginPath();
            g.moveTo(px, py + 8);
            g.lineTo(px, Math.min(H - 12, py + 82));
            g.stroke();
            g.globalAlpha = 1;
          }

          if (node.item.token) {
            nextHits.push({ token: node.item.token, x: px, y: peakY });
          }

          return {
            key: node.item.key,
            lx: Math.max(54, Math.min(W - 54, px)),
            ly: Math.max(24, Math.min(H - 36, py)),
            score: node.score,
          };
        });

        // Vertical collision pass across sorted X positions (never alters ridge peaks)
        const minSepX = nScored > 12 ? 78 : isNarrow ? 84 : 100;
        const minSepY = 23;
        const sortedForCollision = [...labelTargets].sort((a, b) => a.lx - b.lx);
        const placed: { lx: number; ly: number }[] = [];
        for (const lbl of sortedForCollision) {
          let ly = lbl.ly;
          for (let attempt = 0; attempt < 5; attempt++) {
            const clash = placed.find(
              (p) => Math.abs(p.lx - lbl.lx) < minSepX && Math.abs(p.ly - ly) < minSepY
            );
            if (!clash) break;
            ly = ly >= 48 ? clash.ly - minSepY : clash.ly + minSepY;
          }
          lbl.ly = Math.max(22, Math.min(H - 28, ly));
          placed.push({ lx: lbl.lx, ly: lbl.ly });

          const btn = btnRefs.current[lbl.key];
          if (btn) {
            btn.style.transform = `translate3d(${lbl.lx.toFixed(1)}px, ${lbl.ly.toFixed(1)}px, 0) translate(-50%, -100%)`;
          }
        }

        // Pending candidates sit calmly near the foreground base with no peak
        pNodes.forEach((node) => {
          const px = Math.max(58, Math.min(W - 58, X_(node.cx)));
          const py = Math.min(H - 12, T + SP * 0.96);
          if (node.item.token) {
            nextHits.push({ token: node.item.token, x: px, y: py - 10 });
          }
          const btn = btnRefs.current[node.item.key];
          if (btn) {
            btn.style.transform = `translate3d(${px.toFixed(1)}px, ${py.toFixed(1)}px, 0) translate(-50%, -100%)`;
          }
        });

        hitPosRef.current = nextHits;
      }
      raf = requestAnimationFrame(renderFrame);
    };

    raf = requestAnimationFrame(renderFrame);

    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      media?.removeEventListener?.('change', onMotionChange);
    };
  }, []);

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const cv = canvasRef.current;
    if (!cv) return;
    const rect = cv.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    let bestToken: string | null = null;
    let bestDist = 46;
    for (const hit of hitPosRef.current) {
      const d = Math.hypot(hit.x - x, hit.y - y);
      if (d < bestDist) {
        bestDist = d;
        bestToken = hit.token;
      }
    }
    if (bestToken) {
      selectCbRef.current(bestToken);
    }
  };

  return (
    <div ref={wrapRef} className="vd-terrain-wrap">
      <div className="vd-terrain-mask">
        <canvas
          ref={canvasRef}
          className="vd-ridge-canvas"
          role="img"
          aria-label="Candidate hiring score terrain visualization"
          onClick={handleCanvasClick}
        />
      </div>

      <div className="vd-ridge-labels" aria-label="Candidate score peaks">
        {tabOrderedNodes.map(({ item }) => {
          const isAbove = !item.isPending && item.score != null && item.score >= threshold;
          const isSelected = Boolean(item.token && selectedToken === item.token);
          const ariaText = item.isPending
            ? `${item.fullName}, pending submission${item.flagged ? ', flagged' : ''}`
            : `${item.fullName}, score ${item.score}, ${isAbove ? 'above the bar' : 'below the bar'}${item.flagged ? ', flagged' : ''}`;

          return (
            <button
              key={item.key}
              ref={(el) => {
                btnRefs.current[item.key] = el;
              }}
              type="button"
              className={`vd-ridge-lbl ${item.isPending ? 'pending' : isAbove ? 'above' : 'below'} ${isSelected ? 'selected' : ''} ${item.flagged ? 'flagged' : ''}`}
              disabled={!item.selectable}
              aria-pressed={isSelected}
              aria-label={ariaText}
              title={item.fullName}
              onClick={() => item.token && onSelectInterview(item.token)}
            >
              {item.flagged && <span className="vd-ridge-flag-dot" aria-hidden="true" />}
              <span className="vd-ridge-name">{item.shortLabel}</span>
              {item.isPending ? (
                <span className="vd-ridge-pending">· pending</span>
              ) : (
                <span className="vd-ridge-score">{item.score}</span>
              )}
            </button>
          );
        })}
      </div>
    </div>
  );
};
