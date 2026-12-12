import { useEffect, useRef, useState } from 'react';
import { Eraser, FastForward, Flag, Flame, MapPin, MousePointer2, Pause, Play, RotateCcw, Square, Trophy } from 'lucide-react';
import {
  ACTION_DELTAS,
  ALGO_META,
  ARENA_ORDER,
  DEFAULT_QL_PARAMS,
  QLearningEngine,
  createArena,
  type AlgoId,
  type ArenaId,
  type GreedyPath,
  type PaintTool,
  type QStats,
} from '../ml';
import type { CreatorStudioConfig } from '../types/lab';
import { sfx } from '../audio/sfx';
import { drawCreatorCanvasChrome, getCreatorFrameClasses } from './CreatorBar';
import { creatorReserves, paintLabBackdrop, useAnimatedCanvas, type CanvasDrawFn } from './useAnimatedCanvas';

export interface QLearningLabProps {
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  creatorConfig: CreatorStudioConfig;
}

const ALGO_ORDER: AlgoId[] = ['q-learning', 'sarsa', 'expected-sarsa'];
const ARENA_NAMES: Record<ArenaId, string> = Object.fromEntries(
  ARENA_ORDER.map((id) => [id, createArena(id).name]),
) as Record<ArenaId, string>;
const FONT_MONO = 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace';
const STATS_EVERY_N_FRAMES = 6;

const TOOLS: Array<{ id: PaintTool | 'none'; label: string; icon: typeof Square }> = [
  { id: 'none', label: 'Off', icon: MousePointer2 },
  { id: 'wall', label: 'Wall', icon: Square },
  { id: 'lava', label: 'Lava', icon: Flame },
  { id: 'goal', label: 'Goal', icon: Flag },
  { id: 'start', label: 'Start', icon: MapPin },
  { id: 'erase', label: 'Erase', icon: Eraser },
];

interface GridLayout {
  x: number;
  y: number;
  cell: number;
}

interface Scene {
  engine: QLearningEngine;
  algo: AlgoId;
  arenaName: string;
  creatorConfig: CreatorStudioConfig;
}

function qColor(value: number, scale: number): string {
  if (Math.abs(value) < 1e-9) return 'rgba(51, 65, 85, 0.22)';
  const n = Math.max(-1, Math.min(1, value / scale));
  const alpha = 0.16 + 0.74 * Math.abs(n);
  return n >= 0 ? `rgba(16, 185, 129, ${alpha.toFixed(3)})` : `rgba(244, 63, 94, ${alpha.toFixed(3)})`;
}

function drawArrowHead(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  dx: number,
  dy: number,
  length: number,
): void {
  const ex = cx + dx * length;
  const ey = cy + dy * length;
  const bx = cx - dx * length * 0.7;
  const by = cy - dy * length * 0.7;
  const head = length * 0.62;
  ctx.beginPath();
  ctx.moveTo(bx, by);
  ctx.lineTo(ex, ey);
  ctx.moveTo(ex, ey);
  ctx.lineTo(ex - dx * head + dy * head * 0.7, ey - dy * head - dx * head * 0.7);
  ctx.moveTo(ex, ey);
  ctx.lineTo(ex - dx * head - dy * head * 0.7, ey - dy * head + dx * head * 0.7);
  ctx.stroke();
}

function drawStar(ctx: CanvasRenderingContext2D, cx: number, cy: number, outer: number, inner: number): void {
  ctx.beginPath();
  for (let i = 0; i < 10; i++) {
    const r = i % 2 === 0 ? outer : inner;
    const a = -Math.PI / 2 + (i * Math.PI) / 5;
    const px = cx + Math.cos(a) * r;
    const py = cy + Math.sin(a) * r;
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.closePath();
}

function computeGridLayout(
  width: number,
  height: number,
  top: number,
  bottom: number,
  side: number,
  sparkH: number,
  cols: number,
  rows: number,
): GridLayout {
  const availW = Math.max(60, width - side * 2);
  const availH = Math.max(60, height - top - bottom - sparkH);
  const cell = Math.max(8, Math.floor(Math.min(availW / cols, availH / rows)));
  return {
    x: Math.round(side + (availW - cell * cols) / 2),
    y: Math.round(top + (availH - cell * rows) / 2),
    cell,
  };
}

function drawQScene(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  timeMs: number,
  scene: Scene,
  layoutOut: { current: GridLayout | null },
): void {
  const { engine, creatorConfig: cfg } = scene;
  const cols = engine.width;
  const rows = engine.height;
  const q = engine.getQ();

  paintLabBackdrop(ctx, width, height, '52, 211, 153');
  const { top, bottom, side } = creatorReserves(width, cfg.showHud, cfg.showFormula, cfg.watermark);
  const sparkH = height >= 360 ? 50 : 34;
  const layout = computeGridLayout(width, height, top, bottom, side, sparkH, cols, rows);
  layoutOut.current = layout;
  const { x: gx, y: gy, cell } = layout;

  let qScale = 1;
  for (let i = 0; i < q.length; i++) qScale = Math.max(qScale, Math.abs(q[i]));

  const pulse = 0.5 + 0.5 * Math.sin(timeMs / 380);
  const start = engine.getStart();

  for (let y = 0; y < rows; y++) {
    for (let x = 0; x < cols; x++) {
      const px = gx + x * cell;
      const py = gy + y * cell;
      const type = engine.cellAt(x, y);

      if (type === 'wall') {
        ctx.fillStyle = '#1b2538';
        ctx.fillRect(px, py, cell, cell);
        ctx.strokeStyle = 'rgba(100, 116, 139, 0.35)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(px, py + cell / 2);
        ctx.lineTo(px + cell, py + cell / 2);
        ctx.moveTo(px + cell / 2, py);
        ctx.lineTo(px + cell / 2, py + cell / 2);
        ctx.moveTo(px + cell / 4, py + cell / 2);
        ctx.lineTo(px + cell / 4, py + cell);
        ctx.moveTo(px + (cell * 3) / 4, py + cell / 2);
        ctx.lineTo(px + (cell * 3) / 4, py + cell);
        ctx.stroke();
        continue;
      }

      if (type === 'lava') {
        const wave = 0.5 + 0.5 * Math.sin(timeMs / 260 + x * 1.7 + y * 0.9);
        const grad = ctx.createLinearGradient(px, py, px + cell, py + cell);
        grad.addColorStop(0, `hsl(${8 + wave * 14}, 92%, ${38 + wave * 10}%)`);
        grad.addColorStop(1, `hsl(${22 + wave * 12}, 95%, ${46 + wave * 8}%)`);
        ctx.fillStyle = grad;
        ctx.fillRect(px, py, cell, cell);
        ctx.fillStyle = `rgba(254, 240, 138, ${0.18 + wave * 0.3})`;
        ctx.beginPath();
        ctx.arc(px + cell * (0.3 + 0.4 * wave), py + cell * (0.35 + 0.3 * (1 - wave)), cell * 0.12, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = 'rgba(2, 6, 23, 0.35)';
        ctx.lineWidth = 1;
        ctx.strokeRect(px + 0.5, py + 0.5, cell - 1, cell - 1);
        continue;
      }

      // Playable or goal tile: base plate first
      ctx.fillStyle = '#0a1020';
      ctx.fillRect(px, py, cell, cell);

      if (type === 'goal') {
        const glow = ctx.createRadialGradient(px + cell / 2, py + cell / 2, 1, px + cell / 2, py + cell / 2, cell * 0.75);
        glow.addColorStop(0, `rgba(253, 224, 71, ${0.55 + pulse * 0.3})`);
        glow.addColorStop(1, 'rgba(253, 224, 71, 0)');
        ctx.fillStyle = glow;
        ctx.fillRect(px, py, cell, cell);
        ctx.save();
        ctx.shadowColor = 'rgba(253, 224, 71, 0.9)';
        ctx.shadowBlur = 10;
        ctx.fillStyle = '#fde047';
        drawStar(ctx, px + cell / 2, py + cell / 2, cell * 0.33, cell * 0.14);
        ctx.fill();
        ctx.restore();
        ctx.strokeStyle = 'rgba(253, 224, 71, 0.45)';
        ctx.lineWidth = 1;
        ctx.strokeRect(px + 0.5, py + 0.5, cell - 1, cell - 1);
        continue;
      }

      // 4-directional Q-value triangles
      const cxm = px + cell / 2;
      const cym = py + cell / 2;
      const tris: Array<[number, number, number, number]> = [
        [px, py, px + cell, py], // up
        [px + cell, py, px + cell, py + cell], // right
        [px + cell, py + cell, px, py + cell], // down
        [px, py + cell, px, py], // left
      ];
      const visited = engine.isVisited(x, y);
      for (let a = 0; a < 4; a++) {
        const [x1, y1, x2, y2] = tris[a];
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.lineTo(cxm, cym);
        ctx.closePath();
        ctx.fillStyle = qColor(q[(y * cols + x) * 4 + a], qScale);
        ctx.fill();
      }
      ctx.strokeStyle = 'rgba(2, 6, 23, 0.6)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(px, py);
      ctx.lineTo(px + cell, py + cell);
      ctx.moveTo(px + cell, py);
      ctx.lineTo(px, py + cell);
      ctx.stroke();
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
      ctx.strokeRect(px + 0.5, py + 0.5, cell - 1, cell - 1);

      if (cell >= 46 && visited) {
        ctx.font = `600 ${cell >= 60 ? 9.5 : 8.5}px ${FONT_MONO}`;
        ctx.fillStyle = 'rgba(241, 245, 249, 0.82)';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        const base = (y * cols + x) * 4;
        ctx.fillText(String(Math.round(q[base])), cxm, py + cell * 0.17);
        ctx.fillText(String(Math.round(q[base + 1])), px + cell * 0.8, cym);
        ctx.fillText(String(Math.round(q[base + 2])), cxm, py + cell * 0.83);
        ctx.fillText(String(Math.round(q[base + 3])), px + cell * 0.2, cym);
      }

      // Glowing optimal-policy arrow
      if (visited) {
        const best = engine.bestAction(x, y);
        const [dx, dy] = ACTION_DELTAS[best];
        ctx.save();
        ctx.shadowColor = 'rgba(103, 232, 249, 0.95)';
        ctx.shadowBlur = 8;
        ctx.strokeStyle = '#ecfeff';
        ctx.lineWidth = Math.max(1.4, cell * 0.06);
        ctx.lineCap = 'round';
        drawArrowHead(ctx, cxm, cym, dx, dy, cell * 0.24);
        ctx.restore();
      }

      if (x === start.x && y === start.y) {
        ctx.strokeStyle = `rgba(34, 211, 238, ${0.55 + pulse * 0.4})`;
        ctx.lineWidth = 1.8;
        ctx.strokeRect(px + 1.5, py + 1.5, cell - 3, cell - 3);
        if (cell >= 24) {
          ctx.font = `700 ${Math.min(11, cell * 0.28)}px ${FONT_MONO}`;
          ctx.fillStyle = '#67e8f9';
          ctx.textAlign = 'left';
          ctx.textBaseline = 'top';
          ctx.fillText('S', px + 4, py + 3);
        }
      }
    }
  }

  // Windy gridworld: show the crosswind strength under each affected column
  const wind = engine.getArena().wind;
  if (wind.some((w) => w > 0) && cell >= 18) {
    ctx.font = `600 9px ${FONT_MONO}`;
    ctx.fillStyle = '#7dd3fc';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    wind.forEach((w, x) => {
      if (w > 0) ctx.fillText(`↑${w}`, gx + (x + 0.5) * cell, gy + rows * cell + 3);
    });
  }

  // Agent trail + glowing orb
  const trail = engine.getTrail();
  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  for (let i = 1; i < trail.length; i++) {
    ctx.beginPath();
    ctx.moveTo(gx + (trail[i - 1].x + 0.5) * cell, gy + (trail[i - 1].y + 0.5) * cell);
    ctx.lineTo(gx + (trail[i].x + 0.5) * cell, gy + (trail[i].y + 0.5) * cell);
    ctx.strokeStyle = `rgba(251, 191, 36, ${(0.06 + 0.7 * (i / trail.length)).toFixed(3)})`;
    ctx.lineWidth = Math.max(1.5, cell * 0.09);
    ctx.stroke();
  }
  ctx.restore();

  const agent = engine.getAgent();
  const ax = gx + (agent.x + 0.5) * cell;
  const ay = gy + (agent.y + 0.5) * cell;
  const orb = ctx.createRadialGradient(ax - cell * 0.06, ay - cell * 0.06, 1, ax, ay, cell * 0.32);
  orb.addColorStop(0, '#ffffff');
  orb.addColorStop(0.45, '#fbbf24');
  orb.addColorStop(1, 'rgba(251, 146, 60, 0.15)');
  ctx.save();
  ctx.shadowColor = 'rgba(251, 191, 36, 0.95)';
  ctx.shadowBlur = 12 + pulse * 6;
  ctx.fillStyle = orb;
  ctx.beginPath();
  ctx.arc(ax, ay, cell * 0.27, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();

  // Episode-return sparkline strip
  const stats = engine.getStats();
  const sx = side;
  const sw = width - side * 2;
  const sy = height - bottom - sparkH + 4;
  const sh = sparkH - 8;
  ctx.fillStyle = 'rgba(9, 14, 28, 0.82)';
  ctx.beginPath();
  ctx.roundRect(sx, sy, sw, sh, 8);
  ctx.fill();
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.2)';
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.font = `600 9px ${FONT_MONO}`;
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'left';
  ctx.fillStyle = '#94a3b8';
  ctx.fillText('EPISODE RETURN', sx + 8, sy + sh / 2, 90);
  const lastText = stats.lastReturn === null ? '—' : stats.lastReturn.toFixed(0);
  ctx.textAlign = 'right';
  ctx.fillStyle = '#fbbf24';
  ctx.fillText(lastText, sx + sw - 8, sy + sh / 2);
  const points = stats.returns.slice(-120);
  const lineX0 = sx + 104;
  const lineX1 = sx + sw - 44;
  if (points.length >= 2 && lineX1 - lineX0 > 30) {
    const lo = Math.min(...points, 0);
    const hi = Math.max(...points, 1);
    const span = Math.max(1, hi - lo);
    const toY = (v: number) => sy + sh - 4 - ((v - lo) / span) * (sh - 8);
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)';
    ctx.beginPath();
    ctx.moveTo(lineX0, toY(0));
    ctx.lineTo(lineX1, toY(0));
    ctx.stroke();
    ctx.beginPath();
    points.forEach((v, i) => {
      const px = lineX0 + (i / (points.length - 1)) * (lineX1 - lineX0);
      if (i === 0) ctx.moveTo(px, toY(v));
      else ctx.lineTo(px, toY(v));
    });
    ctx.strokeStyle = '#34d399';
    ctx.lineWidth = 1.6;
    ctx.stroke();
  }

  const params = engine.getParams();
  drawCreatorCanvasChrome(ctx, width, height, cfg, {
    labTitle: 'Q-Learning Arena',
    subtitle: `${scene.arenaName} · ${ALGO_META[scene.algo].label}`,
    formula: ALGO_META[scene.algo].formula,
    accentColor: '#34d399',
    metrics: [`Ep ${stats.episodes}`, `ε=${params.epsilon.toFixed(2)}`],
  });
}

function ReturnSparkline({ returns }: { returns: number[] }) {
  const w = 260;
  const h = 64;
  const pad = 6;
  const pts = returns.slice(-120);
  if (pts.length < 2) {
    return (
      <div className="h-[64px] flex items-center justify-center text-[11px] text-slate-500 font-mono">
        Finish a few episodes to see returns...
      </div>
    );
  }
  const lo = Math.min(...pts, 0);
  const hi = Math.max(...pts, 1);
  const span = Math.max(1, hi - lo);
  const toY = (v: number) => h - pad - ((v - lo) / span) * (h - pad * 2);
  const line = pts
    .map((v, i) => `${(pad + (i / (pts.length - 1)) * (w - pad * 2)).toFixed(1)},${toY(v).toFixed(1)}`)
    .join(' ');
  return (
    <svg
      data-testid="ql-sparkline"
      viewBox={`0 0 ${w} ${h}`}
      className="w-full h-[64px] overflow-visible"
      role="img"
      aria-label="Episode return history"
    >
      <line x1={pad} y1={toY(0)} x2={w - pad} y2={toY(0)} stroke="rgba(148,163,184,0.2)" strokeDasharray="3 3" />
      <polyline fill="none" stroke="#34d399" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" points={line} />
    </svg>
  );
}

function greedyLabel(path: GreedyPath): string {
  if (path.reachedGoal) return `Greedy route reaches the goal in ${path.path.length - 1} steps`;
  if (path.diedInLava) return 'Greedy route falls into lava';
  return 'Greedy route has not found the goal yet';
}

export function QLearningLab({ canvasRef, creatorConfig }: QLearningLabProps) {
  const [arenaId, setArenaId] = useState<ArenaId>('cliff');
  const [algo, setAlgo] = useState<AlgoId>(DEFAULT_QL_PARAMS.algo);
  const [alpha, setAlpha] = useState(DEFAULT_QL_PARAMS.alpha);
  const [gamma, setGamma] = useState(DEFAULT_QL_PARAMS.gamma);
  const [epsilon, setEpsilon] = useState(DEFAULT_QL_PARAMS.epsilon);
  const [speed, setSpeed] = useState(6);
  const [isPlaying, setIsPlaying] = useState(true);
  const [tool, setTool] = useState<PaintTool | 'none'>('none');

  const engineRef = useRef<QLearningEngine | null>(null);
  if (!engineRef.current) engineRef.current = new QLearningEngine(createArena('cliff'), DEFAULT_QL_PARAMS);
  const layoutRef = useRef<GridLayout | null>(null);
  const paintingRef = useRef<{ active: boolean; lastKey: number }>({ active: false, lastKey: -1 });

  const [stats, setStats] = useState<QStats>(() => engineRef.current!.getStats());
  const [greedy, setGreedy] = useState<GreedyPath>(() => engineRef.current!.greedyPath());

  const refreshStats = () => {
    const engine = engineRef.current!;
    setStats(engine.getStats());
    setGreedy(engine.greedyPath());
  };

  const scene: Scene = {
    engine: engineRef.current,
    algo,
    arenaName: ARENA_NAMES[arenaId],
    creatorConfig,
  };
  const draw: CanvasDrawFn = (ctx, w, h, t) => drawQScene(ctx, w, h, t, scene, layoutRef);
  const containerRef = useAnimatedCanvas(canvasRef, draw);

  // Learning loop: `speed` environment steps per animation frame.
  useEffect(() => {
    if (!isPlaying) return;
    let rafId: number | null = null;
    let frame = 0;
    const tick = () => {
      const engine = engineRef.current;
      if (engine) {
        for (let i = 0; i < speed; i++) engine.step();
        frame++;
        if (frame % STATS_EVERY_N_FRAMES === 0) {
          setStats(engine.getStats());
          setGreedy(engine.greedyPath());
        }
      }
      rafId = window.requestAnimationFrame(tick);
    };
    rafId = window.requestAnimationFrame(tick);
    return () => {
      if (rafId !== null) window.cancelAnimationFrame(rafId);
    };
  }, [isPlaying, speed]);

  const rebuildArena = (id: ArenaId) => {
    const next = new QLearningEngine(createArena(id), { algo, alpha, gamma, epsilon });
    engineRef.current = next;
    setArenaId(id);
    refreshStats();
  };

  const paintAtPointer = (e: React.PointerEvent<HTMLCanvasElement>): void => {
    const layout = layoutRef.current;
    const canvas = canvasRef.current;
    const engine = engineRef.current;
    if (!layout || !canvas || !engine || tool === 'none') return;
    const bounds = canvas.getBoundingClientRect();
    const cx = Math.floor((e.clientX - bounds.left - layout.x) / layout.cell);
    const cy = Math.floor((e.clientY - bounds.top - layout.y) / layout.cell);
    if (cx < 0 || cy < 0 || cx >= engine.width || cy >= engine.height) return;
    const key = cy * engine.width + cx;
    if (key === paintingRef.current.lastKey) return;
    paintingRef.current.lastKey = key;
    if (engine.paintCell(cx, cy, tool)) {
      sfx.playPaintPoint(tool === 'lava' ? 0 : 1);
      refreshStats();
    }
  };

  const sliderRow = (
    label: React.ReactNode,
    value: number,
    display: string,
    testId: string,
    min: number,
    max: number,
    step: number,
    tone: string,
    onChange: (v: number) => void,
  ) => (
    <label className="block space-y-1.5">
      <div className="flex items-center justify-between">
        <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">{label}</span>
        <span className={`font-mono tabular-nums ${tone}`}>{display}</span>
      </div>
      <input
        type="range"
        data-testid={testId}
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="w-full lab-range"
      />
    </label>
  );

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_350px] gap-4 items-start">
      {/* Left: arena stage */}
      <div className="min-w-0 space-y-3">
        <div className="lab-panel rounded-2xl p-2.5 sm:px-3.5 flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              data-testid="btn-ql-play"
              aria-pressed={isPlaying}
              onClick={() => {
                sfx.playClick();
                setIsPlaying((p) => !p);
              }}
              className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-semibold border transition ${
                isPlaying
                  ? 'bg-amber-500/20 text-amber-200 border-amber-400/50'
                  : 'bg-cyan-500/20 text-cyan-100 border-cyan-400/50 hover:bg-cyan-500/30'
              }`}
            >
              {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              <span>{isPlaying ? 'Pause' : 'Learn'}</span>
            </button>

            <button
              type="button"
              data-testid="btn-ql-burst"
              onClick={() => {
                sfx.playClick();
                const result = engineRef.current!.runEpisodes(100);
                setStats(result);
                setGreedy(engineRef.current!.greedyPath());
                if (result.successRate >= 0.9) sfx.playMilestone();
              }}
              className="inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 text-xs font-semibold bg-slate-900/90 text-slate-100 border border-slate-700/80 hover:border-cyan-400/50 transition"
            >
              <FastForward className="w-3.5 h-3.5 text-cyan-300" />
              <span>+100 Episodes</span>
            </button>

            <button
              type="button"
              data-testid="btn-ql-reset"
              onClick={() => {
                sfx.playClick();
                engineRef.current!.resetLearning();
                refreshStats();
              }}
              className="inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 text-xs font-medium bg-slate-900/80 text-slate-300 border border-slate-700/70 hover:text-white hover:border-slate-500 transition"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>Reset Q</span>
            </button>
          </div>

          <button
            type="button"
            data-testid="btn-ql-restore-arena"
            onClick={() => {
              sfx.playClick();
              rebuildArena(arenaId);
            }}
            className="inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 text-xs font-medium bg-slate-900/80 text-slate-300 border border-slate-700/70 hover:text-white hover:border-slate-500 transition"
          >
            <Trophy className="w-3.5 h-3.5 text-amber-300" />
            <span>Restore Arena</span>
          </button>
        </div>

        <div
          ref={containerRef}
          className={`relative rounded-2xl overflow-hidden border border-slate-800/90 bg-[#060913] shadow-[0_0_40px_rgba(2,6,23,0.9)] select-none ${getCreatorFrameClasses(
            creatorConfig.aspect,
          )}`}
        >
          <canvas
            ref={canvasRef}
            data-testid="lab-canvas"
            aria-label="Q-learning arena canvas: per-cell Q-value triangles, optimal policy arrows and the learning agent. Pick a paint brush, then click or drag to edit the map."
            className={`block w-full h-full ${tool === 'none' ? 'cursor-default touch-pan-y' : 'cursor-crosshair touch-none'}`}
            onPointerDown={(e) => {
              if (tool === 'none') return;
              e.currentTarget.setPointerCapture?.(e.pointerId);
              paintingRef.current = { active: true, lastKey: -1 };
              paintAtPointer(e);
            }}
            onPointerMove={(e) => {
              if (paintingRef.current.active) paintAtPointer(e);
            }}
            onPointerUp={() => {
              paintingRef.current = { active: false, lastKey: -1 };
            }}
            onPointerCancel={() => {
              paintingRef.current = { active: false, lastKey: -1 };
            }}
          />
        </div>

        <p className="text-[11px] text-slate-400 px-1">
          <span className="text-slate-200 font-medium">{ARENA_NAMES[arenaId]}:</span>{' '}
          {createArena(arenaId).blurb} Choose a brush on the right, then click or drag on the grid to paint walls,
          lava or goals.
        </p>
      </div>

      {/* Right: live stats and hyperparameters */}
      <aside className="min-w-0 space-y-3">
        <div className="lab-panel rounded-2xl p-3.5 space-y-3">
          <div className="grid grid-cols-3 gap-2">
            <div className="rounded-xl bg-slate-950/80 border border-slate-800/80 px-2.5 py-2">
              <div className="text-[10px] uppercase tracking-wider text-slate-400">Episodes</div>
              <div data-testid="ql-episodes" className="text-base font-bold font-mono tabular-nums text-white">
                {stats.episodes}
              </div>
            </div>
            <div className="rounded-xl bg-slate-950/80 border border-slate-800/80 px-2.5 py-2">
              <div className="text-[10px] uppercase tracking-wider text-slate-400">Mean R(20)</div>
              <div data-testid="ql-mean-return" className="text-base font-bold font-mono tabular-nums text-emerald-300">
                {stats.meanReturn === null ? '—' : stats.meanReturn.toFixed(0)}
              </div>
            </div>
            <div className="rounded-xl bg-slate-950/80 border border-slate-800/80 px-2.5 py-2">
              <div className="text-[10px] uppercase tracking-wider text-slate-400">Success</div>
              <div data-testid="ql-success" className="text-base font-bold font-mono tabular-nums text-cyan-300">
                {(stats.successRate * 100).toFixed(0)}%
              </div>
            </div>
          </div>
          <div className="rounded-xl bg-slate-950/75 border border-slate-800/80 p-2">
            <div className="flex items-center justify-between text-[10px] font-mono text-slate-400 mb-1 px-1">
              <span className="text-emerald-300">● Episode Return</span>
              <span data-testid="ql-last-return">
                last {stats.lastReturn === null ? '—' : stats.lastReturn.toFixed(0)}
              </span>
            </div>
            <ReturnSparkline returns={stats.returns} />
          </div>
          <p data-testid="ql-greedy" className="text-[11px] text-slate-400 leading-snug">
            {greedyLabel(greedy)}
          </p>
        </div>

        <div className="lab-panel rounded-2xl p-3.5 space-y-3 text-xs">
          <label className="block space-y-1">
            <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">Arena</span>
            <select
              data-testid="ql-arena-select"
              value={arenaId}
              onChange={(e) => {
                sfx.playClick();
                rebuildArena(e.target.value as ArenaId);
              }}
              className="w-full rounded-xl bg-slate-950/90 border border-slate-700/80 px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-cyan-400/70"
            >
              {ARENA_ORDER.map((id) => (
                <option key={id} value={id}>
                  {ARENA_NAMES[id]}
                </option>
              ))}
            </select>
          </label>

          <div className="space-y-1.5">
            <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">Algorithm</span>
            <div className="grid grid-cols-1 gap-1.5">
              {ALGO_ORDER.map((id) => {
                const meta = ALGO_META[id];
                const active = algo === id;
                return (
                  <button
                    key={id}
                    type="button"
                    data-testid={`algo-${id}`}
                    aria-pressed={active}
                    onClick={() => {
                      sfx.playClick();
                      setAlgo(id);
                      engineRef.current!.setParams({ algo: id });
                      engineRef.current!.resetLearning();
                      refreshStats();
                    }}
                    className={`rounded-xl px-3 py-2 text-left border transition ${
                      active
                        ? 'bg-emerald-500/18 text-emerald-100 border-emerald-400/50'
                        : 'bg-slate-950/75 text-slate-300 border-slate-800 hover:border-slate-600'
                    }`}
                  >
                    <div className="text-xs font-semibold">{meta.label}</div>
                    <div className="text-[10.5px] font-mono text-slate-400 mt-0.5 break-words">{meta.formula}</div>
                  </button>
                );
              })}
            </div>
            <p className="text-[10.5px] text-slate-500 leading-snug">{ALGO_META[algo].description}</p>
          </div>

          {sliderRow(
            <>
              Learning Rate <span className="normal-case">(α)</span>
            </>,
            alpha,
            alpha.toFixed(2),
            'ql-alpha',
            0.01,
            1,
            0.01,
            'text-cyan-300',
            (v) => {
              setAlpha(v);
              engineRef.current!.setParams({ alpha: v });
            },
          )}
          {sliderRow(
            <>
              Discount <span className="normal-case">(γ)</span>
            </>,
            gamma,
            gamma.toFixed(2),
            'ql-gamma',
            0.5,
            0.99,
            0.01,
            'text-amber-300',
            (v) => {
              setGamma(v);
              engineRef.current!.setParams({ gamma: v });
            },
          )}
          {sliderRow(
            <>
              Explore <span className="normal-case">(ε)</span>
            </>,
            epsilon,
            epsilon.toFixed(2),
            'ql-epsilon',
            0,
            1,
            0.01,
            'text-violet-300',
            (v) => {
              setEpsilon(v);
              engineRef.current!.setParams({ epsilon: v });
            },
          )}
          {sliderRow(
            'Speed',
            speed,
            `${speed} steps/frame`,
            'ql-speed',
            1,
            40,
            1,
            'text-slate-300',
            (v) => setSpeed(v),
          )}
        </div>

        <div className="lab-panel rounded-2xl p-3.5 space-y-2 text-xs">
          <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">Paint Brush</span>
          <div className="grid grid-cols-3 gap-1.5">
            {TOOLS.map((entry) => {
              const Icon = entry.icon;
              const active = tool === entry.id;
              return (
                <button
                  key={entry.id}
                  type="button"
                  data-testid={`ql-tool-${entry.id}`}
                  aria-pressed={active}
                  onClick={() => {
                    sfx.playClick();
                    setTool(entry.id);
                  }}
                  className={`inline-flex items-center justify-center gap-1.5 rounded-lg py-1.5 text-[11px] font-semibold border transition ${
                    active
                      ? 'bg-cyan-500/20 text-cyan-100 border-cyan-400/55'
                      : 'bg-slate-950/75 text-slate-300 border-slate-800 hover:border-slate-600'
                  }`}
                >
                  <Icon className="w-3 h-3 shrink-0" />
                  <span>{entry.label}</span>
                </button>
              );
            })}
          </div>
          <p className="text-[10.5px] text-slate-500 leading-snug">
            Any edit clears the Q-table so the agent relearns the new world. The start tile can be moved but not
            overwritten.
          </p>
        </div>
      </aside>
    </div>
  );
}
