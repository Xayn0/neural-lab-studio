import { useEffect, useMemo, useRef, useState } from 'react';
import { Eraser, Pause, Play, RotateCcw, Trash2 } from 'lucide-react';
import {
  CONV_GRID_SIZE,
  KERNEL_META,
  KERNEL_ORDER,
  PATTERN_META,
  evaluateWindow,
  generatePattern,
  resolveKernel,
  runConvolutionPipeline,
  type ConvolutionResult,
  type KernelId,
  type KernelSpec,
  type PatternId,
} from '../ml';
import type { CreatorStudioConfig } from '../types/lab';
import { sfx } from '../audio/sfx';
import { drawCreatorCanvasChrome, getCreatorFrameClasses } from './CreatorBar';
import {
  clamp01,
  creatorReserves,
  lerp,
  paintLabBackdrop,
  useAnimatedCanvas,
  type CanvasDrawFn,
} from './useAnimatedCanvas';

export interface ConvolutionLabProps {
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  creatorConfig: CreatorStudioConfig;
}

const SIZE = CONV_GRID_SIZE;
const FONT_MONO = 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace';
const HOLD_MS = 1500;

interface Rect {
  x: number;
  y: number;
  size: number;
}

interface Layout {
  input: Rect;
  conv: Rect;
  relu: Rect;
  pool: Rect;
  readout: { x: number; y: number; w: number; h: number };
  labelH: number;
}

interface Anim {
  /** Fractional index of the output pixel the kernel is currently computing (row-major). */
  pos: number;
  lastT: number;
  holdUntil: number;
}

interface Scene {
  input: Float32Array;
  spec: KernelSpec;
  result: ConvolutionResult;
  playing: boolean;
  speed: number;
  patternLabel: string;
  creatorConfig: CreatorStudioConfig;
}

function computeLayout(width: number, height: number, top: number, bottom: number, side: number): Layout {
  const labelH = 14;
  const gap = 8;
  const cw = Math.max(120, width - side * 2);
  const ch = Math.max(120, height - top - bottom);
  const wide = width >= height * 1.1;

  if (wide) {
    const inputSide = Math.max(60, Math.min(ch - labelH, cw * 0.42));
    const rightX = side + inputSide + 16;
    const rightW = Math.max(100, side + cw - rightX);
    const readoutH = Math.min(ch * 0.55, Math.max(90, Math.min(ch * 0.4, 150)));
    const mapsSide = Math.max(36, Math.min((rightW - gap * 2) / 3, ch - readoutH - labelH - 10));
    const groupW = mapsSide * 3 + gap * 2;
    const mapsX = rightX + Math.max(0, (rightW - groupW) / 2);
    const mapsY = top + readoutH + 8 + labelH;
    return {
      input: { x: side, y: top + labelH + Math.max(0, (ch - labelH - inputSide) / 2), size: inputSide },
      readout: { x: rightX, y: top, w: rightW, h: readoutH },
      conv: { x: mapsX, y: mapsY, size: mapsSide },
      relu: { x: mapsX + mapsSide + gap, y: mapsY, size: mapsSide },
      pool: { x: mapsX + (mapsSide + gap) * 2, y: mapsY, size: mapsSide },
      labelH,
    };
  }

  const readoutH = Math.max(64, Math.min(96, ch * 0.17));
  const mapsSide = Math.max(36, Math.min((cw - gap * 2) / 3, ch * 0.2));
  const remaining = ch - readoutH - mapsSide - labelH * 3 - gap * 3;
  const inputSide = Math.max(80, Math.min(remaining, cw * 0.92));
  const centerX = side + cw / 2;
  const inputY = top + labelH;
  const readoutY = inputY + inputSide + gap;
  const mapsY = readoutY + readoutH + gap + labelH;
  const groupW = mapsSide * 3 + gap * 2;
  const mapsX = centerX - groupW / 2;
  return {
    input: { x: centerX - inputSide / 2, y: inputY, size: inputSide },
    readout: { x: side, y: readoutY, w: cw, h: readoutH },
    conv: { x: mapsX, y: mapsY, size: mapsSide },
    relu: { x: mapsX + mapsSide + gap, y: mapsY, size: mapsSide },
    pool: { x: mapsX + (mapsSide + gap) * 2, y: mapsY, size: mapsSide },
    labelH,
  };
}

function fmtNum(v: number): string {
  if (Math.abs(v) < 1e-9) return '0';
  if (Number.isInteger(v)) return String(v);
  const s = Math.abs(v) >= 1 ? v.toFixed(1) : v.toFixed(2);
  return s.replace(/^(-?)0\./, '$1.');
}

function inkColor(v: number): string {
  const t = clamp01(v);
  return `rgb(${Math.round(lerp(14, 241, t))}, ${Math.round(lerp(22, 245, t))}, ${Math.round(lerp(42, 249, t))})`;
}

function divergingColor(v: number, peak: number): string {
  const n = peak > 1e-9 ? Math.max(-1, Math.min(1, v / peak)) : 0;
  const m = Math.abs(n);
  return n >= 0
    ? `rgb(${Math.round(lerp(12, 34, m))}, ${Math.round(lerp(19, 211, m))}, ${Math.round(lerp(36, 238, m))})`
    : `rgb(${Math.round(lerp(12, 251, m))}, ${Math.round(lerp(19, 113, m))}, ${Math.round(lerp(36, 133, m))})`;
}

function sequentialColor(v: number, peak: number): string {
  const t = peak > 1e-9 ? clamp01(v / peak) : 0;
  return `rgb(${Math.round(lerp(12, 190, t * t))}, ${Math.round(lerp(19, 245, t))}, ${Math.round(lerp(36, 252, t))})`;
}

function poolColor(v: number, peak: number): string {
  const t = peak > 1e-9 ? clamp01(v / peak) : 0;
  return `rgb(${Math.round(lerp(12, 253, t))}, ${Math.round(lerp(19, 224, t))}, ${Math.round(lerp(36, 71, t * t))})`;
}

function roundedRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number): void {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, Math.min(r, w / 2, h / 2));
}

function panelLabel(ctx: CanvasRenderingContext2D, text: string, x: number, y: number, color = '#94a3b8'): void {
  ctx.font = `600 9.5px ${FONT_MONO}`;
  ctx.fillStyle = color;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'bottom';
  ctx.fillText(text, x, y - 3);
}

/** Paints `side`×`side` cells; cells with index ≥ `visible` are drawn as a dim empty grid. */
function paintMap(
  ctx: CanvasRenderingContext2D,
  rect: Rect,
  side: number,
  visible: number,
  colorOf: (index: number) => string,
): void {
  const cell = rect.size / side;
  ctx.fillStyle = '#080d1b';
  ctx.fillRect(rect.x, rect.y, rect.size, rect.size);
  const pad = cell >= 5 ? 0.4 : 0;
  for (let i = 0; i < side * side; i++) {
    if (i >= visible) continue;
    ctx.fillStyle = colorOf(i);
    ctx.fillRect(
      rect.x + (i % side) * cell + pad,
      rect.y + Math.floor(i / side) * cell + pad,
      cell - pad * 2 + 0.2,
      cell - pad * 2 + 0.2,
    );
  }
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.28)';
  ctx.lineWidth = 1;
  ctx.strokeRect(rect.x + 0.5, rect.y + 0.5, rect.size - 1, rect.size - 1);
}

function miniGrid(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  cell: number,
  values: number[],
  fill: (v: number) => string,
  textColor: (v: number) => string,
): void {
  for (let i = 0; i < 9; i++) {
    const cx = x + (i % 3) * cell;
    const cy = y + Math.floor(i / 3) * cell;
    ctx.fillStyle = fill(values[i]);
    ctx.fillRect(cx + 0.5, cy + 0.5, cell - 1, cell - 1);
    if (cell >= 11) {
      ctx.fillStyle = textColor(values[i]);
      ctx.font = `600 ${cell >= 20 ? 10 : 8.5}px ${FONT_MONO}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(fmtNum(values[i]), cx + cell / 2, cy + cell / 2 + 0.5, cell - 2);
    }
  }
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
  ctx.lineWidth = 1;
  ctx.strokeRect(x + 0.5, y + 0.5, cell * 3 - 1, cell * 3 - 1);
}

function drawConvolutionScene(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  timeMs: number,
  scene: Scene,
  anim: Anim,
  layoutOut: { current: Layout | null },
): void {
  const { input, spec, result, creatorConfig: cfg } = scene;
  const convSide = result.convSize;
  const total = convSide * convSide;

  // Advance the sweep (time-based so recordings stay smooth on any refresh rate).
  const dt = anim.lastT ? Math.min(64, timeMs - anim.lastT) : 16.67;
  anim.lastT = timeMs;
  if (scene.playing) {
    if (anim.pos >= total) {
      if (anim.holdUntil === 0) anim.holdUntil = timeMs + HOLD_MS;
      else if (timeMs >= anim.holdUntil) {
        anim.pos = 0;
        anim.holdUntil = 0;
      }
    } else {
      anim.pos = Math.min(total, anim.pos + (scene.speed * dt) / 16.67);
    }
  }
  const current = Math.min(total - 1, Math.floor(anim.pos));
  const done = Math.min(total, current + 1);
  const row = Math.floor(current / convSide);
  const col = current % convSide;

  paintLabBackdrop(ctx, width, height, '34, 211, 238');
  const { top, bottom, side } = creatorReserves(width, cfg.showHud, cfg.showFormula, cfg.watermark);
  const layout = computeLayout(width, height, top, bottom, side);
  layoutOut.current = layout;
  const { input: inRect, conv: convRect, relu: reluRect, pool: poolRect, readout } = layout;

  // ---- Input grid ----
  panelLabel(ctx, `INPUT ${SIZE}×${SIZE}`, inRect.x, inRect.y);
  paintMap(ctx, inRect, SIZE, SIZE * SIZE, (i) => inkColor(input[i]));

  // Spotlight: the 3×3 receptive field currently under the kernel.
  const inCell = inRect.size / SIZE;
  const wx = inRect.x + col * inCell;
  const wy = inRect.y + row * inCell;
  ctx.save();
  ctx.shadowColor = 'rgba(34, 211, 238, 0.95)';
  ctx.shadowBlur = 14;
  ctx.fillStyle = 'rgba(34, 211, 238, 0.2)';
  ctx.fillRect(wx, wy, inCell * 3, inCell * 3);
  ctx.strokeStyle = '#67e8f9';
  ctx.lineWidth = 2;
  ctx.strokeRect(wx, wy, inCell * 3, inCell * 3);
  ctx.restore();

  // ---- Feature map, ReLU, MaxPool ----
  const poolSide = result.poolSize;
  // Narrow panels (phones, 9:16) get short captions so neighbouring labels never collide.
  const shortLabels = convRect.size < 110;
  panelLabel(ctx, shortLabels ? 'FEATURE' : `FEATURE MAP ${convSide}×${convSide}`, convRect.x, convRect.y);
  paintMap(ctx, convRect, convSide, done, (i) => divergingColor(result.conv[i], result.convPeak));

  panelLabel(ctx, 'ReLU', reluRect.x, reluRect.y, '#67e8f9');
  paintMap(ctx, reluRect, convSide, done, (i) => sequentialColor(result.relu[i], result.reluPeak));

  panelLabel(ctx, shortLabels ? 'POOL' : `MAXPOOL ${poolSide}×${poolSide}`, poolRect.x, poolRect.y, '#fcd34d');
  paintMap(ctx, poolRect, poolSide, poolSide * poolSide, (i) => {
    const pr = Math.floor(i / poolSide);
    const pc = i % poolSide;
    const lastCell = (2 * pr + 1) * convSide + (2 * pc + 1);
    return lastCell < done ? poolColor(result.pooled[i], result.reluPeak) : '#080d1b';
  });

  // Highlight the pixel being computed in the feature map / ReLU, and its 2×2 pool window.
  const convCell = convRect.size / convSide;
  ctx.save();
  ctx.strokeStyle = '#fde047';
  ctx.lineWidth = 1.6;
  ctx.strokeRect(convRect.x + col * convCell - 0.5, convRect.y + row * convCell - 0.5, convCell + 1, convCell + 1);
  ctx.strokeRect(reluRect.x + col * convCell - 0.5, reluRect.y + row * convCell - 0.5, convCell + 1, convCell + 1);
  const pr = Math.min(poolSide - 1, Math.floor(row / 2));
  const pc = Math.min(poolSide - 1, Math.floor(col / 2));
  ctx.strokeStyle = 'rgba(252, 211, 77, 0.9)';
  ctx.setLineDash([3, 2]);
  ctx.strokeRect(reluRect.x + pc * 2 * convCell, reluRect.y + pr * 2 * convCell, convCell * 2, convCell * 2);
  const poolCell = poolRect.size / poolSide;
  ctx.setLineDash([]);
  ctx.strokeRect(poolRect.x + pc * poolCell - 0.5, poolRect.y + pr * poolCell - 0.5, poolCell + 1, poolCell + 1);

  // Trace line from the receptive field to its feature-map pixel.
  ctx.beginPath();
  ctx.moveTo(wx + inCell * 1.5, wy + inCell * 1.5);
  ctx.lineTo(convRect.x + (col + 0.5) * convCell, convRect.y + (row + 0.5) * convCell);
  ctx.strokeStyle = 'rgba(103, 232, 249, 0.3)';
  ctx.lineWidth = 1;
  ctx.setLineDash([4, 4]);
  ctx.stroke();
  ctx.restore();

  // ---- Live dot-product readout ----
  const win = evaluateWindow(input, SIZE, spec, row, col);
  const cellSize = Math.max(10, Math.min(26, Math.floor((readout.w - 40) / 9), Math.floor((readout.h - 40) / 3)));
  const gridW = cellSize * 3;
  const opW = Math.max(12, Math.min(20, (readout.w - gridW * 3) / 4));
  const groupW = gridW * 3 + opW * 2;
  const gx = readout.x + Math.max(8, (readout.w - groupW) / 2);
  const gy = readout.y + 22;

  roundedRect(ctx, readout.x, readout.y, readout.w, readout.h, 10);
  ctx.fillStyle = 'rgba(9, 14, 28, 0.88)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
  ctx.lineWidth = 1;
  ctx.stroke();

  ctx.font = `700 9.5px ${FONT_MONO}`;
  ctx.fillStyle = '#67e8f9';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillText(`Σ I·K at (r=${row}, c=${col})`, readout.x + 10, readout.y + 11, readout.w - 20);

  miniGrid(ctx, gx, gy, cellSize, win.patch, inkColor, (v) => (v > 0.5 ? '#0b1220' : '#94a3b8'));
  ctx.fillStyle = '#e2e8f0';
  ctx.font = `700 ${Math.min(16, cellSize)}px ${FONT_MONO}`;
  ctx.textAlign = 'center';
  ctx.fillText('⊙', gx + gridW + opW / 2, gy + (cellSize * 3) / 2);
  const kernelPeak = win.kernel.reduce((m, v) => Math.max(m, Math.abs(v)), 0) || 1;
  miniGrid(ctx, gx + gridW + opW, gy, cellSize, win.kernel, (v) => divergingColor(v, kernelPeak), () => '#f8fafc');
  ctx.fillStyle = '#e2e8f0';
  ctx.fillText('=', gx + gridW * 2 + opW * 1.5, gy + (cellSize * 3) / 2);
  const prodPeak = win.products.reduce((m, v) => Math.max(m, Math.abs(v)), 0) || 1;
  miniGrid(ctx, gx + (gridW + opW) * 2, gy, cellSize, win.products, (v) => divergingColor(v, prodPeak), () => '#f8fafc');

  ctx.font = `700 ${readout.w < 280 ? 9.5 : 11}px ${FONT_MONO}`;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  const sumY = gy + cellSize * 3 + 12;
  if (win.dotY !== undefined) {
    ctx.fillStyle = '#fcd34d';
    ctx.fillText(
      `Gx=${win.dot.toFixed(2)}  Gy=${win.dotY.toFixed(2)}  |G|=${win.value.toFixed(2)}`,
      readout.x + 10,
      sumY,
      readout.w - 20,
    );
  } else {
    ctx.fillStyle = win.dot >= 0 ? '#67e8f9' : '#fda4af';
    ctx.fillText(
      `Σ = ${win.dot.toFixed(2)}  →  ReLU = ${Math.max(0, win.dot).toFixed(2)}`,
      readout.x + 10,
      sumY,
      readout.w - 20,
    );
  }

  const progress = Math.round((done / total) * 100);
  drawCreatorCanvasChrome(ctx, width, height, cfg, {
    labTitle: 'Convolution Lab',
    subtitle: `${scene.patternLabel} ⊛ ${spec.name}`,
    formula: 'Σᵢⱼ I(r+i, c+j)·K(i, j) → ReLU → MaxPool 2×2',
    accentColor: '#22d3ee',
    metrics: [`px ${row},${col}`, `${progress}%`],
  });
}

function stampPixel(grid: Float32Array, x: number, y: number, value: number): void {
  if (x >= 0 && x < SIZE && y >= 0 && y < SIZE) grid[y * SIZE + x] = value;
}

export function ConvolutionLab({ canvasRef, creatorConfig }: ConvolutionLabProps) {
  const [patternId, setPatternId] = useState<PatternId>('digit-8');
  const [kernelId, setKernelId] = useState<KernelId>('sobel-x');
  const [customKernel, setCustomKernel] = useState<number[]>(() => KERNEL_META.custom.weights.slice());
  const [customVersion, setCustomVersion] = useState(0);
  const [isPlaying, setIsPlaying] = useState(true);
  const [speed, setSpeed] = useState(3);
  const [eraseMode, setEraseMode] = useState(false);
  const [readout, setReadout] = useState({ row: 0, col: 0, percent: 0 });

  const customGridRef = useRef<Float32Array>(generatePattern('custom', SIZE));
  const animRef = useRef<Anim>({ pos: 0, lastT: 0, holdUntil: 0 });
  const layoutRef = useRef<Layout | null>(null);
  const paintRef = useRef<{ active: boolean; value: number; lastX: number; lastY: number }>({
    active: false,
    value: 1,
    lastX: -1,
    lastY: -1,
  });

  const input = useMemo(
    () => (patternId === 'custom' ? customGridRef.current : generatePattern(patternId, SIZE)),
    // customVersion forces a fresh pipeline after in-place paint edits.
    [patternId, customVersion],
  );
  const spec = useMemo(() => resolveKernel(kernelId, customKernel), [kernelId, customKernel]);
  const result = useMemo(
    () => runConvolutionPipeline(input, SIZE, spec),
    [input, spec, customVersion],
  );

  const patternLabel = PATTERN_META.find((p) => p.id === patternId)?.label ?? patternId;
  const scene: Scene = { input, spec, result, playing: isPlaying, speed, patternLabel, creatorConfig };
  const draw: CanvasDrawFn = (ctx, w, h, t) =>
    drawConvolutionScene(ctx, w, h, t, scene, animRef.current, layoutRef);
  const containerRef = useAnimatedCanvas(canvasRef, draw);

  // Mirror the animation position into React a few times per second for the text readout.
  useEffect(() => {
    const id = window.setInterval(() => {
      const side = result.convSize;
      const total = side * side;
      const current = Math.min(total - 1, Math.floor(animRef.current.pos));
      setReadout((prev) => {
        const next = {
          row: Math.floor(current / side),
          col: current % side,
          percent: Math.round(((current + 1) / total) * 100),
        };
        return prev.row === next.row && prev.col === next.col && prev.percent === next.percent ? prev : next;
      });
    }, 120);
    return () => window.clearInterval(id);
  }, [result.convSize]);

  const restartSweep = () => {
    animRef.current.pos = 0;
    animRef.current.holdUntil = 0;
  };

  // Painting on a built-in pattern first copies it into the editable grid; the ref guards against re-copying
  // before React has committed the switch to 'custom'.
  const patternRef = useRef(patternId);
  patternRef.current = patternId;
  const ensureCustomGrid = () => {
    if (patternRef.current !== 'custom') {
      customGridRef.current = generatePattern(patternRef.current, SIZE);
      patternRef.current = 'custom';
      setPatternId('custom');
    }
  };

  const pixelFromEvent = (e: React.PointerEvent<HTMLCanvasElement>): { x: number; y: number } | null => {
    const layout = layoutRef.current;
    const canvas = canvasRef.current;
    if (!layout || !canvas) return null;
    const bounds = canvas.getBoundingClientRect();
    const lx = e.clientX - bounds.left;
    const ly = e.clientY - bounds.top;
    const { x, y, size } = layout.input;
    if (lx < x || ly < y || lx >= x + size || ly >= y + size) return null;
    return {
      x: Math.min(SIZE - 1, Math.floor(((lx - x) / size) * SIZE)),
      y: Math.min(SIZE - 1, Math.floor(((ly - y) / size) * SIZE)),
    };
  };

  const paintAt = (px: number, py: number, value: number) => {
    ensureCustomGrid();
    const grid = customGridRef.current;
    const last = paintRef.current;
    // Interpolate between pointer samples so fast strokes stay continuous.
    const steps = last.lastX < 0 ? 1 : Math.max(Math.abs(px - last.lastX), Math.abs(py - last.lastY), 1);
    for (let s = 1; s <= steps; s++) {
      const t = s / steps;
      const ix = Math.round(last.lastX < 0 ? px : last.lastX + (px - last.lastX) * t);
      const iy = Math.round(last.lastY < 0 ? py : last.lastY + (py - last.lastY) * t);
      stampPixel(grid, ix, iy, value);
    }
    last.lastX = px;
    last.lastY = py;
    setCustomVersion((v) => v + 1);
  };

  const handleKernelCell = (index: number, value: number) => {
    if (!Number.isFinite(value)) return;
    const base = kernelId === 'custom' ? customKernel : spec.weights;
    const next = base.slice();
    next[index] = Math.max(-9, Math.min(9, value));
    setCustomKernel(next);
    setKernelId('custom');
    restartSweep();
  };

  const kernelBtn = (id: KernelId) => {
    const active = kernelId === id;
    return (
      <button
        key={id}
        type="button"
        data-testid={`conv-kernel-${id}`}
        aria-pressed={active}
        title={KERNEL_META[id].description}
        onClick={() => {
          sfx.playClick();
          setKernelId(id);
          restartSweep();
        }}
        className={`rounded-lg px-2 py-1.5 text-left text-[11px] font-semibold border transition truncate ${
          active
            ? 'bg-cyan-500/20 text-cyan-100 border-cyan-400/55'
            : 'bg-slate-950/75 text-slate-300 border-slate-800 hover:border-slate-600'
        }`}
      >
        {KERNEL_META[id].name}
      </button>
    );
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_350px] gap-4 items-start">
      {/* Left: animated convolution stage */}
      <div className="min-w-0 space-y-3">
        <div className="lab-panel rounded-2xl p-2.5 sm:px-3.5 flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              data-testid="btn-conv-play"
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
              <span>{isPlaying ? 'Pause Sweep' : 'Sweep Kernel'}</span>
            </button>
            <button
              type="button"
              data-testid="btn-conv-restart"
              onClick={() => {
                sfx.playClick();
                restartSweep();
              }}
              className="inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 text-xs font-medium bg-slate-900/80 text-slate-300 border border-slate-700/70 hover:text-white hover:border-slate-500 transition"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>Restart</span>
            </button>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              data-testid="btn-conv-erase"
              aria-pressed={eraseMode}
              onClick={() => {
                sfx.playClick();
                setEraseMode((v) => !v);
              }}
              className={`inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 text-xs font-semibold border transition ${
                eraseMode
                  ? 'bg-rose-500/20 text-rose-200 border-rose-400/50'
                  : 'bg-cyan-500/15 text-cyan-200 border-cyan-400/45'
              }`}
              title="Click or drag on the input grid to draw. Right-click erases."
            >
              <Eraser className="w-3.5 h-3.5" />
              <span>Brush: {eraseMode ? 'Erase' : 'Draw'}</span>
            </button>
            <button
              type="button"
              data-testid="btn-conv-clear"
              onClick={() => {
                sfx.playClick();
                customGridRef.current = new Float32Array(SIZE * SIZE);
                setPatternId('custom');
                setCustomVersion((v) => v + 1);
              }}
              className="inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 text-xs font-medium bg-slate-900/80 text-slate-300 border border-slate-700/70 hover:text-white hover:border-slate-500 transition"
            >
              <Trash2 className="w-3.5 h-3.5" />
              <span>Clear</span>
            </button>
          </div>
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
            aria-label="Convolution lab canvas: a 3×3 kernel slides across the input grid and fills the feature map, ReLU and max-pool panels."
            className="block w-full h-full cursor-crosshair touch-none"
            onContextMenu={(e) => e.preventDefault()}
            onPointerDown={(e) => {
              const hit = pixelFromEvent(e);
              if (!hit) return;
              e.currentTarget.setPointerCapture?.(e.pointerId);
              const value = e.button === 2 || eraseMode ? 0 : 1;
              paintRef.current = { active: true, value, lastX: -1, lastY: -1 };
              paintAt(hit.x, hit.y, value);
            }}
            onPointerMove={(e) => {
              if (!paintRef.current.active) return;
              const hit = pixelFromEvent(e);
              if (hit) paintAt(hit.x, hit.y, paintRef.current.value);
            }}
            onPointerUp={() => {
              paintRef.current.active = false;
            }}
            onPointerCancel={() => {
              paintRef.current.active = false;
            }}
          />
        </div>

        <p className="text-[11px] text-slate-400 px-1">
          <span className="text-slate-200 font-medium">{spec.name}:</span> {spec.description} Draw directly on the
          input grid (right-click erases) to feed the network your own shape.
        </p>
      </div>

      {/* Right: patterns, kernels and sweep controls */}
      <aside className="min-w-0 space-y-3">
        <div className="lab-panel rounded-2xl p-3.5 space-y-2">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-300">Live Window</h2>
            <span className="text-[10px] font-mono text-slate-400">stride 1 · valid padding</span>
          </div>
          <div
            data-testid="conv-readout"
            className="rounded-xl bg-slate-950/80 border border-slate-800/80 px-3 py-2 font-mono text-[11px] tabular-nums text-slate-200"
          >
            pixel (r={readout.row}, c={readout.col}) · {readout.percent}% of {result.convSize}×{result.convSize}
          </div>
          <label className="block space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
                Sweep Speed
              </span>
              <span className="font-mono tabular-nums text-cyan-300 text-xs">{speed} px/frame</span>
            </div>
            <input
              type="range"
              data-testid="conv-speed-slider"
              min={1}
              max={12}
              step={1}
              value={speed}
              onChange={(e) => setSpeed(Number(e.target.value))}
              className="w-full lab-range"
            />
          </label>
        </div>

        <div className="lab-panel rounded-2xl p-3.5 space-y-2 text-xs">
          <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">Input Pattern</span>
          <div className="grid grid-cols-2 gap-1.5">
            {PATTERN_META.map((p) => {
              const active = patternId === p.id;
              return (
                <button
                  key={p.id}
                  type="button"
                  data-testid={`conv-pattern-${p.id}`}
                  aria-pressed={active}
                  onClick={() => {
                    sfx.playClick();
                    if (p.id === 'custom' && patternId !== 'custom') {
                      customGridRef.current = generatePattern('custom', SIZE);
                      setCustomVersion((v) => v + 1);
                    }
                    setPatternId(p.id);
                    restartSweep();
                  }}
                  className={`rounded-lg px-2 py-1.5 text-left text-[11px] font-semibold border transition truncate ${
                    active
                      ? 'bg-violet-500/20 text-violet-100 border-violet-400/55'
                      : 'bg-slate-950/75 text-slate-300 border-slate-800 hover:border-slate-600'
                  }`}
                >
                  {p.label}
                </button>
              );
            })}
          </div>
        </div>

        <div className="lab-panel rounded-2xl p-3.5 space-y-2 text-xs">
          <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">Kernel (10)</span>
          <div className="grid grid-cols-2 gap-1.5">{KERNEL_ORDER.map(kernelBtn)}</div>

          <div className="pt-1 space-y-1.5">
            <span className="text-[10px] uppercase tracking-wider text-slate-500 font-semibold">
              3×3 Matrix (editable)
            </span>
            <div className="grid grid-cols-3 gap-1.5">
              {spec.weights.map((w, i) => (
                <input
                  key={i}
                  type="number"
                  step={0.5}
                  min={-9}
                  max={9}
                  data-testid={`conv-kernel-cell-${i}`}
                  aria-label={`Kernel weight row ${Math.floor(i / 3) + 1} column ${(i % 3) + 1}`}
                  value={Number(w.toFixed(3))}
                  onChange={(e) => handleKernelCell(i, e.target.valueAsNumber)}
                  className="w-full min-w-0 rounded-lg bg-slate-950/90 border border-slate-700/80 px-1.5 py-1.5 text-center text-[11px] font-mono text-slate-100 focus:outline-none focus:border-cyan-400/70"
                />
              ))}
            </div>
            {spec.kind === 'magnitude' && (
              <p className="text-[10.5px] text-slate-500 leading-snug">
                Edge Magnitude combines this Sobel X matrix with Sobel Y: |G| = √(Gx² + Gy²).
              </p>
            )}
          </div>
        </div>
      </aside>
    </div>
  );
}
