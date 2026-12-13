import { CONV_GRID_SIZE, evaluateWindow, type ConvolutionResult, type KernelSpec } from '../../ml';
import type { CreatorStudioConfig } from '../../types/lab';
import { drawCreatorCanvasChrome } from '../capture/canvasChrome';
import { clamp01, creatorReserves, lerp, paintLabBackdrop } from '../useAnimatedCanvas';

export const SIZE = CONV_GRID_SIZE;
const FONT_MONO = 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace';
const HOLD_MS = 1500;

interface Rect {
  x: number;
  y: number;
  size: number;
}

export interface Layout {
  input: Rect;
  conv: Rect;
  relu: Rect;
  pool: Rect;
  readout: { x: number; y: number; w: number; h: number };
  labelH: number;
}

export interface Anim {
  /** Fractional index of the output pixel the kernel is currently computing (row-major). */
  pos: number;
  lastT: number;
  holdUntil: number;
}

export interface Scene {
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

/** Paints input, sliding window, live dot product, feature map, ReLU and max-pool panels. */
export function drawConvolutionScene(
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

export function stampPixel(grid: Float32Array, x: number, y: number, value: number): void {
  if (x >= 0 && x < SIZE && y >= 0 && y < SIZE) grid[y * SIZE + x] = value;
}
