import { useEffect, useRef } from 'react';
import { GRID_EXTENT } from '../ml';
import type { CreatorStudioConfig, DataPoint, MlpConfig } from '../types/lab';
import { drawCreatorCanvasChrome, getCreatorFrameClasses } from './capture/canvasChrome';

export interface InspectedNeuron {
  layerIdx: number;
  neuronIdx: number;
}

export interface DecisionCanvasProps {
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  grid: Float32Array;
  gridResolution: number;
  neuronGrid: Float32Array | null;
  inspectedNeuron: InspectedNeuron | null;
  dataPoints: DataPoint[];
  epoch: number;
  loss: number;
  accuracy: number;
  mlpConfig: MlpConfig;
  creatorConfig: CreatorStudioConfig;
  paintLabel: 0 | 1;
  onPaintPoint: (x: number, y: number, label: 0 | 1) => void;
}

interface PlotRect {
  x: number;
  y: number;
  size: number;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

/**
 * Maps class probability p in [0, 1] to Rose (#f43f5e) <-> deep slate (#0a1020) <-> Cyan (#22d3ee).
 */
function probToRgb(p: number): [number, number, number] {
  const clamped = clamp(p, 0, 1);
  if (clamped < 0.5) {
    const t = Math.pow(1 - clamped * 2, 0.88);
    return [
      Math.round(lerp(11, 244, t)),
      Math.round(lerp(18, 63, t)),
      Math.round(lerp(36, 94, t)),
    ];
  }
  const t = Math.pow((clamped - 0.5) * 2, 0.88);
  return [
    Math.round(lerp(11, 34, t)),
    Math.round(lerp(18, 211, t)),
    Math.round(lerp(36, 238, t)),
  ];
}

/**
 * Maps single hidden neuron activation v in [-1, 1] to Violet/Rose <-> Obsidian <-> Amber/Cyan.
 */
function neuronValToRgb(v: number): [number, number, number] {
  const clamped = clamp(v, -1, 1);
  if (clamped < 0) {
    const t = Math.pow(-clamped, 0.85);
    return [
      Math.round(lerp(12, 192, t)),
      Math.round(lerp(16, 72, t)),
      Math.round(lerp(34, 242, t)),
    ];
  }
  const t = Math.pow(clamped, 0.85);
  return [
    Math.round(lerp(12, 251, t)),
    Math.round(lerp(16, 191, t)),
    Math.round(lerp(34, 36, t)),
  ];
}

/**
 * Draws smooth iso-contour segments via marching squares interpolation.
 */
function drawIsoContour(
  ctx: CanvasRenderingContext2D,
  values: Float32Array,
  res: number,
  threshold: number,
  rect: PlotRect,
  strokeGlow: string,
  strokeCore: string,
): void {
  if (res < 2 || values.length < res * res) return;
  const cellW = rect.size / (res - 1);
  const cellH = rect.size / (res - 1);

  const segments: Array<[number, number, number, number]> = [];

  for (let row = 0; row < res - 1; row++) {
    const y0 = rect.y + row * cellH;
    const y1 = y0 + cellH;
    const rowOff = row * res;
    const nextRowOff = (row + 1) * res;

    for (let col = 0; col < res - 1; col++) {
      const x0 = rect.x + col * cellW;
      const x1 = x0 + cellW;
      const tl = values[rowOff + col] - threshold;
      const tr = values[rowOff + col + 1] - threshold;
      const br = values[nextRowOff + col + 1] - threshold;
      const bl = values[nextRowOff + col] - threshold;

      const pts: Array<[number, number]> = [];
      if ((tl < 0) !== (tr < 0)) {
        const t = tl / (tl - tr || 1e-6);
        pts.push([x0 + t * cellW, y0]);
      }
      if ((tr < 0) !== (br < 0)) {
        const t = tr / (tr - br || 1e-6);
        pts.push([x1, y0 + t * cellH]);
      }
      if ((br < 0) !== (bl < 0)) {
        const t = br / (br - bl || 1e-6);
        pts.push([x1 - t * cellW, y1]);
      }
      if ((bl < 0) !== (tl < 0)) {
        const t = bl / (bl - tl || 1e-6);
        pts.push([x0, y1 - t * cellH]);
      }

      if (pts.length === 2) {
        segments.push([pts[0][0], pts[0][1], pts[1][0], pts[1][1]]);
      } else if (pts.length === 4) {
        segments.push([pts[0][0], pts[0][1], pts[1][0], pts[1][1]]);
        segments.push([pts[2][0], pts[2][1], pts[3][0], pts[3][1]]);
      }
    }
  }

  if (segments.length === 0) return;

  ctx.save();
  ctx.lineCap = 'round';

  ctx.beginPath();
  for (const [ax, ay, bx, by] of segments) {
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
  }
  ctx.strokeStyle = strokeGlow;
  ctx.lineWidth = 5;
  ctx.stroke();

  ctx.strokeStyle = strokeCore;
  ctx.lineWidth = 1.9;
  ctx.stroke();
  ctx.restore();
}

export function DecisionCanvas({
  canvasRef,
  grid,
  gridResolution,
  neuronGrid,
  inspectedNeuron,
  dataPoints,
  epoch,
  loss,
  accuracy,
  mlpConfig,
  creatorConfig,
  paintLabel,
  onPaintPoint,
}: DecisionCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);
  const plotRectRef = useRef<PlotRect>({ x: 0, y: 0, size: 1 });
  const isPaintingRef = useRef(false);
  const activeLabelRef = useRef<0 | 1>(paintLabel);
  const lastPaintedRef = useRef<{ x: number; y: number } | null>(null);
  const renderTriggerRef = useRef<() => void>(() => {});

  const stateRef = useRef({
    grid,
    gridResolution,
    neuronGrid,
    inspectedNeuron,
    dataPoints,
    epoch,
    loss,
    accuracy,
    mlpConfig,
    creatorConfig,
  });

  stateRef.current = {
    grid,
    gridResolution,
    neuronGrid,
    inspectedNeuron,
    dataPoints,
    epoch,
    loss,
    accuracy,
    mlpConfig,
    creatorConfig,
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    let rafId: number | null = null;
    let width = Math.max(240, container.clientWidth || 560);
    let height = Math.max(240, container.clientHeight || 420);

    const renderFrame = () => {
      rafId = null;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const targetW = Math.max(1, Math.round(width * dpr));
      const targetH = Math.max(1, Math.round(height * dpr));
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      ctx.save();
      ctx.scale(dpr, dpr);

      // Studio deep background
      ctx.fillStyle = '#060913';
      ctx.fillRect(0, 0, width, height);

      // Subtle radial studio glow
      const bgGrad = ctx.createRadialGradient(
        width * 0.5,
        height * 0.5,
        12,
        width * 0.5,
        height * 0.5,
        Math.max(width, height) * 0.65,
      );
      bgGrad.addColorStop(0, 'rgba(34, 211, 238, 0.08)');
      bgGrad.addColorStop(0.55, 'rgba(15, 23, 42, 0.25)');
      bgGrad.addColorStop(1, 'rgba(6, 9, 19, 0.98)');
      ctx.fillStyle = bgGrad;
      ctx.fillRect(0, 0, width, height);

      const s = stateRef.current;
      const topReserve = s.creatorConfig.showHud ? (width < 400 ? 52 : 58) : 16;
      const bottomReserve = s.creatorConfig.showFormula || s.creatorConfig.watermark ? 42 : 16;
      const sidePad = width < 400 ? 12 : 18;
      const availW = Math.max(120, width - sidePad * 2);
      const availH = Math.max(120, height - topReserve - bottomReserve);
      const plotSize = Math.min(availW, availH);
      const plotX = (width - plotSize) / 2;
      const plotY = topReserve + (availH - plotSize) / 2;
      const rect: PlotRect = { x: plotX, y: plotY, size: plotSize };
      plotRectRef.current = rect;

      // Prepare offscreen ImageData for smooth bilinear heatmap scaling
      const res = s.gridResolution;
      const activeGrid = s.neuronGrid ?? s.grid;
      const isNeuronSlice = Boolean(s.neuronGrid && s.inspectedNeuron);

      if (!offscreenRef.current && typeof document !== 'undefined') {
        offscreenRef.current = document.createElement('canvas');
      }
      const offscreen = offscreenRef.current;
      if (offscreen) {
        if (offscreen.width !== res || offscreen.height !== res) {
          offscreen.width = res;
          offscreen.height = res;
        }
        const offCtx = offscreen.getContext('2d');
        if (offCtx && typeof offCtx.createImageData === 'function') {
          const img = offCtx.createImageData(res, res);
          const buf = img.data;
          for (let i = 0; i < res * res; i++) {
            const val = activeGrid[i] ?? 0;
            const [r, g, b] = isNeuronSlice ? neuronValToRgb(val) : probToRgb(val);
            const idx = i * 4;
            buf[idx] = r;
            buf[idx + 1] = g;
            buf[idx + 2] = b;
            buf[idx + 3] = 242;
          }
          offCtx.putImageData(img, 0, 0);

          // Clip rounded plot frame
          ctx.save();
          const radius = 14;
          ctx.beginPath();
          ctx.roundRect(rect.x, rect.y, rect.size, rect.size, radius);
          ctx.clip();

          ctx.imageSmoothingEnabled = true;
          ctx.imageSmoothingQuality = 'high';
          ctx.drawImage(offscreen, rect.x, rect.y, rect.size, rect.size);

          // Subtle coordinate axes & blueprint grid inside plot
          ctx.strokeStyle = 'rgba(226, 232, 240, 0.08)';
          ctx.lineWidth = 1;
          for (let k = 1; k < 4; k++) {
            const gx = rect.x + (rect.size * k) / 4;
            const gy = rect.y + (rect.size * k) / 4;
            ctx.beginPath();
            ctx.moveTo(gx, rect.y);
            ctx.lineTo(gx, rect.y + rect.size);
            ctx.moveTo(rect.x, gy);
            ctx.lineTo(rect.x + rect.size, gy);
            ctx.stroke();
          }

          // Center axes
          const cx = rect.x + rect.size * 0.5;
          const cy = rect.y + rect.size * 0.5;
          ctx.strokeStyle = 'rgba(226, 232, 240, 0.16)';
          ctx.beginPath();
          ctx.moveTo(cx, rect.y);
          ctx.lineTo(cx, rect.y + rect.size);
          ctx.moveTo(rect.x, cy);
          ctx.lineTo(rect.x + rect.size, cy);
          ctx.stroke();

          // Iso-contour: p = 0.5 decision boundary or v = 0 neuron hyperplane
          if (isNeuronSlice) {
            drawIsoContour(
              ctx,
              activeGrid,
              res,
              0,
              rect,
              'rgba(251, 191, 36, 0.36)',
              'rgba(254, 243, 199, 0.95)',
            );
          } else {
            drawIsoContour(
              ctx,
              activeGrid,
              res,
              0.5,
              rect,
              'rgba(255, 255, 255, 0.34)',
              'rgba(255, 255, 255, 0.96)',
            );
          }

          // Crisp glowing data points
          const ptRadius = plotSize < 260 ? 3.2 : 4.2;
          for (const pt of s.dataPoints) {
            const px = rect.x + ((pt.x + GRID_EXTENT) / (2 * GRID_EXTENT)) * rect.size;
            const py = rect.y + ((GRID_EXTENT - pt.y) / (2 * GRID_EXTENT)) * rect.size;
            const isCyan = pt.label === 1;

            ctx.beginPath();
            ctx.arc(px, py, ptRadius + 2.2, 0, Math.PI * 2);
            ctx.fillStyle = isCyan ? 'rgba(34, 211, 238, 0.24)' : 'rgba(244, 63, 94, 0.24)';
            ctx.fill();

            ctx.beginPath();
            ctx.arc(px, py, ptRadius, 0, Math.PI * 2);
            ctx.fillStyle = isCyan ? '#22d3ee' : '#f43f5e';
            ctx.fill();
            ctx.lineWidth = 1.25;
            ctx.strokeStyle = '#060913';
            ctx.stroke();
          }

          ctx.restore();

          // Outer border on plot
          ctx.save();
          ctx.beginPath();
          ctx.roundRect(rect.x, rect.y, rect.size, rect.size, radius);
          ctx.strokeStyle = isNeuronSlice
            ? 'rgba(251, 191, 36, 0.55)'
            : 'rgba(148, 163, 184, 0.26)';
          ctx.lineWidth = 1.25;
          ctx.stroke();
          ctx.restore();
        }
      }

      const badge = s.inspectedNeuron
        ? `Inspecting L${s.inspectedNeuron.layerIdx}·N${s.inspectedNeuron.neuronIdx}`
        : null;

      drawCreatorCanvasChrome(ctx, width, height, s.creatorConfig, {
        labTitle: 'Backprop Arena',
        subtitle: `${s.mlpConfig.dataset.toUpperCase()} · ${s.mlpConfig.optimizer.toUpperCase()} · ${s.mlpConfig.activation} · [${s.mlpConfig.hiddenLayers.join(',')}]`,
        formula: 'L = mean BCE(p, y) + (λ/2)‖W‖²',
        accentColor: '#22d3ee',
        metrics: [
          `Ep ${s.epoch}`,
          `Loss ${s.loss.toFixed(3)}`,
          `Acc ${(s.accuracy * 100).toFixed(1)}%`,
        ],
        badge,
      });

      ctx.restore();
    };

    const scheduleRender = () => {
      if (rafId === null) {
        rafId = window.requestAnimationFrame(renderFrame);
      }
    };

    renderTriggerRef.current = scheduleRender;

    const syncSize = () => {
      const rect = container.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        width = rect.width;
        height = rect.height;
      }
      scheduleRender();
    };

    syncSize();

    let observer: ResizeObserver | null = null;
    if (typeof ResizeObserver !== 'undefined') {
      observer = new ResizeObserver(syncSize);
      observer.observe(container);
    }

    return () => {
      if (observer) observer.disconnect();
      if (rafId !== null) window.cancelAnimationFrame(rafId);
    };
  }, [canvasRef]);

  // Data changes only schedule a redraw; the ResizeObserver above is never torn down by training ticks.
  useEffect(() => {
    renderTriggerRef.current();
  }, [
    grid,
    gridResolution,
    neuronGrid,
    inspectedNeuron,
    dataPoints,
    epoch,
    loss,
    accuracy,
    mlpConfig,
    creatorConfig,
  ]);

  const toDomainCoords = (clientX: number, clientY: number): { x: number; y: number } | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const bounds = canvas.getBoundingClientRect();
    const cx = clientX - bounds.left;
    const cy = clientY - bounds.top;
    const rect = plotRectRef.current;
    if (
      cx < rect.x ||
      cx > rect.x + rect.size ||
      cy < rect.y ||
      cy > rect.y + rect.size ||
      rect.size <= 0
    ) {
      return null;
    }
    const nx = ((cx - rect.x) / rect.size) * 2 * GRID_EXTENT - GRID_EXTENT;
    const ny = GRID_EXTENT - ((cy - rect.y) / rect.size) * 2 * GRID_EXTENT;
    return { x: clamp(nx, -1, 1), y: clamp(ny, -1, 1) };
  };

  const paintAt = (clientX: number, clientY: number, label: 0 | 1, force: boolean) => {
    const pt = toDomainCoords(clientX, clientY);
    if (!pt) return;
    const prev = lastPaintedRef.current;
    if (!force && prev && Math.hypot(pt.x - prev.x, pt.y - prev.y) < 0.08) {
      return;
    }
    lastPaintedRef.current = pt;
    onPaintPoint(pt.x, pt.y, label);
  };

  return (
    <div
      ref={containerRef}
      className={`relative rounded-2xl overflow-hidden border border-slate-800/90 bg-[#060913] shadow-[0_0_40px_rgba(2,6,23,0.9)] select-none ${getCreatorFrameClasses(
        creatorConfig.aspect,
      )}`}
    >
      <canvas
        ref={canvasRef}
        data-testid="lab-canvas"
        aria-label="Backpropagation 2D decision boundary heatmap canvas"
        className="block w-full h-full cursor-crosshair touch-none"
        onContextMenu={(e) => e.preventDefault()}
        onPointerDown={(e) => {
          const label: 0 | 1 = e.button === 2 ? 0 : paintLabel;
          isPaintingRef.current = true;
          activeLabelRef.current = label;
          lastPaintedRef.current = null;
          e.currentTarget.setPointerCapture?.(e.pointerId);
          paintAt(e.clientX, e.clientY, label, true);
        }}
        onPointerMove={(e) => {
          if (!isPaintingRef.current) return;
          paintAt(e.clientX, e.clientY, activeLabelRef.current, false);
        }}
        onPointerUp={() => {
          isPaintingRef.current = false;
          lastPaintedRef.current = null;
        }}
        onPointerCancel={() => {
          isPaintingRef.current = false;
          lastPaintedRef.current = null;
        }}
      />
    </div>
  );
}
