import { useEffect, useMemo, useRef, useState } from 'react';
import {
  KERNEL_META,
  PATTERN_META,
  generatePattern,
  resolveKernel,
  runConvolutionPipeline,
  type KernelId,
  type PatternId,
} from '../ml';
import type { CreatorStudioConfig } from '../types/lab';
import { getCreatorFrameClasses } from './capture/canvasChrome';
import { useAnimatedCanvas, type CanvasDrawFn } from './useAnimatedCanvas';
import { ConvolutionSidebar } from './convolution/ConvolutionSidebar';
import { ConvolutionToolbar } from './convolution/ConvolutionToolbar';
import {
  SIZE,
  drawConvolutionScene,
  stampPixel,
  type Anim,
  type Layout,
  type Scene,
} from './convolution/drawConvolutionScene';

export interface ConvolutionLabProps {
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  creatorConfig: CreatorStudioConfig;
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

  const handlePattern = (id: PatternId) => {
    if (id === 'custom' && patternId !== 'custom') {
      customGridRef.current = generatePattern('custom', SIZE);
      setCustomVersion((v) => v + 1);
    }
    setPatternId(id);
    restartSweep();
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_350px] gap-4 items-start">
      {/* Left: animated convolution stage */}
      <div className="min-w-0 space-y-3">
        <ConvolutionToolbar
          isPlaying={isPlaying}
          onTogglePlay={() => setIsPlaying((p) => !p)}
          onRestart={restartSweep}
          eraseMode={eraseMode}
          onToggleErase={() => setEraseMode((v) => !v)}
          onClear={() => {
            customGridRef.current = new Float32Array(SIZE * SIZE);
            setPatternId('custom');
            setCustomVersion((v) => v + 1);
          }}
        />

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
          input grid (right-click erases) to run the same fixed filter pipeline on your own shape.
        </p>
      </div>

      <ConvolutionSidebar
        readout={readout}
        convSize={result.convSize}
        speed={speed}
        onSpeed={setSpeed}
        patternId={patternId}
        onPattern={handlePattern}
        kernelId={kernelId}
        onKernel={(id) => {
          setKernelId(id);
          restartSweep();
        }}
        spec={spec}
        onKernelCell={handleKernelCell}
      />
    </div>
  );
}
