import { useEffect, useRef } from 'react';
import type {
  CreatorStudioConfig,
  LandscapeId,
  OptimizerRacerState,
  SurfaceGrid,
} from '../types/lab';
import { getCreatorFrameClasses } from './capture/canvasChrome';
import { clamp, renderLandscapeScene, type ProjectedVertex } from './landscape/renderLandscapeScene';

export interface Landscape3DCanvasProps {
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  landscapeId: LandscapeId;
  surface: SurfaceGrid;
  racers: OptimizerRacerState[];
  creatorConfig: CreatorStudioConfig;
  /** Projects a 2D height-contour map onto the floor beneath the translucent 3D surface. */
  showContourFloor?: boolean;
  onDropAt: (x: number, y: number) => void;
}

export function Landscape3DCanvas({
  canvasRef,
  landscapeId,
  surface,
  racers,
  creatorConfig,
  showContourFloor = false,
  onDropAt,
}: Landscape3DCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const cameraRef = useRef({ yaw: -0.68, pitch: 0.62 });
  const dragRef = useRef<{
    active: boolean;
    startX: number;
    startY: number;
    lastX: number;
    lastY: number;
    moved: number;
  }>({
    active: false,
    startX: 0,
    startY: 0,
    lastX: 0,
    lastY: 0,
    moved: 0,
  });

  const projectedGridRef = useRef<ProjectedVertex[]>([]);
  const hitRadiusRef = useRef(24);
  const renderTriggerRef = useRef<() => void>(() => {});

  const stateRef = useRef({ landscapeId, surface, racers, creatorConfig, showContourFloor });
  stateRef.current = { landscapeId, surface, racers, creatorConfig, showContourFloor };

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

      const out = renderLandscapeScene(ctx, width, height, stateRef.current, cameraRef.current);
      projectedGridRef.current = out.projected;
      hitRadiusRef.current = out.hitRadius;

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
  }, [landscapeId, surface, racers, creatorConfig, showContourFloor]);

  const handleClickDrop = (clientX: number, clientY: number) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const bounds = canvas.getBoundingClientRect();
    const cx = clientX - bounds.left;
    const cy = clientY - bounds.top;

    const grid = projectedGridRef.current;
    let bestDist = Infinity;
    for (const v of grid) {
      const d = Math.hypot(v.sx - cx, v.sy - cy);
      if (d < bestDist) bestDist = d;
    }
    if (bestDist > hitRadiusRef.current) return;

    // Among vertices near the closest one on screen, prefer the frontmost so a click never snaps
    // to a valley hidden behind a ridge.
    let front: ProjectedVertex | null = null;
    for (const v of grid) {
      const d = Math.hypot(v.sx - cx, v.sy - cy);
      if (d <= bestDist + 10 && d <= hitRadiusRef.current && (!front || v.depth < front.depth)) {
        front = v;
      }
    }
    if (front) onDropAt(front.dx, front.dy);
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
        aria-label="3D gradient descent optimizer race canvas. Drag to orbit camera or click to drop optimizers."
        className="block w-full h-full cursor-grab active:cursor-grabbing touch-none"
        onPointerDown={(e) => {
          dragRef.current = {
            active: true,
            startX: e.clientX,
            startY: e.clientY,
            lastX: e.clientX,
            lastY: e.clientY,
            moved: 0,
          };
          e.currentTarget.setPointerCapture?.(e.pointerId);
        }}
        onPointerMove={(e) => {
          const d = dragRef.current;
          if (!d.active) return;
          const dx = e.clientX - d.lastX;
          const dy = e.clientY - d.lastY;
          d.lastX = e.clientX;
          d.lastY = e.clientY;
          d.moved += Math.hypot(dx, dy);

          cameraRef.current.yaw += dx * 0.0085;
          cameraRef.current.pitch = clamp(cameraRef.current.pitch + dy * 0.007, 0.22, 1.25);
          renderTriggerRef.current();
        }}
        onPointerUp={(e) => {
          const d = dragRef.current;
          d.active = false;
          if (d.moved < 6) {
            handleClickDrop(e.clientX, e.clientY);
          }
        }}
        onPointerCancel={() => {
          dragRef.current.active = false;
        }}
      />
    </div>
  );
}
