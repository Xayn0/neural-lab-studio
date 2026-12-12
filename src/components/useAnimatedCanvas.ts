import { useEffect, useRef } from 'react';

export type CanvasDrawFn = (
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  timeMs: number,
) => void;

/**
 * Drives a HiDPI lab canvas at the display refresh rate (so `captureStream(60)` records smoothly) and keeps its
 * backing store in sync with the container size. `draw` always sees the freshest props because it is read through
 * a ref, so a re-render never tears down the animation loop or the ResizeObserver.
 */
export function useAnimatedCanvas(
  canvasRef: React.RefObject<HTMLCanvasElement | null>,
  draw: CanvasDrawFn,
): React.RefObject<HTMLDivElement | null> {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const drawRef = useRef<CanvasDrawFn>(draw);
  drawRef.current = draw;

  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    let rafId: number | null = null;
    let width = Math.max(240, container.clientWidth || 560);
    let height = Math.max(240, container.clientHeight || 420);

    const frame = (timeMs: number) => {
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
      try {
        drawRef.current(ctx, width, height, timeMs);
      } finally {
        ctx.restore();
      }
      rafId = window.requestAnimationFrame(frame);
    };

    const syncSize = () => {
      const rect = container.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        width = rect.width;
        height = rect.height;
      }
      if (rafId === null) rafId = window.requestAnimationFrame(frame);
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

  return containerRef;
}

/** Deep lab backdrop shared by the new canvases: near-black fill plus a soft accent glow. */
export function paintLabBackdrop(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  accentRgb: string,
): void {
  ctx.fillStyle = '#060913';
  ctx.fillRect(0, 0, width, height);
  const glow = ctx.createRadialGradient(
    width * 0.5,
    height * 0.42,
    12,
    width * 0.5,
    height * 0.5,
    Math.max(width, height) * 0.7,
  );
  glow.addColorStop(0, `rgba(${accentRgb}, 0.11)`);
  glow.addColorStop(0.55, 'rgba(49, 46, 129, 0.1)');
  glow.addColorStop(1, 'rgba(6, 9, 19, 1)');
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, width, height);
}

/** Vertical room reserved for the Creator Studio HUD (top) and formula/watermark pills (bottom). */
export function creatorReserves(
  width: number,
  showHud: boolean,
  showFormula: boolean,
  watermark: string,
): { top: number; bottom: number; side: number } {
  const compact = width < 400;
  return {
    top: showHud ? (compact ? 54 : 60) : 18,
    bottom: showFormula || watermark ? 40 : 16,
    side: compact ? 10 : 18,
  };
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}
