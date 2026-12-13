import { useEffect, useRef } from 'react';
import { LANDSCAPE_META, evaluateLandscape } from '../ml';
import type {
  CreatorStudioConfig,
  LandscapeId,
  OptimizerRacerState,
  SurfaceGrid,
} from '../types/lab';
import { drawCreatorCanvasChrome, getCreatorFrameClasses } from './capture/canvasChrome';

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

interface ProjectedVertex {
  sx: number;
  sy: number;
  depth: number;
  wx: number;
  wy: number;
  wz: number;
  hNorm: number;
  dx: number;
  dy: number;
}

/** World-space height of the contour floor, just below the lowest possible surface point. */
const FLOOR_WZ = -0.64;
const FLOOR_CONTOUR_LEVELS = 14;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

/**
 * Height-gradient shading: deep indigo valleys -> cyan slopes -> warm amber ridges.
 */
function heightToColor(hNorm: number, shade: number): string {
  const h = clamp(hNorm, 0, 1);
  let r: number;
  let g: number;
  let b: number;

  if (h < 0.45) {
    const t = h / 0.45;
    r = lerp(24, 14, t);
    g = lerp(26, 142, t);
    b = lerp(74, 178, t);
  } else if (h < 0.78) {
    const t = (h - 0.45) / 0.33;
    r = lerp(14, 56, t);
    g = lerp(142, 206, t);
    b = lerp(178, 226, t);
  } else {
    const t = (h - 0.78) / 0.22;
    r = lerp(56, 245, t);
    g = lerp(206, 166, t);
    b = lerp(226, 35, t);
  }

  const lit = clamp(0.62 + shade * 0.52, 0.38, 1.25);
  return `rgb(${Math.min(255, Math.round(r * lit))}, ${Math.min(255, Math.round(g * lit))}, ${Math.min(
    255,
    Math.round(b * lit),
  )})`;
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

      // Deep lab backdrop
      ctx.fillStyle = '#060913';
      ctx.fillRect(0, 0, width, height);

      const glow = ctx.createRadialGradient(
        width * 0.5,
        height * 0.45,
        16,
        width * 0.5,
        height * 0.5,
        Math.max(width, height) * 0.7,
      );
      glow.addColorStop(0, 'rgba(34, 211, 238, 0.09)');
      glow.addColorStop(0.5, 'rgba(49, 46, 129, 0.14)');
      glow.addColorStop(1, 'rgba(6, 9, 19, 1)');
      ctx.fillStyle = glow;
      ctx.fillRect(0, 0, width, height);

      const {
        landscapeId: lId,
        surface: surf,
        racers: currentRacers,
        creatorConfig: cCfg,
        showContourFloor: contourFloor,
      } = stateRef.current;
      const meta = LANDSCAPE_META[lId];
      const { yaw, pitch } = cameraRef.current;

      const cosY = Math.cos(yaw);
      const sinY = Math.sin(yaw);
      const cosP = Math.cos(pitch);
      const sinP = Math.sin(pitch);

      const spanX = Math.max(1e-5, surf.maxX - surf.minX);
      const spanY = Math.max(1e-5, surf.maxY - surf.minY);
      const spanZ = Math.max(1e-5, surf.maxZ - surf.minZ);

      const topOffset = cCfg.showHud ? 26 : 6;
      const centerX = width * 0.5;
      const centerY = height * 0.54 + topOffset * 0.3;
      const baseScale = Math.min(width, height) * (cCfg.aspect === 'reels-9-16' ? 0.56 : 0.45);
      const camDist = 4.6;

      const normalizeZ = (z: number): number => {
        const raw = clamp((z - surf.minZ) / spanZ, 0, 1);
        // Gentle gamma compression brings subtle valleys into crisp view
        return Math.pow(raw, 0.72);
      };

      const projectPoint = (
        dx: number,
        dy: number,
        dz: number,
        zLift = 0,
        fixedWz: number | null = null,
      ): { sx: number; sy: number; depth: number; wx: number; wy: number; wz: number; hNorm: number } => {
        const wx = ((dx - surf.minX) / spanX - 0.5) * 2.4;
        const wy = ((dy - surf.minY) / spanY - 0.5) * 2.4;
        const hNorm = normalizeZ(dz);
        const wz = fixedWz !== null ? fixedWz : (hNorm - 0.38) * 1.35 + zLift;

        // Rotate around Z (yaw), then tilt by pitch
        const rx = wx * cosY - wy * sinY;
        const ry = wx * sinY + wy * cosY;

        const ty = ry * cosP - wz * sinP;
        const tz = ry * sinP + wz * cosP;

        const depth = camDist + ty;
        const persp = baseScale * (camDist / Math.max(1.2, depth));
        return {
          sx: centerX + rx * persp,
          sy: centerY - tz * persp,
          depth,
          wx,
          wy,
          wz,
          hNorm,
        };
      };

      // Project 34x34 surface vertices
      const res = surf.resolution;
      const verts: ProjectedVertex[][] = [];
      const flatVerts: ProjectedVertex[] = [];

      for (let row = 0; row < res; row++) {
        const dy = surf.minY + (spanY * row) / (res - 1);
        const rowArr: ProjectedVertex[] = [];
        for (let col = 0; col < res; col++) {
          const dx = surf.minX + (spanX * col) / (res - 1);
          const dz = surf.heights[row][col];
          const p = projectPoint(dx, dy, dz, 0);
          const v: ProjectedVertex = { ...p, dx, dy };
          rowArr.push(v);
          flatVerts.push(v);
        }
        verts.push(rowArr);
      }
      projectedGridRef.current = flatVerts;
      hitRadiusRef.current = Math.max(24, Math.min(54, 1.8 * (baseScale / res)));

      // Build and depth-sort quads back-to-front
      const quads: Array<{
        v00: ProjectedVertex;
        v10: ProjectedVertex;
        v11: ProjectedVertex;
        v01: ProjectedVertex;
        depth: number;
        hAvg: number;
        shade: number;
        contour: boolean;
        gridLine: boolean;
      }> = [];

      const lightX = -0.45;
      const lightY = -0.55;
      const lightZ = 0.7;

      for (let row = 0; row < res - 1; row++) {
        for (let col = 0; col < res - 1; col++) {
          const v00 = verts[row][col];
          const v10 = verts[row][col + 1];
          const v11 = verts[row + 1][col + 1];
          const v01 = verts[row + 1][col];

          const depth = (v00.depth + v10.depth + v11.depth + v01.depth) * 0.25;
          const hAvg = (v00.hNorm + v10.hNorm + v11.hNorm + v01.hNorm) * 0.25;

          // Compute approximate surface normal for diffuse shading
          const ux = v10.wx - v00.wx;
          const uy = v10.wy - v00.wy;
          const uz = v10.wz - v00.wz;
          const vx = v01.wx - v00.wx;
          const vy = v01.wy - v00.wy;
          const vz = v01.wz - v00.wz;

          let nx = uy * vz - uz * vy;
          let ny = uz * vx - ux * vz;
          let nz = ux * vy - uy * vx;
          const nLen = Math.hypot(nx, ny, nz) || 1;
          nx /= nLen;
          ny /= nLen;
          nz /= nLen;
          if (nz < 0) {
            nx = -nx;
            ny = -ny;
            nz = -nz;
          }
          const shade = clamp(nx * lightX + ny * lightY + nz * lightZ, 0, 1);

          const hMin = Math.min(v00.hNorm, v10.hNorm, v11.hNorm, v01.hNorm);
          const hMax = Math.max(v00.hNorm, v10.hNorm, v11.hNorm, v01.hNorm);
          const contour = Math.floor(hMin * 9) !== Math.floor(hMax * 9);
          const gridLine = row % 4 === 0 || col % 4 === 0;

          quads.push({ v00, v10, v11, v01, depth, hAvg, shade, contour, gridLine });
        }
      }

      quads.sort((a, b) => b.depth - a.depth);

      // 2D contour floor: the same height map flattened onto a plane under the (then translucent) surface.
      if (contourFloor) {
        const floor: ProjectedVertex[][] = [];
        for (let row = 0; row < res; row++) {
          const dy = surf.minY + (spanY * row) / (res - 1);
          const line: ProjectedVertex[] = [];
          for (let col = 0; col < res; col++) {
            const dx = surf.minX + (spanX * col) / (res - 1);
            line.push({ ...projectPoint(dx, dy, surf.heights[row][col], 0, FLOOR_WZ), dx, dy });
          }
          floor.push(line);
        }
        for (let row = 0; row < res - 1; row++) {
          for (let col = 0; col < res - 1; col++) {
            const a = floor[row][col];
            const b = floor[row][col + 1];
            const c = floor[row + 1][col + 1];
            const d = floor[row + 1][col];
            const hMin = Math.min(a.hNorm, b.hNorm, c.hNorm, d.hNorm);
            const hMax = Math.max(a.hNorm, b.hNorm, c.hNorm, d.hNorm);
            ctx.beginPath();
            ctx.moveTo(a.sx, a.sy);
            ctx.lineTo(b.sx, b.sy);
            ctx.lineTo(c.sx, c.sy);
            ctx.lineTo(d.sx, d.sy);
            ctx.closePath();
            ctx.fillStyle = heightToColor((a.hNorm + b.hNorm + c.hNorm + d.hNorm) * 0.25, 0.5);
            ctx.fill();
            if (Math.floor(hMin * FLOOR_CONTOUR_LEVELS) !== Math.floor(hMax * FLOOR_CONTOUR_LEVELS)) {
              ctx.strokeStyle = 'rgba(224, 242, 254, 0.55)';
              ctx.lineWidth = 0.8;
              ctx.stroke();
            }
          }
        }
        ctx.beginPath();
        ctx.moveTo(floor[0][0].sx, floor[0][0].sy);
        ctx.lineTo(floor[0][res - 1].sx, floor[0][res - 1].sy);
        ctx.lineTo(floor[res - 1][res - 1].sx, floor[res - 1][res - 1].sy);
        ctx.lineTo(floor[res - 1][0].sx, floor[res - 1][0].sy);
        ctx.closePath();
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.6)';
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }

      ctx.globalAlpha = contourFloor ? 0.4 : 1;
      for (const q of quads) {
        ctx.beginPath();
        ctx.moveTo(q.v00.sx, q.v00.sy);
        ctx.lineTo(q.v10.sx, q.v10.sy);
        ctx.lineTo(q.v11.sx, q.v11.sy);
        ctx.lineTo(q.v01.sx, q.v01.sy);
        ctx.closePath();

        ctx.fillStyle = heightToColor(q.hAvg, q.shade);
        ctx.fill();

        if (q.contour) {
          ctx.strokeStyle = 'rgba(186, 230, 253, 0.38)';
          ctx.lineWidth = 0.85;
          ctx.stroke();
        } else if (q.gridLine) {
          ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
          ctx.lineWidth = 0.55;
          ctx.stroke();
        }
      }
      ctx.globalAlpha = 1;

      // Floor projection of every trajectory plus its current position and the known minima
      if (contourFloor) {
        for (const m of meta.minima) {
          if (m.x < surf.minX || m.x > surf.maxX || m.y < surf.minY || m.y > surf.maxY) continue;
          const pf = projectPoint(m.x, m.y, 0, 0, FLOOR_WZ);
          ctx.beginPath();
          ctx.arc(pf.sx, pf.sy, 4.5, 0, Math.PI * 2);
          ctx.strokeStyle = 'rgba(52, 211, 153, 0.8)';
          ctx.lineWidth = 1.4;
          ctx.stroke();
        }
        for (const racer of currentRacers) {
          if (racer.trail.length < 2) continue;
          ctx.save();
          ctx.lineCap = 'round';
          ctx.lineJoin = 'round';
          ctx.beginPath();
          racer.trail.forEach((pt, i) => {
            const pf = projectPoint(pt.x, pt.y, pt.z, 0, FLOOR_WZ);
            if (i === 0) ctx.moveTo(pf.sx, pf.sy);
            else ctx.lineTo(pf.sx, pf.sy);
          });
          ctx.strokeStyle = racer.color;
          ctx.globalAlpha = 0.95;
          ctx.lineWidth = 1.8;
          ctx.stroke();
          const head = projectPoint(racer.x, racer.y, racer.z, 0, FLOOR_WZ);
          ctx.beginPath();
          ctx.arc(head.sx, head.sy, 3.6, 0, Math.PI * 2);
          ctx.fillStyle = racer.color;
          ctx.fill();
          ctx.strokeStyle = '#ffffff';
          ctx.lineWidth = 1;
          ctx.stroke();
          ctx.restore();
        }
      }

      // Draw known minima glowing markers
      for (const m of meta.minima) {
        if (m.x < surf.minX || m.x > surf.maxX || m.y < surf.minY || m.y > surf.maxY) continue;
        const { z } = evaluateLandscape(lId, m.x, m.y);
        const pm = projectPoint(m.x, m.y, z, 0.02);
        ctx.save();
        ctx.beginPath();
        ctx.arc(pm.sx, pm.sy, 6.5, 0, Math.PI * 2);
        ctx.strokeStyle = 'rgba(52, 211, 153, 0.65)';
        ctx.lineWidth = 1.5;
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(pm.sx, pm.sy, 2.3, 0, Math.PI * 2);
        ctx.fillStyle = '#34d399';
        ctx.fill();
        ctx.restore();
      }

      // Draw glowing 3D trajectory ribbons
      for (const racer of currentRacers) {
        if (racer.trail.length < 2) continue;
        const pts = racer.trail.map((pt) => projectPoint(pt.x, pt.y, pt.z, 0.035));

        ctx.save();
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';

        ctx.beginPath();
        ctx.moveTo(pts[0].sx, pts[0].sy);
        for (let i = 1; i < pts.length; i++) {
          ctx.lineTo(pts[i].sx, pts[i].sy);
        }
        ctx.strokeStyle = racer.color;
        ctx.globalAlpha = 0.28;
        ctx.lineWidth = 6;
        ctx.stroke();

        ctx.globalAlpha = 0.95;
        ctx.lineWidth = 2.3;
        ctx.stroke();
        ctx.restore();
      }

      // Draw racers sorted back-to-front by depth with stems, shadows & spheres
      const racerDrawList = currentRacers
        .map((racer) => {
          const ground = projectPoint(racer.x, racer.y, racer.z, 0.02);
          const elevated = projectPoint(racer.x, racer.y, racer.z, 0.17);
          return { racer, ground, elevated };
        })
        .sort((a, b) => b.elevated.depth - a.elevated.depth);

      const placedLabels: Array<{ x: number; y: number }> = [];

      for (const { racer, ground, elevated } of racerDrawList) {
        ctx.save();

        // Ground shadow dot
        ctx.beginPath();
        ctx.ellipse(ground.sx, ground.sy, 5.5, 3, 0, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(2, 6, 23, 0.65)';
        ctx.fill();

        // Vertical shadow stem
        ctx.beginPath();
        ctx.moveTo(ground.sx, ground.sy);
        ctx.lineTo(elevated.sx, elevated.sy);
        ctx.strokeStyle = racer.color;
        ctx.globalAlpha = 0.72;
        ctx.lineWidth = 1.6;
        ctx.stroke();

        // Outer halo glow
        ctx.globalAlpha = 0.28;
        ctx.beginPath();
        ctx.arc(elevated.sx, elevated.sy, 11.5, 0, Math.PI * 2);
        ctx.fillStyle = racer.color;
        ctx.fill();

        // Elevated 3D shaded sphere
        ctx.globalAlpha = 1;
        const sphereGrad = ctx.createRadialGradient(
          elevated.sx - 2.3,
          elevated.sy - 2.5,
          1,
          elevated.sx,
          elevated.sy,
          6.8,
        );
        sphereGrad.addColorStop(0, '#ffffff');
        sphereGrad.addColorStop(0.35, racer.color);
        sphereGrad.addColorStop(1, '#0f172a');

        ctx.beginPath();
        ctx.arc(elevated.sx, elevated.sy, 6.6, 0, Math.PI * 2);
        ctx.fillStyle = sphereGrad;
        ctx.fill();
        ctx.strokeStyle = 'rgba(255,255,255,0.8)';
        ctx.lineWidth = 1;
        ctx.stroke();

        // Floating optimizer pill label
        ctx.font = '700 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'bottom';
        ctx.fillStyle = 'rgba(6, 9, 19, 0.85)';
        const labelW = ctx.measureText(racer.label).width + 8;
        // Stack labels upward when racers coincide (step 0, shared minima) so pills never overprint.
        let labelY = elevated.sy - 22;
        for (let attempt = 0; attempt <= racerDrawList.length; attempt++) {
          const clash = placedLabels.some(
            (prev) => Math.abs(prev.x - elevated.sx) < 48 && Math.abs(prev.y - labelY) < 15,
          );
          if (!clash) break;
          labelY -= 16;
        }
        placedLabels.push({ x: elevated.sx, y: labelY });
        ctx.fillRect(elevated.sx - labelW / 2, labelY, labelW, 13);
        ctx.fillStyle = racer.color;
        ctx.fillText(racer.label, elevated.sx, labelY + 11);

        ctx.restore();
      }

      const maxStep = currentRacers.reduce((m, r) => Math.max(m, r.step), 0);
      drawCreatorCanvasChrome(ctx, width, height, cCfg, {
        labTitle: '3D Loss Race',
        subtitle: `${meta.name} · ${contourFloor ? 'Contour Floor' : 'Drag to Orbit'} · Click to Drop`,
        formula: `∇L(θ) · ${meta.formula}`,
        accentColor: '#fbbf24',
        metrics: [`Step ${maxStep}`, `${currentRacers.length} Racers`],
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
