import { ACTION_DELTAS, ALGO_META, type AlgoId, type QLearningEngine } from '../../ml';
import type { CreatorStudioConfig } from '../../types/lab';
import { drawCreatorCanvasChrome } from '../capture/canvasChrome';
import { creatorReserves, paintLabBackdrop } from '../useAnimatedCanvas';

const FONT_MONO = 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace';

export interface GridLayout {
  x: number;
  y: number;
  cell: number;
}

export interface Scene {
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

/** Paints the grid world: Q-value triangles, greedy arrows, agent trail and the return sparkline. */
export function drawQScene(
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
