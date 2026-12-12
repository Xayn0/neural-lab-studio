import type {
  LandscapeConfig,
  LandscapeId,
  LrScheduleId,
  OptimizerId,
  OptimizerRacerState,
  RacerTrailPoint,
  SurfaceGrid,
} from '../types/lab';
import { LANDSCAPE_META, evaluateLandscape, sampleSurfaceGrid } from './landscapes';

export const RACER_META: Record<OptimizerId, { label: string; color: string }> = {
  sgd: { label: 'SGD', color: '#fb7185' },
  momentum: { label: 'Momentum', color: '#fbbf24' },
  nesterov: { label: 'Nesterov', color: '#f97316' },
  rmsprop: { label: 'RMSProp', color: '#a78bfa' },
  adam: { label: 'Adam', color: '#22d3ee' },
  adamw: { label: 'AdamW', color: '#e879f9' },
};

export const OPTIMIZER_ORDER: readonly OptimizerId[] = [
  'sgd',
  'momentum',
  'nesterov',
  'rmsprop',
  'adam',
  'adamw',
];

/** Number of race steps over which cosine schedules anneal the learning rate to its floor. */
export const SCHEDULE_HORIZON = 260;
const WARMUP_STEPS = 24;
const SCHEDULE_FLOOR = 0.02;
/** Decoupled weight decay of the AdamW racer (pulls toward the origin of the landscape). */
const ADAMW_WEIGHT_DECAY = 0.1;
const LR_SCHEDULES: readonly LrScheduleId[] = ['constant', 'cosine', 'warmup-cosine'];

/**
 * Multiplier applied to the base learning rate at 1-indexed race step `step`.
 * constant: 1. cosine: half-cosine anneal down to 2%. warmup-cosine: linear ramp, then the same anneal.
 */
export function lrScheduleMultiplier(
  schedule: LrScheduleId,
  step: number,
  horizon = SCHEDULE_HORIZON,
): number {
  if (schedule === 'constant') return 1;
  const total = Math.max(2, horizon);
  const t = Math.max(0, step);
  if (schedule === 'warmup-cosine' && t < WARMUP_STEPS) {
    return Math.max(SCHEDULE_FLOOR, t / WARMUP_STEPS);
  }
  const start = schedule === 'warmup-cosine' ? WARMUP_STEPS : 0;
  const progress = clamp((t - start) / Math.max(1, total - start), 0, 1);
  return SCHEDULE_FLOOR + (1 - SCHEDULE_FLOOR) * 0.5 * (1 + Math.cos(Math.PI * progress));
}
const MAX_TRAIL = 240;
const CONVERGE_GRAD = 1e-3;
const EPS = 1e-8;
/** Adaptive optimizers rescale gradients, so their step size is tied to the shared learning rate. */
const RMSPROP_LR_SCALE = 0.5;
const ADAM_LR_SCALE = 1;
/** Largest single-step displacement per axis, as a fraction of the domain span. */
const MAX_STEP_FRACTION = 0.12;
/** Gradient magnitudes differ by landscape, so injected noise is scaled to keep races comparable. */
const NOISE_SCALE: Record<LandscapeId, number> = {
  saddle: 1,
  rosenbrock: 0.3,
  beale: 0.05,
  himmelblau: 0.5,
  rastrigin: 0.5,
  ackley: 0.3,
  styblinski: 0.3,
  'double-well': 1,
};

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function finiteOr(v: number, fallback: number): number {
  return Number.isFinite(v) ? v : fallback;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

interface RacerInternal {
  id: OptimizerId;
  x: number;
  y: number;
  z: number;
  gradNorm: number;
  step: number;
  converged: boolean;
  diverged: boolean;
  trail: RacerTrailPoint[];
  vx: number;
  vy: number;
  sx: number;
  sy: number;
  mx: number;
  my: number;
  nx: number;
  ny: number;
}

/**
 * Runs SGD, Momentum, Nesterov, RMSProp, Adam and AdamW simultaneously from one start point on one analytical landscape,
 * feeding every optimizer the identical deterministic gradient noise at each step.
 */
export class OptimizerRaceEngine {
  private config: LandscapeConfig;
  private racers: RacerInternal[] = [];
  private rng: () => number = mulberry32(0);
  private spare: number | null = null;
  private stepCount = 0;

  constructor(config: LandscapeConfig) {
    this.config = OptimizerRaceEngine.normalize(config);
    this.initRacers();
  }

  reset(patch?: Partial<LandscapeConfig>): void {
    if (patch) {
      const landscapeChanged = patch.landscape !== undefined && patch.landscape !== this.config.landscape;
      const merged: LandscapeConfig = {
        ...this.config,
        ...patch,
        enabledRacers: { ...this.config.enabledRacers, ...(patch.enabledRacers ?? {}) },
      };
      if (landscapeChanged && patch.startX === undefined && patch.startY === undefined) {
        const start = LANDSCAPE_META[merged.landscape]?.defaultStart ?? { x: 0, y: 0 };
        merged.startX = start.x;
        merged.startY = start.y;
      }
      this.config = OptimizerRaceEngine.normalize(merged);
    }
    this.initRacers();
  }

  dropAt(x: number, y: number): void {
    const d = LANDSCAPE_META[this.config.landscape].domain;
    this.config = {
      ...this.config,
      startX: clamp(finiteOr(x, 0), d.minX, d.maxX),
      startY: clamp(finiteOr(y, 0), d.minY, d.maxY),
    };
    this.initRacers();
  }

  step(steps = 1): OptimizerRacerState[] {
    const n = Math.max(0, Math.min(10000, Math.floor(finiteOr(steps, 1))));
    for (let i = 0; i < n; i++) this.stepOnce();
    return this.getRacers();
  }

  getRacers(): OptimizerRacerState[] {
    return this.racers
      .filter((r) => this.config.enabledRacers[r.id])
      .map((r) => ({
        id: r.id,
        label: RACER_META[r.id].label,
        color: RACER_META[r.id].color,
        x: r.x,
        y: r.y,
        z: r.z,
        gradNorm: r.gradNorm,
        step: r.step,
        converged: r.converged,
        diverged: r.diverged,
        trail: r.trail.map((p) => ({ x: p.x, y: p.y, z: p.z })),
      }));
  }

  getConfig(): LandscapeConfig {
    return { ...this.config, enabledRacers: { ...this.config.enabledRacers } };
  }

  getSurface(resolution = 40): SurfaceGrid {
    return sampleSurfaceGrid(this.config.landscape, resolution);
  }

  private static normalize(config: LandscapeConfig): LandscapeConfig {
    const meta = LANDSCAPE_META[config.landscape] ?? LANDSCAPE_META.saddle;
    const d = meta.domain;
    return {
      landscape: meta.id,
      learningRate: Math.max(0, finiteOr(config.learningRate, 0.04)),
      momentum: clamp(finiteOr(config.momentum, 0.88), 0, 0.999),
      noiseSigma: Math.max(0, finiteOr(config.noiseSigma, 0)),
      lrSchedule: LR_SCHEDULES.includes(config.lrSchedule) ? config.lrSchedule : 'constant',
      enabledRacers: { ...config.enabledRacers },
      startX: clamp(finiteOr(config.startX, meta.defaultStart.x), d.minX, d.maxX),
      startY: clamp(finiteOr(config.startY, meta.defaultStart.y), d.minY, d.maxY),
      seed: finiteOr(config.seed, 0),
    };
  }

  private initRacers(): void {
    this.rng = mulberry32(this.config.seed);
    this.spare = null;
    this.stepCount = 0;
    const { landscape, startX, startY } = this.config;
    const { z, gx, gy } = evaluateLandscape(landscape, startX, startY);
    const gradNorm = Math.hypot(gx, gy);
    this.racers = OPTIMIZER_ORDER.map((id) => ({
      id,
      x: startX,
      y: startY,
      z,
      gradNorm,
      step: 0,
      converged: gradNorm < CONVERGE_GRAD,
      diverged: false,
      trail: [{ x: startX, y: startY, z }],
      vx: 0,
      vy: 0,
      sx: 0,
      sy: 0,
      mx: 0,
      my: 0,
      nx: 0,
      ny: 0,
    }));
  }

  private gaussian(): number {
    if (this.spare !== null) {
      const s = this.spare;
      this.spare = null;
      return s;
    }
    const u = Math.max(this.rng(), 1e-12);
    const v = this.rng();
    const r = Math.sqrt(-2 * Math.log(u));
    this.spare = r * Math.sin(2 * Math.PI * v);
    return r * Math.cos(2 * Math.PI * v);
  }

  private stepOnce(): void {
    const { landscape, momentum, noiseSigma, lrSchedule } = this.config;
    const d = LANDSCAPE_META[landscape].domain;
    const maxDx = MAX_STEP_FRACTION * (d.maxX - d.minX);
    const maxDy = MAX_STEP_FRACTION * (d.maxY - d.minY);
    const noiseAmp = noiseSigma * NOISE_SCALE[landscape];

    // One shared noise draw per step, whether or not a racer is enabled, keeps all runs comparable.
    const noiseX = noiseAmp > 0 ? this.gaussian() * noiseAmp : 0;
    const noiseY = noiseAmp > 0 ? this.gaussian() * noiseAmp : 0;
    this.stepCount += 1;
    const t = this.stepCount;
    const learningRate = this.config.learningRate * lrScheduleMultiplier(lrSchedule, t);

    for (const r of this.racers) {
      if (!this.config.enabledRacers[r.id]) continue;

      const clean = evaluateLandscape(landscape, r.x, r.y);
      const gx = clean.gx + noiseX;
      const gy = clean.gy + noiseY;

      let dx = 0;
      let dy = 0;
      switch (r.id) {
        case 'sgd':
          dx = -learningRate * gx;
          dy = -learningRate * gy;
          break;
        case 'momentum':
          r.vx = clamp(momentum * r.vx - learningRate * gx, -maxDx, maxDx);
          r.vy = clamp(momentum * r.vy - learningRate * gy, -maxDy, maxDy);
          dx = r.vx;
          dy = r.vy;
          break;
        case 'nesterov': {
          // Gradient is evaluated at the look-ahead point x + beta*v, then the velocity absorbs it.
          const ahead = evaluateLandscape(landscape, r.x + momentum * r.vx, r.y + momentum * r.vy);
          r.vx = clamp(momentum * r.vx - learningRate * (ahead.gx + noiseX), -maxDx, maxDx);
          r.vy = clamp(momentum * r.vy - learningRate * (ahead.gy + noiseY), -maxDy, maxDy);
          dx = r.vx;
          dy = r.vy;
          break;
        }
        case 'rmsprop': {
          r.sx = 0.99 * r.sx + 0.01 * gx * gx;
          r.sy = 0.99 * r.sy + 0.01 * gy * gy;
          const lr = learningRate * RMSPROP_LR_SCALE;
          dx = (-lr * gx) / (Math.sqrt(r.sx) + EPS);
          dy = (-lr * gy) / (Math.sqrt(r.sy) + EPS);
          break;
        }
        case 'adam':
        case 'adamw': {
          r.mx = 0.9 * r.mx + 0.1 * gx;
          r.my = 0.9 * r.my + 0.1 * gy;
          r.nx = 0.999 * r.nx + 0.001 * gx * gx;
          r.ny = 0.999 * r.ny + 0.001 * gy * gy;
          const c1 = 1 - Math.pow(0.9, t);
          const c2 = 1 - Math.pow(0.999, t);
          const lr = learningRate * ADAM_LR_SCALE;
          dx = (-lr * (r.mx / c1)) / (Math.sqrt(r.nx / c2) + EPS);
          dy = (-lr * (r.my / c1)) / (Math.sqrt(r.ny / c2) + EPS);
          if (r.id === 'adamw') {
            dx -= lr * ADAMW_WEIGHT_DECAY * r.x;
            dy -= lr * ADAMW_WEIGHT_DECAY * r.y;
          }
          break;
        }
      }

      dx = clamp(finiteOr(dx, 0), -maxDx, maxDx);
      dy = clamp(finiteOr(dy, 0), -maxDy, maxDy);

      const rawX = r.x + dx;
      const rawY = r.y + dy;
      const nextX = clamp(rawX, d.minX, d.maxX);
      const nextY = clamp(rawY, d.minY, d.maxY);
      const hitWall = nextX !== rawX || nextY !== rawY;

      // Kill velocity into the wall so momentum cannot keep pushing against the boundary.
      if (nextX !== rawX) r.vx = 0;
      if (nextY !== rawY) r.vy = 0;

      r.x = nextX;
      r.y = nextY;
      const now = evaluateLandscape(landscape, r.x, r.y);
      r.z = now.z;
      r.gradNorm = Math.hypot(now.gx, now.gy);
      r.step += 1;
      r.converged = r.gradNorm < CONVERGE_GRAD;
      r.diverged = hitWall;

      r.trail.push({ x: r.x, y: r.y, z: r.z });
      if (r.trail.length > MAX_TRAIL) r.trail.splice(0, r.trail.length - MAX_TRAIL);
    }
  }
}
