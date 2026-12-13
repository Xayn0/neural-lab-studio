import { describe, expect, it } from 'vitest';
import { DEFAULT_LANDSCAPE_CONFIG } from '../../types/lab';
import type { LandscapeConfig, LandscapeId, OptimizerId, OptimizerRacerState } from '../../types/lab';
import { LANDSCAPE_META, LANDSCAPE_STORY_PRESETS, evaluateLandscape } from '../landscapes';
import {
  OPTIMIZER_ORDER,
  OptimizerRaceEngine,
  RACER_META,
  SCHEDULE_HORIZON,
  lrScheduleMultiplier,
} from '../optimizers';

function byId(racers: OptimizerRacerState[], id: OptimizerId): OptimizerRacerState {
  const r = racers.find((x) => x.id === id);
  if (!r) throw new Error(`missing racer ${id}`);
  return r;
}

function raceOn(landscape: LandscapeId, steps: number, patch: Partial<LandscapeConfig> = {}) {
  const start = LANDSCAPE_META[landscape].defaultStart;
  return new OptimizerRaceEngine({
    ...DEFAULT_LANDSCAPE_CONFIG,
    landscape,
    startX: start.x,
    startY: start.y,
    ...patch,
  }).step(steps);
}

function only(id: OptimizerId): LandscapeConfig['enabledRacers'] {
  return {
    sgd: id === 'sgd',
    momentum: id === 'momentum',
    nesterov: id === 'nesterov',
    rmsprop: id === 'rmsprop',
    adam: id === 'adam',
    adamw: id === 'adamw',
  };
}

describe('six distinct optimizers', () => {
  it('has six uniquely coloured racers in a stable order', () => {
    expect(OPTIMIZER_ORDER).toEqual(['sgd', 'momentum', 'nesterov', 'rmsprop', 'adam', 'adamw']);
    expect(new Set(OPTIMIZER_ORDER.map((id) => RACER_META[id].color)).size).toBe(6);
    expect(DEFAULT_LANDSCAPE_CONFIG.lrSchedule).toBe('constant');
  });
});

describe('new landscapes (ackley, styblinski, double-well)', () => {
  it('Ackley is 0 at the origin and positive and bounded elsewhere', () => {
    expect(evaluateLandscape('ackley', 0, 0).z).toBeCloseTo(0, 12);
    expect(evaluateLandscape('ackley', 0, 0).gx).toBe(0);
    for (const [x, y] of [
      [1, 1],
      [-2.5, 0.4],
      [2.9, -2.9],
    ]) {
      const { z } = evaluateLandscape('ackley', x, y);
      expect(z).toBeGreaterThan(0);
      expect(z).toBeLessThan(5);
    }
  });

  it('Ackley gradient matches central differences very near the cusp', () => {
    const h = 1e-6;
    for (const [x, y] of [
      [0.01, 0.02],
      [-0.03, 0.005],
      [0.2, -0.15],
    ]) {
      const { gx, gy } = evaluateLandscape('ackley', x, y);
      const numX = (evaluateLandscape('ackley', x + h, y).z - evaluateLandscape('ackley', x - h, y).z) / (2 * h);
      const numY = (evaluateLandscape('ackley', x, y + h).z - evaluateLandscape('ackley', x, y - h).z) / (2 * h);
      expect(gx).toBeCloseTo(numX, 4);
      expect(gy).toBeCloseTo(numY, 4);
    }
  });

  it('Styblinski–Tang has its global valley at x ≈ −2.9035 and the deepest minimum is listed first', () => {
    const [global, ...decoys] = LANDSCAPE_META.styblinski.minima;
    expect(global.x).toBeCloseTo(-2.903534, 5);
    expect(global.y).toBeCloseTo(-2.903534, 5);
    const zGlobal = evaluateLandscape('styblinski', global.x, global.y).z;
    expect(decoys).toHaveLength(3);
    for (const d of decoys) expect(evaluateLandscape('styblinski', d.x, d.y).z).toBeGreaterThan(zGlobal);
    // Classic value −39.16617·d for d = 2, scaled by 1/40.
    expect(zGlobal * 40).toBeCloseTo(-78.33233, 3);
  });

  it('double-well has a deep left well and a shallow right decoy separated by a barrier', () => {
    const [left, right] = LANDSCAPE_META['double-well'].minima;
    const zLeft = evaluateLandscape('double-well', left.x, left.y).z;
    const zRight = evaluateLandscape('double-well', right.x, right.y).z;
    const zBarrier = evaluateLandscape('double-well', 0.1, 0).z;
    expect(left.x).toBeLessThan(-1);
    expect(right.x).toBeGreaterThan(0.9);
    expect(zLeft).toBeLessThan(zRight);
    expect(zBarrier).toBeGreaterThan(zRight + 0.1);
  });
});

describe('Nesterov and AdamW racers', () => {
  it('Nesterov follows a different path than classical momentum and still beats SGD on Rosenbrock', () => {
    const racers = raceOn('rosenbrock', 160);
    const nesterov = byId(racers, 'nesterov');
    expect(nesterov.z).toBeLessThan(byId(racers, 'sgd').z);
    expect(nesterov.trail.at(-1)).not.toEqual(byId(racers, 'momentum').trail.at(-1));
  });

  it('Nesterov looks ahead: it overshoots a bowl less than classical momentum', () => {
    const swing = (id: OptimizerId) => {
      const engine = new OptimizerRaceEngine({
        ...DEFAULT_LANDSCAPE_CONFIG,
        landscape: 'double-well',
        startX: 1.9,
        startY: 0,
        learningRate: 0.08,
        momentum: 0.9,
        noiseSigma: 0,
        enabledRacers: only(id),
      });
      let minX = Infinity;
      for (let i = 0; i < 120; i++) minX = Math.min(minX, engine.step(1)[0].x);
      return minX;
    };
    expect(swing('nesterov')).toBeGreaterThan(swing('momentum'));
  });

  it('AdamW adds decoupled weight decay: a different path than Adam, all values finite', () => {
    for (const id of ['rastrigin', 'saddle', 'himmelblau'] as const) {
      const racers = raceOn(id, 80);
      const adam = byId(racers, 'adam');
      const adamw = byId(racers, 'adamw');
      expect(Math.hypot(adam.x - adamw.x, adam.y - adamw.y)).toBeGreaterThan(1e-4);
      for (const v of [adamw.x, adamw.y, adamw.z, adamw.gradNorm]) expect(Number.isFinite(v)).toBe(true);
    }
  });

  it('on step one AdamW equals Adam minus the decoupled decay lr·λ·θ', () => {
    const { x: x0, y: y0 } = LANDSCAPE_META.rosenbrock.defaultStart;
    const racers = raceOn('rosenbrock', 1, { startX: x0, startY: y0, learningRate: 0.04, noiseSigma: 0 });
    const adam = byId(racers, 'adam');
    const adamw = byId(racers, 'adamw');
    expect(adamw.x - adam.x).toBeCloseTo(-0.04 * 0.1 * x0, 9);
    expect(adamw.y - adam.y).toBeCloseTo(-0.04 * 0.1 * y0, 9);
  });
});

describe('learning-rate schedules', () => {
  it('constant is always 1', () => {
    for (const step of [0, 1, 50, 260, 999]) expect(lrScheduleMultiplier('constant', step)).toBe(1);
  });

  it('cosine anneals monotonically from 1 to the 2% floor', () => {
    expect(lrScheduleMultiplier('cosine', 0)).toBeCloseTo(1, 12);
    let prev = 1;
    for (let step = 1; step <= SCHEDULE_HORIZON; step++) {
      const m = lrScheduleMultiplier('cosine', step);
      expect(m).toBeLessThanOrEqual(prev + 1e-12);
      prev = m;
    }
    expect(lrScheduleMultiplier('cosine', SCHEDULE_HORIZON)).toBeCloseTo(0.02, 12);
    expect(lrScheduleMultiplier('cosine', 10 * SCHEDULE_HORIZON)).toBeCloseTo(0.02, 12);
    expect(lrScheduleMultiplier('cosine', SCHEDULE_HORIZON / 2)).toBeCloseTo(0.51, 2);
  });

  it('warmup-cosine ramps up first, peaks at 1, then decays', () => {
    expect(lrScheduleMultiplier('warmup-cosine', 1)).toBeLessThan(0.1);
    expect(lrScheduleMultiplier('warmup-cosine', 12)).toBeCloseTo(0.5, 2);
    expect(lrScheduleMultiplier('warmup-cosine', 24)).toBeCloseTo(1, 12);
    expect(lrScheduleMultiplier('warmup-cosine', 100)).toBeLessThan(1);
    expect(lrScheduleMultiplier('warmup-cosine', SCHEDULE_HORIZON)).toBeCloseTo(0.02, 12);
    for (const step of [0, 5, 30, 120, 260, 400]) {
      const m = lrScheduleMultiplier('warmup-cosine', step);
      expect(m).toBeGreaterThan(0);
      expect(m).toBeLessThanOrEqual(1);
    }
  });

  it('a cosine schedule makes late-race steps far smaller than a constant rate', () => {
    const lateMotion = (schedule: 'constant' | 'cosine') => {
      const engine = new OptimizerRaceEngine({
        ...DEFAULT_LANDSCAPE_CONFIG,
        landscape: 'rastrigin',
        startX: -1.9,
        startY: 1.7,
        learningRate: 0.3,
        momentum: 0.5,
        noiseSigma: 0.02,
        lrSchedule: schedule,
        enabledRacers: only('sgd'),
      });
      engine.step(230);
      const before = engine.getRacers()[0];
      const after = engine.step(25)[0];
      return Math.hypot(after.x - before.x, after.y - before.y);
    };
    expect(lateMotion('cosine')).toBeLessThan(lateMotion('constant'));
  });

  it('reset keeps the chosen schedule and falls back to constant for unknown values', () => {
    const engine = new OptimizerRaceEngine({ ...DEFAULT_LANDSCAPE_CONFIG, lrSchedule: 'cosine' });
    expect(engine.getConfig().lrSchedule).toBe('cosine');
    engine.reset({ lrSchedule: 'warmup-cosine' });
    expect(engine.getConfig().lrSchedule).toBe('warmup-cosine');
    engine.reset({ lrSchedule: 'bogus' as never });
    expect(engine.getConfig().lrSchedule).toBe('constant');
  });
});

describe('story presets (each blurb is checked here)', () => {
  const preset = (id: string) => {
    const found = LANDSCAPE_STORY_PRESETS.find((p) => p.id === id);
    if (!found) throw new Error(`missing preset ${id}`);
    return found;
  };

  it('ships Saddle Escape, Banana Valley, Local Minima Trap and LR Divergence inside their domains', () => {
    expect(LANDSCAPE_STORY_PRESETS.map((p) => p.id)).toEqual([
      'saddle-escape',
      'banana-valley',
      'local-minima-trap',
      'lr-divergence',
    ]);
    for (const p of LANDSCAPE_STORY_PRESETS) {
      const d = LANDSCAPE_META[p.patch.landscape].domain;
      expect(p.patch.startX).toBeGreaterThanOrEqual(d.minX);
      expect(p.patch.startX).toBeLessThanOrEqual(d.maxX);
      expect(p.patch.startY).toBeGreaterThanOrEqual(d.minY);
      expect(p.patch.startY).toBeLessThanOrEqual(d.maxY);
    }
  });

  it('Local Minima Trap: plain descent settles in the decoy well while momentum hops into the deep well', () => {
    const racers = new OptimizerRaceEngine({ ...DEFAULT_LANDSCAPE_CONFIG, ...preset('local-minima-trap').patch }).step(
      260,
    );
    expect(byId(racers, 'sgd').x).toBeGreaterThan(0.8);
    expect(byId(racers, 'adam').x).toBeGreaterThan(0.8);
    expect(byId(racers, 'momentum').x).toBeLessThan(-0.9);
    expect(byId(racers, 'momentum').z).toBeLessThan(byId(racers, 'sgd').z);
  });

  it('Saddle Escape: Adam leaves the ridge long before SGD does', () => {
    const racers = new OptimizerRaceEngine({ ...DEFAULT_LANDSCAPE_CONFIG, ...preset('saddle-escape').patch }).step(60);
    expect(Math.abs(byId(racers, 'adam').y)).toBeGreaterThan(Math.abs(byId(racers, 'sgd').y) * 2);
  });

  it('Banana Valley: Momentum, Nesterov and the adaptive methods get far closer to the minimum than SGD', () => {
    const racers = new OptimizerRaceEngine({ ...DEFAULT_LANDSCAPE_CONFIG, ...preset('banana-valley').patch }).step(260);
    for (const id of ['momentum', 'nesterov', 'rmsprop', 'adam', 'adamw'] as const) {
      expect(byId(racers, id).z).toBeLessThan(byId(racers, 'sgd').z * 0.2);
    }
  });

  it('LR Divergence: SGD keeps jittering at a constant rate but settles under a cosine schedule', () => {
    const lateStep = (lrSchedule: 'constant' | 'cosine') => {
      const engine = new OptimizerRaceEngine({ ...DEFAULT_LANDSCAPE_CONFIG, ...preset('lr-divergence').patch, lrSchedule });
      engine.step(200);
      let prev = byId(engine.step(1), 'sgd');
      let total = 0;
      for (let i = 0; i < 40; i++) {
        const cur = byId(engine.step(1), 'sgd');
        total += Math.hypot(cur.x - prev.x, cur.y - prev.y);
        prev = cur;
      }
      return total / 40;
    };
    expect(lateStep('constant')).toBeGreaterThan(0.1);
    expect(lateStep('cosine')).toBeLessThan(0.01);
  });

  it('LR Divergence stays numerically finite for every racer, with and without a schedule', () => {
    for (const lrSchedule of ['constant', 'cosine', 'warmup-cosine'] as const) {
      const racers = new OptimizerRaceEngine({
        ...DEFAULT_LANDSCAPE_CONFIG,
        ...preset('lr-divergence').patch,
        lrSchedule,
      }).step(260);
      for (const r of racers) for (const v of [r.x, r.y, r.z, r.gradNorm]) expect(Number.isFinite(v)).toBe(true);
    }
  });
});
