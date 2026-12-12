import { describe, expect, it } from 'vitest';
import { DEFAULT_LANDSCAPE_CONFIG } from '../../types/lab';
import type { LandscapeId, OptimizerId, OptimizerRacerState } from '../../types/lab';
import { LANDSCAPE_META, evaluateLandscape, sampleSurfaceGrid } from '../landscapes';
import { OptimizerRaceEngine, RACER_META } from '../optimizers';

const IDS: LandscapeId[] = [
  'saddle',
  'rosenbrock',
  'beale',
  'himmelblau',
  'rastrigin',
  'ackley',
  'styblinski',
  'double-well',
];

function byId(racers: OptimizerRacerState[], id: OptimizerId): OptimizerRacerState {
  const r = racers.find((x) => x.id === id);
  if (!r) throw new Error(`missing racer ${id}`);
  return r;
}

function raceOn(landscape: LandscapeId, steps: number) {
  const start = LANDSCAPE_META[landscape].defaultStart;
  const engine = new OptimizerRaceEngine({
    ...DEFAULT_LANDSCAPE_CONFIG,
    landscape,
    startX: start.x,
    startY: start.y,
  });
  return engine.step(steps);
}

describe('landscape gradients', () => {
  const points: Array<[number, number]> = [
    [-1.4, 0.18],
    [0.7, -1.1],
    [1.9, 2.0],
    [-0.35, 0.62],
    [2.4, -1.7],
    [-1.05, -0.45],
    [0.13, 0.27],
  ];

  for (const id of IDS) {
    it(`matches central finite differences on ${id}`, () => {
      const h = 1e-5;
      for (const [x, y] of points) {
        const { gx, gy } = evaluateLandscape(id, x, y);
        const numX = (evaluateLandscape(id, x + h, y).z - evaluateLandscape(id, x - h, y).z) / (2 * h);
        const numY = (evaluateLandscape(id, x, y + h).z - evaluateLandscape(id, x, y - h).z) / (2 * h);
        expect(Math.abs(gx - numX)).toBeLessThan(1e-4);
        expect(Math.abs(gy - numY)).toBeLessThan(1e-4);
      }
    });

    it(`has near-zero gradient and finite height at every listed minimum of ${id}`, () => {
      for (const m of LANDSCAPE_META[id].minima) {
        const { z, gx, gy } = evaluateLandscape(id, m.x, m.y);
        expect(Number.isFinite(z)).toBe(true);
        expect(Math.hypot(gx, gy)).toBeLessThan(1e-3);
      }
    });
  }

  it('treats non-finite input as 0', () => {
    const a = evaluateLandscape('saddle', Number.NaN, Infinity);
    const b = evaluateLandscape('saddle', 0, 0);
    expect(a).toEqual(b);
  });
});

describe('sampleSurfaceGrid', () => {
  for (const id of IDS) {
    it(`produces a finite grid with ordered z-bounds on ${id}`, () => {
      const grid = sampleSurfaceGrid(id, 24);
      const d = LANDSCAPE_META[id].domain;
      expect(grid.resolution).toBe(24);
      expect(grid.heights).toHaveLength(24);
      expect(grid.minX).toBe(d.minX);
      expect(grid.maxY).toBe(d.maxY);
      let lo = Infinity;
      let hi = -Infinity;
      for (const row of grid.heights) {
        expect(row).toHaveLength(24);
        for (const z of row) {
          expect(Number.isFinite(z)).toBe(true);
          lo = Math.min(lo, z);
          hi = Math.max(hi, z);
        }
      }
      expect(grid.minZ).toBe(lo);
      expect(grid.maxZ).toBe(hi);
      expect(grid.minZ).toBeLessThanOrEqual(grid.maxZ);
    });
  }

  it('places y along rows and x along columns', () => {
    const grid = sampleSurfaceGrid('rosenbrock', 8);
    const d = LANDSCAPE_META.rosenbrock.domain;
    expect(grid.heights[0][0]).toBeCloseTo(evaluateLandscape('rosenbrock', d.minX, d.minY).z, 12);
    expect(grid.heights[0][7]).toBeCloseTo(evaluateLandscape('rosenbrock', d.maxX, d.minY).z, 12);
    expect(grid.heights[7][0]).toBeCloseTo(evaluateLandscape('rosenbrock', d.minX, d.maxY).z, 12);
  });
});

describe('OptimizerRaceEngine', () => {
  it('exposes the six racer identities', () => {
    expect(RACER_META.sgd).toEqual({ label: 'SGD', color: '#fb7185' });
    expect(RACER_META.adam).toEqual({ label: 'Adam', color: '#22d3ee' });
    expect(RACER_META.nesterov.label).toBe('Nesterov');
    expect(RACER_META.adamw.label).toBe('AdamW');
    const racers = new OptimizerRaceEngine(DEFAULT_LANDSCAPE_CONFIG).getRacers();
    expect(racers.map((r) => r.id)).toEqual(['sgd', 'momentum', 'nesterov', 'rmsprop', 'adam', 'adamw']);
  });

  it('lets Adam and Momentum beat SGD on the saddle in 120 steps', () => {
    const racers = raceOn('saddle', 120);
    const sgd = byId(racers, 'sgd');
    expect(byId(racers, 'adam').z).toBeLessThan(sgd.z);
    expect(byId(racers, 'momentum').z).toBeLessThan(sgd.z);
  });

  it('lets Adam and Momentum beat SGD on Rosenbrock in 160 steps', () => {
    const racers = raceOn('rosenbrock', 160);
    const sgd = byId(racers, 'sgd');
    expect(byId(racers, 'adam').z).toBeLessThan(sgd.z);
    expect(byId(racers, 'momentum').z).toBeLessThan(sgd.z);
  });

  it('is deterministic for a given seed', () => {
    const a = new OptimizerRaceEngine(DEFAULT_LANDSCAPE_CONFIG).step(50);
    const b = new OptimizerRaceEngine(DEFAULT_LANDSCAPE_CONFIG).step(50);
    expect(a).toEqual(b);
  });

  it('dropAt resets trails and starts every racer at the dropped point', () => {
    const engine = new OptimizerRaceEngine(DEFAULT_LANDSCAPE_CONFIG);
    engine.step(30);
    engine.dropAt(0.5, -0.9);
    for (const r of engine.getRacers()) {
      expect(r.x).toBe(0.5);
      expect(r.y).toBe(-0.9);
      expect(r.step).toBe(0);
      expect(r.trail).toHaveLength(1);
      expect(r.trail[0]).toEqual({ x: 0.5, y: -0.9, z: r.z });
    }
    expect(engine.getConfig().startX).toBe(0.5);
    engine.dropAt(99, -99);
    const d = LANDSCAPE_META.saddle.domain;
    for (const r of engine.getRacers()) {
      expect(r.x).toBe(d.maxX);
      expect(r.y).toBe(d.minY);
    }
  });

  it('reset restores the start and adopts the default start of a new landscape', () => {
    const engine = new OptimizerRaceEngine(DEFAULT_LANDSCAPE_CONFIG);
    engine.step(20);
    engine.reset({ landscape: 'himmelblau' });
    const cfg = engine.getConfig();
    expect(cfg.startX).toBe(LANDSCAPE_META.himmelblau.defaultStart.x);
    expect(cfg.startY).toBe(LANDSCAPE_META.himmelblau.defaultStart.y);
    for (const r of engine.getRacers()) expect(r.trail).toHaveLength(1);
  });

  it('honours enabledRacers and caps trails at 240 points', () => {
    const engine = new OptimizerRaceEngine({
      ...DEFAULT_LANDSCAPE_CONFIG,
      enabledRacers: {
        sgd: false,
        momentum: false,
        nesterov: false,
        rmsprop: false,
        adam: true,
        adamw: false,
      },
    });
    const racers = engine.step(400);
    expect(racers.map((r) => r.id)).toEqual(['adam']);
    expect(racers[0].trail.length).toBe(240);
    expect(racers[0].step).toBe(400);
  });

  for (const id of IDS) {
    it(`never produces NaN or Infinity under learningRate 2.0 and noiseSigma 0.5 on ${id}`, () => {
      const start = LANDSCAPE_META[id].defaultStart;
      const engine = new OptimizerRaceEngine({
        ...DEFAULT_LANDSCAPE_CONFIG,
        landscape: id,
        learningRate: 2.0,
        noiseSigma: 0.5,
        startX: start.x,
        startY: start.y,
      });
      const d = LANDSCAPE_META[id].domain;
      for (let i = 0; i < 20; i++) {
        for (const r of engine.step(25)) {
          for (const v of [r.x, r.y, r.z, r.gradNorm]) expect(Number.isFinite(v)).toBe(true);
          expect(r.x).toBeGreaterThanOrEqual(d.minX);
          expect(r.x).toBeLessThanOrEqual(d.maxX);
          expect(r.y).toBeGreaterThanOrEqual(d.minY);
          expect(r.y).toBeLessThanOrEqual(d.maxY);
          for (const p of r.trail) {
            expect(Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z)).toBe(true);
          }
        }
      }
    });
  }
});
