import { describe, expect, it } from 'vitest';
import {
  DiffusionEngine,
  PARTICLE_COUNT,
  SAMPLER_META,
  TARGET_META,
  buildTarget,
  flowVelocity,
  integrateReverse,
  meanNearestCenterDistance,
  mixtureLogDensity,
  mixtureScore,
  noiseSchedule,
  stepIndexAtTime,
  stepTime,
  type GaussianMixture,
  type SamplerId,
  type TargetId,
} from '../diffusion';
import diffusionSource from '../diffusion.ts?raw';

const TARGETS = TARGET_META.map((t) => t.id);
const SAMPLERS = Object.keys(SAMPLER_META) as SamplerId[];

function singleGaussian(mx: number, my: number, s: number): GaussianMixture {
  return { count: 1, centers: Float64Array.of(mx, my), sigmas: Float64Array.of(s) };
}

describe('noise schedule', () => {
  it('is variance preserving, monotone and spans data → pure noise', () => {
    const start = noiseSchedule(0);
    const end = noiseSchedule(1);
    expect(start.alpha).toBe(1);
    expect(start.sigma).toBe(0);
    expect(end.alpha).toBeLessThan(0.01);
    expect(end.sigma).toBeGreaterThan(0.9999);
    let prev = noiseSchedule(0);
    for (let i = 1; i <= 50; i++) {
      const cur = noiseSchedule(i / 50);
      expect(cur.alpha).toBeLessThan(prev.alpha);
      expect(cur.sigma).toBeGreaterThan(prev.sigma);
      expect(cur.alpha ** 2 + cur.sigma ** 2).toBeCloseTo(1, 12);
      prev = cur;
    }
  });

  it('inverts its own step-time grid', () => {
    for (let i = 0; i <= 120; i += 7) {
      expect(stepIndexAtTime(stepTime(i, 120), 120)).toBeCloseTo(i, 8);
    }
    expect(stepTime(0, 120)).toBe(1);
    expect(stepTime(120, 120)).toBe(0);
  });
});

describe('closed-form Gaussian-mixture score', () => {
  it.each(TARGETS)('matches the finite-difference gradient of log pₜ on %s', (id: TargetId) => {
    const mix = buildTarget(id);
    const h = 1e-5;
    for (const t of [0.02, 0.15, 0.5, 0.9]) {
      for (const [x, y] of [
        [0.4, -0.3],
        [-1.2, 0.9],
        [1.8, 1.1],
        [0, 0],
      ]) {
        const [sx, sy] = mixtureScore(mix, x, y, t);
        const numX = (mixtureLogDensity(mix, x + h, y, t) - mixtureLogDensity(mix, x - h, y, t)) / (2 * h);
        const numY = (mixtureLogDensity(mix, x, y + h, t) - mixtureLogDensity(mix, x, y - h, t)) / (2 * h);
        expect(sx).toBeCloseTo(numX, 4);
        expect(sy).toBeCloseTo(numY, 4);
      }
    }
  });

  it('equals −(x − αμ)/(α²s² + σ²) for a single Gaussian', () => {
    const mix = singleGaussian(0.7, -0.2, 0.3);
    const t = 0.35;
    const { alpha, sigma } = noiseSchedule(t);
    const v = alpha * alpha * 0.09 + sigma * sigma;
    const [sx, sy] = mixtureScore(mix, 1.1, 0.4, t);
    expect(sx).toBeCloseTo((alpha * 0.7 - 1.1) / v, 10);
    expect(sy).toBeCloseTo((alpha * -0.2 - 0.4) / v, 10);
  });

  it('stays finite far from every component and at t = 0 / t = 1', () => {
    const mix = buildTarget('swiss-roll');
    for (const t of [0, 1e-9, 0.5, 1]) {
      const [sx, sy] = mixtureScore(mix, 40, -35, t);
      expect(Number.isFinite(sx) && Number.isFinite(sy)).toBe(true);
      const [ux, uy] = flowVelocity(mix, 40, -35, t);
      expect(Number.isFinite(ux) && Number.isFinite(uy)).toBe(true);
    }
  });
});

describe('flow-matching velocity field', () => {
  it('integrates noise onto μ + s·ε for a single Gaussian (the exact optimal-transport map)', () => {
    const mix = singleGaussian(0.8, -0.5, 0.2);
    for (const [ex, ey] of [
      [1.3, -0.6],
      [-0.7, 1.1],
      [0.1, 0.1],
    ]) {
      let x = ex;
      let y = ey;
      const n = 4000;
      for (let i = 0; i < n; i++) {
        const t = 1 - i / n;
        const [ux, uy] = flowVelocity(mix, x, y, t);
        x -= ux / n;
        y -= uy / n;
      }
      expect(x).toBeCloseTo(0.8 + 0.2 * ex, 2);
      expect(y).toBeCloseTo(-0.5 + 0.2 * ey, 2);
    }
  });
});

describe('DiffusionEngine', () => {
  it('uses 560 particles by default (within the 500–600 spec) and six targets × three samplers', () => {
    expect(PARTICLE_COUNT).toBeGreaterThanOrEqual(500);
    expect(PARTICLE_COUNT).toBeLessThanOrEqual(600);
    expect(TARGETS).toHaveLength(6);
    expect(SAMPLERS).toEqual(['ddpm', 'ddim', 'flow-matching']);
  });

  it('forward noising starts at the data and ends at the prior noise', () => {
    const engine = new DiffusionEngine({ target: 'heart', sampler: 'ddim' });
    const data = engine.getData();
    const noise = engine.getNoise();
    expect(data).toHaveLength(PARTICLE_COUNT * 2);
    const f0 = engine.forwardAt(0);
    const f1 = engine.forwardAt(1);
    for (let i = 0; i < data.length; i++) {
      expect(f0[i]).toBeCloseTo(data[i], 6);
      expect(f1[i]).toBeCloseTo(noise[i], 1);
    }
  });

  it('draws particles from the target manifold and noise from N(0, I)', () => {
    const engine = new DiffusionEngine({ target: 'two-moons', sampler: 'ddim' });
    expect(meanNearestCenterDistance(engine.getData(), engine.mixture)).toBeLessThan(0.12);
    const noise = engine.getNoise();
    let mean = 0;
    let variance = 0;
    for (const v of noise) mean += v;
    mean /= noise.length;
    for (const v of noise) variance += (v - mean) ** 2;
    variance /= noise.length;
    expect(Math.abs(mean)).toBeLessThan(0.1);
    expect(variance).toBeGreaterThan(0.85);
    expect(variance).toBeLessThan(1.15);
  });

  for (const sampler of SAMPLERS) {
    it(`${sampler} denoises pure noise onto the manifold on every target`, () => {
      for (const target of TARGETS) {
        const engine = new DiffusionEngine({ target, sampler, particles: 160 });
        const start = meanNearestCenterDistance(engine.reverseAt(1), engine.mixture);
        const end = meanNearestCenterDistance(engine.getFinalSamples(), engine.mixture);
        expect(end).toBeLessThan(start * 0.45);
        expect(end).toBeLessThan(0.3);
        for (const v of engine.getFinalSamples()) expect(Number.isFinite(v)).toBe(true);
      }
    });
  }

  it('DDIM and Flow Matching carry noise onto μ + s·ε for a single Gaussian (exact transport map)', () => {
    const mix = singleGaussian(0.9, -0.4, 0.15);
    const noise = Float32Array.of(1.2, -0.8, -0.5, 0.9, 0.05, 0.1, 2.1, 1.4);
    for (const sampler of ['ddim', 'flow-matching'] as const) {
      const final = integrateReverse(mix, sampler, noise, 160, { gaussian: () => 0 }).at(-1)!;
      for (let i = 0; i < noise.length / 2; i++) {
        expect(final[2 * i]).toBeCloseTo(0.9 + 0.15 * noise[2 * i], 1);
        expect(final[2 * i + 1]).toBeCloseTo(-0.4 + 0.15 * noise[2 * i + 1], 1);
        expect(Math.abs(final[2 * i] - (0.9 + 0.15 * noise[2 * i]))).toBeLessThan(0.04);
        expect(Math.abs(final[2 * i + 1] - (-0.4 + 0.15 * noise[2 * i + 1]))).toBeLessThan(0.04);
      }
    }
  });

  it('is exactly reproducible per seed, and different seeds give different samples', () => {
    for (const sampler of SAMPLERS) {
      const options = { target: 'starburst', sampler, particles: 96, steps: 50 } as const;
      const a = new DiffusionEngine({ ...options, seed: 5 });
      const b = new DiffusionEngine({ ...options, seed: 5 });
      const c = new DiffusionEngine({ ...options, seed: 6 });
      expect(Array.from(a.getFinalSamples())).toEqual(Array.from(b.getFinalSamples()));
      expect(Array.from(a.getFinalSamples())).not.toEqual(Array.from(c.getFinalSamples()));
    }
  });

  it('the three samplers follow genuinely different trajectories from the same noise', () => {
    const finals = SAMPLERS.map((sampler) =>
      Array.from(new DiffusionEngine({ target: 'dna-helix', sampler, particles: 120 }).reverseAt(0.4)),
    );
    expect(finals[0]).not.toEqual(finals[1]);
    expect(finals[1]).not.toEqual(finals[2]);
  });

  it('reverseAt is anchored at the noise (t = 1) and at the final samples (t = 0) and interpolates between', () => {
    const engine = new DiffusionEngine({ target: 'swiss-roll', sampler: 'ddpm', particles: 120 });
    expect(Array.from(engine.reverseAt(1))).toEqual(Array.from(engine.getNoise()));
    expect(Array.from(engine.reverseAt(0))).toEqual(Array.from(engine.getFinalSamples()));
    const mid = engine.reverseAt(0.5);
    expect(mid).toHaveLength(120 * 2);
    for (const v of mid) expect(Number.isFinite(v)).toBe(true);
  });

  it('exposes a finite vector field for the arrow overlay, with a pull toward the data at small t', () => {
    for (const sampler of SAMPLERS) {
      const engine = new DiffusionEngine({ target: 'heart', sampler, particles: 16, steps: 8 });
      const arrows = engine.fieldAt(0.05, 12, 12);
      expect(arrows).toHaveLength(144);
      for (const a of arrows) expect(Number.isFinite(a.vx) && Number.isFinite(a.vy)).toBe(true);
    }
    // A point just outside the heart is pulled back toward the centre of mass.
    const engine = new DiffusionEngine({ target: 'gaussian-ring', sampler: 'ddim', particles: 8, steps: 8 });
    const arrows = engine.fieldAt(0.3, 8, 8);
    const far = arrows.reduce((best, a) => (Math.hypot(a.x, a.y) > Math.hypot(best.x, best.y) ? a : best));
    expect(far.vx * far.x + far.vy * far.y).toBeLessThan(0);
  });

  it('never uses Math.random', () => {
    expect(diffusionSource).not.toMatch(/Math\.random/);
  });
});
