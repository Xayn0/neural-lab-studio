/**
 * Deterministic 2D score-based generative modelling: the data distribution is an exact Gaussian mixture, so the
 * score ∇ₓ log pₜ(x) of the noised marginal (and the flow-matching velocity field) have closed forms.
 * Three real samplers run on it:
 *   DDPM          Euler–Maruyama discretisation of the stochastic reverse VP-SDE (Langevin-style noise injection)
 *   DDIM          deterministic probability-flow ODE (η = 0), the genuine DDIM update on the closed-form score
 *   Flow Matching straight-path rectified-flow ODE x_t = (1−t)·x₀ + t·ε with the exact marginal velocity
 * Time convention everywhere: t = 0 is clean data, t = 1 is pure Gaussian noise.
 */
import { createRng } from './prng';

export type TargetId = 'swiss-roll' | 'heart' | 'gaussian-ring' | 'two-moons' | 'starburst' | 'dna-helix';
export type SamplerId = 'ddpm' | 'ddim' | 'flow-matching';

export const PARTICLE_COUNT = 560;
export const DEFAULT_STEPS = 120;
const FLOW_STEPS = 80;
/** Half-width of the square world region shown on screen. */
export const VIEW_EXTENT = 2.4;
export const DEFAULT_DIFFUSION_SEED = 20261212;

export const TARGET_META: Array<{ id: TargetId; label: string }> = [
  { id: 'swiss-roll', label: 'Swiss Roll' },
  { id: 'heart', label: 'Heart' },
  { id: 'gaussian-ring', label: '8-Gaussians Ring' },
  { id: 'two-moons', label: 'Two Moons' },
  { id: 'starburst', label: 'Starburst' },
  { id: 'dna-helix', label: 'DNA Helix' },
];

export const SAMPLER_META: Record<
  SamplerId,
  { id: SamplerId; label: string; kind: string; formula: string; description: string }
> = {
  ddpm: {
    id: 'ddpm',
    label: 'DDPM',
    kind: 'Stochastic reverse SDE',
    formula: 'dx = [βx/2 + β∇log pₜ]dt + √β dw',
    description:
      'Euler–Maruyama steps of the reverse VP-SDE (the continuous-time form of DDPM sampling): every step follows the score and injects fresh noise.',
  },
  ddim: {
    id: 'ddim',
    label: 'DDIM',
    kind: 'Probability-flow ODE',
    formula: 'xₛ = αₛ·x̂₀ + σₛ·ε̂   (η = 0)',
    description:
      'Deterministic probability-flow ODE: the same noise always lands on the same point of the manifold.',
  },
  'flow-matching': {
    id: 'flow-matching',
    label: 'Flow Matching',
    kind: 'Straight-line velocity field',
    formula: 'dx/dt = E[ε − x₀ | xₜ],  xₜ = (1−t)x₀ + tε',
    description:
      'Straight-line paths from noise to data; the exact marginal velocity field is integrated backwards with Heun steps.',
  },
};

/** Equal-weight isotropic Gaussian mixture: component k is N(centers[2k..2k+1], sigmas[k]²·I). */
export interface GaussianMixture {
  count: number;
  centers: Float64Array;
  sigmas: Float64Array;
}

// ---------------------------------------------------------------------------
// Target manifolds
// ---------------------------------------------------------------------------

function makeMixture(points: Array<[number, number]>, sigma: number): GaussianMixture {
  const centers = new Float64Array(points.length * 2);
  const sigmas = new Float64Array(points.length).fill(sigma);
  points.forEach(([x, y], i) => {
    centers[2 * i] = x;
    centers[2 * i + 1] = y;
  });
  return { count: points.length, centers, sigmas };
}

function recenter(points: Array<[number, number]>): Array<[number, number]> {
  let mx = 0;
  let my = 0;
  for (const [x, y] of points) {
    mx += x;
    my += y;
  }
  mx /= points.length;
  my /= points.length;
  return points.map(([x, y]) => [x - mx, y - my]);
}

/** Builds the Gaussian mixture whose component centres trace the named manifold. */
export function buildTarget(id: TargetId): GaussianMixture {
  switch (id) {
    case 'swiss-roll': {
      const pts: Array<[number, number]> = [];
      const k = 56;
      for (let i = 0; i < k; i++) {
        const theta = 0.8 * Math.PI + (i / (k - 1)) * 2.6 * Math.PI;
        const r = 0.115 * theta;
        pts.push([r * Math.cos(theta), r * Math.sin(theta)]);
      }
      return makeMixture(recenter(pts), 0.06);
    }
    case 'heart': {
      const pts: Array<[number, number]> = [];
      const k = 56;
      for (let i = 0; i < k; i++) {
        const t = (i / k) * 2 * Math.PI;
        const x = (16 * Math.sin(t) ** 3) / 11.5;
        const y = (13 * Math.cos(t) - 5 * Math.cos(2 * t) - 2 * Math.cos(3 * t) - Math.cos(4 * t)) / 11.5;
        pts.push([x, y]);
      }
      return makeMixture(recenter(pts), 0.06);
    }
    case 'gaussian-ring': {
      const pts: Array<[number, number]> = [];
      for (let i = 0; i < 8; i++) {
        const a = (i / 8) * 2 * Math.PI;
        pts.push([1.45 * Math.cos(a), 1.45 * Math.sin(a)]);
      }
      return makeMixture(pts, 0.17);
    }
    case 'two-moons': {
      const pts: Array<[number, number]> = [];
      const per = 28;
      for (let i = 0; i < per; i++) {
        const phi = (i / (per - 1)) * Math.PI;
        pts.push([Math.cos(phi), Math.sin(phi)]);
      }
      for (let i = 0; i < per; i++) {
        const phi = (i / (per - 1)) * Math.PI;
        pts.push([1 - Math.cos(phi), 0.5 - Math.sin(phi)]);
      }
      return makeMixture(recenter(pts).map(([x, y]) => [x * 1.15, y * 1.15] as [number, number]), 0.07);
    }
    case 'starburst': {
      const pts: Array<[number, number]> = [];
      for (let spoke = 0; spoke < 8; spoke++) {
        const a = (spoke / 8) * 2 * Math.PI + Math.PI / 8;
        for (let j = 0; j < 8; j++) {
          const r = 0.2 + (j / 7) * 1.4;
          pts.push([r * Math.cos(a), r * Math.sin(a)]);
        }
      }
      return makeMixture(pts, 0.08);
    }
    case 'dna-helix': {
      const pts: Array<[number, number]> = [];
      const strand = (sign: number) => 0.62 * sign;
      for (const sign of [1, -1]) {
        for (let i = 0; i < 24; i++) {
          const x = -1.7 + (i / 23) * 3.4;
          pts.push([x, strand(sign) * Math.sin(2.4 * x)]);
        }
      }
      for (let j = 0; j < 8; j++) {
        const x = -1.5 + (j / 7) * 3;
        const top = 0.62 * Math.sin(2.4 * x);
        for (const f of [0.25, 0.5, 0.75]) pts.push([x, top + (-top - top) * f]);
      }
      return makeMixture(pts, 0.065);
    }
  }
}

// ---------------------------------------------------------------------------
// Noise schedule (variance-preserving, linear β)
// ---------------------------------------------------------------------------

const BETA_MIN = 0.1;
const BETA_MAX = 20;
const TWO_PI = 2 * Math.PI;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

export interface NoiseLevel {
  /** Signal coefficient: xₜ = α·x₀ + σ·ε. */
  alpha: number;
  /** Noise std σ = √(1 − α²). */
  sigma: number;
  /** Instantaneous β(t) of the VP-SDE. */
  beta: number;
}

export function noiseSchedule(t: number): NoiseLevel {
  const tt = clamp(Number.isFinite(t) ? t : 0, 0, 1);
  const integral = BETA_MIN * tt + 0.5 * (BETA_MAX - BETA_MIN) * tt * tt;
  const alpha = Math.exp(-0.5 * integral);
  // 1 − α² = −expm1(−∫β): exact even when t is tiny.
  const sigma = Math.sqrt(-Math.expm1(-integral));
  return { alpha, sigma, beta: BETA_MIN + (BETA_MAX - BETA_MIN) * tt };
}

// ---------------------------------------------------------------------------
// Closed-form score and velocity of the Gaussian-mixture marginals
// ---------------------------------------------------------------------------

let scratch = new Float64Array(128);

function scratchFor(count: number): Float64Array {
  if (scratch.length < count) scratch = new Float64Array(count);
  return scratch;
}

/** Fills scratch[0..K) with softmax responsibilities and returns log Σₖ exp(logₖ) (unnormalised, no 1/K). */
function responsibilities(logs: Float64Array, count: number): number {
  let peak = -Infinity;
  for (let k = 0; k < count; k++) if (logs[k] > peak) peak = logs[k];
  let sum = 0;
  for (let k = 0; k < count; k++) {
    logs[k] = Math.exp(logs[k] - peak);
    sum += logs[k];
  }
  const inv = sum > 0 ? 1 / sum : 0;
  for (let k = 0; k < count; k++) logs[k] *= inv;
  return peak + Math.log(sum);
}

/**
 * log pₜ(x, y) of the noised marginal pₜ = Σₖ (1/K)·N(α·μₖ, (α²σₖ² + σₜ²)·I). Exact.
 */
export function mixtureLogDensity(mix: GaussianMixture, x: number, y: number, t: number): number {
  const { alpha, sigma } = noiseSchedule(t);
  const s2 = sigma * sigma;
  const logs = scratchFor(mix.count);
  for (let k = 0; k < mix.count; k++) {
    const v = alpha * alpha * mix.sigmas[k] * mix.sigmas[k] + s2;
    const dx = x - alpha * mix.centers[2 * k];
    const dy = y - alpha * mix.centers[2 * k + 1];
    logs[k] = -0.5 * (dx * dx + dy * dy) / v - Math.log(v);
  }
  const lse = responsibilities(logs, mix.count);
  return lse - Math.log(mix.count) - Math.log(TWO_PI);
}

/**
 * Exact score ∇ₓ log pₜ(x) = Σₖ rₖ(x)·(α·μₖ − x) / (α²σₖ² + σₜ²) with posterior component weights rₖ.
 */
export function mixtureScore(mix: GaussianMixture, x: number, y: number, t: number): [number, number] {
  const { alpha, sigma } = noiseSchedule(t);
  const s2 = sigma * sigma;
  const logs = scratchFor(mix.count);
  for (let k = 0; k < mix.count; k++) {
    const v = alpha * alpha * mix.sigmas[k] * mix.sigmas[k] + s2;
    const dx = x - alpha * mix.centers[2 * k];
    const dy = y - alpha * mix.centers[2 * k + 1];
    logs[k] = -0.5 * (dx * dx + dy * dy) / v - Math.log(v);
  }
  responsibilities(logs, mix.count);
  let sx = 0;
  let sy = 0;
  for (let k = 0; k < mix.count; k++) {
    const r = logs[k];
    if (r < 1e-12) continue;
    const v = alpha * alpha * mix.sigmas[k] * mix.sigmas[k] + s2;
    sx += (r * (alpha * mix.centers[2 * k] - x)) / v;
    sy += (r * (alpha * mix.centers[2 * k + 1] - y)) / v;
  }
  return [sx, sy];
}

/**
 * Marginal velocity of the straight-line path xₜ = (1−t)·x₀ + t·ε: u(x, t) = E[ε − x₀ | xₜ = x].
 * For component k (x₀ ~ N(μ, s²I), ε ~ N(0, I)): E[ε − x₀ | x, k] = ((t − (1−t)s²)(x − (1−t)μ))/v − μ with
 * v = (1−t)²s² + t². The mixture velocity weights these by the posterior rₖ(x).
 */
export function flowVelocity(mix: GaussianMixture, x: number, y: number, t: number): [number, number] {
  const tt = clamp(Number.isFinite(t) ? t : 0, 0, 1);
  const a = 1 - tt;
  const b = tt;
  const logs = scratchFor(mix.count);
  for (let k = 0; k < mix.count; k++) {
    const s2 = mix.sigmas[k] * mix.sigmas[k];
    const v = a * a * s2 + b * b;
    const dx = x - a * mix.centers[2 * k];
    const dy = y - a * mix.centers[2 * k + 1];
    logs[k] = -0.5 * (dx * dx + dy * dy) / v - Math.log(v);
  }
  responsibilities(logs, mix.count);
  let ux = 0;
  let uy = 0;
  for (let k = 0; k < mix.count; k++) {
    const r = logs[k];
    if (r < 1e-12) continue;
    const s2 = mix.sigmas[k] * mix.sigmas[k];
    const v = a * a * s2 + b * b;
    const coef = (b - a * s2) / v;
    ux += r * (coef * (x - a * mix.centers[2 * k]) - mix.centers[2 * k]);
    uy += r * (coef * (y - a * mix.centers[2 * k + 1]) - mix.centers[2 * k + 1]);
  }
  return [ux, uy];
}

// ---------------------------------------------------------------------------
// Time grid
// ---------------------------------------------------------------------------

const GRID_POWER = 1.5;

/** Time of sampler step i: t₀ = 1 (noise) … t_N = 0 (data), denser near 0 where the score is stiff. */
export function stepTime(index: number, steps: number): number {
  const frac = clamp(index / Math.max(1, steps), 0, 1);
  return Math.pow(1 - frac, GRID_POWER);
}

/** Inverse of stepTime: fractional step index of time t. */
export function stepIndexAtTime(t: number, steps: number): number {
  const tt = clamp(Number.isFinite(t) ? t : 0, 0, 1);
  return steps * (1 - Math.pow(tt, 1 / GRID_POWER));
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

export interface DiffusionOptions {
  target: TargetId;
  sampler: SamplerId;
  particles?: number;
  steps?: number;
  seed?: number;
}

export interface FieldArrow {
  x: number;
  y: number;
  vx: number;
  vy: number;
}

/**
 * Holds the clean particles x₀ (drawn from the mixture), the prior noise ε, and the full pre-computed reverse
 * trajectory of the chosen sampler, so the UI can scrub t in either direction instantly and deterministically.
 */
export class DiffusionEngine {
  readonly mixture: GaussianMixture;
  readonly sampler: SamplerId;
  readonly particles: number;
  readonly steps: number;
  private readonly data: Float32Array;
  private readonly noise: Float32Array;
  private readonly trajectory: Float32Array[];

  constructor(options: DiffusionOptions) {
    this.mixture = buildTarget(options.target);
    this.sampler = options.sampler;
    this.particles = Math.max(1, Math.floor(options.particles ?? PARTICLE_COUNT));
    // Heun's second-order flow integrator needs fewer steps than the first-order diffusion samplers.
    const defaultSteps = options.sampler === 'flow-matching' ? FLOW_STEPS : DEFAULT_STEPS;
    this.steps = Math.max(2, Math.floor(options.steps ?? defaultSteps));
    const seed = options.seed ?? DEFAULT_DIFFUSION_SEED;

    const dataRng = createRng(seed).fork('diffusion-data');
    const noiseRng = createRng(seed).fork('diffusion-noise');
    this.data = new Float32Array(this.particles * 2);
    this.noise = new Float32Array(this.particles * 2);
    for (let i = 0; i < this.particles; i++) {
      const k = i % this.mixture.count;
      const s = this.mixture.sigmas[k];
      this.data[2 * i] = this.mixture.centers[2 * k] + dataRng.gaussian() * s;
      this.data[2 * i + 1] = this.mixture.centers[2 * k + 1] + dataRng.gaussian() * s;
      this.noise[2 * i] = noiseRng.gaussian();
      this.noise[2 * i + 1] = noiseRng.gaussian();
    }
    this.trajectory = integrateReverse(
      this.mixture,
      this.sampler,
      this.noise,
      this.steps,
      createRng(seed).fork('ddpm-langevin'),
    );
  }

  /** Clean samples x₀ (length 2·particles, interleaved x, y). */
  getData(): Float32Array {
    return this.data.slice();
  }

  /** Prior noise ε ~ N(0, I) that every reverse trajectory starts from. */
  getNoise(): Float32Array {
    return this.noise.slice();
  }

  /** Samples produced by the reverse process at t = 0. */
  getFinalSamples(): Float32Array {
    return this.trajectory[this.steps].slice();
  }

  /** Exact forward marginal xₜ = α·x₀ + σ·ε. */
  forwardAt(t: number): Float32Array {
    const { alpha, sigma } = noiseSchedule(t);
    const out = new Float32Array(this.particles * 2);
    for (let i = 0; i < out.length; i++) out[i] = alpha * this.data[i] + sigma * this.noise[i];
    return out;
  }

  /** Straight-line flow-matching marginal xₜ = (1−t)·x₀ + t·ε (used for the flow sampler's forward view). */
  flowForwardAt(t: number): Float32Array {
    const tt = clamp(Number.isFinite(t) ? t : 0, 0, 1);
    const out = new Float32Array(this.particles * 2);
    for (let i = 0; i < out.length; i++) out[i] = (1 - tt) * this.data[i] + tt * this.noise[i];
    return out;
  }

  /** Forward-noising view of the sampler's own process at time t. */
  forwardView(t: number): Float32Array {
    return this.sampler === 'flow-matching' ? this.flowForwardAt(t) : this.forwardAt(t);
  }

  /** Reverse-denoising state at time t, linearly interpolated between sampler steps. */
  reverseAt(t: number): Float32Array {
    const pos = clamp(stepIndexAtTime(t, this.steps), 0, this.steps);
    const lo = Math.floor(pos);
    const hi = Math.min(this.steps, lo + 1);
    const f = pos - lo;
    const a = this.trajectory[lo];
    const b = this.trajectory[hi];
    const out = new Float32Array(a.length);
    for (let i = 0; i < out.length; i++) out[i] = a[i] + (b[i] - a[i]) * f;
    return out;
  }

  /**
   * Vector field arrows on a regular grid over [-extent, extent]²: ∇log pₜ for the diffusion samplers and the
   * reverse flow direction −u for flow matching (the way particles move while denoising).
   */
  fieldAt(t: number, cols: number, rows: number, extent = VIEW_EXTENT): FieldArrow[] {
    const arrows: FieldArrow[] = [];
    const c = Math.max(2, Math.floor(cols));
    const r = Math.max(2, Math.floor(rows));
    for (let row = 0; row < r; row++) {
      for (let col = 0; col < c; col++) {
        const x = -extent + ((col + 0.5) / c) * 2 * extent;
        const y = -extent + ((row + 0.5) / r) * 2 * extent;
        const [vx, vy] =
          this.sampler === 'flow-matching'
            ? flowVelocity(this.mixture, x, y, t).map((v) => -v)
            : mixtureScore(this.mixture, x, y, t);
        arrows.push({ x, y, vx: Number.isFinite(vx) ? vx : 0, vy: Number.isFinite(vy) ? vy : 0 });
      }
    }
    return arrows;
  }
}

/**
 * Runs a sampler backwards from t = 1 to t = 0 on `noise` (interleaved x, y) and returns the state after every
 * step: `steps + 1` snapshots, the first being the noise itself and the last the generated samples.
 */
export function integrateReverse(
  mix: GaussianMixture,
  sampler: SamplerId,
  noise: Float32Array,
  steps: number,
  langevinRng: { gaussian(): number },
): Float32Array[] {
  const n = Math.max(1, Math.floor(steps));
  const dim = noise.length;
  const count = Math.floor(dim / 2);
  const snapshots: Float32Array[] = [noise.slice()];
  let x = noise.slice();

  for (let i = 0; i < n; i++) {
    const t0 = stepTime(i, n);
    const t1 = stepTime(i + 1, n);
    const dt = t0 - t1;
    const next = new Float32Array(dim);
    const last = i === n - 1;

    for (let p = 0; p < count; p++) {
      const px = x[2 * p];
      const py = x[2 * p + 1];
      let nx: number;
      let ny: number;

      if (sampler === 'ddpm') {
        const { beta } = noiseSchedule(t0);
        const [sx, sy] = mixtureScore(mix, px, py, t0);
        const amp = last ? 0 : Math.sqrt(beta * dt);
        nx = px + beta * (0.5 * px + sx) * dt + amp * langevinRng.gaussian();
        ny = py + beta * (0.5 * py + sy) * dt + amp * langevinRng.gaussian();
      } else if (sampler === 'ddim') {
        const a0 = noiseSchedule(t0);
        const a1 = noiseSchedule(t1);
        const [sx, sy] = mixtureScore(mix, px, py, t0);
        const ratio = a1.alpha / a0.alpha;
        const s2 = a0.sigma * a0.sigma;
        // xₛ = αₛ·x̂₀ + σₛ·ε̂ with x̂₀ = (x + σₜ²·score)/αₜ and ε̂ = −σₜ·score, in ratio form for stability.
        nx = ratio * (px + s2 * sx) - a1.sigma * a0.sigma * sx;
        ny = ratio * (py + s2 * sy) - a1.sigma * a0.sigma * sy;
      } else {
        // Heun (2nd order) on dx/dt = u(x, t), integrated from t0 down to t1.
        const [u1x, u1y] = flowVelocity(mix, px, py, t0);
        const mx = px - dt * u1x;
        const my = py - dt * u1y;
        const [u2x, u2y] = flowVelocity(mix, mx, my, t1);
        nx = px - 0.5 * dt * (u1x + u2x);
        ny = py - 0.5 * dt * (u1y + u2y);
      }

      next[2 * p] = Number.isFinite(nx) ? clamp(nx, -12, 12) : px;
      next[2 * p + 1] = Number.isFinite(ny) ? clamp(ny, -12, 12) : py;
    }
    x = next;
    snapshots.push(next);
  }
  return snapshots;
}

/** Mean Euclidean distance from each sample to its nearest mixture component centre (a "manifold error"). */
export function meanNearestCenterDistance(points: ArrayLike<number>, mix: GaussianMixture): number {
  const n = Math.floor(points.length / 2);
  if (n === 0) return 0;
  let total = 0;
  for (let i = 0; i < n; i++) {
    let best = Infinity;
    for (let k = 0; k < mix.count; k++) {
      const d = Math.hypot(points[2 * i] - mix.centers[2 * k], points[2 * i + 1] - mix.centers[2 * k + 1]);
      if (d < best) best = d;
    }
    total += best;
  }
  return total / n;
}
