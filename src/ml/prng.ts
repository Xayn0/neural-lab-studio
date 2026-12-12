/**
 * Deterministic seeded pseudo-random number generation for every NeuralLab simulation.
 * mulberry32 core + Box-Muller Gaussian sampling. Lab code draws all randomness from here,
 * never from the unseeded global generator.
 */
export interface Rng {
  /** Uniform float in [0, 1). */
  next(): number;
  /** Standard normal sample (mean 0, std 1) via Box-Muller. */
  gaussian(): number;
  /** Uniform float in [min, max). */
  range(min: number, max: number): number;
  /** Uniform integer in [min, max] (both inclusive). */
  int(min: number, max: number): number;
  /** Independent child stream derived from this generator's seed and a salt. */
  fork(salt: number | string): Rng;
}

/** murmur3 32-bit finalizer: avalanches all input bits. */
function fmix32(h: number): number {
  h ^= h >>> 16;
  h = Math.imul(h, 0x85ebca6b);
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35);
  h ^= h >>> 16;
  return h >>> 0;
}

function normalizeSeed(seed: number): number {
  if (!Number.isFinite(seed)) return 0x9e3779b9;
  const whole = Math.trunc(seed);
  const frac = Math.trunc((seed - whole) * 0x7fffffff);
  // Fold high bits so seeds beyond 2^32 still differ.
  const high = Math.trunc(whole / 4294967296);
  return (whole ^ frac ^ Math.imul(high, 0x27d4eb2d)) >>> 0;
}

function hashSalt(salt: number | string): number {
  if (typeof salt === 'number') return fmix32(normalizeSeed(salt) ^ 0x5bd1e995);
  // FNV-1a over UTF-16 code units.
  let h = 0x811c9dc5;
  for (let i = 0; i < salt.length; i++) {
    h ^= salt.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return fmix32(h >>> 0);
}

/**
 * Creates a deterministic mulberry32 generator. Identical seeds yield identical streams.
 */
export function createRng(seed: number): Rng {
  const baseSeed = normalizeSeed(seed);
  let state = baseSeed;
  let spareGaussian: number | null = null;

  const next = (): number => {
    state = (state + 0x6d2b79f5) | 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  const gaussian = (): number => {
    if (spareGaussian !== null) {
      const cached = spareGaussian;
      spareGaussian = null;
      return cached;
    }
    // 1 - next() lies in (0, 1], keeping log() finite.
    const u1 = 1 - next();
    const u2 = next();
    const radius = Math.sqrt(-2 * Math.log(u1));
    const theta = 2 * Math.PI * u2;
    spareGaussian = radius * Math.sin(theta);
    return radius * Math.cos(theta);
  };

  return {
    next,
    gaussian,
    range: (min, max) => min + (max - min) * next(),
    int: (min, max) => {
      const lo = Math.ceil(Math.min(min, max));
      const hi = Math.floor(Math.max(min, max));
      if (hi <= lo) return lo;
      return lo + Math.floor(next() * (hi - lo + 1));
    },
    fork: (salt) => createRng(fmix32(baseSeed ^ hashSalt(salt))),
  };
}
