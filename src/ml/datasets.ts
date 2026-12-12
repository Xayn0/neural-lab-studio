import type { DataPoint, DatasetId } from '../types/lab';
import { createRng, type Rng } from './prng';

/** Number of Archimedean turns each spiral arm sweeps. */
const SPIRAL_TURNS = 1.75;

/** Hand-placed starter points for the 'custom' canvas (balanced XOR-like seed). */
const CUSTOM_SEED: readonly DataPoint[] = [
  { x: -0.55, y: 0.5, label: 0 },
  { x: 0.5, y: 0.55, label: 1 },
  { x: 0.55, y: -0.5, label: 0 },
  { x: -0.5, y: -0.55, label: 1 },
  { x: -0.25, y: 0.2, label: 0 },
  { x: 0.2, y: 0.25, label: 1 },
  { x: 0.25, y: -0.2, label: 0 },
  { x: -0.2, y: -0.25, label: 1 },
];

function clamp(value: number, min: number, max: number): number {
  return value < min ? min : value > max ? max : value;
}

function point(x: number, y: number, label: 0 | 1): DataPoint {
  return { x: clamp(x, -1, 1), y: clamp(y, -1, 1), label };
}

/** Splits `count` into two class sizes that differ by at most one. */
function classSizes(count: number): [number, number] {
  return [Math.ceil(count / 2), Math.floor(count / 2)];
}

function shuffleInPlace(points: DataPoint[], rng: Rng): DataPoint[] {
  for (let i = points.length - 1; i > 0; i--) {
    const j = rng.int(0, i);
    const tmp = points[i];
    points[i] = points[j];
    points[j] = tmp;
  }
  return points;
}

function spiral(count: number, noise: number, rng: Rng): DataPoint[] {
  const out: DataPoint[] = [];
  const jitter = noise * 0.3;
  classSizes(count).forEach((size, label) => {
    for (let i = 0; i < size; i++) {
      const t = (i + rng.next()) / size;
      const r = 0.1 + 0.85 * t;
      const theta = t * SPIRAL_TURNS * 2 * Math.PI + label * Math.PI;
      out.push(
        point(
          r * Math.cos(theta) + rng.gaussian() * jitter,
          r * Math.sin(theta) + rng.gaussian() * jitter,
          label as 0 | 1,
        ),
      );
    }
  });
  return out;
}

function rings(count: number, noise: number, rng: Rng): DataPoint[] {
  const out: DataPoint[] = [];
  const jitter = noise * 0.25;
  const [inner, outer] = classSizes(count);
  for (let i = 0; i < inner; i++) {
    // sqrt keeps the disk uniformly filled instead of clumping at the center.
    const r = clamp(0.42 * Math.sqrt(rng.next()) + rng.gaussian() * jitter, 0, 0.42);
    const theta = rng.range(0, 2 * Math.PI);
    out.push(point(r * Math.cos(theta), r * Math.sin(theta), 1));
  }
  for (let i = 0; i < outer; i++) {
    const r = clamp(rng.range(0.68, 0.96) + rng.gaussian() * jitter, 0.68, 0.96);
    const theta = rng.range(0, 2 * Math.PI);
    out.push(point(r * Math.cos(theta), r * Math.sin(theta), 0));
  }
  return out;
}

function xor(count: number, noise: number, rng: Rng): DataPoint[] {
  const out: DataPoint[] = [];
  const spread = 0.1 + noise * 0.6;
  // Keep each sample inside its own quadrant so labels stay consistent with signs.
  const inQuadrant = (value: number, sign: number) => sign * clamp(sign * value, 0.04, 0.98);
  const quadrants: Array<[number, number]> = [
    [1, 1],
    [-1, -1],
    [1, -1],
    [-1, 1],
  ];
  for (let i = 0; i < count; i++) {
    // Alternate (+,+)/(-,-)/(+,-)/(-,+) so classes stay balanced.
    const [sx, sy] = quadrants[i % 4];
    const x = inQuadrant(sx * 0.5 + rng.gaussian() * spread, sx);
    const y = inQuadrant(sy * 0.5 + rng.gaussian() * spread, sy);
    out.push(point(x, y, sx === sy ? 1 : 0));
  }
  return out;
}

function moons(count: number, noise: number, rng: Rng): DataPoint[] {
  const out: DataPoint[] = [];
  const jitter = noise * 0.5;
  const scale = 0.6;
  classSizes(count).forEach((size, label) => {
    for (let i = 0; i < size; i++) {
      const t = ((i + rng.next()) / size) * Math.PI;
      // Classic interlocking moons spanning x in [-1, 2], y in [-0.5, 1], recentered on (0, 0).
      const rawX = label === 0 ? Math.cos(t) : 1 - Math.cos(t);
      const rawY = label === 0 ? Math.sin(t) : 0.5 - Math.sin(t);
      out.push(
        point(
          (rawX - 0.5) * scale + rng.gaussian() * jitter,
          (rawY - 0.25) * scale + rng.gaussian() * jitter,
          label as 0 | 1,
        ),
      );
    }
  });
  return out;
}

function checkerboard(count: number, noise: number, rng: Rng): DataPoint[] {
  const out: DataPoint[] = [];
  const jitter = noise * 0.08;
  const cells = 3;
  const parity = (v: number) => Math.min(cells - 1, Math.floor(((v + 1) / 2) * cells));
  classSizes(count).forEach((size, label) => {
    for (let i = 0; i < size; i++) {
      // Rejection-sample uniform points until they land in a cell of the requested class parity.
      let x = 0;
      let y = 0;
      for (let attempt = 0; attempt < 64; attempt++) {
        x = rng.range(-0.98, 0.98);
        y = rng.range(-0.98, 0.98);
        if ((parity(x) + parity(y)) % 2 === label) break;
      }
      out.push(point(x + rng.gaussian() * jitter, y + rng.gaussian() * jitter, label as 0 | 1));
    }
  });
  return out;
}

const CLUSTER_CENTERS: ReadonlyArray<{ x: number; y: number; label: 0 | 1 }> = [
  { x: -0.55, y: -0.5, label: 0 },
  { x: 0.05, y: 0.62, label: 0 },
  { x: 0.58, y: -0.18, label: 1 },
  { x: -0.5, y: 0.2, label: 1 },
];

function clusters(count: number, noise: number, rng: Rng): DataPoint[] {
  const out: DataPoint[] = [];
  const spread = 0.1 + noise * 0.35;
  classSizes(count).forEach((size, label) => {
    const centers = CLUSTER_CENTERS.filter((c) => c.label === label);
    for (let i = 0; i < size; i++) {
      const c = centers[i % centers.length];
      out.push(point(c.x + rng.gaussian() * spread, c.y + rng.gaussian() * spread, label as 0 | 1));
    }
  });
  return out;
}

/** Decision curve of the 'sine' dataset: y = 0.5·sin(1.5πx). */
function sineCurve(x: number): number {
  return 0.5 * Math.sin(1.5 * Math.PI * x);
}

function sine(count: number, noise: number, rng: Rng): DataPoint[] {
  const out: DataPoint[] = [];
  const jitter = noise * 0.12;
  classSizes(count).forEach((size, label) => {
    for (let i = 0; i < size; i++) {
      const x = rng.range(-1, 1);
      const gap = rng.range(0.07, 1.0);
      const y = label === 1 ? sineCurve(x) + gap : sineCurve(x) - gap;
      out.push(point(x + rng.gaussian() * jitter, y + rng.gaussian() * jitter, label as 0 | 1));
    }
  });
  return out;
}

/**
 * Generates a deterministic, class-balanced 2D binary classification dataset
 * normalized within [-1, 1] x [-1, 1].
 */
export function generateDataset(
  id: DatasetId,
  count = 200,
  noise = 0.12,
  seed = 20261212,
): DataPoint[] {
  const n = Number.isFinite(count) ? Math.max(0, Math.floor(count)) : 0;
  if (n === 0) return [];
  const sigma = Number.isFinite(noise) ? clamp(noise, 0, 1) : 0;
  const rng = createRng(seed).fork(id);

  switch (id) {
    case 'spiral':
      return shuffleInPlace(spiral(n, sigma, rng), rng);
    case 'rings':
      return shuffleInPlace(rings(n, sigma, rng), rng);
    case 'xor':
      return shuffleInPlace(xor(n, sigma, rng), rng);
    case 'moons':
      return shuffleInPlace(moons(n, sigma, rng), rng);
    case 'checkerboard':
      return shuffleInPlace(checkerboard(n, sigma, rng), rng);
    case 'clusters':
      return shuffleInPlace(clusters(n, sigma, rng), rng);
    case 'sine':
      return shuffleInPlace(sine(n, sigma, rng), rng);
    case 'custom':
      return CUSTOM_SEED.slice(0, Math.min(n, CUSTOM_SEED.length)).map((p) => ({ ...p }));
    default:
      return [];
  }
}
