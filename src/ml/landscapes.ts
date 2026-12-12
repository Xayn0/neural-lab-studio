import type { LandscapeId, LandscapeMeta, SurfaceGrid } from '../types/lab';

const TWO_PI = 2 * Math.PI;
const RASTRIGIN_LOCAL = 0.9774167884446316;
const SADDLE_MIN_Y = Math.sqrt(0.7 / 0.32);

/**
 * Mathematical metadata, default spawn points, and known minima for each 3D analytical benchmark surface.
 */
export const LANDSCAPE_META: Record<LandscapeId, LandscapeMeta> = {
  saddle: {
    id: 'saddle',
    name: 'Saddle Point Ravine',
    formula: 'f(x, y) = 0.35(x² − y²) + 0.08(x⁴ + y⁴)',
    tagline: 'Flat ridge, steep walls: SGD creeps along the saddle while momentum and Adam roll off it.',
    domain: { minX: -2.2, maxX: 2.2, minY: -2.2, maxY: 2.2 },
    defaultStart: { x: -1.4, y: 0.18 },
    zScale: 0.6,
    minima: [
      { x: 0, y: SADDLE_MIN_Y },
      { x: 0, y: -SADDLE_MIN_Y },
    ],
  },
  rosenbrock: {
    id: 'rosenbrock',
    name: 'Rosenbrock Banana Valley',
    formula: 'f(x, y) = 0.01((1 − x)² + 12(y − x²)²)',
    tagline: 'A narrow curved valley: easy to find, brutal to follow to the minimum.',
    domain: { minX: -1.8, maxX: 1.8, minY: -1.0, maxY: 2.2 },
    defaultStart: { x: -1.3, y: 1.1 },
    zScale: 0.9,
    minima: [{ x: 1, y: 1 }],
  },
  beale: {
    id: 'beale',
    name: 'Beale Plateau',
    formula: 'f(x, y) = 0.02 ln(1 + (1.5 − x + xy)² + (2.25 − x + xy²)² + (2.625 − x + xy³)²)',
    tagline: 'Vast flat plateaus with vanishing gradients: adaptive step sizes shine.',
    domain: { minX: -3.2, maxX: 3.2, minY: -3.2, maxY: 3.2 },
    defaultStart: { x: -1.8, y: 1.6 },
    zScale: 6,
    minima: [{ x: 3, y: 0.5 }],
  },
  himmelblau: {
    id: 'himmelblau',
    name: 'Himmelblau Four Basins',
    formula: 'f(x, y) = ((x² + y − 11)² + (x + y² − 7)²) / 40',
    tagline: 'Four equally deep basins: where you drop the ball decides your destiny.',
    domain: { minX: -4.2, maxX: 4.2, minY: -4.2, maxY: 4.2 },
    defaultStart: { x: -0.2, y: -0.8 },
    zScale: 0.35,
    minima: [
      { x: 3, y: 2 },
      { x: -2.805118, y: 3.131312 },
      { x: -3.77931, y: -3.283186 },
      { x: 3.584428, y: -1.848126 },
    ],
  },
  rastrigin: {
    id: 'rastrigin',
    name: 'Rastrigin Egg Carton',
    formula: 'f(x, y) = (4.4 + x² − 2.2cos 2πx + y² − 2.2cos 2πy) / 10',
    tagline: 'A bowl riddled with local minima: momentum can hop the ridges, SGD gets stuck.',
    domain: { minX: -2.6, maxX: 2.6, minY: -2.6, maxY: 2.6 },
    defaultStart: { x: -1.9, y: 1.7 },
    zScale: 1.4,
    minima: [
      { x: 0, y: 0 },
      { x: RASTRIGIN_LOCAL, y: 0 },
      { x: -RASTRIGIN_LOCAL, y: 0 },
      { x: 0, y: RASTRIGIN_LOCAL },
      { x: 0, y: -RASTRIGIN_LOCAL },
      { x: RASTRIGIN_LOCAL, y: RASTRIGIN_LOCAL },
      { x: RASTRIGIN_LOCAL, y: -RASTRIGIN_LOCAL },
      { x: -RASTRIGIN_LOCAL, y: RASTRIGIN_LOCAL },
      { x: -RASTRIGIN_LOCAL, y: -RASTRIGIN_LOCAL },
    ],
  },
};

function finiteOrZero(v: number): number {
  return Number.isFinite(v) ? v : 0;
}

/**
 * Evaluates height z = f(x, y) and exact analytical gradient (gx, gy) of a benchmark landscape.
 * Non-finite inputs are treated as 0 and outputs are always finite.
 */
export function evaluateLandscape(
  id: LandscapeId,
  x: number,
  y: number,
): { z: number; gx: number; gy: number } {
  const px = finiteOrZero(x);
  const py = finiteOrZero(y);
  let z: number;
  let gx: number;
  let gy: number;

  switch (id) {
    case 'saddle': {
      z = 0.35 * (px * px - py * py) + 0.08 * (px ** 4 + py ** 4);
      gx = 0.7 * px + 0.32 * px ** 3;
      gy = -0.7 * py + 0.32 * py ** 3;
      break;
    }
    case 'rosenbrock': {
      const a = 1 - px;
      const b = py - px * px;
      z = 0.01 * (a * a + 12 * b * b);
      gx = 0.01 * (-2 * a - 48 * px * b);
      gy = 0.24 * b;
      break;
    }
    case 'beale': {
      const y2 = py * py;
      const y3 = y2 * py;
      const a = 1.5 - px + px * py;
      const b = 2.25 - px + px * y2;
      const c = 2.625 - px + px * y3;
      const l = 1 + a * a + b * b + c * c;
      z = 0.02 * Math.log(l);
      gx = (0.02 * (2 * a * (py - 1) + 2 * b * (y2 - 1) + 2 * c * (y3 - 1))) / l;
      gy = (0.02 * (2 * a * px + 2 * b * 2 * px * py + 2 * c * 3 * px * y2)) / l;
      break;
    }
    case 'himmelblau': {
      const u = px * px + py - 11;
      const v = px + py * py - 7;
      z = (u * u + v * v) / 40;
      gx = (4 * u * px + 2 * v) / 40;
      gy = (2 * u + 4 * v * py) / 40;
      break;
    }
    case 'rastrigin': {
      z = 0.1 * (4.4 + px * px - 2.2 * Math.cos(TWO_PI * px) + py * py - 2.2 * Math.cos(TWO_PI * py));
      gx = 0.1 * (2 * px + 2.2 * TWO_PI * Math.sin(TWO_PI * px));
      gy = 0.1 * (2 * py + 2.2 * TWO_PI * Math.sin(TWO_PI * py));
      break;
    }
  }

  return { z: finiteOrZero(z), gx: finiteOrZero(gx), gy: finiteOrZero(gy) };
}

/**
 * Samples a (resolution × resolution) height grid; heights[row][col] spans rows over y (minY → maxY)
 * and columns over x (minX → maxX).
 */
export function sampleSurfaceGrid(id: LandscapeId, resolution = 40): SurfaceGrid {
  const res = Math.max(2, Math.min(256, Math.floor(finiteOrZero(resolution)) || 40));
  const { minX, maxX, minY, maxY } = LANDSCAPE_META[id].domain;
  const heights: number[][] = [];
  let minZ = Infinity;
  let maxZ = -Infinity;

  for (let row = 0; row < res; row++) {
    const y = minY + ((maxY - minY) * row) / (res - 1);
    const line: number[] = [];
    for (let col = 0; col < res; col++) {
      const x = minX + ((maxX - minX) * col) / (res - 1);
      const { z } = evaluateLandscape(id, x, y);
      line.push(z);
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
    }
    heights.push(line);
  }

  return { resolution: res, minX, maxX, minY, maxY, minZ, maxZ, heights };
}
