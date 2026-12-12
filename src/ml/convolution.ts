/**
 * Deterministic CNN building blocks for the Convolution Lab: valid 2D cross-correlation (what deep-learning
 * frameworks call "convolution"), ReLU and 2×2 max-pooling on small square grids, plus crisp built-in patterns
 * and a bank of classic 3×3 kernels. No randomness anywhere: identical inputs always give identical maps.
 */

/** Default square grid side (MNIST-sized). Every function also accepts other sizes such as 24. */
export const GRID_SIZE = 28;
export const KERNEL_SIZE = 3;

export type PatternId =
  | 'digit-8'
  | 'digit-3'
  | 'robot-face'
  | 'checkerboard'
  | 'rings'
  | 'custom';

export type KernelId =
  | 'sobel-x'
  | 'sobel-y'
  | 'edge-magnitude'
  | 'laplacian'
  | 'sharpen'
  | 'gaussian-blur'
  | 'emboss'
  | 'diagonal-gabor'
  | 'box-blur'
  | 'custom';

export const PATTERN_META: Array<{ id: PatternId; label: string }> = [
  { id: 'digit-8', label: 'Digit 8' },
  { id: 'digit-3', label: 'Digit 3' },
  { id: 'robot-face', label: 'Robot Face' },
  { id: 'checkerboard', label: 'Checkerboard' },
  { id: 'rings', label: 'Concentric Rings' },
  { id: 'custom', label: 'Custom Paintable Grid' },
];

export interface KernelSpec {
  id: KernelId;
  name: string;
  description: string;
  /** 'single' convolves with `weights`; 'magnitude' returns sqrt(Gx² + Gy²) from `weights` (Gx) and `weightsY` (Gy). */
  kind: 'single' | 'magnitude';
  /** Row-major 3×3 weights (Gx for the magnitude kernel). */
  weights: number[];
  weightsY?: number[];
}

const SOBEL_X = [-1, 0, 1, -2, 0, 2, -1, 0, 1];
const SOBEL_Y = [-1, -2, -1, 0, 0, 0, 1, 2, 1];

/**
 * 3×3 Gabor-style detector tuned to the "/" diagonal: Gaussian envelope × cosine carrier at 45°,
 * shifted to zero mean so flat regions respond with exactly 0.
 */
function diagonalGabor(): number[] {
  const wavelength = 2.6;
  const sigma = 1.1;
  const theta = Math.PI / 4;
  const raw: number[] = [];
  for (let y = -1; y <= 1; y++) {
    for (let x = -1; x <= 1; x++) {
      // Carrier runs perpendicular to the "/" stripe direction, i.e. along (cos θ, -sin θ) in image coords.
      const carrier = x * Math.cos(theta) - y * Math.sin(theta);
      const envelope = Math.exp(-(x * x + y * y) / (2 * sigma * sigma));
      raw.push(envelope * Math.cos((2 * Math.PI * carrier) / wavelength));
    }
  }
  const mean = raw.reduce((a, b) => a + b, 0) / raw.length;
  const centered = raw.map((v) => v - mean);
  const peak = centered.reduce((m, v) => Math.max(m, Math.abs(v)), 0) || 1;
  return centered.map((v) => Math.round((v / peak) * 100) / 100);
}

export const KERNEL_META: Record<KernelId, KernelSpec> = {
  'sobel-x': {
    id: 'sobel-x',
    name: 'Sobel X',
    description: 'Horizontal gradient: lights up vertical edges.',
    kind: 'single',
    weights: SOBEL_X,
  },
  'sobel-y': {
    id: 'sobel-y',
    name: 'Sobel Y',
    description: 'Vertical gradient: lights up horizontal edges.',
    kind: 'single',
    weights: SOBEL_Y,
  },
  'edge-magnitude': {
    id: 'edge-magnitude',
    name: 'Edge Magnitude',
    description: 'sqrt(Gx² + Gy²): every edge, any orientation.',
    kind: 'magnitude',
    weights: SOBEL_X,
    weightsY: SOBEL_Y,
  },
  laplacian: {
    id: 'laplacian',
    name: 'Laplacian',
    description: 'Second derivative: isolates blobs, corners and thin lines.',
    kind: 'single',
    weights: [0, 1, 0, 1, -4, 1, 0, 1, 0],
  },
  sharpen: {
    id: 'sharpen',
    name: 'Sharpen',
    description: 'Identity plus Laplacian: boosts local contrast.',
    kind: 'single',
    weights: [0, -1, 0, -1, 5, -1, 0, -1, 0],
  },
  'gaussian-blur': {
    id: 'gaussian-blur',
    name: 'Gaussian Blur',
    description: 'Weighted average, heavier at the center: smooths noise.',
    kind: 'single',
    weights: [1 / 16, 2 / 16, 1 / 16, 2 / 16, 4 / 16, 2 / 16, 1 / 16, 2 / 16, 1 / 16],
  },
  emboss: {
    id: 'emboss',
    name: 'Emboss',
    description: 'Directional relief: edges facing the light glow, the rest sink.',
    kind: 'single',
    weights: [-2, -1, 0, -1, 1, 1, 0, 1, 2],
  },
  'diagonal-gabor': {
    id: 'diagonal-gabor',
    name: 'Diagonal Gabor',
    description: 'Oriented band-pass filter that responds to "/" strokes.',
    kind: 'single',
    weights: diagonalGabor(),
  },
  'box-blur': {
    id: 'box-blur',
    name: 'Box Blur',
    description: 'Uniform 3×3 average.',
    kind: 'single',
    weights: new Array<number>(9).fill(1 / 9),
  },
  custom: {
    id: 'custom',
    name: 'Custom 3×3',
    description: 'Edit the nine weights yourself.',
    kind: 'single',
    weights: [0, 0, 0, 0, 1, 0, 0, 0, 0],
  },
};

export const KERNEL_ORDER: KernelId[] = [
  'sobel-x',
  'sobel-y',
  'edge-magnitude',
  'laplacian',
  'sharpen',
  'gaussian-blur',
  'emboss',
  'diagonal-gabor',
  'box-blur',
  'custom',
];

function finiteOr(value: number, fallback: number): number {
  return Number.isFinite(value) ? value : fallback;
}

/** Resolves a kernel spec; for 'custom' the supplied weights (non-finite entries become 0) replace the defaults. */
export function resolveKernel(id: KernelId, customWeights?: readonly number[]): KernelSpec {
  const base = KERNEL_META[id] ?? KERNEL_META['sobel-x'];
  if (id !== 'custom') return { ...base, weights: base.weights.slice(), weightsY: base.weightsY?.slice() };
  const weights = Array.from({ length: 9 }, (_, i) => finiteOr(customWeights?.[i] ?? base.weights[i], 0));
  return { ...base, weights };
}

// ---------------------------------------------------------------------------
// Patterns
// ---------------------------------------------------------------------------

function blank(size: number): Float32Array {
  return new Float32Array(size * size);
}

function put(grid: Float32Array, size: number, x: number, y: number, value = 1): void {
  const xi = Math.round(x);
  const yi = Math.round(y);
  if (xi >= 0 && xi < size && yi >= 0 && yi < size) grid[yi * size + xi] = value;
}

/** Fills every pixel whose centre satisfies `inside`. */
function raster(size: number, inside: (x: number, y: number) => boolean): Float32Array {
  const grid = blank(size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      if (inside(x + 0.5, y + 0.5)) grid[y * size + x] = 1;
    }
  }
  return grid;
}

function union(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) out[i] = Math.max(a[i], b[i]);
  return out;
}

function ringShape(size: number, cx: number, cy: number, rx: number, ry: number, thickness: number): Float32Array {
  return raster(size, (x, y) => {
    const d = Math.hypot((x - cx) / rx, (y - cy) / ry);
    return Math.abs(d - 1) * Math.min(rx, ry) <= thickness / 2;
  });
}

function rectOutline(
  size: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  thickness: number,
): Float32Array {
  return raster(size, (x, y) => {
    if (x < x0 || x > x1 || y < y0 || y > y1) return false;
    return x - x0 < thickness || x1 - x < thickness || y - y0 < thickness || y1 - y < thickness;
  });
}

function rectFill(size: number, x0: number, y0: number, x1: number, y1: number): Float32Array {
  return raster(size, (x, y) => x >= x0 && x <= x1 && y >= y0 && y <= y1);
}

/** Stroke made of a polyline of points given in a 28-unit design space; scales to any grid size. */
function strokePolyline(size: number, points: Array<[number, number]>, thickness: number): Float32Array {
  const scale = size / 28;
  const grid = blank(size);
  for (let i = 0; i < points.length - 1; i++) {
    const [ax, ay] = points[i];
    const [bx, by] = points[i + 1];
    const len = Math.hypot(bx - ax, by - ay) * scale;
    const steps = Math.max(2, Math.ceil(len * 3));
    for (let s = 0; s <= steps; s++) {
      const t = s / steps;
      const px = (ax + (bx - ax) * t) * scale;
      const py = (ay + (by - ay) * t) * scale;
      const r = (thickness * scale) / 2;
      for (let y = Math.floor(py - r); y <= Math.ceil(py + r); y++) {
        for (let x = Math.floor(px - r); x <= Math.ceil(px + r); x++) {
          if (Math.hypot(x + 0.5 - px, y + 0.5 - py) <= r) put(grid, size, x, y);
        }
      }
    }
  }
  return grid;
}

function arcPoints(
  cx: number,
  cy: number,
  rx: number,
  ry: number,
  fromRad: number,
  toRad: number,
  segments = 24,
): Array<[number, number]> {
  const pts: Array<[number, number]> = [];
  for (let i = 0; i <= segments; i++) {
    const a = fromRad + ((toRad - fromRad) * i) / segments;
    pts.push([cx + rx * Math.cos(a), cy + ry * Math.sin(a)]);
  }
  return pts;
}

/**
 * Generates a crisp, deterministic pattern with pixel values in [0, 1]. 'custom' starts as a bold plus sign
 * so the paintable canvas is never empty.
 */
export function generatePattern(id: PatternId, size = GRID_SIZE): Float32Array {
  const n = Math.max(8, Math.floor(finiteOr(size, GRID_SIZE)));
  const k = n / 28;
  switch (id) {
    case 'digit-8':
      return union(
        ringShape(n, 14 * k, 8.8 * k, 5.2 * k, 5.2 * k, 2.6 * k),
        ringShape(n, 14 * k, 19 * k, 6.4 * k, 6 * k, 2.6 * k),
      );
    case 'digit-3':
      return union(
        strokePolyline(n, arcPoints(13, 9, 6.2, 4.6, -Math.PI * 0.85, Math.PI * 0.5), 2.7),
        strokePolyline(n, arcPoints(13, 19.2, 7, 5.6, -Math.PI * 0.5, Math.PI * 0.85), 2.7),
      );
    case 'robot-face': {
      let face = rectOutline(n, 5 * k, 6 * k, 23 * k, 24 * k, 1.8 * k);
      face = union(face, rectFill(n, 9 * k, 11 * k, 12.5 * k, 14.5 * k));
      face = union(face, rectFill(n, 15.5 * k, 11 * k, 19 * k, 14.5 * k));
      face = union(face, rectFill(n, 9 * k, 18.5 * k, 19 * k, 20.2 * k));
      face = union(face, rectFill(n, 13.2 * k, 2.2 * k, 14.8 * k, 6 * k));
      face = union(face, rectFill(n, 12 * k, 1 * k, 16 * k, 2.8 * k));
      return face;
    }
    case 'checkerboard': {
      const cell = Math.max(2, Math.round(4 * k));
      return raster(n, (x, y) => (Math.floor(x / cell) + Math.floor(y / cell)) % 2 === 0);
    }
    case 'rings':
      return raster(n, (x, y) => {
        const r = Math.hypot(x - n / 2, y - n / 2) / k;
        return (r > 2 && r < 4) || (r > 7 && r < 9.2) || (r > 12 && r < 14.2);
      });
    case 'custom':
    default:
      return union(rectFill(n, 12 * k, 5 * k, 16 * k, 23 * k), rectFill(n, 5 * k, 12 * k, 23 * k, 16 * k));
  }
}

// ---------------------------------------------------------------------------
// Convolution pipeline
// ---------------------------------------------------------------------------

/** Output side of a valid 3×3 convolution over a `size`×`size` grid. */
export function convOutputSize(size: number): number {
  return Math.max(0, Math.floor(size) - KERNEL_SIZE + 1);
}

/** Output side of 2×2 stride-2 max-pooling over a `size`×`size` map. */
export function poolOutputSize(size: number): number {
  return Math.floor(Math.max(0, size) / 2);
}

export interface WindowEvaluation {
  /** Input patch under the kernel, row-major 3×3. */
  patch: number[];
  /** Kernel weights used for `products` and `dot` (Gx for the magnitude kernel). */
  kernel: number[];
  /** Element-wise patch ⊙ kernel. */
  products: number[];
  /** Σ I·K: the raw dot product (Gx for the magnitude kernel). */
  dot: number;
  /** Gy dot product, only for the magnitude kernel. */
  dotY?: number;
  /** Final feature value written to the output map (equal to `dot` except for the magnitude kernel). */
  value: number;
}

function patchAt(input: ArrayLike<number>, size: number, row: number, col: number): number[] {
  const patch: number[] = [];
  for (let dy = 0; dy < KERNEL_SIZE; dy++) {
    for (let dx = 0; dx < KERNEL_SIZE; dx++) {
      patch.push(finiteOr(input[(row + dy) * size + (col + dx)] ?? 0, 0));
    }
  }
  return patch;
}

/**
 * Evaluates the kernel at one output position (row, col): the exact numbers behind a single feature-map pixel.
 * Positions outside the valid range are clamped.
 */
export function evaluateWindow(
  input: ArrayLike<number>,
  size: number,
  spec: KernelSpec,
  row: number,
  col: number,
): WindowEvaluation {
  const out = convOutputSize(size);
  const r = Math.min(Math.max(0, Math.floor(row)), Math.max(0, out - 1));
  const c = Math.min(Math.max(0, Math.floor(col)), Math.max(0, out - 1));
  const patch = patchAt(input, size, r, c);
  const kernel = spec.weights.map((w) => finiteOr(w, 0));
  const products = patch.map((p, i) => p * kernel[i]);
  const dot = products.reduce((a, b) => a + b, 0);
  if (spec.kind === 'magnitude' && spec.weightsY) {
    const dotY = patch.reduce((acc, p, i) => acc + p * finiteOr(spec.weightsY![i], 0), 0);
    return { patch, kernel, products, dot, dotY, value: Math.hypot(dot, dotY) };
  }
  return { patch, kernel, products, dot, value: dot };
}

/** Valid (no padding) convolution; output is convOutputSize(size)² values, row-major. */
export function convolve2d(input: ArrayLike<number>, size: number, spec: KernelSpec): Float32Array {
  const out = convOutputSize(size);
  const map = new Float32Array(out * out);
  for (let r = 0; r < out; r++) {
    for (let c = 0; c < out; c++) {
      map[r * out + c] = evaluateWindow(input, size, spec, r, c).value;
    }
  }
  return map;
}

export function applyRelu(map: ArrayLike<number>): Float32Array {
  const out = new Float32Array(map.length);
  for (let i = 0; i < map.length; i++) out[i] = map[i] > 0 ? map[i] : 0;
  return out;
}

/** 2×2 max-pool with stride 2 (a trailing odd row/column is dropped). */
export function maxPool2x2(map: ArrayLike<number>, size: number): Float32Array {
  const out = poolOutputSize(size);
  const pooled = new Float32Array(out * out);
  for (let r = 0; r < out; r++) {
    for (let c = 0; c < out; c++) {
      const a = map[2 * r * size + 2 * c];
      const b = map[2 * r * size + 2 * c + 1];
      const d = map[(2 * r + 1) * size + 2 * c];
      const e = map[(2 * r + 1) * size + 2 * c + 1];
      pooled[r * out + c] = Math.max(a, b, d, e);
    }
  }
  return pooled;
}

export interface ConvolutionResult {
  inputSize: number;
  convSize: number;
  poolSize: number;
  conv: Float32Array;
  relu: Float32Array;
  pooled: Float32Array;
  /** Largest |value| in the raw feature map (for symmetric colour scaling). */
  convPeak: number;
  /** Largest value after ReLU. */
  reluPeak: number;
}

/** Runs convolution → ReLU → 2×2 max-pool end to end. */
export function runConvolutionPipeline(
  input: ArrayLike<number>,
  size: number,
  spec: KernelSpec,
): ConvolutionResult {
  const conv = convolve2d(input, size, spec);
  const relu = applyRelu(conv);
  const convSize = convOutputSize(size);
  const pooled = maxPool2x2(relu, convSize);
  let convPeak = 0;
  let reluPeak = 0;
  for (let i = 0; i < conv.length; i++) {
    convPeak = Math.max(convPeak, Math.abs(conv[i]));
    reluPeak = Math.max(reluPeak, relu[i]);
  }
  return {
    inputSize: size,
    convSize,
    poolSize: poolOutputSize(convSize),
    conv,
    relu,
    pooled,
    convPeak,
    reluPeak,
  };
}
