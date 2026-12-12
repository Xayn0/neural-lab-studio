import { describe, expect, it } from 'vitest';
import {
  GRID_SIZE,
  KERNEL_META,
  KERNEL_ORDER,
  PATTERN_META,
  applyRelu,
  convOutputSize,
  convolve2d,
  evaluateWindow,
  generatePattern,
  maxPool2x2,
  poolOutputSize,
  resolveKernel,
  runConvolutionPipeline,
  type PatternId,
} from '../convolution';
import convolutionSource from '../convolution.ts?raw';

function sum(values: ArrayLike<number>): number {
  let total = 0;
  for (let i = 0; i < values.length; i++) total += values[i];
  return total;
}

function verticalEdge(size: number): Float32Array {
  const grid = new Float32Array(size * size);
  for (let y = 0; y < size; y++) for (let x = size / 2; x < size; x++) grid[y * size + x] = 1;
  return grid;
}

describe('convolution kernels', () => {
  it('ships 10 kernels, each with nine finite weights', () => {
    expect(KERNEL_ORDER).toHaveLength(10);
    for (const id of KERNEL_ORDER) {
      const spec = KERNEL_META[id];
      expect(spec.weights).toHaveLength(9);
      for (const w of spec.weights) expect(Number.isFinite(w)).toBe(true);
    }
  });

  it('has the textbook weight sums: blurs 1, derivative filters 0, sharpen 1', () => {
    expect(sum(KERNEL_META['box-blur'].weights)).toBeCloseTo(1, 12);
    expect(sum(KERNEL_META['gaussian-blur'].weights)).toBeCloseTo(1, 12);
    expect(sum(KERNEL_META['sharpen'].weights)).toBeCloseTo(1, 12);
    expect(sum(KERNEL_META['sobel-x'].weights)).toBeCloseTo(0, 12);
    expect(sum(KERNEL_META['sobel-y'].weights)).toBeCloseTo(0, 12);
    expect(sum(KERNEL_META['laplacian'].weights)).toBeCloseTo(0, 12);
    expect(sum(KERNEL_META['diagonal-gabor'].weights)).toBeCloseTo(0, 1);
  });

  it('resolves the custom kernel from user weights and sanitises non-finite entries', () => {
    const custom = resolveKernel('custom', [1, 2, 3, Number.NaN, 5, 6, 7, 8, Infinity]);
    expect(custom.weights).toEqual([1, 2, 3, 0, 5, 6, 7, 8, 0]);
    const builtIn = resolveKernel('sobel-x', [9, 9, 9, 9, 9, 9, 9, 9, 9]);
    expect(builtIn.weights).toEqual(KERNEL_META['sobel-x'].weights);
  });
});

describe('patterns', () => {
  const ids = PATTERN_META.map((p) => p.id);

  it('offers the six built-in patterns', () => {
    expect(ids).toEqual(['digit-8', 'digit-3', 'robot-face', 'checkerboard', 'rings', 'custom']);
  });

  it.each(ids)('%s is deterministic, binary, non-empty and not fully filled', (id: PatternId) => {
    for (const size of [GRID_SIZE, 24]) {
      const a = generatePattern(id, size);
      const b = generatePattern(id, size);
      expect(a).toHaveLength(size * size);
      expect(Array.from(a)).toEqual(Array.from(b));
      const ink = sum(a);
      expect(ink).toBeGreaterThan(size * 2);
      expect(ink).toBeLessThan(size * size * 0.8);
      for (const v of a) expect(v === 0 || v === 1).toBe(true);
    }
  });

  it('draws distinct digits', () => {
    expect(Array.from(generatePattern('digit-8'))).not.toEqual(Array.from(generatePattern('digit-3')));
  });

  it('keeps the 8 vertically symmetric-ish: both loops contain ink in the top and bottom halves', () => {
    const grid = generatePattern('digit-8');
    const top = sum(grid.slice(0, GRID_SIZE * 14));
    const bottom = sum(grid.slice(GRID_SIZE * 14));
    expect(top).toBeGreaterThan(30);
    expect(bottom).toBeGreaterThan(30);
  });
});

describe('convolve2d, ReLU and max-pool', () => {
  it('uses valid padding: 28 → 26 → 13 and 24 → 22 → 11', () => {
    expect(convOutputSize(28)).toBe(26);
    expect(poolOutputSize(26)).toBe(13);
    expect(convOutputSize(24)).toBe(22);
    expect(poolOutputSize(22)).toBe(11);
    const result = runConvolutionPipeline(generatePattern('digit-8'), 28, resolveKernel('sobel-x'));
    expect(result.conv).toHaveLength(26 * 26);
    expect(result.relu).toHaveLength(26 * 26);
    expect(result.pooled).toHaveLength(13 * 13);
    expect(result.poolSize).toBe(13);
  });

  it('identity kernel returns the shifted-by-one interior of the input', () => {
    const input = generatePattern('robot-face');
    const identity = resolveKernel('custom', [0, 0, 0, 0, 1, 0, 0, 0, 0]);
    const out = convolve2d(input, 28, identity);
    for (let r = 0; r < 26; r++) {
      for (let c = 0; c < 26; c++) expect(out[r * 26 + c]).toBe(input[(r + 1) * 28 + (c + 1)]);
    }
  });

  it('Sobel X responds on a vertical edge only and is blind to flat regions', () => {
    const size = 12;
    const out = convolve2d(verticalEdge(size), size, resolveKernel('sobel-x'));
    const side = convOutputSize(size);
    for (let r = 0; r < side; r++) {
      for (let c = 0; c < side; c++) {
        const value = out[r * side + c];
        // The edge sits between columns 5 and 6, which windows starting at columns 4 and 5 straddle.
        if (c === 4 || c === 5) expect(value).toBe(4);
        else expect(value).toBe(0);
      }
    }
  });

  it('Sobel Y ignores a purely vertical edge, and the magnitude kernel equals hypot(Gx, Gy)', () => {
    const size = 12;
    const edge = verticalEdge(size);
    const gy = convolve2d(edge, size, resolveKernel('sobel-y'));
    expect(Math.max(...Array.from(gy).map(Math.abs))).toBe(0);

    const input = generatePattern('digit-8');
    const gx = convolve2d(input, 28, resolveKernel('sobel-x'));
    const gyFull = convolve2d(input, 28, resolveKernel('sobel-y'));
    const mag = convolve2d(input, 28, resolveKernel('edge-magnitude'));
    for (let i = 0; i < mag.length; i++) {
      expect(mag[i]).toBeCloseTo(Math.hypot(gx[i], gyFull[i]), 4);
      expect(mag[i]).toBeGreaterThanOrEqual(0);
    }
  });

  it('box blur of a constant field is that constant; Laplacian of it is 0', () => {
    const flat = new Float32Array(10 * 10).fill(0.6);
    for (const v of convolve2d(flat, 10, resolveKernel('box-blur'))) expect(v).toBeCloseTo(0.6, 6);
    for (const v of convolve2d(flat, 10, resolveKernel('laplacian'))) expect(v).toBeCloseTo(0, 6);
  });

  it('evaluateWindow reproduces the feature-map pixel and exposes Σ I·K', () => {
    const input = generatePattern('checkerboard');
    const spec = resolveKernel('emboss');
    const map = convolve2d(input, 28, spec);
    for (const [r, c] of [
      [0, 0],
      [5, 7],
      [25, 25],
    ]) {
      const win = evaluateWindow(input, 28, spec, r, c);
      expect(win.value).toBeCloseTo(map[r * 26 + c], 6);
      expect(win.dot).toBeCloseTo(sum(win.products), 9);
      expect(win.patch).toHaveLength(9);
      expect(win.kernel).toEqual(spec.weights);
    }
    const mag = evaluateWindow(input, 28, resolveKernel('edge-magnitude'), 9, 9);
    expect(mag.dotY).toBeDefined();
    expect(mag.value).toBeCloseTo(Math.hypot(mag.dot, mag.dotY ?? 0), 9);
    // Out-of-range windows clamp instead of reading outside the grid.
    expect(evaluateWindow(input, 28, spec, 99, -4).patch).toHaveLength(9);
  });

  it('ReLU zeroes negatives and max-pool picks each 2×2 block maximum', () => {
    expect(Array.from(applyRelu([-2, -0.5, 0, 0.25, 3]))).toEqual([0, 0, 0, 0.25, 3]);
    const map = [1, 2, 5, 0, 3, 4, 1, 9, 0, 0, 2, 2, 7, 1, 2, 3];
    expect(Array.from(maxPool2x2(map, 4))).toEqual([4, 9, 7, 3]);
  });

  it('pipeline outputs are non-negative after ReLU and the pooled map never exceeds the ReLU peak', () => {
    for (const id of KERNEL_ORDER) {
      const result = runConvolutionPipeline(generatePattern('robot-face'), 28, resolveKernel(id));
      for (const v of result.relu) expect(v).toBeGreaterThanOrEqual(0);
      for (const v of result.pooled) expect(v).toBeLessThanOrEqual(result.reluPeak + 1e-9);
      for (const v of result.conv) expect(Number.isFinite(v)).toBe(true);
    }
  });

  it('is deterministic and never uses Math.random', () => {
    const a = runConvolutionPipeline(generatePattern('rings'), 28, resolveKernel('diagonal-gabor'));
    const b = runConvolutionPipeline(generatePattern('rings'), 28, resolveKernel('diagonal-gabor'));
    expect(Array.from(a.conv)).toEqual(Array.from(b.conv));
    expect(convolutionSource).not.toMatch(/Math\.random/);
  });
});
