import { describe, expect, it } from 'vitest';
import type { ActivationId, DataPoint, DatasetId, MlpConfig, OptimizerId } from '../../types/lab';
import { DEFAULT_MLP_CONFIG } from '../../types/lab';
import { generateDataset } from '../datasets';
import { BackpropMlp, GRID_EXTENT } from '../mlp';
import { createRng } from '../prng';
import prngSource from '../prng.ts?raw';
import datasetsSource from '../datasets.ts?raw';
import mlpSource from '../mlp.ts?raw';

const ACTIVATIONS: ActivationId[] = ['tanh', 'relu', 'swish', 'gelu'];
const OPTIMIZERS: OptimizerId[] = ['sgd', 'momentum', 'rmsprop', 'adam'];
const DATASETS: DatasetId[] = ['spiral', 'rings', 'xor', 'moons'];

function makeConfig(patch: Partial<MlpConfig> = {}): MlpConfig {
  return { ...DEFAULT_MLP_CONFIG, ...patch };
}

function allFinite(values: Iterable<number>): boolean {
  for (const v of values) if (!Number.isFinite(v)) return false;
  return true;
}

function flatParams(net: BackpropMlp): number[] {
  const { weights, biases } = net.getParameters();
  return [...weights.flat(2), ...biases.flat()];
}

/** Trains until full-dataset accuracy reaches `target`; returns the epoch it happened at, or -1. */
function epochsToReach(net: BackpropMlp, data: DataPoint[], target: number, maxEpochs: number): number {
  for (let epoch = 1; epoch <= maxEpochs; epoch++) {
    net.stepEpoch(data);
    if (net.computeLossAndGrads(data).accuracy >= target) return epoch;
  }
  return -1;
}

describe('createRng', () => {
  it('is deterministic per seed and differs across seeds', () => {
    const a = createRng(42);
    const b = createRng(42);
    const c = createRng(43);
    const seqA = Array.from({ length: 16 }, () => a.next());
    const seqB = Array.from({ length: 16 }, () => b.next());
    const seqC = Array.from({ length: 16 }, () => c.next());
    expect(seqA).toEqual(seqB);
    expect(seqA).not.toEqual(seqC);
    expect(createRng(7).fork('x').next()).toBe(createRng(7).fork('x').next());
    expect(createRng(7).fork('x').next()).not.toBe(createRng(7).fork('y').next());
  });

  it('respects range, inclusive int bounds and produces standard normals', () => {
    const rng = createRng(20261212);
    const ints = new Set<number>();
    let sum = 0;
    let sumSq = 0;
    const n = 20000;
    for (let i = 0; i < n; i++) {
      const u = rng.next();
      expect(u).toBeGreaterThanOrEqual(0);
      expect(u).toBeLessThan(1);
      const r = rng.range(-2, 3);
      expect(r).toBeGreaterThanOrEqual(-2);
      expect(r).toBeLessThan(3);
      const k = rng.int(1, 4);
      expect(Number.isInteger(k)).toBe(true);
      ints.add(k);
      const g = rng.gaussian();
      expect(Number.isFinite(g)).toBe(true);
      sum += g;
      sumSq += g * g;
    }
    expect([...ints].sort()).toEqual([1, 2, 3, 4]);
    const mean = sum / n;
    expect(Math.abs(mean)).toBeLessThan(0.03);
    expect(Math.abs(sumSq / n - mean * mean - 1)).toBeLessThan(0.05);
  });

  it('never relies on Math.random in the ML engine sources', () => {
    for (const source of [prngSource, datasetsSource, mlpSource]) {
      expect(source).not.toMatch(/Math\.random/);
    }
  });
});

describe('generateDataset', () => {
  it.each(DATASETS)('%s is balanced, normalized and deterministic', (id) => {
    const data = generateDataset(id, 200, 0.12, 99);
    expect(data).toHaveLength(200);
    expect(data.filter((p) => p.label === 1)).toHaveLength(100);
    for (const p of data) {
      expect(Math.abs(p.x)).toBeLessThanOrEqual(1);
      expect(Math.abs(p.y)).toBeLessThanOrEqual(1);
      expect([0, 1]).toContain(p.label);
    }
    expect(generateDataset(id, 200, 0.12, 99)).toEqual(data);
    expect(generateDataset(id, 200, 0.12, 100)).not.toEqual(data);
  });

  it('honors the geometric contracts of rings and xor', () => {
    for (const p of generateDataset('rings', 300, 0.3, 5)) {
      const r = Math.hypot(p.x, p.y);
      if (p.label === 1) expect(r).toBeLessThanOrEqual(0.42 + 1e-12);
      else {
        expect(r).toBeGreaterThanOrEqual(0.68 - 1e-12);
        expect(r).toBeLessThanOrEqual(0.96 + 1e-12);
      }
    }
    for (const p of generateDataset('xor', 300, 0.3, 5)) {
      expect(p.label).toBe(Math.sign(p.x) === Math.sign(p.y) ? 1 : 0);
    }
  });

  it('returns the 8-point custom starter set, and [] for count 0', () => {
    const custom = generateDataset('custom');
    expect(custom).toHaveLength(8);
    expect(custom.filter((p) => p.label === 1)).toHaveLength(4);
    expect(generateDataset('custom', 0)).toEqual([]);
    expect(generateDataset('spiral', 0)).toEqual([]);
  });
});

describe('BackpropMlp gradients', () => {
  const EPS = 1e-5;
  const data = generateDataset('moons', 40, 0.25, 314);
  const cases: Array<{ activation: ActivationId; hiddenLayers: number[] }> = [
    ...ACTIVATIONS.map((activation) => ({ activation, hiddenLayers: [5, 4] })),
    { activation: 'gelu', hiddenLayers: [3, 4, 3] },
    { activation: 'swish', hiddenLayers: [6] },
  ];

  it.each(cases)(
    'analytical == finite-difference gradients ($activation, $hiddenLayers)',
    ({ activation, hiddenLayers }) => {
      const net = new BackpropMlp(makeConfig({ activation, hiddenLayers, l2Reg: 0.01, seed: 1234 }));

      if (activation === 'relu') {
        // The kink at 0 is non-differentiable: require every pre-activation to sit well away from it.
        // Leaky ReLU keeps |a| >= 0.01|z|, so |a| > 1e-5 implies |z| > 1e-3 >> EPS.
        for (const p of data) {
          const { activations } = net.forward(p.x, p.y);
          for (const layer of activations.slice(1, -1)) {
            for (const a of layer) expect(Math.abs(a)).toBeGreaterThan(1e-5);
          }
        }
      }

      const { weightGrads, biasGrads } = net.computeLossAndGrads(data);
      const base = net.getParameters();
      const lossAt = (mutate: (p: ReturnType<BackpropMlp['getParameters']>) => void) => {
        const params = net.getParameters();
        mutate(params);
        net.setParameters(params);
        const loss = net.computeLossAndGrads(data).loss;
        net.setParameters(base);
        return loss;
      };

      let maxError = 0;
      let checked = 0;
      base.weights.forEach((layer, l) =>
        layer.forEach((row, j) =>
          row.forEach((_, i) => {
            const plus = lossAt((p) => (p.weights[l][j][i] += EPS));
            const minus = lossAt((p) => (p.weights[l][j][i] -= EPS));
            const numeric = (plus - minus) / (2 * EPS);
            maxError = Math.max(maxError, Math.abs(weightGrads[l][j][i] - numeric));
            checked++;
          }),
        ),
      );
      base.biases.forEach((row, l) =>
        row.forEach((_, j) => {
          const plus = lossAt((p) => (p.biases[l][j] += EPS));
          const minus = lossAt((p) => (p.biases[l][j] -= EPS));
          const numeric = (plus - minus) / (2 * EPS);
          maxError = Math.max(maxError, Math.abs(biasGrads[l][j] - numeric));
          checked++;
        }),
      );

      const sizes = [2, ...hiddenLayers, 1];
      let expectedParams = 0;
      for (let l = 0; l < sizes.length - 1; l++) expectedParams += sizes[l] * sizes[l + 1] + sizes[l + 1];
      expect(checked).toBe(expectedParams);
      expect(maxError).toBeLessThan(1e-4);
    },
  );

  it('reports gradNorm as the L2 norm of all unclipped gradients', () => {
    const net = new BackpropMlp(makeConfig({ l2Reg: 0.001 }));
    const result = net.computeLossAndGrads(data);
    const all = [...result.weightGrads.flat(2), ...result.biasGrads.flat()];
    expect(result.gradNorm).toBeCloseTo(Math.hypot(...all), 12);
    expect(result.loss).toBeGreaterThan(0);
  });
});

describe('BackpropMlp convergence (Adam, lr 0.04, full batch)', () => {
  const benchmarks: Array<{
    dataset: DatasetId;
    hiddenLayers: number[];
    target: number;
    maxEpochs: number;
  }> = [
    { dataset: 'xor', hiddenLayers: [8, 8], target: 0.94, maxEpochs: 150 },
    { dataset: 'rings', hiddenLayers: [8, 8], target: 0.92, maxEpochs: 200 },
    { dataset: 'moons', hiddenLayers: [8, 8], target: 0.92, maxEpochs: 150 },
    { dataset: 'spiral', hiddenLayers: [8, 8], target: 0.85, maxEpochs: 280 },
  ];

  it.each(benchmarks)(
    '$dataset reaches >= $target accuracy within $maxEpochs epochs',
    ({ dataset, hiddenLayers, target, maxEpochs }) => {
      const data = generateDataset(dataset, 200, 0.12, DEFAULT_MLP_CONFIG.seed);
      const net = new BackpropMlp(
        makeConfig({ dataset, hiddenLayers, activation: 'tanh', optimizer: 'adam', learningRate: 0.04 }),
      );
      const initialLoss = net.computeLossAndGrads(data).loss;
      const reachedAt = epochsToReach(net, data, target, maxEpochs);
      expect(reachedAt).toBeGreaterThan(0);
      expect(reachedAt).toBeLessThanOrEqual(maxEpochs);
      expect(net.computeLossAndGrads(data).loss).toBeLessThan(initialLoss);
    },
  );
});

describe('BackpropMlp stability', () => {
  it('handles an empty dataset without stepping or producing NaN', () => {
    const net = new BackpropMlp(makeConfig());
    const before = flatParams(net);
    expect(net.computeLossAndGrads([])).toMatchObject({ loss: 0, accuracy: 0, gradNorm: 0 });
    const point = net.stepEpoch([]);
    expect(point).toEqual({ epoch: 0, loss: 0, accuracy: 0, gradNorm: 0 });
    expect(net.trainEpochs([], 5)).toHaveLength(5);
    expect(flatParams(net)).toEqual(before);
    expect(net.getSnapshot().epoch).toBe(0);
  });

  it.each(OPTIMIZERS)('%s stays finite under an extreme learning rate (5.0)', (optimizer) => {
    for (const activation of ACTIVATIONS) {
      const data = generateDataset('spiral', 120, 0.5, 8);
      const net = new BackpropMlp(
        makeConfig({ optimizer, activation, learningRate: 5, hiddenLayers: [16, 16, 16] }),
      );
      const history = net.trainEpochs(data, 60);
      expect(history).toHaveLength(60);
      expect(history[59].epoch).toBe(60);
      for (const h of history) {
        expect(allFinite([h.loss, h.accuracy, h.gradNorm])).toBe(true);
      }
      expect(allFinite(flatParams(net))).toBe(true);
      const snapshot = net.getSnapshot();
      expect(allFinite(snapshot.weightGrads.flat(2))).toBe(true);
      expect(allFinite(net.evaluateGrid(12))).toBe(true);
    }
  });

  it.each(OPTIMIZERS)('%s trains moons at a sane learning rate', (optimizer) => {
    const data = generateDataset('moons', 200, 0.12, 3);
    const net = new BackpropMlp(makeConfig({ optimizer, learningRate: optimizer === 'sgd' ? 0.5 : 0.04 }));
    const first = net.stepEpoch(data);
    net.trainEpochs(data, 150);
    const final = net.computeLossAndGrads(data);
    expect(final.loss).toBeLessThan(first.loss);
    expect(final.accuracy).toBeGreaterThanOrEqual(0.85);
  });

  it('clamps architecture and sanitizes config', () => {
    const net = new BackpropMlp(makeConfig({ hiddenLayers: [1, 40, 8, 8, 8] }));
    expect(net.getConfig().hiddenLayers).toEqual([2, 16, 8]);
    expect(net.getSnapshot().layerSizes).toEqual([2, 2, 16, 8, 1]);
    net.reset({ hiddenLayers: [] });
    expect(net.getConfig().hiddenLayers.length).toBeGreaterThanOrEqual(1);
    net.reset({ learningRate: Number.NaN, hiddenLayers: [3] });
    expect(Number.isFinite(net.getConfig().learningRate)).toBe(true);
    expect(net.getSnapshot().layerSizes).toEqual([2, 3, 1]);
  });

  it('reset restores the seeded initial weights and clears the epoch counter', () => {
    const net = new BackpropMlp(makeConfig());
    const initial = flatParams(net);
    net.trainEpochs(generateDataset('xor'), 10);
    expect(flatParams(net)).not.toEqual(initial);
    net.reset();
    expect(flatParams(net)).toEqual(initial);
    expect(net.getSnapshot().epoch).toBe(0);
  });
});

describe('BackpropMlp rendering grids & snapshots', () => {
  it.each([1, 7, 48])('evaluateGrid(%i) returns res² probabilities in screen order', (res) => {
    const net = new BackpropMlp(makeConfig({ dataset: 'xor' }));
    net.trainEpochs(generateDataset('xor'), 20);
    const grid = net.evaluateGrid(res);
    expect(grid).toBeInstanceOf(Float32Array);
    expect(grid).toHaveLength(res * res);
    for (const p of grid) {
      expect(Number.isFinite(p)).toBe(true);
      expect(p).toBeGreaterThanOrEqual(0);
      expect(p).toBeLessThanOrEqual(1);
    }
    if (res > 1) {
      // Top-left = (-E, +E), bottom-right = (+E, -E).
      expect(grid[0]).toBeCloseTo(net.forward(-GRID_EXTENT, GRID_EXTENT).prob, 5);
      expect(grid[res - 1]).toBeCloseTo(net.forward(GRID_EXTENT, GRID_EXTENT).prob, 5);
      expect(grid[res * res - 1]).toBeCloseTo(net.forward(GRID_EXTENT, -GRID_EXTENT).prob, 5);
    }
  });

  it.each(ACTIVATIONS)('evaluateNeuronGrid covers every %s neuron within [-1, 1]', (activation) => {
    const net = new BackpropMlp(makeConfig({ activation, hiddenLayers: [6, 4, 3] }));
    net.trainEpochs(generateDataset('rings'), 15);
    const sizes = net.getSnapshot().layerSizes;
    const res = 16;
    for (let l = 1; l < sizes.length; l++) {
      for (let n = 0; n < sizes[l]; n++) {
        const grid = net.evaluateNeuronGrid(l, n, res);
        expect(grid).toHaveLength(res * res);
        for (const v of grid) {
          expect(Number.isFinite(v)).toBe(true);
          expect(v).toBeGreaterThanOrEqual(-1);
          expect(v).toBeLessThanOrEqual(1);
        }
      }
    }
    for (const [l, n] of [
      [0, 0],
      [1, 99],
      [99, 0],
      [-1, 0],
    ]) {
      expect(Array.from(net.evaluateNeuronGrid(l, n, 4))).toEqual(new Array(16).fill(0));
    }
  });

  it('tanh neuron grid matches raw forward activations', () => {
    const net = new BackpropMlp(makeConfig({ activation: 'tanh', hiddenLayers: [5] }));
    const res = 9;
    const grid = net.evaluateNeuronGrid(1, 2, res);
    const { activations } = net.forward(-GRID_EXTENT, GRID_EXTENT);
    expect(grid[0]).toBeCloseTo(activations[1][2], 5);
  });

  it('forward exposes per-layer activations and snapshots are deep copies', () => {
    const net = new BackpropMlp(makeConfig({ hiddenLayers: [4, 3] }));
    const { prob, activations } = net.forward(0.3, -0.2);
    expect(activations.map((a) => a.length)).toEqual([2, 4, 3, 1]);
    expect(activations[0]).toEqual([0.3, -0.2]);
    expect(activations[3][0]).toBe(prob);
    const data = generateDataset('moons', 50);
    const point = net.stepEpoch(data);
    const snap = net.getSnapshot();
    expect(snap.epoch).toBe(1);
    expect(snap.loss).toBe(point.loss);
    expect(snap.weights.map((l) => [l.length, l[0].length])).toEqual([
      [4, 2],
      [3, 4],
      [1, 3],
    ]);
    expect(snap.weightGrads.map((l) => [l.length, l[0].length])).toEqual([
      [4, 2],
      [3, 4],
      [1, 3],
    ]);
    snap.weights[0][0][0] = 1e9;
    expect(net.getSnapshot().weights[0][0][0]).not.toBe(1e9);
  });
});

describe('BackpropMlp determinism', () => {
  it('identical seeds produce identical training trajectories and snapshots', () => {
    const data = generateDataset('spiral', 200, 0.12, 77);
    const config = makeConfig({ seed: 77, activation: 'swish', optimizer: 'rmsprop' });
    const a = new BackpropMlp(config);
    const b = new BackpropMlp(config);
    expect(a.trainEpochs(data, 40)).toEqual(b.trainEpochs(data, 40));
    expect(a.getSnapshot()).toEqual(b.getSnapshot());
    expect(Array.from(a.evaluateGrid(10))).toEqual(Array.from(b.evaluateGrid(10)));

    const c = new BackpropMlp({ ...config, seed: 78 });
    expect(flatParams(c)).not.toEqual(flatParams(new BackpropMlp(config)));
  });
});

describe('BackpropMlp.setLearningRate', () => {
  it('changes only the learning rate and keeps epoch, weights and optimizer continuity', () => {
    const data = generateDataset('spiral', 200, 0.12, 5);
    const config = makeConfig({ seed: 5, optimizer: 'adam' });
    const live = new BackpropMlp(config);
    const control = new BackpropMlp(config);
    live.trainEpochs(data, 10);
    control.trainEpochs(data, 10);

    const before = flatParams(live);
    live.setLearningRate(0.08);

    expect(live.getEpoch()).toBe(10);
    expect(live.getConfig().learningRate).toBe(0.08);
    expect(flatParams(live)).toEqual(before);

    // Optimizer buffers survive: one more step equals the control with the same lr applied only to that step.
    control.setLearningRate(0.08);
    live.stepEpoch(data);
    control.stepEpoch(data);
    expect(flatParams(live)).toEqual(flatParams(control));
    expect(live.getEpoch()).toBe(11);

    // Unlike reset(), the Adam moments are not zeroed: a reset-based rate change diverges from this path.
    const resetPath = new BackpropMlp(config);
    resetPath.trainEpochs(data, 10);
    const params = resetPath.getParameters();
    resetPath.reset({ learningRate: 0.08 });
    resetPath.setParameters(params);
    resetPath.stepEpoch(data);
    expect(resetPath.getEpoch()).toBe(1);
    expect(flatParams(resetPath)).not.toEqual(flatParams(live));
  });

  it('sanitizes non-finite and out-of-range values', () => {
    const net = new BackpropMlp(makeConfig());
    net.setLearningRate(Number.NaN);
    expect(net.getConfig().learningRate).toBe(DEFAULT_MLP_CONFIG.learningRate);
    net.setLearningRate(1000);
    expect(net.getConfig().learningRate).toBe(10);
    net.setLearningRate(-1);
    expect(net.getConfig().learningRate).toBe(1e-6);
  });
});
