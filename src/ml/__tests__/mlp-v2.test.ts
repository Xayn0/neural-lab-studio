import { describe, expect, it } from 'vitest';
import type { ActivationId, DataPoint, DatasetId, MlpConfig, OptimizerId } from '../../types/lab';
import { DEFAULT_MLP_CONFIG } from '../../types/lab';
import { generateDataset } from '../datasets';
import { BackpropMlp, classifyGradientFlow, layerGradientStats } from '../mlp';
import { BACKPROP_STORY_EPOCHS, BACKPROP_STORY_PRESETS } from '../stories';

const NEW_DATASETS: DatasetId[] = ['checkerboard', 'clusters', 'sine'];
const ALL_OPTIMIZERS: OptimizerId[] = ['sgd', 'momentum', 'nesterov', 'rmsprop', 'adam', 'adamw'];

function makeConfig(patch: Partial<MlpConfig> = {}): MlpConfig {
  return { ...DEFAULT_MLP_CONFIG, ...patch };
}

function finiteParams(net: BackpropMlp): boolean {
  const { weights, biases } = net.getParameters();
  return [...weights.flat(2), ...biases.flat()].every(Number.isFinite);
}

describe('new datasets', () => {
  it.each(NEW_DATASETS)('%s is balanced, normalized and deterministic', (id) => {
    const a = generateDataset(id, 200, 0.12, 99);
    const b = generateDataset(id, 200, 0.12, 99);
    const c = generateDataset(id, 200, 0.12, 100);
    expect(a).toHaveLength(200);
    expect(a).toEqual(b);
    expect(a).not.toEqual(c);
    expect(a.filter((p) => p.label === 1)).toHaveLength(100);
    for (const p of a) {
      expect(Math.abs(p.x)).toBeLessThanOrEqual(1);
      expect(Math.abs(p.y)).toBeLessThanOrEqual(1);
    }
  });

  it('checkerboard labels follow 3×3 cell parity when noise is 0', () => {
    const parity = (v: number) => Math.min(2, Math.floor(((v + 1) / 2) * 3));
    for (const p of generateDataset('checkerboard', 300, 0, 3)) {
      expect((parity(p.x) + parity(p.y)) % 2).toBe(p.label);
    }
  });

  it('sine labels follow the sign of y − 0.5·sin(1.5πx) when noise is 0', () => {
    for (const p of generateDataset('sine', 300, 0, 3)) {
      expect(p.y > 0.5 * Math.sin(1.5 * Math.PI * p.x)).toBe(p.label === 1);
    }
  });

  it('clusters form four tight blobs around the fixed centres', () => {
    const data = generateDataset('clusters', 200, 0, 8);
    const centers = [
      [-0.55, -0.5],
      [0.05, 0.62],
      [0.58, -0.18],
      [-0.5, 0.2],
    ];
    for (const p of data) {
      const nearest = Math.min(...centers.map(([cx, cy]) => Math.hypot(p.x - cx, p.y - cy)));
      expect(nearest).toBeLessThan(0.5);
    }
  });

  it('a [16, 16] network learns each new dataset well above chance', () => {
    for (const id of NEW_DATASETS) {
      const data = generateDataset(id, 200, 0.08, 20261212);
      const net = new BackpropMlp(makeConfig({ dataset: id, hiddenLayers: [16, 16], learningRate: 0.05 }));
      net.trainEpochs(data, 250);
      expect(net.computeLossAndGrads(data).accuracy).toBeGreaterThan(id === 'checkerboard' ? 0.7 : 0.9);
    }
  });
});

describe('leaky-relu activation', () => {
  it('matches finite-difference gradients (away from the kink)', () => {
    const data: DataPoint[] = generateDataset('moons', 30, 0.2, 77);
    const net = new BackpropMlp(makeConfig({ activation: 'leaky-relu', hiddenLayers: [5, 4], l2Reg: 0.01, seed: 31 }));
    const { weightGrads } = net.computeLossAndGrads(data);
    const params = net.getParameters();
    const h = 1e-6;
    for (const [l, j, i] of [
      [0, 0, 0],
      [0, 3, 1],
      [1, 2, 4],
      [2, 0, 1],
    ]) {
      const plus = structuredClone(params);
      const minus = structuredClone(params);
      plus.weights[l][j][i] += h;
      minus.weights[l][j][i] -= h;
      net.setParameters(plus);
      const lossPlus = net.computeLossAndGrads(data).loss;
      net.setParameters(minus);
      const lossMinus = net.computeLossAndGrads(data).loss;
      net.setParameters(params);
      expect(weightGrads[l][j][i]).toBeCloseTo((lossPlus - lossMinus) / (2 * h), 4);
    }
  });

  it('keeps a 10% negative slope, distinct from the 1% slope of relu', () => {
    const forwardAtNegative = (activation: ActivationId) => {
      const net = new BackpropMlp(makeConfig({ activation, hiddenLayers: [3], seed: 4 }));
      return net.forward(-0.9, -0.7).activations[1];
    };
    expect(forwardAtNegative('leaky-relu')).not.toEqual(forwardAtNegative('relu'));
  });

  it('trains the default spiral with finite parameters', () => {
    const net = new BackpropMlp(makeConfig({ activation: 'leaky-relu' }));
    const history = net.trainEpochs(generateDataset('spiral', 200, 0.12, 5), 120);
    expect(history.at(-1)!.loss).toBeLessThan(history[0].loss);
    expect(finiteParams(net)).toBe(true);
  });
});

describe('nesterov and adamw optimizers', () => {
  it.each(['nesterov', 'adamw'] as const)('%s reduces loss and stays finite', (optimizer) => {
    const data = generateDataset('moons', 120, 0.15, 12);
    const net = new BackpropMlp(makeConfig({ optimizer, hiddenLayers: [8, 8], learningRate: 0.04 }));
    const history = net.trainEpochs(data, 150);
    expect(history.at(-1)!.loss).toBeLessThan(history[0].loss * 0.7);
    expect(finiteParams(net)).toBe(true);
  });

  it('adamw decays weights but not biases, and diverges from plain adam', () => {
    const data = generateDataset('moons', 80, 0.1, 6);
    const adam = new BackpropMlp(makeConfig({ optimizer: 'adam', l2Reg: 0, seed: 9 }));
    const adamw = new BackpropMlp(makeConfig({ optimizer: 'adamw', l2Reg: 0, seed: 9 }));
    adam.trainEpochs(data, 60);
    adamw.trainEpochs(data, 60);
    expect(adamw.getParameters().weights).not.toEqual(adam.getParameters().weights);
    const norm = (net: BackpropMlp) => Math.sqrt(net.getParameters().weights.flat(2).reduce((s, w) => s + w * w, 0));
    expect(norm(adamw)).toBeLessThan(norm(adam));
  });

  it('every optimizer survives an absurd learning rate without NaN', () => {
    const data = generateDataset('xor', 60, 0.1, 2);
    for (const optimizer of ALL_OPTIMIZERS) {
      const net = new BackpropMlp(makeConfig({ optimizer, learningRate: 8, hiddenLayers: [8, 8] }));
      net.trainEpochs(data, 60);
      expect(finiteParams(net)).toBe(true);
    }
  });
});

describe('L2 regularisation slider', () => {
  it('setL2Reg changes only the penalty: weights, epoch and the config value update', () => {
    const data = generateDataset('moons', 80, 0.1, 6);
    const net = new BackpropMlp(makeConfig({ l2Reg: 0 }));
    net.trainEpochs(data, 10);
    const before = net.getParameters();
    const lossFree = net.computeLossAndGrads(data).loss;
    net.setL2Reg(0.05);
    expect(net.getParameters()).toEqual(before);
    expect(net.getEpoch()).toBe(10);
    expect(net.getConfig().l2Reg).toBe(0.05);
    expect(net.computeLossAndGrads(data).loss).toBeGreaterThan(lossFree);
    net.setL2Reg(Number.NaN);
    expect(net.getConfig().l2Reg).toBe(0.05);
    net.setL2Reg(5);
    expect(net.getConfig().l2Reg).toBe(1);
  });

  it('stronger L2 shrinks the learned weights', () => {
    const data = generateDataset('moons', 120, 0.3, 21);
    const norm = (l2Reg: number) => {
      const net = new BackpropMlp(makeConfig({ l2Reg, hiddenLayers: [12, 12], seed: 3 }));
      net.trainEpochs(data, 200);
      return Math.sqrt(net.getParameters().weights.flat(2).reduce((s, w) => s + w * w, 0));
    };
    expect(norm(0.05)).toBeLessThan(norm(0));
  });
});

describe('per-layer gradient flow', () => {
  it('reports one relative RMS per weight matrix, peaking at 1', () => {
    const data = generateDataset('spiral', 100, 0.1, 5);
    const net = new BackpropMlp(makeConfig({ hiddenLayers: [8, 8, 8] }));
    net.trainEpochs(data, 5);
    const stats = layerGradientStats(net.getSnapshot().weightGrads);
    expect(stats).toHaveLength(4);
    expect(Math.max(...stats.map((s) => s.relative))).toBeCloseTo(1, 12);
    for (const s of stats) {
      expect(s.rms).toBeGreaterThanOrEqual(0);
      expect(s.relative).toBeGreaterThanOrEqual(0);
      expect(s.relative).toBeLessThanOrEqual(1);
    }
  });

  it('classifies synthetic profiles', () => {
    const profile = (...rms: number[]) => layerGradientStats(rms.map((v) => [[v, v]]));
    expect(classifyGradientFlow(profile(1e-4, 1e-2, 1))).toBe('vanishing');
    expect(classifyGradientFlow(profile(0.4, 0.6, 1))).toBe('healthy');
    expect(classifyGradientFlow(profile(50, 8, 1))).toBe('exploding');
    expect(classifyGradientFlow(profile(0, 0, 0))).toBe('idle');
    expect(classifyGradientFlow(profile(1))).toBe('idle');
    expect(layerGradientStats([])).toEqual([]);
  });

  it('all-zero gradients give relative 0 instead of NaN', () => {
    for (const s of layerGradientStats([[[0, 0]], [[0]]])) expect(s.relative).toBe(0);
  });
});

describe('story presets', () => {
  const build = (id: string) => {
    const preset = BACKPROP_STORY_PRESETS.find((p) => p.id === id);
    if (!preset) throw new Error(`missing story ${id}`);
    const config = makeConfig({ ...preset.patch, hiddenLayers: [...preset.patch.hiddenLayers] });
    const data = generateDataset(config.dataset, 200, config.noise, config.seed);
    const net = new BackpropMlp(config);
    net.trainEpochs(data, BACKPROP_STORY_EPOCHS);
    return { net, data, config };
  };

  it('ships the four stories with the requested architectures', () => {
    expect(BACKPROP_STORY_PRESETS.map((p) => [p.id, p.patch.hiddenLayers])).toEqual([
      ['underfitting', [2]],
      ['clean-fit', [8, 8]],
      ['overfitting', [16, 16]],
      ['deep-tanh', [8, 8, 8]],
    ]);
  });

  it('Underfitting [2] cannot solve the spirals but Clean Fit [8, 8] nails them', () => {
    const under = build('underfitting');
    const clean = build('clean-fit');
    const underAcc = under.net.computeLossAndGrads(under.data).accuracy;
    const cleanAcc = clean.net.computeLossAndGrads(clean.data).accuracy;
    expect(underAcc).toBeLessThan(0.7);
    expect(cleanAcc).toBeGreaterThan(0.95);
  });

  it('Overfitting [16, 16] has no L2 and chases noisy points beyond what the noise allows', () => {
    const over = build('overfitting');
    expect(over.config.l2Reg).toBe(0);
    expect(over.config.noise).toBeGreaterThanOrEqual(0.5);
    const trainAcc = over.net.computeLossAndGrads(over.data).accuracy;
    const fresh = generateDataset(over.config.dataset, 400, over.config.noise, over.config.seed + 1);
    const freshAcc = over.net.computeLossAndGrads(fresh).accuracy;
    expect(trainAcc).toBeGreaterThan(0.9);
    // Generalisation gap: clearly worse on fresh samples from the same distribution.
    expect(trainAcc - freshAcc).toBeGreaterThan(0.1);
  });

  it('Deep Tanh [8, 8, 8] on SGD starves the input-side layer: the verdict is "vanishing"', () => {
    const { net, data } = build('deep-tanh');
    expect(net.computeLossAndGrads(data).loss).toBeLessThan(0.3);
    const stats = layerGradientStats(net.getSnapshot().weightGrads);
    expect(stats).toHaveLength(4);
    expect(stats[0].rms).toBeLessThan(stats[stats.length - 1].rms * 0.15);
    expect(classifyGradientFlow(stats)).toBe('vanishing');
    // The network still learns XOR; only the gradient reaching the first layer is tiny.
    expect(net.computeLossAndGrads(data).accuracy).toBeGreaterThan(0.9);
  });

  it('Clean Fit [8, 8] reports healthy gradient flow', () => {
    const { net } = build('clean-fit');
    expect(classifyGradientFlow(layerGradientStats(net.getSnapshot().weightGrads))).toBe('healthy');
  });
});
