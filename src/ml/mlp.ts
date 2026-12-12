import type {
  ActivationId,
  DataPoint,
  MlpConfig,
  NetworkSnapshot,
  OptimizerId,
  TrainingPoint,
} from '../types/lab';
import { DEFAULT_MLP_CONFIG } from '../types/lab';
import { createRng } from './prng';

/** Half-width of the square region sampled by evaluateGrid / evaluateNeuronGrid. */
export const GRID_EXTENT = 1.15;

const ACTIVATIONS: readonly ActivationId[] = ['tanh', 'relu', 'leaky-relu', 'swish', 'gelu'];
const OPTIMIZERS: readonly OptimizerId[] = [
  'sgd',
  'momentum',
  'nesterov',
  'rmsprop',
  'adam',
  'adamw',
];

const MOMENTUM_BETA = 0.9;
const RMSPROP_BETA = 0.99;
const ADAM_BETA1 = 0.9;
const ADAM_BETA2 = 0.999;
const OPT_EPSILON = 1e-8;
const PROB_EPSILON = 1e-7;
const RELU_LEAK = 0.01;
/** Leaky ReLU keeps a visibly larger negative slope so dead-unit recovery is observable. */
const LEAKY_RELU_SLOPE = 0.1;
/** Decoupled weight decay (AdamW); applied to weight matrices only, never to biases. */
const ADAMW_WEIGHT_DECAY = 0.01;
/** Per-weight gradients pass through unchanged up to the knee, then saturate smoothly at the limit. */
const GRAD_CLIP_KNEE = 4;
const GRAD_CLIP_LIMIT = 5;
/** Hard safety rail so even absurd learning rates can never overflow activations. */
const PARAM_LIMIT = 100;
const MAX_GRID_RESOLUTION = 512;
/** Multiplier on the He-style std of the input layer (tuned for 1.75-turn spirals in [-1, 1]²). */
const INPUT_INIT_SCALE = 2;

const GELU_C = Math.sqrt(2 / Math.PI);
const GELU_K = 0.044715;

/** Trainable parameters. weights[l][j][i] connects neuron i of layer l to neuron j of layer l + 1. */
export interface MlpParameters {
  weights: number[][][];
  biases: number[][];
}

export interface LossAndGrads {
  loss: number;
  accuracy: number;
  gradNorm: number;
  weightGrads: number[][][];
  biasGrads: number[][];
}

function clamp(value: number, min: number, max: number): number {
  return value < min ? min : value > max ? max : value;
}

function sigmoid(z: number): number {
  if (z >= 0) return 1 / (1 + Math.exp(-z));
  const e = Math.exp(z);
  return e / (1 + e);
}

function activate(id: ActivationId, z: number): number {
  switch (id) {
    case 'tanh':
      return Math.tanh(z);
    case 'relu':
      return z > 0 ? z : RELU_LEAK * z;
    case 'leaky-relu':
      return z > 0 ? z : LEAKY_RELU_SLOPE * z;
    case 'swish':
      return z * sigmoid(z);
    case 'gelu':
      return 0.5 * z * (1 + Math.tanh(GELU_C * (z + GELU_K * z * z * z)));
  }
}

/** Exact derivative of `activate` with respect to the pre-activation z. */
function activateDerivative(id: ActivationId, z: number): number {
  switch (id) {
    case 'tanh': {
      const t = Math.tanh(z);
      return 1 - t * t;
    }
    case 'relu':
      return z > 0 ? 1 : RELU_LEAK;
    case 'leaky-relu':
      return z > 0 ? 1 : LEAKY_RELU_SLOPE;
    case 'swish': {
      const s = sigmoid(z);
      return s + z * s * (1 - s);
    }
    case 'gelu': {
      const t = Math.tanh(GELU_C * (z + GELU_K * z * z * z));
      return 0.5 * (1 + t) + 0.5 * z * (1 - t * t) * GELU_C * (1 + 3 * GELU_K * z * z);
    }
  }
}

/** Identity below the knee, then a tanh shoulder that approaches ±GRAD_CLIP_LIMIT (C¹ continuous). */
function softClip(g: number): number {
  if (!Number.isFinite(g)) return 0;
  const mag = Math.abs(g);
  if (mag <= GRAD_CLIP_KNEE) return g;
  const span = GRAD_CLIP_LIMIT - GRAD_CLIP_KNEE;
  return Math.sign(g) * (GRAD_CLIP_KNEE + span * Math.tanh((mag - GRAD_CLIP_KNEE) / span));
}

function finiteOr(value: unknown, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

function sanitizeConfig(config: MlpConfig): MlpConfig {
  const rawLayers = Array.isArray(config.hiddenLayers) ? config.hiddenLayers : [];
  const hiddenLayers = rawLayers
    .slice(0, 3)
    .map((width) => clamp(Math.round(finiteOr(width, 8)), 2, 16));
  if (hiddenLayers.length === 0) hiddenLayers.push(8);
  return {
    dataset: config.dataset ?? DEFAULT_MLP_CONFIG.dataset,
    hiddenLayers,
    activation: ACTIVATIONS.includes(config.activation) ? config.activation : 'tanh',
    optimizer: OPTIMIZERS.includes(config.optimizer) ? config.optimizer : 'adam',
    learningRate: clamp(finiteOr(config.learningRate, DEFAULT_MLP_CONFIG.learningRate), 1e-6, 10),
    l2Reg: clamp(finiteOr(config.l2Reg, 0), 0, 1),
    noise: clamp(finiteOr(config.noise, DEFAULT_MLP_CONFIG.noise), 0, 1),
    seed: finiteOr(config.seed, DEFAULT_MLP_CONFIG.seed),
  };
}

function zerosLike2(rows: number[][]): number[][] {
  return rows.map((row) => row.map(() => 0));
}

function zerosLike3(layers: number[][][]): number[][][] {
  return layers.map(zerosLike2);
}

function copy2(rows: number[][]): number[][] {
  return rows.map((row) => row.slice());
}

function copy3(layers: number[][][]): number[][][] {
  return layers.map(copy2);
}

/**
 * Fully-connected binary classifier [2, ...hidden, 1] trained with genuine reverse-mode
 * backpropagation, sigmoid + binary cross-entropy output, L2 weight decay and four optimizers.
 */
export class BackpropMlp {
  private config: MlpConfig;
  private layerSizes: number[] = [];
  private weights: number[][][] = [];
  private biases: number[][] = [];
  /** Optimizer slots, flat in parameter order (all weights layer by layer, then all biases). */
  private slotM = new Float64Array(0);
  private slotV = new Float64Array(0);
  private optimizerStep = 0;
  private epoch = 0;
  private lastActivations: number[][] = [];
  private lastWeightGrads: number[][][] = [];
  private lastLoss = 0;
  private lastAccuracy = 0;
  private lastGradNorm = 0;

  constructor(config: MlpConfig) {
    this.config = sanitizeConfig(config);
    this.initialize();
  }

  getConfig(): MlpConfig {
    return { ...this.config, hiddenLayers: this.config.hiddenLayers.slice() };
  }

  /** Re-initializes weights from the (optionally patched) config's seed and clears optimizer state. */
  reset(patch?: Partial<MlpConfig>): void {
    this.config = sanitizeConfig({ ...this.config, ...(patch ?? {}) });
    this.initialize();
  }

  /** Changes only the learning rate; weights, epoch and optimizer buffers are left untouched. */
  setLearningRate(lr: number): void {
    this.config.learningRate = clamp(
      finiteOr(lr, this.config.learningRate),
      1e-6,
      10,
    );
  }

  /** Changes only the L2 weight-decay strength; weights, epoch and optimizer buffers are untouched. */
  setL2Reg(lambda: number): void {
    this.config.l2Reg = clamp(finiteOr(lambda, this.config.l2Reg), 0, 1);
  }

  getEpoch(): number {
    return this.epoch;
  }

  getParameters(): MlpParameters {
    return { weights: copy3(this.weights), biases: copy2(this.biases) };
  }

  /** Overwrites parameters (shape must match the current architecture; non-finite values become 0). */
  setParameters(params: MlpParameters): void {
    this.weights.forEach((layer, l) =>
      layer.forEach((row, j) =>
        row.forEach((_, i) => {
          row[i] = finiteOr(params.weights[l]?.[j]?.[i], 0);
        }),
      ),
    );
    this.biases.forEach((row, l) =>
      row.forEach((_, j) => {
        row[j] = finiteOr(params.biases[l]?.[j], 0);
      }),
    );
  }

  forward(x: number, y: number): { prob: number; activations: number[][] } {
    const { activations } = this.trace(finiteOr(x, 0), finiteOr(y, 0));
    this.lastActivations = activations;
    const prob = activations[activations.length - 1][0];
    return { prob, activations: copy2(activations) };
  }

  /**
   * Full-batch mean binary cross-entropy + 0.5·λ·ΣW² and its exact analytical gradients
   * (unclipped, so they can be checked against finite differences).
   */
  computeLossAndGrads(data: DataPoint[]): LossAndGrads {
    const weightGrads = zerosLike3(this.weights);
    const biasGrads = zerosLike2(this.biases);
    const n = data.length;
    if (n === 0) return { loss: 0, accuracy: 0, gradNorm: 0, weightGrads, biasGrads };

    const { activation } = this.config;
    const depth = this.weights.length;
    let dataLoss = 0;
    let correct = 0;

    for (const sample of data) {
      const { pre, activations } = this.trace(finiteOr(sample.x, 0), finiteOr(sample.y, 0));
      const p = activations[depth][0];
      const target = sample.label === 1 ? 1 : 0;
      const pc = clamp(p, PROB_EPSILON, 1 - PROB_EPSILON);
      dataLoss -= target * Math.log(pc) + (1 - target) * Math.log(1 - pc);
      if ((p >= 0.5 ? 1 : 0) === target) correct++;

      // dL/dz at the sigmoid output for BCE is (p - y); averaged over the batch.
      let delta = [(p - target) / n];
      for (let l = depth - 1; l >= 0; l--) {
        const input = activations[l];
        const W = this.weights[l];
        const gW = weightGrads[l];
        const gB = biasGrads[l];
        for (let j = 0; j < delta.length; j++) {
          const d = delta[j];
          gB[j] += d;
          const gRow = gW[j];
          for (let i = 0; i < input.length; i++) gRow[i] += d * input[i];
        }
        if (l === 0) break;
        const prevPre = pre[l];
        const next = new Array<number>(input.length);
        for (let i = 0; i < input.length; i++) {
          let sum = 0;
          for (let j = 0; j < delta.length; j++) sum += W[j][i] * delta[j];
          next[i] = sum * activateDerivative(activation, prevPre[i]);
        }
        delta = next;
      }
    }

    const lambda = this.config.l2Reg;
    let l2 = 0;
    let sq = 0;
    this.weights.forEach((layer, l) =>
      layer.forEach((row, j) =>
        row.forEach((w, i) => {
          l2 += w * w;
          const g = weightGrads[l][j][i] + lambda * w;
          weightGrads[l][j][i] = g;
          sq += g * g;
        }),
      ),
    );
    for (const row of biasGrads) for (const g of row) sq += g * g;

    return {
      loss: dataLoss / n + 0.5 * lambda * l2,
      accuracy: correct / n,
      gradNorm: Math.sqrt(sq),
      weightGrads,
      biasGrads,
    };
  }

  /** One full-batch optimization step. Telemetry describes the parameters before the update. */
  stepEpoch(data: DataPoint[]): TrainingPoint {
    const result = this.computeLossAndGrads(data);
    this.lastLoss = result.loss;
    this.lastAccuracy = result.accuracy;
    this.lastGradNorm = result.gradNorm;
    this.lastWeightGrads = result.weightGrads;
    if (data.length === 0) {
      return { epoch: this.epoch, loss: 0, accuracy: 0, gradNorm: 0 };
    }

    this.optimizerStep++;
    let k = 0;
    this.weights.forEach((layer, l) =>
      layer.forEach((row, j) =>
        row.forEach((w, i) => {
          row[i] = this.update(w, result.weightGrads[l][j][i], k++, true);
        }),
      ),
    );
    this.biases.forEach((row, l) =>
      row.forEach((b, j) => {
        row[j] = this.update(b, result.biasGrads[l][j], k++, false);
      }),
    );
    this.epoch++;

    return {
      epoch: this.epoch,
      loss: finiteOr(result.loss, 0),
      accuracy: result.accuracy,
      gradNorm: finiteOr(result.gradNorm, 0),
    };
  }

  trainEpochs(data: DataPoint[], count: number): TrainingPoint[] {
    const steps = Math.max(0, Math.floor(finiteOr(count, 0)));
    const history: TrainingPoint[] = [];
    for (let s = 0; s < steps; s++) history.push(this.stepEpoch(data));
    return history;
  }

  getSnapshot(): NetworkSnapshot {
    return {
      epoch: this.epoch,
      layerSizes: this.layerSizes.slice(),
      weights: copy3(this.weights),
      biases: copy2(this.biases),
      activations: copy2(this.lastActivations),
      weightGrads: copy3(this.lastWeightGrads),
      loss: this.lastLoss,
      accuracy: this.lastAccuracy,
      gradNorm: this.lastGradNorm,
    };
  }

  /**
   * Output probabilities over x ∈ [-1.15, 1.15] (left→right) and y from +1.15 down to -1.15
   * (top→bottom), row-major, length resolution².
   */
  evaluateGrid(resolution: number): Float32Array {
    const res = this.gridResolution(resolution);
    const out = new Float32Array(res * res);
    const depth = this.weights.length;
    this.sampleGrid(res, (activations, idx) => {
      out[idx] = clamp(activations[depth][0], 0, 1);
    });
    return out;
  }

  /**
   * Activation map of one neuron (layerIdx ≥ 1; the output layer maps p to 2p − 1) in [-1, 1].
   * Bounded tanh responses are shown raw; unbounded activations are normalized by their peak |value|.
   */
  evaluateNeuronGrid(layerIdx: number, neuronIdx: number, resolution: number): Float32Array {
    const res = this.gridResolution(resolution);
    const out = new Float32Array(res * res);
    const l = Math.floor(finiteOr(layerIdx, -1));
    const n = Math.floor(finiteOr(neuronIdx, -1));
    if (l < 1 || l >= this.layerSizes.length || n < 0 || n >= this.layerSizes[l]) return out;

    const isOutput = l === this.layerSizes.length - 1;
    let peak = 0;
    this.sampleGrid(res, (activations, idx) => {
      const v = isOutput ? 2 * activations[l][n] - 1 : activations[l][n];
      out[idx] = v;
      peak = Math.max(peak, Math.abs(v));
    });
    const scale = isOutput || this.config.activation === 'tanh' || peak < 1e-9 ? 1 : 1 / peak;
    for (let i = 0; i < out.length; i++) {
      const v = out[i] * scale;
      out[i] = Number.isFinite(v) ? clamp(v, -1, 1) : 0;
    }
    return out;
  }

  private initialize(): void {
    this.layerSizes = [2, ...this.config.hiddenLayers, 1];
    const rng = createRng(this.config.seed).fork('mlp-init');
    const gain =
      this.config.activation === 'relu' || this.config.activation === 'leaky-relu' ? Math.SQRT2 : 1;
    this.weights = [];
    this.biases = [];
    for (let l = 0; l < this.layerSizes.length - 1; l++) {
      const fanIn = this.layerSizes[l];
      const fanOut = this.layerSizes[l + 1];
      // Inputs live in [-1, 1], so the first layer gets a wider spread to start with richer features.
      const std =
        l === 0
          ? INPUT_INIT_SCALE * gain * Math.sqrt(2 / fanIn)
          : gain * Math.sqrt(2 / (fanIn + fanOut));
      const layer: number[][] = [];
      for (let j = 0; j < fanOut; j++) {
        const row: number[] = [];
        for (let i = 0; i < fanIn; i++) row.push(rng.gaussian() * std);
        layer.push(row);
      }
      this.weights.push(layer);
      this.biases.push(new Array<number>(fanOut).fill(0).map(() => rng.gaussian() * 0.1));
    }
    const total =
      this.weights.reduce((sum, layer) => sum + layer.length * layer[0].length, 0) +
      this.biases.reduce((sum, row) => sum + row.length, 0);
    this.slotM = new Float64Array(total);
    this.slotV = new Float64Array(total);
    this.optimizerStep = 0;
    this.epoch = 0;
    this.lastWeightGrads = zerosLike3(this.weights);
    this.lastLoss = 0;
    this.lastAccuracy = 0;
    this.lastGradNorm = 0;
    this.lastActivations = this.trace(0, 0).activations;
  }

  /** Forward pass keeping pre-activations (pre[l]) and post-activations (activations[l]) per layer. */
  private trace(x: number, y: number): { pre: number[][]; activations: number[][] } {
    const { activation } = this.config;
    const depth = this.weights.length;
    const pre: number[][] = [[]];
    const activations: number[][] = [[x, y]];
    for (let l = 0; l < depth; l++) {
      const input = activations[l];
      const W = this.weights[l];
      const B = this.biases[l];
      const z = new Array<number>(W.length);
      const a = new Array<number>(W.length);
      const isOutput = l === depth - 1;
      for (let j = 0; j < W.length; j++) {
        let sum = B[j];
        const row = W[j];
        for (let i = 0; i < input.length; i++) sum += row[i] * input[i];
        z[j] = sum;
        a[j] = isOutput ? sigmoid(sum) : activate(activation, sum);
      }
      pre.push(z);
      activations.push(a);
    }
    return { pre, activations };
  }

  private gridResolution(resolution: number): number {
    return clamp(Math.floor(finiteOr(resolution, 1)), 1, MAX_GRID_RESOLUTION);
  }

  private sampleGrid(res: number, visit: (activations: number[][], idx: number) => void): void {
    const step = res > 1 ? (2 * GRID_EXTENT) / (res - 1) : 0;
    const origin = res > 1 ? GRID_EXTENT : 0;
    for (let row = 0; row < res; row++) {
      const y = origin - row * step;
      for (let col = 0; col < res; col++) {
        const x = -origin + col * step;
        visit(this.trace(x, y).activations, row * res + col);
      }
    }
  }

  /** Applies one optimizer update to a single parameter using flat slot index k. */
  private update(value: number, rawGrad: number, k: number, decay: boolean): number {
    const g = softClip(rawGrad);
    const lr = this.config.learningRate;
    let delta: number;
    switch (this.config.optimizer) {
      case 'sgd':
        delta = lr * g;
        break;
      case 'momentum':
        this.slotM[k] = MOMENTUM_BETA * this.slotM[k] + g;
        delta = lr * this.slotM[k];
        break;
      case 'nesterov':
        // PyTorch-style Nesterov: look ahead along the freshly updated velocity.
        this.slotM[k] = MOMENTUM_BETA * this.slotM[k] + g;
        delta = lr * (g + MOMENTUM_BETA * this.slotM[k]);
        break;
      case 'rmsprop':
        this.slotV[k] = RMSPROP_BETA * this.slotV[k] + (1 - RMSPROP_BETA) * g * g;
        delta = (lr * g) / (Math.sqrt(this.slotV[k]) + OPT_EPSILON);
        break;
      case 'adam':
      case 'adamw': {
        this.slotM[k] = ADAM_BETA1 * this.slotM[k] + (1 - ADAM_BETA1) * g;
        this.slotV[k] = ADAM_BETA2 * this.slotV[k] + (1 - ADAM_BETA2) * g * g;
        const mHat = this.slotM[k] / (1 - Math.pow(ADAM_BETA1, this.optimizerStep));
        const vHat = this.slotV[k] / (1 - Math.pow(ADAM_BETA2, this.optimizerStep));
        delta = (lr * mHat) / (Math.sqrt(vHat) + OPT_EPSILON);
        break;
      }
    }
    const shrink = decay && this.config.optimizer === 'adamw' ? lr * ADAMW_WEIGHT_DECAY * value : 0;
    const nextValue = value - shrink - delta;
    if (!Number.isFinite(nextValue)) {
      this.slotM[k] = 0;
      this.slotV[k] = 0;
      return value;
    }
    return clamp(nextValue, -PARAM_LIMIT, PARAM_LIMIT);
  }
}

export interface LayerGradientStat {
  /** Root-mean-square gradient magnitude across every weight in the layer. */
  rms: number;
  /** This layer's rms divided by the largest rms of any layer (0 when all gradients are 0). */
  relative: number;
}

/**
 * Per-layer gradient-flow telemetry: compare how much learning signal reaches each weight matrix.
 * A first layer that is far below the last layer is the signature of vanishing gradients.
 */
export function layerGradientStats(weightGrads: number[][][]): LayerGradientStat[] {
  const rmsValues = weightGrads.map((layer) => {
    let sq = 0;
    let count = 0;
    for (const row of layer) {
      for (const g of row) {
        sq += g * g;
        count++;
      }
    }
    return count > 0 ? Math.sqrt(sq / count) : 0;
  });
  const peak = rmsValues.reduce((m, v) => Math.max(m, v), 0);
  return rmsValues.map((rms) => ({ rms, relative: peak > 1e-15 ? rms / peak : 0 }));
}

export type GradientFlowVerdict = 'vanishing' | 'healthy' | 'exploding' | 'idle';

/** Classifies gradient flow by the ratio between the earliest (input-side) and latest (output-side) layer. */
export function classifyGradientFlow(stats: LayerGradientStat[]): GradientFlowVerdict {
  if (stats.length < 2) return 'idle';
  const first = stats[0].rms;
  const last = stats[stats.length - 1].rms;
  if (first < 1e-12 && last < 1e-12) return 'idle';
  const ratio = first / Math.max(last, 1e-12);
  if (ratio < 0.15) return 'vanishing';
  if (ratio > 8) return 'exploding';
  return 'healthy';
}
