/**
 * A tiny attention-only model trained from random initialisation in the browser.
 *
 *   X_i      = E[x_i] + P[i]                          (learned token + learned position embeddings)
 *   Q,K,V    = X W_Q^h, X W_K^h, X W_V^h              (per head h)
 *   A^h      = softmax(Q K^T / √d_k + M)               (M = causal mask if the task needs it)
 *   O_i      = concat_h (A^h V)_i
 *   logits_i = O_i W_O + b_O,   loss = mean_i CE(softmax(logits_i), y_i)
 *
 * One attention layer, a linear read-out, no MLP / LayerNorm / residual. Gradients are derived by
 * hand (reverse mode) and checked against central finite differences in the unit tests.
 * Parameters live in one flat Float64Array so Adam (Kingma & Ba, 2015) is a single loop.
 */
import { createRng, type Rng } from '../prng';
import { maskedSoftmax } from './scaledDotProduct';
import { TOY_SEQ_LEN, TOY_VOCAB, sampleToyBatch, type ToyExample, type ToyTaskId, TOY_TASKS } from './toyTasks';

export interface TinyModelShape {
  vocab: number;
  seqLen: number;
  dModel: number;
  dHead: number;
  numHeads: number;
}

export const DEFAULT_TINY_SHAPE: TinyModelShape = {
  vocab: TOY_VOCAB,
  seqLen: TOY_SEQ_LEN,
  dModel: 16,
  dHead: 8,
  numHeads: 2,
};

export interface ParamLayout {
  shape: TinyModelShape;
  tok: number;
  pos: number;
  heads: Array<{ wq: number; wk: number; wv: number }>;
  wo: number;
  bo: number;
  size: number;
}

export function createLayout(shape: TinyModelShape): ParamLayout {
  const { vocab, seqLen, dModel, dHead, numHeads } = shape;
  let offset = 0;
  const take = (n: number) => {
    const at = offset;
    offset += n;
    return at;
  };
  const tok = take(vocab * dModel);
  const pos = take(seqLen * dModel);
  const heads = Array.from({ length: numHeads }, () => ({
    wq: take(dModel * dHead),
    wk: take(dModel * dHead),
    wv: take(dModel * dHead),
  }));
  const wo = take(numHeads * dHead * vocab);
  const bo = take(vocab);
  return { shape, tok, pos, heads, wo, bo, size: offset };
}

export function initParams(layout: ParamLayout, rng: Rng): Float64Array {
  const { vocab, seqLen, dModel, dHead, numHeads } = layout.shape;
  const p = new Float64Array(layout.size);
  const fill = (at: number, n: number, std: number) => {
    for (let i = 0; i < n; i++) p[at + i] = rng.gaussian() * std;
  };
  fill(layout.tok, vocab * dModel, 1);
  fill(layout.pos, seqLen * dModel, 1);
  for (const h of layout.heads) {
    fill(h.wq, dModel * dHead, 1 / Math.sqrt(dModel));
    fill(h.wk, dModel * dHead, 1 / Math.sqrt(dModel));
    fill(h.wv, dModel * dHead, 1 / Math.sqrt(dModel));
  }
  fill(layout.wo, numHeads * dHead * vocab, 1 / Math.sqrt(numHeads * dHead));
  return p;
}

export interface SequenceForward {
  x: number[][];
  q: number[][][];
  k: number[][][];
  v: number[][][];
  attn: number[][][];
  concat: number[][];
  logits: number[][];
  probs: number[][];
}

const zeros = (r: number, c: number) => Array.from({ length: r }, () => new Array<number>(c).fill(0));

/** project(X, W) with W stored row-major (rows = dModel) at `at` in the flat parameter vector. */
function project(p: Float64Array, at: number, x: number[][], dModel: number, dHead: number): number[][] {
  const out = zeros(x.length, dHead);
  for (let i = 0; i < x.length; i++) {
    for (let d = 0; d < dModel; d++) {
      const xv = x[i][d];
      const row = at + d * dHead;
      for (let e = 0; e < dHead; e++) out[i][e] += xv * p[row + e];
    }
  }
  return out;
}

export function forwardSequence(
  p: Float64Array,
  layout: ParamLayout,
  tokens: readonly number[],
  causal: boolean,
  temperature = 1,
): SequenceForward {
  const { vocab, dModel, dHead } = layout.shape;
  const n = tokens.length;
  const scale = 1 / (temperature * Math.sqrt(dHead));
  const x = tokens.map((t, i) =>
    Array.from({ length: dModel }, (_, d) => p[layout.tok + t * dModel + d] + p[layout.pos + i * dModel + d]),
  );
  const q: number[][][] = [];
  const k: number[][][] = [];
  const v: number[][][] = [];
  const attn: number[][][] = [];
  const concat = zeros(n, layout.heads.length * dHead);

  layout.heads.forEach((h, hi) => {
    const qh = project(p, h.wq, x, dModel, dHead);
    const kh = project(p, h.wk, x, dModel, dHead);
    const vh = project(p, h.wv, x, dModel, dHead);
    const ah: number[][] = [];
    for (let i = 0; i < n; i++) {
      const s = new Array<number>(n);
      for (let j = 0; j < n; j++) {
        let dot = 0;
        for (let e = 0; e < dHead; e++) dot += qh[i][e] * kh[j][e];
        s[j] = dot * scale;
      }
      const row = maskedSoftmax(s, (j) => !causal || j <= i);
      ah.push(row);
      for (let e = 0; e < dHead; e++) {
        let o = 0;
        for (let j = 0; j < n; j++) o += row[j] * vh[j][e];
        concat[i][hi * dHead + e] = o;
      }
    }
    q.push(qh);
    k.push(kh);
    v.push(vh);
    attn.push(ah);
  });

  const width = layout.heads.length * dHead;
  const logits = zeros(n, vocab);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < vocab; c++) {
      let z = p[layout.bo + c];
      for (let m = 0; m < width; m++) z += concat[i][m] * p[layout.wo + m * vocab + c];
      logits[i][c] = z;
    }
  }
  const probs = logits.map((row) => maskedSoftmax(row, () => true));
  return { x, q, k, v, attn, concat, logits, probs };
}

export interface LossAndGrad {
  loss: number;
  accuracy: number;
  grad: Float64Array;
}

/** Mean cross-entropy over every position of every example, and its exact gradient. */
export function lossAndGradient(
  p: Float64Array,
  layout: ParamLayout,
  batch: readonly ToyExample[],
  causal: boolean,
): LossAndGrad {
  const { vocab, dModel, dHead } = layout.shape;
  const width = layout.heads.length * dHead;
  const scale = 1 / Math.sqrt(dHead);
  const g = new Float64Array(layout.size);
  const count = batch.reduce((acc, ex) => acc + ex.x.length, 0);
  const inv = 1 / Math.max(1, count);
  let loss = 0;
  let correct = 0;

  for (const ex of batch) {
    const n = ex.x.length;
    const f = forwardSequence(p, layout, ex.x, causal);

    // Read-out: dL/dlogits = (softmax − onehot) / count.
    const dConcat = zeros(n, width);
    for (let i = 0; i < n; i++) {
      const y = ex.y[i];
      loss -= Math.log(Math.max(f.probs[i][y], 1e-300)) * inv;
      let argmax = 0;
      for (let c = 1; c < vocab; c++) if (f.probs[i][c] > f.probs[i][argmax]) argmax = c;
      if (argmax === y) correct++;
      for (let c = 0; c < vocab; c++) {
        const dz = (f.probs[i][c] - (c === y ? 1 : 0)) * inv;
        g[layout.bo + c] += dz;
        for (let m = 0; m < width; m++) {
          g[layout.wo + m * vocab + c] += f.concat[i][m] * dz;
          dConcat[i][m] += dz * p[layout.wo + m * vocab + c];
        }
      }
    }

    const dX = zeros(n, dModel);
    layout.heads.forEach((h, hi) => {
      const a = f.attn[hi];
      const qh = f.q[hi];
      const kh = f.k[hi];
      const vh = f.v[hi];
      const dQ = zeros(n, dHead);
      const dK = zeros(n, dHead);
      const dV = zeros(n, dHead);
      for (let i = 0; i < n; i++) {
        // dA_ij = dO_i · V_j
        const dA = new Array<number>(n).fill(0);
        for (let j = 0; j < n; j++) {
          let s = 0;
          for (let e = 0; e < dHead; e++) s += dConcat[i][hi * dHead + e] * vh[j][e];
          dA[j] = s;
          for (let e = 0; e < dHead; e++) dV[j][e] += a[i][j] * dConcat[i][hi * dHead + e];
        }
        // Softmax Jacobian: dS_ij = A_ij (dA_ij − Σ_k A_ik dA_ik). Masked cells have A_ij = 0.
        let rowDot = 0;
        for (let j = 0; j < n; j++) rowDot += a[i][j] * dA[j];
        for (let j = 0; j < n; j++) {
          const dS = a[i][j] * (dA[j] - rowDot) * scale;
          if (dS === 0) continue;
          for (let e = 0; e < dHead; e++) {
            dQ[i][e] += dS * kh[j][e];
            dK[j][e] += dS * qh[i][e];
          }
        }
      }
      for (let i = 0; i < n; i++) {
        for (let d = 0; d < dModel; d++) {
          const xv = f.x[i][d];
          let back = 0;
          for (let e = 0; e < dHead; e++) {
            const at = d * dHead + e;
            g[h.wq + at] += xv * dQ[i][e];
            g[h.wk + at] += xv * dK[i][e];
            g[h.wv + at] += xv * dV[i][e];
            back += dQ[i][e] * p[h.wq + at] + dK[i][e] * p[h.wk + at] + dV[i][e] * p[h.wv + at];
          }
          dX[i][d] += back;
        }
      }
    });

    for (let i = 0; i < n; i++) {
      for (let d = 0; d < dModel; d++) {
        g[layout.tok + ex.x[i] * dModel + d] += dX[i][d];
        g[layout.pos + i * dModel + d] += dX[i][d];
      }
    }
  }

  return { loss, accuracy: correct / Math.max(1, count), grad: g };
}

export interface TrainingRecord {
  step: number;
  loss: number;
  accuracy: number;
}

const ADAM_BETA1 = 0.9;
const ADAM_BETA2 = 0.999;
const ADAM_EPS = 1e-8;

export interface TinyAttentionOptions {
  task: ToyTaskId;
  seed?: number;
  learningRate?: number;
  batchSize?: number;
  shape?: TinyModelShape;
}

/** Owns parameters, Adam state, the data stream and the loss history for one training run. */
export class TinyAttentionModel {
  readonly task: ToyTaskId;
  readonly causal: boolean;
  readonly layout: ParamLayout;
  readonly params: Float64Array;
  learningRate: number;
  readonly batchSize: number;
  readonly history: TrainingRecord[] = [];
  private readonly m: Float64Array;
  private readonly v: Float64Array;
  private readonly dataRng: Rng;
  private t = 0;

  constructor(options: TinyAttentionOptions) {
    this.task = options.task;
    this.causal = TOY_TASKS[options.task].causal;
    this.layout = createLayout(options.shape ?? DEFAULT_TINY_SHAPE);
    const rng = createRng(options.seed ?? 1);
    this.params = initParams(this.layout, rng.fork('init'));
    this.dataRng = rng.fork('data');
    this.learningRate = options.learningRate ?? 0.01;
    this.batchSize = options.batchSize ?? 32;
    this.m = new Float64Array(this.layout.size);
    this.v = new Float64Array(this.layout.size);
  }

  get step(): number {
    return this.t;
  }

  /** Runs `steps` Adam updates on fresh random batches; returns the last record. */
  train(steps: number): TrainingRecord | null {
    let last: TrainingRecord | null = null;
    for (let s = 0; s < steps; s++) {
      const batch = sampleToyBatch(this.task, this.dataRng, this.batchSize);
      const { loss, accuracy, grad } = lossAndGradient(this.params, this.layout, batch, this.causal);
      this.t += 1;
      const c1 = 1 - Math.pow(ADAM_BETA1, this.t);
      const c2 = 1 - Math.pow(ADAM_BETA2, this.t);
      for (let i = 0; i < this.params.length; i++) {
        const gi = grad[i];
        this.m[i] = ADAM_BETA1 * this.m[i] + (1 - ADAM_BETA1) * gi;
        this.v[i] = ADAM_BETA2 * this.v[i] + (1 - ADAM_BETA2) * gi * gi;
        this.params[i] -= (this.learningRate * (this.m[i] / c1)) / (Math.sqrt(this.v[i] / c2) + ADAM_EPS);
      }
      last = { step: this.t, loss, accuracy };
      this.history.push(last);
    }
    return last;
  }

  /** Loss/accuracy on `size` fresh held-out sequences (separate RNG stream, no update). */
  evaluate(size = 256, seed = 99): { loss: number; accuracy: number } {
    const batch = sampleToyBatch(this.task, createRng(seed).fork('eval'), size);
    const { loss, accuracy } = lossAndGradient(this.params, this.layout, batch, this.causal);
    return { loss, accuracy };
  }

  forward(tokens: readonly number[], temperature = 1): SequenceForward {
    return forwardSequence(this.params, this.layout, tokens, this.causal, temperature);
  }

  /** Per-head query/key/value matrices for `tokens`, for the shared visualisation pipeline. */
  projections(tokens: readonly number[]): Array<{ q: number[][]; k: number[][]; v: number[][] }> {
    const f = this.forward(tokens);
    return f.q.map((q, h) => ({ q, k: f.k[h], v: f.v[h] }));
  }
}
