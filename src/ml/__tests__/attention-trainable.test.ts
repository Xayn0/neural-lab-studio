import { describe, expect, it } from 'vitest';
import { DEFAULT_ATTENTION_CONFIG } from '../../types/lab';
import { createRng } from '../prng';
import { buildRandomEmbeddings, sinusoidalPositionalEncoding } from '../attention/randomWeights';
import {
  TOY_TASKS,
  TinyAttentionModel,
  computeMultiHeadAttention,
  computeTrainedAttention,
  createLayout,
  initParams,
  lossAndGradient,
  sampleToyBatch,
  sampleToyExample,
  toyTarget,
  type ToyTaskId,
} from '../attention';

describe('toy tasks', () => {
  it('define the documented targets', () => {
    const x = [3, 1, 4, 1, 5, 9, 2, 6];
    expect(toyTarget('reverse', x)).toEqual([6, 2, 9, 5, 1, 4, 1, 3]);
    expect(toyTarget('previous', x)).toEqual([3, 3, 1, 4, 1, 5, 9, 2]);
    expect(toyTarget('running-max', x)).toEqual([3, 3, 4, 4, 5, 9, 9, 9]);
  });
});

describe('tiny attention model: hand-derived gradients', () => {
  const shape = { vocab: 4, seqLen: 5, dModel: 4, dHead: 3, numHeads: 2 };
  const layout = createLayout(shape);

  for (const causal of [false, true]) {
    it(`match central finite differences for every parameter (causal=${causal})`, () => {
      const rng = createRng(causal ? 11 : 12);
      const params = initParams(layout, rng.fork('p'));
      const batch = Array.from({ length: 3 }, () => {
        const x = Array.from({ length: shape.seqLen }, () => rng.int(0, shape.vocab - 1));
        return { x, y: x.map(() => rng.int(0, shape.vocab - 1)) };
      });
      const { grad } = lossAndGradient(params, layout, batch, causal);
      const eps = 1e-5;
      let maxRelErr = 0;
      for (let i = 0; i < params.length; i++) {
        const saved = params[i];
        params[i] = saved + eps;
        const plus = lossAndGradient(params, layout, batch, causal).loss;
        params[i] = saved - eps;
        const minus = lossAndGradient(params, layout, batch, causal).loss;
        params[i] = saved;
        const numeric = (plus - minus) / (2 * eps);
        const err = Math.abs(numeric - grad[i]) / Math.max(1e-6, Math.abs(numeric) + Math.abs(grad[i]));
        maxRelErr = Math.max(maxRelErr, err);
      }
      expect(maxRelErr).toBeLessThan(1e-5);
    });
  }

  it('gives zero gradient to position embeddings that never appear', () => {
    const params = initParams(layout, createRng(3));
    const short = [{ x: [0, 1, 2], y: [1, 2, 3] }];
    const { grad } = lossAndGradient(params, layout, short, false);
    for (let i = layout.pos + 3 * shape.dModel; i < layout.pos + shape.seqLen * shape.dModel; i++) {
      expect(grad[i]).toBe(0);
    }
  });
});

/** Mean attention mass that a head puts on the positions a perfect solution needs. */
function targetMass(model: TinyAttentionModel, task: ToyTaskId, head: number): number {
  const rng = createRng(2024);
  let mass = 0;
  let count = 0;
  for (let s = 0; s < 40; s++) {
    const ex = sampleToyExample(task, rng);
    const n = ex.x.length;
    const attn = model.forward(ex.x).attn[head];
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        const needed =
          task === 'reverse' ? j === n - 1 - i : task === 'previous' ? j === Math.max(0, i - 1) : j <= i && ex.x[j] === ex.y[i];
        if (needed) mass += attn[i][j];
      }
      count++;
    }
  }
  return mass / count;
}

describe('tiny attention model: training from random initialisation', () => {
  const cases: Array<[ToyTaskId, number]> = [
    ['reverse', 200],
    ['previous', 150],
    ['running-max', 200],
  ];
  for (const [task, steps] of cases) {
    it(`learns "${task}" and its attention concentrates on the needed positions`, () => {
      const model = new TinyAttentionModel({ task, seed: 1, learningRate: 0.01, batchSize: 16 });
      const before = model.evaluate(256);
      const massBefore = Math.max(...model.layout.heads.map((_, h) => targetMass(model, task, h)));
      expect(before.accuracy).toBeLessThan(0.3);
      model.train(steps);
      const after = model.evaluate(256);
      const massAfter = Math.max(...model.layout.heads.map((_, h) => targetMass(model, task, h)));
      expect(after.loss).toBeLessThan(before.loss * 0.2);
      expect(after.accuracy).toBeGreaterThan(0.97);
      expect(massAfter).toBeGreaterThan(0.85);
      expect(massAfter).toBeGreaterThan(massBefore + 0.4);
      expect(model.history).toHaveLength(steps);
    });
  }

  it('is deterministic for a fixed seed', () => {
    const a = new TinyAttentionModel({ task: 'reverse', seed: 5 });
    const b = new TinyAttentionModel({ task: 'reverse', seed: 5 });
    a.train(5);
    b.train(5);
    expect(Array.from(a.params)).toEqual(Array.from(b.params));
  });

  it('routes through the shared attention math: visualised weights equal the training forward pass', () => {
    const model = new TinyAttentionModel({ task: 'previous', seed: 2 });
    model.train(20);
    const seq = sampleToyBatch('previous', createRng(9), 1)[0].x;
    const viz = computeTrainedAttention(model, seq, 1);
    const fwd = model.forward(seq);
    expect(viz.weightSource).toBe('trained');
    expect(viz.tokens).toEqual(seq.map(String));
    viz.heads.forEach((h, hi) => {
      h.weights.forEach((row, i) => row.forEach((w, j) => expect(w).toBeCloseTo(fwd.attn[hi][i][j], 12)));
      // The task is causal, so the visualisation is masked too.
      for (let i = 0; i < seq.length; i++) for (let j = i + 1; j < seq.length; j++) expect(h.weights[i][j]).toBe(0);
    });
    expect(TOY_TASKS.previous.causal).toBe(true);
  });
});

describe('random-weight baseline', () => {
  const base = { ...DEFAULT_ATTENTION_CONFIG, weightSource: 'random' as const };

  it('is row-stochastic, seed-deterministic and seed-dependent', () => {
    const a = computeMultiHeadAttention({ ...base, randomSeed: 1 });
    const b = computeMultiHeadAttention({ ...base, randomSeed: 1 });
    const c = computeMultiHeadAttention({ ...base, randomSeed: 2 });
    expect(a.weightSource).toBe('random');
    expect(a.heads[0].weights).toEqual(b.heads[0].weights);
    expect(a.heads[0].weights).not.toEqual(c.heads[0].weights);
    for (const h of a.heads) {
      for (const row of h.weights) expect(row.reduce((s, v) => s + v, 0)).toBeCloseTo(1, 10);
      expect(h.outputs).toHaveLength(a.tokens.length);
    }
  });

  it('embeds a repeated word identically up to its positional encoding', () => {
    const tokens = ['the', 'cat', 'saw', 'The', 'dog'];
    const x = buildRandomEmbeddings(tokens, 3);
    const pe0 = sinusoidalPositionalEncoding(0, x[0].length);
    const pe3 = sinusoidalPositionalEncoding(3, x[0].length);
    x[0].forEach((v, d) => expect(v - pe0[d]).toBeCloseTo(x[3][d] - pe3[d], 12));
    expect(x[1]).not.toEqual(x[4]);
  });
});
