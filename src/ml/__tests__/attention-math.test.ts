import { describe, expect, it } from 'vitest';
import { createRng } from '../prng';
import {
  MASKED_SCORE,
  matmul,
  meanMatrix,
  rowEntropy,
  scaledDotProductAttention,
  softmax,
  type Matrix,
} from '../attention/scaledDotProduct';

function randomMatrix(rows: number, cols: number, seed: number): Matrix {
  const rng = createRng(seed);
  return Array.from({ length: rows }, () => Array.from({ length: cols }, () => rng.gaussian()));
}

/** Straightforward textbook reference: softmax(QKᵀ/(τ√d)) with −∞ above the diagonal if causal. */
function referenceAttention(x: Matrix, wq: Matrix, wk: Matrix, wv: Matrix, tau: number, causal: boolean) {
  const q = matmul(x, wq);
  const k = matmul(x, wk);
  const v = matmul(x, wv);
  const d = q[0].length;
  const weights = q.map((qi, i) => {
    const logits = k.map((kj, j) =>
      causal && j > i ? -Infinity : qi.reduce((s, qv, e) => s + qv * kj[e], 0) / (tau * Math.sqrt(d)),
    );
    const m = Math.max(...logits);
    const ex = logits.map((l) => (l === -Infinity ? 0 : Math.exp(l - m)));
    const z = ex.reduce((a, b) => a + b, 0);
    return ex.map((e) => e / z);
  });
  const outputs = weights.map((row) => v[0].map((_, e) => row.reduce((s, a, j) => s + a * v[j][e], 0)));
  return { weights, outputs };
}

describe('scaled dot-product attention math', () => {
  const n = 7;
  const dModel = 6;
  const dHead = 4;
  const x = randomMatrix(n, dModel, 1);
  const head = { wq: randomMatrix(dModel, dHead, 2), wk: randomMatrix(dModel, dHead, 3), wv: randomMatrix(dModel, dHead, 4) };

  it('matches a brute-force reference implementation (weights and outputs)', () => {
    for (const causal of [false, true]) {
      for (const tau of [0.3, 1, 2.5]) {
        const got = scaledDotProductAttention(x, head, { temperature: tau, causal });
        const ref = referenceAttention(x, head.wq, head.wk, head.wv, tau, causal);
        for (let i = 0; i < n; i++) {
          for (let j = 0; j < n; j++) expect(got.weights[i][j]).toBeCloseTo(ref.weights[i][j], 12);
          for (let e = 0; e < dHead; e++) expect(got.outputs![i][e]).toBeCloseTo(ref.outputs[i][e], 12);
        }
      }
    }
  });

  it('produces row-stochastic weights and masks every j > i under a causal mask', () => {
    const res = scaledDotProductAttention(x, head, { temperature: 1, causal: true });
    for (let i = 0; i < n; i++) {
      expect(res.weights[i].reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
      for (let j = i + 1; j < n; j++) {
        expect(res.weights[i][j]).toBe(0);
        expect(res.scores[i][j]).toBe(MASKED_SCORE);
      }
    }
    // The first query can only see itself.
    expect(res.weights[0][0]).toBeCloseTo(1, 12);
  });

  it('is permutation-equivariant without positional information', () => {
    const perm = [3, 0, 6, 1, 5, 2, 4];
    const base = scaledDotProductAttention(x, head, { temperature: 1, causal: false });
    const permuted = scaledDotProductAttention(
      perm.map((p) => x[p]),
      head,
      { temperature: 1, causal: false },
    );
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        expect(permuted.weights[i][j]).toBeCloseTo(base.weights[perm[i]][perm[j]], 12);
      }
    }
  });

  it('approaches uniform attention (max entropy log2 n) as temperature grows, one-hot as it shrinks', () => {
    const hot = scaledDotProductAttention(x, head, { temperature: 1e6, causal: false });
    for (const h of hot.entropies) expect(h).toBeCloseTo(Math.log2(n), 4);
    const cold = scaledDotProductAttention(x, head, { temperature: 1e-4, causal: false });
    for (const row of cold.weights) expect(Math.max(...row)).toBeGreaterThan(0.999);
  });

  it('softmax is shift-invariant and stable for huge logits', () => {
    const a = softmax([1, 2, 3]);
    const b = softmax([1001, 1002, 1003]);
    a.forEach((v, i) => expect(b[i]).toBeCloseTo(v, 12));
    expect(softmax([1e308, -1e308]).every(Number.isFinite)).toBe(true);
  });

  it('entropy is 0 for one-hot rows and log2(k) for uniform rows', () => {
    expect(rowEntropy([0, 1, 0])).toBe(0);
    expect(rowEntropy([0.25, 0.25, 0.25, 0.25])).toBeCloseTo(2, 12);
  });

  it('meanMatrix averages element-wise', () => {
    expect(meanMatrix([[[1, 3]], [[3, 5]]])).toEqual([[2, 4]]);
  });
});
