/**
 * Scaled dot-product attention (Vaswani et al., 2017, "Attention Is All You Need", eq. 1),
 * written out explicitly so every intermediate matrix can be visualised.
 *
 * This module contains only the generic math. It knows nothing about words or about where the
 * embeddings and projection matrices come from: callers pass in an embedding matrix X and
 * per-head projections, and get back scores, attention weights, row entropies and outputs.
 *
 *   Q = X W_Q,  K = X W_K,  V = X W_V
 *   S_ij = (Q_i · K_j) / (τ √d_k) + M_ij        (M_ij = −∞ for j > i under a causal mask)
 *   A_ij = softmax_j(S_ij)
 *   out_i = Σ_j A_ij V_j
 *   H_i  = −Σ_j A_ij log₂ A_ij                    (Shannon entropy of each attention row, in bits)
 *
 * τ is a visualisation temperature (τ = 1 recovers the standard formulation).
 */

export type Matrix = number[][];

/** Score written into masked cells; finite so exported score matrices stay JSON/finite-safe. */
export const MASKED_SCORE = -1e9;
const ENTROPY_EPSILON = 1e-12;

export interface AttentionOptions {
  /** Softmax temperature τ > 0. Scores are divided by τ·√d_k. */
  temperature: number;
  /** When true, query i may only attend to keys j ≤ i. */
  causal: boolean;
}

export interface HeadWeights {
  wq: Matrix;
  wk: Matrix;
  /** Optional value projection. When omitted, no outputs are computed for the head. */
  wv?: Matrix;
}

export interface SingleHeadAttention {
  queries: Matrix;
  keys: Matrix;
  values: Matrix | null;
  scores: Matrix;
  weights: Matrix;
  entropies: number[];
  outputs: Matrix | null;
}

/** C = A B for dense row-major matrices (A: n×m, B: m×p). */
export function matmul(a: Matrix, b: Matrix): Matrix {
  const n = a.length;
  const m = b.length;
  const p = m > 0 ? b[0].length : 0;
  const out: Matrix = Array.from({ length: n }, () => new Array<number>(p).fill(0));
  for (let i = 0; i < n; i++) {
    const row = a[i];
    const target = out[i];
    for (let k = 0; k < m; k++) {
      const v = row[k];
      if (v === 0) continue;
      const bRow = b[k];
      for (let j = 0; j < p; j++) target[j] += v * bRow[j];
    }
  }
  return out;
}

export function dot(a: readonly number[], b: readonly number[]): number {
  let sum = 0;
  for (let d = 0; d < a.length; d++) sum += a[d] * b[d];
  return sum;
}

/**
 * Numerically stable softmax over the entries where `allowed(j)` is true; disallowed entries get 0.
 */
export function maskedSoftmax(row: readonly number[], allowed: (j: number) => boolean): number[] {
  let max = -Infinity;
  for (let j = 0; j < row.length; j++) if (allowed(j) && row[j] > max) max = row[j];
  const out = new Array<number>(row.length).fill(0);
  if (max === -Infinity) return out;
  let sum = 0;
  for (let j = 0; j < row.length; j++) {
    if (!allowed(j)) continue;
    const e = Math.exp(row[j] - max);
    out[j] = e;
    sum += e;
  }
  const inv = sum > 0 ? 1 / sum : 0;
  for (let j = 0; j < row.length; j++) out[j] *= inv;
  return out;
}

export function softmax(row: readonly number[]): number[] {
  return maskedSoftmax(row, () => true);
}

/** Shannon entropy in bits of a probability row. */
export function rowEntropy(probabilities: readonly number[]): number {
  let entropy = 0;
  for (const p of probabilities) {
    if (p > 0) entropy -= p * Math.log2(Math.max(p, ENTROPY_EPSILON));
  }
  return Math.max(0, entropy);
}

/**
 * Attention for one head given already-projected queries, keys and (optionally) values.
 */
export function attendProjected(
  queries: Matrix,
  keys: Matrix,
  values: Matrix | null,
  options: AttentionOptions,
): Omit<SingleHeadAttention, 'queries' | 'keys' | 'values'> {
  const n = queries.length;
  const dk = queries[0]?.length ?? 1;
  const invScale = 1 / (options.temperature * Math.sqrt(Math.max(1, dk)));

  const scores: Matrix = [];
  const weights: Matrix = [];
  const entropies: number[] = [];

  for (let i = 0; i < n; i++) {
    const allowed = (j: number) => !options.causal || j <= i;
    const sRow = new Array<number>(n);
    for (let j = 0; j < n; j++) {
      sRow[j] = allowed(j) ? dot(queries[i], keys[j]) * invScale : MASKED_SCORE;
    }
    const wRow = maskedSoftmax(sRow, allowed);
    scores.push(sRow);
    weights.push(wRow);
    entropies.push(rowEntropy(wRow));
  }

  const outputs = values ? matmul(weights, values) : null;
  return { scores, weights, entropies, outputs };
}

/** Full single-head attention: projects X with W_Q, W_K (and W_V) and attends. */
export function scaledDotProductAttention(
  embeddings: Matrix,
  head: HeadWeights,
  options: AttentionOptions,
): SingleHeadAttention {
  const queries = matmul(embeddings, head.wq);
  const keys = matmul(embeddings, head.wk);
  const values = head.wv ? matmul(embeddings, head.wv) : null;
  return { queries, keys, values, ...attendProjected(queries, keys, values, options) };
}

/** Element-wise mean of equally shaped matrices (used for the "all heads" view). */
export function meanMatrix(matrices: readonly Matrix[]): Matrix {
  if (matrices.length === 0) return [];
  const rows = matrices[0].length;
  const cols = matrices[0][0]?.length ?? 0;
  const out: Matrix = Array.from({ length: rows }, () => new Array<number>(cols).fill(0));
  for (const m of matrices) {
    for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) out[i][j] += m[i][j];
  }
  const inv = 1 / matrices.length;
  for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) out[i][j] *= inv;
  return out;
}

export function meanVector(vectors: readonly number[][]): number[] {
  if (vectors.length === 0) return [];
  const out = new Array<number>(vectors[0].length).fill(0);
  for (const v of vectors) for (let i = 0; i < out.length; i++) out[i] += v[i];
  return out.map((x) => x / vectors.length);
}
