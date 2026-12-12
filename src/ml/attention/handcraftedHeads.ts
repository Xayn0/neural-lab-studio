/**
 * HAND-SET Q/K PROJECTIONS — NOT LEARNED WEIGHTS.
 *
 * Sparse D_MODEL × D_HEAD matrices that couple the hand-crafted feature dimensions described in
 * handcraftedEmbeddings.ts. Each entry [row, col, value] means "feature `row` contributes `value`
 * to query/key component `col`". The values were tuned by hand for readable heatmaps.
 */
import type { HeadWeights, Matrix } from './scaledDotProduct';
import { D_HEAD, D_MODEL, POS_FREQ_0, POS_FREQ_1 } from './handcraftedEmbeddings';

function createEmptyProjection(): Matrix {
  return Array.from({ length: D_MODEL }, () => new Array<number>(D_HEAD).fill(0));
}

function setEntries(entries: Array<[number, number, number]>): Matrix {
  const mat = createEmptyProjection();
  for (const [row, col, val] of entries) {
    mat[row][col] = val;
  }
  return mat;
}

/**
 * Explicit dModel (16) x dHead (8) Q/K projection matrices for each of the 4 heads.
 */
function createHeadProjections(): HeadWeights[] {
  // Slight -1 position rotation for Head 1 so tokens attend strongly to immediate neighbors (i-1, i, i+1).
  const c0 = Math.cos(-POS_FREQ_0);
  const s0 = Math.sin(-POS_FREQ_0);
  const c1 = Math.cos(-POS_FREQ_1);
  const s1 = Math.sin(-POS_FREQ_1);

  // Head 0: Pronoun & Coreference
  // Matches pronouns (enriched with contextual predicate polarity in dim 3) to animate (dim 0) vs inanimate (dim 1) entities.
  const head0: HeadWeights = {
    wq: setEntries([
      [0, 0, 1.8],
      [3, 0, 2.3],
      [1, 1, 1.8],
      [3, 1, -2.3],
      [2, 2, 2.0],
      [7, 3, 0.9],
      [12, 4, 0.75],
      [13, 5, 0.75],
      [14, 6, 0.75],
      [15, 7, 0.75],
      [8, 4, 0.25],
      [9, 5, 0.25],
    ]),
    wk: setEntries([
      [0, 0, 2.5],
      [2, 0, -1.2],
      [1, 1, 2.5],
      [2, 1, -1.2],
      [0, 2, 1.4],
      [1, 2, 1.4],
      [2, 2, -1.4],
      [6, 2, -1.3],
      [0, 3, 0.75],
      [1, 3, 0.75],
      [7, 3, 0.55],
      [12, 4, 0.75],
      [13, 5, 0.75],
      [14, 6, 0.75],
      [15, 7, 0.75],
      [8, 4, 0.25],
      [9, 5, 0.25],
    ]),
  };

  // Head 1: Local Syntax & Position
  // Uses rotated sinusoidal positional subspace (dims 8..11) plus modifier/determiner -> noun couplings.
  const head1: HeadWeights = {
    wq: setEntries([
      [8, 0, 2.1 * c0],
      [9, 0, 2.1 * s0],
      [8, 1, -2.1 * s0],
      [9, 1, 2.1 * c0],
      [10, 2, 1.55 * c1],
      [11, 2, 1.55 * s1],
      [10, 3, -1.55 * s1],
      [11, 3, 1.55 * c1],
      [6, 4, 1.5],
      [5, 5, 1.7],
      [0, 6, 1.1],
      [1, 6, 1.1],
      [7, 6, 0.9],
      [12, 7, 0.6],
      [13, 7, 0.4],
    ]),
    wk: setEntries([
      [8, 0, 2.1],
      [9, 1, 2.1],
      [10, 2, 1.55],
      [11, 3, 1.55],
      [0, 4, 1.1],
      [1, 4, 1.1],
      [7, 4, 1.1],
      [0, 5, 1.3],
      [1, 5, 1.3],
      [7, 5, 1.2],
      [5, 6, 1.4],
      [6, 6, 0.8],
      [12, 7, 0.6],
      [13, 7, 0.4],
    ]),
  };

  // Head 2: Action -> Object Binding
  // Connects verbs/operators (dim 4) to objects (dim 1), agents (dim 0), and technical nouns (dim 7), and vice versa.
  const head2: HeadWeights = {
    wq: setEntries([
      [4, 0, 2.5],
      [4, 1, 2.1],
      [0, 2, 1.7],
      [1, 2, 1.9],
      [7, 2, 1.2],
      [5, 3, 1.1],
      [4, 3, 0.9],
      [8, 4, 0.9],
      [9, 5, 0.9],
      [12, 6, 0.8],
      [13, 6, 0.4],
      [14, 7, 0.8],
      [15, 7, 0.4],
    ]),
    wk: setEntries([
      [1, 0, 2.3],
      [7, 0, 1.1],
      [6, 0, -1.2],
      [0, 1, 2.2],
      [6, 1, -1.0],
      [4, 2, 2.4],
      [6, 2, -0.9],
      [1, 3, 1.0],
      [7, 3, 1.0],
      [8, 4, 0.9],
      [9, 5, 0.9],
      [12, 6, 0.8],
      [13, 6, 0.4],
      [14, 7, 0.8],
      [15, 7, 0.4],
    ]),
  };

  // Head 3: Global Concept Anchor
  // Routes broad sequence-wide attention toward salient technical nouns & topic anchors (dim 7), suppressing stopwords.
  const head3: HeadWeights = {
    wq: setEntries([
      [0, 0, 1.1],
      [1, 0, 1.1],
      [2, 0, 1.1],
      [4, 0, 1.1],
      [5, 0, 1.1],
      [6, 0, 1.1],
      [7, 0, 1.3],
      [7, 1, 1.8],
      [0, 2, 1.1],
      [1, 2, 1.1],
      [4, 3, 1.0],
      [5, 3, 1.0],
      [12, 4, 1.05],
      [13, 5, 1.05],
      [14, 6, 1.05],
      [15, 7, 1.05],
    ]),
    wk: setEntries([
      [7, 0, 2.5],
      [6, 0, -1.8],
      [2, 0, -1.2],
      [7, 1, 1.9],
      [6, 1, -1.0],
      [7, 2, 1.4],
      [0, 2, 0.6],
      [1, 2, 0.6],
      [7, 3, 1.3],
      [6, 3, -0.8],
      [12, 4, 1.05],
      [13, 5, 1.05],
      [14, 6, 1.05],
      [15, 7, 1.05],
    ]),
  };

  return [head0, head1, head2, head3];
}

/**
 * Hand-set W_Q / W_K for the four heads (no W_V: this mode only visualises attention weights).
 */
export const HANDCRAFTED_HEAD_WEIGHTS: readonly HeadWeights[] = createHeadProjections();
