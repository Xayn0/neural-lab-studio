/**
 * Untrained baseline: random token embeddings + standard sinusoidal positions, and Gaussian
 * W_Q / W_K / W_V. This is what attention looks like *before* any learning — useful as a
 * contrast to the hand-crafted features and to the in-browser trained model.
 */
import { createRng } from '../prng';
import type { HeadWeights, Matrix } from './scaledDotProduct';

export const RANDOM_D_MODEL = 16;
export const RANDOM_D_HEAD = 8;
export const RANDOM_NUM_HEADS = 4;
export const DEFAULT_RANDOM_SEED = 7;

function gaussianMatrix(rows: number, cols: number, std: number, rng: ReturnType<typeof createRng>): Matrix {
  return Array.from({ length: rows }, () => Array.from({ length: cols }, () => rng.gaussian() * std));
}

/** Sinusoidal positional encoding from Vaswani et al. (2017), section 3.5. */
export function sinusoidalPositionalEncoding(position: number, dModel: number): number[] {
  const out = new Array<number>(dModel);
  for (let i = 0; i < dModel; i += 2) {
    const angle = position / Math.pow(10000, i / dModel);
    out[i] = Math.sin(angle);
    if (i + 1 < dModel) out[i + 1] = Math.cos(angle);
  }
  return out;
}

/**
 * X_i = e(token_i) + PE(i), where e(token) is a Gaussian vector seeded by (seed, lower-cased token),
 * so the same word always maps to the same random embedding for a given seed.
 */
export function buildRandomEmbeddings(tokens: string[], seed: number): Matrix {
  const root = createRng(seed);
  return tokens.map((token, pos) => {
    const tokenRng = root.fork(`tok:${token.toLowerCase()}`);
    const pe = sinusoidalPositionalEncoding(pos, RANDOM_D_MODEL);
    return pe.map((p) => p + tokenRng.gaussian());
  });
}

/** Xavier-style N(0, 1/d_model) projections for each head. */
export function createRandomHeadWeights(seed: number): HeadWeights[] {
  const root = createRng(seed).fork('heads');
  const std = 1 / Math.sqrt(RANDOM_D_MODEL);
  return Array.from({ length: RANDOM_NUM_HEADS }, (_, h) => {
    const rng = root.fork(h);
    return {
      wq: gaussianMatrix(RANDOM_D_MODEL, RANDOM_D_HEAD, std, rng),
      wk: gaussianMatrix(RANDOM_D_MODEL, RANDOM_D_HEAD, std, rng),
      wv: gaussianMatrix(RANDOM_D_MODEL, RANDOM_D_HEAD, std, rng),
    };
  });
}
