/**
 * Attention Lab engine. The math (scaledDotProduct.ts) is shared by three weight sources:
 *  - hand-crafted interpretable features (handcraftedEmbeddings.ts / handcraftedHeads.ts),
 *  - an untrained random baseline (randomWeights.ts),
 *  - a tiny model trained in the browser on a synthetic task (trainableAttention.ts).
 */
import {
  DEFAULT_ATTENTION_CONFIG,
  type AttentionConfig,
  type AttentionHeadMeta,
  type AttentionHeadResult,
  type AttentionResult,
  type AttentionWeightSource,
} from '../../types/lab';
import { HANDCRAFTED_HEAD_WEIGHTS } from './handcraftedHeads';
import { D_HEAD, D_MODEL, buildHandcraftedEmbeddings } from './handcraftedEmbeddings';
import { ATTENTION_HEADS } from './presets';
import {
  DEFAULT_RANDOM_SEED,
  RANDOM_D_HEAD,
  RANDOM_D_MODEL,
  buildRandomEmbeddings,
  createRandomHeadWeights,
} from './randomWeights';
import {
  attendProjected,
  meanMatrix,
  meanVector,
  scaledDotProductAttention,
  type AttentionOptions,
  type HeadWeights,
  type Matrix,
} from './scaledDotProduct';
import { tokenizeSentence } from './tokenizer';
import type { TinyAttentionModel } from './trainableAttention';

export { ATTENTION_HEADS, ATTENTION_PRESETS } from './presets';
export { D_HEAD, D_MODEL } from './handcraftedEmbeddings';
export { MAX_TOKENS, tokenizeSentence } from './tokenizer';
export * from './scaledDotProduct';
export * from './toyTasks';
export {
  DEFAULT_TINY_SHAPE,
  TinyAttentionModel,
  createLayout,
  forwardSequence,
  initParams,
  lossAndGradient,
  type ParamLayout,
  type TinyModelShape,
  type TrainingRecord,
} from './trainableAttention';
export { DEFAULT_RANDOM_SEED, buildRandomEmbeddings, createRandomHeadWeights } from './randomWeights';

export const MIN_TEMPERATURE = 0.1;
export const MAX_TEMPERATURE = 3.0;

const HEAD_COLORS = ['#22d3ee', '#a78bfa', '#fbbf24', '#34d399'];

export const RANDOM_HEADS: AttentionHeadMeta[] = HEAD_COLORS.map((color, index) => ({
  index,
  name: `Random head ${index}`,
  color,
  description: 'Gaussian W_Q, W_K, W_V and random token embeddings. No training: this is the untrained baseline.',
}));

export function trainedHeadMeta(numHeads: number): AttentionHeadMeta[] {
  return Array.from({ length: numHeads }, (_, index) => ({
    index,
    name: `Learned head ${index}`,
    color: HEAD_COLORS[index % HEAD_COLORS.length],
    description: 'W_Q, W_K, W_V, embeddings and read-out learned by gradient descent (Adam) on the toy task.',
  }));
}

function clampTemperature(value: number): number {
  if (!Number.isFinite(value)) return DEFAULT_ATTENTION_CONFIG.temperature;
  return Math.min(MAX_TEMPERATURE, Math.max(MIN_TEMPERATURE, value));
}

function assembleResult(
  tokens: string[],
  heads: AttentionHeadResult[],
  dModel: number,
  dHead: number,
  weightSource: AttentionWeightSource,
): AttentionResult {
  return {
    tokens,
    heads,
    averageWeights: meanMatrix(heads.map((h) => h.weights)),
    // Mean of the per-head entropies (not the entropy of the mean distribution).
    averageEntropies: meanVector(heads.map((h) => h.entropies)),
    dModel,
    dHead,
    weightSource,
  };
}

function runHeads(
  embeddings: Matrix,
  weights: readonly HeadWeights[],
  meta: readonly AttentionHeadMeta[],
  options: AttentionOptions,
): AttentionHeadResult[] {
  return weights.map((w, h) => {
    const res = scaledDotProductAttention(embeddings, w, options);
    return {
      head: meta[h],
      scores: res.scores,
      weights: res.weights,
      entropies: res.entropies,
      ...(res.outputs ? { outputs: res.outputs } : {}),
    };
  });
}

/**
 * Multi-head scaled dot-product self-attention over a free-text sentence, using either the
 * hand-crafted features (default) or random weights, depending on `config.weightSource`.
 */
export function computeMultiHeadAttention(config: AttentionConfig): AttentionResult {
  const tokens = tokenizeSentence(config.text);
  const options: AttentionOptions = {
    temperature: clampTemperature(config.temperature),
    causal: Boolean(config.causalMask),
  };

  if (config.weightSource === 'random') {
    const seed = config.randomSeed ?? DEFAULT_RANDOM_SEED;
    const heads = runHeads(buildRandomEmbeddings(tokens, seed), createRandomHeadWeights(seed), RANDOM_HEADS, options);
    return assembleResult(tokens, heads, RANDOM_D_MODEL, RANDOM_D_HEAD, 'random');
  }

  const embeddings = buildHandcraftedEmbeddings(tokens, options.causal);
  const heads = runHeads(embeddings, HANDCRAFTED_HEAD_WEIGHTS, ATTENTION_HEADS, options);
  return assembleResult(tokens, heads, D_MODEL, D_HEAD, 'handcrafted');
}

/**
 * Attention of the in-browser trained model on one digit sequence, routed through the same
 * scaledDotProduct math as the sentence modes. `temperature` only rescales at display time
 * (the model is trained at τ = 1); the mask always follows the task.
 */
export function computeTrainedAttention(
  model: TinyAttentionModel,
  sequence: readonly number[],
  temperature: number,
): AttentionResult {
  const options: AttentionOptions = { temperature: clampTemperature(temperature), causal: model.causal };
  const meta = trainedHeadMeta(model.layout.heads.length);
  const heads = model.projections(sequence).map(({ q, k, v }, h): AttentionHeadResult => {
    const res = attendProjected(q, k, v, options);
    return { head: meta[h], scores: res.scores, weights: res.weights, entropies: res.entropies, outputs: res.outputs ?? undefined };
  });
  const { dModel, dHead } = model.layout.shape;
  return assembleResult(sequence.map(String), heads, dModel, dHead, 'trained');
}
