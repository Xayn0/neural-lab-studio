/**
 * Attention Lab engine: generic scaled dot-product math (scaledDotProduct.ts) applied to the
 * hand-crafted interpretable features (handcraftedEmbeddings.ts / handcraftedHeads.ts).
 */
import {
  DEFAULT_ATTENTION_CONFIG,
  type AttentionConfig,
  type AttentionHeadMeta,
  type AttentionHeadResult,
  type AttentionResult,
} from '../../types/lab';
import { HANDCRAFTED_HEAD_WEIGHTS } from './handcraftedHeads';
import { D_HEAD, D_MODEL, buildHandcraftedEmbeddings } from './handcraftedEmbeddings';
import { ATTENTION_HEADS } from './presets';
import {
  meanMatrix,
  meanVector,
  scaledDotProductAttention,
  type AttentionOptions,
  type HeadWeights,
  type Matrix,
} from './scaledDotProduct';
import { tokenizeSentence } from './tokenizer';

export { ATTENTION_HEADS, ATTENTION_PRESETS } from './presets';
export { D_HEAD, D_MODEL } from './handcraftedEmbeddings';
export { MAX_TOKENS, tokenizeSentence } from './tokenizer';
export * from './scaledDotProduct';

export const MIN_TEMPERATURE = 0.1;
export const MAX_TEMPERATURE = 3.0;

function clampTemperature(value: number): number {
  if (!Number.isFinite(value)) return DEFAULT_ATTENTION_CONFIG.temperature;
  return Math.min(MAX_TEMPERATURE, Math.max(MIN_TEMPERATURE, value));
}

function assembleResult(
  tokens: string[],
  heads: AttentionHeadResult[],
  dModel: number,
  dHead: number,
): AttentionResult {
  return {
    tokens,
    heads,
    averageWeights: meanMatrix(heads.map((h) => h.weights)),
    // Mean of the per-head entropies (not the entropy of the mean distribution).
    averageEntropies: meanVector(heads.map((h) => h.entropies)),
    dModel,
    dHead,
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
 * Multi-head scaled dot-product self-attention over a free-text sentence using the hand-crafted
 * (not learned) features and Q/K projections.
 */
export function computeMultiHeadAttention(config: AttentionConfig): AttentionResult {
  const tokens = tokenizeSentence(config.text);
  const options: AttentionOptions = {
    temperature: clampTemperature(config.temperature),
    causal: Boolean(config.causalMask),
  };

  const embeddings = buildHandcraftedEmbeddings(tokens, options.causal);
  const heads = runHeads(embeddings, HANDCRAFTED_HEAD_WEIGHTS, ATTENTION_HEADS, options);
  return assembleResult(tokens, heads, D_MODEL, D_HEAD);
}
