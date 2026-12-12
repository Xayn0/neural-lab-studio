import { describe, expect, it } from 'vitest';
import { DEFAULT_ATTENTION_CONFIG } from '../../types/lab';
import { ATTENTION_PRESETS, MAX_TOKENS, computeMultiHeadAttention, tokenizeSentence } from '../attention';

const NEW_IDS = [
  'python-bug-trace',
  'negation-scope',
  'garden-path',
  'multi-hop-logic',
  'math-chain-of-thought',
  'translation-alignment',
];

describe('expanded attention presets', () => {
  it('offers at least 10 presets with unique ids, including the six new ones', () => {
    expect(ATTENTION_PRESETS.length).toBeGreaterThanOrEqual(10);
    const ids = ATTENTION_PRESETS.map((p) => p.id);
    expect(new Set(ids).size).toBe(ids.length);
    for (const id of NEW_IDS) expect(ids).toContain(id);
    // The original six stay untouched so existing deep links and tests keep working.
    for (const id of [
      'winograd-fragile',
      'winograd-tripped',
      'transformer-paper',
      'backprop-flow',
      'physics-walker',
      'code-attn',
    ]) {
      expect(ids).toContain(id);
    }
  });

  it('every preset fits the token budget and its highlight token exists in the sentence', () => {
    for (const preset of ATTENTION_PRESETS) {
      const tokens = tokenizeSentence(preset.text);
      expect(tokens.length).toBeGreaterThan(2);
      expect(tokens.length).toBeLessThanOrEqual(MAX_TOKENS);
      expect(preset.title.length).toBeGreaterThan(0);
      expect(preset.note.length).toBeGreaterThan(20);
      if (preset.highlightToken) {
        expect(tokens.map((t) => t.toLowerCase())).toContain(preset.highlightToken.toLowerCase());
      }
    }
  });

  it('every new preset yields row-stochastic attention for every view mode config', () => {
    for (const id of NEW_IDS) {
      const preset = ATTENTION_PRESETS.find((p) => p.id === id)!;
      for (const viewMode of ['matrix', 'arcs', 'split'] as const) {
        const result = computeMultiHeadAttention({
          ...DEFAULT_ATTENTION_CONFIG,
          text: preset.text,
          selectedHead: 'all',
          viewMode,
        });
        for (const row of result.averageWeights) {
          expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 5);
        }
      }
    }
  });
});
