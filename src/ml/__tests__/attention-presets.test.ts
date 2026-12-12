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

/** Weights of preset `id`'s highlight token for head `h`, as token -> weight (summed over repeats). */
function focusRow(id: string, h: number): { tokens: string[]; row: number[] } {
  const preset = ATTENTION_PRESETS.find((p) => p.id === id)!;
  const result = computeMultiHeadAttention({ ...DEFAULT_ATTENTION_CONFIG, text: preset.text });
  const q = result.tokens.findIndex((t) => t.toLowerCase() === preset.highlightToken!.toLowerCase());
  return { tokens: result.tokens, row: result.heads[h].weights[q] };
}

function argmaxToken(id: string, h: number): string {
  const { tokens, row } = focusRow(id, h);
  return tokens[row.indexOf(Math.max(...row))];
}

function topTokens(id: string, h: number, k: number): string[] {
  const { tokens, row } = focusRow(id, h);
  return row
    .map((w, i) => [w, tokens[i]] as const)
    .sort((a, b) => b[0] - a[0])
    .slice(0, k)
    .map(([, t]) => t);
}

describe('preset notes describe what the hand-crafted heads actually compute', () => {
  it('positive claims', () => {
    expect(argmaxToken('winograd-fragile', 0)).toBe('crate');
    expect(argmaxToken('winograd-tripped', 0)).toBe('robot');
    expect(new Set(topTokens('transformer-paper', 3, 4))).toEqual(
      new Set(['Attention', 'modeling', 'parallel', 'sequence']),
    );
    expect(argmaxToken('backprop-flow', 2)).toBe('sends');
    expect(argmaxToken('physics-walker', 2)).toBe('stabilizes');
    expect(new Set(topTokens('physics-walker', 0, 3))).toEqual(new Set(['Torque', 'knee', 'joint']));
    expect(new Set(topTokens('code-attn', 2, 2))).toEqual(new Set(['softmax', 'sqrt']));
    expect(argmaxToken('garden-path', 2)).toBe('raced');
    expect(argmaxToken('translation-alignment', 3)).toBe('cat');
  });

  it('limitations the notes admit to: diffuse attention where the word lists have no signal', () => {
    for (const id of ['python-bug-trace', 'negation-scope', 'math-chain-of-thought', 'multi-hop-logic']) {
      for (let h = 0; h < 4; h++) {
        expect(Math.max(...focusRow(id, h).row), `${id} head ${h}`).toBeLessThan(0.35);
      }
    }
    // No head links "fell" back to "horse" as its strongest key.
    for (let h = 0; h < 4; h++) expect(argmaxToken('garden-path', h)).not.toBe('horse');
  });

  it('the Winograd flip depends on the word lists: an unlisted predicate gives no clear winner', () => {
    const result = computeMultiHeadAttention({
      ...DEFAULT_ATTENTION_CONFIG,
      text: 'The robot picked up the heavy crate because it was purple',
    });
    const it = result.tokens.indexOf('it');
    const row = result.heads[0].weights[it];
    expect(row[result.tokens.indexOf('crate')]).toBeLessThan(0.5);
    expect(row[result.tokens.indexOf('robot')]).toBeLessThan(0.5);
  });
});
