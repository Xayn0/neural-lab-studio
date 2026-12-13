import { describe, expect, it } from 'vitest';
import { DEFAULT_ATTENTION_CONFIG } from '../../types/lab';
import {
  ATTENTION_HEADS,
  ATTENTION_PRESETS,
  MAX_TOKENS,
  computeMultiHeadAttention,
  tokenizeSentence,
} from '../attention';

function meanEntropy(values: number[]): number {
  return values.reduce((sum, val) => sum + val, 0) / Math.max(1, values.length);
}

describe('Multi-head Transformer self-attention engine', () => {
  it('computes normalized finite attention matrices summing to 1.0 for every preset and custom input', () => {
    const texts = [
      ...ATTENTION_PRESETS.map((preset) => preset.text),
      'Neural networks learn hierarchical visual features fast',
    ];

    for (const text of texts) {
      const result = computeMultiHeadAttention({
        ...DEFAULT_ATTENTION_CONFIG,
        text,
        causalMask: false,
      });

      const n = result.tokens.length;
      expect(n).toBeGreaterThan(0);
      expect(result.heads).toHaveLength(ATTENTION_HEADS.length);
      expect(result.averageWeights).toHaveLength(n);
      expect(result.averageEntropies).toHaveLength(n);

      for (const headRes of result.heads) {
        expect(headRes.weights).toHaveLength(n);
        for (let i = 0; i < n; i++) {
          const row = headRes.weights[i];
          expect(row).toHaveLength(n);
          let rowSum = 0;
          for (let j = 0; j < n; j++) {
            expect(Number.isFinite(row[j])).toBe(true);
            expect(row[j]).toBeGreaterThanOrEqual(0);
            expect(row[j]).toBeLessThanOrEqual(1);
            rowSum += row[j];
          }
          expect(rowSum).toBeCloseTo(1, 5);
          expect(Number.isFinite(headRes.entropies[i])).toBe(true);
          expect(headRes.entropies[i]).toBeGreaterThanOrEqual(0);
        }
      }

      for (let i = 0; i < n; i++) {
        const avgRowSum = result.averageWeights[i].reduce((sum, val) => sum + val, 0);
        expect(avgRowSum).toBeCloseTo(1, 5);
      }
    }
  });

  it('zeroes every upper-triangular attention cell j > i when causalMask is true', () => {
    for (const preset of ATTENTION_PRESETS) {
      const result = computeMultiHeadAttention({
        ...DEFAULT_ATTENTION_CONFIG,
        text: preset.text,
        causalMask: true,
      });
      const n = result.tokens.length;

      for (const headRes of result.heads) {
        for (let i = 0; i < n; i++) {
          for (let j = i + 1; j < n; j++) {
            expect(headRes.weights[i][j]).toBe(0);
          }
          const rowSum = headRes.weights[i].reduce((sum, val) => sum + val, 0);
          expect(rowSum).toBeCloseTo(1, 5);
        }
      }

      for (let i = 0; i < n; i++) {
        for (let j = i + 1; j < n; j++) {
          expect(result.averageWeights[i][j]).toBe(0);
        }
      }
    }
  });

  it('increases Shannon entropy monotonically as temperature rises from 0.25 -> 0.9 -> 2.5', () => {
    const base = {
      ...DEFAULT_ATTENTION_CONFIG,
      text: 'The robot picked up the heavy crate because it was fragile',
      causalMask: false,
    };

    const low = computeMultiHeadAttention({ ...base, temperature: 0.25 });
    const mid = computeMultiHeadAttention({ ...base, temperature: 0.9 });
    const high = computeMultiHeadAttention({ ...base, temperature: 2.5 });

    const eLow = meanEntropy(low.averageEntropies);
    const eMid = meanEntropy(mid.averageEntropies);
    const eHigh = meanEntropy(high.averageEntropies);

    expect(eLow).toBeLessThan(eMid);
    expect(eMid).toBeLessThan(eHigh);

    for (let h = 0; h < ATTENTION_HEADS.length; h++) {
      const hLow = meanEntropy(low.heads[h].entropies);
      const hMid = meanEntropy(mid.heads[h].entropies);
      const hHigh = meanEntropy(high.heads[h].entropies);
      expect(hLow).toBeLessThan(hMid);
      expect(hMid).toBeLessThan(hHigh);
    }
  });

  it('hand-crafted cue features flip Head 0 between "crate" (fragile) and "robot" (tripped)', () => {
    const fragile = computeMultiHeadAttention({
      ...DEFAULT_ATTENTION_CONFIG,
      text: 'The robot picked up the heavy crate because it was fragile',
      causalMask: false,
      temperature: 0.7,
    });
    const fRobotIdx = fragile.tokens.indexOf('robot');
    const fCrateIdx = fragile.tokens.indexOf('crate');
    const fItIdx = fragile.tokens.indexOf('it');
    expect(fRobotIdx).toBeGreaterThanOrEqual(0);
    expect(fCrateIdx).toBeGreaterThanOrEqual(0);
    expect(fItIdx).toBeGreaterThanOrEqual(0);

    const fragileWeights = fragile.heads[0].weights[fItIdx];
    expect(fragileWeights[fCrateIdx]).toBeGreaterThan(fragileWeights[fRobotIdx]);

    const tripped = computeMultiHeadAttention({
      ...DEFAULT_ATTENTION_CONFIG,
      text: 'The robot dropped the heavy crate because it tripped',
      causalMask: false,
      temperature: 0.7,
    });
    const tRobotIdx = tripped.tokens.indexOf('robot');
    const tCrateIdx = tripped.tokens.indexOf('crate');
    const tItIdx = tripped.tokens.indexOf('it');
    expect(tRobotIdx).toBeGreaterThanOrEqual(0);
    expect(tCrateIdx).toBeGreaterThanOrEqual(0);
    expect(tItIdx).toBeGreaterThanOrEqual(0);

    const trippedWeights = tripped.heads[0].weights[tItIdx];
    expect(trippedWeights[tRobotIdx]).toBeGreaterThan(trippedWeights[tCrateIdx]);
  });

  it('handles empty text, punctuation, extreme temperatures, and >24-token sentences safely', () => {
    expect(tokenizeSentence('').length).toBeGreaterThan(0);
    expect(tokenizeSentence('   \t\n  ').length).toBeGreaterThan(0);

    const longSentence = new Array(36).fill('token').join(' ');
    expect(tokenizeSentence(longSentence).length).toBeLessThanOrEqual(MAX_TOKENS);

    for (const input of ['', '   ', 'Hello, world! 2 + 2 = 4?', longSentence]) {
      const res = computeMultiHeadAttention({
        text: input,
        temperature: Number.NaN,
        causalMask: true,
        selectedHead: 'all',
        selectedTokenIndex: null,
      });
      expect(res.tokens.length).toBeLessThanOrEqual(MAX_TOKENS);
      for (const headRes of res.heads) {
        expect(headRes.weights.flat().every(Number.isFinite)).toBe(true);
        expect(headRes.scores.flat().every(Number.isFinite)).toBe(true);
        expect(headRes.entropies.every(Number.isFinite)).toBe(true);
      }
    }
  });
});
