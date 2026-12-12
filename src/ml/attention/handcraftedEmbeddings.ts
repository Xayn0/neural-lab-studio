/**
 * HAND-CRAFTED, INTERPRETABLE FEATURES — NOT LEARNED WEIGHTS.
 *
 * This module manufactures the token embeddings X and the per-head Q/K projection matrices used
 * by the Attention Lab's default "hand-crafted" mode. Every number here was chosen by hand so
 * that the attention patterns are easy to read; none of it was trained on data, and it is not
 * an approximation of any real language model.
 *
 * How the 16-dimensional embedding of a token is built:
 *  - dims 0..3  : word-list lookups (handcraftedLexicon.ts) — animate entity, inanimate entity,
 *                 pronoun, and a "predicate cue" (+1 for words like "tripped", −1 for words like
 *                 "fragile").
 *  - dims 4..7  : more word-list / suffix heuristics — action verb, modifier, function word,
 *                 concept salience.
 *  - dims 8..11 : sinusoidal positional encoding at two frequencies.
 *  - dims 12..15: a deterministic hash of the token's characters (gives unknown words a
 *                 distinct, but meaningless, signature).
 *
 * `applyContextualCuePropagation` then copies nearby predicate cues onto pronouns. This rule is
 * what makes "it" look animate in "...because it tripped" and inanimate in "...because it was
 * fragile". In a real Transformer that information would have to be moved by earlier attention
 * layers; here it is injected by a hand-written rule *before* attention runs.
 *
 * The four heads' W_Q / W_K matrices (handcraftedHeads.ts) are sparse hand-set couplings
 * between those feature dimensions (e.g. Head 0 couples "pronoun + agent cue" queries to
 * "animate" keys).
 *
 * What IS genuine: given X, W_Q and W_K, the scores, causal mask, softmax, temperature and
 * entropies are computed exactly (scaledDotProduct.ts). The Winograd "flip" is a consequence of
 * the word lists and the cue rule above, not something a model learned.
 */
import type { Matrix } from './scaledDotProduct';
import {
  ACTION_VERBS_AND_OPS,
  AGENT_PREDICATE_CUES,
  ANIMATE_ENTITIES,
  AUXILIARY_VERBS,
  CLAUSE_BOUNDARIES,
  CONCEPT_ANCHORS,
  FUNCTION_WORDS,
  INANIMATE_ENTITIES,
  MODIFIERS,
  OBJECT_PREDICATE_CUES,
  PRONOUNS,
  PUNCTUATION_PATTERN,
} from './handcraftedLexicon';

/** Width of the hand-crafted embedding. */
export const D_MODEL = 16;
/** Width of each hand-crafted head's query/key space. */
export const D_HEAD = 8;

// Sinusoidal frequencies chosen so cos(w*(i-j)) peaks cleanly on local neighbors across N <= 24.
export const POS_FREQ_0 = Math.PI / 26;
export const POS_FREQ_1 = Math.PI / 13;

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

/** Deterministic 32-bit FNV-1a hash. */
function hashString(input: string, seed: number): number {
  let hash = seed >>> 0;
  for (let i = 0; i < input.length; i++) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

/**
 * Normalised 4D hash of a token's characters and bigrams. Deterministic but carries no meaning;
 * it only keeps unknown words from collapsing onto the same embedding.
 */
function characterSemanticFeatures(lower: string): [number, number, number, number] {
  const raw: [number, number, number, number] = [0, 0, 0, 0];
  const seeds = [2166136261, 2654435761, 1597334677, 374761393];

  for (let d = 0; d < 4; d++) {
    const whole = (hashString(lower, seeds[d]) / 0xffffffff) * 2 - 1;
    let ngramSum = 0;
    const ngramCount = Math.max(1, lower.length - 1);
    for (let i = 0; i < ngramCount; i++) {
      const gram = lower.slice(i, i + 2);
      ngramSum += (hashString(gram, seeds[d] ^ ((i + 1) * 97)) / 0xffffffff) * 2 - 1;
    }
    raw[d] = 0.65 * whole + 0.35 * (ngramSum / ngramCount);
  }

  const norm = Math.hypot(raw[0], raw[1], raw[2], raw[3]) || 1;
  return [raw[0] / norm, raw[1] / norm, raw[2] / norm, raw[3] / norm];
}

/**
 * Builds the base dModel=16 embedding per token:
 *  - dims 0..3: animate entity, inanimate entity, pronoun, predicate polarity cue (+agent / -object)
 *  - dims 4..7: action/operator verb, modifier, function/punctuation, global concept salience
 *  - dims 8..11: sinusoidal positional encoding (2 frequencies: sin0, cos0, sin1, cos1)
 *  - dims 12..15: deterministic 4D character-hash semantic features
 */
function buildBaseEmbeddings(tokens: string[]): Matrix {
  return tokens.map((token, pos) => {
    const lower = token.toLowerCase();
    const isPunct = PUNCTUATION_PATTERN.test(token);
    const isFunction = isPunct || FUNCTION_WORDS.has(lower);
    const isPronoun = PRONOUNS.has(lower);

    let animate = ANIMATE_ENTITIES.has(lower) ? 1.0 : 0.0;
    let inanimate = INANIMATE_ENTITIES.has(lower) ? 1.0 : 0.0;
    const pronoun = isPronoun ? 1.0 : 0.0;

    let cue = 0.0;
    if (AGENT_PREDICATE_CUES.has(lower)) cue += 1.0;
    if (OBJECT_PREDICATE_CUES.has(lower)) cue -= 1.0;

    let verb = 0.0;
    if (ACTION_VERBS_AND_OPS.has(lower)) {
      verb = 1.0;
    } else if (AUXILIARY_VERBS.has(lower)) {
      verb = 0.35;
    } else if (!isFunction && !isPronoun && lower.length >= 4 && /(ed|ing|izes|ize|ate|ates)$/.test(lower)) {
      verb = 0.75;
    }

    let modifier = MODIFIERS.has(lower) ? 1.0 : 0.0;
    if (
      modifier === 0 &&
      !isFunction &&
      !isPronoun &&
      lower.length >= 4 &&
      /(ly|al|ive|ous|ic|ful|less|able|ible)$/.test(lower)
    ) {
      modifier = 0.7;
    }

    const funcScore = isFunction ? 1.0 : AUXILIARY_VERBS.has(lower) ? 0.45 : 0.0;

    let salience = 0.0;
    if (CONCEPT_ANCHORS.has(lower)) {
      salience = 1.0;
    } else if (!isFunction && !isPronoun && !AUXILIARY_VERBS.has(lower)) {
      // Generalize salience to arbitrary user content words based on length and capitalization.
      const lengthFactor = clamp((lower.length - 2) / 7, 0.2, 0.85);
      const capsBonus = pos > 0 && /^[A-Z]/.test(token) ? 0.2 : 0.0;
      salience = clamp(lengthFactor + capsBonus, 0.2, 0.95);
      if (animate === 0 && inanimate === 0 && verb < 0.5 && modifier < 0.5) {
        // Treat unknown content nouns as mild general entities so custom sentences have active entity heads.
        inanimate = 0.45;
      }
    }

    // Ensure known entities without explicit anchor listing still carry strong concept salience.
    if (salience < 0.75 && (animate >= 0.8 || inanimate >= 0.8)) {
      salience = 0.82;
    }

    // Subtle differentiation when a token is both technical anchor and animate/inanimate.
    if (lower === 'backpropagation') {
      animate = 0.7;
      inanimate = 0.35;
    }

    const sin0 = Math.sin(POS_FREQ_0 * pos);
    const cos0 = Math.cos(POS_FREQ_0 * pos);
    const sin1 = Math.sin(POS_FREQ_1 * pos);
    const cos1 = Math.cos(POS_FREQ_1 * pos);

    const [h0, h1, h2, h3] = characterSemanticFeatures(lower);

    return [
      animate,
      inanimate,
      pronoun,
      cue,
      verb,
      modifier,
      funcScore,
      salience,
      sin0,
      cos0,
      sin1,
      cos1,
      h0,
      h1,
      h2,
      h3,
    ];
  });
}

/**
 * Hand-written rule (not attention, not learned): copies predicate-cue values (dim 3) from
 * nearby tokens onto pronouns, weighting same-clause words after the pronoun most heavily.
 * This is what makes Head 0 prefer "crate" after "fragile" and "robot" after "tripped".
 * Under causalMask=true it ignores future tokens, so no information leaks backwards.
 */
function applyContextualCuePropagation(
  tokens: string[],
  baseEmbeddings: number[][],
  causalMask: boolean,
): number[][] {
  const n = tokens.length;
  const clauseIds = new Array<number>(n);
  let currentClause = 0;

  for (let i = 0; i < n; i++) {
    const lower = tokens[i].toLowerCase();
    if (i > 0 && CLAUSE_BOUNDARIES.has(lower)) {
      currentClause += 1;
    }
    clauseIds[i] = currentClause;
  }

  return baseEmbeddings.map((vec, i) => {
    const next = vec.slice();
    const isPronoun = vec[2] > 0.5;

    let cueSum = 0;
    let cueMass = 0;

    for (let j = 0; j < n; j++) {
      if (j === i) continue;
      if (causalMask && j > i) continue;

      const neighborCue = baseEmbeddings[j][3];
      if (neighborCue === 0) continue;

      let weight = Math.exp(-Math.abs(j - i) / 2.0);
      if (clauseIds[j] !== clauseIds[i]) {
        weight *= 0.08;
      } else if (isPronoun && j > i) {
        // Post-pronoun predicate within the same clause carries the primary disambiguating signal.
        weight *= 2.6;
      }

      cueSum += weight * neighborCue;
      cueMass += weight * Math.abs(neighborCue);
    }

    const propagatedCue = cueSum / (cueMass + 0.25);
    const blend = isPronoun ? 1.0 : 0.25;
    next[3] = clamp(vec[3] + blend * propagatedCue, -1.25, 1.25);

    return next;
  });
}

/**
 * Hand-crafted embedding matrix X (n × D_MODEL) for a token sequence, including the
 * cue-propagation rule. `causalMask` stops the rule from copying cues from future tokens.
 */
export function buildHandcraftedEmbeddings(tokens: string[], causalMask: boolean): Matrix {
  return applyContextualCuePropagation(tokens, buildBaseEmbeddings(tokens), causalMask);
}
