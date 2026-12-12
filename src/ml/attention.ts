import {
  DEFAULT_ATTENTION_CONFIG,
  type AttentionConfig,
  type AttentionHeadMeta,
  type AttentionHeadResult,
  type AttentionPreset,
  type AttentionResult,
} from '../types/lab';

export const D_MODEL = 16;
export const D_HEAD = 8;
export const MAX_TOKENS = 24;
export const MIN_TEMPERATURE = 0.1;
export const MAX_TEMPERATURE = 3.0;

const CAUSAL_MASK_SCORE = -1e9;
const ENTROPY_EPSILON = 1e-12;
const TOKEN_PATTERN = /[\w']+|[.,!?;:()\-+*/=]/g;

/**
 * Curated prompts showcasing Winograd coreference shifts, Transformer concepts,
 * backpropagation flow, robotics control, and scaled dot-product notation.
 */
export const ATTENTION_PRESETS: AttentionPreset[] = [
  {
    id: 'winograd-fragile',
    title: 'Winograd · Crate (it → crate)',
    category: 'winograd',
    text: 'The robot picked up the heavy crate because it was fragile',
    highlightToken: 'it',
    note: 'Adjust context word to "fragile" — Head 0 shifts pronoun focus onto "crate".',
  },
  {
    id: 'winograd-tripped',
    title: 'Winograd · Robot (it → robot)',
    category: 'winograd',
    text: 'The robot dropped the heavy crate because it tripped',
    highlightToken: 'it',
    note: 'Change "fragile" to "tripped" — Head 0 flips coreference onto "robot"!',
  },
  {
    id: 'transformer-paper',
    title: 'Transformer Paper',
    category: 'ai',
    text: 'Attention is all you need for parallel sequence modeling',
    highlightToken: 'Attention',
    note: 'Head 3 anchors "Attention", "sequence", and "modeling" globally while Head 1 tracks local phrase syntax.',
  },
  {
    id: 'backprop-flow',
    title: 'Backpropagation Flow',
    category: 'ai',
    text: 'Backpropagation sends error gradients backward through deep layers',
    highlightToken: 'gradients',
    note: 'Head 2 binds action verb "sends" to "Backpropagation" and "gradients" as error flows through "layers".',
  },
  {
    id: 'physics-walker',
    title: 'Robotics Control',
    category: 'physics',
    text: 'Torque at the knee joint stabilizes the bipedal robot',
    highlightToken: 'Torque',
    note: 'Head 2 links "stabilizes" to physical "Torque", "joint", and "robot"; toggle causal mask to hide future tokens.',
  },
  {
    id: 'code-attn',
    title: 'Scaled Dot-Product',
    category: 'code',
    text: 'softmax of Q times K transpose divided by sqrt dk',
    highlightToken: 'softmax',
    note: 'Inspect how mathematical operators ("softmax", "times", "divided") bind to tensor operands "Q", "K", and "dk".',
  },
  {
    id: 'python-bug-trace',
    title: 'Python Bug Tracing',
    category: 'code',
    text: 'loop index i reaches len(xs) so xs(i) raises IndexError',
    highlightToken: 'raises',
    note: 'Trace the crash: "raises" should bind back to the offending access "xs", the index "i", and the bound "len".',
  },
  {
    id: 'negation-scope',
    title: 'Negation Scope',
    category: 'language',
    text: 'She did not say that he was happy about the result',
    highlightToken: 'not',
    note: 'Where does "not" reach? Compare how attention from "not" covers the verb "say" versus the embedded clause "happy".',
  },
  {
    id: 'garden-path',
    title: 'Garden-Path Sentence',
    category: 'language',
    text: 'The horse raced past the barn fell',
    highlightToken: 'fell',
    note: 'A classic parse trap: "fell" must reattach to "horse" across "raced past the barn", forcing a long-range dependency.',
  },
  {
    id: 'multi-hop-logic',
    title: 'Multi-Hop Logic',
    category: 'logic',
    text: 'Alice is taller than Bob and Bob is taller than Carol so Alice is taller than Carol',
    highlightToken: 'Carol',
    note: 'Two premises, one conclusion: the final "Carol" should hop through "Bob" back to "Alice" to close the chain.',
  },
  {
    id: 'math-chain-of-thought',
    title: 'Math Chain-of-Thought',
    category: 'math',
    text: 'Step one: 3 times 4 is 12; step two: 12 plus 5 is 17',
    highlightToken: '17',
    note: 'Follow the reasoning chain: the answer "17" leans on the intermediate "12" and the operator "plus".',
  },
  {
    id: 'translation-alignment',
    title: 'Translation Alignment',
    category: 'language',
    text: 'The black cat sleeps = Le chat noir dort',
    highlightToken: 'chat',
    note: 'Cross-lingual alignment: French "chat" should light up its English twin "cat" while "noir" aligns with "black".',
  },
];

/**
 * Four interpretable attention heads with distinct Q/K projection subspaces.
 */
export const ATTENTION_HEADS: AttentionHeadMeta[] = [
  {
    index: 0,
    name: 'Pronoun & Coreference',
    color: '#22d3ee',
    description:
      'Resolves pronouns like "it" onto their matching animate agent or inanimate object using contextual predicate cues.',
  },
  {
    index: 1,
    name: 'Local Syntax & Position',
    color: '#a78bfa',
    description:
      'Tracks immediate token proximity, modifiers, and local phrase structure through sinusoidal positional encoding.',
  },
  {
    index: 2,
    name: 'Action → Object Binding',
    color: '#fbbf24',
    description:
      'Binds verbs and mathematical operators to their governing agents and physical or conceptual targets.',
  },
  {
    index: 3,
    name: 'Global Concept Anchor',
    color: '#34d399',
    description:
      'Routes global attention onto high-salience technical nouns, entities, and topic anchors across the sequence.',
  },
];

const ANIMATE_ENTITIES = new Set([
  'robot',
  'robots',
  'agent',
  'agents',
  'walker',
  'human',
  'person',
  'engineer',
  'scientist',
  'researcher',
  'student',
  'teacher',
  'doctor',
  'driver',
  'pilot',
  'player',
  'user',
  'cat',
  'dog',
  'bird',
  'child',
  'worker',
  'assistant',
  'controller',
  'model',
  'models',
  'network',
  'networks',
  'backpropagation',
  'transformer',
  'optimizer',
  'algorithm',
]);

const INANIMATE_ENTITIES = new Set([
  'crate',
  'crates',
  'box',
  'boxes',
  'package',
  'glass',
  'bottle',
  'trophy',
  'suitcase',
  'bag',
  'table',
  'chair',
  'ball',
  'object',
  'objects',
  'item',
  'tool',
  'device',
  'sensor',
  'joint',
  'knee',
  'torque',
  'force',
  'energy',
  'gradients',
  'gradient',
  'error',
  'layers',
  'layer',
  'weights',
  'matrix',
  'vector',
  'tensor',
  'features',
  'feature',
  'sequence',
  'attention',
  'tokens',
  'token',
  'softmax',
  'sqrt',
  'dk',
  'q',
  'k',
  'v',
  'query',
  'key',
  'value',
  'code',
  'function',
  'data',
  'signal',
  'loss',
  'boundary',
]);

const PRONOUNS = new Set([
  'it',
  'its',
  'itself',
  'they',
  'them',
  'their',
  'theirs',
  'themselves',
  'he',
  'him',
  'his',
  'himself',
  'she',
  'her',
  'hers',
  'herself',
  'this',
  'that',
  'these',
  'those',
  'which',
  'who',
  'whom',
  'whose',
  'you',
  'your',
  'we',
  'us',
  'our',
]);

const AGENT_PREDICATE_CUES = new Set([
  'tripped',
  'stumbled',
  'slipped',
  'fell',
  'ran',
  'walked',
  'moved',
  'jumped',
  'picked',
  'lifted',
  'carried',
  'held',
  'pushed',
  'pulled',
  'stabilizes',
  'stabilized',
  'balanced',
  'learn',
  'learns',
  'learned',
  'decided',
  'tried',
  'failed',
  'tired',
  'clumsy',
  'strong',
  'smart',
  'clever',
  'careful',
  'awake',
  'hungry',
  'happy',
  'angry',
  'afraid',
  'need',
  'needs',
  'needed',
  'wanted',
  'saw',
  'heard',
  'built',
  'designed',
  'trained',
  'predicted',
  'sends',
  'send',
  'sent',
  'computes',
  'computed',
]);

const OBJECT_PREDICATE_CUES = new Set([
  'fragile',
  'delicate',
  'brittle',
  'heavy',
  'light',
  'broken',
  'broke',
  'cracked',
  'shattered',
  'smashed',
  'damaged',
  'empty',
  'full',
  'hollow',
  'solid',
  'sharp',
  'smooth',
  'rough',
  'slippery',
  'wet',
  'dry',
  'hot',
  'cold',
  'warm',
  'small',
  'large',
  'big',
  'tiny',
  'huge',
  'wide',
  'narrow',
  'tall',
  'short',
  'long',
  'expensive',
  'cheap',
  'valuable',
  'precious',
  'locked',
  'sealed',
  'open',
  'closed',
  'fit',
  'fits',
  'fitted',
  'stuck',
  'loose',
  'tight',
  'dense',
  'sparse',
  'flat',
  'curved',
]);

const ACTION_VERBS_AND_OPS = new Set([
  'picked',
  'pick',
  'dropped',
  'drop',
  'tripped',
  'trip',
  'need',
  'needs',
  'needed',
  'sends',
  'send',
  'sent',
  'stabilizes',
  'stabilize',
  'stabilized',
  'learn',
  'learns',
  'learned',
  'modeling',
  'compute',
  'computes',
  'multiply',
  'times',
  'divided',
  'divide',
  'transpose',
  'softmax',
  'sqrt',
  'attend',
  'attends',
  'propagate',
  'propagates',
  'update',
  'updates',
  'optimize',
  'optimizes',
  'transform',
  'transforms',
  'encode',
  'decode',
  'map',
  'maps',
  'bind',
  'binds',
  'shift',
  'shifts',
  'flow',
  'flows',
  'scale',
  'scales',
  'normalize',
  'normalizes',
]);

const AUXILIARY_VERBS = new Set(['is', 'was', 'are', 'were', 'be', 'been', 'being', 'has', 'have', 'had']);

const MODIFIERS = new Set([
  'heavy',
  'fragile',
  'deep',
  'parallel',
  'bipedal',
  'backward',
  'forward',
  'hierarchical',
  'visual',
  'fast',
  'slow',
  'local',
  'global',
  'scaled',
  'all',
  'every',
  'many',
  'few',
  'some',
  'more',
  'most',
  'very',
  'quite',
  'too',
  'error',
  'knee',
  'neural',
  'multi',
  'self',
  'causal',
  'strong',
  'weak',
  'large',
  'small',
  'delicate',
  'broken',
  'high',
  'low',
]);

const FUNCTION_WORDS = new Set([
  'the',
  'a',
  'an',
  'of',
  'in',
  'on',
  'at',
  'to',
  'for',
  'by',
  'with',
  'from',
  'through',
  'up',
  'down',
  'into',
  'onto',
  'over',
  'under',
  'because',
  'since',
  'while',
  'when',
  'if',
  'then',
  'and',
  'or',
  'but',
  'nor',
  'yet',
  'so',
  'as',
  'than',
]);

const CLAUSE_BOUNDARIES = new Set([
  'because',
  'since',
  'although',
  'though',
  'while',
  'when',
  'whereas',
  'if',
  'but',
  ',',
  ';',
  '.',
  '!',
  '?',
  ':',
]);

const CONCEPT_ANCHORS = new Set([
  'attention',
  'transformer',
  'sequence',
  'modeling',
  'parallel',
  'backpropagation',
  'gradients',
  'gradient',
  'error',
  'layers',
  'torque',
  'knee',
  'joint',
  'bipedal',
  'robot',
  'crate',
  'softmax',
  'q',
  'k',
  'v',
  'transpose',
  'sqrt',
  'dk',
  'neural',
  'networks',
  'hierarchical',
  'visual',
  'features',
  'entropy',
  'causal',
  'dot',
  'product',
  'matrix',
  'vector',
  'embedding',
  'embeddings',
  'loss',
  'optimizer',
  'adam',
  'sgd',
]);

const PUNCTUATION_PATTERN = /^[.,!?;:()\-+*/=]$/;

// Sinusoidal frequencies chosen so cos(w*(i-j)) peaks cleanly on local neighbors across N <= 24.
const POS_FREQ_0 = Math.PI / 26;
const POS_FREQ_1 = Math.PI / 13;

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

/**
 * Deterministic 32-bit FNV-1a hash for arbitrary token character-signature features.
 */
function hashString(input: string, seed: number): number {
  let hash = seed >>> 0;
  for (let i = 0; i < input.length; i++) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

/**
 * Generates a normalized 4D deterministic semantic signature from token characters & bigrams.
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
 * Tokenizes a prompt into words and punctuation, capping at 24 tokens and falling back safely on empty input.
 */
export function tokenizeSentence(text: string): string[] {
  const matched = text.match(TOKEN_PATTERN);
  if (matched && matched.length > 0) {
    return matched.slice(0, MAX_TOKENS);
  }
  const fallback = DEFAULT_ATTENTION_CONFIG.text.match(TOKEN_PATTERN);
  if (fallback && fallback.length > 0) {
    return fallback.slice(0, MAX_TOKENS);
  }
  return ['Attention'];
}

/**
 * Builds the base dModel=16 embedding per token:
 *  - dims 0..3: animate entity, inanimate entity, pronoun, predicate polarity cue (+agent / -object)
 *  - dims 4..7: action/operator verb, modifier, function/punctuation, global concept salience
 *  - dims 8..11: sinusoidal positional encoding (2 frequencies: sin0, cos0, sin1, cos1)
 *  - dims 12..15: deterministic 4D character-hash semantic features
 */
function buildBaseEmbeddings(tokens: string[]): number[][] {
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
 * 1-step contextual cue propagation layer (respecting causalMask when enabled).
 * Propagates local clause predicate polarity cues (dim 3) onto pronouns so bidirectional
 * attention resolves Winograd coreference shifts ("fragile" -> crate, "tripped" -> robot),
 * while strictly blocking future token leakage under causalMask=true.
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

type Matrix = number[][];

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

interface HeadProjection {
  wq: Matrix;
  wk: Matrix;
}

/**
 * Explicit dModel (16) x dHead (8) Q/K projection matrices for each of the 4 heads.
 */
function createHeadProjections(): HeadProjection[] {
  // Slight -1 position rotation for Head 1 so tokens attend strongly to immediate neighbors (i-1, i, i+1).
  const c0 = Math.cos(-POS_FREQ_0);
  const s0 = Math.sin(-POS_FREQ_0);
  const c1 = Math.cos(-POS_FREQ_1);
  const s1 = Math.sin(-POS_FREQ_1);

  // Head 0: Pronoun & Coreference
  // Matches pronouns (enriched with contextual predicate polarity in dim 3) to animate (dim 0) vs inanimate (dim 1) entities.
  const head0: HeadProjection = {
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
  const head1: HeadProjection = {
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
  const head2: HeadProjection = {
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
  const head3: HeadProjection = {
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

const HEAD_PROJECTIONS: HeadProjection[] = createHeadProjections();

function projectEmbeddings(embeddings: Matrix, weightMatrix: Matrix): Matrix {
  const n = embeddings.length;
  const out: Matrix = Array.from({ length: n }, () => new Array<number>(D_HEAD).fill(0));

  for (let i = 0; i < n; i++) {
    const row = embeddings[i];
    const target = out[i];
    for (let k = 0; k < D_MODEL; k++) {
      const val = row[k];
      if (val === 0) continue;
      const wRow = weightMatrix[k];
      for (let d = 0; d < D_HEAD; d++) {
        target[d] += val * wRow[d];
      }
    }
  }

  return out;
}

function dotProduct(a: number[], b: number[]): number {
  let sum = 0;
  for (let d = 0; d < a.length; d++) {
    sum += a[d] * b[d];
  }
  return sum;
}

function computeRowEntropy(weightsRow: number[]): number {
  let entropy = 0;
  for (let j = 0; j < weightsRow.length; j++) {
    const w = weightsRow[j];
    if (w > 0) {
      entropy -= w * Math.log2(Math.max(w, ENTROPY_EPSILON));
    }
  }
  return Math.max(0, entropy);
}

/**
 * Computes genuine multi-head scaled dot-product self-attention:
 *   S_ij^(h) = (Q_i^(h) · K_j^(h)) / (tau * sqrt(d_k)) + M_ij^causal
 *   A_ij^(h) = softmax_j(S_ij^(h))
 */
export function computeMultiHeadAttention(config: AttentionConfig): AttentionResult {
  const tokens = tokenizeSentence(config.text);
  const n = tokens.length;
  const temperature = Number.isFinite(config.temperature)
    ? clamp(config.temperature, MIN_TEMPERATURE, MAX_TEMPERATURE)
    : DEFAULT_ATTENTION_CONFIG.temperature;
  const causalMask = Boolean(config.causalMask);

  const baseEmbeddings = buildBaseEmbeddings(tokens);
  const embeddings = applyContextualCuePropagation(tokens, baseEmbeddings, causalMask);
  const invScale = 1 / (temperature * Math.sqrt(D_HEAD));

  const heads: AttentionHeadResult[] = ATTENTION_HEADS.map((headMeta, headIdx) => {
    const { wq, wk } = HEAD_PROJECTIONS[headIdx];
    const queries = projectEmbeddings(embeddings, wq);
    const keys = projectEmbeddings(embeddings, wk);

    const scores: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
    const weights: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
    const entropies: number[] = new Array<number>(n).fill(0);

    for (let i = 0; i < n; i++) {
      const qRow = queries[i];
      const sRow = scores[i];
      const wRow = weights[i];
      let maxScore = -Infinity;

      for (let j = 0; j < n; j++) {
        if (causalMask && j > i) {
          sRow[j] = CAUSAL_MASK_SCORE;
        } else {
          const score = dotProduct(qRow, keys[j]) * invScale;
          sRow[j] = score;
          if (score > maxScore) {
            maxScore = score;
          }
        }
      }

      let expSum = 0;
      for (let j = 0; j < n; j++) {
        if (causalMask && j > i) {
          wRow[j] = 0;
        } else {
          const e = Math.exp(sRow[j] - maxScore);
          wRow[j] = e;
          expSum += e;
        }
      }

      const norm = expSum > 0 ? 1 / expSum : 1;
      for (let j = 0; j < n; j++) {
        wRow[j] = causalMask && j > i ? 0 : wRow[j] * norm;
      }

      entropies[i] = computeRowEntropy(wRow);
    }

    return {
      head: headMeta,
      scores,
      weights,
      entropies,
    };
  });

  const numHeads = heads.length;
  const averageWeights: number[][] = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (__, j) => {
      if (causalMask && j > i) return 0;
      let sum = 0;
      for (let h = 0; h < numHeads; h++) {
        sum += heads[h].weights[i][j];
      }
      return sum / numHeads;
    }),
  );

  const averageEntropies: number[] = Array.from({ length: n }, (_, i) => {
    let sum = 0;
    for (let h = 0; h < numHeads; h++) {
      sum += heads[h].entropies[i];
    }
    return Math.max(0, sum / numHeads);
  });

  return {
    tokens,
    heads,
    averageWeights,
    averageEntropies,
    dModel: D_MODEL,
    dHead: D_HEAD,
  };
}
