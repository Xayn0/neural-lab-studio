import type { AttentionHeadMeta, AttentionPreset } from '../../types/lab';

/**
 * Example sentences for the sentence-mode attention lab. Each note describes what the
 * hand-crafted features actually produce for the highlighted token (checked in
 * attention-presets.test.ts), including the presets where they fall short.
 */
export const ATTENTION_PRESETS: AttentionPreset[] = [
  {
    id: 'winograd-fragile',
    title: 'Winograd · Crate (it → crate)',
    category: 'winograd',
    text: 'The robot picked up the heavy crate because it was fragile',
    highlightToken: 'it',
    note:
      'Head 0 puts most of "it" onto "crate". This is by construction: "fragile" is on a hand-written object-cue list and a cue-propagation rule copies it onto "it" before attention runs.',
  },
  {
    id: 'winograd-tripped',
    title: 'Winograd · Robot (it → robot)',
    category: 'winograd',
    text: 'The robot dropped the heavy crate because it tripped',
    highlightToken: 'it',
    note:
      '"tripped" is on the agent-cue list, so the same rule flips Head 0 onto "robot". Replace it with a word the lists do not contain (e.g. "purple") and Head 0 loses its clear preference.',
  },
  {
    id: 'transformer-paper',
    title: 'Transformer Paper',
    category: 'ai',
    text: 'Attention is all you need for parallel sequence modeling',
    highlightToken: 'Attention',
    note:
      'Head 3 (concept salience) spreads over "Attention", "modeling", "parallel" and "sequence", the words on the hand-written concept list.',
  },
  {
    id: 'backprop-flow',
    title: 'Backpropagation Flow',
    category: 'ai',
    text: 'Backpropagation sends error gradients backward through deep layers',
    highlightToken: 'gradients',
    note:
      'From "gradients", Head 2 (hand-set verb-noun coupling) attends almost entirely to the verb "sends"; Head 3 spreads over the listed concept nouns.',
  },
  {
    id: 'physics-walker',
    title: 'Robotics Control',
    category: 'physics',
    text: 'Torque at the knee joint stabilizes the bipedal robot',
    highlightToken: 'Torque',
    note:
      'Head 2 links "Torque" to the verb "stabilizes"; Head 0 groups the listed physical nouns "Torque", "knee" and "joint". Toggle the causal mask to hide future tokens.',
  },
  {
    id: 'code-attn',
    title: 'Scaled Dot-Product',
    category: 'code',
    text: 'softmax of Q times K transpose divided by sqrt dk',
    highlightToken: 'softmax',
    note:
      'Head 2 couples "softmax" to the other listed operator "sqrt"; the remaining heads spread almost evenly over the operands.',
  },
  {
    id: 'python-bug-trace',
    title: 'Python Bug Tracing',
    category: 'code',
    text: 'loop index i reaches len(xs) so xs(i) raises IndexError',
    highlightToken: 'raises',
    note:
      '"raises" is on no word list, so its features come mostly from position and a character hash: every head is diffuse (compare the entropy readout). Linking it to "xs" and "i" is something a trained model would have to learn.',
  },
  {
    id: 'negation-scope',
    title: 'Negation Scope',
    category: 'language',
    text: 'She did not say that he was happy about the result',
    highlightToken: 'not',
    note:
      'No head models negation scope. The word lists have no notion of it, so attention from "not" is spread almost evenly across the sentence.',
  },
  {
    id: 'garden-path',
    title: 'Garden-Path Sentence',
    category: 'language',
    text: 'The horse raced past the barn fell',
    highlightToken: 'fell',
    note:
      'A limitation on display: no hand-crafted head reattaches "fell" to "horse". Head 2 picks the nearest verb, "raced", instead.',
  },
  {
    id: 'multi-hop-logic',
    title: 'Multi-Hop Logic',
    category: 'logic',
    text: 'Alice is taller than Bob and Bob is taller than Carol so Alice is taller than Carol',
    highlightToken: 'Carol',
    note:
      'Attention from the final "Carol" is spread over the names and repeated words. A single attention layer over surface features cannot chain two premises.',
  },
  {
    id: 'math-chain-of-thought',
    title: 'Math Chain-of-Thought',
    category: 'math',
    text: 'Step one: 3 times 4 is 12; step two: 12 plus 5 is 17',
    highlightToken: '17',
    note:
      'Digits carry no numeric meaning in these features, so "17" does not single out "12" or "plus"; attention stays close to uniform.',
  },
  {
    id: 'translation-alignment',
    title: 'Translation Alignment',
    category: 'language',
    text: 'The black cat sleeps = Le chat noir dort',
    highlightToken: 'chat',
    note:
      'Head 3 ranks "cat" first only because "cat" is on the animate-entity list; the features contain no French, and "noir" is not aligned with "black".',
  },
];

/**
 * Metadata for the four hand-set heads in handcraftedHeads.ts.
 */
export const ATTENTION_HEADS: AttentionHeadMeta[] = [
  {
    index: 0,
    name: 'Pronoun & Coreference',
    color: '#22d3ee',
    description:
      'Hand-set to match pronouns, carrying a propagated agent/object cue, against the animate/inanimate word-list features.',
  },
  {
    index: 1,
    name: 'Local Syntax & Position',
    color: '#a78bfa',
    description:
      'Hand-set rotation of the sinusoidal position features so tokens favour their neighbours, plus modifier-noun couplings.',
  },
  {
    index: 2,
    name: 'Action → Object Binding',
    color: '#fbbf24',
    description:
      'Hand-set coupling between verb/operator features and entity/concept features, in both directions.',
  },
  {
    index: 3,
    name: 'Global Concept Anchor',
    color: '#34d399',
    description:
      'Hand-set to send attention towards tokens with a high concept-salience feature and away from function words.',
  },
];
