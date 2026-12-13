import type { MlpConfig } from '../types/lab';

/**
 * One-click "story" setups for the Backprop Arena: each pins the dataset, capacity and optimizer
 * that make a classic training pathology (or a clean fit) visible after BACKPROP_STORY_EPOCHS.
 * Every blurb's claim is asserted in mlp-v2.test.ts.
 */
/** Epochs pre-trained when a story preset loads so its lesson is visible immediately (a few hundred milliseconds of compute). */
export const BACKPROP_STORY_EPOCHS = 240;

export interface BackpropStoryPreset {
  id: string;
  label: string;
  layers: string;
  blurb: string;
  patch: Partial<MlpConfig> & Pick<MlpConfig, 'hiddenLayers'>;
}

export const BACKPROP_STORY_PRESETS: BackpropStoryPreset[] = [
  {
    id: 'underfitting',
    label: 'Underfitting',
    layers: '[2]',
    blurb: 'Two neurons cannot bend the boundary: accuracy stalls around 60% on the spirals.',
    patch: { dataset: 'spiral', hiddenLayers: [2], activation: 'tanh', optimizer: 'adam', learningRate: 0.04, l2Reg: 0.0005, noise: 0.12 },
  },
  {
    id: 'clean-fit',
    label: 'Clean Fit',
    layers: '[8, 8]',
    blurb: 'Right-sized capacity: a smooth boundary that follows both spiral arms.',
    patch: { dataset: 'spiral', hiddenLayers: [8, 8], activation: 'tanh', optimizer: 'adam', learningRate: 0.04, l2Reg: 0.0005, noise: 0.12 },
  },
  {
    id: 'overfitting',
    label: 'Overfitting',
    layers: '[16, 16]',
    blurb: 'Big net, noisy moons, zero L2: the boundary snakes around stray points, fitting the training set far better than fresh samples (about 95% vs 80%).',
    patch: { dataset: 'moons', hiddenLayers: [16, 16], activation: 'tanh', optimizer: 'adam', learningRate: 0.06, l2Reg: 0, noise: 0.55 },
  },
  {
    id: 'deep-tanh',
    label: 'Deep Tanh',
    layers: '[8, 8, 8]',
    blurb: 'Three saturating tanh layers on plain SGD: the loss still falls, but the gradient bars shrink toward the input.',
    patch: { dataset: 'xor', hiddenLayers: [8, 8, 8], activation: 'tanh', optimizer: 'sgd', learningRate: 0.05, l2Reg: 0.0005, noise: 0.12 },
  },
];
