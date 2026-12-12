/**
 * Primary interactive laboratories in NeuralLab Studio.
 */
export type LabId =
  | 'backprop'
  | 'landscape'
  | 'attention'
  | 'convolution'
  | 'diffusion'
  | 'qlearning';

/**
 * 2D binary classification datasets for the Backprop & Decision Boundary Arena.
 */
export type DatasetId =
  | 'spiral'
  | 'rings'
  | 'xor'
  | 'moons'
  | 'checkerboard'
  | 'clusters'
  | 'sine'
  | 'custom';

/**
 * Differentiable hidden-layer activation functions.
 */
export type ActivationId = 'tanh' | 'relu' | 'leaky-relu' | 'swish' | 'gelu';

/**
 * Gradient-based optimization algorithms shared by Backprop Arena and 3D Loss Landscape.
 */
export type OptimizerId = 'sgd' | 'momentum' | 'nesterov' | 'rmsprop' | 'adam' | 'adamw';

/**
 * Single labeled 2D point normalized near [-1, 1] x [-1, 1].
 */
export interface DataPoint {
  x: number;
  y: number;
  label: 0 | 1;
}

/**
 * Configuration for the micro-autograd MLP Backprop engine.
 */
export interface MlpConfig {
  dataset: DatasetId;
  hiddenLayers: number[];
  activation: ActivationId;
  optimizer: OptimizerId;
  learningRate: number;
  l2Reg: number;
  noise: number;
  seed: number;
}

/**
 * Per-epoch scalar training telemetry recorded by BackpropMlp.
 */
export interface TrainingPoint {
  epoch: number;
  loss: number;
  accuracy: number;
  gradNorm: number;
}

/**
 * Full structural & gradient snapshot exported for live NN graph and edge rendering.
 */
export interface NetworkSnapshot {
  epoch: number;
  layerSizes: number[];
  weights: number[][][];
  biases: number[][];
  activations: number[][];
  weightGrads: number[][][];
  loss: number;
  accuracy: number;
  gradNorm: number;
}

/**
 * Default MLP configuration showcasing non-linear spiral learning with Adam.
 */
export const DEFAULT_MLP_CONFIG: MlpConfig = {
  dataset: 'spiral',
  hiddenLayers: [8, 8],
  activation: 'tanh',
  optimizer: 'adam',
  learningRate: 0.04,
  l2Reg: 0.0005,
  noise: 0.12,
  seed: 20261212,
};

/**
 * Analytical 3D optimization benchmark surfaces.
 */
export type LandscapeId =
  | 'saddle'
  | 'rosenbrock'
  | 'beale'
  | 'himmelblau'
  | 'rastrigin'
  | 'ackley'
  | 'styblinski'
  | 'double-well';

/**
 * Learning-rate schedules applied to every racer in the 3D Loss Race.
 */
export type LrScheduleId = 'constant' | 'cosine' | 'warmup-cosine';

/**
 * Mathematical metadata and default spawn point for each 3D loss landscape.
 */
export interface LandscapeMeta {
  id: LandscapeId;
  name: string;
  formula: string;
  tagline: string;
  domain: { minX: number; maxX: number; minY: number; maxY: number };
  defaultStart: { x: number; y: number };
  zScale: number;
  minima: Array<{ x: number; y: number }>;
}

/**
 * Configuration for the simultaneous 6-optimizer 3D Loss Landscape race.
 */
export interface LandscapeConfig {
  landscape: LandscapeId;
  learningRate: number;
  momentum: number;
  noiseSigma: number;
  lrSchedule: LrScheduleId;
  enabledRacers: Record<OptimizerId, boolean>;
  startX: number;
  startY: number;
  seed: number;
}

/**
 * Single 3D coordinate along an optimizer trajectory.
 */
export interface RacerTrailPoint {
  x: number;
  y: number;
  z: number;
}

/**
 * Live state and trajectory history of a single racing optimizer.
 */
export interface OptimizerRacerState {
  id: OptimizerId;
  label: string;
  color: string;
  x: number;
  y: number;
  z: number;
  gradNorm: number;
  step: number;
  converged: boolean;
  diverged: boolean;
  trail: RacerTrailPoint[];
}

/**
 * Pre-sampled 3D height grid used to render smooth shaded terrain surfaces.
 */
export interface SurfaceGrid {
  resolution: number;
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  minZ: number;
  maxZ: number;
  heights: number[][];
}

/**
 * Default 3D Loss Landscape configuration launching on the iconic Saddle Point Ravine.
 */
export const DEFAULT_LANDSCAPE_CONFIG: LandscapeConfig = {
  landscape: 'saddle',
  learningRate: 0.04,
  momentum: 0.88,
  noiseSigma: 0.02,
  lrSchedule: 'constant',
  enabledRacers: {
    sgd: true,
    momentum: true,
    nesterov: true,
    rmsprop: true,
    adam: true,
    adamw: true,
  },
  startX: -1.4,
  startY: 0.18,
  seed: 20261212,
};

/**
 * Curated prompt preset for the Transformer Self-Attention Visualizer.
 */
export interface AttentionPreset {
  id: string;
  title: string;
  category: 'winograd' | 'ai' | 'physics' | 'code' | 'language' | 'logic' | 'math';
  text: string;
  highlightToken?: string;
  note: string;
}

/**
 * Metadata describing the semantic specialization of one attention head.
 */
export interface AttentionHeadMeta {
  index: number;
  name: string;
  color: string;
  description: string;
}

/**
 * How the attention canvas renders the weights: N×N heatmap, token arc graph, or both stacked.
 */
export type AttentionViewMode = 'matrix' | 'arcs' | 'split';

/**
 * Where the attention lab's embeddings and Q/K/V projections come from.
 *  - 'handcrafted': hand-written word-list features and hand-set Q/K (not learned).
 *  - 'random': random embeddings and Gaussian Q/K/V (untrained baseline).
 *  - 'trained': a tiny attention model trained in the browser on a synthetic toy task.
 */
export type AttentionWeightSource = 'handcrafted' | 'random' | 'trained';

/**
 * User configuration for computing scaled dot-product multi-head attention.
 */
export interface AttentionConfig {
  text: string;
  temperature: number;
  causalMask: boolean;
  selectedHead: number | 'all';
  selectedTokenIndex: number | null;
  /** Rendering mode of the attention canvas; omitted means 'split'. */
  viewMode?: AttentionViewMode;
  /** Sentence-mode weight source; omitted means 'handcrafted'. */
  weightSource?: Exclude<AttentionWeightSource, 'trained'>;
  /** Seed for the 'random' weight source. */
  randomSeed?: number;
}

/**
 * Attention scores, normalized weights, and per-token Shannon entropy for one head.
 */
export interface AttentionHeadResult {
  head: AttentionHeadMeta;
  scores: number[][];
  weights: number[][];
  entropies: number[];
  /** out_i = Σ_j A_ij V_j, present only when the head has a value projection. */
  outputs?: number[][];
}

/**
 * Complete multi-head attention output across all heads and mean-pooled weights.
 */
export interface AttentionResult {
  tokens: string[];
  heads: AttentionHeadResult[];
  averageWeights: number[][];
  averageEntropies: number[];
  dModel: number;
  dHead: number;
  weightSource: AttentionWeightSource;
}

/**
 * Default Attention Lab configuration highlighting Winograd coreference resolution.
 */
export const DEFAULT_ATTENTION_CONFIG: AttentionConfig = {
  text: 'The robot picked up the heavy crate because it was fragile',
  temperature: 0.8,
  causalMask: false,
  selectedHead: 0,
  selectedTokenIndex: 8,
  viewMode: 'split',
};

/**
 * Social framing aspect ratios supported by Creator Studio Mode.
 */
export type CreatorAspect = 'studio' | 'reels-9-16' | 'youtube-16-9' | 'square-1-1';

/**
 * Creator Studio visual overlay & video watermark settings.
 */
export interface CreatorStudioConfig {
  aspect: CreatorAspect;
  showHud: boolean;
  showFormula: boolean;
  watermark: string;
}

/**
 * Default Creator Studio overlay configuration.
 */
export const DEFAULT_CREATOR_CONFIG: CreatorStudioConfig = {
  aspect: 'studio',
  showHud: true,
  showFormula: true,
  watermark: '@xayn0',
};
