/**
 * Synthetic sequence tasks small enough to train a single attention layer in the browser.
 * Every task maps a sequence of digits to a target digit per position, and each one can only be
 * solved by attending to the right position(s), so the learned attention pattern is readable.
 */
import type { Rng } from '../prng';

export type ToyTaskId = 'reverse' | 'previous' | 'running-max';

export const TOY_VOCAB = 10;
export const TOY_SEQ_LEN = 8;

export interface ToyTaskMeta {
  id: ToyTaskId;
  label: string;
  /** Target rule in plain notation. */
  rule: string;
  /** Whether the model is trained (and displayed) with a causal mask. */
  causal: boolean;
  /** Attention pattern a perfect solution needs, for the UI hint. */
  expectedPattern: string;
}

export const TOY_TASKS: Record<ToyTaskId, ToyTaskMeta> = {
  reverse: {
    id: 'reverse',
    label: 'Reverse the sequence',
    rule: 'y_i = x_(n−1−i)',
    causal: false,
    expectedPattern: 'anti-diagonal: position i attends to position n−1−i',
  },
  previous: {
    id: 'previous',
    label: 'Copy previous token',
    rule: 'y_i = x_(i−1),  y_0 = x_0',
    causal: true,
    expectedPattern: 'sub-diagonal: position i attends to position i−1',
  },
  'running-max': {
    id: 'running-max',
    label: 'Running maximum',
    rule: 'y_i = max(x_0 … x_i)',
    causal: true,
    expectedPattern: 'each row concentrates on the largest digit seen so far',
  },
};

export const TOY_TASK_ORDER: ToyTaskId[] = ['reverse', 'previous', 'running-max'];

export interface ToyExample {
  x: number[];
  y: number[];
}

export function toyTarget(task: ToyTaskId, x: readonly number[]): number[] {
  const n = x.length;
  switch (task) {
    case 'reverse':
      return x.map((_, i) => x[n - 1 - i]);
    case 'previous':
      return x.map((_, i) => x[Math.max(0, i - 1)]);
    case 'running-max': {
      let best = -Infinity;
      return x.map((v) => (best = Math.max(best, v)));
    }
  }
}

export function sampleToyExample(task: ToyTaskId, rng: Rng, length = TOY_SEQ_LEN): ToyExample {
  const x = Array.from({ length }, () => rng.int(0, TOY_VOCAB - 1));
  return { x, y: toyTarget(task, x) };
}

export function sampleToyBatch(task: ToyTaskId, rng: Rng, size: number): ToyExample[] {
  return Array.from({ length: size }, () => sampleToyExample(task, rng));
}
