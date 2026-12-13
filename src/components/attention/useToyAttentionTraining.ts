import { useCallback, useEffect, useRef, useState } from 'react';
import { createRng } from '../../ml/prng';
import {
  TinyAttentionModel,
  sampleToyExample,
  type ToyTaskId,
  type TrainingRecord,
} from '../../ml';

/** Adam step size and batch size used in the UI (slow enough to watch the pattern emerge). */
export const UI_LEARNING_RATE = 0.005;
export const UI_BATCH_SIZE = 16;
/** Training pauses itself here so an idle tab doesn't keep burning CPU. */
export const MAX_UI_STEPS = 1500;
const EVAL_EVERY_FRAMES = 12;
const EVAL_SIZE = 128;

export interface ToyTrainingState {
  task: ToyTaskId;
  step: number;
  playing: boolean;
  /** Held-out accuracy / loss on fresh sequences (null before the first evaluation). */
  evalAccuracy: number | null;
  evalLoss: number | null;
  /** Down-sampled training-loss curve. */
  lossCurve: TrainingRecord[];
  sample: { x: number[]; y: number[] };
}

function makeModel(task: ToyTaskId, seed: number): TinyAttentionModel {
  return new TinyAttentionModel({ task, seed, learningRate: UI_LEARNING_RATE, batchSize: UI_BATCH_SIZE });
}

function downsample(history: readonly TrainingRecord[], max = 160): TrainingRecord[] {
  if (history.length <= max) return history.slice();
  const stride = history.length / max;
  return Array.from({ length: max }, (_, i) => history[Math.floor(i * stride)]);
}

/**
 * Owns a TinyAttentionModel and trains it inside requestAnimationFrame while `playing`.
 * The model lives in a ref; React state only carries the numbers the UI shows.
 */
export function useToyAttentionTraining(initialTask: ToyTaskId = 'reverse') {
  const seedRef = useRef(1);
  const sampleCounter = useRef(0);
  const modelRef = useRef<TinyAttentionModel | null>(null);
  if (!modelRef.current) modelRef.current = makeModel(initialTask, seedRef.current);

  const [stepsPerFrame, setStepsPerFrame] = useState(1);
  const [state, setState] = useState<ToyTrainingState>(() => ({
    task: initialTask,
    step: 0,
    playing: false,
    evalAccuracy: null,
    evalLoss: null,
    lossCurve: [],
    sample: sampleToyExample(initialTask, createRng(1000)),
  }));

  const snapshot = useCallback((evaluate: boolean) => {
    const model = modelRef.current!;
    const ev = evaluate ? model.evaluate(EVAL_SIZE) : null;
    setState((prev) => ({
      ...prev,
      step: model.step,
      lossCurve: downsample(model.history),
      ...(ev ? { evalAccuracy: ev.accuracy, evalLoss: ev.loss } : {}),
      playing: prev.playing && model.step < MAX_UI_STEPS,
    }));
  }, []);

  useEffect(() => {
    if (!state.playing) return;
    let raf: number | null = null;
    let frame = 0;
    const tick = () => {
      const model = modelRef.current!;
      model.train(Math.min(stepsPerFrame, MAX_UI_STEPS - model.step));
      frame += 1;
      snapshot(frame % EVAL_EVERY_FRAMES === 0 || model.step >= MAX_UI_STEPS);
      if (model.step < MAX_UI_STEPS) raf = window.requestAnimationFrame(tick);
    };
    raf = window.requestAnimationFrame(tick);
    return () => {
      if (raf !== null) window.cancelAnimationFrame(raf);
    };
  }, [state.playing, stepsPerFrame, snapshot]);

  const setPlaying = (playing: boolean) => {
    if (playing && modelRef.current!.step >= MAX_UI_STEPS) return;
    setState((prev) => ({ ...prev, playing }));
  };

  const trainBurst = (steps: number) => {
    const model = modelRef.current!;
    model.train(Math.max(0, Math.min(steps, MAX_UI_STEPS - model.step)));
    snapshot(true);
  };

  const reset = (task: ToyTaskId = state.task) => {
    seedRef.current += 1;
    modelRef.current = makeModel(task, seedRef.current);
    setState((prev) => ({
      ...prev,
      task,
      step: 0,
      playing: false,
      evalAccuracy: null,
      evalLoss: null,
      lossCurve: [],
      sample: task === prev.task ? prev.sample : sampleToyExample(task, createRng(1000)),
    }));
  };

  const newSample = () => {
    sampleCounter.current += 1;
    setState((prev) => ({
      ...prev,
      sample: sampleToyExample(prev.task, createRng(1000 + sampleCounter.current)),
    }));
  };

  return {
    model: modelRef.current,
    state,
    stepsPerFrame,
    setStepsPerFrame,
    setPlaying,
    trainBurst,
    reset,
    newSample,
  };
}
