import { FastForward, Pause, Play, RotateCcw, Shuffle } from 'lucide-react';
import { TOY_TASKS, TOY_TASK_ORDER, type ToyTaskId, type TrainingRecord } from '../../ml';
import { sfx } from '../../audio/sfx';
import { MAX_UI_STEPS, UI_BATCH_SIZE, UI_LEARNING_RATE, type ToyTrainingState } from './useToyAttentionTraining';

function LossSparkline({ curve }: { curve: TrainingRecord[] }) {
  const w = 260;
  const h = 56;
  const pad = 5;
  if (curve.length < 2) {
    return (
      <div className="h-[56px] flex items-center justify-center text-[11px] text-slate-500 font-mono">
        Press Train to start from random weights
      </div>
    );
  }
  const hi = Math.max(...curve.map((r) => r.loss), 1e-6);
  const toY = (v: number) => h - pad - (v / hi) * (h - pad * 2);
  const line = curve
    .map((r, i) => `${(pad + (i / (curve.length - 1)) * (w - pad * 2)).toFixed(1)},${toY(r.loss).toFixed(1)}`)
    .join(' ');
  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-[56px]" role="img" aria-label="Training loss curve">
      <polyline fill="none" stroke="#34d399" strokeWidth="2" strokeLinejoin="round" points={line} />
    </svg>
  );
}

export interface ToyTrainingPanelProps {
  state: ToyTrainingState;
  predictions: number[];
  stepsPerFrame: number;
  onStepsPerFrame: (n: number) => void;
  onPlay: (playing: boolean) => void;
  onBurst: (steps: number) => void;
  onReset: (task?: ToyTaskId) => void;
}

/** Controls and live metrics for the in-browser attention training run. */
export function ToyTrainingPanel(props: ToyTrainingPanelProps) {
  const { state, predictions } = props;
  const meta = TOY_TASKS[state.task];
  const lastLoss = state.lossCurve.at(-1)?.loss;
  const done = state.step >= MAX_UI_STEPS;

  return (
    <div className="lab-panel rounded-2xl p-3.5 space-y-3 text-xs" data-testid="toy-training-panel">
      <label className="block space-y-1">
        <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">Toy task</span>
        <select
          data-testid="toy-task-select"
          value={state.task}
          onChange={(e) => {
            sfx.playClick();
            props.onReset(e.target.value as ToyTaskId);
          }}
          className="w-full rounded-xl bg-slate-950/90 border border-slate-700/80 px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-cyan-400/70"
        >
          {TOY_TASK_ORDER.map((id) => (
            <option key={id} value={id}>
              {TOY_TASKS[id].label}
            </option>
          ))}
        </select>
        <p className="text-[10.5px] text-slate-500 font-mono">
          {meta.rule} · {meta.causal ? 'causal' : 'bidirectional'}
        </p>
        <p className="text-[10.5px] text-slate-400 leading-snug">Solution needs: {meta.expectedPattern}.</p>
      </label>

      <div className="flex flex-wrap items-center gap-1.5">
        <button
          type="button"
          data-testid="btn-toy-train"
          aria-pressed={state.playing}
          disabled={done}
          onClick={() => {
            sfx.playClick();
            props.onPlay(!state.playing);
          }}
          className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 font-semibold border transition disabled:opacity-50 ${
            state.playing
              ? 'bg-amber-500/20 text-amber-200 border-amber-400/50'
              : 'bg-cyan-500/20 text-cyan-100 border-cyan-400/50 hover:bg-cyan-500/30'
          }`}
        >
          {state.playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
          <span>{state.playing ? 'Pause' : 'Train'}</span>
        </button>
        <button
          type="button"
          data-testid="btn-toy-burst"
          disabled={done}
          onClick={() => {
            sfx.playClick();
            props.onBurst(100);
          }}
          className="inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 font-semibold bg-slate-900/90 text-slate-100 border border-slate-700/80 hover:border-cyan-400/50 transition disabled:opacity-50"
        >
          <FastForward className="w-3.5 h-3.5 text-cyan-300" />
          <span>+100 steps</span>
        </button>
        <button
          type="button"
          data-testid="btn-toy-reset"
          onClick={() => {
            sfx.playClick();
            props.onReset();
          }}
          className="inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 font-medium bg-slate-900/80 text-slate-300 border border-slate-700/70 hover:text-white hover:border-slate-500 transition"
        >
          <RotateCcw className="w-3.5 h-3.5" />
          <span>Re-initialise</span>
        </button>
      </div>

      <div className="grid grid-cols-3 gap-2">
        <div className="rounded-xl bg-slate-950/80 border border-slate-800/80 px-2.5 py-2">
          <div className="text-[10px] uppercase tracking-wider text-slate-400">Step</div>
          <div data-testid="toy-step" className="text-base font-bold font-mono tabular-nums text-white">
            {state.step}
          </div>
        </div>
        <div className="rounded-xl bg-slate-950/80 border border-slate-800/80 px-2.5 py-2">
          <div className="text-[10px] uppercase tracking-wider text-slate-400">Train loss</div>
          <div className="text-base font-bold font-mono tabular-nums text-emerald-300">
            {lastLoss === undefined ? '—' : lastLoss.toFixed(3)}
          </div>
        </div>
        <div className="rounded-xl bg-slate-950/80 border border-slate-800/80 px-2.5 py-2">
          <div className="text-[10px] uppercase tracking-wider text-slate-400">Held-out acc</div>
          <div data-testid="toy-accuracy" className="text-base font-bold font-mono tabular-nums text-cyan-300">
            {state.evalAccuracy === null ? '—' : `${(state.evalAccuracy * 100).toFixed(0)}%`}
          </div>
        </div>
      </div>

      <div className="rounded-xl bg-slate-950/75 border border-slate-800/80 p-2">
        <LossSparkline curve={state.lossCurve} />
      </div>

      <div className="space-y-1" data-testid="toy-predictions">
        <div className="text-[10px] uppercase tracking-wider text-slate-400 font-semibold">This sequence</div>
        {(
          [
            ['input', state.sample.x, () => 'text-slate-200'],
            ['target', state.sample.y, () => 'text-slate-400'],
            ['model', predictions, (i: number) => (predictions[i] === state.sample.y[i] ? 'text-emerald-300' : 'text-rose-300')],
          ] as const
        ).map(([label, row, tone]) => (
          <div key={label} className="flex items-center gap-2 font-mono text-[11px]">
            <span className="w-11 text-slate-500">{label}</span>
            <span className="flex gap-1.5">
              {row.map((d, i) => (
                <span key={i} className={`w-3 text-center ${tone(i)}`}>
                  {d}
                </span>
              ))}
            </span>
          </div>
        ))}
      </div>

      <label className="block space-y-1.5">
        <div className="flex items-center justify-between">
          <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">Speed</span>
          <span className="font-mono tabular-nums text-slate-300">{props.stepsPerFrame} steps/frame</span>
        </div>
        <input
          type="range"
          min={1}
          max={8}
          step={1}
          value={props.stepsPerFrame}
          onChange={(e) => props.onStepsPerFrame(Number(e.target.value))}
          className="w-full lab-range"
        />
      </label>
      <p className="text-[10.5px] text-slate-500 leading-snug">
        Adam, lr {UI_LEARNING_RATE}, batch {UI_BATCH_SIZE} fresh random sequences per step, cross-entropy on every
        position. Training stops at {MAX_UI_STEPS} steps.
      </p>
    </div>
  );
}

export function ToySequenceBar({ sample, onNewSample }: { sample: { x: number[] }; onNewSample: () => void }) {
  return (
    <div className="flex flex-wrap items-center gap-2">
      <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">Input</span>
      <span data-testid="toy-sequence" className="font-mono text-sm text-slate-100 tracking-[0.3em]">
        {sample.x.join('')}
      </span>
      <button
        type="button"
        data-testid="btn-toy-sample"
        onClick={() => {
          sfx.playClick();
          onNewSample();
        }}
        className="inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 text-xs font-medium bg-slate-900/80 text-slate-300 border border-slate-700/70 hover:text-white hover:border-slate-500 transition"
      >
        <Shuffle className="w-3.5 h-3.5" />
        <span>New sequence</span>
      </button>
    </div>
  );
}
