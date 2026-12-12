import { ALGO_META, ARENA_ORDER, type AlgoId, type ArenaId } from '../../ml';
import { sfx } from '../../audio/sfx';
import { LabSlider } from '../ui/LabSlider';
import type { QLearningController } from './useQLearning';

const ALGO_ORDER: AlgoId[] = ['q-learning', 'sarsa', 'expected-sarsa'];

export interface QParamsPanelProps {
  ql: QLearningController;
  arenaNames: Record<ArenaId, string>;
}

/** Arena picker, algorithm choice and the α / γ / ε / speed sliders. */
export function QParamsPanel({ ql, arenaNames }: QParamsPanelProps) {
  return (
    <div className="lab-panel rounded-2xl p-3.5 space-y-3 text-xs">
      <label className="block space-y-1">
        <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">Arena</span>
        <select
          data-testid="ql-arena-select"
          value={ql.arenaId}
          onChange={(e) => {
            sfx.playClick();
            ql.rebuildArena(e.target.value as ArenaId);
          }}
          className="w-full rounded-xl bg-slate-950/90 border border-slate-700/80 px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-cyan-400/70"
        >
          {ARENA_ORDER.map((id) => (
            <option key={id} value={id}>
              {arenaNames[id]}
            </option>
          ))}
        </select>
      </label>

      <div className="space-y-1.5">
        <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">Algorithm</span>
        <div className="grid grid-cols-1 gap-1.5">
          {ALGO_ORDER.map((id) => {
            const meta = ALGO_META[id];
            const active = ql.algo === id;
            return (
              <button
                key={id}
                type="button"
                data-testid={`algo-${id}`}
                aria-pressed={active}
                onClick={() => {
                  sfx.playClick();
                  ql.setAlgo(id);
                }}
                className={`rounded-xl px-3 py-2 text-left border transition ${
                  active
                    ? 'bg-emerald-500/18 text-emerald-100 border-emerald-400/50'
                    : 'bg-slate-950/75 text-slate-300 border-slate-800 hover:border-slate-600'
                }`}
              >
                <div className="text-xs font-semibold">{meta.label}</div>
                <div className="text-[10.5px] font-mono text-slate-400 mt-0.5 break-words">{meta.formula}</div>
              </button>
            );
          })}
        </div>
        <p className="text-[10.5px] text-slate-500 leading-snug">{ALGO_META[ql.algo].description}</p>
      </div>

      <LabSlider
        label={
          <>
            Learning Rate <span className="normal-case">(α)</span>
          </>
        }
        value={ql.alpha}
        display={ql.alpha.toFixed(2)}
        testId="ql-alpha"
        min={0.01}
        max={1}
        step={0.01}
        tone="text-cyan-300"
        onChange={ql.setAlpha}
      />
      <LabSlider
        label={
          <>
            Discount <span className="normal-case">(γ)</span>
          </>
        }
        value={ql.gamma}
        display={ql.gamma.toFixed(2)}
        testId="ql-gamma"
        min={0.5}
        max={0.99}
        step={0.01}
        tone="text-amber-300"
        onChange={ql.setGamma}
      />
      <LabSlider
        label={
          <>
            Explore <span className="normal-case">(ε)</span>
          </>
        }
        value={ql.epsilon}
        display={ql.epsilon.toFixed(2)}
        testId="ql-epsilon"
        min={0}
        max={1}
        step={0.01}
        tone="text-violet-300"
        onChange={ql.setEpsilon}
      />
      <LabSlider
        label="Speed"
        value={ql.speed}
        display={`${ql.speed} steps/frame`}
        testId="ql-speed"
        min={1}
        max={40}
        step={1}
        tone="text-slate-300"
        onChange={ql.setSpeed}
      />
    </div>
  );
}
