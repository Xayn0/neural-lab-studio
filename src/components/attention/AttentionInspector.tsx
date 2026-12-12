import { MAX_TEMPERATURE, MIN_TEMPERATURE } from '../../ml';
import type { AttentionHeadMeta, AttentionResult } from '../../types/lab';
import { sfx } from '../../audio/sfx';

export interface AttentionInspectorProps {
  result: AttentionResult;
  selectedHead: number | 'all';
  onSelectHead: (head: number | 'all') => void;
  activeTokenIndex: number;
  activeRow: number[];
  focusEntropy: number;
  temperature: number;
  onTemperature: (value: number) => void;
}

/** Query-token readout (top-3 keys, entropy), head switcher and softmax temperature. */
export function AttentionInspector({
  result,
  selectedHead,
  onSelectHead,
  activeTokenIndex,
  activeRow,
  focusEntropy,
  temperature,
  onTemperature,
}: AttentionInspectorProps) {
  const heads: AttentionHeadMeta[] = result.heads.map((h) => h.head);
  const activeHead = selectedHead === 'all' ? null : heads[selectedHead] ?? null;
  const accent = activeHead?.color ?? '#22d3ee';
  const maxEntropy = Math.log2(Math.max(2, result.tokens.length));
  const top3 = activeRow
    .map((weight, index) => ({ index, token: result.tokens[index] ?? '', weight }))
    .sort((a, b) => b.weight - a.weight)
    .slice(0, 3);

  return (
    <>
      <div className="lab-panel rounded-2xl p-3.5 space-y-3">
        <div className="flex items-center justify-between gap-2">
          <div>
            <div className="text-[10px] uppercase tracking-wider text-slate-400">Query Token Focus</div>
            <div className="text-sm font-bold font-mono text-white">
              &ldquo;{result.tokens[activeTokenIndex] ?? ''}&rdquo;
              <span className="ml-1.5 text-[11px] font-normal text-slate-400">pos #{activeTokenIndex}</span>
            </div>
          </div>
          <div className="text-right rounded-xl bg-slate-950/85 border border-slate-800 px-2.5 py-1.5">
            <div className="text-[9.5px] uppercase tracking-wider text-slate-400">Shannon Entropy</div>
            <div className="text-xs font-bold font-mono tabular-nums text-cyan-300">H = {focusEntropy.toFixed(2)} bits</div>
            <div className="text-[9px] font-mono tabular-nums text-slate-500">max {maxEntropy.toFixed(2)}</div>
          </div>
        </div>

        <div className="space-y-2">
          <div className="text-[10px] uppercase tracking-wider text-slate-400 font-semibold">Top-3 Attended Tokens</div>
          {top3.map((item, rank) => (
            <div key={`${item.index}-${rank}`} className="space-y-1">
              <div className="flex items-center justify-between text-xs font-mono">
                <span className="text-slate-100 font-semibold">
                  #{rank + 1} {item.token}
                  <span className="ml-1 text-[10px] text-slate-500">pos {item.index}</span>
                </span>
                <span className="tabular-nums text-cyan-200">{(item.weight * 100).toFixed(1)}%</span>
              </div>
              <div className="h-1.5 rounded-full bg-slate-900 overflow-hidden">
                <div
                  className="h-full rounded-full transition-all duration-150"
                  style={{ width: `${Math.max(2, Math.min(100, item.weight * 100))}%`, backgroundColor: accent }}
                />
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="lab-panel rounded-2xl p-3.5 space-y-3 text-xs">
        <div className="space-y-1.5">
          <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">Attention Head</span>
          <div className="grid grid-cols-1 gap-1.5">
            <button
              type="button"
              data-testid="head-tab-all"
              aria-pressed={selectedHead === 'all'}
              onClick={() => {
                sfx.playClick();
                onSelectHead('all');
              }}
              className={`flex items-center justify-between rounded-xl px-3 py-2 text-left border transition ${
                selectedHead === 'all'
                  ? 'bg-cyan-500/20 text-cyan-100 border-cyan-400/55'
                  : 'bg-slate-950/75 text-slate-300 border-slate-800 hover:border-slate-600'
              }`}
            >
              <span className="font-semibold">All Heads (mean)</span>
              <span className="text-[10px] font-mono text-slate-400">
                {heads.length}×dₖ={result.dHead}
              </span>
            </button>

            {heads.map((head) => {
              const active = selectedHead === head.index;
              return (
                <button
                  key={head.index}
                  type="button"
                  data-testid={`head-tab-${head.index}`}
                  aria-pressed={active}
                  onClick={() => {
                    sfx.playClick();
                    onSelectHead(head.index);
                  }}
                  className={`flex items-center justify-between gap-2 rounded-xl px-3 py-2 text-left border transition ${
                    active
                      ? 'bg-slate-900 text-white border-slate-500'
                      : 'bg-slate-950/75 text-slate-300 border-slate-800 hover:border-slate-600'
                  }`}
                  style={active ? { borderColor: `${head.color}aa` } : undefined}
                >
                  <span className="inline-flex items-center gap-2 min-w-0">
                    <span className="w-2.5 h-2.5 rounded-full shrink-0" style={{ backgroundColor: head.color }} />
                    <span className="truncate font-semibold">
                      H{head.index}: {head.name}
                    </span>
                  </span>
                </button>
              );
            })}
          </div>
          {activeHead && <p className="text-[11px] text-slate-400 leading-relaxed pt-1">{activeHead.description}</p>}
        </div>

        <label className="block space-y-1.5 pt-1">
          <div className="flex items-center justify-between">
            <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
              Softmax Temperature <span className="normal-case">(τ)</span>
            </span>
            <span className="font-mono tabular-nums text-cyan-300">{temperature.toFixed(2)}</span>
          </div>
          <input
            type="range"
            data-testid="temperature-slider"
            min={MIN_TEMPERATURE}
            max={MAX_TEMPERATURE}
            step={0.05}
            value={temperature}
            onChange={(e) => onTemperature(Number(e.target.value))}
            className="w-full lab-range"
          />
          <div className="flex justify-between text-[10px] font-mono text-slate-500">
            <span>0.10 (sharper)</span>
            <span>3.00 (flatter)</span>
          </div>
        </label>
      </div>
    </>
  );
}
