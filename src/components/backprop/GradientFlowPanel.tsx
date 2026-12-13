import { useMemo } from 'react';
import { Waves } from 'lucide-react';
import { classifyGradientFlow, layerGradientStats } from '../../ml';
import type { NetworkSnapshot } from '../../types/lab';

const FLOW_VERDICTS = {
  vanishing: { label: 'Vanishing', tone: 'text-rose-300 bg-rose-500/15 border-rose-400/45' },
  healthy: { label: 'Healthy', tone: 'text-emerald-300 bg-emerald-500/15 border-emerald-400/45' },
  exploding: { label: 'Exploding', tone: 'text-amber-300 bg-amber-500/15 border-amber-400/45' },
  idle: { label: 'Idle', tone: 'text-slate-400 bg-slate-900 border-slate-700/70' },
} as const;

function flowLayerLabel(index: number, total: number): string {
  const from = index === 0 ? 'In' : `H${index}`;
  const to = index === total - 1 ? 'Out' : `H${index + 1}`;
  return `${from}→${to}`;
}

/** Per-weight-matrix RMS(∂L/∂W) bars with a vanishing / healthy / exploding verdict. */
export function GradientFlowPanel({ snapshot }: { snapshot: NetworkSnapshot }) {
  const flowStats = useMemo(() => layerGradientStats(snapshot.weightGrads), [snapshot]);
  const flowVerdict = FLOW_VERDICTS[classifyGradientFlow(flowStats)];
  return (
    <div data-testid="gradient-flow-panel" className="lab-panel rounded-2xl p-3.5 space-y-2.5">
      <div className="flex items-center justify-between gap-2">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-300 inline-flex items-center gap-1.5">
          <Waves className="w-3.5 h-3.5 text-cyan-300" />
          <span>Gradient Flow</span>
        </h2>
        <span
          data-testid="gradient-flow-verdict"
          className={`text-[10px] font-mono font-semibold px-1.5 py-0.5 rounded-md border ${flowVerdict.tone}`}
        >
          {flowVerdict.label}
        </span>
      </div>
      <div className="space-y-1.5">
        {flowStats.map((stat, i) => (
          <div key={i} className="grid grid-cols-[48px_minmax(0,1fr)_52px] items-center gap-2">
            <span className="text-[10px] font-mono text-slate-400 truncate">
              {flowLayerLabel(i, flowStats.length)}
            </span>
            <div className="h-2 rounded-full bg-slate-900 overflow-hidden">
              <div
                data-testid={`gradient-flow-bar-${i}`}
                className="h-full rounded-full transition-all duration-150"
                style={{
                  width: `${Math.max(2, stat.relative * 100)}%`,
                  backgroundColor:
                    stat.relative < 0.12 ? '#fb7185' : stat.relative < 0.4 ? '#fbbf24' : '#34d399',
                }}
              />
            </div>
            <span className="text-[10px] font-mono tabular-nums text-slate-300 text-right">
              {stat.rms.toExponential(1)}
            </span>
          </div>
        ))}
      </div>
      <p className="text-[10.5px] text-slate-500 leading-snug">
        RMS of ∂L/∂W per weight matrix. Bars near the input shrinking next to the output bar means the
        signal is vanishing on its way back.
      </p>
    </div>
  );
}
