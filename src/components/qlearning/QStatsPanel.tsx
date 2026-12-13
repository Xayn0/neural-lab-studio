import type { GreedyPath, QStats } from '../../ml';

function ReturnSparkline({ returns }: { returns: number[] }) {
  const w = 260;
  const h = 64;
  const pad = 6;
  const pts = returns.slice(-120);
  if (pts.length < 2) {
    return (
      <div className="h-[64px] flex items-center justify-center text-[11px] text-slate-500 font-mono">
        Finish a few episodes to see returns...
      </div>
    );
  }
  const lo = Math.min(...pts, 0);
  const hi = Math.max(...pts, 1);
  const span = Math.max(1, hi - lo);
  const toY = (v: number) => h - pad - ((v - lo) / span) * (h - pad * 2);
  const line = pts
    .map((v, i) => `${(pad + (i / (pts.length - 1)) * (w - pad * 2)).toFixed(1)},${toY(v).toFixed(1)}`)
    .join(' ');
  return (
    <svg
      data-testid="ql-sparkline"
      viewBox={`0 0 ${w} ${h}`}
      className="w-full h-[64px] overflow-visible"
      role="img"
      aria-label="Episode return history"
    >
      <line x1={pad} y1={toY(0)} x2={w - pad} y2={toY(0)} stroke="rgba(148,163,184,0.2)" strokeDasharray="3 3" />
      <polyline fill="none" stroke="#34d399" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" points={line} />
    </svg>
  );
}

function greedyLabel(path: GreedyPath): string {
  if (path.reachedGoal) return `Greedy route reaches the goal in ${path.path.length - 1} steps`;
  if (path.diedInLava) return 'Greedy route falls into lava';
  return 'Greedy route has not found the goal yet';
}

function StatTile({ label, testId, tone, children }: { label: string; testId: string; tone: string; children: React.ReactNode }) {
  return (
    <div className="rounded-xl bg-slate-950/80 border border-slate-800/80 px-2.5 py-2">
      <div className="text-[10px] uppercase tracking-wider text-slate-400">{label}</div>
      <div data-testid={testId} className={`text-base font-bold font-mono tabular-nums ${tone}`}>
        {children}
      </div>
    </div>
  );
}

/** Episode count, mean return, success rate, return sparkline and greedy-route verdict. */
export function QStatsPanel({ stats, greedy }: { stats: QStats; greedy: GreedyPath }) {
  return (
    <div className="lab-panel rounded-2xl p-3.5 space-y-3">
      <div className="grid grid-cols-3 gap-2">
        <StatTile label="Episodes" testId="ql-episodes" tone="text-white">
          {stats.episodes}
        </StatTile>
        <StatTile label="Mean R(20)" testId="ql-mean-return" tone="text-emerald-300">
          {stats.meanReturn === null ? '—' : stats.meanReturn.toFixed(0)}
        </StatTile>
        <StatTile label="Success" testId="ql-success" tone="text-cyan-300">
          {(stats.successRate * 100).toFixed(0)}%
        </StatTile>
      </div>
      <div className="rounded-xl bg-slate-950/75 border border-slate-800/80 p-2">
        <div className="flex items-center justify-between text-[10px] font-mono text-slate-400 mb-1 px-1">
          <span className="text-emerald-300">● Episode Return</span>
          <span data-testid="ql-last-return">last {stats.lastReturn === null ? '—' : stats.lastReturn.toFixed(0)}</span>
        </div>
        <ReturnSparkline returns={stats.returns} />
      </div>
      <p data-testid="ql-greedy" className="text-[11px] text-slate-400 leading-snug">
        {greedyLabel(greedy)}
      </p>
    </div>
  );
}
