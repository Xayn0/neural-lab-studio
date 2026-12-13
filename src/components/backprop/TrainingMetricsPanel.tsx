import type { TrainingPoint } from '../../types/lab';

function TelemetrySparkline({ history }: { history: TrainingPoint[] }) {
  const w = 260;
  const h = 76;
  const pad = 6;
  const pts = history.slice(-120);

  if (pts.length < 2) {
    return (
      <div className="h-[76px] flex items-center justify-center text-[11px] text-slate-500 font-mono">
        Collecting epoch telemetry...
      </div>
    );
  }

  const maxLoss = Math.max(0.8, ...pts.map((p) => p.loss));
  const toX = (i: number) => pad + (i / (pts.length - 1)) * (w - pad * 2);
  const lossPoints = pts
    .map((p, i) => `${toX(i).toFixed(1)},${(h - pad - (Math.min(p.loss, maxLoss) / maxLoss) * (h - pad * 2)).toFixed(1)}`)
    .join(' ');
  const accPoints = pts
    .map((p, i) => `${toX(i).toFixed(1)},${(h - pad - Math.max(0, Math.min(1, p.accuracy)) * (h - pad * 2)).toFixed(1)}`)
    .join(' ');

  return (
    <svg
      viewBox={`0 0 ${w} ${h}`}
      className="w-full h-[76px] overflow-visible"
      role="img"
      aria-label="Loss and accuracy training telemetry curve"
    >
      <line x1={pad} y1={h / 2} x2={w - pad} y2={h / 2} stroke="rgba(148,163,184,0.12)" strokeDasharray="3 3" />
      <polyline
        fill="none"
        stroke="#f43f5e"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
        points={lossPoints}
      />
      <polyline
        fill="none"
        stroke="#22d3ee"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
        points={accPoints}
      />
    </svg>
  );
}

export interface TrainingMetricsPanelProps {
  epoch: number;
  loss: number;
  accuracy: number;
  history: TrainingPoint[];
}

/** Epoch / BCE loss / accuracy tiles and the loss + accuracy sparkline. */
export function TrainingMetricsPanel({ epoch, loss, accuracy, history }: TrainingMetricsPanelProps) {
  return (
    <div className="lab-panel rounded-2xl p-3.5 space-y-3">
      <div className="grid grid-cols-3 gap-2">
        <div className="rounded-xl bg-slate-950/80 border border-slate-800/80 px-2.5 py-2">
          <div className="text-[10px] uppercase tracking-wider text-slate-400">Epoch</div>
          <div
            data-testid="epoch-counter"
            className="text-base font-bold font-mono tabular-nums text-white"
          >
            {epoch}
          </div>
        </div>
        <div className="rounded-xl bg-slate-950/80 border border-slate-800/80 px-2.5 py-2">
          <div className="text-[10px] uppercase tracking-wider text-slate-400">BCE Loss</div>
          <div
            data-testid="loss-stat"
            className="text-base font-bold font-mono tabular-nums text-rose-300"
          >
            {loss.toFixed(3)}
          </div>
        </div>
        <div className="rounded-xl bg-slate-950/80 border border-slate-800/80 px-2.5 py-2">
          <div className="text-[10px] uppercase tracking-wider text-slate-400">Accuracy</div>
          <div
            data-testid="accuracy-stat"
            className="text-base font-bold font-mono tabular-nums text-cyan-300"
          >
            {(accuracy * 100).toFixed(1)}%
          </div>
        </div>
      </div>

      <div className="rounded-xl bg-slate-950/75 border border-slate-800/80 p-2">
        <div className="flex items-center justify-between text-[10px] font-mono text-slate-400 mb-1 px-1">
          <span className="text-rose-300">● Loss</span>
          <span className="text-cyan-300">● Accuracy</span>
        </div>
        <TelemetrySparkline history={history} />
      </div>
    </div>
  );
}
