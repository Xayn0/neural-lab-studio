import { KERNEL_META, KERNEL_ORDER, PATTERN_META, type KernelId, type KernelSpec, type PatternId } from '../../ml';
import { sfx } from '../../audio/sfx';

export interface ConvolutionSidebarProps {
  readout: { row: number; col: number; percent: number };
  convSize: number;
  speed: number;
  onSpeed: (speed: number) => void;
  patternId: PatternId;
  onPattern: (id: PatternId) => void;
  kernelId: KernelId;
  onKernel: (id: KernelId) => void;
  spec: KernelSpec;
  onKernelCell: (index: number, value: number) => void;
}

/** Live-window readout + sweep speed, input pattern picker, kernel picker and editable 3×3 matrix. */
export function ConvolutionSidebar(props: ConvolutionSidebarProps) {
  const { readout, convSize, speed, patternId, kernelId, spec } = props;
  return (
    <aside className="min-w-0 space-y-3">
      <div className="lab-panel rounded-2xl p-3.5 space-y-2">
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-300">Live Window</h2>
          <span className="text-[10px] font-mono text-slate-400">stride 1 · valid padding</span>
        </div>
        <div
          data-testid="conv-readout"
          className="rounded-xl bg-slate-950/80 border border-slate-800/80 px-3 py-2 font-mono text-[11px] tabular-nums text-slate-200"
        >
          pixel (r={readout.row}, c={readout.col}) · {readout.percent}% of {convSize}×{convSize}
        </div>
        <label className="block space-y-1.5">
          <div className="flex items-center justify-between">
            <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">Sweep Speed</span>
            <span className="font-mono tabular-nums text-cyan-300 text-xs">{speed} px/frame</span>
          </div>
          <input
            type="range"
            data-testid="conv-speed-slider"
            min={1}
            max={12}
            step={1}
            value={speed}
            onChange={(e) => props.onSpeed(Number(e.target.value))}
            className="w-full lab-range"
          />
        </label>
      </div>

      <div className="lab-panel rounded-2xl p-3.5 space-y-2 text-xs">
        <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">Input Pattern</span>
        <div className="grid grid-cols-2 gap-1.5">
          {PATTERN_META.map((p) => {
            const active = patternId === p.id;
            return (
              <button
                key={p.id}
                type="button"
                data-testid={`conv-pattern-${p.id}`}
                aria-pressed={active}
                onClick={() => {
                  sfx.playClick();
                  props.onPattern(p.id);
                }}
                className={`rounded-lg px-2 py-1.5 text-left text-[11px] font-semibold border transition truncate ${
                  active
                    ? 'bg-violet-500/20 text-violet-100 border-violet-400/55'
                    : 'bg-slate-950/75 text-slate-300 border-slate-800 hover:border-slate-600'
                }`}
              >
                {p.label}
              </button>
            );
          })}
        </div>
      </div>

      <div className="lab-panel rounded-2xl p-3.5 space-y-2 text-xs">
        <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">Kernel (10)</span>
        <div className="grid grid-cols-2 gap-1.5">
          {KERNEL_ORDER.map((id) => {
            const active = kernelId === id;
            return (
              <button
                key={id}
                type="button"
                data-testid={`conv-kernel-${id}`}
                aria-pressed={active}
                title={KERNEL_META[id].description}
                onClick={() => {
                  sfx.playClick();
                  props.onKernel(id);
                }}
                className={`rounded-lg px-2 py-1.5 text-left text-[11px] font-semibold border transition truncate ${
                  active
                    ? 'bg-cyan-500/20 text-cyan-100 border-cyan-400/55'
                    : 'bg-slate-950/75 text-slate-300 border-slate-800 hover:border-slate-600'
                }`}
              >
                {KERNEL_META[id].name}
              </button>
            );
          })}
        </div>

        <div className="pt-1 space-y-1.5">
          <span className="text-[10px] uppercase tracking-wider text-slate-500 font-semibold">3×3 Matrix (editable)</span>
          <div className="grid grid-cols-3 gap-1.5">
            {spec.weights.map((w, i) => (
              <input
                key={i}
                type="number"
                step={0.5}
                min={-9}
                max={9}
                data-testid={`conv-kernel-cell-${i}`}
                aria-label={`Kernel weight row ${Math.floor(i / 3) + 1} column ${(i % 3) + 1}`}
                value={Number(w.toFixed(3))}
                onChange={(e) => props.onKernelCell(i, e.target.valueAsNumber)}
                className="w-full min-w-0 rounded-lg bg-slate-950/90 border border-slate-700/80 px-1.5 py-1.5 text-center text-[11px] font-mono text-slate-100 focus:outline-none focus:border-cyan-400/70"
              />
            ))}
          </div>
          {spec.kind === 'magnitude' && (
            <p className="text-[10.5px] text-slate-500 leading-snug">
              Edge Magnitude combines this Sobel X matrix with Sobel Y: |G| = √(Gx² + Gy²).
            </p>
          )}
        </div>
      </div>
    </aside>
  );
}
