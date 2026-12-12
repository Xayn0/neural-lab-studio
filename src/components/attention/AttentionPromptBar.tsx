import type { ReactNode } from 'react';
import { Columns2, Grid3x3, Lock, Share2, Unlock } from 'lucide-react';
import type { AttentionViewMode } from '../../types/lab';
import { sfx } from '../../audio/sfx';

const VIEW_MODES: Array<{ id: AttentionViewMode; label: string; title: string; icon: typeof Grid3x3 }> = [
  { id: 'matrix', label: 'Matrix', title: 'N×N attention heatmap', icon: Grid3x3 },
  { id: 'arcs', label: 'Arcs', title: 'Token arc graph', icon: Share2 },
  { id: 'split', label: 'Split', title: 'Arcs above, heatmap below', icon: Columns2 },
];

export interface AttentionPromptBarProps {
  /** Free-text input; when null the `inputSlot` is rendered instead (trained mode). */
  text: string | null;
  onTextChange: (text: string) => void;
  inputSlot?: ReactNode;
  causalMask: boolean;
  /** When set, the causal toggle is disabled and this explains why. */
  causalLockedReason?: string;
  onToggleCausal: () => void;
  viewMode: AttentionViewMode;
  onViewMode: (mode: AttentionViewMode) => void;
  tokens: string[];
  activeTokenIndex: number;
  activeRow: number[];
  accentColor: string;
  onSelectToken: (index: number) => void;
}

/** Prompt input, causal-mask toggle, view switch and the accessible token strip. */
export function AttentionPromptBar(props: AttentionPromptBarProps) {
  const { causalMask, causalLockedReason } = props;
  return (
    <div className="lab-panel rounded-2xl p-3 space-y-2.5">
      <div className="flex flex-wrap items-center gap-2">
        {props.text !== null ? (
          <input
            type="text"
            data-testid="attention-text-input"
            aria-label="Sentence to run attention over"
            value={props.text}
            onChange={(e) => props.onTextChange(e.target.value)}
            placeholder="Type any sentence to inspect multi-head attention..."
            className="flex-1 min-w-[200px] rounded-xl bg-slate-950/90 border border-slate-700/80 px-3 py-2 text-xs sm:text-sm text-slate-100 focus:outline-none focus:border-cyan-400/70"
          />
        ) : (
          <div className="flex-1 min-w-[200px]">{props.inputSlot}</div>
        )}

        <button
          type="button"
          data-testid="btn-causal-mask"
          aria-pressed={causalMask}
          disabled={Boolean(causalLockedReason)}
          title={causalLockedReason}
          onClick={() => {
            sfx.playClick();
            props.onToggleCausal();
          }}
          className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-2 text-xs font-semibold border transition shrink-0 disabled:opacity-60 disabled:cursor-not-allowed ${
            causalMask
              ? 'bg-amber-500/20 text-amber-200 border-amber-400/55 shadow-[0_0_16px_rgba(251,191,36,0.18)]'
              : 'bg-slate-900/90 text-slate-300 border-slate-700/80 hover:text-white hover:border-slate-500'
          }`}
        >
          {causalMask ? <Lock className="w-3.5 h-3.5 text-amber-300" /> : <Unlock className="w-3.5 h-3.5 text-cyan-300" />}
          <span>Causal Mask</span>
        </button>

        <div
          role="group"
          aria-label="Attention view"
          className="inline-flex items-center gap-0.5 rounded-xl bg-slate-950/85 p-0.5 border border-slate-800/90 shrink-0"
        >
          {VIEW_MODES.map((mode) => {
            const active = props.viewMode === mode.id;
            return (
              <button
                key={mode.id}
                type="button"
                data-testid={`view-mode-${mode.id}`}
                aria-pressed={active}
                title={mode.title}
                onClick={() => {
                  sfx.playClick();
                  props.onViewMode(mode.id);
                }}
                className={`inline-flex items-center gap-1 rounded-lg px-2 py-1.5 text-[11px] font-semibold border transition ${
                  active
                    ? 'bg-cyan-500/20 text-cyan-100 border-cyan-400/50'
                    : 'text-slate-400 border-transparent hover:text-slate-200'
                }`}
              >
                <mode.icon className="w-3 h-3 shrink-0" />
                <span>{mode.label}</span>
              </button>
            );
          })}
        </div>
      </div>

      <div role="group" aria-label="Select query token" className="flex flex-wrap items-center gap-1.5">
        {props.tokens.map((tok, i) => {
          const selected = i === props.activeTokenIndex;
          const w = props.activeRow[i] ?? 0;
          return (
            <button
              key={`${tok}-${i}`}
              type="button"
              aria-pressed={selected}
              onClick={() => props.onSelectToken(i)}
              className={`rounded-lg px-2 py-1 text-[11px] font-mono transition border ${
                selected
                  ? 'bg-cyan-500/25 text-white border-cyan-300/75 shadow-[0_0_12px_rgba(34,211,238,0.3)]'
                  : 'bg-slate-950/75 text-slate-300 border-slate-800 hover:border-slate-600'
              }`}
              style={!selected && w > 0.14 ? { borderColor: `${props.accentColor}88` } : undefined}
            >
              {tok}
            </button>
          );
        })}
      </div>
    </div>
  );
}
