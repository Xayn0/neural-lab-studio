import { Dice5, FlaskConical, GraduationCap, Info, PenTool } from 'lucide-react';
import type { AttentionWeightSource } from '../../types/lab';

const MODES: Array<{ id: AttentionWeightSource; label: string; icon: typeof Info }> = [
  { id: 'handcrafted', label: 'Hand-crafted', icon: PenTool },
  { id: 'random', label: 'Random init', icon: Dice5 },
  { id: 'trained', label: 'Trained (toy task)', icon: GraduationCap },
];

const BADGE: Record<AttentionWeightSource, { text: string; tone: string }> = {
  handcrafted: {
    text: 'Hand-crafted interpretable features, not learned weights',
    tone: 'bg-amber-500/12 text-amber-200 border-amber-400/40',
  },
  random: {
    text: 'Random, untrained weights: attention before any learning',
    tone: 'bg-slate-500/12 text-slate-200 border-slate-400/40',
  },
  trained: {
    text: 'Learned weights, trained in your browser on a synthetic task',
    tone: 'bg-emerald-500/12 text-emerald-200 border-emerald-400/40',
  },
};

function ExplainerBody({ mode }: { mode: AttentionWeightSource }) {
  if (mode === 'handcrafted') {
    return (
      <>
        <p>
          <strong className="text-slate-100">Computed exactly:</strong> the scores QKᵀ/(τ√dₖ), the causal mask, the
          softmax and the per-row entropy.
        </p>
        <p>
          <strong className="text-slate-100">Made by hand:</strong> the 16-d token embeddings come from hand-written
          word lists (for example, "fragile" is listed as an object cue and "tripped" as an agent cue). A hand-written
          rule copies those cues onto pronouns, and the four heads' W<sub>Q</sub>/W<sub>K</sub> matrices were set by
          hand. So the Winograd "it → crate / robot" flip is built in, not learned, and sentences that use words
          outside the lists get mostly diffuse attention. This mode is a readable picture of how Q/K geometry turns
          into attention weights. It is not a model of how a trained Transformer behaves.
        </p>
      </>
    );
  }
  if (mode === 'random') {
    return (
      <p>
        Each word gets a seeded Gaussian embedding plus the sinusoidal positional encoding from Vaswani et al. (2017),
        and each head gets Gaussian W<sub>Q</sub>, W<sub>K</sub>, W<sub>V</sub> with variance 1/d<sub>model</sub>.
        Nothing is trained, so the patterns carry no meaning. Compare the entropy and the arcs with the other two
        modes.
      </p>
    );
  }
  return (
    <p>
      A one-layer, two-head attention model (learned token and position embeddings, W<sub>Q</sub>, W<sub>K</sub>,
      W<sub>V</sub> and a linear read-out) starts from random weights and is trained with Adam on random digit
      sequences. Gradients are derived by hand and unit-tested against finite differences. Press Train and watch the
      heatmap turn into the pattern the task needs. It is a toy: 8 tokens, 10 symbols, about 1.2k parameters.
    </p>
  );
}

export interface AttentionModeHeaderProps {
  mode: AttentionWeightSource;
  onChange: (mode: AttentionWeightSource) => void;
}

/** Weight-source switch plus a disclosure of what is (and isn't) real in the current mode. */
export function AttentionModeHeader({ mode, onChange }: AttentionModeHeaderProps) {
  const badge = BADGE[mode];
  return (
    <div className="lab-panel rounded-2xl p-3 space-y-2.5" data-testid="attention-mode-header">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div
          role="group"
          aria-label="Attention weights source"
          className="inline-flex flex-wrap items-center gap-0.5 rounded-xl bg-slate-950/85 p-0.5 border border-slate-800/90"
        >
          {MODES.map((m) => {
            const active = m.id === mode;
            return (
              <button
                key={m.id}
                type="button"
                data-testid={`attention-mode-${m.id}`}
                aria-pressed={active}
                onClick={() => onChange(m.id)}
                className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-[11px] font-semibold border transition ${
                  active
                    ? 'bg-cyan-500/20 text-cyan-100 border-cyan-400/50'
                    : 'text-slate-400 border-transparent hover:text-slate-200'
                }`}
              >
                <m.icon className="w-3.5 h-3.5 shrink-0" />
                <span>{m.label}</span>
              </button>
            );
          })}
        </div>
        <span
          data-testid="attention-weights-badge"
          className={`inline-flex items-center gap-1.5 rounded-lg border px-2 py-1 text-[11px] font-semibold ${badge.tone}`}
        >
          <FlaskConical className="w-3.5 h-3.5 shrink-0" />
          {badge.text}
        </span>
      </div>
      <details className="group text-[11.5px] leading-relaxed text-slate-400" open={mode === 'handcrafted'}>
        <summary className="cursor-pointer select-none inline-flex items-center gap-1.5 text-slate-300 font-semibold">
          <Info className="w-3.5 h-3.5 text-cyan-300" />
          What is real in this mode?
        </summary>
        <div className="mt-1.5 space-y-1.5" data-testid="attention-explainer">
          <ExplainerBody mode={mode} />
        </div>
      </details>
    </div>
  );
}
