import { FastForward, Paintbrush, Pause, Play, RotateCcw, Sparkles } from 'lucide-react';
import { sfx } from '../../audio/sfx';
import type { BackpropController } from './useBackpropTraining';

/** Train / +50 epochs / timelapse / reset buttons and the paint-colour toggle. */
export function BackpropToolbar({ bp }: { bp: BackpropController }) {
  return (
    <div className="lab-panel rounded-2xl p-2.5 sm:px-3.5 flex flex-wrap items-center justify-between gap-2">
      <div className="flex flex-wrap items-center gap-1.5">
        <button
          type="button"
          data-testid="btn-backprop-play"
          onClick={() => {
            sfx.playClick();
            bp.setIsTimelapsing(false);
            bp.setIsPlaying((p) => !p);
          }}
          className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-semibold border transition ${
            bp.isPlaying
              ? 'bg-amber-500/20 text-amber-200 border-amber-400/50'
              : 'bg-cyan-500/20 text-cyan-100 border-cyan-400/50 hover:bg-cyan-500/30'
          }`}
        >
          {bp.isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
          <span>{bp.isPlaying ? 'Pause' : 'Train'}</span>
        </button>

        <button
          type="button"
          data-testid="btn-backprop-burst"
          onClick={bp.handleBurst50}
          className="inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 text-xs font-semibold bg-slate-900/90 text-slate-100 border border-slate-700/80 hover:border-cyan-400/50 transition"
        >
          <FastForward className="w-3.5 h-3.5 text-cyan-300" />
          <span>+50 Epochs</span>
        </button>

        <button
          type="button"
          data-testid="btn-backprop-timelapse"
          onClick={bp.handleTimelapse}
          className={`inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 text-xs font-semibold border transition ${
            bp.isTimelapsing
              ? 'bg-violet-500/25 text-violet-100 border-violet-400/60'
              : 'bg-slate-900/90 text-slate-200 border-slate-700/80 hover:border-violet-400/50'
          }`}
        >
          <Sparkles className="w-3.5 h-3.5 text-violet-300" />
          <span>Timelapse 0→200</span>
        </button>

        <button
          type="button"
          data-testid="btn-backprop-reset"
          onClick={bp.handleReset}
          className="inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 text-xs font-medium bg-slate-900/80 text-slate-300 border border-slate-700/70 hover:text-white hover:border-slate-500 transition"
        >
          <RotateCcw className="w-3.5 h-3.5" />
          <span>Reset</span>
        </button>
      </div>

      <button
        type="button"
        onClick={() => {
          sfx.playClick();
          bp.setPaintLabel((l) => (l === 1 ? 0 : 1));
        }}
        className={`inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 text-xs font-semibold border transition ${
          bp.paintLabel === 1
            ? 'bg-cyan-500/15 text-cyan-200 border-cyan-400/45'
            : 'bg-rose-500/15 text-rose-200 border-rose-400/45'
        }`}
        title="Click or drag on canvas to paint points. Right-click paints Rose."
      >
        <Paintbrush className="w-3.5 h-3.5" />
        <span>Paint: {bp.paintLabel === 1 ? 'Cyan' : 'Rose'}</span>
      </button>
    </div>
  );
}
