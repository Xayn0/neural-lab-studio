import { Eraser, Pause, Play, RotateCcw, Trash2 } from 'lucide-react';
import { sfx } from '../../audio/sfx';

export interface ConvolutionToolbarProps {
  isPlaying: boolean;
  onTogglePlay: () => void;
  onRestart: () => void;
  eraseMode: boolean;
  onToggleErase: () => void;
  onClear: () => void;
}

/** Sweep play/pause and restart, brush mode and clear-canvas buttons. */
export function ConvolutionToolbar(props: ConvolutionToolbarProps) {
  const { isPlaying, eraseMode } = props;
  return (
    <div className="lab-panel rounded-2xl p-2.5 sm:px-3.5 flex flex-wrap items-center justify-between gap-2">
      <div className="flex flex-wrap items-center gap-1.5">
        <button
          type="button"
          data-testid="btn-conv-play"
          aria-pressed={isPlaying}
          onClick={() => {
            sfx.playClick();
            props.onTogglePlay();
          }}
          className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-semibold border transition ${
            isPlaying
              ? 'bg-amber-500/20 text-amber-200 border-amber-400/50'
              : 'bg-cyan-500/20 text-cyan-100 border-cyan-400/50 hover:bg-cyan-500/30'
          }`}
        >
          {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
          <span>{isPlaying ? 'Pause Sweep' : 'Sweep Kernel'}</span>
        </button>
        <button
          type="button"
          data-testid="btn-conv-restart"
          onClick={() => {
            sfx.playClick();
            props.onRestart();
          }}
          className="inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 text-xs font-medium bg-slate-900/80 text-slate-300 border border-slate-700/70 hover:text-white hover:border-slate-500 transition"
        >
          <RotateCcw className="w-3.5 h-3.5" />
          <span>Restart</span>
        </button>
      </div>
      <div className="flex flex-wrap items-center gap-1.5">
        <button
          type="button"
          data-testid="btn-conv-erase"
          aria-pressed={eraseMode}
          onClick={() => {
            sfx.playClick();
            props.onToggleErase();
          }}
          className={`inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 text-xs font-semibold border transition ${
            eraseMode
              ? 'bg-rose-500/20 text-rose-200 border-rose-400/50'
              : 'bg-cyan-500/15 text-cyan-200 border-cyan-400/45'
          }`}
          title="Click or drag on the input grid to draw. Right-click erases."
        >
          <Eraser className="w-3.5 h-3.5" />
          <span>Brush: {eraseMode ? 'Erase' : 'Draw'}</span>
        </button>
        <button
          type="button"
          data-testid="btn-conv-clear"
          onClick={() => {
            sfx.playClick();
            props.onClear();
          }}
          className="inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 text-xs font-medium bg-slate-900/80 text-slate-300 border border-slate-700/70 hover:text-white hover:border-slate-500 transition"
        >
          <Trash2 className="w-3.5 h-3.5" />
          <span>Clear</span>
        </button>
      </div>
    </div>
  );
}
