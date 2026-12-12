import { Sparkles } from 'lucide-react';
import { ATTENTION_PRESETS } from '../../ml';
import type { AttentionPreset } from '../../types/lab';

export interface AttentionPresetListProps {
  activePresetId: string;
  onSelect: (preset: AttentionPreset) => void;
}

export function AttentionPresetList({ activePresetId, onSelect }: AttentionPresetListProps) {
  return (
    <div className="lab-panel rounded-2xl p-3.5 space-y-2">
      <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
        <Sparkles className="w-3.5 h-3.5 text-cyan-300" />
        <span>Example Sentences</span>
      </div>
      <div className="grid grid-cols-1 gap-1.5">
        {ATTENTION_PRESETS.map((preset) => {
          const active = activePresetId === preset.id;
          return (
            <button
              key={preset.id}
              type="button"
              data-testid={`preset-${preset.id}`}
              onClick={() => onSelect(preset)}
              className={`rounded-xl px-3 py-2 text-left border transition ${
                active
                  ? 'bg-cyan-500/18 text-cyan-100 border-cyan-400/50'
                  : 'bg-slate-950/75 text-slate-300 border-slate-800 hover:border-slate-600 hover:text-white'
              }`}
            >
              <div className="text-xs font-semibold">{preset.title}</div>
              <div className="text-[10.5px] text-slate-400 truncate mt-0.5">{preset.text}</div>
            </button>
          );
        })}
      </div>
    </div>
  );
}
