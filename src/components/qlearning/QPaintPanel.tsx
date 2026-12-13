import { Eraser, Flag, Flame, MapPin, MousePointer2, Square } from 'lucide-react';
import type { PaintTool } from '../../ml';
import { sfx } from '../../audio/sfx';

export type BrushId = PaintTool | 'none';

const TOOLS: Array<{ id: BrushId; label: string; icon: typeof Square }> = [
  { id: 'none', label: 'Off', icon: MousePointer2 },
  { id: 'wall', label: 'Wall', icon: Square },
  { id: 'lava', label: 'Lava', icon: Flame },
  { id: 'goal', label: 'Goal', icon: Flag },
  { id: 'start', label: 'Start', icon: MapPin },
  { id: 'erase', label: 'Erase', icon: Eraser },
];

export function QPaintPanel({ tool, onTool }: { tool: BrushId; onTool: (tool: BrushId) => void }) {
  return (
    <div className="lab-panel rounded-2xl p-3.5 space-y-2 text-xs">
      <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">Paint Brush</span>
      <div className="grid grid-cols-3 gap-1.5">
        {TOOLS.map((entry) => {
          const Icon = entry.icon;
          const active = tool === entry.id;
          return (
            <button
              key={entry.id}
              type="button"
              data-testid={`ql-tool-${entry.id}`}
              aria-pressed={active}
              onClick={() => {
                sfx.playClick();
                onTool(entry.id);
              }}
              className={`inline-flex items-center justify-center gap-1.5 rounded-lg py-1.5 text-[11px] font-semibold border transition ${
                active
                  ? 'bg-cyan-500/20 text-cyan-100 border-cyan-400/55'
                  : 'bg-slate-950/75 text-slate-300 border-slate-800 hover:border-slate-600'
              }`}
            >
              <Icon className="w-3 h-3 shrink-0" />
              <span>{entry.label}</span>
            </button>
          );
        })}
      </div>
      <p className="text-[10.5px] text-slate-500 leading-snug">
        Any edit clears the Q-table so the agent relearns the new world. The start tile can be moved but not
        overwritten.
      </p>
    </div>
  );
}
