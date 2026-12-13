import { useRef, useState } from 'react';
import { FastForward, Pause, Play, RotateCcw, Trophy } from 'lucide-react';
import { ARENA_ORDER, createArena, type ArenaId } from '../ml';
import type { CreatorStudioConfig } from '../types/lab';
import { sfx } from '../audio/sfx';
import { getCreatorFrameClasses } from './capture/canvasChrome';
import { useAnimatedCanvas, type CanvasDrawFn } from './useAnimatedCanvas';
import { drawQScene, type GridLayout, type Scene } from './qlearning/drawQScene';
import { QPaintPanel, type BrushId } from './qlearning/QPaintPanel';
import { QParamsPanel } from './qlearning/QParamsPanel';
import { QStatsPanel } from './qlearning/QStatsPanel';
import { useQLearning } from './qlearning/useQLearning';

export interface QLearningLabProps {
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  creatorConfig: CreatorStudioConfig;
}

const ARENA_NAMES: Record<ArenaId, string> = Object.fromEntries(
  ARENA_ORDER.map((id) => [id, createArena(id).name]),
) as Record<ArenaId, string>;

export function QLearningLab({ canvasRef, creatorConfig }: QLearningLabProps) {
  const ql = useQLearning();
  const { engineRef, arenaId, algo, isPlaying } = ql;
  const [tool, setTool] = useState<BrushId>('none');
  const layoutRef = useRef<GridLayout | null>(null);
  const paintingRef = useRef<{ active: boolean; lastKey: number }>({ active: false, lastKey: -1 });

  const scene: Scene = {
    engine: engineRef.current!,
    algo,
    arenaName: ARENA_NAMES[arenaId],
    creatorConfig,
  };
  const draw: CanvasDrawFn = (ctx, w, h, t) => drawQScene(ctx, w, h, t, scene, layoutRef);
  const containerRef = useAnimatedCanvas(canvasRef, draw);

  const paintAtPointer = (e: React.PointerEvent<HTMLCanvasElement>): void => {
    const layout = layoutRef.current;
    const canvas = canvasRef.current;
    const engine = engineRef.current;
    if (!layout || !canvas || !engine || tool === 'none') return;
    const bounds = canvas.getBoundingClientRect();
    const cx = Math.floor((e.clientX - bounds.left - layout.x) / layout.cell);
    const cy = Math.floor((e.clientY - bounds.top - layout.y) / layout.cell);
    if (cx < 0 || cy < 0 || cx >= engine.width || cy >= engine.height) return;
    const key = cy * engine.width + cx;
    if (key === paintingRef.current.lastKey) return;
    paintingRef.current.lastKey = key;
    if (engine.paintCell(cx, cy, tool)) {
      sfx.playPaintPoint(tool === 'lava' ? 0 : 1);
      ql.refreshStats();
    }
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_350px] gap-4 items-start">
      {/* Left: arena stage */}
      <div className="min-w-0 space-y-3">
        <div className="lab-panel rounded-2xl p-2.5 sm:px-3.5 flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              data-testid="btn-ql-play"
              aria-pressed={isPlaying}
              onClick={() => {
                sfx.playClick();
                ql.setIsPlaying((p) => !p);
              }}
              className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-semibold border transition ${
                isPlaying
                  ? 'bg-amber-500/20 text-amber-200 border-amber-400/50'
                  : 'bg-cyan-500/20 text-cyan-100 border-cyan-400/50 hover:bg-cyan-500/30'
              }`}
            >
              {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              <span>{isPlaying ? 'Pause' : 'Learn'}</span>
            </button>

            <button
              type="button"
              data-testid="btn-ql-burst"
              onClick={() => {
                sfx.playClick();
                const result = ql.runEpisodes(100);
                if (result.successRate >= 0.9) sfx.playMilestone();
              }}
              className="inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 text-xs font-semibold bg-slate-900/90 text-slate-100 border border-slate-700/80 hover:border-cyan-400/50 transition"
            >
              <FastForward className="w-3.5 h-3.5 text-cyan-300" />
              <span>+100 Episodes</span>
            </button>

            <button
              type="button"
              data-testid="btn-ql-reset"
              onClick={() => {
                sfx.playClick();
                ql.resetLearning();
              }}
              className="inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 text-xs font-medium bg-slate-900/80 text-slate-300 border border-slate-700/70 hover:text-white hover:border-slate-500 transition"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>Reset Q</span>
            </button>
          </div>

          <button
            type="button"
            data-testid="btn-ql-restore-arena"
            onClick={() => {
              sfx.playClick();
              ql.rebuildArena(arenaId);
            }}
            className="inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 text-xs font-medium bg-slate-900/80 text-slate-300 border border-slate-700/70 hover:text-white hover:border-slate-500 transition"
          >
            <Trophy className="w-3.5 h-3.5 text-amber-300" />
            <span>Restore Arena</span>
          </button>
        </div>

        <div
          ref={containerRef}
          className={`relative rounded-2xl overflow-hidden border border-slate-800/90 bg-[#060913] shadow-[0_0_40px_rgba(2,6,23,0.9)] select-none ${getCreatorFrameClasses(
            creatorConfig.aspect,
          )}`}
        >
          <canvas
            ref={canvasRef}
            data-testid="lab-canvas"
            aria-label="Q-learning arena canvas: per-cell Q-value triangles, optimal policy arrows and the learning agent. Pick a paint brush, then click or drag to edit the map."
            className={`block w-full h-full ${tool === 'none' ? 'cursor-default touch-pan-y' : 'cursor-crosshair touch-none'}`}
            onPointerDown={(e) => {
              if (tool === 'none') return;
              e.currentTarget.setPointerCapture?.(e.pointerId);
              paintingRef.current = { active: true, lastKey: -1 };
              paintAtPointer(e);
            }}
            onPointerMove={(e) => {
              if (paintingRef.current.active) paintAtPointer(e);
            }}
            onPointerUp={() => {
              paintingRef.current = { active: false, lastKey: -1 };
            }}
            onPointerCancel={() => {
              paintingRef.current = { active: false, lastKey: -1 };
            }}
          />
        </div>

        <p className="text-[11px] text-slate-400 px-1">
          <span className="text-slate-200 font-medium">{ARENA_NAMES[arenaId]}:</span>{' '}
          {createArena(arenaId).blurb} Choose a brush on the right, then click or drag on the grid to paint walls,
          lava or goals.
        </p>
      </div>

      {/* Right: live stats and hyperparameters */}
      <aside className="min-w-0 space-y-3">
        <QStatsPanel stats={ql.stats} greedy={ql.greedy} />
        <QParamsPanel ql={ql} arenaNames={ARENA_NAMES} />
        <QPaintPanel tool={tool} onTool={setTool} />
      </aside>
    </div>
  );
}
