import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Layers, Pause, Play, RotateCcw, Sparkles, Trophy } from 'lucide-react';
import {
  LANDSCAPE_META,
  LANDSCAPE_STORY_PRESETS,
  OPTIMIZER_ORDER,
  OptimizerRaceEngine,
  RACER_META,
} from '../ml';
import {
  DEFAULT_LANDSCAPE_CONFIG,
  type CreatorStudioConfig,
  type LandscapeConfig,
  type LandscapeId,
  type LrScheduleId,
  type OptimizerId,
  type OptimizerRacerState,
  type SurfaceGrid,
} from '../types/lab';
import { sfx } from '../audio/sfx';
import { Landscape3DCanvas } from './Landscape3DCanvas';

export interface LandscapeLabProps {
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  creatorConfig: CreatorStudioConfig;
}

const SURFACE_RESOLUTION = 34;
const LANDSCAPE_ORDER: LandscapeId[] = [
  'saddle',
  'rosenbrock',
  'beale',
  'himmelblau',
  'rastrigin',
  'ackley',
  'styblinski',
  'double-well',
];
const OPTIMIZER_IDS: readonly OptimizerId[] = OPTIMIZER_ORDER;
const LR_SCHEDULES: Array<{ id: LrScheduleId; label: string; title: string }> = [
  { id: 'constant', label: 'Constant', title: 'η stays fixed for the whole race' },
  { id: 'cosine', label: 'Cosine', title: 'η anneals along a half cosine to ~2%' },
  { id: 'warmup-cosine', label: 'Warmup+Cos', title: 'Linear warmup, then cosine annealing' },
];

interface RaceBoot {
  engine: OptimizerRaceEngine;
  surface: SurfaceGrid;
  racers: OptimizerRacerState[];
}

function createRaceBoot(config: LandscapeConfig): RaceBoot {
  const engine = new OptimizerRaceEngine(config);
  // Warm up a few steps so trails are glowing immediately on entry
  const racers = engine.step(8);
  const surface = engine.getSurface(SURFACE_RESOLUTION);
  return { engine, surface, racers };
}

export function LandscapeLab({ canvasRef, creatorConfig }: LandscapeLabProps) {
  const bootRef = useRef<RaceBoot | null>(null);
  if (!bootRef.current) {
    bootRef.current = createRaceBoot(DEFAULT_LANDSCAPE_CONFIG);
  }

  const engineRef = useRef<OptimizerRaceEngine>(bootRef.current.engine);
  const [config, setConfig] = useState<LandscapeConfig>(() => ({
    ...DEFAULT_LANDSCAPE_CONFIG,
    enabledRacers: { ...DEFAULT_LANDSCAPE_CONFIG.enabledRacers },
  }));
  const [surface, setSurface] = useState<SurfaceGrid>(() => bootRef.current!.surface);
  const [racers, setRacers] = useState<OptimizerRacerState[]>(() => bootRef.current!.racers);
  const [isPlaying, setIsPlaying] = useState(true);
  const [showContourFloor, setShowContourFloor] = useState(false);
  const [activeStory, setActiveStory] = useState<string | null>(null);

  // Smooth auto-play animation cadence
  useEffect(() => {
    if (!isPlaying) return;
    let rafId: number | null = null;
    let lastTick = 0;

    const tick = (now: number) => {
      if (now - lastTick >= 55) {
        lastTick = now;
        const nextRacers = engineRef.current.step(1);
        setRacers(nextRacers);
        if (nextRacers.length > 0 && nextRacers.every((r) => r.converged || r.step >= 260)) {
          setIsPlaying(false);
          sfx.playMilestone();
          return;
        }
      }
      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => {
      if (rafId !== null) window.cancelAnimationFrame(rafId);
    };
  }, [isPlaying]);

  const applyPatch = useCallback((patch: Partial<LandscapeConfig>, refreshSurface = false) => {
    engineRef.current.reset(patch);
    const updatedCfg = engineRef.current.getConfig();
    setConfig(updatedCfg);
    if (refreshSurface) {
      setSurface(engineRef.current.getSurface(SURFACE_RESOLUTION));
    }
    setRacers(engineRef.current.getRacers());
    setIsPlaying(true);
  }, []);

  const handleDropAt = useCallback((x: number, y: number) => {
    sfx.playRacerDrop();
    engineRef.current.dropAt(x, y);
    setConfig(engineRef.current.getConfig());
    setRacers(engineRef.current.getRacers());
    setIsPlaying(true);
  }, []);

  const handleReset = () => {
    sfx.playClick();
    engineRef.current.reset();
    setRacers(engineRef.current.getRacers());
    setIsPlaying(true);
  };

  const toggleRacer = (id: OptimizerId) => {
    sfx.playClick();
    const currentEnabled = config.enabledRacers;
    const enabledCount = OPTIMIZER_IDS.filter((k) => currentEnabled[k]).length;
    if (currentEnabled[id] && enabledCount <= 1) return;
    applyPatch({
      enabledRacers: {
        ...currentEnabled,
        [id]: !currentEnabled[id],
      },
    });
  };

  const sortedRacers = useMemo(
    () => [...racers].sort((a, b) => a.z - b.z),
    [racers],
  );

  const meta = LANDSCAPE_META[config.landscape];

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_350px] gap-4 items-start">
      {/* Left: 3D Landscape Stage */}
      <div className="min-w-0 space-y-3">
        {/* Toolbar */}
        <div className="lab-panel rounded-2xl p-2.5 sm:px-3.5 flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              data-testid="btn-landscape-play"
              onClick={() => {
                sfx.playClick();
                setIsPlaying((p) => !p);
              }}
              className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-semibold border transition ${
                isPlaying
                  ? 'bg-amber-500/20 text-amber-200 border-amber-400/50'
                  : 'bg-cyan-500/20 text-cyan-100 border-cyan-400/50 hover:bg-cyan-500/30'
              }`}
            >
              {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              <span>{isPlaying ? 'Pause Race' : 'Resume Race'}</span>
            </button>

            <button
              type="button"
              data-testid="btn-landscape-reset"
              onClick={handleReset}
              className="inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 text-xs font-medium bg-slate-900/80 text-slate-300 border border-slate-700/70 hover:text-white hover:border-slate-500 transition"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>Reset</span>
            </button>

            <button
              type="button"
              data-testid="btn-contour-floor"
              aria-pressed={showContourFloor}
              onClick={() => {
                sfx.playClick();
                setShowContourFloor((v) => !v);
              }}
              className={`inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 text-xs font-semibold border transition ${
                showContourFloor
                  ? 'bg-emerald-500/20 text-emerald-100 border-emerald-400/55'
                  : 'bg-slate-900/80 text-slate-300 border-slate-700/70 hover:text-white hover:border-slate-500'
              }`}
            >
              <Layers className="w-3.5 h-3.5 text-emerald-300" />
              <span>Contour Floor</span>
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {OPTIMIZER_IDS.map((id) => {
              const enabled = config.enabledRacers[id];
              const info = RACER_META[id];
              return (
                <button
                  key={id}
                  type="button"
                  aria-pressed={enabled}
                  onClick={() => toggleRacer(id)}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-2 py-1 text-[11px] font-mono font-semibold border transition ${
                    enabled
                      ? 'bg-slate-900/95 text-slate-100 border-slate-600/90'
                      : 'bg-slate-950/50 text-slate-500 border-slate-800/70 opacity-60'
                  }`}
                >
                  <span
                    className="w-2 h-2 rounded-full shrink-0"
                    style={{ backgroundColor: info.color }}
                  />
                  <span>{info.label}</span>
                </button>
              );
            })}
          </div>
        </div>

        {/* 3D Terrain Canvas */}
        <Landscape3DCanvas
          canvasRef={canvasRef}
          landscapeId={config.landscape}
          surface={surface}
          racers={racers}
          creatorConfig={creatorConfig}
          showContourFloor={showContourFloor}
          onDropAt={handleDropAt}
        />

        <p className="text-[11px] text-slate-400 px-1">
          <span className="text-slate-200 font-medium">{meta.name}:</span> {meta.tagline} Drag to orbit 3D view, or click anywhere on the surface to drop all active optimizers.
        </p>
      </div>

      {/* Right: Live Race Leaderboard & Surface Controls */}
      <aside className="min-w-0 space-y-3">
        {/* Leaderboard */}
        <div
          data-testid="racer-leaderboard"
          className="lab-panel rounded-2xl p-3.5 space-y-2.5"
        >
          <div className="flex items-center justify-between">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-300 inline-flex items-center gap-1.5">
              <Trophy className="w-3.5 h-3.5 text-amber-300" />
              <span>Live Race Leaderboard</span>
            </h2>
            <span className="text-[10px] font-mono text-slate-400">Sorted by Loss L(x,y)</span>
          </div>

          <div className="space-y-2">
            {sortedRacers.map((racer, idx) => (
              <div
                key={racer.id}
                className="rounded-xl bg-slate-950/80 border border-slate-800/80 px-3 py-2 space-y-1"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <span className="text-[10px] font-mono text-slate-500 w-4">#{idx + 1}</span>
                    <span
                      className="w-2.5 h-2.5 rounded-full shrink-0"
                      style={{
                        backgroundColor: racer.color,
                        boxShadow: `0 0 8px ${racer.color}`,
                      }}
                    />
                    <span className="text-xs font-semibold text-slate-100 truncate">
                      {racer.label}
                    </span>
                  </div>
                  <span
                    className={`text-[10px] font-mono px-1.5 py-0.5 rounded-md border ${
                      racer.converged
                        ? 'bg-emerald-500/15 text-emerald-300 border-emerald-400/40'
                        : racer.diverged
                          ? 'bg-rose-500/15 text-rose-300 border-rose-400/40'
                          : 'bg-slate-900 text-slate-400 border-slate-700/70'
                    }`}
                  >
                    {racer.converged ? 'Converged' : racer.diverged ? 'Boundary' : `Step ${racer.step}`}
                  </span>
                </div>

                <div className="grid grid-cols-3 gap-2 text-[11px] font-mono tabular-nums pt-0.5">
                  <div>
                    <span className="text-slate-500 block text-[9.5px]">L(x,y)</span>
                    <span className="text-slate-100 font-semibold">{racer.z.toFixed(4)}</span>
                  </div>
                  <div>
                    <span className="text-slate-500 block text-[9.5px]">‖∇L‖</span>
                    <span className="text-cyan-300">{racer.gradNorm.toFixed(3)}</span>
                  </div>
                  <div className="text-right">
                    <span className="text-slate-500 block text-[9.5px]">Step</span>
                    <span className="text-slate-300">{racer.step}</span>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Landscape & Optimizer Controls */}
        <div className="lab-panel rounded-2xl p-3.5 space-y-3 text-xs">
          {/* Viral Story Presets */}
          <div className="space-y-1.5">
            <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold inline-flex items-center gap-1.5">
              <Sparkles className="w-3.5 h-3.5 text-violet-300" />
              Story Presets
            </span>
            <div className="grid grid-cols-2 gap-1.5">
              {LANDSCAPE_STORY_PRESETS.map((story) => {
                const active = activeStory === story.id;
                return (
                  <button
                    key={story.id}
                    type="button"
                    data-testid={`landscape-story-${story.id}`}
                    aria-pressed={active}
                    title={story.blurb}
                    onClick={() => {
                      sfx.playClick();
                      setActiveStory(story.id);
                      applyPatch(story.patch, true);
                    }}
                    className={`rounded-lg px-2 py-1.5 text-left text-[11px] font-semibold border transition ${
                      active
                        ? 'bg-violet-500/20 text-violet-100 border-violet-400/55'
                        : 'bg-slate-950/75 text-slate-300 border-slate-800 hover:border-slate-600'
                    }`}
                  >
                    {story.label}
                  </button>
                );
              })}
            </div>
            {activeStory && (
              <p className="text-[10.5px] text-slate-400 leading-snug">
                {LANDSCAPE_STORY_PRESETS.find((st) => st.id === activeStory)?.blurb}
              </p>
            )}
          </div>

          <label className="block space-y-1">
            <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
              Loss Surface
            </span>
            <select
              data-testid="landscape-select"
              value={config.landscape}
              onChange={(e) => {
                sfx.playClick();
                setActiveStory(null);
                const landscape = e.target.value as LandscapeId;
                applyPatch({ landscape }, true);
              }}
              className="w-full rounded-xl bg-slate-950/90 border border-slate-700/80 px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-cyan-400/70"
            >
              {LANDSCAPE_ORDER.map((id) => (
                <option key={id} value={id}>
                  {LANDSCAPE_META[id].name}
                </option>
              ))}
            </select>
          </label>

          <label className="block space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
                Learning Rate <span className="normal-case">(η)</span>
              </span>
              <span className="font-mono tabular-nums text-cyan-300">
                {config.learningRate.toFixed(3)}
              </span>
            </div>
            <input
              type="range"
              min={0.005}
              max={0.4}
              step={0.005}
              value={config.learningRate}
              onChange={(e) => applyPatch({ learningRate: Number(e.target.value) })}
              className="w-full lab-range"
            />
          </label>

          <div className="space-y-1.5">
            <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
              LR Schedule
            </span>
            <div className="grid grid-cols-3 gap-1.5">
              {LR_SCHEDULES.map((sched) => {
                const active = config.lrSchedule === sched.id;
                return (
                  <button
                    key={sched.id}
                    type="button"
                    data-testid={`lr-schedule-${sched.id}`}
                    aria-pressed={active}
                    title={sched.title}
                    onClick={() => {
                      sfx.playClick();
                      applyPatch({ lrSchedule: sched.id });
                    }}
                    className={`rounded-lg py-1.5 text-[10.5px] font-mono font-semibold border transition ${
                      active
                        ? 'bg-cyan-500/20 text-cyan-200 border-cyan-400/50'
                        : 'bg-slate-950/75 text-slate-400 border-slate-800 hover:text-slate-200'
                    }`}
                  >
                    {sched.label}
                  </button>
                );
              })}
            </div>
          </div>

          <label className="block space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
                Momentum <span className="normal-case">(β)</span>
              </span>
              <span className="font-mono tabular-nums text-amber-300">
                {config.momentum.toFixed(2)}
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={0.98}
              step={0.02}
              value={config.momentum}
              onChange={(e) => applyPatch({ momentum: Number(e.target.value) })}
              className="w-full lab-range"
            />
          </label>

          <label className="block space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
                Gradient Noise <span className="normal-case">(σ)</span>
              </span>
              <span className="font-mono tabular-nums text-violet-300">
                {config.noiseSigma.toFixed(2)}
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={0.3}
              step={0.01}
              value={config.noiseSigma}
              onChange={(e) => applyPatch({ noiseSigma: Number(e.target.value) })}
              className="w-full lab-range"
            />
          </label>
        </div>
      </aside>
    </div>
  );
}
