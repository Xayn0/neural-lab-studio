import { useEffect, useMemo, useRef, useState } from 'react';
import { ArrowDownToLine, ArrowUpFromLine, Compass, Dices, Pause, Play, Wand2 } from 'lucide-react';
import {
  DEFAULT_DIFFUSION_SEED,
  DiffusionEngine,
  SAMPLER_META,
  TARGET_META,
  VIEW_EXTENT,
  meanNearestCenterDistance,
  noiseSchedule,
  type SamplerId,
  type TargetId,
} from '../ml';
import type { CreatorStudioConfig } from '../types/lab';
import { sfx } from '../audio/sfx';
import { drawCreatorCanvasChrome, getCreatorFrameClasses } from './capture/canvasChrome';
import {
  clamp01,
  creatorReserves,
  paintLabBackdrop,
  useAnimatedCanvas,
  type CanvasDrawFn,
} from './useAnimatedCanvas';

export interface DiffusionLabProps {
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  creatorConfig: CreatorStudioConfig;
}

type DiffusionMode = 'reverse' | 'forward';

const SAMPLER_ORDER: SamplerId[] = ['ddpm', 'ddim', 'flow-matching'];
/** Seconds a full t = 1 → 0 (or 0 → 1) sweep takes. */
const SWEEP_SECONDS = 7;
const HUE_BUCKETS = 24;
const FIELD_GRID = 14;
const FONT_MONO = 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace';

const spriteCache = new Map<number, HTMLCanvasElement>();

/** Pre-rendered soft glow dot per hue bucket, so 560 particles cost 560 drawImage calls per frame. */
function glowSprite(bucket: number): HTMLCanvasElement | null {
  const cached = spriteCache.get(bucket);
  if (cached) return cached;
  if (typeof document === 'undefined') return null;
  const sprite = document.createElement('canvas');
  sprite.width = 32;
  sprite.height = 32;
  const sctx = sprite.getContext('2d');
  if (!sctx) return null;
  const hue = (bucket / HUE_BUCKETS) * 360;
  const grad = sctx.createRadialGradient(16, 16, 0, 16, 16, 16);
  grad.addColorStop(0, `hsla(${hue}, 100%, 78%, 0.95)`);
  grad.addColorStop(0.25, `hsla(${hue}, 95%, 62%, 0.55)`);
  grad.addColorStop(1, `hsla(${hue}, 90%, 50%, 0)`);
  sctx.fillStyle = grad;
  sctx.fillRect(0, 0, 32, 32);
  spriteCache.set(bucket, sprite);
  return sprite;
}

/** Smooth cyan → violet → rose gradient over the plane, used to colour a particle by where it ends up. */
function positionHue(x: number, y: number): number {
  const fx = clamp01((x + VIEW_EXTENT) / (2 * VIEW_EXTENT));
  const fy = clamp01((y + VIEW_EXTENT) / (2 * VIEW_EXTENT));
  return (170 + 160 * fx + 50 * fy) % 360;
}

function bucketsOf(points: Float32Array): Uint8Array {
  const out = new Uint8Array(points.length / 2);
  for (let i = 0; i < out.length; i++) {
    out[i] = Math.round((positionHue(points[2 * i], points[2 * i + 1]) / 360) * HUE_BUCKETS) % HUE_BUCKETS;
  }
  return out;
}

interface Scene {
  engine: DiffusionEngine;
  mode: DiffusionMode;
  tRef: { current: number };
  dataBuckets: Uint8Array;
  finalBuckets: Uint8Array;
  showField: boolean;
  targetLabel: string;
  creatorConfig: CreatorStudioConfig;
}

function drawArrow(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  dx: number,
  dy: number,
  color: string,
): void {
  const len = Math.hypot(dx, dy);
  if (len < 0.8) return;
  const ex = x + dx;
  const ey = y + dy;
  const head = Math.min(4.5, len * 0.45);
  const angle = Math.atan2(dy, dx);
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(ex, ey);
  ctx.lineTo(ex - head * Math.cos(angle - 0.5), ey - head * Math.sin(angle - 0.5));
  ctx.moveTo(ex, ey);
  ctx.lineTo(ex - head * Math.cos(angle + 0.5), ey - head * Math.sin(angle + 0.5));
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.2;
  ctx.lineCap = 'round';
  ctx.stroke();
}

function drawDiffusionScene(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  scene: Scene,
): void {
  const { engine, mode, creatorConfig: cfg } = scene;
  const t = clamp01(scene.tRef.current);
  const level = noiseSchedule(t);

  paintLabBackdrop(ctx, width, height, '167, 139, 250');
  const { top, bottom, side } = creatorReserves(width, cfg.showHud, cfg.showFormula, cfg.watermark);
  const barH = 26;
  const plotTop = top;
  const plotBottom = height - bottom - barH;
  const plotSize = Math.max(80, Math.min(width - side * 2, plotBottom - plotTop));
  const cx = width / 2;
  const cy = plotTop + (plotBottom - plotTop) / 2;
  const scale = plotSize / (2 * VIEW_EXTENT);
  const toX = (x: number) => cx + x * scale;
  const toY = (y: number) => cy - y * scale;

  // Plot frame + unit grid
  ctx.save();
  ctx.fillStyle = 'rgba(8, 13, 27, 0.72)';
  ctx.fillRect(cx - plotSize / 2, cy - plotSize / 2, plotSize, plotSize);
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.09)';
  ctx.lineWidth = 1;
  for (let g = -2; g <= 2; g++) {
    ctx.beginPath();
    ctx.moveTo(toX(g), cy - plotSize / 2);
    ctx.lineTo(toX(g), cy + plotSize / 2);
    ctx.moveTo(cx - plotSize / 2, toY(g));
    ctx.lineTo(cx + plotSize / 2, toY(g));
    ctx.stroke();
  }
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.28)';
  ctx.strokeRect(cx - plotSize / 2 + 0.5, cy - plotSize / 2 + 0.5, plotSize - 1, plotSize - 1);

  // Clip everything else to the plot square.
  ctx.beginPath();
  ctx.rect(cx - plotSize / 2, cy - plotSize / 2, plotSize, plotSize);
  ctx.clip();

  // Faint ghost of the target manifold (the mixture component centres).
  const mix = engine.mixture;
  ctx.fillStyle = 'rgba(226, 232, 240, 0.11)';
  for (let k = 0; k < mix.count; k++) {
    ctx.beginPath();
    ctx.arc(toX(mix.centers[2 * k]), toY(mix.centers[2 * k + 1]), 1.6, 0, Math.PI * 2);
    ctx.fill();
  }

  // Vector field: ∇log pₜ (diffusion) or the reverse flow direction (flow matching).
  if (scene.showField) {
    const cell = (2 * VIEW_EXTENT * scale) / FIELD_GRID;
    for (const a of engine.fieldAt(t, FIELD_GRID, FIELD_GRID)) {
      const mag = Math.hypot(a.vx, a.vy);
      if (mag < 1e-9) continue;
      const len = cell * 0.85 * Math.tanh(mag / 1.6);
      const hue = 200 + 120 * Math.tanh(mag / 3);
      drawArrow(
        ctx,
        toX(a.x) - ((a.vx / mag) * len) / 2,
        toY(a.y) + ((a.vy / mag) * len) / 2,
        (a.vx / mag) * len,
        -(a.vy / mag) * len,
        `hsla(${hue}, 90%, 68%, 0.78)`,
      );
    }
  }

  // Particles
  const points = mode === 'reverse' ? engine.reverseAt(t) : engine.forwardView(t);
  const buckets = mode === 'reverse' ? scene.finalBuckets : scene.dataBuckets;
  const radius = Math.max(5, Math.min(11, plotSize * 0.02));
  ctx.globalCompositeOperation = 'lighter';
  for (let i = 0; i < buckets.length; i++) {
    const sprite = glowSprite(buckets[i]);
    if (!sprite) continue;
    ctx.drawImage(sprite, toX(points[2 * i]) - radius, toY(points[2 * i + 1]) - radius, radius * 2, radius * 2);
  }
  ctx.globalCompositeOperation = 'source-over';
  ctx.fillStyle = 'rgba(255, 255, 255, 0.9)';
  for (let i = 0; i < buckets.length; i++) {
    ctx.fillRect(toX(points[2 * i]) - 0.8, toY(points[2 * i + 1]) - 0.8, 1.6, 1.6);
  }
  ctx.restore();

  // Noise-level timeline under the plot: data (t = 0) ←→ noise (t = 1).
  const barY = plotBottom + barH / 2 + 2;
  const barX0 = cx - plotSize / 2;
  const barX1 = cx + plotSize / 2;
  const grad = ctx.createLinearGradient(barX0, 0, barX1, 0);
  grad.addColorStop(0, 'rgba(34, 211, 238, 0.85)');
  grad.addColorStop(1, 'rgba(251, 113, 133, 0.85)');
  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineWidth = 4;
  ctx.strokeStyle = 'rgba(51, 65, 85, 0.8)';
  ctx.beginPath();
  ctx.moveTo(barX0, barY);
  ctx.lineTo(barX1, barY);
  ctx.stroke();
  ctx.strokeStyle = grad;
  ctx.beginPath();
  ctx.moveTo(barX0, barY);
  ctx.lineTo(barX0 + (barX1 - barX0) * t, barY);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(barX0 + (barX1 - barX0) * t, barY, 6, 0, Math.PI * 2);
  ctx.fillStyle = '#f8fafc';
  ctx.shadowColor = 'rgba(167, 139, 250, 0.9)';
  ctx.shadowBlur = 10;
  ctx.fill();
  ctx.shadowBlur = 0;
  ctx.font = `600 9px ${FONT_MONO}`;
  ctx.fillStyle = '#94a3b8';
  ctx.textBaseline = 'top';
  ctx.textAlign = 'left';
  ctx.fillText('DATA t=0', barX0, barY + 8);
  ctx.textAlign = 'right';
  ctx.fillText('NOISE t=1', barX1, barY + 8);
  ctx.restore();

  drawCreatorCanvasChrome(ctx, width, height, cfg, {
    labTitle: 'Diffusion & Flow Matching',
    subtitle: `${scene.targetLabel} · ${SAMPLER_META[engine.sampler].label} · ${
      mode === 'reverse' ? 'Reverse Denoise' : 'Forward Noise'
    }`,
    formula: SAMPLER_META[engine.sampler].formula,
    accentColor: '#a78bfa',
    metrics: [`t=${t.toFixed(2)}`, `σ=${level.sigma.toFixed(2)}`],
  });
}

export function DiffusionLab({ canvasRef, creatorConfig }: DiffusionLabProps) {
  const [target, setTarget] = useState<TargetId>('swiss-roll');
  const [sampler, setSampler] = useState<SamplerId>('ddim');
  const [mode, setMode] = useState<DiffusionMode>('reverse');
  const [seed, setSeed] = useState(DEFAULT_DIFFUSION_SEED);
  const [t, setT] = useState(1);
  const [isPlaying, setIsPlaying] = useState(true);
  const [showField, setShowField] = useState(false);

  const tRef = useRef(1);
  const shownTRef = useRef(1);

  const engine = useMemo(() => new DiffusionEngine({ target, sampler, seed }), [target, sampler, seed]);
  const buckets = useMemo(
    () => ({ data: bucketsOf(engine.getData()), final: bucketsOf(engine.getFinalSamples()) }),
    [engine],
  );

  const targetLabel = TARGET_META.find((m) => m.id === target)?.label ?? target;
  const scene: Scene = {
    engine,
    mode,
    tRef,
    dataBuckets: buckets.data,
    finalBuckets: buckets.final,
    showField,
    targetLabel,
    creatorConfig,
  };
  const draw: CanvasDrawFn = (ctx, w, h) => drawDiffusionScene(ctx, w, h, scene);
  const containerRef = useAnimatedCanvas(canvasRef, draw);

  // Auto-sweeps t toward 0 (reverse denoise) or 1 (forward noising).
  useEffect(() => {
    if (!isPlaying) return;
    let rafId: number | null = null;
    let last = 0;
    const direction = mode === 'reverse' ? -1 : 1;

    const tick = (now: number) => {
      const dt = last ? Math.min(64, now - last) : 16;
      last = now;
      const next = Math.min(1, Math.max(0, tRef.current + (direction * dt) / (SWEEP_SECONDS * 1000)));
      tRef.current = next;
      const finished = direction < 0 ? next <= 0 : next >= 1;
      if (finished || Math.abs(next - shownTRef.current) >= 0.01) {
        shownTRef.current = next;
        setT(next);
      }
      if (finished) {
        setIsPlaying(false);
        sfx.playMilestone();
        return;
      }
      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => {
      if (rafId !== null) window.cancelAnimationFrame(rafId);
    };
  }, [isPlaying, mode]);

  const jumpTo = (value: number) => {
    tRef.current = value;
    shownTRef.current = value;
    setT(value);
  };

  const startSweep = (nextMode: DiffusionMode) => {
    sfx.playClick();
    if (nextMode === 'reverse' && tRef.current <= 0.001) jumpTo(1);
    if (nextMode === 'forward' && tRef.current >= 0.999) jumpTo(0);
    setMode(nextMode);
    setIsPlaying(true);
  };

  const level = noiseSchedule(t);
  const manifoldError = useMemo(
    () => meanNearestCenterDistance(mode === 'reverse' ? engine.reverseAt(t) : engine.forwardView(t), engine.mixture),
    [engine, mode, t],
  );
  const samplerInfo = SAMPLER_META[sampler];

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_350px] gap-4 items-start">
      {/* Left: particle stage */}
      <div className="min-w-0 space-y-3">
        <div className="lab-panel rounded-2xl p-2.5 sm:px-3.5 flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              data-testid="btn-diffusion-play"
              aria-pressed={isPlaying}
              onClick={() => {
                sfx.playClick();
                if (isPlaying) setIsPlaying(false);
                else startSweep(mode);
              }}
              className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-semibold border transition ${
                isPlaying
                  ? 'bg-amber-500/20 text-amber-200 border-amber-400/50'
                  : 'bg-cyan-500/20 text-cyan-100 border-cyan-400/50 hover:bg-cyan-500/30'
              }`}
            >
              {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              <span>{isPlaying ? 'Pause' : 'Play'}</span>
            </button>

            <button
              type="button"
              data-testid="btn-diffusion-forward"
              aria-pressed={mode === 'forward'}
              onClick={() => startSweep('forward')}
              className={`inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 text-xs font-semibold border transition ${
                mode === 'forward'
                  ? 'bg-rose-500/20 text-rose-100 border-rose-400/55'
                  : 'bg-slate-900/90 text-slate-200 border-slate-700/80 hover:border-rose-400/50'
              }`}
            >
              <ArrowUpFromLine className="w-3.5 h-3.5 text-rose-300" />
              <span>Forward Noise</span>
            </button>

            <button
              type="button"
              data-testid="btn-diffusion-reverse"
              aria-pressed={mode === 'reverse'}
              onClick={() => startSweep('reverse')}
              className={`inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 text-xs font-semibold border transition ${
                mode === 'reverse'
                  ? 'bg-cyan-500/20 text-cyan-100 border-cyan-400/55'
                  : 'bg-slate-900/90 text-slate-200 border-slate-700/80 hover:border-cyan-400/50'
              }`}
            >
              <ArrowDownToLine className="w-3.5 h-3.5 text-cyan-300" />
              <span>Reverse Denoise</span>
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              data-testid="btn-diffusion-timelapse"
              onClick={() => {
                sfx.playClick();
                setMode('reverse');
                jumpTo(1);
                setIsPlaying(true);
              }}
              className="inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 text-xs font-semibold bg-gradient-to-r from-violet-500/25 to-cyan-500/25 text-violet-100 border border-violet-400/50 hover:border-violet-300/80 transition"
            >
              <Wand2 className="w-3.5 h-3.5 text-violet-300" />
              <span>Noise → Art</span>
            </button>
            <button
              type="button"
              data-testid="btn-diffusion-field"
              aria-pressed={showField}
              onClick={() => {
                sfx.playClick();
                setShowField((v) => !v);
              }}
              className={`inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 text-xs font-semibold border transition ${
                showField
                  ? 'bg-emerald-500/20 text-emerald-100 border-emerald-400/55'
                  : 'bg-slate-900/80 text-slate-300 border-slate-700/70 hover:text-white hover:border-slate-500'
              }`}
            >
              <Compass className="w-3.5 h-3.5 text-emerald-300" />
              <span>{sampler === 'flow-matching' ? 'Velocity Field' : 'Score Field'}</span>
            </button>
          </div>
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
            aria-label="Diffusion lab canvas: 560 glowing particles move between Gaussian noise and the target manifold as the noise level t changes."
            className="block w-full h-full touch-pan-y"
          />
        </div>

        <p className="text-[11px] text-slate-400 px-1">
          <span className="text-slate-200 font-medium">{samplerInfo.label}:</span> {samplerInfo.description} The
          targets are Gaussian mixtures, so the score / velocity is computed exactly in closed form; a real diffusion
          model would have to learn it with a neural network. Each particle keeps the colour of where it lands.
        </p>
      </div>

      {/* Right: noise schedule, target and sampler controls */}
      <aside className="min-w-0 space-y-3">
        <div className="lab-panel rounded-2xl p-3.5 space-y-3">
          <div className="grid grid-cols-3 gap-2">
            <div className="rounded-xl bg-slate-950/80 border border-slate-800/80 px-2.5 py-2">
              <div className="text-[10px] tracking-wider text-slate-400">t</div>
              <div data-testid="diffusion-t-value" className="text-base font-bold font-mono tabular-nums text-white">
                {t.toFixed(2)}
              </div>
            </div>
            <div className="rounded-xl bg-slate-950/80 border border-slate-800/80 px-2.5 py-2">
              <div className="text-[10px] tracking-wider text-slate-400">σₜ / αₜ</div>
              <div className="text-sm font-bold font-mono tabular-nums text-violet-300 whitespace-nowrap">
                {level.sigma.toFixed(2)} / {level.alpha.toFixed(2)}
              </div>
            </div>
            <div className="rounded-xl bg-slate-950/80 border border-slate-800/80 px-2.5 py-2">
              <div
                className="text-[10px] uppercase tracking-wider text-slate-400"
                title="Mean distance from each particle to its nearest mixture centre"
              >
                Off-Manifold
              </div>
              <div data-testid="diffusion-error" className="text-base font-bold font-mono tabular-nums text-cyan-300">
                {manifoldError.toFixed(2)}
              </div>
            </div>
          </div>

          <label className="block space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
                Noise Schedule <span className="normal-case">(t)</span>
              </span>
              <span className="text-[10px] font-mono text-slate-500">β(t) = {level.beta.toFixed(1)}</span>
            </div>
            <input
              type="range"
              data-testid="diffusion-t-slider"
              min={0}
              max={1}
              step={0.005}
              value={t}
              onChange={(e) => {
                setIsPlaying(false);
                jumpTo(Number(e.target.value));
              }}
              className="w-full lab-range"
            />
            <div className="flex justify-between text-[10px] font-mono text-slate-500">
              <span>0 · clean data</span>
              <span>1 · pure noise</span>
            </div>
          </label>
        </div>

        <div className="lab-panel rounded-2xl p-3.5 space-y-3 text-xs">
          <label className="block space-y-1">
            <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
              Target Manifold
            </span>
            <select
              data-testid="diffusion-target-select"
              value={target}
              onChange={(e) => {
                sfx.playClick();
                setTarget(e.target.value as TargetId);
                jumpTo(1);
                setMode('reverse');
                setIsPlaying(true);
              }}
              className="w-full rounded-xl bg-slate-950/90 border border-slate-700/80 px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-cyan-400/70"
            >
              {TARGET_META.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.label}
                </option>
              ))}
            </select>
          </label>

          <div className="space-y-1.5">
            <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">Sampler</span>
            <div className="grid grid-cols-1 gap-1.5">
              {SAMPLER_ORDER.map((id) => {
                const meta = SAMPLER_META[id];
                const active = sampler === id;
                return (
                  <button
                    key={id}
                    type="button"
                    data-testid={`sampler-${id}`}
                    aria-pressed={active}
                    onClick={() => {
                      sfx.playClick();
                      setSampler(id);
                    }}
                    className={`rounded-xl px-3 py-2 text-left border transition ${
                      active
                        ? 'bg-violet-500/20 text-violet-100 border-violet-400/55'
                        : 'bg-slate-950/75 text-slate-300 border-slate-800 hover:border-slate-600'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-semibold">{meta.label}</span>
                      <span className="text-[10px] font-mono text-slate-400">{meta.kind}</span>
                    </div>
                    <div className="text-[10.5px] font-mono text-slate-400 mt-0.5 break-words">{meta.formula}</div>
                  </button>
                );
              })}
            </div>
          </div>

          <button
            type="button"
            data-testid="btn-diffusion-reseed"
            onClick={() => {
              sfx.playClick();
              setSeed((s) => (s * 48271) % 2147483647);
              jumpTo(1);
              setMode('reverse');
              setIsPlaying(true);
            }}
            className="w-full inline-flex items-center justify-center gap-1.5 rounded-xl px-3 py-2 text-xs font-semibold bg-slate-900/90 text-slate-100 border border-slate-700/80 hover:border-cyan-400/50 transition"
          >
            <Dices className="w-3.5 h-3.5 text-cyan-300" />
            <span>New Noise Seed</span>
          </button>
        </div>
      </aside>
    </div>
  );
}
