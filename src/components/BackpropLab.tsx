import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { FastForward, Pause, Play, RotateCcw, Sparkles, Paintbrush, Waves } from 'lucide-react';
import {
  BACKPROP_STORY_EPOCHS,
  BACKPROP_STORY_PRESETS,
  BackpropMlp,
  classifyGradientFlow,
  generateDataset,
  layerGradientStats,
} from '../ml';
import {
  DEFAULT_MLP_CONFIG,
  type ActivationId,
  type CreatorStudioConfig,
  type DataPoint,
  type DatasetId,
  type MlpConfig,
  type NetworkSnapshot,
  type OptimizerId,
  type TrainingPoint,
} from '../types/lab';
import { sfx } from '../audio/sfx';
import { DecisionCanvas, type InspectedNeuron } from './DecisionCanvas';
import { NetworkGraphCanvas } from './NetworkGraphCanvas';

export interface BackpropLabProps {
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  creatorConfig: CreatorStudioConfig;
}

const GRID_RES = 56;
const BOOT_EPOCHS = 25;
const MAX_HISTORY = 240;
/** FIFO cap on the dataset so scribbling on the canvas never degrades training frame rate. */
const MAX_DATA_POINTS = 500;

const DATASETS: Array<{ id: DatasetId; label: string }> = [
  { id: 'spiral', label: 'Two Spirals' },
  { id: 'rings', label: 'Concentric Rings' },
  { id: 'xor', label: 'XOR Quadrants' },
  { id: 'moons', label: 'Interlocking Moons' },
  { id: 'checkerboard', label: 'Checkerboard 3×3' },
  { id: 'clusters', label: 'Gaussian Clusters' },
  { id: 'sine', label: 'Sine Wave Divide' },
  { id: 'custom', label: 'Custom Paint Sandbox' },
];

const ACTIVATIONS: ActivationId[] = ['tanh', 'relu', 'leaky-relu', 'swish', 'gelu'];
const OPTIMIZERS: OptimizerId[] = ['adam', 'adamw', 'rmsprop', 'nesterov', 'momentum', 'sgd'];
const FLOW_VERDICTS = {
  vanishing: { label: 'Vanishing', tone: 'text-rose-300 bg-rose-500/15 border-rose-400/45' },
  healthy: { label: 'Healthy', tone: 'text-emerald-300 bg-emerald-500/15 border-emerald-400/45' },
  exploding: { label: 'Exploding', tone: 'text-amber-300 bg-amber-500/15 border-amber-400/45' },
  idle: { label: 'Idle', tone: 'text-slate-400 bg-slate-900 border-slate-700/70' },
} as const;

function flowLayerLabel(index: number, total: number): string {
  const from = index === 0 ? 'In' : `H${index}`;
  const to = index === total - 1 ? 'Out' : `H${index + 1}`;
  return `${from}→${to}`;
}
const ARCHITECTURES: Array<{ label: string; layers: number[] }> = [
  { label: '[6, 6]', layers: [6, 6] },
  { label: '[8, 8]', layers: [8, 8] },
  { label: '[12, 8]', layers: [12, 8] },
  { label: '[10, 8, 6]', layers: [10, 8, 6] },
];

interface BootState {
  mlp: BackpropMlp;
  data: DataPoint[];
  history: TrainingPoint[];
  snapshot: NetworkSnapshot;
  grid: Float32Array;
}

function createBootState(config: MlpConfig, pretrainEpochs: number): BootState {
  const mlp = new BackpropMlp(config);
  const data = generateDataset(config.dataset, 200, config.noise, config.seed);
  const history = pretrainEpochs > 0 ? mlp.trainEpochs(data, pretrainEpochs) : [];
  if (history.length === 0 && data.length > 0) {
    const initial = mlp.computeLossAndGrads(data);
    history.push({
      epoch: 0,
      loss: initial.loss,
      accuracy: initial.accuracy,
      gradNorm: initial.gradNorm,
    });
  }
  const snapshot = mlp.getSnapshot();
  const grid = mlp.evaluateGrid(GRID_RES);
  return { mlp, data, history, snapshot, grid };
}

function TelemetrySparkline({ history }: { history: TrainingPoint[] }) {
  const w = 260;
  const h = 76;
  const pad = 6;
  const pts = history.slice(-120);

  if (pts.length < 2) {
    return (
      <div className="h-[76px] flex items-center justify-center text-[11px] text-slate-500 font-mono">
        Collecting epoch telemetry...
      </div>
    );
  }

  const maxLoss = Math.max(0.8, ...pts.map((p) => p.loss));
  const toX = (i: number) => pad + (i / (pts.length - 1)) * (w - pad * 2);
  const lossPoints = pts
    .map((p, i) => `${toX(i).toFixed(1)},${(h - pad - (Math.min(p.loss, maxLoss) / maxLoss) * (h - pad * 2)).toFixed(1)}`)
    .join(' ');
  const accPoints = pts
    .map((p, i) => `${toX(i).toFixed(1)},${(h - pad - Math.max(0, Math.min(1, p.accuracy)) * (h - pad * 2)).toFixed(1)}`)
    .join(' ');

  return (
    <svg
      viewBox={`0 0 ${w} ${h}`}
      className="w-full h-[76px] overflow-visible"
      role="img"
      aria-label="Loss and accuracy training telemetry curve"
    >
      <line x1={pad} y1={h / 2} x2={w - pad} y2={h / 2} stroke="rgba(148,163,184,0.12)" strokeDasharray="3 3" />
      <polyline
        fill="none"
        stroke="#f43f5e"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
        points={lossPoints}
      />
      <polyline
        fill="none"
        stroke="#22d3ee"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
        points={accPoints}
      />
    </svg>
  );
}

export function BackpropLab({ canvasRef, creatorConfig }: BackpropLabProps) {
  const bootRef = useRef<BootState | null>(null);
  if (!bootRef.current) {
    bootRef.current = createBootState(DEFAULT_MLP_CONFIG, BOOT_EPOCHS);
  }

  const mlpRef = useRef<BackpropMlp>(bootRef.current.mlp);
  const dataRef = useRef<DataPoint[]>(bootRef.current.data);

  const [config, setConfig] = useState<MlpConfig>(() => ({
    ...DEFAULT_MLP_CONFIG,
    hiddenLayers: [...DEFAULT_MLP_CONFIG.hiddenLayers],
  }));
  const [dataPoints, setDataPoints] = useState<DataPoint[]>(() => bootRef.current!.data);
  const [history, setHistory] = useState<TrainingPoint[]>(() => bootRef.current!.history);
  const [snapshot, setSnapshot] = useState<NetworkSnapshot>(() => bootRef.current!.snapshot);
  const [grid, setGrid] = useState<Float32Array>(() => bootRef.current!.grid);
  const [inspectedNeuron, setInspectedNeuron] = useState<InspectedNeuron | null>(null);
  const [paintLabel, setPaintLabel] = useState<0 | 1>(1);
  const [isPlaying, setIsPlaying] = useState(false);
  const [isTimelapsing, setIsTimelapsing] = useState(false);
  const [activeStory, setActiveStory] = useState<string | null>(null);

  const refreshVisuals = useCallback(() => {
    const mlp = mlpRef.current;
    setSnapshot(mlp.getSnapshot());
    setGrid(mlp.evaluateGrid(GRID_RES));
  }, []);

  const rebuildLab = useCallback(
    (nextConfig: MlpConfig, pretrainEpochs: number, keepCustomData = false) => {
      setIsPlaying(false);
      setIsTimelapsing(false);
      setInspectedNeuron(null);

      const mlp = new BackpropMlp(nextConfig);
      const nextData = keepCustomData
        ? dataRef.current
        : generateDataset(nextConfig.dataset, 200, nextConfig.noise, nextConfig.seed);
      const nextHistory = pretrainEpochs > 0 ? mlp.trainEpochs(nextData, pretrainEpochs) : [];
      if (nextHistory.length === 0 && nextData.length > 0) {
        const eval0 = mlp.computeLossAndGrads(nextData);
        nextHistory.push({
          epoch: 0,
          loss: eval0.loss,
          accuracy: eval0.accuracy,
          gradNorm: eval0.gradNorm,
        });
      }

      mlpRef.current = mlp;
      dataRef.current = nextData;
      setConfig(nextConfig);
      setDataPoints(nextData);
      setHistory(nextHistory);
      setSnapshot(mlp.getSnapshot());
      setGrid(mlp.evaluateGrid(GRID_RES));
    },
    [],
  );

  // Continuous play / timelapse loop
  useEffect(() => {
    if (!isPlaying && !isTimelapsing) return;

    let rafId: number | null = null;
    let lastTick = 0;

    const loop = (now: number) => {
      const interval = isTimelapsing ? 16 : 32;
      if (now - lastTick >= interval) {
        lastTick = now;
        const mlp = mlpRef.current;
        const stepCount = isTimelapsing ? 3 : 2;
        const points = mlp.trainEpochs(dataRef.current, stepCount);
        const last = points[points.length - 1];
        if (last) {
          sfx.playEpochPulse(last.loss);
          setHistory((prev) => {
            const merged = [...prev, ...points];
            return merged.length > MAX_HISTORY ? merged.slice(merged.length - MAX_HISTORY) : merged;
          });
        }
        refreshVisuals();

        if (isTimelapsing && mlp.getEpoch() >= 200) {
          setIsTimelapsing(false);
          sfx.playMilestone();
          return;
        }
      }
      rafId = window.requestAnimationFrame(loop);
    };

    rafId = window.requestAnimationFrame(loop);
    return () => {
      if (rafId !== null) window.cancelAnimationFrame(rafId);
    };
  }, [isPlaying, isTimelapsing, refreshVisuals]);

  const handleBurst50 = () => {
    sfx.playClick();
    const pts = mlpRef.current.trainEpochs(dataRef.current, 50);
    setHistory((prev) => {
      const merged = [...prev, ...pts];
      return merged.length > MAX_HISTORY ? merged.slice(merged.length - MAX_HISTORY) : merged;
    });
    refreshVisuals();
    const last = pts[pts.length - 1];
    if (last && last.accuracy >= 0.94) {
      sfx.playMilestone();
    }
  };

  const handleTimelapse = () => {
    sfx.playClick();
    rebuildLab(config, 0, config.dataset === 'custom');
    setIsTimelapsing(true);
  };

  const handleReset = () => {
    sfx.playClick();
    rebuildLab(config, 0, false);
  };

  const handlePaintPoint = useCallback(
    (x: number, y: number, label: 0 | 1) => {
      sfx.playPaintPoint(label);
      const grown = [...dataRef.current, { x, y, label }];
      const nextPoints = grown.length > MAX_DATA_POINTS ? grown.slice(grown.length - MAX_DATA_POINTS) : grown;
      dataRef.current = nextPoints;
      setDataPoints(nextPoints);

      const pt = mlpRef.current.stepEpoch(nextPoints);
      setHistory((prev) => {
        const merged = [...prev, pt];
        return merged.length > MAX_HISTORY ? merged.slice(merged.length - MAX_HISTORY) : merged;
      });
      refreshVisuals();
    },
    [refreshVisuals],
  );

  const neuronGrid = useMemo(() => {
    if (!inspectedNeuron) return null;
    return mlpRef.current.evaluateNeuronGrid(
      inspectedNeuron.layerIdx,
      inspectedNeuron.neuronIdx,
      GRID_RES,
    );
  }, [inspectedNeuron, snapshot]);

  const flowStats = useMemo(() => layerGradientStats(snapshot.weightGrads), [snapshot]);
  const flowVerdict = FLOW_VERDICTS[classifyGradientFlow(flowStats)];

  const latest = history[history.length - 1];
  const displayEpoch = snapshot.epoch;
  const displayLoss = latest?.loss ?? snapshot.loss;
  const displayAccuracy = latest?.accuracy ?? snapshot.accuracy;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_350px] gap-4 items-start">
      {/* Left: Main Decision Boundary Stage */}
      <div className="min-w-0 space-y-3">
        {/* Compact Action Toolbar */}
        <div className="lab-panel rounded-2xl p-2.5 sm:px-3.5 flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              data-testid="btn-backprop-play"
              onClick={() => {
                sfx.playClick();
                setIsTimelapsing(false);
                setIsPlaying((p) => !p);
              }}
              className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-semibold border transition ${
                isPlaying
                  ? 'bg-amber-500/20 text-amber-200 border-amber-400/50'
                  : 'bg-cyan-500/20 text-cyan-100 border-cyan-400/50 hover:bg-cyan-500/30'
              }`}
            >
              {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              <span>{isPlaying ? 'Pause' : 'Train'}</span>
            </button>

            <button
              type="button"
              data-testid="btn-backprop-burst"
              onClick={handleBurst50}
              className="inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 text-xs font-semibold bg-slate-900/90 text-slate-100 border border-slate-700/80 hover:border-cyan-400/50 transition"
            >
              <FastForward className="w-3.5 h-3.5 text-cyan-300" />
              <span>+50 Epochs</span>
            </button>

            <button
              type="button"
              data-testid="btn-backprop-timelapse"
              onClick={handleTimelapse}
              className={`inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 text-xs font-semibold border transition ${
                isTimelapsing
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
              onClick={handleReset}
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
              setPaintLabel((l) => (l === 1 ? 0 : 1));
            }}
            className={`inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 text-xs font-semibold border transition ${
              paintLabel === 1
                ? 'bg-cyan-500/15 text-cyan-200 border-cyan-400/45'
                : 'bg-rose-500/15 text-rose-200 border-rose-400/45'
            }`}
            title="Click or drag on canvas to paint points. Right-click paints Rose."
          >
            <Paintbrush className="w-3.5 h-3.5" />
            <span>Paint: {paintLabel === 1 ? 'Cyan' : 'Rose'}</span>
          </button>
        </div>

        {/* Main HiDPI Decision Boundary Canvas */}
        <DecisionCanvas
          canvasRef={canvasRef}
          grid={grid}
          gridResolution={GRID_RES}
          neuronGrid={neuronGrid}
          inspectedNeuron={inspectedNeuron}
          dataPoints={dataPoints}
          epoch={displayEpoch}
          loss={displayLoss}
          accuracy={displayAccuracy}
          mlpConfig={config}
          creatorConfig={creatorConfig}
          paintLabel={paintLabel}
          onPaintPoint={handlePaintPoint}
        />

        <p className="text-[11px] text-slate-400 px-1">
          Click or drag on the boundary plane to paint live training samples (right-click paints Rose). Hover or tap any hidden neuron to inspect its feature slice.
        </p>
      </div>

      {/* Right: Live Telemetry, Network Graph & Hyperparameters */}
      <aside className="min-w-0 space-y-3">
        {/* Live Metrics + Sparkline */}
        <div className="lab-panel rounded-2xl p-3.5 space-y-3">
          <div className="grid grid-cols-3 gap-2">
            <div className="rounded-xl bg-slate-950/80 border border-slate-800/80 px-2.5 py-2">
              <div className="text-[10px] uppercase tracking-wider text-slate-400">Epoch</div>
              <div
                data-testid="epoch-counter"
                className="text-base font-bold font-mono tabular-nums text-white"
              >
                {displayEpoch}
              </div>
            </div>
            <div className="rounded-xl bg-slate-950/80 border border-slate-800/80 px-2.5 py-2">
              <div className="text-[10px] uppercase tracking-wider text-slate-400">BCE Loss</div>
              <div
                data-testid="loss-stat"
                className="text-base font-bold font-mono tabular-nums text-rose-300"
              >
                {displayLoss.toFixed(3)}
              </div>
            </div>
            <div className="rounded-xl bg-slate-950/80 border border-slate-800/80 px-2.5 py-2">
              <div className="text-[10px] uppercase tracking-wider text-slate-400">Accuracy</div>
              <div
                data-testid="accuracy-stat"
                className="text-base font-bold font-mono tabular-nums text-cyan-300"
              >
                {(displayAccuracy * 100).toFixed(1)}%
              </div>
            </div>
          </div>

          <div className="rounded-xl bg-slate-950/75 border border-slate-800/80 p-2">
            <div className="flex items-center justify-between text-[10px] font-mono text-slate-400 mb-1 px-1">
              <span className="text-rose-300">● Loss</span>
              <span className="text-cyan-300">● Accuracy</span>
            </div>
            <TelemetrySparkline history={history} />
          </div>
        </div>

        {/* Interactive Network Graph */}
        <div className="lab-panel rounded-2xl p-3.5 space-y-2">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
              Live Weight &amp; Gradient Graph
            </h2>
            {inspectedNeuron ? (
              <span className="text-[10px] font-mono text-amber-200 bg-amber-500/15 border border-amber-400/40 rounded-md px-1.5 py-0.5">
                L{inspectedNeuron.layerIdx}·N{inspectedNeuron.neuronIdx}
              </span>
            ) : (
              <span className="text-[10px] text-slate-500">Hover neuron</span>
            )}
          </div>
          <NetworkGraphCanvas
            snapshot={snapshot}
            isTraining={isPlaying || isTimelapsing}
            inspectedNeuron={inspectedNeuron}
            onInspectNeuron={setInspectedNeuron}
          />
        </div>

        {/* Per-Layer Gradient Flow */}
        <div data-testid="gradient-flow-panel" className="lab-panel rounded-2xl p-3.5 space-y-2.5">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-300 inline-flex items-center gap-1.5">
              <Waves className="w-3.5 h-3.5 text-cyan-300" />
              <span>Gradient Flow</span>
            </h2>
            <span
              data-testid="gradient-flow-verdict"
              className={`text-[10px] font-mono font-semibold px-1.5 py-0.5 rounded-md border ${flowVerdict.tone}`}
            >
              {flowVerdict.label}
            </span>
          </div>
          <div className="space-y-1.5">
            {flowStats.map((stat, i) => (
              <div key={i} className="grid grid-cols-[48px_minmax(0,1fr)_52px] items-center gap-2">
                <span className="text-[10px] font-mono text-slate-400 truncate">
                  {flowLayerLabel(i, flowStats.length)}
                </span>
                <div className="h-2 rounded-full bg-slate-900 overflow-hidden">
                  <div
                    data-testid={`gradient-flow-bar-${i}`}
                    className="h-full rounded-full transition-all duration-150"
                    style={{
                      width: `${Math.max(2, stat.relative * 100)}%`,
                      backgroundColor:
                        stat.relative < 0.12 ? '#fb7185' : stat.relative < 0.4 ? '#fbbf24' : '#34d399',
                    }}
                  />
                </div>
                <span className="text-[10px] font-mono tabular-nums text-slate-300 text-right">
                  {stat.rms.toExponential(1)}
                </span>
              </div>
            ))}
          </div>
          <p className="text-[10.5px] text-slate-500 leading-snug">
            RMS of ∂L/∂W per weight matrix. Bars near the input shrinking next to the output bar means the
            signal is vanishing on its way back.
          </p>
        </div>

        {/* Hyperparameters */}
        <div className="lab-panel rounded-2xl p-3.5 space-y-3 text-xs">
          {/* Viral Story Presets */}
          <div className="space-y-1.5">
            <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold inline-flex items-center gap-1.5">
              <Sparkles className="w-3.5 h-3.5 text-violet-300" />
              Story Presets
            </span>
            <div className="grid grid-cols-2 gap-1.5">
              {BACKPROP_STORY_PRESETS.map((story) => {
                const active = activeStory === story.id;
                return (
                  <button
                    key={story.id}
                    type="button"
                    data-testid={`backprop-story-${story.id}`}
                    aria-pressed={active}
                    title={story.blurb}
                    onClick={() => {
                      sfx.playClick();
                      setActiveStory(story.id);
                      rebuildLab(
                        {
                          ...config,
                          ...story.patch,
                          hiddenLayers: [...story.patch.hiddenLayers],
                        },
                        BACKPROP_STORY_EPOCHS,
                        false,
                      );
                    }}
                    className={`rounded-lg px-2 py-1.5 text-left border transition ${
                      active
                        ? 'bg-violet-500/20 text-violet-100 border-violet-400/55'
                        : 'bg-slate-950/75 text-slate-300 border-slate-800 hover:border-slate-600'
                    }`}
                  >
                    <div className="text-[11px] font-semibold">{story.label}</div>
                    <div className="text-[10px] font-mono text-slate-400">{story.layers}</div>
                  </button>
                );
              })}
            </div>
            {activeStory && (
              <p className="text-[10.5px] text-slate-400 leading-snug">
                {BACKPROP_STORY_PRESETS.find((st) => st.id === activeStory)?.blurb}
              </p>
            )}
          </div>

          {/* Dataset */}
          <label className="block space-y-1">
            <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
              Dataset
            </span>
            <select
              data-testid="dataset-select"
              value={config.dataset}
              onChange={(e) => {
                sfx.playClick();
                setActiveStory(null);
                const dataset = e.target.value as DatasetId;
                const next = { ...config, dataset };
                rebuildLab(next, dataset === 'custom' ? 10 : BOOT_EPOCHS, false);
              }}
              className="w-full rounded-xl bg-slate-950/90 border border-slate-700/80 px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-cyan-400/70"
            >
              {DATASETS.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.label}
                </option>
              ))}
            </select>
          </label>

          {/* Activation */}
          <div className="space-y-1.5">
            <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
              Activation
            </span>
            <div className="grid grid-cols-3 gap-1.5">
              {ACTIVATIONS.map((act) => {
                const active = config.activation === act;
                return (
                  <button
                    key={act}
                    type="button"
                    onClick={() => {
                      sfx.playClick();
                      setActiveStory(null);
                      rebuildLab({ ...config, activation: act }, BOOT_EPOCHS, config.dataset === 'custom');
                    }}
                    className={`rounded-lg py-1.5 text-[11px] font-mono font-semibold border transition ${
                      active
                        ? 'bg-cyan-500/20 text-cyan-200 border-cyan-400/50'
                        : 'bg-slate-950/75 text-slate-400 border-slate-800 hover:text-slate-200'
                    }`}
                  >
                    {act}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Optimizer */}
          <div className="space-y-1.5">
            <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
              Optimizer
            </span>
            <div className="grid grid-cols-3 gap-1.5">
              {OPTIMIZERS.map((opt) => {
                const active = config.optimizer === opt;
                return (
                  <button
                    key={opt}
                    type="button"
                    onClick={() => {
                      sfx.playClick();
                      setActiveStory(null);
                      rebuildLab({ ...config, optimizer: opt }, BOOT_EPOCHS, config.dataset === 'custom');
                    }}
                    className={`rounded-lg py-1.5 text-[11px] font-mono font-semibold border transition ${
                      active
                        ? 'bg-violet-500/20 text-violet-200 border-violet-400/50'
                        : 'bg-slate-950/75 text-slate-400 border-slate-800 hover:text-slate-200'
                    }`}
                  >
                    {opt}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Hidden Architecture */}
          <div className="space-y-1.5">
            <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
              Hidden Architecture
            </span>
            <div className="grid grid-cols-2 gap-1.5">
              {ARCHITECTURES.map((arch) => {
                const key = arch.layers.join(',');
                const active = config.hiddenLayers.join(',') === key;
                return (
                  <button
                    key={key}
                    type="button"
                    onClick={() => {
                      sfx.playClick();
                      setActiveStory(null);
                      rebuildLab(
                        { ...config, hiddenLayers: [...arch.layers] },
                        BOOT_EPOCHS,
                        config.dataset === 'custom',
                      );
                    }}
                    className={`rounded-lg py-1.5 text-[11px] font-mono font-semibold border transition ${
                      active
                        ? 'bg-emerald-500/18 text-emerald-200 border-emerald-400/45'
                        : 'bg-slate-950/75 text-slate-400 border-slate-800 hover:text-slate-200'
                    }`}
                  >
                    {arch.label}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Learning Rate */}
          <label className="block space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
                Learning Rate
              </span>
              <span className="font-mono tabular-nums text-cyan-300">
                {config.learningRate.toFixed(3)}
              </span>
            </div>
            <input
              type="range"
              min={0.005}
              max={0.25}
              step={0.005}
              value={config.learningRate}
              onChange={(e) => {
                const lr = Number(e.target.value);
                const next = { ...config, learningRate: lr };
                setConfig(next);
                mlpRef.current.setLearningRate(lr);
              }}
              className="w-full lab-range"
            />
          </label>

          {/* L2 Regularization */}
          <label className="block space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
                L2 Regularization <span className="normal-case">(λ)</span>
              </span>
              <span className="font-mono tabular-nums text-emerald-300">
                {config.l2Reg.toFixed(4)}
              </span>
            </div>
            <input
              type="range"
              data-testid="l2-slider"
              min={0}
              max={0.05}
              step={0.0005}
              value={config.l2Reg}
              onChange={(e) => {
                const l2Reg = Number(e.target.value);
                setActiveStory(null);
                setConfig({ ...config, l2Reg });
                mlpRef.current.setL2Reg(l2Reg);
              }}
              className="w-full lab-range"
            />
            <div className="flex justify-between text-[10px] font-mono text-slate-500">
              <span>0 (free to overfit)</span>
              <span>0.05 (strong decay)</span>
            </div>
          </label>
        </div>
      </aside>
    </div>
  );
}
