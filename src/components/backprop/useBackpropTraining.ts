import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { BackpropMlp, generateDataset } from '../../ml';
import {
  DEFAULT_MLP_CONFIG,
  type DataPoint,
  type MlpConfig,
  type NetworkSnapshot,
  type TrainingPoint,
} from '../../types/lab';
import { sfx } from '../../audio/sfx';
import type { InspectedNeuron } from '../DecisionCanvas';

export const GRID_RES = 56;
export const BOOT_EPOCHS = 25;
const MAX_HISTORY = 240;
/** FIFO cap on the dataset so scribbling on the canvas never degrades training frame rate. */
const MAX_DATA_POINTS = 500;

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
/**
 * State and training loop of the Backprop Arena: the MLP and dataset live in refs (mutated by
 * training), while snapshots, the decision-boundary grid and the loss history are React state.
 */
export function useBackpropTraining() {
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

  const latest = history[history.length - 1];
  return {
    mlpRef,
    config,
    setConfig,
    dataPoints,
    history,
    snapshot,
    grid,
    neuronGrid,
    inspectedNeuron,
    setInspectedNeuron,
    paintLabel,
    setPaintLabel,
    isPlaying,
    setIsPlaying,
    isTimelapsing,
    setIsTimelapsing,
    activeStory,
    setActiveStory,
    rebuildLab,
    handleBurst50,
    handleTimelapse,
    handleReset,
    handlePaintPoint,
    displayEpoch: snapshot.epoch,
    displayLoss: latest?.loss ?? snapshot.loss,
    displayAccuracy: latest?.accuracy ?? snapshot.accuracy,
  };
}

export type BackpropController = ReturnType<typeof useBackpropTraining>;
