import { useEffect, useRef, useState } from 'react';
import {
  DEFAULT_QL_PARAMS,
  QLearningEngine,
  createArena,
  type AlgoId,
  type ArenaId,
  type GreedyPath,
  type QStats,
} from '../../ml';

const STATS_EVERY_N_FRAMES = 6;

/**
 * Owns the QLearningEngine (in a ref, mutated in place) plus the hyper-parameters and the
 * throttled stats snapshot that React renders. While `isPlaying`, `speed` environment steps run
 * per animation frame.
 */
export function useQLearning() {
  const [arenaId, setArenaId] = useState<ArenaId>('cliff');
  const [algo, setAlgoState] = useState<AlgoId>(DEFAULT_QL_PARAMS.algo);
  const [alpha, setAlphaState] = useState(DEFAULT_QL_PARAMS.alpha);
  const [gamma, setGammaState] = useState(DEFAULT_QL_PARAMS.gamma);
  const [epsilon, setEpsilonState] = useState(DEFAULT_QL_PARAMS.epsilon);
  const [speed, setSpeed] = useState(6);
  const [isPlaying, setIsPlaying] = useState(true);

  const engineRef = useRef<QLearningEngine | null>(null);
  if (!engineRef.current) engineRef.current = new QLearningEngine(createArena('cliff'), DEFAULT_QL_PARAMS);

  const [stats, setStats] = useState<QStats>(() => engineRef.current!.getStats());
  const [greedy, setGreedy] = useState<GreedyPath>(() => engineRef.current!.greedyPath());

  const refreshStats = () => {
    const engine = engineRef.current!;
    setStats(engine.getStats());
    setGreedy(engine.greedyPath());
  };

  useEffect(() => {
    if (!isPlaying) return;
    let rafId: number | null = null;
    let frame = 0;
    const tick = () => {
      const engine = engineRef.current;
      if (engine) {
        for (let i = 0; i < speed; i++) engine.step();
        frame++;
        if (frame % STATS_EVERY_N_FRAMES === 0) {
          setStats(engine.getStats());
          setGreedy(engine.greedyPath());
        }
      }
      rafId = window.requestAnimationFrame(tick);
    };
    rafId = window.requestAnimationFrame(tick);
    return () => {
      if (rafId !== null) window.cancelAnimationFrame(rafId);
    };
  }, [isPlaying, speed]);

  const rebuildArena = (id: ArenaId) => {
    engineRef.current = new QLearningEngine(createArena(id), { algo, alpha, gamma, epsilon });
    setArenaId(id);
    refreshStats();
  };

  /** Runs `episodes` full episodes synchronously; returns the new stats. */
  const runEpisodes = (episodes: number): QStats => {
    const result = engineRef.current!.runEpisodes(episodes);
    setStats(result);
    setGreedy(engineRef.current!.greedyPath());
    return result;
  };

  const resetLearning = () => {
    engineRef.current!.resetLearning();
    refreshStats();
  };

  const setAlgo = (id: AlgoId) => {
    setAlgoState(id);
    engineRef.current!.setParams({ algo: id });
    engineRef.current!.resetLearning();
    refreshStats();
  };

  const setAlpha = (v: number) => {
    setAlphaState(v);
    engineRef.current!.setParams({ alpha: v });
  };
  const setGamma = (v: number) => {
    setGammaState(v);
    engineRef.current!.setParams({ gamma: v });
  };
  const setEpsilon = (v: number) => {
    setEpsilonState(v);
    engineRef.current!.setParams({ epsilon: v });
  };

  return {
    engineRef,
    arenaId,
    algo,
    alpha,
    gamma,
    epsilon,
    speed,
    isPlaying,
    stats,
    greedy,
    setSpeed,
    setIsPlaying,
    setAlgo,
    setAlpha,
    setGamma,
    setEpsilon,
    rebuildArena,
    runEpisodes,
    resetLearning,
    refreshStats,
  };
}

export type QLearningController = ReturnType<typeof useQLearning>;
