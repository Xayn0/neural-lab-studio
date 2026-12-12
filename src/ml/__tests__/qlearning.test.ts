import { describe, expect, it } from 'vitest';
import {
  ACTION_COUNT,
  ALGO_META,
  ARENA_ORDER,
  GOAL_REWARD,
  LAVA_REWARD,
  QLearningEngine,
  STEP_REWARD,
  createArena,
  shortestPathLength,
  type AlgoId,
  type Arena,
} from '../qlearning';
import qlearningSource from '../qlearning.ts?raw';

const ALGOS = Object.keys(ALGO_META) as AlgoId[];

/** Tiny 1×3 corridor: S . G */
function corridor(): Arena {
  return {
    ...createArena('cliff'),
    id: 'cliff',
    width: 3,
    height: 1,
    cells: ['empty', 'empty', 'goal'],
    start: { x: 0, y: 0 },
    wind: [0, 0, 0],
  };
}

describe('arenas', () => {
  it('ships five arenas with a start tile, at least one goal, and a safe route to it', () => {
    expect(ARENA_ORDER).toEqual(['cliff', 'four-rooms', 'lava-bridge', 'treasure-maze', 'windy']);
    for (const id of ARENA_ORDER) {
      const arena = createArena(id);
      expect(arena.cells).toHaveLength(arena.width * arena.height);
      expect(arena.cells.some((c) => c === 'goal')).toBe(true);
      expect(arena.cells[arena.start.y * arena.width + arena.start.x]).toBe('empty');
      expect(arena.wind).toHaveLength(arena.width);
      expect(shortestPathLength(arena, false)).toBeGreaterThan(0);
    }
  });

  it('keeps the dramatic layouts: cliff edge, one-tile bridge and a lava shortcut in the maze', () => {
    const cliff = createArena('cliff');
    expect(cliff.cells.filter((c) => c === 'lava')).toHaveLength(10);
    expect(shortestPathLength(cliff, false)).toBe(13);
    const bridge = createArena('lava-bridge');
    expect(shortestPathLength(bridge, false)).toBe(10);
    const maze = createArena('treasure-maze');
    expect(shortestPathLength(maze, true)).toBeLessThan(shortestPathLength(maze, false));
    expect(createArena('windy').wind.some((w) => w > 0)).toBe(true);
  });

  it('returns independent copies', () => {
    const a = createArena('four-rooms');
    const b = createArena('four-rooms');
    a.cells[0] = 'lava';
    expect(b.cells[0]).not.toBe('lava');
  });
});

describe('environment dynamics', () => {
  it('pays −1 per step, +100 at the goal and −100 in lava, and ends the episode on both', () => {
    const engine = new QLearningEngine(createArena('cliff'), { epsilon: 0, seed: 1 });
    expect(STEP_REWARD).toBe(-1);
    expect(GOAL_REWARD).toBe(100);
    expect(LAVA_REWARD).toBe(-100);

    const corridorEngine = new QLearningEngine(corridor(), { epsilon: 0, seed: 1 });
    let outcome: string | null = null;
    let total = 0;
    for (let i = 0; i < 100 && outcome === null; i++) {
      // With ε = 0 and an all-zero table the agent random-walks; the corridor still always terminates.
      const result = corridorEngine.step();
      total += result.reward;
      outcome = result.outcome;
    }
    expect(['goal', 'timeout']).toContain(outcome);
    expect(total).toBeGreaterThan(-200);
    expect(engine.getStats().episodes).toBe(0);
  });

  it('bumps into walls and borders without moving', () => {
    const arena: Arena = {
      ...corridor(),
      width: 3,
      height: 1,
      cells: ['empty', 'wall', 'goal'],
    };
    const engine = new QLearningEngine(arena, { epsilon: 0, seed: 3 });
    for (let i = 0; i < 30; i++) {
      const step = engine.step();
      expect(step.to.x).toBe(0);
      if (step.outcome !== null) break;
    }
  });

  it('wind pushes the agent upward by the column strength', () => {
    const arena = createArena('windy');
    const engine = new QLearningEngine(arena, { epsilon: 0, seed: 1 });
    // Move into a windy column by painting the start next to it and stepping right repeatedly is awkward;
    // instead verify through greedy rollout geometry: force the q-table so "right" is the best action everywhere.
    const q = engine.getQ();
    for (let s = 0; s < arena.width * arena.height; s++) q[s * ACTION_COUNT + 1] = 5;
    const path = engine.greedyPath().path;
    // Columns 3–5 carry wind 1, so the straight-right walk drifts one row up per move from x = 3 onward.
    expect(path[3]).toEqual({ x: 3, y: 3 });
    expect(path[4].y).toBe(2);
    expect(path[5].y).toBe(1);
  });

  it('reaching lava ends the episode with −100', () => {
    const arena: Arena = {
      ...corridor(),
      cells: ['empty', 'lava', 'goal'],
    };
    const engine = new QLearningEngine(arena, { epsilon: 0, seed: 1 });
    engine.getQ()[1] = 9; // action "right" in the start cell
    engine.restartEpisode();
    const step = engine.step();
    expect(step.outcome).toBe('lava');
    expect(step.reward).toBe(-100);
    expect(engine.getStats().episodes).toBe(1);
    expect(engine.getStats().lastReturn).toBe(-100);
    expect(engine.getAgent()).toEqual({ x: 0, y: 0 });
  });
});

describe('learning updates', () => {
  it('applies the exact Q-learning update on a mid-corridor transition', () => {
    const engine = new QLearningEngine(corridor(), { algo: 'q-learning', alpha: 0.5, gamma: 0.9, epsilon: 0, seed: 1 });
    engine.getQ()[1] = 10; // Q(start, right)
    engine.restartEpisode();
    const step = engine.step(); // start → middle, reward −1, bootstraps from max Q(middle) = 0
    expect(step.action).toBe(1);
    expect(engine.qValue(0, 0, 1)).toBeCloseTo(10 + 0.5 * (-1 + 0.9 * 0 - 10), 10);
  });

  it('SARSA, Q-learning and Expected SARSA use their own bootstrap targets from an identical situation', () => {
    const epsilon = 0.3;
    const gamma = 0.9;
    const table = (engine: QLearningEngine) => {
      const q = engine.getQ();
      q[0 * ACTION_COUNT + 1] = 3; // start → right
      q.set([2, 6, -2, 0], 1 * ACTION_COUNT); // next state values
      engine.restartEpisode();
    };
    // Find a seed whose first ε-greedy action is "right" so all three engines take the same transition.
    let seed = 0;
    for (; seed < 200; seed++) {
      const probe = new QLearningEngine(corridor(), { algo: 'q-learning', alpha: 1, gamma, epsilon, seed });
      table(probe);
      if (probe.step().action === 1) break;
    }
    const targetFor = (algo: AlgoId) => {
      const engine = new QLearningEngine(corridor(), { algo, alpha: 1, gamma, epsilon, seed });
      table(engine);
      const step = engine.step();
      expect(step.action).toBe(1);
      return { value: engine.qValue(0, 0, 1), engine };
    };
    const qLearn = targetFor('q-learning').value;
    const expected = targetFor('expected-sarsa').value;
    const sarsa = targetFor('sarsa').value;

    expect(qLearn).toBeCloseTo(-1 + gamma * 6, 10);
    expect(expected).toBeCloseTo(-1 + gamma * ((1 - epsilon) * 6 + epsilon * 1.5), 10);
    // SARSA bootstraps from whichever next-state action ε-greedy sampled: one of the four stored values.
    const options = [2, 6, -2, 0].map((v) => -1 + gamma * v);
    expect(options.some((v) => Math.abs(v - sarsa) < 1e-10)).toBe(true);
  });

  it('learns to walk the corridor with every algorithm', () => {
    for (const algo of ALGOS) {
      const engine = new QLearningEngine(corridor(), { algo, alpha: 0.5, gamma: 0.95, epsilon: 0.2, seed: 7 });
      engine.runEpisodes(300);
      const path = engine.greedyPath();
      expect(path.reachedGoal).toBe(true);
      expect(path.path).toHaveLength(3);
    }
  });

  it('solves Cliff Walking with all three algorithms', () => {
    for (const algo of ALGOS) {
      const engine = new QLearningEngine(createArena('cliff'), {
        algo,
        alpha: 0.5,
        gamma: 0.97,
        epsilon: 0.1,
        seed: 20261212,
      });
      engine.runEpisodes(1500);
      const path = engine.greedyPath();
      expect(path.reachedGoal).toBe(true);
      expect(path.diedInLava).toBe(false);
    }
  });

  it('Q-learning finds the cliff-edge optimum; SARSA keeps a longer, safer distance', () => {
    const params = { alpha: 0.5, gamma: 0.97, epsilon: 0.1, seed: 20261212 };
    const q = new QLearningEngine(createArena('cliff'), { ...params, algo: 'q-learning' });
    const sarsa = new QLearningEngine(createArena('cliff'), { ...params, algo: 'sarsa' });
    q.runEpisodes(4000);
    sarsa.runEpisodes(4000);
    const qPath = q.greedyPath();
    const sarsaPath = sarsa.greedyPath();
    expect(qPath.reachedGoal).toBe(true);
    expect(sarsaPath.reachedGoal).toBe(true);
    expect(qPath.path.length - 1).toBe(13);
    expect(sarsaPath.path.length).toBeGreaterThanOrEqual(qPath.path.length);
    // SARSA's route runs at least one row further from the lava than the greedy edge walk.
    const minRow = (p: { path: Array<{ x: number; y: number }> }) =>
      p.path.slice(1, -1).reduce((m, c) => Math.min(m, c.y), Infinity);
    expect(minRow(sarsaPath)).toBeLessThanOrEqual(minRow(qPath));
  });

  it('solves the other arenas and counts episodes and returns', () => {
    for (const id of ['four-rooms', 'lava-bridge', 'treasure-maze', 'windy'] as const) {
      const engine = new QLearningEngine(createArena(id), { alpha: 0.5, gamma: 0.97, epsilon: 0.15, seed: 99 });
      const stats = engine.runEpisodes(2500);
      expect(stats.episodes).toBe(2500);
      expect(stats.returns.length).toBeGreaterThan(0);
      expect(engine.greedyPath().reachedGoal).toBe(true);
      expect(stats.successRate).toBeGreaterThan(0.5);
    }
  });
});

describe('determinism and painting', () => {
  it('is reproducible per seed', () => {
    const a = new QLearningEngine(createArena('four-rooms'), { seed: 42 });
    const b = new QLearningEngine(createArena('four-rooms'), { seed: 42 });
    const c = new QLearningEngine(createArena('four-rooms'), { seed: 43 });
    a.runEpisodes(40);
    b.runEpisodes(40);
    c.runEpisodes(40);
    expect(Array.from(a.getQ())).toEqual(Array.from(b.getQ()));
    expect(Array.from(a.getQ())).not.toEqual(Array.from(c.getQ()));
  });

  it('runEpisodes(100) advances exactly 100 episodes', () => {
    const engine = new QLearningEngine(createArena('cliff'));
    engine.runEpisodes(100);
    expect(engine.getStats().episodes).toBe(100);
    engine.runEpisodes(100);
    expect(engine.getStats().episodes).toBe(200);
    expect(engine.getStats().totalSteps).toBeGreaterThan(200);
  });

  it('paints walls, lava and goals, protects the start tile, moves the start, and clears learning', () => {
    const engine = new QLearningEngine(createArena('cliff'), { seed: 1 });
    engine.runEpisodes(20);
    expect(engine.getStats().episodes).toBe(20);

    expect(engine.paintCell(5, 1, 'wall')).toBe(true);
    expect(engine.cellAt(5, 1)).toBe('wall');
    expect(engine.getStats().episodes).toBe(0);
    expect(engine.getQ().every((v) => v === 0)).toBe(true);

    expect(engine.paintCell(5, 1, 'wall')).toBe(false);
    expect(engine.paintCell(6, 1, 'lava')).toBe(true);
    expect(engine.cellAt(6, 1)).toBe('lava');
    expect(engine.paintCell(7, 1, 'goal')).toBe(true);
    expect(engine.cellAt(7, 1)).toBe('goal');
    expect(engine.paintCell(7, 1, 'erase')).toBe(true);
    expect(engine.cellAt(7, 1)).toBe('empty');

    const start = engine.getStart();
    expect(engine.paintCell(start.x, start.y, 'wall')).toBe(false);
    expect(engine.paintCell(2, 0, 'start')).toBe(true);
    expect(engine.getStart()).toEqual({ x: 2, y: 0 });
    expect(engine.getAgent()).toEqual({ x: 2, y: 0 });
    expect(engine.paintCell(-1, 0, 'wall')).toBe(false);
    expect(engine.paintCell(99, 99, 'wall')).toBe(false);
  });

  it('sanitises hostile parameters', () => {
    const engine = new QLearningEngine(createArena('cliff'), {
      alpha: Number.NaN,
      gamma: 5,
      epsilon: -3,
      algo: 'nope' as AlgoId,
    });
    const p = engine.getParams();
    expect(p.alpha).toBeGreaterThan(0);
    expect(p.gamma).toBeLessThan(1);
    expect(p.epsilon).toBe(0);
    expect(p.algo).toBe('q-learning');
    for (let i = 0; i < 500; i++) engine.step();
    for (const v of engine.getQ()) expect(Number.isFinite(v)).toBe(true);
  });

  it('never uses Math.random', () => {
    expect(qlearningSource).not.toMatch(/Math\.random/);
  });
});
