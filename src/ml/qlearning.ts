/**
 * Deterministic tabular reinforcement learning on grid worlds: Q-Learning (off-policy), SARSA (on-policy) and
 * Expected SARSA, all with ε-greedy exploration drawn from the seeded PRNG. Arenas are plain ASCII maps, so they
 * can be painted, serialised and unit-tested.
 */
import { createRng, type Rng } from './prng';

export type AlgoId = 'q-learning' | 'sarsa' | 'expected-sarsa';
export type ArenaId = 'cliff' | 'four-rooms' | 'lava-bridge' | 'treasure-maze' | 'windy';
export type CellType = 'empty' | 'wall' | 'lava' | 'goal';
export type PaintTool = 'wall' | 'lava' | 'goal' | 'start' | 'erase';
/** 0 = up, 1 = right, 2 = down, 3 = left. */
export type Action = 0 | 1 | 2 | 3;

export const ACTION_COUNT = 4;
export const ACTION_DELTAS: ReadonlyArray<readonly [number, number]> = [
  [0, -1],
  [1, 0],
  [0, 1],
  [-1, 0],
];
export const ACTION_ARROWS = ['↑', '→', '↓', '←'] as const;

export const STEP_REWARD = -1;
export const GOAL_REWARD = 100;
export const LAVA_REWARD = -100;
export const DEFAULT_QL_SEED = 20261212;

export const ALGO_META: Record<AlgoId, { id: AlgoId; label: string; formula: string; description: string }> = {
  'q-learning': {
    id: 'q-learning',
    label: 'Q-Learning',
    formula: 'Q(s,a) ← Q + α[r + γ·maxₐ′ Q(s′,a′) − Q]',
    description: 'Off-policy: always bootstraps from the best next action, even while exploring. Bold, edge-hugging paths.',
  },
  sarsa: {
    id: 'sarsa',
    label: 'SARSA',
    formula: 'Q(s,a) ← Q + α[r + γ·Q(s′,a′) − Q]',
    description: 'On-policy: bootstraps from the action it will actually take, so exploration risk shapes a safer route.',
  },
  'expected-sarsa': {
    id: 'expected-sarsa',
    label: 'Expected SARSA',
    formula: 'Q(s,a) ← Q + α[r + γ·Σₐ′ π(a′|s′)Q(s′,a′) − Q]',
    description: 'Averages over the ε-greedy policy instead of sampling it: lower variance, still risk-aware.',
  },
};

export interface Arena {
  id: ArenaId;
  name: string;
  blurb: string;
  width: number;
  height: number;
  /** Row-major cell types, length width·height. */
  cells: CellType[];
  start: { x: number; y: number };
  /** Upward push applied per column after each move (Sutton's windy gridworld); length width. */
  wind: number[];
}

interface ArenaSource {
  id: ArenaId;
  name: string;
  blurb: string;
  rows: string[];
  wind?: number[];
}

/** Legend: '.' empty, '#' wall, '~' lava, 'G' goal, 'S' start. */
const ARENA_SOURCES: Record<ArenaId, ArenaSource> = {
  cliff: {
    id: 'cliff',
    name: 'Cliff Walking',
    blurb: 'Hug the cliff edge for the shortest path, or take the long safe road above it?',
    rows: ['............', '............', '............', 'S~~~~~~~~~~G'],
  },
  'four-rooms': {
    id: 'four-rooms',
    name: 'Four Rooms',
    blurb: 'Four chambers joined by narrow doorways: credit assignment must flow through the doors.',
    rows: [
      '.....#....G',
      '.....#.....',
      '...........',
      '.....#.....',
      '.....#.....',
      '#.####.....',
      '.....###.##',
      '.....#.....',
      '...........',
      '.....#.....',
      'S....#.....',
    ],
  },
  'lava-bridge': {
    id: 'lava-bridge',
    name: 'Lava Bridge',
    blurb: 'A one-tile bridge over a lava river: one exploratory step sideways and the run is over.',
    rows: [
      '...~~~~~...',
      '...~~~~~...',
      '...~~~~~...',
      'S.........G',
      '...~~~~~...',
      '...~~~~~...',
      '...~~~~~...',
    ],
  },
  'treasure-maze': {
    id: 'treasure-maze',
    name: 'Treasure Maze',
    blurb: 'Winding corridors, a tempting lava shortcut and a long safe detour to the treasure.',
    rows: [
      'S...#.....G',
      '.##.#.###..',
      '.#..#...~..',
      '.#.####.#.#',
      '.#......#..',
      '.#.######.#',
      '...~.......',
      '.########..',
      '...........',
    ],
  },
  windy: {
    id: 'windy',
    name: 'Windy Grid',
    blurb: 'A crosswind shoves the agent upward in the middle columns: learn to aim low and let the wind carry you.',
    rows: [
      '..........',
      '..........',
      '..........',
      'S......G..',
      '..........',
      '..........',
      '..........',
    ],
    wind: [0, 0, 0, 1, 1, 1, 2, 2, 1, 0],
  },
};

export const ARENA_ORDER: ArenaId[] = ['cliff', 'four-rooms', 'lava-bridge', 'treasure-maze', 'windy'];

/** Builds a fresh, independent copy of a built-in arena. */
export function createArena(id: ArenaId): Arena {
  const source = ARENA_SOURCES[id] ?? ARENA_SOURCES.cliff;
  const height = source.rows.length;
  const width = source.rows[0].length;
  const cells: CellType[] = [];
  let start = { x: 0, y: 0 };
  source.rows.forEach((row, y) => {
    for (let x = 0; x < width; x++) {
      const ch = row[x] ?? '.';
      if (ch === '#') cells.push('wall');
      else if (ch === '~') cells.push('lava');
      else if (ch === 'G') cells.push('goal');
      else {
        if (ch === 'S') start = { x, y };
        cells.push('empty');
      }
    }
  });
  return {
    id: source.id,
    name: source.name,
    blurb: source.blurb,
    width,
    height,
    cells,
    start,
    wind: source.wind ? source.wind.slice() : new Array<number>(width).fill(0),
  };
}

export function cloneArena(arena: Arena): Arena {
  return { ...arena, cells: arena.cells.slice(), start: { ...arena.start }, wind: arena.wind.slice() };
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function finiteOr(v: number, fallback: number): number {
  return Number.isFinite(v) ? v : fallback;
}

export interface QLearningParams {
  algo: AlgoId;
  /** Learning rate α. */
  alpha: number;
  /** Discount γ. */
  gamma: number;
  /** Exploration rate ε. */
  epsilon: number;
  seed: number;
}

export const DEFAULT_QL_PARAMS: QLearningParams = {
  algo: 'q-learning',
  alpha: 0.5,
  gamma: 0.95,
  epsilon: 0.1,
  seed: DEFAULT_QL_SEED,
};

function sanitizeParams(params: QLearningParams): QLearningParams {
  const algo: AlgoId = params.algo in ALGO_META ? params.algo : 'q-learning';
  return {
    algo,
    alpha: clamp(finiteOr(params.alpha, DEFAULT_QL_PARAMS.alpha), 0.001, 1),
    gamma: clamp(finiteOr(params.gamma, DEFAULT_QL_PARAMS.gamma), 0, 0.999),
    epsilon: clamp(finiteOr(params.epsilon, DEFAULT_QL_PARAMS.epsilon), 0, 1),
    seed: finiteOr(params.seed, DEFAULT_QL_PARAMS.seed),
  };
}

export type EpisodeOutcome = 'goal' | 'lava' | 'timeout';

export interface StepResult {
  from: { x: number; y: number };
  action: Action;
  to: { x: number; y: number };
  reward: number;
  /** Set when this step ended the episode. */
  outcome: EpisodeOutcome | null;
}

export interface QStats {
  episodes: number;
  totalSteps: number;
  lastReturn: number | null;
  /** Mean return over the most recent 20 episodes (null before any episode finished). */
  meanReturn: number | null;
  /** Fraction of the most recent 50 episodes that reached a goal. */
  successRate: number;
  returns: number[];
}

export interface GreedyPath {
  path: Array<{ x: number; y: number }>;
  reachedGoal: boolean;
  diedInLava: boolean;
}

const RETURN_HISTORY = 400;
const TRAIL_LENGTH = 48;
const TIE_EPSILON = 1e-12;

/**
 * Learner + environment in one deterministic object. `step()` advances the agent by exactly one transition
 * (learning included); episodes restart automatically from the start tile.
 */
export class QLearningEngine {
  private arena: Arena;
  private params: QLearningParams;
  private rng: Rng;
  private q: Float64Array;
  private agent = { x: 0, y: 0 };
  private pendingAction: Action = 0;
  private episodeSteps = 0;
  private episodeReturn = 0;
  private episodes = 0;
  private totalSteps = 0;
  private returns: number[] = [];
  private outcomes: EpisodeOutcome[] = [];
  private trail: Array<{ x: number; y: number }> = [];

  constructor(arena: Arena, params: Partial<QLearningParams> = {}) {
    this.arena = cloneArena(arena);
    this.params = sanitizeParams({ ...DEFAULT_QL_PARAMS, ...params });
    this.rng = createRng(this.params.seed).fork('qlearning');
    this.q = new Float64Array(this.arena.width * this.arena.height * ACTION_COUNT);
    this.resetEpisodeState();
  }

  getParams(): QLearningParams {
    return { ...this.params };
  }

  setParams(patch: Partial<QLearningParams>): void {
    this.params = sanitizeParams({ ...this.params, ...patch });
  }

  getArena(): Arena {
    return cloneArena(this.arena);
  }

  get width(): number {
    return this.arena.width;
  }

  get height(): number {
    return this.arena.height;
  }

  cellAt(x: number, y: number): CellType {
    if (x < 0 || y < 0 || x >= this.arena.width || y >= this.arena.height) return 'wall';
    return this.arena.cells[y * this.arena.width + x];
  }

  getStart(): { x: number; y: number } {
    return { ...this.arena.start };
  }

  getAgent(): { x: number; y: number } {
    return { ...this.agent };
  }

  getTrail(): Array<{ x: number; y: number }> {
    return this.trail.map((p) => ({ ...p }));
  }

  /** Live Q-table, `(y·width + x)·4 + action`. Treat as read-only. */
  getQ(): Float64Array {
    return this.q;
  }

  qValue(x: number, y: number, action: Action): number {
    return this.q[(y * this.arena.width + x) * ACTION_COUNT + action];
  }

  /** V(s) = maxₐ Q(s, a). */
  stateValue(x: number, y: number): number {
    const base = (y * this.arena.width + x) * ACTION_COUNT;
    return Math.max(this.q[base], this.q[base + 1], this.q[base + 2], this.q[base + 3]);
  }

  /** True once any action value of the state has moved away from 0. */
  isVisited(x: number, y: number): boolean {
    const base = (y * this.arena.width + x) * ACTION_COUNT;
    return (
      Math.abs(this.q[base]) > 1e-9 ||
      Math.abs(this.q[base + 1]) > 1e-9 ||
      Math.abs(this.q[base + 2]) > 1e-9 ||
      Math.abs(this.q[base + 3]) > 1e-9
    );
  }

  /** Deterministic argmax action (lowest index wins ties). */
  bestAction(x: number, y: number): Action {
    const base = (y * this.arena.width + x) * ACTION_COUNT;
    let best: Action = 0;
    for (let a = 1; a < ACTION_COUNT; a++) {
      if (this.q[base + a] > this.q[base + best] + TIE_EPSILON) best = a as Action;
    }
    return best;
  }

  getStats(): QStats {
    const recent = this.returns.slice(-20);
    const lastOutcomes = this.outcomes.slice(-50);
    return {
      episodes: this.episodes,
      totalSteps: this.totalSteps,
      lastReturn: this.returns.length > 0 ? this.returns[this.returns.length - 1] : null,
      meanReturn: recent.length > 0 ? recent.reduce((a, b) => a + b, 0) / recent.length : null,
      successRate:
        lastOutcomes.length > 0 ? lastOutcomes.filter((o) => o === 'goal').length / lastOutcomes.length : 0,
      returns: this.returns.slice(),
    };
  }

  /** Abandons the current episode (not counted) and re-picks the first action from the current Q-table. */
  restartEpisode(): void {
    this.resetEpisodeState();
  }

  /** Forgets everything learned (Q-table, statistics, RNG) but keeps the arena. */
  resetLearning(): void {
    this.rng = createRng(this.params.seed).fork('qlearning');
    this.q = new Float64Array(this.arena.width * this.arena.height * ACTION_COUNT);
    this.episodes = 0;
    this.totalSteps = 0;
    this.returns = [];
    this.outcomes = [];
    this.resetEpisodeState();
  }

  /** Replaces the arena and forgets everything learned. */
  setArena(arena: Arena): void {
    this.arena = cloneArena(arena);
    this.resetLearning();
  }

  /**
   * Paints one tile. The start tile can only be moved (never overwritten); returns true when the map changed.
   * Any change clears the Q-table because old values describe a different world.
   */
  paintCell(x: number, y: number, tool: PaintTool): boolean {
    const { width, height, start } = this.arena;
    if (x < 0 || y < 0 || x >= width || y >= height) return false;
    const idx = y * width + x;
    const isStart = x === start.x && y === start.y;
    if (tool === 'start') {
      if (isStart) return false;
      this.arena.cells[idx] = 'empty';
      this.arena.start = { x, y };
    } else if (isStart) {
      return false;
    } else {
      const next: CellType = tool === 'erase' ? 'empty' : tool;
      if (this.arena.cells[idx] === next) return false;
      this.arena.cells[idx] = next;
    }
    this.resetLearning();
    return true;
  }

  /** Advances the agent by one environment step and applies the selected algorithm's update. */
  step(): StepResult {
    const { width } = this.arena;
    const { alpha, gamma } = this.params;
    const from = { ...this.agent };
    const action = this.pendingAction;
    const { x: nx, y: ny, reward, outcome: terminal } = this.transition(from.x, from.y, action);
    const s = from.y * width + from.x;

    let target = reward;
    let next: Action = this.pendingAction;
    if (terminal === null) {
      next = this.chooseAction(nx, ny);
      target = reward + gamma * this.bootstrapValue(nx, ny, next);
    }
    const slot = s * ACTION_COUNT + action;
    this.q[slot] += alpha * (target - this.q[slot]);

    this.agent = { x: nx, y: ny };
    this.pendingAction = next;
    this.episodeSteps++;
    this.totalSteps++;
    this.episodeReturn += reward;
    this.trail.push({ x: nx, y: ny });
    if (this.trail.length > TRAIL_LENGTH) this.trail.shift();

    let outcome = terminal;
    if (outcome === null && this.episodeSteps >= this.maxEpisodeSteps()) outcome = 'timeout';
    if (outcome !== null) this.finishEpisode(outcome);

    return { from, action, to: { x: nx, y: ny }, reward, outcome };
  }

  /** Runs whole episodes back to back (turbo mode). `count` is clamped to [0, 10000]. */
  runEpisodes(count: number): QStats {
    const target = this.episodes + clamp(Math.floor(finiteOr(count, 0)), 0, 10000);
    // A half-played episode counts as the first one finished.
    while (this.episodes < target) this.step();
    return this.getStats();
  }

  /** Follows the greedy policy from the start tile without learning or exploring. */
  greedyPath(): GreedyPath {
    const path = [{ ...this.arena.start }];
    const seen = new Set<number>([this.arena.start.y * this.arena.width + this.arena.start.x]);
    let { x, y } = this.arena.start;
    const limit = this.arena.width * this.arena.height;
    for (let i = 0; i < limit; i++) {
      const move = this.transition(x, y, this.bestAction(x, y));
      x = move.x;
      y = move.y;
      path.push({ x, y });
      if (move.outcome === 'goal') return { path, reachedGoal: true, diedInLava: false };
      if (move.outcome === 'lava') return { path, reachedGoal: false, diedInLava: true };
      const key = y * this.arena.width + x;
      if (seen.has(key)) break;
      seen.add(key);
    }
    return { path, reachedGoal: false, diedInLava: false };
  }

  private maxEpisodeSteps(): number {
    return this.arena.width * this.arena.height * 4;
  }

  private resetEpisodeState(): void {
    this.agent = { ...this.arena.start };
    this.episodeSteps = 0;
    this.episodeReturn = 0;
    this.trail = [{ ...this.arena.start }];
    this.pendingAction = this.chooseAction(this.agent.x, this.agent.y);
  }

  private finishEpisode(outcome: EpisodeOutcome): void {
    this.episodes++;
    this.returns.push(this.episodeReturn);
    this.outcomes.push(outcome);
    if (this.returns.length > RETURN_HISTORY) this.returns.shift();
    if (this.outcomes.length > RETURN_HISTORY) this.outcomes.shift();
    this.resetEpisodeState();
  }

  /** Pure environment dynamics: one move plus the wind of the column the agent starts in. */
  private transition(
    x: number,
    y: number,
    action: Action,
  ): { x: number; y: number; reward: number; outcome: EpisodeOutcome | null } {
    const { width, height, wind } = this.arena;
    const [dx, dy] = ACTION_DELTAS[action];
    let nx = clamp(x + dx, 0, width - 1);
    let ny = clamp(y + dy - (wind[x] ?? 0), 0, height - 1);
    if (this.cellAt(nx, ny) === 'wall') {
      nx = x;
      ny = y;
    }
    const cell = this.cellAt(nx, ny);
    if (cell === 'goal') return { x: nx, y: ny, reward: GOAL_REWARD, outcome: 'goal' };
    if (cell === 'lava') return { x: nx, y: ny, reward: LAVA_REWARD, outcome: 'lava' };
    return { x: nx, y: ny, reward: STEP_REWARD, outcome: null };
  }

  /** ε-greedy action with seeded random tie-breaking. */
  private chooseAction(x: number, y: number): Action {
    if (this.rng.next() < this.params.epsilon) return this.rng.int(0, ACTION_COUNT - 1) as Action;
    const base = (y * this.arena.width + x) * ACTION_COUNT;
    const peak = Math.max(this.q[base], this.q[base + 1], this.q[base + 2], this.q[base + 3]);
    const ties: Action[] = [];
    for (let a = 0; a < ACTION_COUNT; a++) {
      if (this.q[base + a] >= peak - TIE_EPSILON) ties.push(a as Action);
    }
    return ties[ties.length === 1 ? 0 : this.rng.int(0, ties.length - 1)];
  }

  /** The algorithm-specific bootstrap term for the next state s′ (and next action a′ for SARSA). */
  private bootstrapValue(x: number, y: number, nextAction: Action): number {
    const base = (y * this.arena.width + x) * ACTION_COUNT;
    switch (this.params.algo) {
      case 'sarsa':
        return this.q[base + nextAction];
      case 'expected-sarsa': {
        const { epsilon } = this.params;
        const peak = Math.max(this.q[base], this.q[base + 1], this.q[base + 2], this.q[base + 3]);
        const mean = (this.q[base] + this.q[base + 1] + this.q[base + 2] + this.q[base + 3]) / ACTION_COUNT;
        return (1 - epsilon) * peak + epsilon * mean;
      }
      case 'q-learning':
      default:
        return Math.max(this.q[base], this.q[base + 1], this.q[base + 2], this.q[base + 3]);
    }
  }
}

/** Breadth-first shortest path length from start to any goal, or -1 if unreachable. Lava is optionally walkable. */
export function shortestPathLength(arena: Arena, throughLava = false): number {
  const { width, height, cells, start, wind } = arena;
  const dist = new Int32Array(width * height).fill(-1);
  const queue: number[] = [start.y * width + start.x];
  dist[queue[0]] = 0;
  for (let head = 0; head < queue.length; head++) {
    const cur = queue[head];
    const cx = cur % width;
    const cy = Math.floor(cur / width);
    if (cells[cur] === 'goal') return dist[cur];
    for (const [dx, dy] of ACTION_DELTAS) {
      const nx = clamp(cx + dx, 0, width - 1);
      const ny = clamp(cy + dy - (wind[cx] ?? 0), 0, height - 1);
      const idx = ny * width + nx;
      const type = cells[idx];
      if (type === 'wall' || (type === 'lava' && !throughLava) || dist[idx] !== -1) continue;
      dist[idx] = dist[cur] + 1;
      queue.push(idx);
    }
  }
  return -1;
}
