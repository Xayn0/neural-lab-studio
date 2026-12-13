import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, cleanup } from '@testing-library/react';
import App from '../../App';
import { sfx } from '../../audio/sfx';

describe('NeuralLab Studio App Integration', () => {
  beforeEach(() => {
    sfx.setEnabled(false);
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null);
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it('boots Backprop Arena with 25 pre-trained epochs and advances by +50 epochs', () => {
    render(<App />);

    expect(screen.getByTestId('neurallab-app')).toBeTruthy();
    expect(screen.getByTestId('lab-canvas')).toBeTruthy();
    expect(screen.getByTestId('network-canvas')).toBeTruthy();

    const epochCounter = screen.getByTestId('epoch-counter');
    expect(epochCounter.textContent).toBe('25');

    const lossText = screen.getByTestId('loss-stat').textContent ?? '';
    const accText = screen.getByTestId('accuracy-stat').textContent ?? '';
    expect(Number.parseFloat(lossText)).toBeGreaterThanOrEqual(0);
    expect(accText).toMatch(/%$/);

    fireEvent.click(screen.getByTestId('btn-backprop-burst'));
    expect(screen.getByTestId('epoch-counter').textContent).toBe('75');
  });

  it('switches to 3D Loss Race, renders leaderboard, and switches benchmark landscape', () => {
    render(<App />);

    fireEvent.click(screen.getByTestId('lab-tab-landscape'));

    const leaderboard = screen.getByTestId('racer-leaderboard');
    expect(leaderboard).toBeTruthy();
    expect(leaderboard.textContent).toContain('Adam');
    expect(leaderboard.textContent).toContain('SGD');

    const select = screen.getByTestId('landscape-select') as HTMLSelectElement;
    expect(select.value).toBe('saddle');

    fireEvent.change(select, { target: { value: 'rosenbrock' } });
    expect(select.value).toBe('rosenbrock');
    expect(screen.getByTestId('lab-canvas')).toBeTruthy();
  });

  it('switches to Transformer Attention, loads Winograd Tripped preset, and toggles causal mask', () => {
    render(<App />);

    fireEvent.click(screen.getByTestId('lab-tab-attention'));

    const input = screen.getByTestId('attention-text-input') as HTMLInputElement;
    expect(input.value).toContain('fragile');

    fireEvent.click(screen.getByTestId('preset-winograd-tripped'));
    expect(input.value).toContain('tripped');

    const causalBtn = screen.getByTestId('btn-causal-mask');
    expect(causalBtn.getAttribute('aria-pressed')).toBe('false');

    fireEvent.click(causalBtn);
    expect(causalBtn.getAttribute('aria-pressed')).toBe('true');

    const tempSlider = screen.getByTestId('temperature-slider') as HTMLInputElement;
    fireEvent.change(tempSlider, { target: { value: '1.2' } });
    expect(tempSlider.value).toBe('1.2');
  });

  it('supports 9:16 export framing, PNG snapshot fallback, and sound toggle', () => {
    render(<App />);

    // Sound is muted by default and toggles cleanly
    const soundBtn = screen.getByTestId('btn-sound-toggle');
    expect(soundBtn.getAttribute('aria-pressed')).toBe('false');
    fireEvent.click(soundBtn);
    expect(soundBtn.getAttribute('aria-pressed')).toBe('true');
    fireEvent.click(soundBtn);
    expect(soundBtn.getAttribute('aria-pressed')).toBe('false');

    // Export settings + portrait 9:16 framing + PNG capture
    const studioBtn = screen.getByTestId('btn-creator-studio');
    fireEvent.click(studioBtn);
    expect(studioBtn.getAttribute('aria-pressed')).toBe('true');

    const reelsBtn = screen.getByTestId('aspect-btn-reels-9-16');
    fireEvent.click(reelsBtn);
    expect(reelsBtn.getAttribute('aria-pressed')).toBe('true');

    const toDataUrlSpy = vi
      .spyOn(HTMLCanvasElement.prototype, 'toDataURL')
      .mockReturnValue('data:image/png;base64,iVBORw0KGgo=');
    const anchorClickSpy = vi
      .spyOn(HTMLAnchorElement.prototype, 'click')
      .mockImplementation(() => {});

    // Simulate missing toBlob in test DOM to verify clean toDataURL fallback
    const canvas = screen.getByTestId('lab-canvas') as HTMLCanvasElement & { toBlob?: unknown };
    Object.defineProperty(canvas, 'toBlob', { value: undefined, configurable: true });

    fireEvent.click(screen.getByTestId('btn-snapshot-png'));
    expect(toDataUrlSpy).toHaveBeenCalledWith('image/png');
    expect(anchorClickSpy).toHaveBeenCalled();
  });

  it('renders six lab tabs, a MuJoCo 3D cross-link, and switches through every lab canvas', () => {
    render(<App />);

    const ids = ['backprop', 'landscape', 'attention', 'convolution', 'diffusion', 'qlearning'];
    const nav = screen.getByRole('navigation', { name: /interactive ai laboratories/i });
    expect(nav.querySelectorAll('button')).toHaveLength(6);

    const mujoco = screen.getByTestId('link-mujoco-3d') as HTMLAnchorElement;
    expect(mujoco.getAttribute('href')).toBe('https://xayn0.github.io/mujoco-rl-3d/');
    expect(mujoco.textContent).toContain('MuJoCo 3D');
    expect(screen.getByTestId('link-source').getAttribute('href')).toBe('https://github.com/Xayn0/neural-lab-studio');

    for (const id of ids) {
      fireEvent.click(screen.getByTestId(`lab-tab-${id}`));
      expect(screen.getByTestId(`lab-tab-${id}`).getAttribute('aria-pressed')).toBe('true');
      // Every lab hands its canvas to the shared export canvas ref for PNG / WebM capture.
      expect(screen.getByTestId('lab-canvas')).toBeTruthy();
      for (const other of ids.filter((o) => o !== id)) {
        expect(screen.getByTestId(`lab-tab-${other}`).getAttribute('aria-pressed')).toBe('false');
      }
    }
  });

  it('Backprop v2: 8 datasets, 5 activations, L2 slider, story presets and the gradient-flow bars', () => {
    render(<App />);

    const select = screen.getByTestId('dataset-select') as HTMLSelectElement;
    expect(Array.from(select.options).map((o) => o.value)).toEqual([
      'spiral',
      'rings',
      'xor',
      'moons',
      'checkerboard',
      'clusters',
      'sine',
      'custom',
    ]);
    fireEvent.change(select, { target: { value: 'checkerboard' } });
    expect(select.value).toBe('checkerboard');
    expect(screen.getByRole('button', { name: 'leaky-relu' })).toBeTruthy();

    const l2 = screen.getByTestId('l2-slider') as HTMLInputElement;
    fireEvent.change(l2, { target: { value: '0.02' } });
    expect(l2.value).toBe('0.02');

    // Default [8, 8] network: three weight matrices, each with a live gradient bar.
    expect(screen.getByTestId('gradient-flow-panel')).toBeTruthy();
    expect(screen.getByTestId('gradient-flow-bar-0')).toBeTruthy();
    expect(screen.getByTestId('gradient-flow-bar-2')).toBeTruthy();
    expect(screen.queryByTestId('gradient-flow-bar-3')).toBeNull();

    fireEvent.click(screen.getByTestId('backprop-story-deep-tanh'));
    expect(screen.getByTestId('backprop-story-deep-tanh').getAttribute('aria-pressed')).toBe('true');
    expect(select.value).toBe('xor');
    expect(screen.getByTestId('gradient-flow-bar-3')).toBeTruthy();
    expect(screen.getByTestId('gradient-flow-verdict').textContent).toBe('Vanishing');
    expect(screen.getByTestId('epoch-counter').textContent).toBe('240');

    fireEvent.click(screen.getByTestId('backprop-story-underfitting'));
    // Underfitting [2] has just two weight matrices: In→H1 and H1→Out.
    expect(screen.queryByTestId('gradient-flow-bar-1')).toBeTruthy();
    expect(screen.queryByTestId('gradient-flow-bar-2')).toBeNull();
  });

  it('3D Loss Race v2: 8 surfaces, 6 optimizers, LR schedules, contour floor and story presets', () => {
    render(<App />);
    fireEvent.click(screen.getByTestId('lab-tab-landscape'));

    const select = screen.getByTestId('landscape-select') as HTMLSelectElement;
    expect(Array.from(select.options).map((o) => o.value)).toEqual([
      'saddle',
      'rosenbrock',
      'beale',
      'himmelblau',
      'rastrigin',
      'ackley',
      'styblinski',
      'double-well',
    ]);

    const board = screen.getByTestId('racer-leaderboard').textContent ?? '';
    for (const label of ['SGD', 'Momentum', 'Nesterov', 'RMSProp', 'Adam', 'AdamW']) {
      expect(board).toContain(label);
    }

    expect(screen.getByTestId('lr-schedule-constant').getAttribute('aria-pressed')).toBe('true');
    fireEvent.click(screen.getByTestId('lr-schedule-warmup-cosine'));
    expect(screen.getByTestId('lr-schedule-warmup-cosine').getAttribute('aria-pressed')).toBe('true');
    expect(screen.getByTestId('lr-schedule-constant').getAttribute('aria-pressed')).toBe('false');

    const contour = screen.getByTestId('btn-contour-floor');
    expect(contour.getAttribute('aria-pressed')).toBe('false');
    fireEvent.click(contour);
    expect(contour.getAttribute('aria-pressed')).toBe('true');

    fireEvent.click(screen.getByTestId('landscape-story-local-minima-trap'));
    expect(select.value).toBe('double-well');
    fireEvent.click(screen.getByTestId('landscape-story-banana-valley'));
    expect(select.value).toBe('rosenbrock');
    fireEvent.change(select, { target: { value: 'styblinski' } });
    expect(select.value).toBe('styblinski');
    expect(screen.getByTestId('lab-canvas')).toBeTruthy();
  });

  it('Attention v2: 10+ presets and the Matrix / Arcs / Split view toggle', () => {
    render(<App />);
    fireEvent.click(screen.getByTestId('lab-tab-attention'));

    const presetButtons = screen.getAllByTestId(/^preset-/);
    expect(presetButtons.length).toBeGreaterThanOrEqual(10);
    for (const id of [
      'python-bug-trace',
      'negation-scope',
      'garden-path',
      'multi-hop-logic',
      'math-chain-of-thought',
      'translation-alignment',
    ]) {
      expect(screen.getByTestId(`preset-${id}`)).toBeTruthy();
    }

    const input = screen.getByTestId('attention-text-input') as HTMLInputElement;
    fireEvent.click(screen.getByTestId('preset-garden-path'));
    expect(input.value).toContain('barn fell');

    expect(screen.getByTestId('view-mode-split').getAttribute('aria-pressed')).toBe('true');
    fireEvent.click(screen.getByTestId('view-mode-matrix'));
    expect(screen.getByTestId('view-mode-matrix').getAttribute('aria-pressed')).toBe('true');
    expect(screen.getByTestId('view-mode-split').getAttribute('aria-pressed')).toBe('false');
    fireEvent.click(screen.getByTestId('view-mode-arcs'));
    expect(screen.getByTestId('view-mode-arcs').getAttribute('aria-pressed')).toBe('true');
  });

  it('Attention: discloses hand-crafted weights and offers random and in-browser trained modes', () => {
    render(<App />);
    fireEvent.click(screen.getByTestId('lab-tab-attention'));

    // Default mode is labelled as hand-crafted, with the explainer open.
    expect(screen.getByTestId('attention-mode-handcrafted').getAttribute('aria-pressed')).toBe('true');
    expect(screen.getByTestId('attention-weights-badge').textContent).toMatch(/hand-crafted.*not learned/i);
    expect(screen.getByTestId('attention-explainer').textContent).toMatch(/word lists/);
    expect(screen.getByTestId('attention-preset-note').textContent).toMatch(/by construction/);

    fireEvent.click(screen.getByTestId('attention-mode-random'));
    expect(screen.getByTestId('attention-weights-badge').textContent).toMatch(/random/i);
    expect(screen.getByTestId('head-tab-0').textContent).toContain('Random head 0');
    fireEvent.click(screen.getByTestId('btn-attention-reroll'));
    expect(screen.getByTestId('attention-text-input')).toBeTruthy();

    fireEvent.click(screen.getByTestId('attention-mode-trained'));
    expect(screen.queryByTestId('attention-text-input')).toBeNull();
    expect(screen.getByTestId('toy-step').textContent).toBe('0');
    expect(screen.getByTestId('toy-accuracy').textContent).toBe('—');
    // Copy-previous is causal, so the mask is forced on and locked.
    fireEvent.change(screen.getByTestId('toy-task-select'), { target: { value: 'previous' } });
    const causal = screen.getByTestId('btn-causal-mask') as HTMLButtonElement;
    expect(causal.getAttribute('aria-pressed')).toBe('true');
    expect(causal.disabled).toBe(true);
    fireEvent.click(screen.getByTestId('btn-toy-burst'));
    expect(screen.getByTestId('toy-step').textContent).toBe('100');
    expect(screen.getByTestId('toy-accuracy').textContent).toMatch(/^\d+%$/);
    expect(screen.getByTestId('head-tab-1').textContent).toContain('Learned head 1');
    expect(screen.queryByTestId('head-tab-2')).toBeNull();
    fireEvent.click(screen.getByTestId('btn-toy-reset'));
    expect(screen.getByTestId('toy-step').textContent).toBe('0');
  });

  it('Convolution Lab: 6 patterns, 10 kernels, editable 3×3 matrix and a live window readout', () => {
    render(<App />);
    fireEvent.click(screen.getByTestId('lab-tab-convolution'));

    for (const id of ['digit-8', 'digit-3', 'robot-face', 'checkerboard', 'rings', 'custom']) {
      expect(screen.getByTestId(`conv-pattern-${id}`)).toBeTruthy();
    }
    for (const id of [
      'sobel-x',
      'sobel-y',
      'edge-magnitude',
      'laplacian',
      'sharpen',
      'gaussian-blur',
      'emboss',
      'diagonal-gabor',
      'box-blur',
      'custom',
    ]) {
      expect(screen.getByTestId(`conv-kernel-${id}`)).toBeTruthy();
    }

    expect(screen.getByTestId('conv-readout').textContent).toContain('26×26');
    expect(screen.getByTestId('conv-kernel-sobel-x').getAttribute('aria-pressed')).toBe('true');
    expect((screen.getByTestId('conv-kernel-cell-0') as HTMLInputElement).value).toBe('-1');

    fireEvent.click(screen.getByTestId('conv-kernel-laplacian'));
    expect(screen.getByTestId('conv-kernel-laplacian').getAttribute('aria-pressed')).toBe('true');
    expect((screen.getByTestId('conv-kernel-cell-4') as HTMLInputElement).value).toBe('-4');

    // Editing any weight flips the selection to the custom kernel.
    fireEvent.change(screen.getByTestId('conv-kernel-cell-4'), { target: { value: '7' } });
    expect(screen.getByTestId('conv-kernel-custom').getAttribute('aria-pressed')).toBe('true');
    expect((screen.getByTestId('conv-kernel-cell-4') as HTMLInputElement).value).toBe('7');

    fireEvent.click(screen.getByTestId('conv-pattern-robot-face'));
    expect(screen.getByTestId('conv-pattern-robot-face').getAttribute('aria-pressed')).toBe('true');

    const play = screen.getByTestId('btn-conv-play');
    expect(play.getAttribute('aria-pressed')).toBe('true');
    fireEvent.click(play);
    expect(play.getAttribute('aria-pressed')).toBe('false');
    fireEvent.click(screen.getByTestId('btn-conv-clear'));
    expect(screen.getByTestId('conv-pattern-custom').getAttribute('aria-pressed')).toBe('true');
  });

  it('Diffusion Lab: 6 targets, 3 samplers, noise scrubber, forward/reverse and score-field toggle', () => {
    render(<App />);
    fireEvent.click(screen.getByTestId('lab-tab-diffusion'));

    const target = screen.getByTestId('diffusion-target-select') as HTMLSelectElement;
    expect(Array.from(target.options).map((o) => o.value)).toEqual([
      'swiss-roll',
      'heart',
      'gaussian-ring',
      'two-moons',
      'starburst',
      'dna-helix',
    ]);
    fireEvent.change(target, { target: { value: 'heart' } });
    expect(target.value).toBe('heart');

    for (const id of ['ddpm', 'ddim', 'flow-matching']) {
      expect(screen.getByTestId(`sampler-${id}`)).toBeTruthy();
    }
    fireEvent.click(screen.getByTestId('sampler-ddpm'));
    expect(screen.getByTestId('sampler-ddpm').getAttribute('aria-pressed')).toBe('true');
    fireEvent.click(screen.getByTestId('sampler-flow-matching'));
    expect(screen.getByTestId('sampler-flow-matching').getAttribute('aria-pressed')).toBe('true');

    const slider = screen.getByTestId('diffusion-t-slider') as HTMLInputElement;
    fireEvent.change(slider, { target: { value: '0.4' } });
    expect(slider.value).toBe('0.4');
    expect(screen.getByTestId('diffusion-t-value').textContent).toBe('0.40');
    expect(Number.parseFloat(screen.getByTestId('diffusion-error').textContent ?? '')).toBeGreaterThan(0);

    const field = screen.getByTestId('btn-diffusion-field');
    expect(field.getAttribute('aria-pressed')).toBe('false');
    fireEvent.click(field);
    expect(field.getAttribute('aria-pressed')).toBe('true');

    fireEvent.click(screen.getByTestId('btn-diffusion-forward'));
    expect(screen.getByTestId('btn-diffusion-forward').getAttribute('aria-pressed')).toBe('true');
    expect(screen.getByTestId('btn-diffusion-reverse').getAttribute('aria-pressed')).toBe('false');
    fireEvent.click(screen.getByTestId('btn-diffusion-timelapse'));
    expect(screen.getByTestId('btn-diffusion-reverse').getAttribute('aria-pressed')).toBe('true');
    expect(screen.getByTestId('diffusion-t-value').textContent).toBe('1.00');
  });

  it('Q-Learning Arena: +100 episodes turbo burst, 5 arenas, 3 algorithms and paint brushes', () => {
    render(<App />);
    fireEvent.click(screen.getByTestId('lab-tab-qlearning'));

    expect(screen.getByTestId('ql-episodes').textContent).toBe('0');
    fireEvent.click(screen.getByTestId('btn-ql-burst'));
    expect(screen.getByTestId('ql-episodes').textContent).toBe('100');
    fireEvent.click(screen.getByTestId('btn-ql-burst'));
    expect(screen.getByTestId('ql-episodes').textContent).toBe('200');
    expect(screen.getByTestId('ql-greedy').textContent).toMatch(/Greedy route/);
    expect(screen.getByTestId('ql-sparkline')).toBeTruthy();

    const arena = screen.getByTestId('ql-arena-select') as HTMLSelectElement;
    expect(Array.from(arena.options).map((o) => o.value)).toEqual([
      'cliff',
      'four-rooms',
      'lava-bridge',
      'treasure-maze',
      'windy',
    ]);
    fireEvent.change(arena, { target: { value: 'windy' } });
    expect(arena.value).toBe('windy');
    expect(screen.getByTestId('ql-episodes').textContent).toBe('0');

    for (const id of ['q-learning', 'sarsa', 'expected-sarsa']) {
      expect(screen.getByTestId(`algo-${id}`)).toBeTruthy();
    }
    fireEvent.click(screen.getByTestId('algo-sarsa'));
    expect(screen.getByTestId('algo-sarsa').getAttribute('aria-pressed')).toBe('true');

    for (const id of ['ql-alpha', 'ql-gamma', 'ql-epsilon']) {
      const slider = screen.getByTestId(id) as HTMLInputElement;
      fireEvent.change(slider, { target: { value: id === 'ql-gamma' ? '0.9' : '0.3' } });
      expect(slider.value).toBe(id === 'ql-gamma' ? '0.9' : '0.3');
    }

    for (const id of ['none', 'wall', 'lava', 'goal', 'start', 'erase']) {
      expect(screen.getByTestId(`ql-tool-${id}`)).toBeTruthy();
    }
    fireEvent.click(screen.getByTestId('ql-tool-lava'));
    expect(screen.getByTestId('ql-tool-lava').getAttribute('aria-pressed')).toBe('true');
    expect(screen.getByTestId('ql-tool-none').getAttribute('aria-pressed')).toBe('false');
  });

  it('keeps every lab canvas wired to the PNG snapshot export', () => {
    render(<App />);
    const toDataUrlSpy = vi
      .spyOn(HTMLCanvasElement.prototype, 'toDataURL')
      .mockReturnValue('data:image/png;base64,iVBORw0KGgo=');
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});

    for (const id of ['convolution', 'diffusion', 'qlearning']) {
      fireEvent.click(screen.getByTestId(`lab-tab-${id}`));
      fireEvent.click(screen.getByTestId('btn-creator-studio'));
      fireEvent.click(screen.getByTestId('aspect-btn-youtube-16-9'));
      const canvas = screen.getByTestId('lab-canvas') as HTMLCanvasElement & { toBlob?: unknown };
      Object.defineProperty(canvas, 'toBlob', { value: undefined, configurable: true });
      toDataUrlSpy.mockClear();
      fireEvent.click(screen.getByTestId('btn-snapshot-png'));
      expect(toDataUrlSpy).toHaveBeenCalledWith('image/png');
    }
  });
});
