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

  it('supports Creator Studio 9:16 framing, PNG snapshot fallback, and sound toggle', () => {
    render(<App />);

    // Sound is muted by default and toggles cleanly
    const soundBtn = screen.getByTestId('btn-sound-toggle');
    expect(soundBtn.getAttribute('aria-pressed')).toBe('false');
    fireEvent.click(soundBtn);
    expect(soundBtn.getAttribute('aria-pressed')).toBe('true');
    fireEvent.click(soundBtn);
    expect(soundBtn.getAttribute('aria-pressed')).toBe('false');

    // Creator Studio panel + Reels 9:16 framing + Thumbnail PNG capture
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
});
