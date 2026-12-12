/**
 * Zero-dependency Web Audio API procedural sound engine for NeuralLab Studio.
 * Muted by default and gracefully degrades in headless / jsdom test environments.
 */

type AudioContextCtor = typeof AudioContext;

class NeuralSfxEngine {
  private enabled = false;
  private ctx: AudioContext | null = null;
  private lastEpochTickMs = 0;

  isEnabled(): boolean {
    return this.enabled;
  }

  setEnabled(next: boolean): boolean {
    this.enabled = Boolean(next);
    if (this.enabled) {
      this.ensureContext();
      this.playToggleOn();
    }
    return this.enabled;
  }

  toggle(): boolean {
    return this.setEnabled(!this.enabled);
  }

  playClick(): void {
    if (!this.enabled) return;
    this.tone({ freq: 520, endFreq: 680, duration: 0.045, type: 'triangle', gain: 0.045 });
  }

  playTabSwitch(): void {
    if (!this.enabled) return;
    this.tone({ freq: 360, endFreq: 540, duration: 0.075, type: 'sine', gain: 0.05 });
  }

  playEpochPulse(loss: number): void {
    if (!this.enabled) return;
    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
    if (now - this.lastEpochTickMs < 110) return;
    this.lastEpochTickMs = now;
    const clampedLoss = Math.max(0.02, Math.min(1.2, Number.isFinite(loss) ? loss : 0.5));
    const baseFreq = 260 + (1.2 - clampedLoss) * 320;
    this.tone({ freq: baseFreq, endFreq: baseFreq * 1.06, duration: 0.055, type: 'sine', gain: 0.028 });
  }

  playPaintPoint(label: 0 | 1): void {
    if (!this.enabled) return;
    const freq = label === 1 ? 660 : 440;
    this.tone({ freq, endFreq: freq * 1.12, duration: 0.06, type: 'sine', gain: 0.045 });
  }

  playRacerDrop(): void {
    if (!this.enabled) return;
    this.tone({ freq: 620, endFreq: 280, duration: 0.14, type: 'sine', gain: 0.055 });
  }

  playTokenFocus(weight: number): void {
    if (!this.enabled) return;
    const w = Math.max(0, Math.min(1, Number.isFinite(weight) ? weight : 0.4));
    const freq = 380 + w * 420;
    this.tone({ freq, endFreq: freq * 1.04, duration: 0.07, type: 'triangle', gain: 0.04 });
  }

  playMilestone(): void {
    if (!this.enabled) return;
    this.tone({ freq: 523.25, duration: 0.14, type: 'sine', gain: 0.05, delay: 0 });
    this.tone({ freq: 659.25, duration: 0.16, type: 'sine', gain: 0.045, delay: 0.06 });
    this.tone({ freq: 783.99, duration: 0.2, type: 'sine', gain: 0.04, delay: 0.12 });
  }

  playCapture(): void {
    if (!this.enabled) return;
    this.tone({ freq: 880, endFreq: 1320, duration: 0.065, type: 'sine', gain: 0.05 });
    this.tone({ freq: 1174.66, duration: 0.09, type: 'triangle', gain: 0.035, delay: 0.05 });
  }

  private playToggleOn(): void {
    this.tone({ freq: 440, endFreq: 660, duration: 0.08, type: 'sine', gain: 0.045 });
  }

  private ensureContext(): AudioContext | null {
    if (typeof window === 'undefined') return null;
    try {
      if (!this.ctx) {
        const w = window as Window & { webkitAudioContext?: AudioContextCtor };
        const Ctor = window.AudioContext ?? w.webkitAudioContext;
        if (!Ctor) return null;
        this.ctx = new Ctor();
      }
      if (this.ctx.state === 'suspended') {
        void this.ctx.resume().catch(() => undefined);
      }
      return this.ctx;
    } catch {
      return null;
    }
  }

  private tone(opts: {
    freq: number;
    endFreq?: number;
    duration: number;
    type: OscillatorType;
    gain: number;
    delay?: number;
  }): void {
    const ctx = this.ensureContext();
    if (!ctx) return;
    try {
      const start = ctx.currentTime + (opts.delay ?? 0);
      const end = start + opts.duration;
      const osc = ctx.createOscillator();
      const gainNode = ctx.createGain();
      osc.type = opts.type;
      osc.frequency.setValueAtTime(opts.freq, start);
      if (opts.endFreq !== undefined) {
        osc.frequency.exponentialRampToValueAtTime(Math.max(40, opts.endFreq), end);
      }
      gainNode.gain.setValueAtTime(0.0001, start);
      gainNode.gain.exponentialRampToValueAtTime(opts.gain, start + 0.012);
      gainNode.gain.exponentialRampToValueAtTime(0.0001, end);

      osc.connect(gainNode);
      gainNode.connect(ctx.destination);
      osc.start(start);
      osc.stop(end + 0.01);
    } catch {
      // Ignore Web Audio errors in restricted browser contexts.
    }
  }
}

export const sfx = new NeuralSfxEngine();
