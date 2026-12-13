import { Sparkles } from 'lucide-react';
import { BACKPROP_STORY_EPOCHS, BACKPROP_STORY_PRESETS } from '../../ml';
import type { ActivationId, DatasetId, OptimizerId } from '../../types/lab';
import { sfx } from '../../audio/sfx';
import { BOOT_EPOCHS, type BackpropController } from './useBackpropTraining';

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
const ARCHITECTURES: Array<{ label: string; layers: number[] }> = [
  { label: '[6, 6]', layers: [6, 6] },
  { label: '[8, 8]', layers: [8, 8] },
  { label: '[12, 8]', layers: [12, 8] },
  { label: '[10, 8, 6]', layers: [10, 8, 6] },
];

/** Story presets, dataset, activation, optimizer, architecture, learning rate and L2. */
export function BackpropHyperparams({ bp }: { bp: BackpropController }) {
  return (
    <div className="lab-panel rounded-2xl p-3.5 space-y-3 text-xs">
      {/* Story presets */}
      <div className="space-y-1.5">
        <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold inline-flex items-center gap-1.5">
          <Sparkles className="w-3.5 h-3.5 text-violet-300" />
          Story Presets
        </span>
        <div className="grid grid-cols-2 gap-1.5">
          {BACKPROP_STORY_PRESETS.map((story) => {
            const active = bp.activeStory === story.id;
            return (
              <button
                key={story.id}
                type="button"
                data-testid={`backprop-story-${story.id}`}
                aria-pressed={active}
                title={story.blurb}
                onClick={() => {
                  sfx.playClick();
                  bp.setActiveStory(story.id);
                  bp.rebuildLab(
                    {
                      ...bp.config,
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
        {bp.activeStory && (
          <p className="text-[10.5px] text-slate-400 leading-snug">
            {BACKPROP_STORY_PRESETS.find((st) => st.id === bp.activeStory)?.blurb}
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
          value={bp.config.dataset}
          onChange={(e) => {
            sfx.playClick();
            bp.setActiveStory(null);
            const dataset = e.target.value as DatasetId;
            const next = { ...bp.config, dataset };
            bp.rebuildLab(next, dataset === 'custom' ? 10 : BOOT_EPOCHS, false);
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
            const active = bp.config.activation === act;
            return (
              <button
                key={act}
                type="button"
                onClick={() => {
                  sfx.playClick();
                  bp.setActiveStory(null);
                  bp.rebuildLab({ ...bp.config, activation: act }, BOOT_EPOCHS, bp.config.dataset === 'custom');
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
            const active = bp.config.optimizer === opt;
            return (
              <button
                key={opt}
                type="button"
                onClick={() => {
                  sfx.playClick();
                  bp.setActiveStory(null);
                  bp.rebuildLab({ ...bp.config, optimizer: opt }, BOOT_EPOCHS, bp.config.dataset === 'custom');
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
            const active = bp.config.hiddenLayers.join(',') === key;
            return (
              <button
                key={key}
                type="button"
                onClick={() => {
                  sfx.playClick();
                  bp.setActiveStory(null);
                  bp.rebuildLab(
                    { ...bp.config, hiddenLayers: [...arch.layers] },
                    BOOT_EPOCHS,
                    bp.config.dataset === 'custom',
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
            {bp.config.learningRate.toFixed(3)}
          </span>
        </div>
        <input
          type="range"
          min={0.005}
          max={0.25}
          step={0.005}
          value={bp.config.learningRate}
          onChange={(e) => {
            const lr = Number(e.target.value);
            const next = { ...bp.config, learningRate: lr };
            bp.setConfig(next);
            bp.mlpRef.current.setLearningRate(lr);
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
            {bp.config.l2Reg.toFixed(4)}
          </span>
        </div>
        <input
          type="range"
          data-testid="l2-slider"
          min={0}
          max={0.05}
          step={0.0005}
          value={bp.config.l2Reg}
          onChange={(e) => {
            const l2Reg = Number(e.target.value);
            bp.setActiveStory(null);
            bp.setConfig({ ...bp.config, l2Reg });
            bp.mlpRef.current.setL2Reg(l2Reg);
          }}
          className="w-full lab-range"
        />
        <div className="flex justify-between text-[10px] font-mono text-slate-500">
          <span>0 (free to overfit)</span>
          <span>0.05 (strong decay)</span>
        </div>
      </label>
    </div>
  );
}
