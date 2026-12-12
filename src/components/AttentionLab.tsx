import { useMemo, useState } from 'react';
import { Columns2, Grid3x3, Lock, Share2, Sparkles, Unlock } from 'lucide-react';
import {
  ATTENTION_HEADS,
  ATTENTION_PRESETS,
  MAX_TEMPERATURE,
  MIN_TEMPERATURE,
  computeMultiHeadAttention,
  tokenizeSentence,
} from '../ml';
import {
  DEFAULT_ATTENTION_CONFIG,
  type AttentionConfig,
  type AttentionPreset,
  type AttentionViewMode,
  type CreatorStudioConfig,
} from '../types/lab';
import { sfx } from '../audio/sfx';
import { AttentionCanvas } from './AttentionCanvas';

const VIEW_MODES: Array<{
  id: AttentionViewMode;
  label: string;
  title: string;
  icon: typeof Grid3x3;
}> = [
  { id: 'matrix', label: 'Matrix', title: 'N×N attention heatmap', icon: Grid3x3 },
  { id: 'arcs', label: 'Arcs', title: 'Token arc graph', icon: Share2 },
  { id: 'split', label: 'Split', title: 'Arcs above, heatmap below', icon: Columns2 },
];

export interface AttentionLabProps {
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  creatorConfig: CreatorStudioConfig;
}

function findHighlightIndex(text: string, highlightToken?: string): number {
  const tokens = tokenizeSentence(text);
  if (!highlightToken) return Math.min(tokens.length - 1, 0);
  const lower = highlightToken.toLowerCase();
  const idx = tokens.findIndex((t) => t.toLowerCase() === lower);
  return idx >= 0 ? idx : 0;
}

export function AttentionLab({ canvasRef, creatorConfig }: AttentionLabProps) {
  const [config, setConfig] = useState<AttentionConfig>(() => ({
    ...DEFAULT_ATTENTION_CONFIG,
  }));
  const [activePresetId, setActivePresetId] = useState<string>(ATTENTION_PRESETS[0].id);

  const result = useMemo(() => computeMultiHeadAttention(config), [config]);

  const activeTokenIndex = useMemo(() => {
    const maxIdx = Math.max(0, result.tokens.length - 1);
    const chosen = config.selectedTokenIndex ?? 0;
    return Math.max(0, Math.min(maxIdx, chosen));
  }, [config.selectedTokenIndex, result.tokens.length]);

  const activeWeightsMatrix = useMemo(() => {
    if (config.selectedHead === 'all') return result.averageWeights;
    return result.heads[config.selectedHead]?.weights ?? result.averageWeights;
  }, [config.selectedHead, result]);

  const activeEntropies = useMemo(() => {
    if (config.selectedHead === 'all') return result.averageEntropies;
    return result.heads[config.selectedHead]?.entropies ?? result.averageEntropies;
  }, [config.selectedHead, result]);

  const activeHeadMeta =
    config.selectedHead === 'all'
      ? null
      : ATTENTION_HEADS[config.selectedHead] ?? ATTENTION_HEADS[0];

  const activePreset = useMemo(
    () => ATTENTION_PRESETS.find((p) => p.id === activePresetId) ?? null,
    [activePresetId],
  );

  const top3Attended = useMemo(() => {
    const row = activeWeightsMatrix[activeTokenIndex] ?? [];
    return row
      .map((weight, index) => ({
        index,
        token: result.tokens[index] ?? '',
        weight,
      }))
      .sort((a, b) => b.weight - a.weight)
      .slice(0, 3);
  }, [activeWeightsMatrix, activeTokenIndex, result.tokens]);

  const focusEntropy = activeEntropies[activeTokenIndex] ?? 0;
  const maxEntropy = Math.log2(Math.max(2, result.tokens.length));

  const handleSelectPreset = (preset: AttentionPreset) => {
    sfx.playClick();
    setActivePresetId(preset.id);
    const idx = findHighlightIndex(preset.text, preset.highlightToken);
    setConfig((prev) => ({
      ...prev,
      text: preset.text,
      selectedTokenIndex: idx,
    }));
  };

  const handleSelectToken = (idx: number) => {
    const row = activeWeightsMatrix[idx] ?? [];
    const peak = row.reduce((m, v) => Math.max(m, v), 0);
    sfx.playTokenFocus(peak);
    setConfig((prev) => ({ ...prev, selectedTokenIndex: idx }));
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_350px] gap-4 items-start">
      {/* Left: Attention Arcs + Scaled Dot-Product Matrix Stage */}
      <div className="min-w-0 space-y-3">
        {/* Editable Prompt Input + Accessible Token Strip */}
        <div className="lab-panel rounded-2xl p-3 space-y-2.5">
          <div className="flex flex-wrap items-center gap-2">
            <input
              type="text"
              data-testid="attention-text-input"
              aria-label="Transformer prompt sentence"
              value={config.text}
              onChange={(e) => {
                const nextText = e.target.value;
                setActivePresetId('');
                setConfig((prev) => ({
                  ...prev,
                  text: nextText,
                }));
              }}
              placeholder="Type any sentence to inspect multi-head attention..."
              className="flex-1 min-w-[200px] rounded-xl bg-slate-950/90 border border-slate-700/80 px-3 py-2 text-xs sm:text-sm text-slate-100 focus:outline-none focus:border-cyan-400/70"
            />

            <button
              type="button"
              data-testid="btn-causal-mask"
              aria-pressed={config.causalMask}
              onClick={() => {
                sfx.playClick();
                setConfig((prev) => ({ ...prev, causalMask: !prev.causalMask }));
              }}
              className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-2 text-xs font-semibold border transition shrink-0 ${
                config.causalMask
                  ? 'bg-amber-500/20 text-amber-200 border-amber-400/55 shadow-[0_0_16px_rgba(251,191,36,0.18)]'
                  : 'bg-slate-900/90 text-slate-300 border-slate-700/80 hover:text-white hover:border-slate-500'
              }`}
            >
              {config.causalMask ? (
                <Lock className="w-3.5 h-3.5 text-amber-300" />
              ) : (
                <Unlock className="w-3.5 h-3.5 text-cyan-300" />
              )}
              <span>Causal Mask</span>
            </button>

            <div
              role="group"
              aria-label="Attention view"
              className="inline-flex items-center gap-0.5 rounded-xl bg-slate-950/85 p-0.5 border border-slate-800/90 shrink-0"
            >
              {VIEW_MODES.map((mode) => {
                const active = config.viewMode === mode.id;
                return (
                  <button
                    key={mode.id}
                    type="button"
                    data-testid={`view-mode-${mode.id}`}
                    aria-pressed={active}
                    title={mode.title}
                    onClick={() => {
                      sfx.playClick();
                      setConfig((prev) => ({ ...prev, viewMode: mode.id }));
                    }}
                    className={`inline-flex items-center gap-1 rounded-lg px-2 py-1.5 text-[11px] font-semibold border transition ${
                      active
                        ? 'bg-cyan-500/20 text-cyan-100 border-cyan-400/50'
                        : 'text-slate-400 border-transparent hover:text-slate-200'
                    }`}
                  >
                    <mode.icon className="w-3 h-3 shrink-0" />
                    <span>{mode.label}</span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Accessible HTML Token Pill Strip */}
          <div
            role="group"
            aria-label="Select query token"
            className="flex flex-wrap items-center gap-1.5"
          >
            {result.tokens.map((tok, i) => {
              const selected = i === activeTokenIndex;
              const w = activeWeightsMatrix[activeTokenIndex]?.[i] ?? 0;
              return (
                <button
                  key={`${tok}-${i}`}
                  type="button"
                  aria-pressed={selected}
                  onClick={() => handleSelectToken(i)}
                  className={`rounded-lg px-2 py-1 text-[11px] font-mono transition border ${
                    selected
                      ? 'bg-cyan-500/25 text-white border-cyan-300/75 shadow-[0_0_12px_rgba(34,211,238,0.3)]'
                      : 'bg-slate-950/75 text-slate-300 border-slate-800 hover:border-slate-600'
                  }`}
                  style={
                    !selected && w > 0.14
                      ? { borderColor: `${activeHeadMeta?.color ?? '#22d3ee'}88` }
                      : undefined
                  }
                >
                  {tok}
                </button>
              );
            })}
          </div>
        </div>

        {/* HiDPI Attention Arcs & Heatmap Canvas */}
        <AttentionCanvas
          canvasRef={canvasRef}
          result={result}
          config={config}
          activeTokenIndex={activeTokenIndex}
          creatorConfig={creatorConfig}
          onSelectToken={handleSelectToken}
        />

        {activePreset && (
          <p className="text-[11px] text-slate-400 px-1">
            <span className="text-cyan-300 font-semibold">Insight:</span> {activePreset.note}
          </p>
        )}
      </div>

      {/* Right: Head Switcher, Temperature, Presets & Top-3 Attended Readout */}
      <aside className="min-w-0 space-y-3">
        {/* Top-3 Attended Tokens + Shannon Entropy */}
        <div className="lab-panel rounded-2xl p-3.5 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <div>
              <div className="text-[10px] uppercase tracking-wider text-slate-400">
                Query Token Focus
              </div>
              <div className="text-sm font-bold font-mono text-white">
                &ldquo;{result.tokens[activeTokenIndex] ?? ''}&rdquo;
                <span className="ml-1.5 text-[11px] font-normal text-slate-400">
                  pos #{activeTokenIndex}
                </span>
              </div>
            </div>
            <div className="text-right rounded-xl bg-slate-950/85 border border-slate-800 px-2.5 py-1.5">
              <div className="text-[9.5px] uppercase tracking-wider text-slate-400">
                Shannon Entropy
              </div>
              <div className="text-xs font-bold font-mono tabular-nums text-cyan-300">
                H = {focusEntropy.toFixed(2)} bits
              </div>
              <div className="text-[9px] font-mono tabular-nums text-slate-500">
                max {maxEntropy.toFixed(2)}
              </div>
            </div>
          </div>

          <div className="space-y-2">
            <div className="text-[10px] uppercase tracking-wider text-slate-400 font-semibold">
              Top-3 Attended Tokens
            </div>
            {top3Attended.map((item, rank) => (
              <div key={`${item.index}-${rank}`} className="space-y-1">
                <div className="flex items-center justify-between text-xs font-mono">
                  <span className="text-slate-100 font-semibold">
                    #{rank + 1} {item.token}
                  </span>
                  <span className="tabular-nums text-cyan-200">
                    {(item.weight * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="h-1.5 rounded-full bg-slate-900 overflow-hidden">
                  <div
                    className="h-full rounded-full transition-all duration-150"
                    style={{
                      width: `${Math.max(2, Math.min(100, item.weight * 100))}%`,
                      backgroundColor: activeHeadMeta?.color ?? '#22d3ee',
                    }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Attention Head Tabs & Temperature */}
        <div className="lab-panel rounded-2xl p-3.5 space-y-3 text-xs">
          <div className="space-y-1.5">
            <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
              Attention Head
            </span>
            <div className="grid grid-cols-1 gap-1.5">
              <button
                type="button"
                data-testid="head-tab-all"
                aria-pressed={config.selectedHead === 'all'}
                onClick={() => {
                  sfx.playClick();
                  setConfig((prev) => ({ ...prev, selectedHead: 'all' }));
                }}
                className={`flex items-center justify-between rounded-xl px-3 py-2 text-left border transition ${
                  config.selectedHead === 'all'
                    ? 'bg-cyan-500/20 text-cyan-100 border-cyan-400/55'
                    : 'bg-slate-950/75 text-slate-300 border-slate-800 hover:border-slate-600'
                }`}
              >
                <span className="font-semibold">All Heads (Mean Pooled)</span>
                <span className="text-[10px] font-mono text-slate-400">4×dₖ</span>
              </button>

              {ATTENTION_HEADS.map((head) => {
                const active = config.selectedHead === head.index;
                return (
                  <button
                    key={head.index}
                    type="button"
                    data-testid={`head-tab-${head.index}`}
                    aria-pressed={active}
                    onClick={() => {
                      sfx.playClick();
                      setConfig((prev) => ({ ...prev, selectedHead: head.index }));
                    }}
                    className={`flex items-center justify-between gap-2 rounded-xl px-3 py-2 text-left border transition ${
                      active
                        ? 'bg-slate-900 text-white border-slate-500'
                        : 'bg-slate-950/75 text-slate-300 border-slate-800 hover:border-slate-600'
                    }`}
                    style={active ? { borderColor: `${head.color}aa` } : undefined}
                  >
                    <span className="inline-flex items-center gap-2 min-w-0">
                      <span
                        className="w-2.5 h-2.5 rounded-full shrink-0"
                        style={{ backgroundColor: head.color }}
                      />
                      <span className="truncate font-semibold">
                        H{head.index}: {head.name}
                      </span>
                    </span>
                  </button>
                );
              })}
            </div>

            {activeHeadMeta && (
              <p className="text-[11px] text-slate-400 leading-relaxed pt-1">
                {activeHeadMeta.description}
              </p>
            )}
          </div>

          {/* Temperature Slider */}
          <label className="block space-y-1.5 pt-1">
            <div className="flex items-center justify-between">
              <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
                Softmax Temperature <span className="normal-case">(τ)</span>
              </span>
              <span className="font-mono tabular-nums text-cyan-300">
                {config.temperature.toFixed(2)}
              </span>
            </div>
            <input
              type="range"
              data-testid="temperature-slider"
              min={MIN_TEMPERATURE}
              max={MAX_TEMPERATURE}
              step={0.05}
              value={config.temperature}
              onChange={(e) =>
                setConfig((prev) => ({ ...prev, temperature: Number(e.target.value) }))
              }
              className="w-full lab-range"
            />
            <div className="flex justify-between text-[10px] font-mono text-slate-500">
              <span>0.10 (Sharp)</span>
              <span>3.00 (Uniform)</span>
            </div>
          </label>
        </div>

        {/* Curated Prompt Presets */}
        <div className="lab-panel rounded-2xl p-3.5 space-y-2">
          <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
            <Sparkles className="w-3.5 h-3.5 text-cyan-300" />
            <span>Curated Attention Presets</span>
          </div>
          <div className="grid grid-cols-1 gap-1.5">
            {ATTENTION_PRESETS.map((preset) => {
              const active = activePresetId === preset.id;
              return (
                <button
                  key={preset.id}
                  type="button"
                  data-testid={`preset-${preset.id}`}
                  onClick={() => handleSelectPreset(preset)}
                  className={`rounded-xl px-3 py-2 text-left border transition ${
                    active
                      ? 'bg-cyan-500/18 text-cyan-100 border-cyan-400/50'
                      : 'bg-slate-950/75 text-slate-300 border-slate-800 hover:border-slate-600 hover:text-white'
                  }`}
                >
                  <div className="text-xs font-semibold">{preset.title}</div>
                  <div className="text-[10.5px] text-slate-400 truncate mt-0.5">
                    {preset.text}
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      </aside>
    </div>
  );
}
