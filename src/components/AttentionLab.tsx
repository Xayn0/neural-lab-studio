import { useMemo, useState } from 'react';
import { Dice5 } from 'lucide-react';
import {
  ATTENTION_PRESETS,
  TOY_TASKS,
  computeMultiHeadAttention,
  computeTrainedAttention,
  tokenizeSentence,
} from '../ml';
import {
  DEFAULT_ATTENTION_CONFIG,
  type AttentionConfig,
  type AttentionPreset,
  type AttentionWeightSource,
  type CreatorStudioConfig,
} from '../types/lab';
import { sfx } from '../audio/sfx';
import { AttentionCanvas } from './AttentionCanvas';
import { AttentionInspector } from './attention/AttentionInspector';
import { AttentionModeHeader } from './attention/AttentionModeHeader';
import { AttentionPresetList } from './attention/AttentionPresetList';
import { AttentionPromptBar } from './attention/AttentionPromptBar';
import { ToySequenceBar, ToyTrainingPanel } from './attention/ToyTrainingPanel';
import { useToyAttentionTraining } from './attention/useToyAttentionTraining';

export interface AttentionLabProps {
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  creatorConfig: CreatorStudioConfig;
}

function findHighlightIndex(text: string, highlightToken?: string): number {
  const tokens = tokenizeSentence(text);
  if (!highlightToken) return 0;
  const lower = highlightToken.toLowerCase();
  const idx = tokens.findIndex((t) => t.toLowerCase() === lower);
  return idx >= 0 ? idx : 0;
}

export function AttentionLab({ canvasRef, creatorConfig }: AttentionLabProps) {
  const [mode, setMode] = useState<AttentionWeightSource>('handcrafted');
  const [config, setConfig] = useState<AttentionConfig>(() => ({ ...DEFAULT_ATTENTION_CONFIG }));
  const [activePresetId, setActivePresetId] = useState<string>(ATTENTION_PRESETS[0].id);
  const training = useToyAttentionTraining();
  const { state: toy, model } = training;

  const result = useMemo(() => {
    if (mode === 'trained') return computeTrainedAttention(model, toy.sample.x, config.temperature);
    return computeMultiHeadAttention({ ...config, weightSource: mode });
    // toy.step invalidates the memo while the (mutable) model trains.
  }, [mode, config, model, toy.sample, toy.step]);

  const predictions = useMemo(
    () => (mode === 'trained' ? model.forward(toy.sample.x).probs.map((p) => p.indexOf(Math.max(...p))) : []),
    [mode, model, toy.sample, toy.step],
  );

  const numHeads = result.heads.length;
  const selectedHead = config.selectedHead === 'all' || config.selectedHead < numHeads ? config.selectedHead : 'all';
  const causalMask = mode === 'trained' ? TOY_TASKS[toy.task].causal : config.causalMask;
  const viewConfig: AttentionConfig = { ...config, selectedHead, causalMask };

  const maxIdx = Math.max(0, result.tokens.length - 1);
  const activeTokenIndex = Math.max(0, Math.min(maxIdx, config.selectedTokenIndex ?? 0));
  const activeWeights = selectedHead === 'all' ? result.averageWeights : result.heads[selectedHead].weights;
  const activeEntropies = selectedHead === 'all' ? result.averageEntropies : result.heads[selectedHead].entropies;
  const activeRow = activeWeights[activeTokenIndex] ?? [];
  const accentColor = selectedHead === 'all' ? '#22d3ee' : result.heads[selectedHead].head.color;
  const activePreset = ATTENTION_PRESETS.find((p) => p.id === activePresetId) ?? null;

  const handleSelectPreset = (preset: AttentionPreset) => {
    sfx.playClick();
    setActivePresetId(preset.id);
    setConfig((prev) => ({
      ...prev,
      text: preset.text,
      selectedTokenIndex: findHighlightIndex(preset.text, preset.highlightToken),
    }));
  };

  const handleSelectToken = (idx: number) => {
    const row = activeWeights[idx] ?? [];
    sfx.playTokenFocus(row.reduce((m, v) => Math.max(m, v), 0));
    setConfig((prev) => ({ ...prev, selectedTokenIndex: idx }));
  };

  const handleMode = (next: AttentionWeightSource) => {
    if (next === mode) return;
    sfx.playClick();
    if (mode === 'trained') training.setPlaying(false);
    setMode(next);
  };

  const sentenceMode = mode !== 'trained';

  return (
    <div className="space-y-3">
      <AttentionModeHeader mode={mode} onChange={handleMode} />

      <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_350px] gap-4 items-start">
        <div className="min-w-0 space-y-3">
          <AttentionPromptBar
            text={sentenceMode ? config.text : null}
            onTextChange={(text) => {
              setActivePresetId('');
              setConfig((prev) => ({ ...prev, text }));
            }}
            inputSlot={<ToySequenceBar sample={toy.sample} onNewSample={training.newSample} />}
            causalMask={causalMask}
            causalLockedReason={sentenceMode ? undefined : 'The mask is fixed by the task the model was trained on'}
            onToggleCausal={() => setConfig((prev) => ({ ...prev, causalMask: !prev.causalMask }))}
            viewMode={config.viewMode ?? 'split'}
            onViewMode={(viewMode) => setConfig((prev) => ({ ...prev, viewMode }))}
            tokens={result.tokens}
            activeTokenIndex={activeTokenIndex}
            activeRow={activeRow}
            accentColor={accentColor}
            onSelectToken={handleSelectToken}
          />

          <AttentionCanvas
            canvasRef={canvasRef}
            result={result}
            config={viewConfig}
            activeTokenIndex={activeTokenIndex}
            creatorConfig={creatorConfig}
            onSelectToken={handleSelectToken}
          />

          {mode === 'handcrafted' && activePreset && (
            <p className="text-[11px] text-slate-400 px-1" data-testid="attention-preset-note">
              <span className="text-cyan-300 font-semibold">What you see:</span> {activePreset.note}
            </p>
          )}
          {mode === 'random' && (
            <div className="flex flex-wrap items-center gap-2 px-1 text-[11px] text-slate-400">
              <span>Seed {config.randomSeed ?? 7}.</span>
              <button
                type="button"
                data-testid="btn-attention-reroll"
                onClick={() => {
                  sfx.playClick();
                  setConfig((prev) => ({ ...prev, randomSeed: (prev.randomSeed ?? 7) + 1 }));
                }}
                className="inline-flex items-center gap-1.5 rounded-lg px-2 py-1 font-medium bg-slate-900/80 text-slate-300 border border-slate-700/70 hover:text-white hover:border-slate-500 transition"
              >
                <Dice5 className="w-3.5 h-3.5" />
                Re-roll weights
              </button>
            </div>
          )}
        </div>

        <aside className="min-w-0 space-y-3">
          {mode === 'trained' && (
            <ToyTrainingPanel
              state={toy}
              predictions={predictions}
              stepsPerFrame={training.stepsPerFrame}
              onStepsPerFrame={training.setStepsPerFrame}
              onPlay={training.setPlaying}
              onBurst={training.trainBurst}
              onReset={training.reset}
            />
          )}
          <AttentionInspector
            result={result}
            selectedHead={selectedHead}
            onSelectHead={(head) => setConfig((prev) => ({ ...prev, selectedHead: head }))}
            activeTokenIndex={activeTokenIndex}
            activeRow={activeRow}
            focusEntropy={activeEntropies[activeTokenIndex] ?? 0}
            temperature={config.temperature}
            onTemperature={(temperature) => setConfig((prev) => ({ ...prev, temperature }))}
          />
          {sentenceMode && <AttentionPresetList activePresetId={activePresetId} onSelect={handleSelectPreset} />}
        </aside>
      </div>
    </div>
  );
}
