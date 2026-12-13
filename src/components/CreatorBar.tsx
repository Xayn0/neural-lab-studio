import { useState } from 'react';
import { Camera, Eye, Film, Settings2, Sigma, Square, Video } from 'lucide-react';
import type { CreatorAspect, CreatorStudioConfig, LabId } from '../types/lab';
import { sfx } from '../audio/sfx';
import { useCanvasCapture } from './capture/useCanvasCapture';

export interface CreatorBarProps {
  creatorConfig: CreatorStudioConfig;
  onChange: (next: CreatorStudioConfig) => void;
  activeLab: LabId;
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  isRecording: boolean;
  onRecordingChange: (recording: boolean) => void;
}

const ASPECT_OPTIONS: Array<{ id: CreatorAspect; label: string; shortLabel: string }> = [
  { id: 'studio', label: 'Default', shortLabel: 'Default' },
  { id: 'reels-9-16', label: 'Portrait 9:16', shortLabel: '9:16' },
  { id: 'youtube-16-9', label: 'Landscape 16:9', shortLabel: '16:9' },
  { id: 'square-1-1', label: 'Square 1:1', shortLabel: '1:1' },
];

/** Export bar: canvas framing, overlay toggles, PNG snapshot and video recording of the active lab. */
export function CreatorBar({
  creatorConfig,
  onChange,
  activeLab,
  canvasRef,
  isRecording,
  onRecordingChange,
}: CreatorBarProps) {
  const [studioOpen, setStudioOpen] = useState(false);
  const { statusNote, formattedTime, handleSnapshotPng, handleToggleRecord } = useCanvasCapture({
    canvasRef,
    activeLab,
    creatorConfig,
    isRecording,
    onRecordingChange,
  });

  return (
    <section
      aria-label="Snapshot and recording controls"
      className="lab-panel rounded-2xl p-3 sm:px-4 sm:py-3 mt-3"
    >
      <div className="flex flex-wrap items-center justify-between gap-2.5">
        {/* Left: settings toggle + aspect framing */}
        <div className="flex flex-wrap items-center gap-1.5 min-w-0">
          <button
            type="button"
            data-testid="btn-creator-studio"
            aria-pressed={studioOpen}
            onClick={() => {
              sfx.playClick();
              setStudioOpen((open) => !open);
            }}
            className={`inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 text-xs font-semibold transition border ${
              studioOpen || creatorConfig.aspect !== 'studio'
                ? 'bg-cyan-500/18 text-cyan-200 border-cyan-400/50 shadow-[0_0_16px_rgba(34,211,238,0.18)]'
                : 'bg-slate-900/80 text-slate-300 border-slate-700/70 hover:border-slate-500/80 hover:text-white'
            }`}
          >
            <Settings2 className="w-3.5 h-3.5 text-cyan-300 shrink-0" />
            <span>Export</span>
          </button>

          <div
            role="group"
            aria-label="Canvas aspect framing"
            className="inline-flex flex-wrap items-center gap-1 rounded-xl bg-slate-950/75 p-1 border border-slate-800/80"
          >
            {ASPECT_OPTIONS.map((opt) => {
              const active = creatorConfig.aspect === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  data-testid={`aspect-btn-${opt.id}`}
                  aria-pressed={active}
                  disabled={isRecording}
                  onClick={() => {
                    sfx.playClick();
                    onChange({ ...creatorConfig, aspect: opt.id });
                  }}
                  className={`px-2 py-1 rounded-lg text-[11px] font-medium transition ${
                    active
                      ? 'bg-cyan-400/20 text-cyan-200 border border-cyan-400/45'
                      : 'text-slate-400 border border-transparent hover:text-slate-200 hover:bg-slate-800/70'
                  } disabled:opacity-45 disabled:cursor-not-allowed`}
                >
                  <span className="hidden sm:inline">{opt.label}</span>
                  <span className="sm:hidden">{opt.shortLabel}</span>
                </button>
              );
            })}
          </div>
        </div>

        {/* Right: capture actions */}
        <div className="flex flex-wrap items-center gap-2">
          {statusNote && (
            <span className="text-[11px] font-mono text-cyan-300 bg-cyan-950/70 border border-cyan-500/30 rounded-lg px-2 py-1">
              {statusNote}
            </span>
          )}

          <button
            type="button"
            data-testid="btn-snapshot-png"
            onClick={handleSnapshotPng}
            className="inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-semibold bg-slate-900/90 text-slate-100 border border-slate-700/80 hover:border-cyan-400/60 hover:text-cyan-100 transition"
          >
            <Camera className="w-3.5 h-3.5 text-cyan-300 shrink-0" />
            <span>Save PNG</span>
          </button>

          <button
            type="button"
            data-testid="btn-record-video"
            aria-pressed={isRecording}
            onClick={handleToggleRecord}
            className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-semibold border transition ${
              isRecording
                ? 'bg-rose-500/25 text-rose-100 border-rose-400/70 shadow-[0_0_18px_rgba(244,63,94,0.35)]'
                : 'bg-gradient-to-r from-cyan-500/20 to-violet-500/20 text-cyan-100 border-cyan-400/40 hover:border-cyan-300/70'
            }`}
          >
            {isRecording ? (
              <>
                <Square className="w-3 h-3 fill-rose-400 text-rose-300 animate-pulse shrink-0" />
                <span className="tabular-nums">Stop · {formattedTime}</span>
              </>
            ) : (
              <>
                <Video className="w-3.5 h-3.5 text-rose-300 shrink-0" />
                <span>Record video</span>
              </>
            )}
          </button>
        </div>
      </div>

      {/* Overlay settings */}
      {studioOpen && (
        <div className="mt-3 pt-3 border-t border-slate-800/80 flex flex-wrap items-center gap-3 text-xs">
          <button
            type="button"
            aria-pressed={creatorConfig.showHud}
            onClick={() => {
              sfx.playClick();
              onChange({ ...creatorConfig, showHud: !creatorConfig.showHud });
            }}
            className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 border font-medium transition ${
              creatorConfig.showHud
                ? 'bg-cyan-500/15 text-cyan-200 border-cyan-400/40'
                : 'bg-slate-900/70 text-slate-400 border-slate-700/70'
            }`}
          >
            <Eye className="w-3.5 h-3.5 shrink-0" />
            <span>HUD Overlay</span>
          </button>

          <button
            type="button"
            aria-pressed={creatorConfig.showFormula}
            onClick={() => {
              sfx.playClick();
              onChange({ ...creatorConfig, showFormula: !creatorConfig.showFormula });
            }}
            className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 border font-medium transition ${
              creatorConfig.showFormula
                ? 'bg-violet-500/15 text-violet-200 border-violet-400/40'
                : 'bg-slate-900/70 text-slate-400 border-slate-700/70'
            }`}
          >
            <Sigma className="w-3.5 h-3.5 shrink-0" />
            <span>Math Formula</span>
          </button>

          <label className="inline-flex items-center gap-2 text-slate-300 ml-auto">
            <Film className="w-3.5 h-3.5 text-slate-400 shrink-0" />
            <span className="text-[11px] uppercase tracking-wider text-slate-400">Watermark</span>
            <input
              type="text"
              maxLength={24}
              value={creatorConfig.watermark}
              onChange={(e) => onChange({ ...creatorConfig, watermark: e.target.value })}
              placeholder="optional"
              className="w-28 rounded-lg bg-slate-950/90 border border-slate-700/80 px-2.5 py-1 text-xs font-mono text-slate-100 focus:outline-none focus:border-cyan-400/70"
            />
          </label>
        </div>
      )}
    </section>
  );
}
