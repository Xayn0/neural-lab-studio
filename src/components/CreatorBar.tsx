import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Camera,
  Clapperboard,
  Eye,
  Film,
  Sigma,
  SlidersHorizontal,
  Square,
  Video,
} from 'lucide-react';
import type { CreatorAspect, CreatorStudioConfig, LabId } from '../types/lab';
import { sfx } from '../audio/sfx';

export interface CreatorBarProps {
  creatorConfig: CreatorStudioConfig;
  onChange: (next: CreatorStudioConfig) => void;
  activeLab: LabId;
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  isRecording: boolean;
  onRecordingChange: (recording: boolean) => void;
}

const ASPECT_OPTIONS: Array<{
  id: CreatorAspect;
  label: string;
  shortLabel: string;
}> = [
  { id: 'studio', label: 'Studio', shortLabel: 'Studio' },
  { id: 'reels-9-16', label: 'Reels 9:16', shortLabel: '9:16' },
  { id: 'youtube-16-9', label: 'YouTube 16:9', shortLabel: '16:9' },
  { id: 'square-1-1', label: 'Square 1:1', shortLabel: '1:1' },
];

export function getCreatorFrameClasses(aspect: CreatorAspect): string {
  switch (aspect) {
    case 'reels-9-16':
      return 'w-full max-w-[330px] sm:max-w-[360px] aspect-[9/16] mx-auto';
    case 'youtube-16-9':
      return 'w-full aspect-[16/9] max-h-[540px] mx-auto';
    case 'square-1-1':
      return 'w-full max-w-[540px] aspect-square mx-auto';
    case 'studio':
    default:
      return 'w-full aspect-[4/3] sm:aspect-[16/11] min-h-[300px] sm:min-h-[420px] max-h-[560px]';
  }
}

export interface CanvasOverlayInfo {
  labTitle: string;
  subtitle: string;
  formula: string;
  accentColor: string;
  metrics?: string[];
  badge?: string | null;
}

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
): void {
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.arcTo(x + w, y, x + w, y + h, radius);
  ctx.arcTo(x + w, y + h, x, y + h, radius);
  ctx.arcTo(x, y + h, x, y, radius);
  ctx.arcTo(x, y, x + w, y, radius);
  ctx.closePath();
}

/**
 * Burns studio HUD, math formula, optional inspection badge, and watermark directly into any lab canvas.
 */
export function drawCreatorCanvasChrome(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  creatorConfig: CreatorStudioConfig,
  info: CanvasOverlayInfo,
): void {
  const compact = width < 400;
  const pad = compact ? 10 : 14;
  const fontMono = 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace';
  const fontSans = 'Inter, ui-sans-serif, system-ui, -apple-system, sans-serif';

  ctx.save();

  // Subtle corner frame brackets in social aspect modes
  if (creatorConfig.aspect !== 'studio') {
    const bLen = 14;
    ctx.strokeStyle = 'rgba(34, 211, 238, 0.35)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(pad - 3, pad - 3 + bLen);
    ctx.lineTo(pad - 3, pad - 3);
    ctx.lineTo(pad - 3 + bLen, pad - 3);
    ctx.moveTo(width - pad + 3 - bLen, pad - 3);
    ctx.lineTo(width - pad + 3, pad - 3);
    ctx.lineTo(width - pad + 3, pad - 3 + bLen);
    ctx.moveTo(pad - 3, height - pad + 3 - bLen);
    ctx.lineTo(pad - 3, height - pad + 3);
    ctx.lineTo(pad - 3 + bLen, height - pad + 3);
    ctx.moveTo(width - pad + 3 - bLen, height - pad + 3);
    ctx.lineTo(width - pad + 3, height - pad + 3);
    ctx.lineTo(width - pad + 3, height - pad + 3 - bLen);
    ctx.stroke();
  }

  // Top-left HUD block
  if (creatorConfig.showHud) {
    const titleSize = compact ? 11 : 12;
    const subSize = compact ? 9.5 : 10.5;
    ctx.font = `700 ${titleSize}px ${fontSans}`;
    const titleW = ctx.measureText(info.labTitle).width;
    ctx.font = `500 ${subSize}px ${fontMono}`;
    const subW = ctx.measureText(info.subtitle).width;
    const boxW = Math.min(width - pad * 2, Math.max(titleW, subW) + 28);
    const boxH = compact ? 36 : 40;

    drawRoundedRect(ctx, pad, pad, boxW, boxH, 9);
    ctx.fillStyle = 'rgba(6, 9, 19, 0.78)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
    ctx.lineWidth = 1;
    ctx.stroke();

    // Accent indicator dot
    ctx.beginPath();
    ctx.arc(pad + 11, pad + 13, 3.2, 0, Math.PI * 2);
    ctx.fillStyle = info.accentColor;
    ctx.fill();

    ctx.fillStyle = '#f8fafc';
    ctx.font = `700 ${titleSize}px ${fontSans}`;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    ctx.fillText(info.labTitle, pad + 20, pad + 13, boxW - 26);

    ctx.fillStyle = '#94a3b8';
    ctx.font = `500 ${subSize}px ${fontMono}`;
    ctx.fillText(info.subtitle, pad + 10, pad + boxH - 11, boxW - 18);

    // Optional live metric chips on top-right
    if (info.metrics && info.metrics.length > 0 && width >= 330) {
      ctx.font = `600 ${compact ? 9.5 : 10.5}px ${fontMono}`;
      const joined = info.metrics.join(' · ');
      const mW = Math.min(width - boxW - pad * 3, ctx.measureText(joined).width + 16);
      if (mW > 56) {
        drawRoundedRect(ctx, width - pad - mW, pad, mW, 24, 7);
        ctx.fillStyle = 'rgba(6, 9, 19, 0.78)';
        ctx.fill();
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.2)';
        ctx.stroke();
        ctx.fillStyle = '#e2e8f0';
        ctx.textAlign = 'right';
        ctx.fillText(joined, width - pad - 8, pad + 12.5, mW - 14);
      }
    }
  }

  // Optional inspection badge (e.g. Inspecting L1·N3)
  if (info.badge) {
    ctx.font = `600 ${compact ? 10 : 11}px ${fontMono}`;
    const bW = ctx.measureText(info.badge).width + 20;
    const bY = creatorConfig.showHud ? pad + (compact ? 42 : 46) : pad;
    drawRoundedRect(ctx, pad, bY, bW, 24, 7);
    ctx.fillStyle = 'rgba(14, 116, 144, 0.88)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(34, 211, 238, 0.75)';
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = '#ecfeff';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(info.badge, pad + 10, bY + 12.5);
  }

  // Bottom-left Math Formula overlay
  const bottomY = height - pad - 24;
  if (creatorConfig.showFormula && info.formula) {
    ctx.font = `500 ${compact ? 9.5 : 11}px ${fontMono}`;
    const maxFormulaW = Math.max(120, width - pad * 2 - (creatorConfig.watermark ? 105 : 0));
    const measured = ctx.measureText(info.formula).width + 18;
    const fW = Math.min(maxFormulaW, measured);

    drawRoundedRect(ctx, pad, bottomY, fW, 24, 7);
    ctx.fillStyle = 'rgba(6, 9, 19, 0.8)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = '#bae6fd';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(info.formula, pad + 9, bottomY + 12.5, fW - 18);
  }

  // Bottom-right Watermark
  const wm = creatorConfig.watermark.trim();
  if (wm) {
    ctx.font = `700 ${compact ? 10 : 11}px ${fontMono}`;
    const wmW = ctx.measureText(wm).width + 16;
    drawRoundedRect(ctx, width - pad - wmW, bottomY, wmW, 24, 7);
    ctx.fillStyle = 'rgba(6, 9, 19, 0.78)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(34, 211, 238, 0.3)';
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = '#e2e8f0';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText(wm, width - pad - 8, bottomY + 12.5);
  }

  ctx.restore();
}

function triggerDownload(href: string, filename: string, shouldRevoke: boolean): void {
  const link = document.createElement('a');
  link.href = href;
  link.download = filename;
  link.rel = 'noopener';
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  if (shouldRevoke && typeof URL !== 'undefined' && typeof URL.revokeObjectURL === 'function') {
    window.setTimeout(() => {
      try {
        URL.revokeObjectURL(href);
      } catch {
        // Ignore revoke errors
      }
    }, 4000);
  }
}

const NATIVE_EXPORT_UNAVAILABLE =
  'Export saved to browser downloads is unavailable in APK; open in mobile browser to save PNG/Video.';

/** True inside the Capacitor Android/iOS WebView, where blob `<a download>` links are silently dropped. */
function isNativePlatform(): boolean {
  if (typeof window === 'undefined') return false;
  return Boolean(
    (window as unknown as { Capacitor?: { isNativePlatform?: () => boolean } }).Capacitor?.isNativePlatform?.(),
  );
}

type NativeShareResult = 'shared' | 'cancelled' | 'unavailable';

/** Hands a captured blob to the native share sheet; never claims success unless the sheet accepted it. */
async function shareBlobNative(blob: Blob, filename: string, mime: string): Promise<NativeShareResult> {
  try {
    if (typeof navigator === 'undefined' || typeof navigator.share !== 'function') return 'unavailable';
    if (typeof navigator.canShare !== 'function') return 'unavailable';
    const data: ShareData = { files: [new File([blob], filename, { type: mime })], title: filename };
    if (!navigator.canShare(data)) return 'unavailable';
    await navigator.share(data);
    return 'shared';
  } catch (err) {
    return err instanceof DOMException && err.name === 'AbortError' ? 'cancelled' : 'unavailable';
  }
}

export function CreatorBar({
  creatorConfig,
  onChange,
  activeLab,
  canvasRef,
  isRecording,
  onRecordingChange,
}: CreatorBarProps) {
  const [studioOpen, setStudioOpen] = useState(false);
  const [statusNote, setStatusNote] = useState<string | null>(null);
  const [recordSeconds, setRecordSeconds] = useState(0);

  const recorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const timerRef = useRef<number | null>(null);
  const noteTimerRef = useRef<number | null>(null);
  /** Marks only the currently active recording's closure as discarded (chunks/aborted live per recording). */
  const discardActiveRef = useRef<(() => void) | null>(null);

  const flashNote = useCallback((msg: string) => {
    setStatusNote(msg);
    if (noteTimerRef.current !== null) {
      window.clearTimeout(noteTimerRef.current);
    }
    noteTimerRef.current = window.setTimeout(() => {
      setStatusNote(null);
      noteTimerRef.current = null;
    }, 2400);
  }, []);

  const stopTracks = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => {
        try {
          track.stop();
        } catch {
          // Ignore track stop errors
        }
      });
      streamRef.current = null;
    }
    setRecordSeconds(0);
  }, []);

  const forceStopRecording = useCallback(
    (discardOutput: boolean) => {
      if (discardOutput) discardActiveRef.current?.();
      discardActiveRef.current = null;
      const recorder = recorderRef.current;
      recorderRef.current = null;
      if (recorder && recorder.state !== 'inactive') {
        try {
          recorder.stop();
        } catch {
          // Ignore stop errors
        }
      }
      stopTracks();
      onRecordingChange(false);
    },
    [onRecordingChange, stopTracks],
  );

  // Stop active recording cleanly when switching labs
  const prevLabRef = useRef<LabId>(activeLab);
  useEffect(() => {
    if (prevLabRef.current !== activeLab) {
      prevLabRef.current = activeLab;
      if (recorderRef.current || streamRef.current) {
        forceStopRecording(true);
      }
    }
  }, [activeLab, forceStopRecording]);

  // Stop active recording cleanly on unmount
  useEffect(() => {
    return () => {
      if (noteTimerRef.current !== null) {
        window.clearTimeout(noteTimerRef.current);
      }
      forceStopRecording(true);
    };
  }, [forceStopRecording]);

  const exportOnNative = (blob: Blob, filename: string, mime: string, kind: 'PNG' | 'Video') => {
    void shareBlobNative(blob, filename, mime).then((result) => {
      if (result === 'shared') flashNote(`${kind} Shared`);
      else if (result === 'unavailable') flashNote(NATIVE_EXPORT_UNAVAILABLE);
    });
  };

  const handleSnapshotPng = () => {
    const canvas = canvasRef.current;
    if (!canvas) {
      flashNote('Canvas not ready');
      return;
    }
    sfx.playCapture();
    const filename = `neurallab-${activeLab}-${creatorConfig.aspect}.png`;
    const native = isNativePlatform();

    const fallbackDataUrl = () => {
      try {
        const dataUrl = typeof canvas.toDataURL === 'function' ? canvas.toDataURL('image/png') : '';
        if (dataUrl && native) {
          void fetch(dataUrl)
            .then((res) => res.blob())
            .then((blob) => exportOnNative(blob, filename, 'image/png', 'PNG'))
            .catch(() => flashNote(NATIVE_EXPORT_UNAVAILABLE));
          return;
        }
        if (dataUrl) {
          triggerDownload(dataUrl, filename, false);
          flashNote('PNG Saved');
          return;
        }
      } catch {
        // Ignore jsdom canvas errors
      }
      flashNote('PNG Ready');
    };

    if (typeof canvas.toBlob === 'function') {
      try {
        canvas.toBlob((blob) => {
          if (blob && native) {
            exportOnNative(blob, filename, 'image/png', 'PNG');
          } else if (blob && typeof URL !== 'undefined' && typeof URL.createObjectURL === 'function') {
            const url = URL.createObjectURL(blob);
            triggerDownload(url, filename, true);
            flashNote('PNG Saved');
          } else {
            fallbackDataUrl();
          }
        }, 'image/png');
      } catch {
        fallbackDataUrl();
      }
    } else {
      fallbackDataUrl();
    }
  };

  const handleToggleRecord = () => {
    if (isRecording || recorderRef.current) {
      sfx.playCapture();
      forceStopRecording(false);
      flashNote(isNativePlatform() ? 'Recording stopped' : 'Video Saved');
      return;
    }

    const canvas = canvasRef.current;
    if (!canvas || typeof canvas.captureStream !== 'function' || typeof MediaRecorder === 'undefined') {
      flashNote('Recording unsupported in this browser');
      return;
    }

    // Per-recording state lives in this closure so a late onstop of an old recorder cannot touch a new one.
    const chunks: Blob[] = [];
    let aborted = false;
    let stream: MediaStream | null = null;
    const stopOwnTracks = () => {
      stream?.getTracks().forEach((track) => {
        try {
          track.stop();
        } catch {
          // Ignore track stop errors
        }
      });
    };

    try {
      stream = canvas.captureStream(60);
      const mimeCandidates = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm'];
      const mimeType =
        typeof MediaRecorder.isTypeSupported === 'function'
          ? mimeCandidates.find((m) => MediaRecorder.isTypeSupported(m))
          : undefined;
      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 6_000_000 })
        : new MediaRecorder(stream);

      streamRef.current = stream;
      recorderRef.current = recorder;
      discardActiveRef.current = () => {
        aborted = true;
      };

      // Only the still-active recorder may reset shared recording state.
      const releaseIfActive = () => {
        stopOwnTracks();
        if (recorderRef.current === recorder) {
          recorderRef.current = null;
          discardActiveRef.current = null;
          stopTracks();
          onRecordingChange(false);
        }
      };

      recorder.ondataavailable = (ev: BlobEvent) => {
        if (ev.data && ev.data.size > 0) {
          chunks.push(ev.data);
        }
      };

      recorder.onerror = () => {
        aborted = true;
        releaseIfActive();
        flashNote('Recording failed');
      };

      recorder.onstop = () => {
        releaseIfActive();
        if (aborted || chunks.length === 0) return;

        const blob = new Blob(chunks, { type: mimeType ?? 'video/webm' });
        const filename = `neurallab-${activeLab}-${creatorConfig.aspect}.webm`;
        if (isNativePlatform()) {
          exportOnNative(blob, filename, blob.type, 'Video');
        } else if (typeof URL !== 'undefined' && typeof URL.createObjectURL === 'function') {
          triggerDownload(URL.createObjectURL(blob), filename, true);
        }
      };

      recorder.start(250);
      sfx.playCapture();
      onRecordingChange(true);
      setRecordSeconds(0);
      timerRef.current = window.setInterval(() => {
        setRecordSeconds((s) => s + 1);
      }, 1000);
      flashNote('Recording 60fps');
    } catch {
      stopOwnTracks();
      stopTracks();
      onRecordingChange(false);
      flashNote('Recording unavailable');
    }
  };

  const formattedTime = `${String(Math.floor(recordSeconds / 60)).padStart(2, '0')}:${String(
    recordSeconds % 60,
  ).padStart(2, '0')}`;

  return (
    <section
      aria-label="Creator Studio controls"
      className="lab-panel rounded-2xl p-3 sm:px-4 sm:py-3 mt-3"
    >
      <div className="flex flex-wrap items-center justify-between gap-2.5">
        {/* Left: Creator Studio Mode Toggle + Aspect Ratio Pills */}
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
            <Clapperboard className="w-3.5 h-3.5 text-cyan-300 shrink-0" />
            <span>Creator Studio</span>
            <SlidersHorizontal className="w-3 h-3 opacity-75 shrink-0" />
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

        {/* Right: Capture Actions */}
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
            <span>Thumbnail PNG</span>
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
                <span>Record 60fps</span>
              </>
            )}
          </button>
        </div>
      </div>

      {/* Expandable Overlay Settings Row */}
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
              placeholder="@xayn0"
              className="w-28 rounded-lg bg-slate-950/90 border border-slate-700/80 px-2.5 py-1 text-xs font-mono text-slate-100 focus:outline-none focus:border-cyan-400/70"
            />
          </label>
        </div>
      )}
    </section>
  );
}
