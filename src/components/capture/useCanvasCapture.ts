import { useCallback, useEffect, useRef, useState } from 'react';
import type { CreatorStudioConfig, LabId } from '../../types/lab';
import { sfx } from '../../audio/sfx';
import { NATIVE_EXPORT_UNAVAILABLE, isNativePlatform, shareBlobNative, triggerDownload } from './exportUtils';

export interface CanvasCaptureOptions {
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  activeLab: LabId;
  creatorConfig: CreatorStudioConfig;
  isRecording: boolean;
  onRecordingChange: (recording: boolean) => void;
}

/**
 * PNG snapshot and MediaRecorder video capture of the active lab canvas. Recording stops (and is
 * discarded) when the lab changes or the component unmounts.
 */
export function useCanvasCapture({
  canvasRef,
  activeLab,
  creatorConfig,
  isRecording,
  onRecordingChange,
}: CanvasCaptureOptions) {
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
      flashNote('Recording');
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

  return { statusNote, formattedTime, handleSnapshotPng, handleToggleRecord };
}
