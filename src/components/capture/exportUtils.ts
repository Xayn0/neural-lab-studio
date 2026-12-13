/** Download / native-share helpers for PNG and video exports (browser and Capacitor WebView). */

export function triggerDownload(href: string, filename: string, shouldRevoke: boolean): void {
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

export const NATIVE_EXPORT_UNAVAILABLE =
  'Export saved to browser downloads is unavailable in APK; open in mobile browser to save PNG/Video.';

/** True inside the Capacitor Android/iOS WebView, where blob `<a download>` links are silently dropped. */
export function isNativePlatform(): boolean {
  if (typeof window === 'undefined') return false;
  return Boolean(
    (window as unknown as { Capacitor?: { isNativePlatform?: () => boolean } }).Capacitor?.isNativePlatform?.(),
  );
}

export type NativeShareResult = 'shared' | 'cancelled' | 'unavailable';

/** Hands a captured blob to the native share sheet; never claims success unless the sheet accepted it. */
export async function shareBlobNative(blob: Blob, filename: string, mime: string): Promise<NativeShareResult> {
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
