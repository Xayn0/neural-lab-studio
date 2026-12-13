import type { CreatorAspect, CreatorStudioConfig } from '../../types/lab';

/** Tailwind classes that frame a lab canvas in the selected export aspect ratio. */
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
 * Draws the title/metrics HUD, formula, optional inspection badge and optional watermark into a lab
 * canvas, so they also appear in PNG snapshots and recorded video.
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

  // Corner brackets outside the default framing, to show the export crop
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
