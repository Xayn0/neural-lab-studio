import { useEffect, useRef } from 'react';
import type { AttentionConfig, AttentionResult, CreatorStudioConfig } from '../types/lab';
import { drawCreatorCanvasChrome, getCreatorFrameClasses } from './capture/canvasChrome';

export interface AttentionCanvasProps {
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  result: AttentionResult;
  config: AttentionConfig;
  activeTokenIndex: number;
  creatorConfig: CreatorStudioConfig;
  onSelectToken: (index: number) => void;
}

const SOURCE_LABEL: Record<AttentionResult['weightSource'], string> = {
  handcrafted: 'hand-crafted weights',
  random: 'random weights',
  trained: 'trained on toy task',
};

interface TokenPillBox {
  index: number;
  x: number;
  y: number;
  w: number;
  h: number;
  cx: number;
  cy: number;
}

interface MatrixBounds {
  x: number;
  y: number;
  size: number;
  n: number;
}

function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  if (clean.length !== 6) return [34, 211, 238];
  return [
    parseInt(clean.slice(0, 2), 16),
    parseInt(clean.slice(2, 4), 16),
    parseInt(clean.slice(4, 6), 16),
  ];
}

function truncateToken(token: string, maxChars: number): string {
  if (token.length <= maxChars) return token;
  if (maxChars <= 1) return token.slice(0, 1);
  return `${token.slice(0, maxChars - 1)}…`;
}

export function AttentionCanvas({
  canvasRef,
  result,
  config,
  activeTokenIndex,
  creatorConfig,
  onSelectToken,
}: AttentionCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const pillBoxesRef = useRef<TokenPillBox[]>([]);
  const matrixBoundsRef = useRef<MatrixBounds>({ x: 0, y: 0, size: 0, n: 0 });

  const stateRef = useRef({ result, config, activeTokenIndex, creatorConfig });
  stateRef.current = { result, config, activeTokenIndex, creatorConfig };

  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    let rafId: number | null = null;
    let width = Math.max(240, container.clientWidth || 560);
    let height = Math.max(260, container.clientHeight || 440);

    const draw = (timeMs: number) => {
      rafId = null;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const targetW = Math.max(1, Math.round(width * dpr));
      const targetH = Math.max(1, Math.round(height * dpr));
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      ctx.save();
      ctx.scale(dpr, dpr);

      // Deep lab canvas background
      ctx.fillStyle = '#060913';
      ctx.fillRect(0, 0, width, height);

      const { result: res, config: cfg, activeTokenIndex: qIdx, creatorConfig: cCfg } =
        stateRef.current;
      const tokens = res.tokens;
      const n = tokens.length;

      const activeHeadMeta =
        cfg.selectedHead === 'all' ? null : res.heads[cfg.selectedHead]?.head ?? null;
      const accentHex = activeHeadMeta ? activeHeadMeta.color : '#22d3ee';
      const [ar, ag, ab] = hexToRgb(accentHex);
      const weights =
        cfg.selectedHead === 'all'
          ? res.averageWeights
          : res.heads[cfg.selectedHead]?.weights ?? res.averageWeights;

      // Subtle atmospheric glow matching active head color
      const rad = ctx.createRadialGradient(
        width * 0.5,
        height * 0.34,
        14,
        width * 0.5,
        height * 0.45,
        Math.max(width, height) * 0.65,
      );
      rad.addColorStop(0, `rgba(${ar}, ${ag}, ${ab}, 0.12)`);
      rad.addColorStop(1, 'rgba(6, 9, 19, 0.98)');
      ctx.fillStyle = rad;
      ctx.fillRect(0, 0, width, height);

      const compact = width < 400;
      const topReserve = cCfg.showHud ? (compact ? 54 : 60) : 18;
      const bottomReserve = cCfg.showFormula || cCfg.watermark ? 40 : 16;
      const sidePad = compact ? 10 : 18;
      const contentH = Math.max(180, height - topReserve - bottomReserve);

      const mode = cfg.viewMode ?? 'split';
      const pillY = topReserve + 8;
      const pillH = compact ? 22 : 25;
      // Split: upper 38% for Token Pills + Bezier Attention Arcs, lower 62% for the N x N heatmap.
      // Arc Graph claims the whole stage; Matrix keeps only the pill strip above the heatmap.
      const arcSectionH =
        mode === 'arcs'
          ? Math.max(120, contentH - 4)
          : mode === 'matrix'
            ? pillH + 14
            : Math.max(82, Math.min(165, contentH * 0.37));
      const pillAreaW = Math.max(120, width - sidePad * 2);
      const slotW = pillAreaW / Math.max(1, n);
      const pillGap = n > 14 ? 2 : 4;
      const pillW = Math.max(4, slotW - pillGap);

      const boxes: TokenPillBox[] = [];
      for (let i = 0; i < n; i++) {
        const x = sidePad + i * slotW + pillGap * 0.5;
        boxes.push({
          index: i,
          x,
          y: pillY,
          w: pillW,
          h: pillH,
          cx: x + pillW * 0.5,
          cy: pillY + pillH,
        });
      }
      pillBoxesRef.current = boxes;

      const safeQ = Math.max(0, Math.min(n - 1, qIdx));
      const rowWeights = weights[safeQ] ?? [];
      const srcBox = boxes[safeQ];

      // Arc Graph view: faint full attention graph of every other query behind the focused token's arcs
      if (mode === 'arcs') {
        const bgDrop = Math.max(36, arcSectionH - pillH - 18);
        ctx.save();
        ctx.lineWidth = 0.8;
        for (let i = 0; i < n; i++) {
          if (i === safeQ) continue;
          const from = boxes[i];
          for (let j = 0; j < n; j++) {
            if (j === i || (cfg.causalMask && j > i)) continue;
            const w = weights[i]?.[j] ?? 0;
            if (w < 0.12) continue;
            const to = boxes[j];
            const dist = Math.abs(j - i) / Math.max(1, n - 1);
            const ctrlY = from.cy + (14 + Math.pow(dist, 0.72) * (bgDrop - 14)) * 1.35;
            ctx.beginPath();
            ctx.moveTo(from.cx, from.cy);
            ctx.quadraticCurveTo((from.cx + to.cx) * 0.5, ctrlY, to.cx, to.cy);
            ctx.strokeStyle = `rgba(${ar}, ${ag}, ${ab}, ${(0.08 + w * 0.32).toFixed(3)})`;
            ctx.stroke();
          }
        }
        ctx.restore();
      }

      // Draw luminous Bezier Attention Arcs curving below the token pill strip
      if (srcBox && mode !== 'matrix') {
        const maxArcDrop = Math.max(36, arcSectionH - pillH - 18);
        const pulseT = (timeMs * 0.00085) % 1;

        for (let j = 0; j < n; j++) {
          const w = rowWeights[j] ?? 0;
          if (w < 0.015) continue;
          if (cfg.causalMask && j > safeQ) continue;

          const dstBox = boxes[j];
          if (!dstBox) continue;

          ctx.save();
          if (j === safeQ) {
            // Self-attention luminous loop beneath the selected token
            const loopR = Math.min(18, Math.max(8, pillW * 0.36));
            ctx.beginPath();
            ctx.arc(srcBox.cx, srcBox.cy + loopR * 0.65, loopR, -0.15 * Math.PI, 1.15 * Math.PI);
            ctx.strokeStyle = `rgba(${ar}, ${ag}, ${ab}, ${Math.min(0.95, 0.25 + w * 0.9).toFixed(3)})`;
            ctx.lineWidth = 1.2 + w * 4.5;
            ctx.stroke();
          } else {
            const distNorm = Math.abs(j - safeQ) / Math.max(1, n - 1);
            const drop = 18 + Math.pow(distNorm, 0.72) * (maxArcDrop - 18);
            const midX = (srcBox.cx + dstBox.cx) * 0.5;
            const ctrlY = srcBox.cy + drop * 1.35;

            // Soft outer glow
            ctx.beginPath();
            ctx.moveTo(srcBox.cx, srcBox.cy);
            ctx.quadraticCurveTo(midX, ctrlY, dstBox.cx, dstBox.cy);
            ctx.strokeStyle = `rgba(${ar}, ${ag}, ${ab}, ${(w * 0.35).toFixed(3)})`;
            ctx.lineWidth = 3 + w * 10;
            ctx.lineCap = 'round';
            ctx.stroke();

            // Crisp luminous core
            ctx.beginPath();
            ctx.moveTo(srcBox.cx, srcBox.cy);
            ctx.quadraticCurveTo(midX, ctrlY, dstBox.cx, dstBox.cy);
            ctx.strokeStyle = `rgba(${ar}, ${ag}, ${ab}, ${Math.min(1, 0.2 + w * 1.15).toFixed(3)})`;
            ctx.lineWidth = 1 + w * 4.5;
            ctx.stroke();

            // Traveling energy bead on prominent arcs
            if (w >= 0.08) {
              const t = (pulseT + (j * 0.17) % 1) % 1;
              const inv = 1 - t;
              const bx = inv * inv * srcBox.cx + 2 * inv * t * midX + t * t * dstBox.cx;
              const by = inv * inv * srcBox.cy + 2 * inv * t * ctrlY + t * t * dstBox.cy;
              ctx.beginPath();
              ctx.arc(bx, by, 1.8 + w * 2.5, 0, Math.PI * 2);
              ctx.fillStyle = '#ffffff';
              ctx.fill();
            }
          }
          ctx.restore();
        }
      }

      // Draw Token Pills
      const fontSize = n > 16 ? 8 : n > 11 ? 9 : compact ? 9.5 : 10.5;
      const maxChars = Math.max(2, Math.floor((pillW - 6) / (fontSize * 0.6)));
      // Narrow pills (e.g. 24 tokens on a 9:16 reel) show a 1-char initial, or a marker dot when even that won't fit.
      const compactPill = pillW < 18;
      ctx.font = `600 ${fontSize}px ui-monospace, SFMono-Regular, Menlo, monospace`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';

      for (const box of boxes) {
        const isQuery = box.index === safeQ;
        const w = rowWeights[box.index] ?? 0;
        const masked = cfg.causalMask && box.index > safeQ;

        ctx.save();
        ctx.beginPath();
        ctx.roundRect(box.x, box.y, box.w, box.h, Math.min(7, box.w / 2));

        if (isQuery) {
          ctx.fillStyle = `rgba(${ar}, ${ag}, ${ab}, 0.28)`;
          ctx.fill();
          ctx.strokeStyle = accentHex;
          ctx.lineWidth = 1.6;
          ctx.stroke();
        } else if (masked) {
          ctx.fillStyle = 'rgba(15, 23, 42, 0.45)';
          ctx.fill();
          ctx.strokeStyle = 'rgba(71, 85, 105, 0.35)';
          ctx.lineWidth = 1;
          ctx.stroke();
        } else {
          ctx.fillStyle = `rgba(${ar}, ${ag}, ${ab}, ${(0.05 + w * 0.42).toFixed(3)})`;
          ctx.fill();
          ctx.strokeStyle = `rgba(${ar}, ${ag}, ${ab}, ${(0.18 + w * 0.72).toFixed(3)})`;
          ctx.lineWidth = 1;
          ctx.stroke();
        }

        ctx.fillStyle = isQuery ? '#ffffff' : masked ? '#475569' : '#e2e8f0';
        if (compactPill && pillW < 8) {
          ctx.beginPath();
          ctx.arc(box.cx, box.y + box.h * 0.5, 1.6, 0, Math.PI * 2);
          ctx.fill();
        } else {
          ctx.fillText(
            truncateToken(tokens[box.index], compactPill ? 1 : maxChars),
            box.cx,
            box.y + box.h * 0.5 + 0.5,
          );
        }
        ctx.restore();
      }

      // Draw Lower N x N Scaled Dot-Product Heatmap Matrix (hidden in the Arc Graph view)
      if (mode === 'arcs') {
        matrixBoundsRef.current = { x: 0, y: 0, size: 0, n };
      } else {
      const matrixTop = topReserve + arcSectionH + 10;
      const axisLeftPad = compact ? 42 : 66;
      const axisTopPad = compact ? 18 : 22;
      const availMatW = Math.max(90, width - sidePad * 2 - axisLeftPad - 8);
      const availMatH = Math.max(90, height - bottomReserve - matrixTop - axisTopPad - 6);
      const matSize = Math.min(availMatW, availMatH);
      const matX = Math.max(sidePad + axisLeftPad, (width - matSize) * 0.5 + axisLeftPad * 0.25);
      const matY = matrixTop + axisTopPad;
      const cell = matSize / Math.max(1, n);

      matrixBoundsRef.current = { x: matX, y: matY, size: matSize, n };

      // Matrix backdrop
      ctx.save();
      ctx.fillStyle = 'rgba(9, 14, 28, 0.92)';
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
      ctx.lineWidth = 1;
      ctx.fillRect(matX, matY, matSize, matSize);

      // Cells
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
          const cx = matX + j * cell;
          const cy = matY + i * cell;
          const masked = cfg.causalMask && j > i;

          if (masked) {
            ctx.fillStyle = 'rgba(15, 23, 42, 0.78)';
            ctx.fillRect(cx + 0.5, cy + 0.5, Math.max(1, cell - 1), Math.max(1, cell - 1));
            if (cell >= 10) {
              ctx.strokeStyle = 'rgba(100, 116, 139, 0.42)';
              ctx.lineWidth = 0.9;
              const m = Math.max(2.5, cell * 0.28);
              ctx.beginPath();
              ctx.moveTo(cx + m, cy + m);
              ctx.lineTo(cx + cell - m, cy + cell - m);
              ctx.moveTo(cx + cell - m, cy + m);
              ctx.lineTo(cx + m, cy + cell - m);
              ctx.stroke();
            }
          } else {
            const w = weights[i]?.[j] ?? 0;
            const intensity = Math.pow(Math.max(0, Math.min(1, w)), 0.72);
            const alpha = 0.06 + intensity * 0.9;
            ctx.fillStyle = `rgba(${ar}, ${ag}, ${ab}, ${alpha.toFixed(3)})`;
            ctx.fillRect(cx + 0.5, cy + 0.5, Math.max(1, cell - 1), Math.max(1, cell - 1));
          }
        }
      }

      // Highlight active query row in heatmap
      const activeRowY = matY + safeQ * cell;
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.6;
      ctx.strokeRect(matX - 0.5, activeRowY, matSize + 1, cell);

      // Outer border
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.26)';
      ctx.lineWidth = 1;
      ctx.strokeRect(matX, matY, matSize, matSize);

      // Row & column axis labels
      const axisFont = cell < 13 ? 7.5 : cell < 18 ? 8.5 : 9.5;
      const axisMaxChars = compact ? 5 : 8;
      ctx.font = `500 ${axisFont}px ui-monospace, SFMono-Regular, Menlo, monospace`;

      for (let i = 0; i < n; i++) {
        const label = truncateToken(tokens[i], axisMaxChars);
        const isActive = i === safeQ;

        // Left Query axis
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        ctx.fillStyle = isActive ? accentHex : '#94a3b8';
        ctx.fillText(label, matX - 6, matY + (i + 0.5) * cell);

        // Top Key axis (show every token if space allows, else alternate)
        if (cell >= 18 || i % 2 === 0 || isActive) {
          ctx.textAlign = 'center';
          ctx.textBaseline = 'bottom';
          ctx.fillStyle = isActive ? '#ffffff' : '#64748b';
          ctx.fillText(truncateToken(tokens[i], Math.max(3, Math.floor(cell / 5.5))), matX + (i + 0.5) * cell, matY - 4);
        }
      }

      ctx.restore();
      }

      const focusToken = tokens[safeQ] ?? '';
      const headLabel = activeHeadMeta
        ? `H${activeHeadMeta.index} · ${activeHeadMeta.name}`
        : `All ${res.heads.length} heads (mean)`;
      drawCreatorCanvasChrome(ctx, width, height, cCfg, {
        labTitle: `Self-Attention · ${SOURCE_LABEL[res.weightSource]}`,
        subtitle: `${headLabel} · Focus "${focusToken}" · ${cfg.causalMask ? 'Causal' : 'Bidirectional'} · ${
          mode === 'matrix' ? 'Matrix' : mode === 'arcs' ? 'Arc Graph' : 'Split'
        }`,
        formula: `softmax(QKᵀ / τ√dₖ)  τ=${cfg.temperature.toFixed(2)}`,
        accentColor: accentHex,
        metrics: [`N=${n}`, `dₖ=${res.dHead}`],
      });

      ctx.restore();

      rafId = window.requestAnimationFrame(draw);
    };

    const syncSize = () => {
      const rect = container.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        width = rect.width;
        height = rect.height;
      }
      if (rafId === null) {
        rafId = window.requestAnimationFrame(draw);
      }
    };

    syncSize();

    let observer: ResizeObserver | null = null;
    if (typeof ResizeObserver !== 'undefined') {
      observer = new ResizeObserver(syncSize);
      observer.observe(container);
    }

    return () => {
      if (observer) observer.disconnect();
      if (rafId !== null) window.cancelAnimationFrame(rafId);
    };
  }, [canvasRef, result, config, activeTokenIndex, creatorConfig]);

  const hitTestToken = (clientX: number, clientY: number): number | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const bounds = canvas.getBoundingClientRect();
    const x = clientX - bounds.left;
    const y = clientY - bounds.top;

    for (const box of pillBoxesRef.current) {
      if (x >= box.x - 2 && x <= box.x + box.w + 2 && y >= box.y - 4 && y <= box.y + box.h + 4) {
        return box.index;
      }
    }

    const mat = matrixBoundsRef.current;
    if (mat.size > 0 && mat.n > 0 && x >= mat.x && x <= mat.x + mat.size && y >= mat.y && y <= mat.y + mat.size) {
      const row = Math.floor(((y - mat.y) / mat.size) * mat.n);
      if (row >= 0 && row < mat.n) return row;
    }

    return null;
  };

  return (
    <div
      ref={containerRef}
      className={`relative rounded-2xl overflow-hidden border border-slate-800/90 bg-[#060913] shadow-[0_0_40px_rgba(2,6,23,0.9)] select-none ${getCreatorFrameClasses(
        creatorConfig.aspect,
      )}`}
    >
      <canvas
        ref={canvasRef}
        data-testid="lab-canvas"
        aria-label="Multi-head self-attention: token arcs and scaled dot-product attention heatmap"
        className="block w-full h-full cursor-pointer touch-pan-y"
        onPointerDown={(e) => {
          const hit = hitTestToken(e.clientX, e.clientY);
          if (hit !== null) onSelectToken(hit);
        }}
        onPointerMove={(e) => {
          if (e.pointerType !== 'mouse') return;
          const hit = hitTestToken(e.clientX, e.clientY);
          if (hit !== null && hit !== stateRef.current.activeTokenIndex) {
            onSelectToken(hit);
          }
        }}
      />
    </div>
  );
}
