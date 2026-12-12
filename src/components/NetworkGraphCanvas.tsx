import { useEffect, useRef } from 'react';
import type { NetworkSnapshot } from '../types/lab';
import type { InspectedNeuron } from './DecisionCanvas';

export interface NetworkGraphCanvasProps {
  snapshot: NetworkSnapshot;
  isTraining: boolean;
  inspectedNeuron: InspectedNeuron | null;
  onInspectNeuron: (neuron: InspectedNeuron | null) => void;
}

interface NodePos {
  layerIdx: number;
  neuronIdx: number;
  x: number;
  y: number;
  r: number;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

export function NetworkGraphCanvas({
  snapshot,
  isTraining,
  inspectedNeuron,
  onInspectNeuron,
}: NetworkGraphCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const nodesRef = useRef<NodePos[]>([]);
  const pinnedRef = useRef<InspectedNeuron | null>(null);

  const stateRef = useRef({ snapshot, isTraining, inspectedNeuron });
  stateRef.current = { snapshot, isTraining, inspectedNeuron };

  // Parent clears the inspected neuron on architecture change / reset; drop any stale pin with it.
  useEffect(() => {
    if (!inspectedNeuron) pinnedRef.current = null;
  }, [inspectedNeuron]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    let rafId: number | null = null;
    let width = Math.max(240, container.clientWidth || 320);
    let height = Math.max(180, container.clientHeight || 220);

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

      ctx.fillStyle = '#070b18';
      ctx.fillRect(0, 0, width, height);

      const { snapshot: snap, isTraining: active, inspectedNeuron: inspected } = stateRef.current;
      const sizes = snap.layerSizes;
      const numLayers = sizes.length;
      const padX = 28;
      const padTop = 24;
      const padBottom = 20;
      const usableW = Math.max(80, width - padX * 2);
      const usableH = Math.max(80, height - padTop - padBottom);

      const layerNodes: NodePos[][] = [];
      const flatNodes: NodePos[] = [];

      for (let l = 0; l < numLayers; l++) {
        const count = sizes[l];
        const x = numLayers > 1 ? padX + (usableW * l) / (numLayers - 1) : width / 2;
        const maxR = l === 0 || l === numLayers - 1 ? 10 : Math.min(9.5, usableH / (count * 2.5));
        const r = clamp(maxR, 5.5, 10.5);
        const stepY = count > 1 ? usableH / (count - 1) : 0;
        const col: NodePos[] = [];

        for (let n = 0; n < count; n++) {
          const y = count > 1 ? padTop + stepY * n : padTop + usableH / 2;
          const pos: NodePos = { layerIdx: l, neuronIdx: n, x, y, r };
          col.push(pos);
          flatNodes.push(pos);
        }
        layerNodes.push(col);
      }
      nodesRef.current = flatNodes;

      // Draw weighted synapses
      const pulsePhase = (timeMs * 0.0014) % 1;
      const backPhase = (1 - ((timeMs * 0.0011) % 1)) % 1;

      for (let l = 0; l < numLayers - 1; l++) {
        const fromLayer = layerNodes[l];
        const toLayer = layerNodes[l + 1];
        const W = snap.weights[l];
        const gW = snap.weightGrads[l];
        if (!W) continue;

        for (let j = 0; j < toLayer.length; j++) {
          const dst = toLayer[j];
          for (let i = 0; i < fromLayer.length; i++) {
            const src = fromLayer[i];
            const w = W[j]?.[i] ?? 0;
            const g = Math.abs(gW?.[j]?.[i] ?? 0);
            const mag = clamp(Math.abs(w) / 2.6, 0, 1);
            const isHighlighted =
              inspected !== null &&
              ((inspected.layerIdx === l + 1 && inspected.neuronIdx === j) ||
                (inspected.layerIdx === l && inspected.neuronIdx === i));

            const alpha = isHighlighted ? clamp(0.45 + mag * 0.55, 0.45, 1) : clamp(0.1 + mag * 0.52, 0.08, 0.72);
            const lineWidth = isHighlighted ? 1.2 + mag * 2.4 : 0.65 + mag * 1.9;
            ctx.strokeStyle =
              w >= 0
                ? `rgba(34, 211, 238, ${alpha.toFixed(3)})`
                : `rgba(244, 63, 94, ${alpha.toFixed(3)})`;
            ctx.lineWidth = lineWidth;

            ctx.beginPath();
            ctx.moveTo(src.x, src.y);
            ctx.lineTo(dst.x, dst.y);
            ctx.stroke();

            // Subtle forward & backward pulse beads while training
            if (active && (mag > 0.35 || g > 0.02)) {
              const offset = ((l * 0.27 + i * 0.13 + j * 0.19) % 1);
              const tf = (pulsePhase + offset) % 1;
              const fx = src.x + (dst.x - src.x) * tf;
              const fy = src.y + (dst.y - src.y) * tf;
              ctx.beginPath();
              ctx.arc(fx, fy, 1.7, 0, Math.PI * 2);
              ctx.fillStyle = 'rgba(103, 232, 249, 0.85)';
              ctx.fill();

              if (g > 0.015) {
                const tb = (backPhase + offset) % 1;
                const bx = src.x + (dst.x - src.x) * tb;
                const by = src.y + (dst.y - src.y) * tb;
                ctx.beginPath();
                ctx.arc(bx, by, 1.5, 0, Math.PI * 2);
                ctx.fillStyle = 'rgba(251, 191, 36, 0.8)';
                ctx.fill();
              }
            }
          }
        }
      }

      // Draw layer headers
      ctx.font = '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      for (let l = 0; l < numLayers; l++) {
        const label = l === 0 ? 'IN (2)' : l === numLayers - 1 ? 'OUT (1)' : `L${l} (${sizes[l]})`;
        ctx.fillStyle = '#64748b';
        ctx.fillText(label, layerNodes[l][0].x, 6);
      }

      // Draw neurons
      for (const node of flatNodes) {
        const act = snap.activations[node.layerIdx]?.[node.neuronIdx] ?? 0;
        const isHidden = node.layerIdx >= 1 && node.layerIdx < numLayers - 1;
        const isSelected =
          inspected !== null &&
          inspected.layerIdx === node.layerIdx &&
          inspected.neuronIdx === node.neuronIdx;

        if (isSelected) {
          ctx.beginPath();
          ctx.arc(node.x, node.y, node.r + 4.5, 0, Math.PI * 2);
          ctx.fillStyle = 'rgba(251, 191, 36, 0.25)';
          ctx.fill();
        }

        const clampedAct = clamp(act, -1, 1);
        const fill =
          node.layerIdx === 0
            ? '#1e293b'
            : clampedAct >= 0
              ? `rgba(34, 211, 238, ${(0.22 + Math.abs(clampedAct) * 0.72).toFixed(2)})`
              : `rgba(244, 63, 94, ${(0.22 + Math.abs(clampedAct) * 0.72).toFixed(2)})`;

        ctx.beginPath();
        ctx.arc(node.x, node.y, node.r, 0, Math.PI * 2);
        ctx.fillStyle = fill;
        ctx.fill();

        ctx.lineWidth = isSelected ? 2.2 : isHidden ? 1.3 : 1.5;
        ctx.strokeStyle = isSelected
          ? '#fbbf24'
          : node.layerIdx === 0
            ? '#94a3b8'
            : node.layerIdx === numLayers - 1
              ? '#38bdf8'
              : 'rgba(226, 232, 240, 0.5)';
        ctx.stroke();

        // Input / Output labels
        if (node.layerIdx === 0 || node.layerIdx === numLayers - 1) {
          ctx.fillStyle = '#e2e8f0';
          ctx.font = '700 8.5px ui-monospace, SFMono-Regular, Menlo, monospace';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          const text = node.layerIdx === 0 ? (node.neuronIdx === 0 ? 'x₁' : 'x₂') : 'p';
          ctx.fillText(text, node.x, node.y + 0.5);
        }
      }

      ctx.restore();

      if (stateRef.current.isTraining) {
        rafId = window.requestAnimationFrame(draw);
      }
    };

    const schedule = () => {
      if (rafId === null) {
        rafId = window.requestAnimationFrame(draw);
      }
    };

    const syncSize = () => {
      const rect = container.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        width = rect.width;
        height = rect.height;
      }
      schedule();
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
  }, [snapshot, isTraining, inspectedNeuron]);

  const hitTestHiddenNeuron = (clientX: number, clientY: number): InspectedNeuron | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const bounds = canvas.getBoundingClientRect();
    const x = clientX - bounds.left;
    const y = clientY - bounds.top;
    const maxLayer = stateRef.current.snapshot.layerSizes.length - 1;
    let best: InspectedNeuron | null = null;
    let bestDist = 18;
    for (const node of nodesRef.current) {
      if (node.layerIdx < 1 || node.layerIdx >= maxLayer) continue;
      const d = Math.hypot(x - node.x, y - node.y);
      if (d < bestDist) {
        bestDist = d;
        best = { layerIdx: node.layerIdx, neuronIdx: node.neuronIdx };
      }
    }
    return best;
  };

  return (
    <div
      ref={containerRef}
      className="relative w-full h-[215px] rounded-xl overflow-hidden border border-slate-800/80 bg-[#070b18]"
    >
      <canvas
        ref={canvasRef}
        data-testid="network-canvas"
        aria-label="Interactive neural network graph canvas. Hover or tap hidden neurons to inspect feature slices."
        className="block w-full h-full cursor-pointer touch-none"
        onPointerMove={(e) => {
          if (pinnedRef.current) return;
          const hit = hitTestHiddenNeuron(e.clientX, e.clientY);
          const cur = stateRef.current.inspectedNeuron;
          if (hit?.layerIdx !== cur?.layerIdx || hit?.neuronIdx !== cur?.neuronIdx) {
            onInspectNeuron(hit);
          }
        }}
        onPointerDown={(e) => {
          const hit = hitTestHiddenNeuron(e.clientX, e.clientY);
          if (!hit) {
            pinnedRef.current = null;
            onInspectNeuron(null);
            return;
          }
          const pinned = pinnedRef.current;
          if (pinned && pinned.layerIdx === hit.layerIdx && pinned.neuronIdx === hit.neuronIdx) {
            pinnedRef.current = null;
            onInspectNeuron(null);
          } else {
            pinnedRef.current = hit;
            onInspectNeuron(hit);
          }
        }}
        onPointerLeave={() => {
          if (!pinnedRef.current) {
            onInspectNeuron(null);
          }
        }}
      />
    </div>
  );
}
