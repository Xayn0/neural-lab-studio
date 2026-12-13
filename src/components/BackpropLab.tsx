import type { CreatorStudioConfig } from '../types/lab';
import { DecisionCanvas } from './DecisionCanvas';
import { NetworkGraphCanvas } from './NetworkGraphCanvas';
import { BackpropHyperparams } from './backprop/BackpropHyperparams';
import { BackpropToolbar } from './backprop/BackpropToolbar';
import { GradientFlowPanel } from './backprop/GradientFlowPanel';
import { TrainingMetricsPanel } from './backprop/TrainingMetricsPanel';
import { GRID_RES, useBackpropTraining } from './backprop/useBackpropTraining';

export interface BackpropLabProps {
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  creatorConfig: CreatorStudioConfig;
}

export function BackpropLab({ canvasRef, creatorConfig }: BackpropLabProps) {
  const bp = useBackpropTraining();
  const { inspectedNeuron } = bp;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_350px] gap-4 items-start">
      {/* Left: decision-boundary stage */}
      <div className="min-w-0 space-y-3">
        <BackpropToolbar bp={bp} />

        <DecisionCanvas
          canvasRef={canvasRef}
          grid={bp.grid}
          gridResolution={GRID_RES}
          neuronGrid={bp.neuronGrid}
          inspectedNeuron={inspectedNeuron}
          dataPoints={bp.dataPoints}
          epoch={bp.displayEpoch}
          loss={bp.displayLoss}
          accuracy={bp.displayAccuracy}
          mlpConfig={bp.config}
          creatorConfig={creatorConfig}
          paintLabel={bp.paintLabel}
          onPaintPoint={bp.handlePaintPoint}
        />

        <p className="text-[11px] text-slate-400 px-1">
          Click or drag on the boundary plane to paint live training samples (right-click paints Rose). Hover or tap
          any hidden neuron to inspect its feature slice.
        </p>
      </div>

      {/* Right: telemetry, network graph and hyper-parameters */}
      <aside className="min-w-0 space-y-3">
        <TrainingMetricsPanel
          epoch={bp.displayEpoch}
          loss={bp.displayLoss}
          accuracy={bp.displayAccuracy}
          history={bp.history}
        />

        <div className="lab-panel rounded-2xl p-3.5 space-y-2">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
              Live Weight &amp; Gradient Graph
            </h2>
            {inspectedNeuron ? (
              <span className="text-[10px] font-mono text-amber-200 bg-amber-500/15 border border-amber-400/40 rounded-md px-1.5 py-0.5">
                L{inspectedNeuron.layerIdx}·N{inspectedNeuron.neuronIdx}
              </span>
            ) : (
              <span className="text-[10px] text-slate-500">Hover neuron</span>
            )}
          </div>
          <NetworkGraphCanvas
            snapshot={bp.snapshot}
            isTraining={bp.isPlaying || bp.isTimelapsing}
            inspectedNeuron={inspectedNeuron}
            onInspectNeuron={bp.setInspectedNeuron}
          />
        </div>

        <GradientFlowPanel snapshot={bp.snapshot} />
        <BackpropHyperparams bp={bp} />
      </aside>
    </div>
  );
}
