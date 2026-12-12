import type { ReactNode } from 'react';

export interface LabSliderProps {
  label: ReactNode;
  value: number;
  display: string;
  testId: string;
  min: number;
  max: number;
  step: number;
  /** Tailwind text colour class for the value readout. */
  tone: string;
  onChange: (value: number) => void;
}

/** Labelled range input with a right-aligned monospace readout. */
export function LabSlider({ label, value, display, testId, min, max, step, tone, onChange }: LabSliderProps) {
  return (
    <label className="block space-y-1.5">
      <div className="flex items-center justify-between">
        <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">{label}</span>
        <span className={`font-mono tabular-nums ${tone}`}>{display}</span>
      </div>
      <input
        type="range"
        data-testid={testId}
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="w-full lab-range"
      />
    </label>
  );
}
