"use client";
import NumberInput from "../common/NumberInput";

export default function MultiscaleCoarseScaleInput({value, initialScale, supported, onChange}: {
  value: number | null | undefined; initialScale: number | null; supported: boolean; onChange: (value: number | null) => void;
}) {
  return <div className="mt-3 border-t border-gray-700 pt-3 space-y-2">
    <label className="text-xs flex items-center gap-2">
      <input type="checkbox" checked={value != null} disabled={value == null && (!supported || initialScale == null)}
        onChange={event => onChange(event.target.checked ? initialScale : null)} />
      Multiscale CNN coarse scale override (experimental)
    </label>
    {value != null && <NumberInput label="Coarse branch scale" value={value} min={0.000001} max={1}
      parse="float" disabled={!supported} onCommit={next => {
        if (Number.isFinite(next) && next >= 0.000001 && next <= 1) onChange(next);
      }} />}
    <p className="text-xs text-gray-400">Anima/MOSS pooled multiscale CNN Full training only.
      Changes the coarse contribution before the fine CNN normalization and is saved in checkpoint topology
      for generation. Unchecked inherits the checkpoint scale. Ordinary local/refiner CNNs are unsupported.</p>
    {!supported && <p className="text-xs text-amber-300">Disable the override or restore a supported configuration.</p>}
  </div>;
}
