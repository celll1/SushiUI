"use client";

import NumberInput from "../common/NumberInput";

export default function MultiscaleEpsilonInput({ value, inheritedEpsilon, supported = true, onChange }: {
  value: number | null | undefined;
  inheritedEpsilon: number;
  supported?: boolean;
  onChange: (value: number | null) => void;
}) {
  return <div className="mt-3 border-t border-gray-700 pt-3 space-y-2">
    <label className="flex items-center gap-2 text-xs text-gray-300">
      <input type="checkbox" checked={value != null} disabled={!Number.isFinite(inheritedEpsilon) || inheritedEpsilon <= 0 || (!supported && value == null)}
        onChange={event => onChange(event.target.checked ? inheritedEpsilon : null)} />
      Multiscale CNN epsilon override (experimental)
    </label>
    {value != null && <NumberInput label="CNN epsilon" value={value}
      defaultValue={inheritedEpsilon} parse="float" min={Number.MIN_VALUE} disabled={!supported}
      onCommit={next => { if (Number.isFinite(next) && next > 0) onChange(next); }} />}
    {!supported && <p className="text-xs text-amber-300">This combination is unsupported. Disable the override or restore a supported configuration.</p>}
    <p className="text-xs text-gray-400">
      FP32 Anima/MOSS Full training only, with Block Swap and optimizer groups disabled.
      Changes CNN learning behavior; other model parameters keep the global epsilon.
      Unchecked uses the global epsilon. A smaller value is not evidence of better image quality.
    </p>
  </div>;
}
