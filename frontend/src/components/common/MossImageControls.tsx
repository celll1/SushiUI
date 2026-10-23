"use client";

import { useStartup } from "@/contexts/StartupContext";
import { useEffect, useState, type Dispatch, type SetStateAction } from "react";
import type { MossImageOptions } from "@/utils/api";
import { readMossImageOptions, resolveMossImageOptions } from "@/utils/mossImageOptions";

type SwapState = { blocks_to_swap?: number; enable_block_swap?: boolean; block_swap_h2d_only?: boolean };

export function useMossImageBlockSwap<T extends SwapState>(
  info: { type?: string; main_blocks?: number } | null | undefined,
  state: T, setState: Dispatch<SetStateAction<T>>,
): number | undefined {
  const depth = info?.main_blocks;
  const maximum = info?.type === "moss_image" && typeof depth === "number" && Number.isInteger(depth) && depth > 0 ? depth - 1 : undefined;
  useEffect(() => {
    if (maximum === undefined) return;
    setState(previous => {
      const count = maximum === 0 ? 0 : typeof previous.blocks_to_swap === "number" && Number.isFinite(previous.blocks_to_swap)
        ? Math.max(0, Math.min(Math.trunc(previous.blocks_to_swap), maximum)) : previous.blocks_to_swap;
      const enabled = maximum === 0 ? false : previous.enable_block_swap;
      if (Object.is(count, previous.blocks_to_swap) && enabled === previous.enable_block_swap && previous.block_swap_h2d_only !== true) return previous;
      return { ...previous, blocks_to_swap: count, enable_block_swap: enabled, block_swap_h2d_only: false };
    });
  }, [maximum, state.blocks_to_swap, state.enable_block_swap, state.block_swap_h2d_only, setState]);
  return maximum;
}

export default function MossImageControls({ value, onChange, mode }: { value?: Partial<MossImageOptions>; onChange: (value: MossImageOptions) => void; mode: "txt2img" | "img2img" | "inpaint" | "outpaint" }) {
  const { modelInfo, generationDefaults } = useStartup();
  const [error, setError] = useState("");
  if (modelInfo?.type !== "moss_image") return null;
  const defaults = generationDefaults?.[mode].moss_image_options;
  if (!defaults) return <p className="text-sm text-gray-400">Loading MOSS options…</p>;
  const resolved = resolveMossImageOptions(defaults, value, modelInfo.main_blocks);
  const invalid = value !== undefined && readMossImageOptions(value) === undefined;
  const numeric = (key: "max_sequence_length" | "shift" | "slg_scale" | "slg_start" | "slg_stop", raw: string) => {
    const next = Number(raw);
    if (!raw.trim() || !Number.isFinite(next) || (key === "max_sequence_length" && (!Number.isInteger(next) || next < 1 || next > 4096)) ||
      (key === "shift" && next <= 0) || (key === "slg_scale" && next < 0) ||
      ((key === "slg_start" || key === "slg_stop") && (next < 0 || next > 1))) {
      setError(`Invalid ${key}. The last valid value is retained.`); return;
    }
    const candidate = { ...resolved, [key]: next };
    if (candidate.slg_start > candidate.slg_stop) { setError("Skip guidance start must not exceed stop."); return; }
    setError(""); onChange(candidate);
  };
  const layers = (key: "uncond_skip_layers" | "slg_layers", raw: string) => {
    const entries = raw.trim() ? raw.split(",").map(part => part.trim()) : [];
    if (entries.some(part => !/^\d+$/.test(part))) { setError("Use comma-separated nonnegative block indices."); return; }
    const parsed = entries.map(Number);
    if (parsed.some(index => !Number.isSafeInteger(index))) { setError("Block indices must be safe nonnegative integers."); return; }
    if (modelInfo.main_blocks && parsed.some(index => index >= modelInfo.main_blocks!)) { setError("Block index exceeds the loaded model depth."); return; }
    if (new Set(parsed).size !== parsed.length) { setError("Block indices must be unique."); return; }
    setError(""); onChange({ ...resolved, [key]: parsed });
  };
  return <fieldset className="rounded border border-sky-800 p-3 text-sm">
    <legend className="px-1 text-sky-300">MOSS-Image sampling</legend>
    <div className="grid grid-cols-2 gap-3">
      {(["max_sequence_length", "shift", "slg_scale", "slg_start", "slg_stop"] as const).map(key => <label key={key}>
        {key.replaceAll("_", " ")}
        <input key={`${key}:${resolved[key]}`} type="number" defaultValue={resolved[key]} step={key === "max_sequence_length" ? 1 : "any"}
          className="mt-1 w-full rounded bg-gray-800 px-2 py-1" onBlur={event => numeric(key, event.target.value)} />
      </label>)}
      {(["uncond_skip_layers", "slg_layers"] as const).map(key => <label key={key}>
        {key.replaceAll("_", " ")}
        <input key={`${key}:${resolved[key].join(",")}`} defaultValue={resolved[key].join(",")}
          className="mt-1 w-full rounded bg-gray-800 px-2 py-1" onBlur={event => layers(key, event.target.value)} />
      </label>)}
    </div>
    <label className="mt-2 flex items-center gap-2 text-sm">
      <input type="checkbox" checked={Boolean(resolved.fuse_qkv)} onChange={event => onChange({ ...resolved, fuse_qkv: event.target.checked })} />
      Experimental projection fusion (additional VRAM)
    </label>
    <p className="mt-1 text-xs text-gray-400">Combines compatible frozen ConvRot projections. No total speedup was observed in the tested 50-step GPU case; use for profiling. Adapters, Control, block swap or compile keep the original path. Actual use is recorded in the result.</p>
    <p className="mt-2 text-xs text-gray-400">Zero-based DiT block indices. Empty lists disable skipping. Layout JSON can be entered directly as the prompt.</p>
    <p className="mt-2 text-xs text-gray-400">NAG sigma cutoff uses noise/signal scale: 3 stops below native flow sigma 0.75; 0 keeps NAG active throughout.</p>
    {invalid && <p role="alert" className="mt-2 text-amber-300">Stored MOSS options are invalid. Reset to model defaults before generating.</p>}
    {error && <p role="alert" className="mt-2 text-amber-300">{error}</p>}
    <button type="button" className="mt-2 text-sky-300" onClick={() => { setError(""); onChange(resolveMossImageOptions(defaults, undefined, modelInfo.main_blocks)); }}>Reset to model defaults</button>
  </fieldset>;
}
