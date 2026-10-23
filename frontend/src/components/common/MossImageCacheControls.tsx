"use client";

import { useId } from "react";
import NumberInput from "./NumberInput";
import type { GenerationParams } from "@/utils/api";

export type MossCacheOptions = Pick<GenerationParams,
  "spectrum_enable" | "spectrum_w" | "spectrum_w_decay" | "spectrum_delta_cap" |
  "spectrum_m" | "spectrum_lam" | "spectrum_warmup_steps" | "spectrum_window_size" |
  "spectrum_flex_window" | "spectrum_tail" | "spectrum_feature_mode" |
  "spectrum_cache_branch" | "spectrum_max_cache" | "fbcache_enable" |
  "fbcache_threshold" | "fbcache_warmup_steps" | "fbcache_cache_branch">;
type NumericKey = Exclude<keyof MossCacheOptions, "spectrum_enable" | "fbcache_enable" | "spectrum_feature_mode">;

export default function MossImageCacheControls({ value, defaults, maximumJointBlock, supportsSpectrum, supportsFbcache, onChange }: {
  value: MossCacheOptions; defaults?: Partial<MossCacheOptions>; maximumJointBlock?: number;
  supportsSpectrum: boolean; supportsFbcache: boolean; onChange: (patch: Partial<MossCacheOptions>) => void;
}) {
  const id = useId();
  if (!supportsSpectrum && !supportsFbcache) return null;
  if (!defaults) return <p className="text-xs text-gray-400">Loading acceleration defaults…</p>;
  const read = <K extends keyof MossCacheOptions>(key: K) => value[key] ?? defaults[key];
  const number = (key: NumericKey, label: string, minimum?: number, maximum?: number, integer = false) => {
    const current = read(key);
    if (typeof current !== "number") return null;
    return <label className="text-xs text-gray-400 flex items-center gap-2" key={key}>
      {label}<NumberInput value={current} defaultValue={defaults[key]} min={minimum} max={maximum}
        step={integer ? 1 : "any"} parse={integer ? "int" : "float"}
        onCommit={next => onChange({ [key]: next })} className="w-24" />
    </label>;
  };
  return <>
    {supportsSpectrum && <div className="space-y-2">
      <label htmlFor={`${id}-spectrum`} className="flex items-center gap-2 text-sm text-gray-300">
        <input id={`${id}-spectrum`} type="checkbox" checked={read("spectrum_enable") === true}
          onChange={e => onChange({ spectrum_enable: e.target.checked, ...(e.target.checked ? { fbcache_enable: false } : {}) })} />Spectrum
      </label>
      {read("spectrum_enable") && <div className="space-y-2">
        <label className="text-xs text-gray-400">Mode <select value={read("spectrum_feature_mode")}
          onChange={e => onChange({ spectrum_feature_mode: e.target.value })} className="bg-gray-700 rounded p-1">
          <option value="output">Velocity output</option><option value="block">Joint prefix</option>
        </select></label>
        <p className="text-xs text-gray-500">Runs with fewer than warmup + 3 actual steps bypass Spectrum. Forecasts use native flow time. Prefix mode forecasts joint blocks through the selected index; later blocks and U-Net corrections still run.</p>
        <div className="grid grid-cols-2 gap-2">
          {read("spectrum_feature_mode") === "block" && number("spectrum_cache_branch", "Last prefix block (0-based)", 0, maximumJointBlock, true)}
          {number("spectrum_w", "Mix w")}{number("spectrum_w_decay", "Mix decay", 0)}
          {number("spectrum_delta_cap", "Delta cap (0 = off)", 0)}{number("spectrum_m", "Basis count", 1, undefined, true)}
          {number("spectrum_lam", "Ridge lambda", 0)}{number("spectrum_warmup_steps", "Warmup steps", 0, undefined, true)}
          {number("spectrum_window_size", "Anchor window", 1, undefined, true)}{number("spectrum_flex_window", "Flex fraction", 0, 1)}
          {number("spectrum_tail", "Real-pass tail fraction", 0, 1)}{number("spectrum_max_cache", "Anchor history (0 = auto)", 0, undefined, true)}
        </div>
      </div>}
    </div>}
    {supportsFbcache && <div className="space-y-2">
      <label htmlFor={`${id}-fbcache`} className="flex items-center gap-2 text-sm text-gray-300">
        <input id={`${id}-fbcache`} type="checkbox" checked={read("fbcache_enable") === true}
          onChange={e => onChange({ fbcache_enable: e.target.checked, ...(e.target.checked ? { spectrum_enable: false } : {}) })} />First Block Cache (experimental)
      </label>
      {read("fbcache_enable") && <div className="grid grid-cols-2 gap-2">
        {number("fbcache_threshold", "Residual threshold (0 = off)", 0)}
        {number("fbcache_warmup_steps", "Warmup steps", 0, undefined, true)}
        {number("fbcache_cache_branch", "Indicator joint block (0-based)", 0, maximumJointBlock, true)}
      </div>}
      <p className="text-xs text-gray-500">Reuses the complete joint residual when the indicator changes little. Spectrum takes precedence when both are enabled. Both methods approximate the output. FBCache threshold 0.12 with 2 warmup steps collapsed the tested 50-step SFT image; validate quality before use. Other settings have not been calibrated.</p>
    </div>}
  </>;
}
