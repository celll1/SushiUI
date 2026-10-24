"use client";

import { useStartup } from "@/contexts/StartupContext";
import type { GenerationParams } from "@/utils/api";
import NumberInput from "./NumberInput";

type Options = Pick<GenerationParams, "cross_attention_kv_cache" | "cross_attention_kv_cache_max_mb">;

export default function FixedConditionKVControls({ params, onChange }: { params: Options; onChange: (value: Options) => void }) {
  const { modelInfo, generationDefaults } = useStartup();
  const defaults = generationDefaults?.txt2img as Options | undefined;
  if (!["sd15", "sdxl", "anima"].includes(modelInfo?.type ?? "") ||
      defaults?.cross_attention_kv_cache === undefined || defaults.cross_attention_kv_cache_max_mb === undefined) return null;
  const enabled = params.cross_attention_kv_cache ?? defaults.cross_attention_kv_cache;
  return <details className="rounded border border-gray-700 p-3 text-sm text-gray-300">
    <summary className="cursor-pointer">Fixed conditioning K/V cache{enabled ? " · on" : ""}</summary>
    <label className="my-3 flex items-center gap-2"><input type="checkbox" checked={enabled}
      onChange={event => onChange({ cross_attention_kv_cache: event.target.checked })} />Reuse fixed cross-attention K/V</label>
    <p className="mb-2 text-xs text-gray-400">Trades memory for less repeated conditioning work. Image self-attention is recalculated. Disabled during training and compilation. Benefits depend on the model and cache budget.</p>
    <NumberInput label="Cache budget (MiB)" value={params.cross_attention_kv_cache_max_mb ?? defaults.cross_attention_kv_cache_max_mb}
      min={1} max={4096} parse="int" step={1} onCommit={value => onChange({ cross_attention_kv_cache_max_mb: value })} />
  </details>;
}
