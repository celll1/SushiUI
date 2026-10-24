"use client";
import { useStartup } from "@/contexts/StartupContext";
import type { GenerationParams } from "@/utils/api";

const keys = ["anima_cfg_batch", "anima_fuse_pointwise", "anima_reuse_allocator"] as const;
type Options = Pick<GenerationParams, typeof keys[number]>;
const labels = ["Batch conditional / unconditional forwards", "Fuse small modulation and residual operations", "Reuse keep-hot allocator workspaces"];
export default function AnimaOptimizationControls({ params, onChange }: { params: Options; onChange: (value: Options) => void }) {
  const { modelInfo, generationDefaults } = useStartup();
  const defaults = generationDefaults?.txt2img as Options | undefined;
  if (modelInfo?.type !== "anima" || !defaults || keys.some(key => defaults[key] === undefined)) return null;
  return <details className="rounded border border-gray-700 p-3 text-sm text-gray-300">
    <summary className="cursor-pointer">Anima generation optimizations</summary>
    {keys.map((key, index) => <label key={key} className="my-3 flex items-center gap-2">
      <input type="checkbox" checked={params[key] ?? defaults[key]} onChange={event => onChange({ [key]: event.target.checked })} />{labels[index]}
    </label>)}
    <p className="text-xs text-gray-400">Batching needs more VRAM and may change rounding. Unsupported guidance or conditioning uses sequential forwards. Fusion has a first-use compilation cost. Allocator reuse requires Keep models hot and retains at most 2 GiB unused workspace; release and training still free it.</p>
  </details>;
}
