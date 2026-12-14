"use client";
import { useStartup } from "@/contexts/StartupContext";
import { archSupportsFeature, type GenerationParams } from "@/utils/api";

type Options = Pick<GenerationParams, "negative_attention_routing" | "negative_attention_scale">;

export default function NegativeAttentionControls({
  params,
  onChange,
}: {
  params: Options;
  onChange: (value: Options) => void;
}) {
  const { modelInfo, generationDefaults, archCapabilities } = useStartup();
  const defaults = generationDefaults?.txt2img as Options | undefined;
  if (
    !archCapabilities ||
    !modelInfo?.type ||
    !archSupportsFeature(archCapabilities, modelInfo.type, "negative_attention_routing") ||
    !defaults ||
    defaults.negative_attention_routing === undefined ||
    defaults.negative_attention_scale === undefined
  ) {
    return null;
  }

  const enabled = Boolean(params.negative_attention_routing ?? defaults.negative_attention_routing);
  const scale = params.negative_attention_scale ?? defaults.negative_attention_scale ?? 1.0;

  return (
    <div className="mt-2 rounded border border-gray-700/80 bg-gray-800/40 px-2.5 py-2 text-xs text-gray-300 space-y-2">
      <label className="flex cursor-pointer items-center gap-2">
        <input
          type="checkbox"
          checked={enabled}
          onChange={(e) =>
            onChange({
              negative_attention_routing: e.target.checked,
              negative_attention_scale: params.negative_attention_scale ?? defaults.negative_attention_scale,
            })
          }
          className="h-3.5 w-3.5 rounded border-gray-600 bg-gray-700 text-blue-500 focus:ring-2 focus:ring-blue-500"
        />
        <span className="font-medium text-gray-200">Apply Negative Prompt via attention subtraction</span>
      </label>
      {enabled && (
        <div className="space-y-1.5 pl-5">
          <div className="flex items-center gap-2">
            <span className="text-gray-400 shrink-0">Strength</span>
            <input
              type="range"
              min={0}
              max={2}
              step={0.05}
              value={Math.min(2, Math.max(0, scale))}
              onChange={(e) => {
                const n = e.target.valueAsNumber;
                if (Number.isFinite(n) && n >= 0) {
                  onChange({ negative_attention_scale: n });
                }
              }}
              className="flex-1 accent-blue-500"
            />
            <input
              type="number"
              min={0}
              step={0.05}
              value={scale}
              onChange={(e) => {
                const n = e.target.valueAsNumber;
                if (Number.isFinite(n) && n >= 0) {
                  onChange({ negative_attention_scale: n });
                }
              }}
              className="w-16 rounded border border-gray-700 bg-gray-900 px-1.5 py-0.5 text-right text-xs text-gray-200"
            />
          </div>
          <p className="text-[11px] text-gray-400">
            CFG&apos;s unconditional branch uses the empty prompt. In each attention where the image reads the
            text in the conditional pass, the Negative Prompt&apos;s output minus the empty prompt&apos;s output is
            subtracted, capped per token relative to the positive output. Each such layer also attends the
            negative and empty-prompt texts; also applies with CFG off.
          </p>
        </div>
      )}
    </div>
  );
}
