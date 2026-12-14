"use client";
import { useStartup } from "@/contexts/StartupContext";
import type { GenerationParams } from "@/utils/api";

type Options = Pick<GenerationParams, "anima_negpip_negative_routing" | "anima_negpip_negative_scale">;

export default function AnimaNegPipControls({
  params,
  onChange,
}: {
  params: Options;
  onChange: (value: Options) => void;
}) {
  const { modelInfo, generationDefaults } = useStartup();
  const defaults = generationDefaults?.txt2img as Options | undefined;
  if (
    modelInfo?.type !== "anima" ||
    !defaults ||
    defaults.anima_negpip_negative_routing === undefined ||
    defaults.anima_negpip_negative_scale === undefined
  ) {
    return null;
  }

  const enabled = Boolean(
    params.anima_negpip_negative_routing ?? defaults.anima_negpip_negative_routing
  );
  const scale = params.anima_negpip_negative_scale ?? defaults.anima_negpip_negative_scale ?? 1.0;

  return (
    <div className="mt-2 rounded border border-gray-700/80 bg-gray-800/40 px-2.5 py-2 text-xs text-gray-300 space-y-2">
      <label className="flex cursor-pointer items-center gap-2">
        <input
          type="checkbox"
          checked={enabled}
          onChange={(e) =>
            onChange({
              anima_negpip_negative_routing: e.target.checked,
              anima_negpip_negative_scale:
                params.anima_negpip_negative_scale ?? defaults.anima_negpip_negative_scale,
            })
          }
          className="h-3.5 w-3.5 rounded border-gray-600 bg-gray-700 text-blue-500 focus:ring-2 focus:ring-blue-500"
        />
        <span className="font-medium text-gray-200">
          Route Negative Prompt via NegPip (empty CFG uncond)
        </span>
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
                  onChange({ anima_negpip_negative_scale: n });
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
                  onChange({ anima_negpip_negative_scale: n });
                }
              }}
              className="w-16 rounded border border-gray-700 bg-gray-900 px-1.5 py-0.5 text-right text-xs text-gray-200"
            />
            <span className="text-gray-400 shrink-0">(&minus;{scale.toFixed(2)}&times;)</span>
          </div>
          <p className="text-[11px] text-gray-400">
            Applies Negative Prompt tokens via cross-attention V subtraction while keeping CFG&apos;s
            unconditional branch empty (preserves framing and avoids CFG overshoot; ~0% speed overhead).
          </p>
        </div>
      )}
    </div>
  );
}
