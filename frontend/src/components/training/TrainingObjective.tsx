import { TrainingRunCreateRequest } from "@/utils/api";

type Props = {
  arch: string;
  archLabel: string;
  params: TrainingRunCreateRequest;
  defaults: Record<string, unknown> | null;
  onChange: (patch: Partial<TrainingRunCreateRequest>) => void;
};

export default function TrainingObjective({ arch, archLabel, params, defaults, onChange }: Props) {
  const ming = arch === "ming_image_01";
  const iris = arch === "iris_3b";
  const sigmaNullOption = ming || iris || arch === "moss_image" || arch === "qwen_image_21";
  if (!defaults) return <p className="text-xs text-gray-500">Loading training objective defaults…</p>;
  const low = params.guidance_loss_weight ?? Number(defaults.guidance_loss_weight);
  const schedule = params.guidance_loss_weight_schedule ??
    (defaults.guidance_loss_weight_schedule as "constant" | "high_noise_smoothstep");
  const high = params.guidance_loss_high_noise_weight ?? Number(defaults.guidance_loss_high_noise_weight);
  const sigmaNull = params.qwen_cfg_null_sigma_schedule ?? Boolean(defaults.qwen_cfg_null_sigma_schedule);
  const objective = schedule === "constant" || low === high
    ? (low === 0 ? "mse" : low === 1 ? "contrastive" : "mixed")
    : "mixed";
  const mode = params.guidance_loss_mix_mode ??
    (defaults.guidance_loss_mix_mode as "stochastic" | "blend");

  return (
    <div className="break-inside-avoid border border-amber-800/50 rounded p-4 space-y-3">
      <h3 className="text-sm font-medium text-amber-300">Training Objective · {archLabel}</h3>
      <label className="block text-xs text-gray-300">Objective
        <select
          value={objective}
          onChange={(event) => {
            const choice = event.target.value;
            onChange(choice === "mse"
              ? { guidance_loss_weight: 0, guidance_loss_weight_schedule: "constant",
                  qwen_cfg_null_sigma_schedule: false }
              : choice === "contrastive"
                ? { guidance_loss_weight: 1, guidance_loss_weight_schedule: "constant",
                    qwen_cfg_null_sigma_schedule: false }
                : { guidance_loss_weight: 0.5, guidance_loss_weight_schedule: "constant",
                    guidance_loss_mix_mode: "stochastic",
                    qwen_cfg_null_sigma_schedule: sigmaNullOption && (params.cfg_uncond_drop_rate ?? 0) > 0 });
          }}
          className="mt-1 w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200"
        >
          <option value="mse">Ordinary MSE (0% guided)</option>
          <option value="contrastive">Guidance / contrastive (100%)</option>
          <option value="mixed">Custom mixture</option>
        </select>
      </label>
      <p className="text-xs text-gray-400">
        {iris ? (
          <>Iris defaults to ordinary MSE. Guided selections run the current model
            with a frozen empty-caption encoding and no teacher gradient. Native
            discrete model sigma controls the schedules. RGB reconstruction losses
            remain ordinary. Extra null forwards increase training cost.</>
        ) : ming ? (
          <>Ming defaults to ordinary MSE. Guided selections reuse a no-gradient
            dual-zero conditioning prediction with the same native reference latents.
            Layer loss follows its target frame weights. Guidance loss requires a frozen conditioner.</>
        ) : arch === "qwen_image_21" ? (
          <>Qwen defaults to 100% guidance-target loss. MSE is available for ordinary training.
            Guided selections reuse a no-gradient empty-prompt prediction; the branch shares LoRA weights.</>
        ) : (
          <>Defaults to ordinary MSE. Guided selections add one no-gradient forward under the
            inference null condition on the same noisy input; the branch shares trained weights.
            Guidance loss requires a frozen text encoder.</>
        )}
      </p>
      {objective !== "mse" && (
        <div className="grid grid-cols-2 gap-2">
          <label className="text-xs text-gray-400">{ming || iris ? "Target extrapolation" : "Target CFG"}
            <input type="number" min={1} max={10} step={0.25}
              value={params.guidance_loss_scale ?? Number(defaults.guidance_loss_scale)}
              onChange={(event) => onChange({ guidance_loss_scale: Number(event.target.value) })}
              className="mt-1 w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200" />
          </label>
          <label className="text-xs text-gray-400">Target CFG schedule
            <select value={params.guidance_loss_schedule ?? String(defaults.guidance_loss_schedule)}
              onChange={(event) => onChange({ guidance_loss_schedule: event.target.value as "constant" | "sigma" })}
              className="mt-1 w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200">
              <option value="sigma">Sigma tapered</option>
              <option value="constant">Constant</option>
            </select>
          </label>
        </div>
      )}
      {objective !== "mse" && (
        <div className="space-y-1">
          <label className="block text-xs text-gray-400">Max target extrapolation ({iris ? "clean RGB" : "clean-space"} RMS; 0 = off)
            <input type="number" min={0} step="any"
              value={params.guidance_loss_extrapolation_max_rms ??
                (typeof defaults?.guidance_loss_extrapolation_max_rms === "number"
                  ? defaults.guidance_loss_extrapolation_max_rms : "")}
              onChange={(event) => {
                const value = event.target.valueAsNumber;
                if (Number.isFinite(value) && value >= 0) onChange({ guidance_loss_extrapolation_max_rms: value });
              }}
              className="mt-1 w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200" />
          </label>
          <p className="text-xs text-gray-500">
            Positive values move Target CFG toward 1 when the null prediction is far from the target.
            Guidance samples only; one factor per image across all partitions. This does not freeze null weights.
          </p>
        </div>
      )}
      {iris && sigmaNull && (
        <p className="text-xs text-amber-300">Sigma-null scheduling requires stochastic
          guidance and a positive CFG-null drop rate. With MNT &gt; 1, enable per-MNT
          CFG-null drop. Restored settings are retained; invalid combinations are rejected.
          <button type="button" onClick={() => onChange({ qwen_cfg_null_sigma_schedule: false })}
            className="ml-2 underline">Disable sigma-null schedule</button></p>
      )}
      {objective === "mixed" && (
        <div className="space-y-2 border-t border-gray-700 pt-2">
          <label className="block text-xs text-gray-400">How to combine losses
            <select value={mode}
              onChange={(event) => onChange({
                guidance_loss_mix_mode: event.target.value as "stochastic" | "blend",
                ...(event.target.value === "blend" ? { qwen_cfg_null_sigma_schedule: false } : {}),
              })}
              className="mt-1 w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200">
              <option value="stochastic">Choose one loss per image (default)</option>
              <option value="blend">Weighted blend (legacy)</option>
            </select>
          </label>
          <div className="grid grid-cols-2 gap-2">
            <label className="text-xs text-gray-400">Low-σ guided probability / weight
              <input type="number" min={0} max={1} step={0.05} value={low}
                onChange={(event) => onChange({ guidance_loss_weight: Number(event.target.value) })}
                className="mt-1 w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200" />
            </label>
            <label className="text-xs text-gray-400">Probability / weight schedule
              <select value={schedule}
                onChange={(event) => onChange({ guidance_loss_weight_schedule: event.target.value as "constant" | "high_noise_smoothstep" })}
                className="mt-1 w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200">
                <option value="constant">Constant</option>
                <option value="high_noise_smoothstep">High-noise ramp</option>
              </select>
            </label>
          </div>
          {schedule === "high_noise_smoothstep" && (
            <div className="grid grid-cols-3 gap-2">
              <label className="text-xs text-gray-400">High-σ weight
                <input type="number" min={low} max={1} step={0.05} value={high}
                  onChange={(event) => onChange({ guidance_loss_high_noise_weight: Number(event.target.value) })}
                  className="mt-1 w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200" />
              </label>
              <label className="text-xs text-gray-400">Ramp starts at σ
                <input type="number" min={0} max={1} step={0.05}
                  value={params.guidance_loss_ramp_start ?? Number(defaults.guidance_loss_ramp_start)}
                  onChange={(event) => onChange({ guidance_loss_ramp_start: Number(event.target.value) })}
                  className="mt-1 w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200" />
              </label>
              <label className="text-xs text-gray-400">Ramp ends at σ
                <input type="number" min={0} max={1} step={0.05}
                  value={params.guidance_loss_ramp_end ?? Number(defaults.guidance_loss_ramp_end)}
                  onChange={(event) => onChange({ guidance_loss_ramp_end: Number(event.target.value) })}
                  className="mt-1 w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200" />
              </label>
            </div>
          )}
          {mode === "stochastic" && sigmaNullOption && (
            <>
              <label className="flex items-center gap-2 text-xs text-gray-300">
                <input type="checkbox" checked={iris ? sigmaNull : (params.cfg_uncond_drop_rate ?? 0) > 0 && sigmaNull}
                  disabled={!iris && (params.cfg_uncond_drop_rate ?? 0) <= 0}
                  onChange={(event) => onChange({ qwen_cfg_null_sigma_schedule: event.target.checked })}
                  className="w-3.5 h-3.5" />
                Apply CFG-null drop only after ordinary MSE is selected
              </label>
              <p className="text-xs text-gray-500">
                Effective drop probability is configured drop rate × (1 − guided probability).
                The same per-image/timestep draw chooses MSE before testing its null-drop rate.
              </p>
            </>
          )}
        </div>
      )}
    </div>
  );
}
