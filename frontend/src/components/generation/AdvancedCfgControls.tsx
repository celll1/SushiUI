"use client";

import { useEffect, useState } from "react";
import { useStartup } from "@/contexts/StartupContext";
import { GenerationParams, previewGuidance, GuidancePreviewPoint } from "@/utils/api";

type Values = Partial<Pick<GenerationParams, "steps" | "cfg_scale" | "sampler" | "timestep_shift" | "schedule_type" | "width" | "height" | "spectrum_enable"
  | "cfg_schedule_type" | "cfg_schedule_min" | "cfg_schedule_max" | "cfg_schedule_power"
  | "cfg_rescale_snr_alpha" | "dynamic_threshold_percentile" | "dynamic_threshold_mimic_scale"
  | "cfg_initial_update_enabled" | "cfg_initial_update_max_rms" | "cfg_initial_update_sigma_min"
  | "cfg_guidance_interval_enabled" | "cfg_guidance_interval_sigma_max">>;
type Props = { values: Values; onChange: (patch: Values) => void; arch?: string };
const fieldClass = "mt-1 w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm";

export function InitialCfgControls({ values, onChange, arch }: Props) {
  const { generationDefaults, modelInfo } = useStartup();
  const defaults = generationDefaults?.txt2img;
  const supported = (arch ?? modelInfo?.type) === "anima" && (values.sampler ?? defaults?.sampler) === "euler" && !values.spectrum_enable;
  const ready = defaults?.cfg_initial_update_enabled !== undefined;
  const enabled = values.cfg_initial_update_enabled ?? defaults?.cfg_initial_update_enabled;
  return <div className="space-y-2 border border-gray-700 rounded p-3">
    <label className="flex gap-2 items-center text-sm">
      <input type="checkbox" checked={Boolean(enabled)} disabled={!ready || (!supported && !enabled)} onChange={e => onChange({
        cfg_initial_update_enabled: e.target.checked,
        cfg_initial_update_max_rms: values.cfg_initial_update_max_rms ?? defaults?.cfg_initial_update_max_rms,
        cfg_initial_update_sigma_min: values.cfg_initial_update_sigma_min ?? defaults?.cfg_initial_update_sigma_min,
      })} />Initial CFG update limit (experimental)
    </label>
    <p className="text-xs text-gray-400">Limits the extra latent displacement from CFG at high noise. Keeps CFG=1 unchanged; no additional model evaluations. Can change composition.</p>
    {!ready && <p className="text-xs text-amber-300">Requires updated backend defaults.</p>}
    {!supported && <p className="text-xs text-amber-300">Supported on Anima Euler with Spectrum disabled. An enabled incompatible setting is rejected by the API.</p>}
    {enabled && <div className="grid grid-cols-2 gap-3">
      <label className="text-xs">Maximum extra update RMS
        <input className={fieldClass} type="number" min="0.000001" step="0.005" value={values.cfg_initial_update_max_rms ?? defaults?.cfg_initial_update_max_rms ?? ""} onChange={e => { const n = e.target.valueAsNumber; if (Number.isFinite(n) && n > 0) onChange({cfg_initial_update_max_rms: n}); }} />
      </label>
      <label className="text-xs">Minimum absolute sigma
        <input className={fieldClass} type="number" min="0" max="1" step="0.01" value={values.cfg_initial_update_sigma_min ?? defaults?.cfg_initial_update_sigma_min ?? ""} onChange={e => { const n = e.target.valueAsNumber; if (Number.isFinite(n) && n >= 0 && n <= 1) onChange({cfg_initial_update_sigma_min: n}); }} />
      </label>
    </div>}
  </div>;
}

export function GuidanceIntervalControls({ values, onChange, arch }: Props) {
  const { generationDefaults, modelInfo } = useStartup();
  const defaults = generationDefaults?.txt2img;
  const supported = (arch ?? modelInfo?.type) === "anima";
  const ready = defaults?.cfg_guidance_interval_enabled !== undefined;
  const enabled = values.cfg_guidance_interval_enabled ?? defaults?.cfg_guidance_interval_enabled;
  return <div className="space-y-2 border border-gray-700 rounded p-3">
    <label className="flex gap-2 items-center text-sm">
      <input type="checkbox" checked={Boolean(enabled)} disabled={!ready || (!supported && !enabled)} onChange={e => onChange({
        cfg_guidance_interval_enabled: e.target.checked,
        cfg_guidance_interval_sigma_max: values.cfg_guidance_interval_sigma_max ?? defaults?.cfg_guidance_interval_sigma_max,
      })} />CFG guidance interval
    </label>
    <p className="text-xs text-gray-400">Uses CFG=1 at sigma above the threshold and skips the negative-prompt forward on those steps (Kynkäänniemi et al. 2024). Can change composition.</p>
    {!ready && <p className="text-xs text-amber-300">Requires updated backend defaults.</p>}
    {!supported && <p className="text-xs text-amber-300">Supported on Anima. An enabled setting on another architecture is rejected by the API.</p>}
    {enabled && <label className="text-xs block">Maximum absolute sigma with CFG
      <input className={fieldClass} type="number" min="0.01" max="1" step="0.01" value={values.cfg_guidance_interval_sigma_max ?? defaults?.cfg_guidance_interval_sigma_max ?? ""} onChange={e => { const n = e.target.valueAsNumber; if (Number.isFinite(n) && n > 0 && n <= 1) onChange({cfg_guidance_interval_sigma_max: n}); }} />
    </label>}
  </div>;
}

export default function AdvancedCfgControls({ values, onChange, arch }: Props) {
  const { generationDefaults, modelInfo } = useStartup();
  const defaults = generationDefaults?.txt2img;
  const v = {...defaults, ...Object.fromEntries(Object.entries(values).filter(([, value]) => value !== undefined))} as Values;
  const [points, setPoints] = useState<GuidancePreviewPoint[]>([]);
  const [effectiveShift, setEffectiveShift] = useState<number | undefined>(undefined);
  const [error, setError] = useState("");
  const isAnima = (arch ?? modelInfo?.type) === "anima";
  const preview = JSON.stringify({steps: v.steps, cfg_scale: v.cfg_scale, timestep_shift: v.timestep_shift,
    schedule_type: v.schedule_type, width: v.width, height: v.height,
    cfg_schedule_type: v.cfg_schedule_type, cfg_schedule_min: v.cfg_schedule_min,
    cfg_schedule_max: v.cfg_schedule_max, cfg_schedule_power: v.cfg_schedule_power,
    cfg_initial_update_sigma_min: v.cfg_initial_update_sigma_min,
    cfg_guidance_interval_enabled: v.cfg_guidance_interval_enabled, cfg_guidance_interval_sigma_max: v.cfg_guidance_interval_sigma_max});
  useEffect(() => {
    setPoints([]); setEffectiveShift(undefined); setError("");
    if (!isAnima || !defaults) return;
    const controller = new AbortController();
    const timer = setTimeout(() => { previewGuidance(JSON.parse(preview), controller.signal)
      .then(result => {if (!controller.signal.aborted) { setPoints(result.points); setEffectiveShift(result.effective_shift); }})
      .catch(() => {if (!controller.signal.aborted) setError("Schedule preview unavailable.");}); }, 250);
    return () => {clearTimeout(timer); controller.abort();};
  }, [preview, isAnima, defaults]);
  if (!defaults) return <p className="text-xs text-gray-400">Loading guidance defaults…</p>;
  const numeric = (key: keyof Values, label: string, min = 0, max?: number) => <label className="text-xs" key={key}>{label}
    <input className={fieldClass} type="number" step="any" min={min} max={max} value={v[key] == null ? "" : String(v[key])} onChange={e => {
      if (e.target.value === "" && key === "cfg_schedule_max") {onChange({cfg_schedule_max: undefined}); return;}
      const n = e.target.valueAsNumber;
      if (Number.isFinite(n) && n >= min && (max === undefined || n <= max)) onChange({[key]: n});
    }} />
  </label>;
  return <div className="space-y-3">
    <p className="text-xs text-gray-400">Schedule changes nominal CFG over the noise trajectory. Adaptive controls reduce it using predictions. These controls add no model evaluations. NAG is separate attention guidance and can add a negative attention branch.</p>
    <div className="grid grid-cols-2 gap-3">
      <label className="text-xs">CFG schedule<select className={fieldClass} value={v.cfg_schedule_type} onChange={e => onChange({cfg_schedule_type: e.target.value})}>
        {[['constant','Constant'],['linear','Linear'],['quadratic','Power'],['cosine','Cosine'],['exponential','Exponential'],['snr_based','Branch-ratio adaptive (legacy SNR)']].map(([value,label]) => <option key={value} value={value}>{label}</option>)}
      </select></label>
      {v.cfg_schedule_type !== "constant" && <>{numeric("cfg_schedule_min", "CFG start / adaptive minimum", isAnima ? 0 : 1)}{numeric("cfg_schedule_max", "CFG end / maximum (blank: CFG scale)", isAnima ? 0 : 1)}</>}
      {['quadratic','exponential'].includes(v.cfg_schedule_type ?? "") && numeric("cfg_schedule_power", "Curve power", .01)}
      {v.cfg_schedule_type === "snr_based" && numeric("cfg_rescale_snr_alpha", "Branch-ratio alpha (0: off)")}
      {numeric("dynamic_threshold_percentile", "Raw prediction clip percentile (0: off)", 0, 100)}
      {Boolean(v.dynamic_threshold_percentile) && numeric("dynamic_threshold_mimic_scale", "Minimum clip magnitude (legacy mimic scale)")}
    </div>
    <p className="text-xs text-gray-400">Branch-ratio adaptation uses positive/negative prediction norms, not diffusion SNR. Raw clipping limits extreme prediction values; it does not rescale x0 or imitate another CFG value.</p>
    <GuidanceIntervalControls values={values} onChange={onChange} arch={arch} />
    <InitialCfgControls values={values} onChange={onChange} arch={arch} />
    {isAnima && points.length > 0 && <div className="text-xs text-gray-400">
      <svg viewBox="0 0 320 90" role="img" aria-label="Nominal CFG on the actual Anima sigma grid" className="w-full h-24 border border-gray-700">
        {points.filter(p => p.guidance_off).map((p,i) => <rect key={"off"+i} x={(1-p.sigma)*320} y={0} width={Math.max(1,Math.abs(p.dt)*320)} height={90} fill="#374151" />)}
        {points.filter(p => p.limit_window && v.cfg_initial_update_enabled && !p.guidance_off).map((p,i) => <rect key={i} x={(1-p.sigma)*320} y={0} width={Math.max(1,Math.abs(p.dt)*320)} height={90} fill="#503f18" />)}
        <polyline fill="none" stroke="#93c5fd" strokeWidth="2" points={points.map(p => `${(1-p.sigma)*320},${85-75*p.cfg/Math.max(1,...points.map(x => x.cfg))}`).join(" ")} />
      </svg>
      Actual Anima sigma grid ({v.schedule_type === "adaptive_dual" ? `adaptive_dual, eff. shift ${effectiveShift?.toFixed(2) ?? "?"}` : "uniform"}): noise → clean. Nominal CFG {points[0].cfg.toFixed(2)} → {points[points.length-1].cfg.toFixed(2)}. Gold marks the limit window; gray marks steps without CFG. Effective CFG depends on predictions; developer metrics show the applied limit.
    </div>}
    {error && <p className="text-xs text-amber-300">{error}</p>}
  </div>;
}
