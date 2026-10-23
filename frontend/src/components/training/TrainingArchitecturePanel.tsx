"use client";

import { useEffect, useState } from "react";
import type { TrainingRun, DiTRewiringPlan } from "@/utils/api";
import { loadRunArchitecture, loadRunArchitecturePlan, type RunArchitecture } from "@/utils/trainingMonitorArchitecture";
import DiTRewiringGraph from "../common/DiTRewiringGraph";
import DiTParameterSummary from "../common/DiTParameterSummary";

const errorMessage = (error: unknown) => {
  const failure = error as { response?: { data?: { detail?: unknown } }; message?: string };
  return typeof failure.response?.data?.detail === "string" ? failure.response.data.detail : failure.message || "Architecture inspection unavailable";
};

function NativeSchematic({ data }: { data: RunArchitecture }) {
  const labels = data.kind === "vae" ? ["Encoder", "Latent representation", "Decoder"]
    : data.kind === "unet" ? ["Encoder / down blocks", "Bottleneck", "Decoder / up blocks"]
    : data.kind === "planner" ? ["Text conditioning", "ABC planner · LoRA", "ABC targets"] : [];
  if (!labels.length) return <div className="space-y-2" role="img" aria-label="Native checkpoint transformer streams">
    {data.info?.streams.map(stream => <div key={stream.name}>
      <p className="mb-1 text-xs text-gray-300">{stream.name} · {stream.block_count} native blocks</p>
      <svg viewBox="0 0 720 100" className="w-full rounded bg-gray-950" role="img" aria-label={`${stream.name}: ${stream.block_count} native transformer blocks`}>
        <text x="10" y="53" fill="#9ca3af" fontSize="14">Tokens →</text>
        {Array.from({length: stream.block_count}, (_, index) => <rect key={index} x={105 + index * 500 / stream.block_count} y="30"
          width={Math.max(1, 500 / stream.block_count - 2)} height="40" rx="2" fill="#0284c7"><title>Block {index}</title></rect>)}
        <text x="620" y="53" fill="#9ca3af" fontSize="14">→ Output</text>
      </svg>
    </div>)}
  </div>;
  return <svg viewBox="0 0 720 140" role="img" aria-label={`${data.architecture} ${data.kind} training schematic`} className="w-full rounded bg-gray-950">
    <path d="M220 85 H250 M470 85 H500" stroke="#38bdf8" strokeWidth="3" />
    {data.kind === "unet" && <><path d="M110 58 Q360 -15 610 58" fill="none" stroke="#a78bfa" strokeWidth="3" /><text x="360" y="23" textAnchor="middle" fill="#c4b5fd" fontSize="13">Skip connections</text></>}
    {labels.map((label, index) => <g key={label}>
      <rect x={10 + index * 240} y="58" width="220" height="54" rx="8" fill="#0c4a6e" stroke="#38bdf8" />
      <text x={120 + index * 240} y="90" textAnchor="middle" fill="#e0f2fe" fontSize="13">{label}</text>
    </g>)}
  </svg>;
}

export default function TrainingArchitecturePanel({ run, architecture }: { run: TrainingRun; architecture?: string }) {
  const [revision, setRevision] = useState(0);
  const [data, setData] = useState<RunArchitecture | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [resolution, setResolution] = useState<number | null>(null);
  const [preview, setPreview] = useState<{ plan: DiTRewiringPlan; label: string } | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    setData(null); setError(null); setPreview(null); setLoading(true);
    loadRunArchitecture(run, architecture, controller.signal).then(value => {
      if (!controller.signal.aborted) { setData(value); setResolution(value.resolutions[0] ?? null); }
    }).catch(failure => { if (!controller.signal.aborted) setError(errorMessage(failure)); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [run.id, run.base_model_path, run.config_yaml, architecture, revision]);
  useEffect(() => {
    const controller = new AbortController();
    setPreview(null); setPreviewError(null); setPreviewLoading(Boolean(data?.spec));
    if (data) loadRunArchitecturePlan(data, resolution, controller.signal).then(value => {
      if (!controller.signal.aborted) setPreview(value);
    }).catch(failure => { if (!controller.signal.aborted) setPreviewError(errorMessage(failure)); })
      .finally(() => { if (!controller.signal.aborted) setPreviewLoading(false); });
    return () => controller.abort();
  }, [data, resolution]);
  return <div className="space-y-3 rounded border border-gray-700 bg-gray-800/50 p-3" aria-busy={loading || previewLoading}>
    <div className="flex items-center justify-between gap-2">
      <h3 className="text-sm font-semibold">Training architecture</h3>
      <button type="button" onClick={() => setRevision(value => value + 1)} disabled={loading}
        className="rounded border border-gray-600 px-2 py-1 text-xs disabled:opacity-50">Refresh structure</button>
    </div>
    {loading && <p role="status" className="text-sm text-gray-400">Reading saved run structure…</p>}
    {error && <p role="alert" className="text-sm text-amber-300">{error}</p>}
    {data && <>
      <div className="flex flex-wrap items-center justify-between gap-2">
      <p className="text-sm text-sky-300">{data.architecture} · {run.training_method} · {data.spec?.method === "hybrid_unet_ssdit" ? "Hybrid U-Net" : data.spec?.regions.length ? "Residual U-Net" : data.kind === "dit" ? "Native DiT" : data.kind.toUpperCase()}</p>
      {data.spec && data.resolutions.length > 0 && !data.info?.temporal_geometry && <label className="flex items-center gap-2 text-xs text-gray-300">
        Preview resolution<select aria-label="Architecture preview resolution" value={resolution ?? ""} onChange={event => setResolution(Number(event.target.value))}
          className="rounded border border-gray-600 bg-gray-900 p-1">
          {data.resolutions.map(value => <option key={value} value={value}>{value}×{value}</option>)}
        </select>
      </label>}
      </div>
      {previewLoading && <p role="status" className="text-xs text-gray-400">Validating topology preview…</p>}
      {previewError && <p role="alert" className="text-xs text-amber-300">{previewError}</p>}
      {data.spec ? <>
        {preview && <DiTRewiringGraph spec={data.spec} plan={preview.plan} compact />}
        {!preview && !previewLoading && !previewError && <p className="text-xs text-amber-300">A saved preview resolution/geometry is unavailable; region structure is listed below.</p>}
        <details className="text-xs text-gray-300"><summary className="cursor-pointer">Parameter distribution</summary>
          <div className="mt-2"><DiTParameterSummary counts={data.info?.parameter_counts} spec={data.spec} plan={preview?.plan ?? null} /></div>
        </details>
        <details className="text-xs text-gray-300"><summary className="cursor-pointer">Region boundaries ({data.spec.regions.length})</summary>
          {data.spec.regions.map(region => <p className="mt-1" key={region.id}>{region.stream} / {region.id}: [{region.start_block}, {region.end_block}) · down {region.down_factor.join("×")} · {region.up} restore</p>)}
        </details>
      </> : <NativeSchematic data={data} />}
      <details className="text-xs text-gray-400"><summary className="cursor-pointer">Run / checkpoint details</summary>
        <p className="mt-2 break-all">{data.source} · {data.modelPath}</p>
        {preview && <p className="mt-2">{preview.label}</p>}
        <p className="mt-2">Saved run/checkpoint snapshot, not live tensor telemetry or a trainability map. Viewing it does not change training settings.</p>
      </details>
    </>}
  </div>;
}
