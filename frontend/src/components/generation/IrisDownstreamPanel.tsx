"use client";

import { useEffect, useRef, useState } from "react";
import { cancelGeneration, getIrisDownstreamDefaults, IrisDownstreamParams, irisDepthDownloadUrl } from "@/utils/api";
import { queueItemBelongsToPanel, useGenerationQueue } from "@/contexts/GenerationQueueContext";
import GenerationQueue from "../common/GenerationQueue";
import { selectExternalGeneration } from "@/utils/externalGenerations";

export default function IrisDownstreamPanel() {
  const readerRef = useRef<FileReader | null>(null);
  const [params, setParams] = useState<IrisDownstreamParams | null>(null);
  const [input, setInput] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [cancelling, setCancelling] = useState(false);
  const { addToQueue, currentItem, progressSnapshot, externalGenerations, completedResults, queue } = useGenerationQueue();
  const active = queueItemBelongsToPanel(currentItem, "iris_downstream") ? currentItem : null;
  const result = completedResults.iris_downstream;
  const output = result && result.kind === "image" ? result : null;
  const external = active ? null : selectExternalGeneration(externalGenerations, "iris_downstream");
  const progress = active
    ? (progressSnapshot?.itemId === active.id ? progressSnapshot : null)
    : external && external.step !== null
      ? { message: external.message, step: external.step, totalSteps: external.totalSteps ?? 0 }
      : null;
  useEffect(() => {
    let mounted = true;
    getIrisDownstreamDefaults().then(defaults => {
      if (!mounted) return;
      const restored: Partial<IrisDownstreamParams> = {};
      try {
        const saved = JSON.parse(localStorage.getItem("iris_downstream_params") ?? "{}");
        if (saved && typeof saved === "object") {
          for (const key of Object.keys(defaults) as Array<keyof typeof defaults>) {
            if (typeof saved[key] === typeof defaults[key]) Object.assign(restored, { [key]: saved[key] });
          }
          if (typeof saved.model_path === "string") restored.model_path = saved.model_path;
          if (restored.task !== "depth" && restored.task !== "restoration") delete restored.task;
        }
      } catch { /* Defaults remain usable if saved settings are unavailable. */ }
      setParams({ ...defaults, model_path: "", ...restored });
    }).catch(reason => { if (mounted) setError(String(reason)); });
    return () => { mounted = false; readerRef.current?.abort(); readerRef.current = null; };
  }, []);
  useEffect(() => {
    if (params) {
      try { localStorage.setItem("iris_downstream_params", JSON.stringify(params)); } catch { /* Storage can be disabled. */ }
    }
  }, [params]);
  useEffect(() => { if (!active) setCancelling(false); }, [active]);
  const update = <K extends keyof IrisDownstreamParams,>(key: K, value: IrisDownstreamParams[K]) =>
    setParams(previous => previous ? { ...previous, [key]: value } : previous);
  const failed = queue.filter(item => item.type === "iris_downstream" && item.status === "failed").slice(-1)[0];
  const upload = (file: File | undefined) => {
    if (!file) return;
    readerRef.current?.abort();
    const reader = new FileReader();
    readerRef.current = reader;
    reader.onload = () => { if (readerRef.current === reader) { setInput(String(reader.result)); setError(null); } };
    reader.onerror = () => { if (readerRef.current === reader) setError("Could not read the input image"); };
    reader.readAsDataURL(file);
  };
  if (!params) return <p className="p-4">{error ?? "Loading Iris settings…"}</p>;
  return <div className="grid gap-4 p-4 xl:grid-cols-2">
    <div className="space-y-4">
      <h2 className="text-lg">Iris depth / restoration</h2>
      <p className="text-sm text-gray-400">Uses the dedicated task package and its empty prompt. A loaded T2I model is not required.</p>
      <label className="block">Operation
        <select className="block w-full bg-gray-800 p-2" value={params.task}
          onChange={event => { update("task", event.target.value as IrisDownstreamParams["task"]); update("model_path", ""); }}>
          <option value="depth">Relative log depth</option><option value="restoration">Restore / upscale</option>
        </select>
      </label>
      <label className="block">Local task package directory
        <input className="block w-full bg-gray-800 p-2" value={params.model_path}
          onChange={event => update("model_path", event.target.value)} placeholder="Select the depth or upscaler package directory" />
      </label>
      <label className="block">Input image<input className="block" type="file" accept="image/*" onChange={event => upload(event.target.files?.[0])} /></label>
      {input && <img src={input} alt="Iris input" className="max-h-64 object-contain" />}
      {params.task === "depth" ? <>
        <label className="block">Maximum inference side (0 = source resolution)
          <input type="number" min={0} max={4096} step={1} className="block bg-gray-800 p-2" value={params.max_side}
            onChange={event => update("max_side", Number(event.target.value))} />
        </label>
        <p className="text-sm text-gray-400">Depth is relative log depth, not a distance in meters. The preview is percentile-colored; download the NumPy array for raw values.</p>
      </> : <>
        <label className="block">Output scale<input type="number" min={0.25} max={4} step={0.25} className="block bg-gray-800 p-2" value={params.scale} onChange={event => update("scale", Number(event.target.value))} /></label>
        <label className="block"><input type="checkbox" checked={params.color_fix} onChange={event => update("color_fix", event.target.checked)} /> Wavelet color correction</label>
        <label className="block">Input short-side budget<input type="number" min={64} max={512} step={1} className="block bg-gray-800 p-2" value={params.input_short_side} onChange={event => update("input_short_side", Number(event.target.value))} /></label>
        <label className="block">Input long-side budget<input type="number" min={64} max={1024} step={1} className="block bg-gray-800 p-2" value={params.input_long_side} onChange={event => update("input_long_side", Number(event.target.value))} /></label>
        <p className="text-sm text-gray-400">Large inputs are resized to the budget before scaling. Overlapping restoration tiles are fused into one image.</p>
      </>}
      <label className="block">Attention backend<input className="block bg-gray-800 p-2" value={params.attention_type} onChange={event => update("attention_type", event.target.value)} /></label>
      <button className="rounded bg-blue-600 px-4 py-2 disabled:opacity-50" disabled={!input || !params.model_path.trim()}
        onClick={() => { if (input) { addToQueue({ type: "iris_downstream", panel: "iris_downstream", prompt: `Iris ${params.task}`, params: { ...params, model_path: params.model_path.trim() }, inputImage: input }); setError(null); } }}>Add to queue</button>
      {active && <button className="ml-2 rounded bg-red-700 px-4 py-2 disabled:opacity-50" disabled={cancelling} onClick={async () => {
        setCancelling(true);
        try { await cancelGeneration(); } catch (reason) { setError(String(reason)); setCancelling(false); }
      }}>{cancelling ? "Cancelling…" : "Cancel current Iris operation"}</button>}
      {progress && <p>{progress.message} ({progress.step}/{progress.totalSteps})</p>}
      {(error || failed?.error) && <p role="alert" className="text-red-400">{error ?? failed?.error}</p>}
      <GenerationQueue />
    </div>
    <div className="space-y-3">
      {output && <>
        <img src={output.url} alt="Iris result" className="max-h-[75vh] w-full object-contain" />
        <p>{output.info?.width} × {output.info?.height}</p>
        <a className="text-blue-400" href={output.url} download>Download image</a>
        {typeof output.info?.depthImageId === "number" && <a className="ml-4 text-blue-400" href={irisDepthDownloadUrl(output.info.depthImageId)} download>Download raw depth (.npy)</a>}
        {output.warnings?.map((warning, index) => <p key={index} className="text-yellow-400">{warning}</p>)}
      </>}
    </div>
  </div>;
}
