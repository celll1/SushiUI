"use client";

import { useEffect, useRef, useState } from "react";
import api, { fetchUpscalerModels, listDatasets, type Dataset } from "@/utils/api";
import { trainingRequestError } from "./trainingRequestError";

interface Options { steps: number; learning_rate: number; seed: number; initial_model: string | null }
interface Run { status: string; run_id?: string; step?: number; steps?: number; loss?: number;
  images?: number; unreadable?: number; model?: string; error?: string }
const inputClass = "rounded border border-gray-700 bg-gray-900 p-2";

export default function UpscalerTraining() {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [selected, setSelected] = useState<number[]>([]);
  const [models, setModels] = useState<string[]>([]);
  const [options, setOptions] = useState<Options | null>(null);
  const [run, setRun] = useState<Run>();
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);
  const sequence = useRef(0);
  const active = !!run && ["starting", "running", "stopping"].includes(run.status);

  useEffect(() => {
    let live = true;
    Promise.all([listDatasets(), api.get<Options>("/schema/upscaler-training-defaults"), fetchUpscalerModels()])
      .then(([ds, defaults, weights]) => {
        if (!live) return;
        setDatasets(ds.datasets);
        setOptions(defaults.data);
        setModels(weights.models.map(m => m.name).filter(name => name.endsWith(".edgesr.safetensors")));
      }).catch(e => { if (live) setError(trainingRequestError(e, "Could not load training settings")); });
    return () => { live = false; };
  }, []);

  useEffect(() => {
    let live = true;
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      const revision = sequence.current;
      try {
        const { data } = await api.get<Run>("/upscaler-training/run");
        if (live && revision === sequence.current) {
          setRun(data);
          if (data.model) setModels(prev => Array.from(new Set([...prev, data.model!])));
        }
      } catch (e) { if (live) setError(trainingRequestError(e, "Could not read run status")); }
      if (live) timer = setTimeout(poll, 2000);
    }
    void poll();
    return () => { live = false; clearTimeout(timer); };
  }, []);

  async function submit(stopping: boolean) {
    setPending(true);
    setError("");
    sequence.current++;
    try {
      const result = stopping
        ? await api.post<Run>(`/upscaler-training/run/${run!.run_id}/stop`)
        : await api.post<Run>("/upscaler-training/run", { ...options, dataset_ids: selected });
      setRun(result.data);
    } catch (e) { setError(trainingRequestError(e, "Training request failed")); }
    finally { sequence.current++; setPending(false); }
  }

  return <form className="w-full max-w-3xl space-y-4 overflow-y-auto p-4 text-sm"
    onSubmit={e => { e.preventDefault(); void submit(false); }}>
    <h2 className="text-lg font-semibold">Upscaler Training</h2>
    <fieldset disabled={active || pending} className="space-y-3">
      <legend>Image datasets</legend>
      <div className="grid max-h-56 grid-cols-2 gap-1 overflow-y-auto">
        {datasets.map(ds => <label key={ds.id} className="flex items-center gap-2">
          <input type="checkbox" checked={selected.includes(ds.id)}
            onChange={e => setSelected(e.target.checked ? [...selected, ds.id] : selected.filter(id => id !== ds.id))} />
          {ds.name}</label>)}
      </div>
      {options && <>
        <label className="flex flex-col gap-1">Initial model
          <select className={inputClass} value={options.initial_model ?? ""}
            onChange={e => setOptions({...options, initial_model: e.target.value || null})}>
            <option value="">Train from scratch</option>
            {models.map(name => <option key={name}>{name}</option>)}
          </select></label>
        <div className="grid grid-cols-3 gap-2">
          {(["steps", "learning_rate", "seed"] as const).map(key => <label key={key} className="flex flex-col gap-1">
            {{steps:"Steps", learning_rate:"Learning rate", seed:"Seed"}[key]}
            <input className={inputClass} type="number" required min={key === "seed" ? 0 : key === "steps" ? 1 : undefined}
              max={{steps:100000, learning_rate:0.01, seed:2147483647}[key]} step={key === "learning_rate" ? "any" : 1}
              value={Number.isFinite(options[key]) ? options[key] : ""}
              onChange={e => setOptions({...options, [key]: e.target.valueAsNumber})} /></label>)}
        </div>
      </>}
      <button type="submit" className="rounded bg-violet-600 px-3 py-2 disabled:opacity-50"
        disabled={!options || !run || !selected.length || active || pending}>Train Edge SR</button>
    </fieldset>
    {run && run.status !== "idle" && <section className="space-y-2" aria-live="polite">
      <p>{run.status} · Step {run.step ?? 0} / {run.steps}
        {run.loss != null && ` · Loss ${run.loss.toFixed(5)}`}
        {run.images != null && ` · ${run.images} image reads · ${run.unreadable} unreadable`}</p>
      {active && <button type="button" className={inputClass} disabled={pending || run.status === "stopping"}
        onClick={() => void submit(true)}>Stop training</button>}
      {run.model && <p>Available in Upscale → Edge SR: {run.model}</p>}
      {run.error && <p role="alert">{run.error}</p>}
    </section>}
    {error && <p role="alert" className="text-red-400">{error}</p>}
  </form>;
}
