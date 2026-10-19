"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { cancelMossNativeIO, fetchMossNativeIODefaults, getMossNativeIOStatus, startMossNativeIO } from "@/utils/api";
import type { MossNativeIORequest, MossNativeIOStatus } from "@/utils/api";
import { mossNativeIOBusy, mossNativeIODraft, mossNativeIORequest } from "@/utils/mossNativeIO";
import type { MossNativeIODraft } from "@/utils/mossNativeIO";
import NumberInput from "../common/NumberInput";

function message(error: unknown): string {
  const detail = (error as { response?: { data?: { detail?: unknown } } } | null)?.response?.data?.detail;
  if (typeof detail === "string") return detail;
  if (detail) return JSON.stringify(detail) || "Native IO request failed";
  return error instanceof Error ? error.message : "Native IO request failed";
}

export default function MossNativeIOControls({ runId, exportBusy, onBusyChange }: {
  runId: number; exportBusy: boolean; onBusyChange: (busy: boolean) => void;
}) {
  const alive = useRef(true);
  const generation = useRef(0);
  const statusSequence = useRef(0);
  const defaultsSequence = useRef(0);
  const uncertain = useRef(false);
  const active = useCallback((epoch: number) => alive.current && generation.current === epoch, []);
  const [defaults, setDefaults] = useState<MossNativeIORequest | null>(null);
  const [draft, setDraft] = useState<MossNativeIODraft | null>(null);
  const [status, setStatus] = useState<MossNativeIOStatus | null>(null);
  const [defaultsError, setDefaultsError] = useState("");
  const [statusError, setStatusError] = useState("");
  const [actionError, setActionError] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const loadDefaults = useCallback(async () => {
    const epoch = generation.current, ticket = ++defaultsSequence.current;
    try {
      const value = await fetchMossNativeIODefaults();
      if (active(epoch) && ticket === defaultsSequence.current) { setDefaults(value); setDraft(mossNativeIODraft(value)); setDefaultsError(""); }
    } catch (error) { if (active(epoch) && ticket === defaultsSequence.current) setDefaultsError(message(error)); }
  }, [active]);
  const loadStatus = useCallback(async () => {
    const epoch = generation.current, ticket = ++statusSequence.current;
    try {
      const value = await getMossNativeIOStatus(runId);
      if (active(epoch) && ticket === statusSequence.current) {
        setStatus(value); setStatusError("");
        if (uncertain.current) { uncertain.current = false; setActionError(""); }
      }
    } catch (error) { if (active(epoch) && ticket === statusSequence.current) setStatusError(message(error)); }
  }, [runId, active]);
  useEffect(() => {
    alive.current = true; generation.current++; uncertain.current = false;
    setDefaults(null); setDraft(null); setStatus(null); setActionError(""); setDefaultsError(""); setStatusError(""); setSubmitting(false); setCancelling(false);
    void loadDefaults(); void loadStatus();
    const timer = setInterval(() => { void loadStatus(); }, 3000);
    return () => { alive.current = false; generation.current++; clearInterval(timer); };
  }, [loadDefaults, loadStatus]);
  const busy = submitting || mossNativeIOBusy(status);
  useEffect(() => { onBusyChange(busy); return () => onBusyChange(false); }, [busy, onBusyChange]);
  const parsed = draft ? mossNativeIORequest(draft) : null;
  const disabled = busy || exportBusy || !defaults || !status;
  const change = (key: keyof MossNativeIODraft, value: string) => {
    setDraft(previous => previous ? { ...previous, [key]: value } : previous); setActionError("");
  };
  const start = async () => {
    if (disabled || !parsed?.request) return;
    const epoch = generation.current; statusSequence.current++;
    setSubmitting(true); setActionError("");
    try {
      const value = await startMossNativeIO(runId, parsed.request);
      if (active(epoch)) { statusSequence.current++; setStatus(value); }
    } catch (error) {
      if (active(epoch)) {
        setActionError(message(error));
        if (!(error as { response?: unknown } | null)?.response) {
          uncertain.current = true; setStatus({ state: "unknown", process_live: null });
        }
        void loadStatus();
      }
    } finally { if (active(epoch)) setSubmitting(false); }
  };
  const cancel = async () => {
    if (!status?.job_id || submitting || cancelling) return;
    const epoch = generation.current, jobId = status.job_id; statusSequence.current++;
    setCancelling(true); setActionError("");
    try {
      const value = await cancelMossNativeIO(runId, jobId);
      if (active(epoch)) { statusSequence.current++; setStatus(value); }
    } catch (error) { if (active(epoch)) { setActionError(message(error)); void loadStatus(); } }
    finally { if (active(epoch)) setCancelling(false); }
  };
  return <section className="space-y-2 rounded border border-gray-700 p-3 text-xs text-gray-300">
    <div className="font-medium">MOSS codec prediction IO · CPU</div>
    <p>Plain velocity conversion creates a separate model from a spatial or target-channel swap checkpoint. Saved residual/hybrid U-Net and compatible local refiner weights are preserved. Native-grid Parent IO is folded for legacy sources; target-channel Parent fine features are retained. Learned central corrections are folded; remaining spatial/noise corrections are discarded. Preserve-N/D hidden grids are supported when codec strides match the saved Parent topology. Reversible source-grid transport remains unavailable. Parent calibration fits the phase-aware output and requires more CPU memory. Approximate conversion; start a new training run from the result with fresh optimizer state by default. Shared moments can be exported separately and selected explicitly; IO-owner moments and run state stay fresh.</p>
    <p>Clean prediction retains calibrated input/global corrections and saved U-Net topology, fits a clean-latent head, and trains directly on clean latents. It requires a manifest/ridge and a native/plain, spatial or target-channel velocity source without a velocity refiner. Start a new run; an optional shared AdamW/Adafactor moment seed retains unchanged owners, while IO/bridge/global projection moments and RNG/scheduler/EMA/data position stay fresh. Legacy Parent fine inputs retain their full spatial and estimated-noise corrections. Attach a new clean refiner after conversion if needed. Generation uses physical velocity. Fitting does not establish image quality.</p>
    {draft && defaults ? <fieldset disabled={disabled} className="grid grid-cols-1 gap-2 sm:grid-cols-2">
      <label>Output prediction
        <select className="mt-1 w-full rounded bg-gray-800 p-1.5" value={draft.outputPrediction} onChange={e => change("outputPrediction",e.target.value)}>
          <option value="velocity">Plain velocity IO</option><option value="sample">Calibrated clean prediction</option>
        </select>
      </label>
        <label>Optimizer initialization
          <select className="mt-1 w-full rounded bg-gray-800 p-1.5" value={draft.optimizerState} onChange={e => change("optimizerState",e.target.value)}>
            <option value="fresh">Fresh state</option><option value="shared">Export shared AdamW/Adafactor moments</option>
          </select>
        </label>
      <label>Checkpoint filename (blank: latest complete)
        <input aria-label="Native IO checkpoint" value={draft.checkpoint} onChange={event => change("checkpoint", event.target.value)} className="mt-1 w-full rounded bg-gray-800 p-1.5" />
      </label>
      <label>Calibration manifest (required for clean prediction)
        <input aria-label="Native IO manifest" value={draft.manifest} onChange={event => change("manifest", event.target.value)} className="mt-1 w-full rounded bg-gray-800 p-1.5" />
      </label>
      <label>Relative ridge (required with manifest)
        {/* Keep nullable ridge drafts, including blank and partial exponents. */}
        <input aria-label="Native IO calibration ridge" inputMode="decimal" value={draft.ridge}
          onChange={event => change("ridge", event.target.value)} className="mt-1 w-full rounded bg-gray-800 p-1.5" />
      </label>
      <label>CPU threads
        <NumberInput label="Native IO CPU threads" value={Number(draft.threads)} defaultValue={defaults.cpu_threads}
          min={1} max={64} step={1} parse="int" disabled={disabled} onCommit={value => change("threads", String(value))} className="mt-1 w-full" />
      </label>
      <button type="button" disabled={draft.outputPrediction === "sample"} onClick={() => { change("manifest", ""); change("ridge", ""); }} className="text-left text-blue-300">Use central seed only</button>
    </fieldset> : <p>Loading migration defaults…</p>}
    {parsed?.error && <p role="alert" className="text-yellow-300">{parsed.error}</p>}
    {(defaultsError || statusError || actionError) && <div role="alert" className="text-red-300">
      {actionError || defaultsError || statusError}
      <button type="button" className="ml-2 underline" onClick={() => { if (!defaults) void loadDefaults(); void loadStatus(); }}>Retry status/defaults</button>
    </div>}
    <div className="flex items-center gap-3">
      <button type="button" disabled={disabled || !parsed?.request} onClick={() => void start()} className="rounded bg-blue-700 px-3 py-1.5 disabled:opacity-50">{submitting ? "Creating…" : "Create IO model"}</button>
      <button type="button" disabled={!busy || submitting || cancelling || !status?.job_id || ["completed", "cancelled", "failed"].includes(status.state)} onClick={() => void cancel()} className="rounded bg-gray-700 px-3 py-1.5 disabled:opacity-50">{cancelling ? "Requesting cancellation…" : "Cancel migration"}</button>
      <span role="status" aria-live="polite">Last migration: {status?.state ?? "loading"}{status?.phase ? ` · ${status.phase.replaceAll("_", " ")}` : ""}
        {typeof status?.current === "number" && typeof status?.total === "number" ? ` ${status.current}/${status.total}` : ""}
        {status?.state === "completed" && status.process_live ? " · worker finishing" : ""}</span>
    </div>
    {status?.optimizer_seed_path && <p>Shared optimizer seed: {status.optimizer_seed_path} · use this path explicitly in a new Full run.</p>}
    {status?.source && <p>Source: {status.source}</p>}
    {status?.error && <p className="text-red-300">{status.error}</p>}
    {status?.path && <p className="break-all">Model: <code>{status.path}</code></p>}
  </section>;
}
