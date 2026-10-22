"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { cancelMossMaterialization, fetchMossMaterializationDefaults, getMossMaterializationStatus, startMossMaterialization } from "@/utils/api";
import type { MossMaterializationRequest, MossMaterializationStatus } from "@/utils/api";
import { mossMaterializationBusy, mossMaterializationDraft, mossMaterializationRequest } from "@/utils/mossMaterialization";
import type { MossMaterializationDraft } from "@/utils/mossMaterialization";
import NumberInput from "../common/NumberInput";

function message(error: unknown): string {
  const detail = (error as { response?: { data?: { detail?: unknown } } } | null)?.response?.data?.detail;
  if (typeof detail === "string") return detail;
  if (detail) return JSON.stringify(detail) || "Materialization request failed";
  return error instanceof Error ? error.message : "Materialization request failed";
}

export default function MossMaterializationControls({ runId, exportBusy, onBusyChange }: {
  runId: number; exportBusy: boolean; onBusyChange: (busy: boolean) => void;
}) {
  const alive = useRef(true);
  const generation = useRef(0);
  const statusSequence = useRef(0);
  const defaultsSequence = useRef(0);
  const uncertain = useRef(false);
  const active = useCallback((epoch: number) => alive.current && generation.current === epoch, []);
  const [defaults, setDefaults] = useState<MossMaterializationRequest | null>(null);
  const [draft, setDraft] = useState<MossMaterializationDraft | null>(null);
  const [status, setStatus] = useState<MossMaterializationStatus | null>(null);
  const [defaultsError, setDefaultsError] = useState("");
  const [statusError, setStatusError] = useState("");
  const [actionError, setActionError] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const loadDefaults = useCallback(async () => {
    const epoch = generation.current, ticket = ++defaultsSequence.current;
    try {
      const value = await fetchMossMaterializationDefaults();
      if (active(epoch) && ticket === defaultsSequence.current) { setDefaults(value); setDraft(mossMaterializationDraft(value)); setDefaultsError(""); }
    } catch (error) { if (active(epoch) && ticket === defaultsSequence.current) setDefaultsError(message(error)); }
  }, [active]);
  const loadStatus = useCallback(async () => {
    const epoch = generation.current, ticket = ++statusSequence.current;
    try {
      const value = await getMossMaterializationStatus(runId);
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
  const busy = submitting || mossMaterializationBusy(status);
  useEffect(() => { onBusyChange(busy); return () => onBusyChange(false); }, [busy, onBusyChange]);
  const parsed = draft ? mossMaterializationRequest(draft) : null;
  const disabled = busy || exportBusy || !defaults || !status;
  const change = (key: keyof MossMaterializationDraft, value: string) => {
    setDraft(previous => previous ? { ...previous, [key]: value } : previous); setActionError("");
  };
  const start = async () => {
    if (disabled || !parsed?.request) return;
    const epoch = generation.current; statusSequence.current++;
    setSubmitting(true); setActionError("");
    try {
      const value = await startMossMaterialization(runId, parsed.request);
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
      const value = await cancelMossMaterialization(runId, jobId);
      if (active(epoch)) { statusSequence.current++; setStatus(value); }
    } catch (error) { if (active(epoch)) { setActionError(message(error)); void loadStatus(); } }
    finally { if (active(epoch)) setCancelling(false); }
  };
  return <section className="space-y-2 rounded border border-gray-700 p-3 text-xs text-gray-300">
    <div className="font-medium">MOSS floating weights · CPU</div>
    <p>Create a separate model for a new Full or FP32 ReLoRA run. ConvRot DiT, frozen FP8 Full complements and packed bundled Qwen projections become decoded FP32 weights. U-Net, refiner and VAE payloads retain their stored values. Source checkpoints and optimizer files are preserved.</p>
    <p>Optimized ConvRot kernel execution changes to decoded-weight linear math. Outputs can change. Start with fresh optimizer and run state; the result records source hashes and the execution change. External Qwen remains external. FP8 function hashes and ownership are validated. Schedule-Free selects the verified published evaluation weights (x) for a fresh base. Training weights (y), evaluation weights and their manifest remain intact; optimizer and run state start fresh.</p>
    {draft && defaults ? <fieldset disabled={disabled} className="grid grid-cols-1 gap-2 sm:grid-cols-2">
      <label>Checkpoint filename (blank: latest complete)
        <input aria-label="Materialization checkpoint" value={draft.checkpoint} onChange={event => change("checkpoint", event.target.value)} className="mt-1 w-full rounded bg-gray-800 p-1.5" />
      </label>
      <label>CPU threads
        <NumberInput label="Materialization CPU threads" value={Number(draft.threads)} defaultValue={defaults.cpu_threads}
          min={1} max={64} step={1} parse="int" disabled={disabled} onCommit={value => change("threads", String(value))} className="mt-1 w-full" />
      </label>
    </fieldset> : <p>Loading defaults…</p>}
    {parsed?.error && <p role="alert" className="text-yellow-300">{parsed.error}</p>}
    {(defaultsError || statusError || actionError) && <div role="alert" className="text-red-300">
      {actionError || defaultsError || statusError}
      <button type="button" className="ml-2 underline" onClick={() => { if (!defaults) void loadDefaults(); void loadStatus(); }}>Retry status/defaults</button>
    </div>}
    <div className="flex items-center gap-3">
      <button type="button" disabled={disabled || !parsed?.request} onClick={() => void start()} className="rounded bg-blue-700 px-3 py-1.5 disabled:opacity-50">{submitting ? "Creating…" : "Create floating model"}</button>
      <button type="button" disabled={!busy || submitting || cancelling || !status?.job_id || ["completed", "cancelled", "failed"].includes(status.state)} onClick={() => void cancel()} className="rounded bg-gray-700 px-3 py-1.5 disabled:opacity-50">{cancelling ? "Requesting cancellation…" : "Cancel conversion"}</button>
      <span role="status" aria-live="polite">Conversion: {status?.state ?? "loading"}{status?.phase ? ` · ${status.phase.replaceAll("_", " ")}` : ""}
        {typeof status?.current === "number" && typeof status?.total === "number" ? ` ${status.current}/${status.total}` : ""}
        {status?.state === "completed" && status.process_live ? " · worker finishing" : ""}</span>
    </div>
    {status?.source && <p>Source: {status.source}</p>}
    {status?.error && <p className="text-red-300">{status.error}</p>}
    {status?.path && <p className="break-all">Model: <code>{status.path}</code></p>}
  </section>;
}
