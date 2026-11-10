"use client";

import { useEffect, useRef, useState } from "react";
import { getTrainingStatus, retryTrainingUpload, type HubCheckpointUploadStatus } from "@/utils/api";

const uploadPhases = {
  checking_repository: "Checking repository",
  publishing: "Uploading and publishing",
  verifying: "Verifying published checkpoint",
  compacting_history: "Compacting repository history",
  reclaiming_storage: "Reclaiming remote storage",
};

const uploadStates: Record<string, string> = {
  queued: "Queued",
  hashing: "Hashing checkpoint",
  uploading: "Uploading and publishing",
  cooldown: "Waiting to retry",
  completed: "Completed",
  blocked: "Blocked",
  disabled: "Disabled",
};

export function hubUploadInProgress(value: HubCheckpointUploadStatus) {
  const state = value.state ?? "";
  return ["queued", "hashing", "uploading", "cooldown"].includes(state)
    || (value.queued_step !== undefined && state !== "blocked" && state !== "disabled");
}

function formatHashBytes(done: number, total: number) {
  const divisor = total >= 2 ** 30 ? 2 ** 30 : 2 ** 20;
  const unit = divisor === 2 ** 30 ? "GiB" : "MiB";
  return `${(done / divisor).toFixed(2)} / ${(total / divisor).toFixed(2)} ${unit} hashed`;
}

export default function HubUploadStatus({ runId, value, onRefresh }: {
  runId: number; value: HubCheckpointUploadStatus; onRefresh: (value: HubCheckpointUploadStatus) => void;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const request = useRef<AbortController | null>(null);
  const currentRun = useRef(runId);
  currentRun.current = runId;
  useEffect(() => {
    setBusy(false); setError(null);
    return () => { request.current?.abort(); request.current = null; };
  }, [runId]);
  const refresh = async (retry: boolean) => {
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    const active = () => request.current === controller && !controller.signal.aborted && currentRun.current === runId;
    setBusy(true); setError(null);
    try {
      if (retry) await retryTrainingUpload(runId);
      if (!active()) return;
      const status = await getTrainingStatus(runId, controller.signal);
      if (active()) onRefresh(status.hf_upload ?? {});
    } catch { if (active()) setError("Could not refresh Hub upload status."); }
    finally { if (active()) setBusy(false); }
  };
  if (!value.state) return null;
  const { state, phase, bytes_hashed, bytes_total } = value;
  const label = (state === "uploading" && phase ? uploadPhases[phase] : undefined) ?? uploadStates[state] ?? state;
  const hashing = state === "hashing";
  const measured = hashing && bytes_hashed !== undefined && Number.isFinite(bytes_hashed)
    && bytes_total !== undefined && Number.isFinite(bytes_total) && bytes_total > 0
    ? { done: Math.min(bytes_total, Math.max(0, bytes_hashed)), total: bytes_total } : null;
  const percent = measured ? Math.floor(100 * measured.done / measured.total) : undefined;
  return <div className="rounded border border-gray-700 p-3 text-sm space-y-2">
    <div className="flex flex-wrap items-center gap-3"><strong>Hugging Face upload</strong>
      <span role="status">{label}{value.step !== undefined ? ` · step ${value.step.toLocaleString()}` : ""}
        {value.attempt !== undefined && ` · attempt ${value.attempt}`}
      </span>
      <button disabled={busy} onClick={() => void refresh(false)} className="text-cyan-400 disabled:opacity-50">Refresh</button>
      {value.state === "blocked" && <button disabled={busy} onClick={() => void refresh(true)} className="text-cyan-400 disabled:opacity-50">Retry upload</button>}
    </div>
    {(hashing || state === "uploading") && (
      <div className="space-y-1">
        <div className="h-2 w-full rounded-full bg-gray-700" role="progressbar"
          aria-label={`Hugging Face upload: ${label}`} aria-valuenow={percent}>
          <div className={`h-2 rounded-full bg-cyan-500 ${percent === undefined ? "w-1/3 motion-safe:animate-pulse" : ""}`}
            style={percent === undefined ? undefined : { width: `${percent}%` }} />
        </div>
        {measured && <p className="text-xs text-gray-400">{formatHashBytes(measured.done, measured.total)} · {percent}%</p>}
      </div>
    )}
    {value.queued_step !== undefined && value.queued_step !== value.step && (
      <p className="text-xs text-gray-400">Next in queue · step {value.queued_step.toLocaleString()}</p>
    )}
    {value.repo && <a className="text-cyan-400" href={`https://huggingface.co/${value.repo}`} target="_blank" rel="noreferrer">{value.repo}</a>}
    {value.error_code && <p className="text-yellow-400">Upload paused: {value.error_code}. Training continues.</p>}
    {value.next_retry_at && value.state === "cooldown" && <p>Next attempt: {new Date(value.next_retry_at * 1000).toLocaleString()}</p>}
    {value.history_compacted && <p className="text-xs text-gray-400">Remote history compacted; storage accounting can take up to 36 hours.</p>}
    {error && <p className="text-red-400" role="alert">{error}</p>}
  </div>;
}
