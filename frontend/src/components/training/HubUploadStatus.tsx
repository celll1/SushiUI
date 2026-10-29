"use client";

import { useEffect, useRef, useState } from "react";
import { getTrainingStatus, retryTrainingUpload, type HubCheckpointUploadStatus } from "@/utils/api";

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
  return <div className="rounded border border-gray-700 p-3 text-sm space-y-2">
    <div className="flex flex-wrap items-center gap-3"><strong>Hugging Face upload</strong>
      <span>{value.state}{value.step !== undefined ? ` · step ${value.step}` : ""}</span>
      <button disabled={busy} onClick={() => void refresh(false)} className="text-cyan-400 disabled:opacity-50">Refresh</button>
      {value.state === "blocked" && <button disabled={busy} onClick={() => void refresh(true)} className="text-cyan-400 disabled:opacity-50">Retry upload</button>}
    </div>
    {value.repo && <a className="text-cyan-400" href={`https://huggingface.co/${value.repo}`} target="_blank" rel="noreferrer">{value.repo}</a>}
    {value.error_code && <p className="text-yellow-400">Upload paused: {value.error_code}. Training continues.</p>}
    {value.next_retry_at && value.state === "cooldown" && <p>Next attempt: {new Date(value.next_retry_at * 1000).toLocaleString()}</p>}
    {value.history_compacted && <p className="text-xs text-gray-400">Remote history compacted; storage accounting can take up to 36 hours.</p>}
    {error && <p className="text-red-400" role="alert">{error}</p>}
  </div>;
}
