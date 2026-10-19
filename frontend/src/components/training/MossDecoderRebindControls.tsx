"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { cancelMossDecoderRebind, fetchVaes, getMossDecoderRebindStatus, listTrainingCheckpoints, startMossDecoderRebind } from "@/utils/api";
import type { MossDecoderRebindJob, MossDecoderRebindRequest, TrainingCheckpointEntry, VaeEntry } from "@/utils/api";

const running = (job: MossDecoderRebindJob | null) => !!job && ["queued", "running", "cancelling"].includes(job.state);
function message(error: unknown): string {
  const detail = (error as { response?: { data?: { detail?: unknown } } })?.response?.data?.detail;
  if (typeof detail === "string") return detail;
  if (detail) return JSON.stringify(detail) || "Request failed";
  return error instanceof Error ? error.message : "Request failed";
}
const emptyDraft = (): MossDecoderRebindRequest => ({ source_path: "", vae_path: "", output_directory: "" });

export function rebindUsesRun(job: MossDecoderRebindJob | null, directory: string): boolean {
  if (!job?.request || !directory?.trim()) return false;
  let root = directory.trim().replace(/\\/g, "/").replace(/\/+$/, "");
  const windows = /^[a-z]:/i.test(root) || root.startsWith("//");
  if (windows) root = root.toLowerCase();
  return Object.values(job.request).some(value => {
    let path = value.replace(/\\/g, "/").replace(/\/+$/, "");
    if (windows) path = path.toLowerCase();
    return path === root || path.startsWith(root + "/");
  });
}

export default function MossDecoderRebindControls({ runId, runDirectory, fullRun, exportBusy, onBusyChange }: {
  runId: number; runDirectory: string; fullRun: boolean; exportBusy: boolean; onBusyChange: (busy: boolean) => void;
}) {
  const alive = useRef(false), epoch = useRef(0), sequence = useRef(0), candidateSequence = useRef(0);
  const action = useRef(false), statusController = useRef<AbortController | null>(null), candidateController = useRef<AbortController | null>(null);
  const active = useCallback((value: number) => alive.current && epoch.current === value, []);
  const [draft, setDraft] = useState<MossDecoderRebindRequest>(emptyDraft);
  const [status, setStatus] = useState<MossDecoderRebindJob | null>(null);
  const [statusError, setStatusError] = useState(""), [candidateError, setCandidateError] = useState(""), [actionError, setActionError] = useState("");
  const [pending, setPending] = useState(false), [uncertain, setUncertain] = useState(false);
  const [vaes, setVaes] = useState<VaeEntry[]>([]), [checkpoints, setCheckpoints] = useState<TrainingCheckpointEntry[]>([]);
  const refresh = useCallback(async (force = false) => {
    if (action.current) return;
    if (statusController.current) {
      if (!force) return;
      statusController.current.abort(); statusController.current = null;
    }
    const current = epoch.current, ticket = ++sequence.current, controller = new AbortController();
    statusController.current = controller;
    try {
      const value = await getMossDecoderRebindStatus(controller.signal);
      if (active(current) && ticket === sequence.current) { setStatus(value); setStatusError(""); setUncertain(false); }
    } catch (error) {
      if (active(current) && !controller.signal.aborted && ticket === sequence.current) setStatusError(message(error));
    } finally { if (statusController.current === controller) statusController.current = null; }
  }, [active]);
  const loadCandidates = useCallback(async () => {
    candidateController.current?.abort();
    const current = epoch.current, ticket = ++candidateSequence.current, controller = new AbortController();
    candidateController.current = controller; setCandidateError("");
    const results = await Promise.allSettled([fetchVaes(controller.signal), fullRun ? listTrainingCheckpoints(runId, controller.signal) : Promise.resolve([])]);
    if (!active(current) || controller.signal.aborted || ticket !== candidateSequence.current) return;
    const [vaeResult, sourceResult] = results;
    if (vaeResult.status === "fulfilled") setVaes(vaeResult.value.vaes.filter(value => value.training?.encoder_trained === false));
    if (sourceResult.status === "fulfilled") setCheckpoints(sourceResult.value);
    const errors = results.filter((value): value is PromiseRejectedResult => value.status === "rejected").map(value => message(value.reason));
    setCandidateError(errors.join("; "));
  }, [active, fullRun, runId]);
  useEffect(() => {
    alive.current = true; epoch.current++; action.current = false;
    setDraft(emptyDraft()); setStatus(null); setStatusError(""); setActionError(""); setUncertain(false); setPending(false); setVaes([]); setCheckpoints([]);
    void refresh(); void loadCandidates();
    const timer = setInterval(() => { void refresh(); }, 3000);
    return () => {
      alive.current = false; epoch.current++; clearInterval(timer);
      statusController.current?.abort(); statusController.current = null; candidateController.current?.abort();
    };
  }, [refresh, loadCandidates]);
  const busy = pending || uncertain || !status || !!statusError || running(status);
  const blocksRun = pending || uncertain || !status || !!statusError ||
    (running(status) && (!status?.request || !runDirectory || rebindUsesRun(status, runDirectory)));
  useEffect(() => { onBusyChange(blocksRun); return () => onBusyChange(false); }, [blocksRun, onBusyChange]);
  const change = (key: keyof MossDecoderRebindRequest, value: string) => { setDraft(previous => ({ ...previous, [key]: value })); setActionError(""); };
  const begin = () => { action.current = true; sequence.current++; statusController.current?.abort(); statusController.current = null; setPending(true); setActionError(""); };
  const finish = (current: number) => { if (active(current)) { action.current = false; setPending(false); void refresh(); } };
  const start = async () => {
    if (busy || exportBusy || action.current) return;
    const request = { source_path: draft.source_path.trim(), vae_path: draft.vae_path.trim(), output_directory: draft.output_directory.trim() };
    if (Object.values(request).some(value => !value)) { setActionError("3つのpathを指定してください。"); return; }
    const current = epoch.current; begin();
    try {
      const value = await startMossDecoderRebind(request);
      if (active(current)) { sequence.current++; setStatus(value); }
    } catch (error) {
      if (active(current)) { setActionError(message(error)); if (!(error as { response?: unknown })?.response) setUncertain(true); }
    } finally { finish(current); }
  };
  const cancel = async () => {
    if (!status?.job_id || !running(status) || status.state === "cancelling" || pending || statusError || action.current) return;
    const current = epoch.current, id = status.job_id; begin();
    try { const value = await cancelMossDecoderRebind(id); if (active(current)) { sequence.current++; setStatus(value); } }
    catch (error) { if (active(current)) setActionError(message(error)); }
    finally { finish(current); }
  };
  const complete = status?.state === "completed" && !!status.path;
  const phases: Record<string, string> = { codec_proof: "VAEを比較中", copying_shared: "共有モデルをコピー中", verifying: "出力を確認中", completed: "完了", cancelled: "取消済み", queued: "待機中" };
  const phase = phases[status?.phase ?? ""] ?? status?.phase;
  return <section className="space-y-2 rounded border border-gray-700 p-3 text-xs text-gray-300" aria-label="MOSS decoder replacement">
    <h3 className="font-medium">MOSS decoder反映 · CPU</h3>
    <p>学習済みdecoderを反映した新しいMOSS Fullを作成します。encoder・BNが一致するdecoder-only exportが必要です。結果は生成や新規学習の入力に使えます。optimizer/RNGの継続は引き継ぎません。</p>
    <fieldset disabled={busy || exportBusy} className="grid gap-2 sm:grid-cols-2">
      <label>MOSS Full
        {fullRun && <select aria-label="MOSS source checkpoint" className="mt-1 w-full rounded bg-gray-800 p-1.5" value={checkpoints.some(value => (value.evaluation?.path || value.path) === draft.source_path) ? draft.source_path : ""} onChange={event => change("source_path", event.target.value)}>
          <option value="">保存済みcheckpointから選択</option>
          {checkpoints.map(value => <option key={value.path} value={value.evaluation?.path || value.path}>{value.filename}{value.evaluation ? " · SF evaluation-x" : ""}</option>)}
        </select>}
        <input aria-label="MOSS source path" className="mt-1 w-full rounded bg-gray-800 p-1.5" value={draft.source_path} onChange={event => change("source_path", event.target.value)} placeholder="Full .safetensors / index.json" />
      </label>
      <label>VAE decoder export
        <select aria-label="MOSS decoder export" className="mt-1 w-full rounded bg-gray-800 p-1.5" value={vaes.some(value => value.path === draft.vae_path) ? draft.vae_path : ""} onChange={event => change("vae_path", event.target.value)}>
          <option value="">decoder-only exportから選択</option>
          {vaes.map(value => <option key={value.path} value={value.path}>{value.training?.run_id === runId ? "[このrun] " : ""}{value.name}{value.training?.ema_applied === true ? " · EMA" : value.training?.ema_applied === false ? " · live" : " · EMA不明"}</option>)}
        </select>
        <input aria-label="MOSS decoder path" className="mt-1 w-full rounded bg-gray-800 p-1.5" value={draft.vae_path} onChange={event => change("vae_path", event.target.value)} placeholder="外部exportのdirectoryも指定可能" />
      </label>
      <label className="sm:col-span-2">新しい出力directory
        <input aria-label="MOSS decoder output directory" className="mt-1 w-full rounded bg-gray-800 p-1.5" value={draft.output_directory} onChange={event => change("output_directory", event.target.value)} placeholder="未作成のdirectory" />
      </label>
    </fieldset>
    <p>SFはevaluation-xを選択してください。候補一覧はencoder凍結が記録された学習exportを表示します。外部exportの一致検査はbackendで行います。</p>
    {candidateError && <p role="alert">候補取得: {candidateError}（pathの手入力は利用できます）</p>}
    <div className="flex flex-wrap gap-2">
      <button type="button" disabled={busy || exportBusy || Object.values(draft).some(value => !value.trim())} onClick={() => { void start(); }} className="rounded bg-blue-700 px-3 py-1.5 disabled:opacity-40">新しいFullを作成</button>
      <button type="button" disabled={pending} onClick={() => { void refresh(true); }} className="rounded bg-gray-700 px-3 py-1.5">状態を更新</button>
      <button type="button" disabled={pending} onClick={() => { void loadCandidates(); }} className="rounded bg-gray-700 px-3 py-1.5">候補を更新</button>
    </div>
    {status && status.state !== "idle" && <div className="space-y-1 rounded bg-gray-800 p-2" role="status">
      <p>CPUジョブ（アプリ全体で共有）: {status.state} · {phase} · {status.job_id}</p>
      {status.request && <dl className="break-all"><dt>入力Full</dt><dd>{status.request.source_path}</dd><dt>decoder</dt><dd>{status.request.vae_path}</dd><dt>出力directory</dt><dd>{status.request.output_directory}</dd></dl>}
      {typeof status.current === "number" && typeof status.total === "number" && <p>{status.current} / {status.total}</p>}
      {status.error && <p role={status.state === "failed" ? "alert" : undefined}>{status.error}</p>}
      {running(status) && <button type="button" disabled={pending || !!statusError || status.state === "cancelling"} onClick={() => { void cancel(); }} className="rounded bg-red-800 px-3 py-1.5 disabled:opacity-40">このジョブを中止</button>}
    </div>}
    {complete && <label className="block">作成したFull（選択してコピーできます）<input aria-label="Rebound MOSS model path" readOnly value={status?.path ?? ""} onFocus={event => event.target.select()} className="mt-1 w-full rounded bg-gray-800 p-1.5" /></label>}
    {statusError && <p role="alert">状態取得: {statusError}</p>}
    {uncertain && <p role="alert">送信結果を確認中です。状態取得が成功するまで再送を待機します。</p>}
    {actionError && <p role="alert">{actionError}</p>}
  </section>;
}
