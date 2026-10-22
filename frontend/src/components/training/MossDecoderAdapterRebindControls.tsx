"use client";

import { mossJobPathsUseRun } from "./mossOfflineJobPaths";

import { useCallback, useEffect, useRef, useState } from "react";
import { cancelMossDecoderAdapterRebind, getMossDecoderAdapterRebindStatus, getMossDecoderRebindStatus, listTrainingCheckpoints, startMossDecoderAdapterRebind } from "@/utils/api";
import type { MossDecoderAdapterRebindJob, MossDecoderAdapterRebindRequest, MossDecoderRebindJob, TrainingCheckpointEntry } from "@/utils/api";

const running = (job: MossDecoderAdapterRebindJob | null) => !!job && ["queued", "running", "cancelling", "unknown"].includes(job.state);
function message(error: unknown): string {
  const detail = (error as { response?: { data?: { detail?: unknown } } })?.response?.data?.detail;
  if (typeof detail === "string") return detail;
  if (detail) return JSON.stringify(detail) || "Request failed";
  return error instanceof Error ? error.message : "Request failed";
}
const emptyDraft = (): MossDecoderAdapterRebindRequest => ({ source_path: "", target_path: "", adapter_path: "", output_directory: "" });

export function adapterRebindUsesRun(job: MossDecoderAdapterRebindJob | null, directory: string): boolean {
  return mossJobPathsUseRun(job?.request, directory);
}

export default function MossDecoderAdapterRebindControls({ runId, runDirectory, runMethod, exportBusy, onBusyChange }: {
  runId: number; runDirectory: string; runMethod: string; exportBusy: boolean; onBusyChange: (busy: boolean) => void;
}) {
  const alive = useRef(false), epoch = useRef(0), sequence = useRef(0), candidateSequence = useRef(0);
  const action = useRef(false), statusController = useRef<AbortController | null>(null), candidateController = useRef<AbortController | null>(null);
  const active = useCallback((value: number) => alive.current && epoch.current === value, []);
  const [draft, setDraft] = useState<MossDecoderAdapterRebindRequest>(emptyDraft);
  const [status, setStatus] = useState<MossDecoderAdapterRebindJob | null>(null);
  const [statusError, setStatusError] = useState(""), [candidateError, setCandidateError] = useState(""), [actionError, setActionError] = useState("");
  const [pending, setPending] = useState(false), [uncertain, setUncertain] = useState(false);
  const [decoderResult, setDecoderResult] = useState<MossDecoderRebindJob | null>(null);
  const [checkpoints, setCheckpoints] = useState<TrainingCheckpointEntry[]>([]);
  const fullRun = runMethod === "full_finetune";
  const adapterRun = ["lora", "relora", "controlnet"].includes(runMethod);
  const refresh = useCallback(async (force = false) => {
    if (action.current) return;
    if (statusController.current) {
      if (!force) return;
      statusController.current.abort(); statusController.current = null;
    }
    const current = epoch.current, ticket = ++sequence.current, controller = new AbortController();
    statusController.current = controller;
    try {
      const value = await getMossDecoderAdapterRebindStatus(controller.signal);
      if (active(current) && ticket === sequence.current) { setStatus(value); setStatusError(""); setUncertain(false); }
    } catch (error) {
      if (active(current) && !controller.signal.aborted && ticket === sequence.current) setStatusError(message(error));
    } finally { if (statusController.current === controller) statusController.current = null; }
  }, [active]);
  const loadCandidates = useCallback(async () => {
    candidateController.current?.abort();
    const current = epoch.current, ticket = ++candidateSequence.current, controller = new AbortController();
    candidateController.current = controller; setCandidateError("");
    const results = await Promise.allSettled([getMossDecoderRebindStatus(controller.signal), fullRun || adapterRun ? listTrainingCheckpoints(runId, controller.signal) : Promise.resolve([])]);
    if (!active(current) || controller.signal.aborted || ticket !== candidateSequence.current) return;
    const [decoder, sourceResult] = results;
    if (decoder.status === "fulfilled") setDecoderResult(decoder.value);
    if (sourceResult.status === "fulfilled") setCheckpoints(sourceResult.value);
    const errors = results.filter((value): value is PromiseRejectedResult => value.status === "rejected").map(value => message(value.reason));
    setCandidateError(errors.join("; "));
  }, [active, fullRun, adapterRun, runId]);
  useEffect(() => {
    alive.current = true; epoch.current++; action.current = false;
    setDraft(emptyDraft()); setStatus(null); setStatusError(""); setActionError(""); setUncertain(false); setPending(false); setDecoderResult(null); setCheckpoints([]);
    void refresh(); void loadCandidates();
    const timer = setInterval(() => { void refresh(); }, 3000);
    return () => {
      alive.current = false; epoch.current++; clearInterval(timer);
      statusController.current?.abort(); statusController.current = null; candidateController.current?.abort();
    };
  }, [refresh, loadCandidates]);
  const busy = pending || uncertain || !status || !!statusError || running(status);
  const blocksRun = pending || uncertain || !status || !!statusError ||
    (running(status) && (!status?.request ||
      !(["source_path", "target_path", "adapter_path", "output_directory"] as const).every(key => typeof status.request?.[key] === "string" && status.request[key].trim()) ||
      !runDirectory || adapterRebindUsesRun(status, runDirectory)));
  useEffect(() => { onBusyChange(blocksRun); return () => onBusyChange(false); }, [blocksRun, onBusyChange]);
  const change = (key: keyof MossDecoderAdapterRebindRequest, value: string) => { setDraft(previous => ({ ...previous, [key]: value })); setActionError(""); };
  const begin = () => { action.current = true; sequence.current++; statusController.current?.abort(); statusController.current = null; setPending(true); setActionError(""); };
  const finish = (current: number) => { if (active(current)) { action.current = false; setPending(false); void refresh(); } };
  const start = async () => {
    if (busy || exportBusy || action.current) return;
    const request = { source_path: draft.source_path.trim(), target_path: draft.target_path.trim(), adapter_path: draft.adapter_path.trim(), output_directory: draft.output_directory.trim() };
    if (Object.values(request).some(value => !value)) { setActionError("4つのpathを指定してください。"); return; }
    const current = epoch.current; begin();
    try {
      const value = await startMossDecoderAdapterRebind(request);
      if (active(current)) { sequence.current++; setStatus(value); }
    } catch (error) {
      if (active(current)) { setActionError(message(error)); if (!(error as { response?: unknown })?.response) setUncertain(true); }
    } finally { finish(current); }
  };
  const cancel = async () => {
    if (!status?.job_id || !running(status) || status.state === "cancelling" || status.state === "unknown" || pending || statusError || action.current) return;
    const current = epoch.current, id = status.job_id; begin();
    try { const value = await cancelMossDecoderAdapterRebind(id); if (active(current)) { sequence.current++; setStatus(value); } }
    catch (error) { if (active(current)) setActionError(message(error)); }
    finally { finish(current); }
  };
  const complete = !pending && !uncertain && !statusError && status?.state === "completed" && !!status.path;
  const completedPair = decoderResult?.state === "completed" && !!decoderResult.path && !!decoderResult.request?.source_path;
  const useCompletedPair = () => {
    const source = decoderResult?.request?.source_path, target = decoderResult?.path;
    if (busy || exportBusy || action.current || !completedPair || !source || !target) return;
    setDraft(previous => ({ ...previous, source_path: source, target_path: target }));
    setActionError("");
  };
  const phases: Record<string, string> = {
    queued: "待機中", verifying_codec_pair: "VAEを照合中", verifying_shared_pair: "共有モデルを照合中",
    validating_source_adapter: "元のadapterを確認中", validating_target_adapter: "変換結果を確認中",
    completed: "完了", cancelled: "取消済み",
  };
  const phase = status?.state === "unknown" ? "状態を確認できません" : phases[status?.phase ?? ""] ?? "処理中";
  return <section className="space-y-2 rounded border border-gray-700 p-3 text-xs text-gray-300" aria-label="MOSS decoder adapter transfer">
    <h3 className="font-medium">decoder更新後のLoRA／Control · CPU</h3>
    <p>元のMOSSモデルとdecoder反映済みモデルを照合し、LoRA／Controlの重みを保持した別ファイルを作成します。生成用の変換です。学習の再開状態やReLoRAの継続用ファイルは移行しません。</p>
    {completedPair && <div className="space-y-1 break-all rounded bg-gray-800 p-2">
      <p>完了したdecoder反映: {decoderResult?.request?.source_path} → {decoderResult?.path}</p>
      <button type="button" disabled={busy || exportBusy} onClick={useCompletedPair} className="rounded bg-gray-700 px-3 py-1.5 disabled:opacity-40">このモデルの組を使う</button>
    </div>}
    <fieldset disabled={busy || exportBusy} className="grid gap-2 sm:grid-cols-2">
      <label>元のMOSSモデル
        {fullRun && <select aria-label="Adapter source checkpoint" className="mt-1 w-full rounded bg-gray-800 p-1.5" value={checkpoints.some(value => (value.evaluation?.path || value.path) === draft.source_path) ? draft.source_path : ""} onChange={event => change("source_path", event.target.value)}>
          <option value="">このrunのFull checkpointから選択</option>
          {checkpoints.map(value => <option key={value.path} value={value.evaluation?.path || value.path}>{value.filename}{value.evaluation ? " · SF evaluation-x" : ""}</option>)}
        </select>}
        <input aria-label="Adapter source model path" className="mt-1 w-full rounded bg-gray-800 p-1.5" value={draft.source_path} onChange={event => change("source_path", event.target.value)} placeholder="Full/component .safetensors / index.json" />
      </label>
      <label>decoder反映済みMOSSモデル
        <input aria-label="Adapter target model path" className="mt-1 w-full rounded bg-gray-800 p-1.5" value={draft.target_path} onChange={event => change("target_path", event.target.value)} placeholder="decoder反映で作成したFull / index.json" />
      </label>
      <label>元のLoRA／Control
        {adapterRun && <select aria-label="Adapter checkpoint" className="mt-1 w-full rounded bg-gray-800 p-1.5" value={checkpoints.some(value => (value.evaluation?.path || value.path) === draft.adapter_path) ? draft.adapter_path : ""} onChange={event => change("adapter_path", event.target.value)}>
          <option value="">このrunのadapter checkpointから選択</option>
          {checkpoints.map(value => <option key={value.path} value={value.evaluation?.path || value.path}>{value.filename}{value.evaluation ? " · SF evaluation-x" : ""}</option>)}
        </select>}
        <input aria-label="Adapter input path" className="mt-1 w-full rounded bg-gray-800 p-1.5" value={draft.adapter_path} onChange={event => change("adapter_path", event.target.value)} placeholder="LoRA系 / Control .safetensors" />
      </label>
      <label>新しい出力フォルダー
        <input aria-label="Adapter output directory" className="mt-1 w-full rounded bg-gray-800 p-1.5" value={draft.output_directory} onChange={event => change("output_directory", event.target.value)} placeholder="未作成のフォルダー" />
      </label>
    </fieldset>
    <p>元のadapterが参照するモデルを指定してください。SFはevaluation-xを選択します。モデルの一致はbackendで検証します。 凍結refiner付きadapterも、refiner重みが同一のdecoder-only変換先へ移行できます。</p>
    {candidateError && <p role="alert">候補取得: {candidateError}（pathの手入力は利用できます）</p>}
    <div className="flex flex-wrap gap-2">
      <button type="button" disabled={busy || exportBusy || Object.values(draft).some(value => !value.trim())} onClick={() => { void start(); }} className="rounded bg-blue-700 px-3 py-1.5 disabled:opacity-40">新しいadapterを作成</button>
      <button type="button" disabled={pending} onClick={() => { void refresh(true); }} className="rounded bg-gray-700 px-3 py-1.5">状態を更新</button>
      <button type="button" disabled={pending} onClick={() => { void loadCandidates(); }} className="rounded bg-gray-700 px-3 py-1.5">候補を更新</button>
    </div>
    {status && status.state !== "idle" && <div className="space-y-1 rounded bg-gray-800 p-2" role="status">
      {status.recovered && <p>保存されたジョブ状態を復元しました。</p>}
      <p>CPUジョブ（アプリ全体で共有）: {status.state} · {phase} · {status.job_id}</p>
      {status.request && <dl className="break-all"><dt>元のモデル</dt><dd>{status.request.source_path}</dd><dt>decoder反映済みモデル</dt><dd>{status.request.target_path}</dd><dt>元のadapter</dt><dd>{status.request.adapter_path}</dd><dt>出力フォルダー</dt><dd>{status.request.output_directory}</dd></dl>}
      {typeof status.current === "number" && typeof status.total === "number" && <p>{status.current} / {status.total}</p>}
      {status.error && <p role={status.state === "failed" ? "alert" : undefined}>{status.error}</p>}
      {running(status) && <button type="button" disabled={pending || !!statusError || status.state === "cancelling" || status.state === "unknown"} onClick={() => { void cancel(); }} className="rounded bg-red-800 px-3 py-1.5 disabled:opacity-40">このジョブを中止</button>}
    </div>}
    {complete && <label className="block">表示中ジョブの出力adapter（選択してコピーできます）<input aria-label="Rebound MOSS adapter path" readOnly value={status?.path ?? ""} onFocus={event => event.target.select()} className="mt-1 w-full rounded bg-gray-800 p-1.5" /></label>}
    {statusError && <p role="alert">状態取得: {statusError}</p>}
    {uncertain && <p role="alert">送信結果を確認中です。状態取得が成功するまで再送を待機します。</p>}
    {actionError && <p role="alert">{actionError}</p>}
  </section>;
}
