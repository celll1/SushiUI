"use client";

import { useEffect, useRef, useState } from "react";
import { cancelDepthConversion, getDepthConversionSchema, getDepthConversionStatus,
  previewDepthConversion, startDepthConversion } from "@/utils/api";
import type { DepthConversionJob, DepthPlan, DepthSettings } from "@/utils/api";

const active = (job: DepthConversionJob | null) => !!job && ["queued", "running", "cancelling"].includes(job.state);
const message = (error: unknown) => {
  const detail = (error as { response?: { data?: { detail?: unknown } } })?.response?.data?.detail;
  return typeof detail === "string" ? detail : Array.isArray(detail) ? JSON.stringify(detail)
    : error instanceof Error ? error.message : "Depth conversion failed";
};
const samePath = (a?: string, b?: string) => !!a && !!b && a.replace(/\\/g,"/").toLowerCase() === b.replace(/\\/g,"/").toLowerCase();

export default function DepthConversionPanel({ modelPath, architecture, onUse }: {
  modelPath: string; architecture: string; onUse?: (path: string) => void | Promise<void>;
}) {
  const [supported,setSupported] = useState(false);
  const [settings,setSettings] = useState("");
  const [name,setName] = useState("");
  const [plan,setPlan] = useState<DepthPlan | null>(null);
  const [job,setJob] = useState<DepthConversionJob | null>(null);
  const [error,setError] = useState<string | null>(null);
  const [pending,setPending] = useState(false);
  const version = useRef(0), mounted = useRef(true), action = useRef(false);
  useEffect(() => {
    let cancelled = false;
    mounted.current = true; version.current++; setPlan(null); setError(null); setSupported(false); setPending(false);
    getDepthConversionSchema().then(value => {
      if (!cancelled) { setSupported(value.architectures.includes(architecture)); setSettings(JSON.stringify(value.defaults,null,2)); }
    }).catch(failure => { if (!cancelled) setError(message(failure)); });
    return () => { cancelled=true; mounted.current=false; version.current++; };
  },[architecture,modelPath]);
  useEffect(() => {
    if (!supported) return;
    let cancelled=false;
    let timer: ReturnType<typeof setTimeout>;
    const poll=async () => {
      const stamp=version.current;
      try {
        const value=await getDepthConversionStatus();
        if (!cancelled && !action.current && stamp===version.current) setJob(value);
        if (!cancelled && active(value)) timer=setTimeout(poll,2000);
      } catch(failure) {
        if (!cancelled) { setError(message(failure)); if (active(job)) timer=setTimeout(poll,2000); }
      }
    };
    void poll();
    return () => { cancelled=true; clearTimeout(timer); };
  },[supported,modelPath,job?.job_id,job?.state]);
  if (!supported) return error ? <p role="alert" className="text-red-400">{error}</p> : null;
  const parse = (): DepthSettings => {
    const value: unknown=JSON.parse(settings);
    if (!value || typeof value!=="object" || Array.isArray(value)) throw new Error("Conversion settings must be an object");
    return value as DepthSettings;
  };
  const perform=async (kind: "preview" | "start" | "cancel" | "use") => {
    if (action.current) return;
    action.current=true; setPending(true); setError(null);
    const stamp=++version.current;
    try {
      if (kind==="preview") {
        const options=parse();
        const value=await previewDepthConversion({model_path:modelPath,remove:options.remove,insert:options.insert,replace:options.replace,phase_regions:options.phase_regions,multiscale_regions:options.multiscale_regions});
        if (mounted.current && stamp===version.current) setPlan(value);
      } else if (kind==="start") {
        const value=await startDepthConversion({...parse(),model_path:modelPath,output_name:name.trim()});
        if (mounted.current && stamp===version.current) setJob(value);
      } else if (kind==="cancel" && job?.job_id) {
        const value=await cancelDepthConversion(job.job_id);
        if (mounted.current && stamp===version.current) setJob(value);
      } else if (kind==="use" && job?.state==="completed" && job.result && samePath(job.model_path,modelPath)) {
        await onUse?.(job.result.model_path);
      }
    } catch(failure) { if (mounted.current && stamp===version.current) setError(message(failure)); }
    finally { action.current=false; if (mounted.current) setPending(false); }
  };
  return <details className="my-3 rounded border border-gray-700 p-3 text-xs">
    <summary className="cursor-pointer">層の追加・削除・演算置換（別モデルへ変換）</summary>
    <p className="my-2 text-gray-400">変換元を生成用モデルとしてロードし、学習を停止してから実行します。
      層番号は変換前の0始まりです。追加は恒等初期化、削除は補償方式を選び、未使用promptで誤差を検査します。
      削除・演算置換は近似変換で、誤差基準を満たした候補だけ保存します。VAEとブロック前後のN/Dは保持します。</p>
    {architecture==="moss_image" && <p className="my-2 text-gray-400">MOSSは新規runのほか、Full学習のoptimizer更新境界からの継続に対応します。resume_optimizerとresume_stateに同じcheckpointのsidecarを指定し、EMAがある場合はresume_emaも指定してください。保存名には元の_step_番号が必要です。継続時の学習設定・所有権は照合されます。Schedule-Freeはtraining-y checkpointと対応するoptimizer/stateで継続します。evaluation-xからの継続はできません。</p>}
    <label className="block">保存名（単一ファイルは .safetensors、Qwen/Ming packageは新しいフォルダ名）
      <input aria-label="Depth conversion output name" value={name} disabled={pending || active(job)}
        className="my-1 block w-full rounded bg-gray-800 p-2" onChange={e=>setName(e.target.value)} />
    </label>
    <label className="block">変換・校正設定
      <textarea aria-label="Depth conversion settings" value={settings} rows={15} disabled={pending || active(job)}
        className="my-1 block w-full rounded bg-gray-800 p-2 font-mono" onChange={e=>{setSettings(e.target.value);setPlan(null);version.current++;}} />
    </label>
    <p className="text-gray-400">remove: 削除番号。insert: before（挿入境界）、donor（同一stageの元層）、count。
      promptsの末尾holdout_prompts件は評価専用です。保存後に実生成の品質も確認してください。</p>
    <p className="my-1 text-gray-400">compensation: neighbor（近傍層調整）、linear_fold（解析的補償を既存MLP重みに統合）、none（補償なし）。
      linear_foldはAnima・Qwen2.1・Krea2に対応し、更新回数・LRの設定を使用しません。</p>
    <p className="my-1 text-gray-400">replace: [{'{"block":12,"kind":"packed_attention","factor":2,"rank":128}'}]。
      kindはpacked_attention（位置別共有FFN＋近似Attention）またはcnn_attention（self-attentionのCNN換装）。
      Anima・Krea2に対応し、時刻・テキスト条件付けと外部N/Dを保持します。初期出力は近似です。
      operator_linearで射影を解析校正し、local/global_updatesで蒸留します。</p>
    <p className="my-1 text-gray-400">phase_regions: {'["middle"]'} は領域内の4位置を保持し、平均側の既存処理とゼロ初期化の差分入力ゲートを引き継ぎます。
      現在はAnimaの独立した2×2領域に対応します。phase_cnn_attentionはpacked各位置に共有CNNを適用します。
      通常層は全N、packed AttentionはN/4を4系列で処理するため、従来の縮小より計算量が増えます。</p>
    <p className="my-1 text-gray-400">multiscale_regions: {'[{"region":"middle","width":256}]'} は低NのDiTと高N・狭幅のResNetを組み合わせます。
      新しい領域にはstart_block/end_blockも指定します。領域の出口まで高N側を全幅へ戻しません。
      既存の縮小領域への追加は初期出力を保持し、新しい縮小は近似です。現在はAnima画像に対応します。</p>
    <p className="my-1 text-gray-400">MOSS phase_regions: Anima/MOSSの独立2x2領域IDを指定し、平均経路を保ったmean/detail状態へ変換します。
      MOSSは2D Parentにも対応し、captionをブロック内で複製・集約します。hidden/FFNはfine gridのコストになり、軽量化ではありません。
      MOSSのreplaceはblock・kind（packed_attention / cnn_attention / phase_cnn_attention）とfactor・rankを指定します。
      operator_linearは出力projectionのridge初期化です。CNNは近似変換で、TREADと参照Styleは併用できません。
      promptsの末尾holdout_prompts件は評価専用です。保存後に実生成の品質も確認してください。</p>
    <p className="my-1 text-gray-400">compensation: neighbor（近傍層調整）、linear_fold（解析的補償を既存MLP重みに統合）、none（補償なし）。
      linear_foldはAnima・Qwen2.1・Krea2・MOSSに対応し、更新回数・LRの設定を使用しません。</p>
    <p className="my-1 text-gray-400">multiscale_regions: {'[{"region":"middle","width":256}]'} は低NのDiTと高N・狭幅のResNetを組み合わせます。
      新しい領域にはstart_block/end_blockも指定します。領域の出口まで高N側を全幅へ戻しません。
      既存の縮小領域への追加は初期出力を保持し、新しい縮小は近似です。Anima画像・MOSSのjoint streamに対応します。</p>
    <div className="my-2 flex flex-wrap gap-3">
      <button type="button" disabled={pending || active(job)} onClick={()=>void perform("preview")}>構造を検証</button>
      <button type="button" disabled={pending || active(job) || !name.trim()} onClick={()=>void perform("start")}>変換を開始</button>
      <button type="button" disabled={pending || !active(job)} onClick={()=>void perform("cancel")}>キャンセル</button>
    </div>
    {plan && <p>{plan.architecture}: {plan.source_count}層 → {plan.target_count}層。削除: {plan.removed.join(", ") || "なし"}</p>}
    {!!plan?.target_operators?.length && <p>Attention operators: {plan.target_operators.map(item => `${item.block}: ${item.kind}`).join(", ")}</p>}
    {plan?.replaced?.map(item=><p key={item.block}>層 {item.block}: {item.kind} / packing {item.factor ?? "既定"} / local rank {item.rank ?? "既定"}</p>)}
    {job && job.state!=="idle" && <p>{samePath(job.model_path,modelPath) ? "このモデル" : "別モデル"}: {job.state} / {job.stage} {job.completed}/{job.total}</p>}
    {job?.error && <p role="alert" className="text-red-400">{job.error}</p>}
    {job?.state==="completed" && job.result && <div className="my-2 break-all">
      <p>{job.result.model_path}</p>
      <details><summary>変換記録と保持誤差</summary><pre className="max-h-64 overflow-auto whitespace-pre-wrap">{JSON.stringify(job.result.record,null,2)}</pre></details>
      {onUse && samePath(job.model_path,modelPath) && <button type="button" disabled={pending} onClick={()=>void perform("use")}>学習のbase modelに選択</button>}
    </div>}
    {error && <p role="alert" className="text-red-400">{error}</p>}
  </details>;
}
