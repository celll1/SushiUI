"use client";

import type { TrainingRunCreateRequest } from "@/utils/api";

type Key = Extract<keyof TrainingRunCreateRequest, `hf_upload_${string}`>;
interface Props {
  params: TrainingRunCreateRequest;
  defaults: Partial<TrainingRunCreateRequest> | null;
  onChange: <K extends keyof TrainingRunCreateRequest>(key: K, value: TrainingRunCreateRequest[K]) => void;
}

export default function HubUploadOptions({ params, defaults, onChange }: Props) {
  const value = (key: Key) => params[key] ?? defaults?.[key];
  const enabled = value("hf_upload_enabled") === true;
  const input = "w-full rounded border border-gray-600 bg-gray-800 px-2 py-1.5 text-sm";
  const numbers = [
    ["hf_upload_keep_last", "Remote checkpoints to retain", 1, 10000],
    ["hf_upload_max_retries", "Retries after first attempt", 0, 10],
    ["hf_upload_retry_cooldown_seconds", "Initial retry cooldown (seconds)", 1, 86400],
  ] as const;
  return <fieldset className="col-span-full rounded border border-gray-700 p-3 space-y-3" disabled={!defaults}>
    <legend className="px-1 text-sm font-medium">Hugging Face checkpoint uploads</legend>
    <label className="flex items-center gap-2 text-sm">
      <input type="checkbox" checked={enabled} onChange={e => onChange("hf_upload_enabled", e.target.checked)} />
      Upload saved models asynchronously
    </label>
    {enabled && <>
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        <label className="text-xs text-gray-400">Account / organization (required for uploads)
          <input className={input} value={String(value("hf_upload_account") ?? "")} autoComplete="off"
            onChange={e => onChange("hf_upload_account", e.target.value)} placeholder="account or organization" />
        </label>
        <label className="text-xs text-gray-400">Repository name
          <input className={input} value={String(value("hf_upload_repo_name") ?? "")} autoComplete="off"
            onChange={e => onChange("hf_upload_repo_name", e.target.value)} placeholder="Run name when empty" />
        </label>
        {numbers.map(([key, label, min, max]) => <label key={key} className="text-xs text-gray-400">{label}
          <input className={input} type="number" min={min} max={max} step={1} value={value(key) === undefined ? "" : Number(value(key))}
            onChange={e => { const n = e.currentTarget.valueAsNumber; if (Number.isInteger(n) && n >= min && (max === undefined || n <= max)) onChange(key, n); }} />
        </label>)}
        <label className="text-xs text-gray-400">Gating for a new repository
          <select className={input} value={String(value("hf_upload_gated"))}
            onChange={e => onChange("hf_upload_gated", e.target.value as "off" | "auto" | "manual")}>
            <option value="off">Off</option><option value="auto">Automatic approval</option><option value="manual">Manual approval</option>
          </select>
        </label>
      </div>
      <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={value("hf_upload_private") === true}
        onChange={e => onChange("hf_upload_private", e.target.checked)} /> Create new repositories as private</label>
      <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={value("hf_upload_squash_history") === true}
        onChange={e => onChange("hf_upload_squash_history", e.target.checked)} /> Compact history and reclaim obsolete LFS objects</label>
      {!String(value("hf_upload_account") ?? "").trim() && <p className="text-xs text-yellow-400">No account set: uploads are refused; training continues.</p>}
      <p className="text-xs text-gray-400">Uses your locally configured Hugging Face token. Each checkpoint gets a subdirectory, even when retaining one. Network work runs separately; pending work keeps the newest checkpoint. Only model artifacts are uploaded.</p>
      <p className="text-xs text-gray-400">Public/private and gating apply only when creating a repository. Existing settings stay as they are. History compaction permanently replaces dedicated main history and requires no other branches, tags or pull-request refs. Recorded obsolete LFS objects are deleted only after retained hashes are verified; unknown objects are preserved. Storage accounting can take up to 36 hours. Without compaction, old models remain in history and LFS storage.</p>
    </>}
  </fieldset>;
}
