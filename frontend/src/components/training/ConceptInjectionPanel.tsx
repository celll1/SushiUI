"use client";

import { useEffect, useState } from "react";
import InputWithTagSuggestions from "../common/InputWithTagSuggestions";
import {
  ConceptInjectionDanbooruMode, ConceptInjectionMatch, ConceptInjectionSelection, ConceptInjectionState,
  ConceptInjectionStatus,
  getConceptInjections, previewConceptInjection, queueConceptInjection,
} from "@/utils/api";

// Mirrors CONCEPT_INJECTION_DEFAULTS in backend/api/param_defaults.py.
const DEFAULTS = { count: 64, danbooru: "fill" as ConceptInjectionDanbooruMode, danbooru_share: 0.25,
  selection: "least_exposed" as ConceptInjectionSelection, max_count: 4096, max_repeats: 16 };

const STATE_LABELS: Record<ConceptInjectionState, string> = {
  queued: "Queued", accepted: "Accepted", collecting: "Downloading", ready: "Waiting for a seam",
  injected: "Training", done: "Done", rejected: "Rejected", dropped: "Dropped (run stopped)",
};

const inputClass = "bg-gray-800 border border-gray-600 rounded p-1 text-white";

function errorText(error: unknown): string {
  const data = (error as { response?: { data?: { detail?: string; error?: string } } }).response?.data;
  return data?.detail || data?.error || "Request failed";
}

function TagList({ label, tags, onChange }: { label: string; tags: string[]; onChange: (tags: string[]) => void }) {
  const [text, setText] = useState("");
  return (
    <div className="space-y-1">
      <div className="text-gray-300">{label}</div>
      <div className="flex flex-wrap gap-1">
        {tags.map(tag => (
          <span key={tag} className="rounded bg-gray-700 px-2 py-0.5">
            {tag}
            <button type="button" className="ml-1 text-gray-400" aria-label={`Remove ${tag}`}
              onClick={() => onChange(tags.filter(t => t !== tag))}>×</button>
          </span>
        ))}
      </div>
      <InputWithTagSuggestions value={text} onChange={setText} className={`${inputClass} w-full`}
        onTagAdd={tag => { if (!tags.includes(tag)) onChange([...tags, tag]); }} />
    </div>
  );
}

function describe(match?: ConceptInjectionMatch): string {
  if (!match) return "-";
  const base = match.caption_contains ? `caption contains "${match.caption_contains}"` : (match.tags ?? []).join(", ");
  return match.exclude_tags?.length ? `${base} (excluding ${match.exclude_tags.join(", ")})` : base;
}

export function ConceptInjectionPanel({ runId, active }: { runId: number; active: boolean }) {
  const [byCaption, setByCaption] = useState(false);
  const [tags, setTags] = useState<string[]>([]);
  const [excludeTags, setExcludeTags] = useState<string[]>([]);
  const [caption, setCaption] = useState("");
  const [count, setCount] = useState(DEFAULTS.count);
  const [repeats, setRepeats] = useState("");
  const [danbooru, setDanbooru] = useState<ConceptInjectionDanbooruMode>(DEFAULTS.danbooru);
  const [share, setShare] = useState(DEFAULTS.danbooru_share);
  const [selection, setSelection] = useState<ConceptInjectionSelection>(DEFAULTS.selection);
  const [preview, setPreview] = useState<{ total: number } | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [requests, setRequests] = useState<ConceptInjectionStatus[]>([]);

  const refresh = async () => {
    try {
      setRequests((await getConceptInjections(runId)).requests);
    } catch {
      /* keep the last list */
    }
  };
  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, active ? 5000 : 30000);
    return () => clearInterval(timer);
  }, [runId, active]); // eslint-disable-line react-hooks/exhaustive-deps

  const match = (): ConceptInjectionMatch => byCaption
    ? { caption_contains: caption.trim(), exclude_tags: excludeTags }
    : { tags, exclude_tags: excludeTags };
  const ready = byCaption ? caption.trim() !== "" : tags.length > 0;
  const mode = byCaption ? "off" : danbooru;

  const runPreview = async () => {
    try {
      setPreview(await previewConceptInjection(runId, match()));
      setMessage(null);
    } catch (error: unknown) {
      setMessage(errorText(error));
    }
  };
  const submit = async () => {
    try {
      await queueConceptInjection(runId, { match: match(), count, repeats: repeats ? Number(repeats) : null, danbooru: mode, danbooru_share: share, selection });
      setMessage("Queued; it joins training at the next encoder refill");
      refresh();
    } catch (error: unknown) {
      setMessage(errorText(error));
    }
  };

  return (
    <div className="rounded border border-gray-700 p-2 space-y-2 text-xs">
      <div className="font-semibold">Concept injection</div>
      <div className="flex flex-wrap gap-3">
        <label><input type="radio" checked={!byCaption} onChange={() => setByCaption(false)} /> Tags</label>
        <label><input type="radio" checked={byCaption} onChange={() => setByCaption(true)} /> Caption text</label>
      </div>
      {byCaption ? (
        <label className="block">Caption contains
          <input type="text" value={caption} maxLength={256} className={`${inputClass} block w-full`}
            onChange={e => { setCaption(e.target.value); setPreview(null); }} />
        </label>
      ) : (
        <TagList label="Tags (all required)" tags={tags} onChange={v => { setTags(v); setPreview(null); }} />
      )}
      <TagList label="Exclude tags" tags={excludeTags} onChange={v => { setExcludeTags(v); setPreview(null); }} />
      <div className="flex flex-wrap items-end gap-3">
        <label>Images
          <input type="number" min={1} max={DEFAULTS.max_count} value={count} className={`${inputClass} block w-24`}
            onChange={e => setCount(Math.max(1, Math.min(DEFAULTS.max_count, Number(e.target.value) || 1)))} />
        </label>
        <label>Repeats per image
          <input type="number" min={1} max={DEFAULTS.max_repeats} value={repeats} placeholder="Concept setting"
            className={`${inputClass} block w-32`}
            onChange={e => setRepeats(e.target.value === "" ? "" :
              String(Math.max(1, Math.min(DEFAULTS.max_repeats, Math.trunc(Number(e.target.value)) || 1))))} />
        </label>
        <label>Danbooru
          <select value={mode} disabled={byCaption} className={`${inputClass} block`}
            onChange={e => setDanbooru(e.target.value as ConceptInjectionDanbooruMode)}>
            <option value="off">Off (datasets only)</option>
            <option value="fill">Fill the dataset shortfall</option>
            <option value="mix">Mix a fixed share</option>
          </select>
        </label>
        {mode === "mix" && (
          <label>Danbooru share
            <input type="number" min={0} max={1} step={0.05} value={share} className={`${inputClass} block w-20`}
              onChange={e => setShare(Math.max(0, Math.min(1, Number(e.target.value) || 0)))} />
          </label>
        )}
        <label>Dataset selection
          <select value={selection} className={`${inputClass} block`}
            onChange={e => setSelection(e.target.value as ConceptInjectionSelection)}>
            <option value="least_exposed">Least trained first</option>
            <option value="random">Random</option>
          </select>
        </label>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <button type="button" className="rounded bg-gray-700 px-2 py-1 disabled:opacity-50" disabled={!ready}
          onClick={runPreview}>Count dataset matches</button>
        <button type="button" className="rounded bg-blue-700 px-2 py-1 disabled:opacity-50"
          disabled={!ready || !active} onClick={submit}>Inject</button>
        {preview && <span className="text-gray-300">{preview.total.toLocaleString()} dataset image(s) match (stored captions)</span>}
        {!active && <span className="text-gray-400">Injection needs a running run</span>}
        {message && <span className="text-gray-400">{message}</span>}
      </div>
      {requests.length > 0 && (
        <div className="max-h-64 overflow-auto">
          <table className="w-full text-left">
            <thead><tr className="text-gray-400">
              <th>Match</th><th>State</th><th>Dataset</th><th>Danbooru</th><th>Shortfall</th>
              <th>Into vacancies</th><th>New batches</th><th>Trained exposures</th>
            </tr></thead>
            <tbody>
              {requests.map(row => (
                <tr key={row.request_id} title={row.reason ?? undefined}>
                  <td>{describe(row.request?.match)}</td>
                  <td>{STATE_LABELS[row.state] ?? row.state}{row.reason ? ` · ${row.reason}` : ""}</td>
                  <td>{row.dataset_images ?? "-"}</td><td>{row.danbooru_images ?? "-"}</td><td>{row.shortfall ?? "-"}</td>
                  <td>{row.vacancy_samples ?? "-"}</td><td>{row.new_batches ?? "-"}</td>
                  <td>{row.injected_samples !== undefined ? `${row.trained_samples ?? 0} / ${row.injected_samples}` : "-"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
