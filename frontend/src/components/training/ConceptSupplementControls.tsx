"use client";

import { useEffect, useState } from "react";
import CaptionProcessingSettings from "../datasets/CaptionProcessingSettings";
import {
  ConceptBatchOrderConfig, ConceptCategory, ConceptSupplementConfig, ConceptSupplementOrder, ConceptSupplementState, ConceptSupplementStatus,
  CaptionProcessingConfig, Dataset,
  SUPPLEMENT_CATEGORIES,
  SupplementRating,
  getConceptSupplementStatus, startConceptSupplementBuild, stopConceptSupplementBuild,
} from "@/utils/api";

const RATINGS: { value: SupplementRating; label: string }[] = [
  { value: "g", label: "general" }, { value: "s", label: "sensitive" },
  { value: "q", label: "questionable" }, { value: "e", label: "explicit" },
];

const STATE_LABELS: Record<ConceptSupplementState, string> = {
  collecting: "Collecting", reached: "Reached", exhausted: "Source exhausted", partial: "Stopped mid-concept",
  cache_full: "Cache cap", unresolved: "Tag lookup failed", rare: "Below min source posts",
};

const inputClass = "block w-full bg-gray-800 border border-gray-600 rounded p-1 text-white";

export function ListInput({ label, value, onCommit }: { label: string; value: string[]; onCommit: (v: string[]) => void }) {
  const [text, setText] = useState(value.join(", "));
  const key = value.join("\u0000");
  useEffect(() => setText(value.join(", ")), [key]); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <label>{label}
      <input className={inputClass} value={text} onChange={e => setText(e.target.value)}
        onBlur={() => onCommit(text.split(",").map(s => s.trim()).filter(Boolean))} />
    </label>
  );
}

export function NumberInput({ label, value, min, step, onChange }: {
  label: string; value: number; min: number; step?: number; onChange: (v: number) => void;
}) {
  return (
    <label>{label}
      <input type="number" min={min} step={step ?? 1} className={inputClass} value={value}
        onChange={e => onChange(Number(e.target.value))} />
    </label>
  );
}

type RefreshKeys = "refresh_mode" | "refresh_gap_batches" | "refresh_samples" | "refresh_window_batches" | "refresh_max_share";
type RefreshSettings = Pick<ConceptBatchOrderConfig, RefreshKeys>;

/** Concept refresh: long-absent concepts get later exposures of the epoch moved forward. */
export function ConceptRefreshSettings({ config, defaults, onChange }: {
  config: Partial<RefreshSettings>; defaults: Partial<RefreshSettings> | undefined; onChange: (patch: Partial<RefreshSettings>) => void;
}) {
  const value = <K extends RefreshKeys>(key: K) => (config[key] ?? defaults?.[key]) as RefreshSettings[K];
  const on = value("refresh_mode") === "on";
  return (
    <div className="rounded border border-gray-700 p-3 space-y-2 text-xs">
      <label className="flex items-center gap-2 text-sm">
        <input type="checkbox" checked={on} onChange={e => onChange({ refresh_mode: e.target.checked ? "on" : "off" })} />
        Refresh long-absent concepts
      </label>
      <p className="text-gray-400">
        When a concept has not appeared for the set number of batches, later exposures of it in the same epoch are moved
        to that point one sample at a time, into a same-bucket batch with room or a new batch. Exposure counts per epoch
        stay the same; moved samples are capped at the set share of the epoch.
      </p>
      {on && (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
          <NumberInput label="Absence before refresh (batches)" value={value("refresh_gap_batches") ?? 50000} min={1}
            onChange={v => onChange({ refresh_gap_batches: v })} />
          <NumberInput label="Samples per refresh" value={value("refresh_samples") ?? 1} min={1}
            onChange={v => onChange({ refresh_samples: v })} />
          <NumberInput label="Search window for room (batches)" value={value("refresh_window_batches") ?? 64} min={1}
            onChange={v => onChange({ refresh_window_batches: v })} />
          <NumberInput label="Cap (share of epoch samples)" value={value("refresh_max_share") ?? 0.01} min={0.001} step={0.001}
            onChange={v => onChange({ refresh_max_share: v })} />
        </div>
      )}
    </div>
  );
}

function SupplementCaptionSettings({ cfg, set, datasets }: {
  cfg: ConceptSupplementConfig; set: (patch: Partial<ConceptSupplementConfig>) => void; datasets: Dataset[];
}) {
  const [open, setOpen] = useState(false);
  const copyable = datasets.filter(ds => ds.caption_processing && Object.keys(ds.caption_processing).length);
  const withoutCaptionTypes = (config: CaptionProcessingConfig): CaptionProcessingConfig => {
    const { caption_types: _captionTypes, ...rest } = config;
    return rest;
  };
  return (
    <div className="space-y-2">
      <button type="button" className="underline" onClick={() => setOpen(v => !v)}>
        {open ? "Hide caption processing" : "Caption processing"}
      </button>
      {open && (
        <div className="space-y-2 rounded border border-gray-700 p-2">
          <p className="text-gray-400">Applied to supplement captions like a dataset&apos;s caption processing; shuffle and
            dropout are drawn again for every exposure. Empty uses the dataset default.</p>
          {copyable.length > 0 && (
            <label className="flex items-center gap-2">
              Copy from dataset
              <select className="bg-gray-800 rounded p-1" value="" aria-label="Copy caption processing from dataset"
                onChange={e => {
                  const source = copyable.find(ds => String(ds.id) === e.target.value);
                  if (source?.caption_processing) set({ caption_processing: withoutCaptionTypes(source.caption_processing) });
                }}>
                <option value="">Select a dataset</option>
                {copyable.map(ds => <option key={ds.id} value={ds.id}>{ds.name}</option>)}
              </select>
            </label>
          )}
          <CaptionProcessingSettings config={cfg.caption_processing ?? {}}
            onChange={next => set({ caption_processing: withoutCaptionTypes(next) })} />
          <label className="flex items-center gap-2">
            Quality tag
            <select className="bg-gray-800 rounded p-1" value={cfg.quality_tag_mode}
              onChange={e => set({ quality_tag_mode: e.target.value as ConceptSupplementConfig["quality_tag_mode"] })}>
              <option value="off">None</option>
              <option value="score">From the Danbooru score</option>
            </select>
          </label>
          {cfg.quality_tag_mode === "score" && (
            <div className="space-y-1">
              <label className="block">
                Score rules, one &quot;min score tag&quot; per line (empty uses the built-in rules)
                <textarea className="mt-1 w-full bg-gray-800 rounded p-1" rows={3} value={cfg.quality_tag_thresholds}
                  onChange={e => set({ quality_tag_thresholds: e.target.value })} />
              </label>
              <label className="flex items-center gap-2">
                <input type="checkbox" checked={cfg.quality_tag_attach_negative}
                  onChange={e => set({ quality_tag_attach_negative: e.target.checked })} />
                Also tag tiers with a negative minimum score
              </label>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

interface SettingsProps {
  settings: Partial<ConceptSupplementConfig> | undefined;
  defaults: ConceptSupplementConfig | undefined;
  category: ConceptCategory;
  runId?: number | null;
  onChange: (next: ConceptSupplementConfig) => void;
  cacheDir: string;
  onCacheDirChange: (value: string) => void;
  datasets?: Dataset[];
}

/** Concept supplement settings, shown inside the concept batch order section. */
export function ConceptSupplementSettings({ settings, defaults, category, runId, onChange, cacheDir, onCacheDirChange, datasets = [] }: SettingsProps) {
  if (!defaults) return null;
  const cfg: ConceptSupplementConfig = { ...defaults, ...settings };
  const set = (patch: Partial<ConceptSupplementConfig>) => onChange({ ...cfg, ...patch });
  if (!SUPPLEMENT_CATEGORIES.includes(category)) {
    return (
      <p className="text-xs text-gray-400">
        Danbooru supplement is unavailable for the {category} category (Danbooru has no such tag category).
        {cfg.enabled && (
          <button type="button" className="ml-2 underline" onClick={() => set({ enabled: false })}>Turn it off</button>
        )}
      </p>
    );
  }
  return (
    <div className="rounded border border-gray-700 p-3 space-y-2 text-xs">
      <label className="flex items-center gap-2 text-sm">
        <input type="checkbox" checked={cfg.enabled} onChange={e => set({ enabled: e.target.checked })} />
        Supplement {category} concepts from Danbooru
      </label>
      <p className="text-gray-400">
        Concepts with fewer than the target number of dataset images are topped up with Danbooru posts, in order of
        Danbooru post count. Posts are recorded in a journal in the run directory; downloaded files are a cache that
        may be deleted and is re-downloaded (md5-checked) when needed. Collected posts enter the running epoch and
        are replaced once trained.
      </p>
      {cfg.enabled && (
        <>
          <div className="grid grid-cols-3 gap-3">
            <NumberInput label="Target images per concept" value={cfg.target_count} min={1}
              onChange={v => set({ target_count: v })} />
            <NumberInput label="Min dataset images to select (0 = include absent)" value={cfg.min_dataset_count} min={0}
              onChange={v => set({ min_dataset_count: v })} />
            <NumberInput label="Min Danbooru posts to select" value={cfg.min_source_posts} min={0}
              onChange={v => set({ min_source_posts: v })} />
            <NumberInput label="Max concepts (0 = all)" value={cfg.max_concepts} min={0}
              onChange={v => set({ max_concepts: v })} />
            <NumberInput label="Pages per concept (200 posts each)" value={cfg.max_pages_per_concept} min={1}
              onChange={v => set({ max_pages_per_concept: v })} />
            <NumberInput label="Cache cap (GB)" value={cfg.max_cache_gb} min={0.1} step={0.1}
              onChange={v => set({ max_cache_gb: v })} />
            <NumberInput label="API interval (s, min 1.4)" value={cfg.api_interval} min={1.4} step={0.1}
              onChange={v => set({ api_interval: v })} />
            <NumberInput label="Download limit (KB/s, 0 = none)" value={cfg.dl_speed_kbps} min={0}
              onChange={v => set({ dl_speed_kbps: v })} />
            <NumberInput label="Refresh pool posts per concept at target" value={cfg.refresh_posts_per_concept} min={0}
              onChange={v => set({ refresh_posts_per_concept: v })} />
            <NumberInput label="Refresh pool share of downloads" value={cfg.refresh_download_share} min={0} step={0.05}
              onChange={v => set({ refresh_download_share: v })} />
            <NumberInput label="Largest supplement share of training samples" value={cfg.stream_share} min={0.01} step={0.05}
              onChange={v => set({ stream_share: v })} />
            <NumberInput label="Posts collected ahead of training" value={cfg.pending_limit} min={1}
              onChange={v => set({ pending_limit: v })} />
          </div>
          <p className="text-gray-400">Collected posts enter the running epoch within this share and leave once trained;
            their concepts are then topped up with unused posts. Trained posts&apos; files are deleted only at the cache cap.</p>
          <p className="text-gray-400">The refresh pool is collected only when refresh of long-absent concepts is on;
            its posts are used only by refresh, never in the batches of their own concept.</p>
          <div className="flex flex-wrap items-center gap-3">
            <span>Ratings</span>
            {RATINGS.map(r => (
              <label key={r.value} className="flex items-center gap-1">
                <input type="checkbox" checked={cfg.ratings.includes(r.value)}
                  onChange={e => {
                    const next = e.target.checked ? [...cfg.ratings, r.value] : cfg.ratings.filter(x => x !== r.value);
                    if (next.length) set({ ratings: RATINGS.map(x => x.value).filter(x => next.includes(x)) });
                  }} />
                {r.label}
              </label>
            ))}
          </div>
          <div className="grid grid-cols-3 gap-3">
            <ListInput label="Always include (comma separated)" value={cfg.manual_concepts}
              onCommit={v => set({ manual_concepts: v })} />
            <ListInput label="Never include (comma separated)" value={cfg.exclude_concepts}
              onCommit={v => set({ exclude_concepts: v })} />
            <ListInput label="Skip posts with tags (comma separated)" value={cfg.exclude_tags}
              onCommit={v => set({ exclude_tags: v })} />
          </div>
          <DanbooruCacheDirInput value={cacheDir} onChange={onCacheDirChange} />
          <SupplementCaptionSettings cfg={cfg} set={set} datasets={datasets} />
          <label className="flex items-center gap-2">
            <input type="checkbox" checked={cfg.build_during_training}
              onChange={e => set({ build_during_training: e.target.checked })} />
            Collect while training runs (network and disk only)
          </label>
          {runId != null && <ConceptSupplementStatusPanel runId={runId} active={false} />}
        </>
      )}
    </div>
  );
}

/** Shared by every feature that keeps Danbooru images on disk (concept supplement, MOSS online sources). */
export function DanbooruCacheDirInput({ value, onChange }: { value: string; onChange: (v: string) => void }) {
  return (
    <label className="block text-xs">Danbooru image cache directory (blank = run directory)
      <input className={inputClass} value={value} onChange={e => onChange(e.target.value)} />
      <span className="text-gray-400">Files there are a cache: missing ones are re-downloaded and checked against the recorded digest.</span>
    </label>
  );
}

function formatBytes(n: number) {
  return n >= 1024 ** 3 ? `${(n / 1024 ** 3).toFixed(2)} GB` : `${(n / 1024 ** 2).toFixed(1)} MB`;
}

/** Journal progress with build / stop controls. Renders nothing for runs without a supplement. */
export function ConceptSupplementStatusPanel({ runId, active }: { runId: number; active: boolean }) {
  const [status, setStatus] = useState<ConceptSupplementStatus | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [showConcepts, setShowConcepts] = useState(false);
  const [order, setOrder] = useState<ConceptSupplementOrder>("latest");
  const [search, setSearch] = useState("");
  const [limit, setLimit] = useState(50);

  const refresh = async () => {
    try {
      setStatus(await getConceptSupplementStatus(runId, { order, limit, q: search.trim() }));
    } catch {
      /* keep the last status */
    }
  };
  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, active ? 10000 : 30000);
    return () => clearInterval(timer);
  }, [runId, active, order, limit, search]); // eslint-disable-line react-hooks/exhaustive-deps

  if (!status || (!status.enabled && status.entries === 0)) return null;
  const run = async (action: () => Promise<unknown>, done: string) => {
    try {
      await action();
      setMessage(done);
      refresh();
    } catch (error: unknown) {
      const detail = (error as { response?: { data?: { detail?: string; error?: string } } }).response?.data;
      setMessage(detail?.detail || detail?.error || "Request failed");
    }
  };
  const builder = status.builder;
  const rows = status.rows ?? [];
  return (
    <div className="rounded border border-gray-700 p-2 space-y-2 text-xs">
      <div className="flex flex-wrap items-center gap-3">
        <span className="font-semibold">Concept supplement</span>
        <span>{status.entries} posts{status.refresh_entries ? ` (${status.refresh_entries} refresh pool)` : ""} · {formatBytes(status.cache_bytes)}
          {status.cache_limit_bytes ? ` of ${formatBytes(status.cache_limit_bytes)}` : ""}</span>
        {status.pending !== undefined && (
          <span className="text-gray-300">Waiting for training: {status.pending} · Trained: {status.trained ?? status.retired ?? 0}
            {status.evicted ? ` (${status.evicted} files deleted)` : ""}</span>
        )}
        {Object.entries(status.concept_states).map(([state, count]) => (
          <span key={state} className="text-gray-300">{STATE_LABELS[state as ConceptSupplementState] ?? state}: {count}</span>
        ))}
      </div>
      <div className="flex flex-wrap items-center gap-2">
        {builder ? (
          <span className="text-gray-300">
            Collecting{builder.concept ? ` ${builder.concept}` : ""}
            {builder.total ? ` (${(builder.index ?? 0) + 1}/${builder.total})` : ""}
            {builder.cooldown ? " · paused by download-speed cooldown" : ""}
            {builder.waiting === "pending_limit" ? " · waiting for training to take collected posts" : ""}
            {builder.waiting === "cache_full" ? " · waiting for trained posts to free the cache" : ""}
            {builder.waiting === "retirements" ? " · every concept at target; waiting for trained posts" : ""}
            {" · "}{builder.owner.split(":")[0]}
          </span>
        ) : <span className="text-gray-400">Not collecting</span>}
        <button type="button" className="rounded bg-gray-700 px-2 py-1 disabled:opacity-50" disabled={!!builder || !status.enabled}
          onClick={() => run(() => startConceptSupplementBuild(runId), "Collection started")}>Collect now</button>
        <button type="button" className="rounded bg-gray-700 px-2 py-1 disabled:opacity-50" disabled={!builder}
          onClick={() => run(() => stopConceptSupplementBuild(runId), "Stop requested")}>Stop</button>
        <button type="button" className="rounded bg-gray-700 px-2 py-1" onClick={() => setShowConcepts(v => !v)}>
          {showConcepts ? "Hide concepts" : `Concepts (${status.total_concepts ?? rows.length})`}
        </button>
        {message && <span className="text-gray-400">{message}</span>}
      </div>
      {showConcepts && (
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <select className="bg-gray-800 rounded p-1" value={order} aria-label="Concept supplement order"
              onChange={e => setOrder(e.target.value as ConceptSupplementOrder)}>
              <option value="latest">Latest first</option>
              <option value="remaining">Largest shortfall</option>
              <option value="collected">Most added</option>
            </select>
            <input type="search" value={search} maxLength={256} placeholder="Search concepts…"
              aria-label="Search concept supplement" className="bg-gray-800 rounded p-1"
              onChange={e => setSearch(e.target.value)} />
            <select className="bg-gray-800 rounded p-1" value={limit} aria-label="Concept supplement rows"
              onChange={e => setLimit(Number(e.target.value))}>
              {[25, 50, 100, 200].map(n => <option key={n} value={n}>{n} rows</option>)}
            </select>
            <span className="text-gray-400">
              {rows.length.toLocaleString()} of {(status.matched_concepts ?? rows.length).toLocaleString()} shown
            </span>
          </div>
          <div className="max-h-64 overflow-auto">
            <table className="w-full text-left">
              <thead><tr className="text-gray-400"><th>Concept</th><th>Dataset</th><th>Added</th><th>Not yet trained</th><th>Refresh pool</th><th>Danbooru posts</th><th>State</th></tr></thead>
              <tbody>
                {rows.map(row => (
                  <tr key={row.name}>
                    <td>{row.name}</td><td>{row.dataset_count ?? "-"}</td><td>{row.collected}</td><td>{row.active ?? "-"}</td><td>{row.refresh_pool ?? 0}</td>
                    <td>{row.source_posts ?? "-"}</td><td>{STATE_LABELS[row.state] ?? row.state}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
