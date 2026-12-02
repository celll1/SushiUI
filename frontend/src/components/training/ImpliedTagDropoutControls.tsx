"use client";

import { useState } from "react";
import {
  ConceptBatchOrderConfig, ImpliedAnchorCategory, ImpliedTagDropoutConfig, ImpliedTagDropoutPreview,
  ImpliedTargetCategory, previewImpliedTagDropout,
} from "@/utils/api";
import { ListInput, NumberInput } from "./ConceptSupplementControls";

const ANCHOR_CATEGORIES: ImpliedAnchorCategory[] = ["Character", "Copyright", "General"];
const TARGET_CATEGORIES: ImpliedTargetCategory[] = ["Character", "Copyright", "General", "Artist", "Meta", "Model"];

function CategoryChecks<T extends string>({ label, options, value, onChange }: {
  label: string; options: T[]; value: T[]; onChange: (v: T[]) => void;
}) {
  return (
    <div>
      <span>{label}</span>
      <div className="flex flex-wrap gap-3 mt-1">
        {options.map(option => (
          <label key={option} className="flex items-center gap-1">
            <input type="checkbox" checked={value.includes(option)}
              onChange={e => onChange(e.target.checked ? [...value, option] : value.filter(v => v !== option))} />
            {option}
          </label>
        ))}
      </div>
    </div>
  );
}

type PreviewSort = "anchor" | "probability" | "share";
const PAGE = 200;

function ImpliedTagDropoutPreviewPanel({ settings, datasetIds, conceptOrder }: {
  settings: ImpliedTagDropoutConfig;
  datasetIds: number[];
  conceptOrder: ConceptBatchOrderConfig | null;
}) {
  const [preview, setPreview] = useState<ImpliedTagDropoutPreview | null>(null);
  const [query, setQuery] = useState("");
  const [sort, setSort] = useState<PreviewSort>("anchor");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = async (options: { recount?: boolean; offset?: number; sortBy?: PreviewSort } = {}) => {
    setLoading(true);
    setError(null);
    try {
      const offset = options.offset ?? 0;
      const result = await previewImpliedTagDropout({
        dataset_ids: datasetIds, settings, concept_batch_order: conceptOrder, query,
        sort: options.sortBy ?? sort, offset, limit: PAGE, recount: options.recount ?? false,
      });
      setPreview(previous => offset > 0 && previous
        ? { ...result, rows: [...previous.rows, ...result.rows] } : result);
    } catch (e: unknown) {
      const detail = (e as { response?: { data?: { detail?: string; error?: string } } }).response?.data;
      setError(detail?.detail ?? detail?.error ?? String(e));
    } finally {
      setLoading(false);
    }
  };

  if (datasetIds.length === 0) {
    return <p className="text-gray-400">Select datasets to preview the table.</p>;
  }
  const num = (value: number, digits = 2) => value.toFixed(digits);
  return (
    <div className="rounded border border-gray-700 p-3 space-y-2">
      <p className="text-gray-400">
        Reads the selected datasets the way a training start does (this takes about as long as that load) and keeps
        the counts, so changing thresholds, strength, caps, categories to drop or excluded tags only rebuilds the table.
        Concept supplement entries are not included.
      </p>
      <div className="flex flex-wrap items-end gap-2">
        <label>Search tag
          <input className="block bg-gray-800 border border-gray-600 rounded p-1 text-white" value={query}
            onChange={e => setQuery(e.target.value)} onKeyDown={e => { if (e.key === "Enter") load(); }} />
        </label>
        <label>Sort
          <select className="block bg-gray-800 border border-gray-600 rounded p-1 text-white" value={sort}
            onChange={e => { const next = e.target.value as PreviewSort; setSort(next); if (preview) load({ sortBy: next }); }}>
            <option value="anchor">Anchor sample count</option>
            <option value="probability">Drop probability</option>
            <option value="share">Share of A in B</option>
          </select>
        </label>
        <button type="button" disabled={loading} className="px-3 py-1 bg-blue-600 hover:bg-blue-700 rounded disabled:opacity-50"
          onClick={() => load()}>{loading ? "Loading..." : "Preview table"}</button>
        <button type="button" disabled={loading} className="px-3 py-1 bg-gray-700 hover:bg-gray-600 rounded disabled:opacity-50"
          onClick={() => load({ recount: true })}>Reload datasets</button>
      </div>
      {error && <p className="text-red-400">{error}</p>}
      {preview && (
        <>
          <p className="text-gray-300">
            {preview.summary.pairs.toLocaleString()} pairs, {preview.summary.anchors.toLocaleString()} anchors
            {preview.summary.general_anchors > 0 && ` (${preview.summary.general_anchors.toLocaleString()} General anchor candidates)`}
            {" "}over {Math.round(preview.summary.samples).toLocaleString()} weighted samples; {preview.total.toLocaleString()} match.
            {" "}Counted {new Date(preview.counted_at).toLocaleString()}.
          </p>
          <div className="max-h-96 overflow-auto">
            <table className="w-full text-left">
              <thead className="sticky top-0 bg-gray-900 text-gray-400">
                <tr>
                  <th className="p-1">Anchor A</th><th className="p-1">Implied tag B</th>
                  <th className="p-1 text-right">A images</th><th className="p-1 text-right">A artists</th>
                  <th className="p-1 text-right">P(B|A)</th><th className="p-1 text-right">Per-artist P(B|A)</th>
                  <th className="p-1 text-right">Lower bound</th>
                  <th className="p-1 text-right">Lift</th><th className="p-1 text-right">P(A|B)</th>
                  <th className="p-1 text-right">Drop probability</th>
                </tr>
              </thead>
              <tbody>
                {preview.rows.map(row => (
                  <tr key={`${row.anchor}|${row.target}`} className="border-t border-gray-800">
                    <td className="p-1">{row.anchor} <span className="text-gray-500">{row.anchor_category}</span></td>
                    <td className="p-1">{row.target} <span className="text-gray-500">{row.target_category}</span></td>
                    <td className="p-1 text-right">{row.anchor_images.toLocaleString()}</td>
                    <td className="p-1 text-right">{row.anchor_artists.toLocaleString()}</td>
                    <td className="p-1 text-right">{num(row.conditional)}</td>
                    <td className="p-1 text-right">{num(row.artist_conditional)}</td>
                    <td className="p-1 text-right">{num(row.conditional_lower)}</td>
                    <td className="p-1 text-right">{num(row.lift, 1)}</td>
                    <td className="p-1 text-right">{num(row.share)}</td>
                    <td className="p-1 text-right">{num(row.probability)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {preview.rows.length < preview.total && (
            <button type="button" disabled={loading} className="px-3 py-1 bg-gray-700 hover:bg-gray-600 rounded disabled:opacity-50"
              onClick={() => load({ offset: preview.rows.length })}>Show more</button>
          )}
        </>
      )}
    </div>
  );
}

/** Run-wide dropout of tags implied by a co-occurring anchor tag (character, copyright, ...). */
export function ImpliedTagDropoutSettings({ settings, defaults, onChange, datasetIds, conceptOrder }: {
  settings: Partial<ImpliedTagDropoutConfig> | undefined;
  defaults: ImpliedTagDropoutConfig | undefined;
  onChange: (next: ImpliedTagDropoutConfig) => void;
  datasetIds: number[];
  conceptOrder: ConceptBatchOrderConfig | null;
}) {
  if (!defaults) return null;
  const cfg: ImpliedTagDropoutConfig = { ...defaults, ...settings };
  const set = (patch: Partial<ImpliedTagDropoutConfig>) => onChange({ ...cfg, ...patch });
  return (
    <div className="space-y-2 text-xs">
      <label className="flex items-center gap-2 text-sm">
        <input type="checkbox" checked={cfg.enabled} onChange={e => set({ enabled: e.target.checked })} />
        Drop tags implied by an anchor tag
      </label>
      <p className="text-gray-400">
        Co-occurrence is counted over all datasets of the run. When tag B appears with anchor A in at least the
        minimum share of A&apos;s samples, and B is at least the lift multiple more frequent with A than overall, B is
        dropped from captions that still contain A with a probability that rises from 0 at the minimum share to the
        strength at 100%. The share used for the probability is the lower confidence bound over A&apos;s artists
        (or images), so anchors with few artists get less dropout and tags from one artist&apos;s habits are kept.
        Images without an artist tag count as one artist per dataset. Anchors rank Character &gt; Copyright &gt; General; only lower-ranked tags are dropped.
        Rating, Quality and person-count tags are kept. The table is saved in the run directory and reused until
        these settings or dataset tags change. With the concept supplement, anchors below its target count also
        count the collected Danbooru posts: dataset items use the posts collected at the epoch start, streamed
        posts the ones collected when they were inserted. Datasets can opt out in their caption processing settings.
      </p>
      {cfg.enabled && (
        <>
          <label className="block">Interaction with dataset tag dropout
            <select className="block w-full bg-gray-800 border border-gray-600 rounded p-1 text-white"
              value={cfg.anchor_protection}
              onChange={e => set({ anchor_protection: e.target.value as ImpliedTagDropoutConfig["anchor_protection"] })}>
              <option value="off">Independent</option>
              <option value="protect">Never drop anchors that have implied tags</option>
              <option value="cascade">When an anchor is dropped, drop its implied tags too</option>
            </select>
          </label>
          <label className="block">Evidence unit
            <select className="block w-full bg-gray-800 border border-gray-600 rounded p-1 text-white"
              value={cfg.evidence_unit}
              onChange={e => set({ evidence_unit: e.target.value as ImpliedTagDropoutConfig["evidence_unit"] })}>
              <option value="artist">Artists (mean over the anchor&apos;s artists; n = artist count)</option>
              <option value="image">Images</option>
            </select>
          </label>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <NumberInput label="Minimum share P(B|A)" value={cfg.min_conditional} min={0} step={0.05}
              onChange={v => set({ min_conditional: v })} />
            <NumberInput label="Minimum lift" value={cfg.min_lift} min={0} step={0.5}
              onChange={v => set({ min_lift: v })} />
            <NumberInput label="Strength (at P(B|A) = 1)" value={cfg.strength} min={0} step={0.05}
              onChange={v => set({ strength: v })} />
            <NumberInput label="Maximum probability" value={cfg.max_probability} min={0} step={0.05}
              onChange={v => set({ max_probability: v })} />
            <NumberInput label="Share cap of A in B (0 = off)" value={cfg.share_cap} min={0} step={0.05}
              onChange={v => set({ share_cap: v })} />
            <NumberInput label="Minimum anchor images" value={cfg.min_support} min={1}
              onChange={v => set({ min_support: v })} />
            <NumberInput label="Confidence z (0 = point estimate)" value={cfg.confidence_z} min={0} step={0.1}
              onChange={v => set({ confidence_z: v })} />
            <NumberInput label="General anchor max share (0 = off)" value={cfg.general_anchor_max_share} min={0} step={0.0005}
              onChange={v => set({ general_anchor_max_share: v })} />
          </div>
          <CategoryChecks label="Anchor categories" options={ANCHOR_CATEGORIES} value={cfg.anchor_categories}
            onChange={v => set({ anchor_categories: v })} />
          <CategoryChecks label="Categories that may be dropped" options={TARGET_CATEGORIES} value={cfg.target_categories}
            onChange={v => set({ target_categories: v })} />
          <ListInput label="Excluded tags (comma separated)" value={cfg.exclude_tags}
            onCommit={v => set({ exclude_tags: v })} />
          <ImpliedTagDropoutPreviewPanel settings={cfg} datasetIds={datasetIds} conceptOrder={conceptOrder} />
        </>
      )}
    </div>
  );
}
