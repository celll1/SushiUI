"use client";

import { ImpliedAnchorCategory, ImpliedTagDropoutConfig, ImpliedTargetCategory } from "@/utils/api";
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

/** Run-wide dropout of tags implied by a co-occurring anchor tag (character, copyright, ...). */
export function ImpliedTagDropoutSettings({ settings, defaults, onChange }: {
  settings: Partial<ImpliedTagDropoutConfig> | undefined;
  defaults: ImpliedTagDropoutConfig | undefined;
  onChange: (next: ImpliedTagDropoutConfig) => void;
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
        strength at 100%. Anchors rank Character &gt; Copyright &gt; General; only lower-ranked tags are dropped.
        Rating, Quality and person-count tags are kept. The table is saved in the run directory and reused until
        these settings or dataset tags change. Datasets can opt out in their caption processing settings.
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
            <NumberInput label="Minimum anchor samples" value={cfg.min_support} min={1}
              onChange={v => set({ min_support: v })} />
            <NumberInput label="General anchor max share (0 = off)" value={cfg.general_anchor_max_share} min={0} step={0.0005}
              onChange={v => set({ general_anchor_max_share: v })} />
          </div>
          <CategoryChecks label="Anchor categories" options={ANCHOR_CATEGORIES} value={cfg.anchor_categories}
            onChange={v => set({ anchor_categories: v })} />
          <CategoryChecks label="Categories that may be dropped" options={TARGET_CATEGORIES} value={cfg.target_categories}
            onChange={v => set({ target_categories: v })} />
          <ListInput label="Excluded tags (comma separated)" value={cfg.exclude_tags}
            onCommit={v => set({ exclude_tags: v })} />
        </>
      )}
    </div>
  );
}
