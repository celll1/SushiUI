import type { ConceptBatchOrderConfig } from "@/utils/api";

type Props = {
  config: ConceptBatchOrderConfig;
  onChange: (patch: Partial<ConceptBatchOrderConfig>) => void;
};

export function ConceptHistoryOptions({ config, onChange }: Props) {
  if (config.exposure_priority === undefined) return null;
  return <div className="space-y-2">
    <label>Historical exposure priority
      <select className="block w-full bg-gray-800 border border-gray-600 rounded p-1 text-white"
        value={config.exposure_priority}
        onChange={e => onChange({ exposure_priority: e.target.value as ConceptBatchOrderConfig["exposure_priority"] })}>
        <option value="off">Off (ordinary concept rotation)</option>
        <option value="least_mean">Fewest cumulative passes / current image count</option>
        <option value="least_total">Fewest cumulative sample passes</option>
      </select>
    </label>
    {config.exposure_priority !== "off" && <label className="block">Fewest-exposure share of focused batches (0–1)
      <input type="number" min={0} max={1} step="any"
        className="block w-full bg-gray-800 border border-gray-600 rounded p-1 text-white"
        value={config.exposure_priority_share ?? 1}
        onChange={e => { const v = e.target.valueAsNumber; if (Number.isFinite(v) && v >= 0 && v <= 1) onChange({ exposure_priority_share: v }); }} />
      <span className="text-xs text-gray-400">1 sorts all focused batches by exposure; lower values keep that share of slots
        for the original plan order. A change on resume applies from the resume position onward.</span>
    </label>}
    {config.exposure_priority !== "off" && <p className="text-yellow-300">
      Complete repeated-source batch components move together; background slots and sample/replay counts stay fixed.
      Focus and replay spacing may change. Per-image history starts when enabled; older history may be incomplete.
      Use existing or strict resume. Remaining-data rebasing and mid-epoch packing migration are unavailable.
    </p>}
  </div>;
}

export function ConceptCaptionOptions({ config, onChange }: Props) {
  if (config.caption_match_mode === undefined || config.caption_auto_discover === undefined) return null;
  return <div className="space-y-2">
    <label className="block">Caption matching
      <select className="block w-full bg-gray-800 border border-gray-600 rounded p-1 text-white"
        value={config.caption_match_mode}
        onChange={e => onChange({ caption_match_mode: e.target.value as ConceptBatchOrderConfig["caption_match_mode"] })}>
        <option value="word">Word boundaries (legacy)</option>
        <option value="script_aware">Script-aware literal names</option>
      </select>
    </label>
    <label className="flex items-center gap-2">
      <input type="checkbox" checked={config.caption_auto_discover}
        onChange={e => onChange({ caption_auto_discover: e.target.checked })} />
      Discover canonical names from categorized dataset tags and include names
    </label>
    <p className="text-gray-400">Case and width are normalized. Script-aware matching also handles typographic punctuation
      and Han/Katakana names next to Hiragana. No fuzzy or semantic identity detection; add aliases for alternate names.
      Min items per concept still applies. Training captions are unchanged.</p>
  </div>;
}
