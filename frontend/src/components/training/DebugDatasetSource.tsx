import type { DebugLatentDatasetProvenance } from "@/utils/api";

type Sample = DebugLatentDatasetProvenance["samples"][number];

function datasetLabel(sample: Sample): string {
  if (sample.source_kind === "danbooru") return "Danbooru (online)";
  const name = sample.dataset_name || sample.dataset_unique_id;
  if (sample.dataset_id != null) return name ? `${name} (#${sample.dataset_id})` : `Dataset #${sample.dataset_id}`;
  return name || "Unknown dataset";
}

export default function DebugDatasetSource({ provenance }: { provenance?: DebugLatentDatasetProvenance | null }) {
  const shown = provenance?.samples[provenance.sample_index];
  if (!provenance || !shown) return <div><span className="text-gray-400">Dataset:</span> Not recorded in this save</div>;

  const groups = new Map<string, { label: string; count: number }>();
  for (const sample of provenance.samples) {
    const key = JSON.stringify([sample.source_kind, sample.dataset_id, sample.dataset_unique_id, sample.dataset_name]);
    const group = groups.get(key);
    if (group) group.count++;
    else groups.set(key, { label: datasetLabel(sample), count: 1 });
  }
  return <div className="space-y-1 break-words">
    <div><span className="text-gray-400">Dataset (shown sample):</span>{" "}{datasetLabel(shown)}</div>
    {provenance.samples.length > 1 && <div>
      <span className="text-gray-400">Batch datasets:</span>{" "}
      {Array.from(groups.values(), group => `${group.label} × ${group.count}`).join(" · ")}
    </div>}
  </div>;
}
