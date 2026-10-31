"use client";

import { useEffect, useState } from "react";
import { datasetItemMediaUrl, resolveDatasetSourceItem, type DatasetSourceItem, type DebugLatentDatasetProvenance } from "@/utils/api";
import { annotationError } from "@/utils/annotationErrors";

export type AnnotationEditorTarget = DatasetSourceItem & { format: "json" | "txt" };

export default function DebugSourceFiles({ provenance, onEdit }: {
  provenance?: DebugLatentDatasetProvenance | null;
  onEdit: (target: AnnotationEditorTarget) => void;
}) {
  const sample = provenance?.samples[provenance.sample_index];
  const datasetId = sample?.dataset_id, uniqueId = sample?.dataset_unique_id, path = sample?.image_path;
  const [resolved, setResolved] = useState<{ key: string; source: DatasetSourceItem } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const key = JSON.stringify([datasetId, uniqueId, path]);

  useEffect(() => {
    setResolved(null); setError(null);
    if (!datasetId || !uniqueId || !path) return;
    const controller = new AbortController();
    resolveDatasetSourceItem(datasetId, uniqueId, path, controller.signal).then(source => {
      if (!controller.signal.aborted) setResolved({ key, source });
    }).catch(err => {
      if (!controller.signal.aborted) setError(annotationError(err, "Source is unavailable in the current dataset index"));
    });
    return () => controller.abort();
  }, [datasetId, uniqueId, path, key]);

  if (!path) return <div className="text-gray-400">Source path: Not recorded in this save</div>;
  const source = resolved?.key === key ? resolved.source : null;
  return <div className="space-y-1 break-all">
    <div><span className="text-gray-400">Source:</span>{" "}
      {source ? <a className="text-blue-400 underline" href={datasetItemMediaUrl(source.dataset_id, source.item_id)}
        target="_blank" rel="noopener noreferrer">{source.media_path}</a> : <span>{path}</span>}
    </div>
    {source && (["json", "txt"] as const).map(format => <div key={format}>
      <button type="button" className="text-blue-400 underline text-left" onClick={() => onEdit({ ...source, format })}>
        {source[`${format}_path`]}
      </button>
    </div>)}
    {error && <div role="status" className="text-amber-300">{error}</div>}
    {!source && !error && datasetId && uniqueId && <div className="text-gray-400">Resolving source…</div>}
  </div>;
}
