"use client";

import { useEffect, useState } from "react";
import { Download, FileText } from "lucide-react";
import { getTrainingRun, listTrainingCheckpoints, TrainingCheckpointEntry } from "@/utils/api";
import { checkpointFilename, checkpointDownloadUrl } from "./checkpointDownloads";

interface CheckpointListProps {
  checkpoints: string[];
  runId: number;
  active?: boolean;
}

export default function CheckpointList({ checkpoints, runId, active = true }: CheckpointListProps) {
  const [status, setStatus] = useState<{ runId: number; paths: string[]; entries: TrainingCheckpointEntry[]; error: boolean; loading: boolean }>({ runId, paths: checkpoints || [], entries: [], error: false, loading: false });
  const [retry, setRetry] = useState(0);
  const checkpointKey = (checkpoints || []).join("\0");
  useEffect(() => {
    if (!active) return;
    const controller = new AbortController();
    setStatus(previous => ({ ...previous, loading: true }));
    Promise.allSettled([getTrainingRun(runId, controller.signal), listTrainingCheckpoints(runId, controller.signal)]).then(([run, metadata]) => {
      if (!controller.signal.aborted) setStatus({ runId,
        paths: run.status === "fulfilled" ? run.value.checkpoint_paths : checkpoints || [],
        entries: metadata.status === "fulfilled" ? metadata.value : [],
        error: run.status === "rejected" || metadata.status === "rejected", loading: false });
    });
    return () => controller.abort();
  }, [runId, checkpointKey, retry, active]);

  const current = status.runId === runId;
  const paths = current ? status.paths : checkpoints || [];
  const entries = current ? status.entries : [];
  const error = current && status.error;
  const loading = current && status.loading;
  const handleDownload = (filename: string, variant?: "evaluation") => {
    window.open(checkpointDownloadUrl(runId, filename, variant), "_blank", "noopener,noreferrer");
  };

  return (
    <div className="bg-gray-800 border border-gray-700 rounded p-3">
      <h3 className="text-sm font-medium text-gray-300 mb-2 flex items-center gap-2">
        <FileText className="h-4 w-4" />
        Saved Checkpoints ({paths.length})
      </h3>
      <button type="button" className="mb-2 text-xs text-sky-300 underline disabled:opacity-50" disabled={loading} onClick={() => setRetry(value => value + 1)}>Refresh checkpoints</button>
      {loading && <p role="status" className="mb-2 text-xs text-gray-400">Reading saved checkpoints…</p>}
      {error && <p className="text-xs text-amber-400 mb-2">
        Checkpoint information could not be fully refreshed.
        <button type="button" className="ml-2 underline" onClick={() => setRetry(value => value + 1)}>Retry</button>
      </p>}
      {!loading && !paths.length && !error && <p className="text-xs text-gray-500">No checkpoints saved yet</p>}
      <div className="space-y-1.5">
        {paths.map((checkpoint, index) => {
          const filename = checkpointFilename(checkpoint);
          const step = filename.match(/step[_-](\d+)/i);
          const epoch = filename.match(/epoch[_-](\d+)/i);
          const evaluation = entries.find(entry => entry.filename === filename)?.evaluation;
          return (
            <div key={index} className="flex items-center justify-between bg-gray-700/50 rounded px-3 py-2 text-xs hover:bg-gray-700 transition-colors">
              <div className="flex items-center gap-2 flex-1 min-w-0">
                <span className="text-gray-400 font-mono">
                  {step ? `Step ${parseInt(step[1])}` : epoch ? `Epoch ${parseInt(epoch[1])}` : "Checkpoint"}
                </span>
                <span className="text-gray-500 truncate">{filename}</span>
              </div>
              <div className="flex gap-2 ml-2">
                <button type="button" onClick={() => handleDownload(filename)}
                  className="flex items-center gap-1 px-2 py-1 bg-blue-600 hover:bg-blue-500 text-white rounded"
                  title={`Download ${filename}`}>
                  <Download className="h-3 w-3" />
                  <span>{evaluation ? "Training weights" : "Download"}</span>
                </button>
                {evaluation && <button type="button" onClick={() => handleDownload(filename, "evaluation")}
                  className="flex items-center gap-1 px-2 py-1 bg-green-700 hover:bg-green-600 text-white rounded"
                  title="Download inference weights and required companion files as ZIP">
                  <Download className="h-3 w-3" /><span>Inference weights</span>
                </button>}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
