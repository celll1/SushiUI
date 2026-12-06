"use client";

import { useState } from "react";
import { useActiveTraining } from "@/hooks/useActiveTraining";
import { completeDatasetPrompt, DatasetPromptResult } from "@/utils/api";

/** Replaces the prompt with one drawn from the active training run's datasets, keeping the typed tags. */
export default function DatasetPromptControl({ prompt, onApply }: { prompt: string; onApply: (prompt: string) => void }) {
  const activeTraining = useActiveTraining();
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<DatasetPromptResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  if (!activeTraining) return null;

  const draw = async () => {
    setBusy(true);
    setError(null);
    try {
      const drawn = await completeDatasetPrompt(activeTraining.run_id, prompt);
      setResult(drawn);
      onApply(drawn.prompt);
    } catch (e: unknown) {
      const detail = (e as { response?: { data?: { detail?: string } } }).response?.data?.detail;
      setError(detail || "Could not draw a prompt");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="flex flex-wrap items-center gap-2 text-xs text-gray-400">
      <button type="button" onClick={draw} disabled={busy}
        className="rounded bg-gray-700 px-2 py-1 text-gray-200 hover:bg-gray-600 disabled:opacity-50"
        title="Draw a caption from the training run's datasets, processed with their caption settings; typed tags steer the choice and are kept">
        {busy ? "Drawing..." : "From training data"}
      </button>
      {result && (
        <span>
          {result.dataset_name} #{result.item_id}
          {result.missing_tags.length > 0 && ` · not in the item: ${result.missing_tags.join(", ")}`}
          {result.relaxed_tags.length > 0 && ` · no item with all of: ${result.relaxed_tags.join(", ")}`}
        </span>
      )}
      {error && <span className="text-red-400">{error}</span>}
    </div>
  );
}
