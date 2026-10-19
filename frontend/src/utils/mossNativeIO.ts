import type { MossNativeIORequest, MossNativeIOStatus } from "./api";

export interface MossNativeIODraft {
  outputPrediction: "velocity" | "sample";
  checkpoint: string;
  manifest: string;
  ridge: string;
  threads: string;
  optimizerState: "fresh" | "shared";
}

export function mossNativeIODraft(defaults: MossNativeIORequest): MossNativeIODraft {
  return { outputPrediction: defaults.output_prediction, checkpoint: defaults.checkpoint ?? "", manifest: defaults.calibration_manifest ?? "",
    ridge: defaults.ridge === null ? "" : String(defaults.ridge), threads: String(defaults.cpu_threads), optimizerState: defaults.optimizer_state };
}

export function mossNativeIOBusy(status: MossNativeIOStatus | null): boolean {
  if (!status) return false;
  return status.process_live !== false || ["queued", "running", "cancelling", "unknown"].includes(status.state);
}

export function mossNativeIORequest(draft: MossNativeIODraft): { request: MossNativeIORequest | null; error: string } {
  const checkpoint = draft.checkpoint.trim() || null;
  const manifest = draft.manifest.trim() || null;
  const ridge = draft.ridge.trim() === "" ? null : Number(draft.ridge);
  const optimizer_state = draft.optimizerState;
  const output_prediction = draft.outputPrediction;
  const threads = draft.threads.trim() === "" ? NaN : Number(draft.threads);
  const invalid = (error: string) => ({ request: null, error });
  if (!["velocity","sample"].includes(output_prediction)) return invalid("Choose velocity IO or a clean prediction head.");
  if (!["fresh","shared"].includes(optimizer_state)) return invalid("Choose fresh optimizer state or a shared moment seed.");
  if (checkpoint && /[/\\:]/.test(checkpoint)) return invalid("Use a checkpoint filename inside this run.");
  if ((manifest === null) !== (ridge === null)) return invalid("Supply both the calibration manifest and ridge, or use the central seed only.");
  if (output_prediction === "sample" && (manifest === null || optimizer_state !== "fresh")) return invalid("Clean prediction requires a calibration manifest/ridge and fresh optimizer state.");
  if (ridge !== null && (!Number.isFinite(ridge) || ridge <= 0 || ridge > 1)) return invalid("Ridge must be greater than zero and at most one.");
  if (!Number.isInteger(threads) || threads < 1 || threads > 64) return invalid("CPU threads must be an integer from 1 to 64.");
  return { request: { checkpoint, calibration_manifest: manifest, ridge, cpu_threads: threads, optimizer_state, output_prediction }, error: "" };
}
