import type { MossMaterializationRequest, MossMaterializationStatus } from "./api";

export interface MossMaterializationDraft { checkpoint: string; threads: string }
export function mossMaterializationDraft(defaults: MossMaterializationRequest): MossMaterializationDraft {
  return { checkpoint: defaults.checkpoint ?? "", threads: String(defaults.cpu_threads) };
}
export function mossMaterializationBusy(status: MossMaterializationStatus | null): boolean {
  return !!status && (status.process_live !== false || ["queued", "running", "cancelling", "unknown"].includes(status.state));
}
export function mossMaterializationRequest(draft: MossMaterializationDraft): { request: MossMaterializationRequest | null; error: string } {
  const checkpoint = draft.checkpoint.trim() || null;
  const threads = draft.threads.trim() === "" ? NaN : Number(draft.threads);
  if (checkpoint && /[/\\:]/.test(checkpoint)) return { request: null, error: "Use a checkpoint filename inside this run." };
  if (!Number.isInteger(threads) || threads < 1 || threads > 64) return { request: null, error: "CPU threads must be an integer from 1 to 64." };
  return { request: { checkpoint, cpu_threads: threads }, error: "" };
}
