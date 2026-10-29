/** Completion covers attempted items; cancellation preserves its confirmed prefix. */
export function batchCompletionProgress(status: string, processed: number, total: number): number {
  if (status !== "cancelled") return 100;
  return total > 0 ? Math.min(100, Math.max(0, (processed / total) * 100)) : 0;
}
