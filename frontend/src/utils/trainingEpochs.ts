import type { EpochBoundary, EpochContext } from "./api";

export function mergeEpochBoundaries(fetched: EpochBoundary[], live: EpochBoundary[]): EpochBoundary[] {
  const key = (b: EpochBoundary) => `${b.segment ?? 1}:${b.epoch}:${b.kind ?? "epoch"}`;
  const result = new Map<string, EpochBoundary>();
  for (const b of [...live, ...fetched]) result.set(key(b), b);
  return [...result.values()].sort((a, b) => a.step - b.step);
}

export function epochLabel(context: EpochContext | null, local: number | null, total: number | null): string | null {
  if (context && context.dataset_segment > 1) {
    return `${context.display_epoch} · Dataset ${context.dataset_segment}: ${context.dataset_epoch}${total ? ` / ${total}` : ""}`;
  }
  return local === null ? null : `${local}${total ? ` / ${total}` : ""}`;
}

export function liveEpochBoundary(epoch: number, step: number, context: EpochContext | null): EpochBoundary {
  const display = epoch + 1 + (context ? context.display_epoch - context.dataset_epoch : 0);
  return {epoch: display - 1, step, display_epoch: display, next_epoch: display + 1,
    kind: "epoch", segment: context?.dataset_segment ?? 1};
}

export function boundaryLabel(b: EpochBoundary): string {
  const ended = b.display_epoch ?? b.epoch + 1;
  return b.next_epoch ? `E${ended}→E${b.next_epoch}${b.kind === "dataset_reset" ? " · data" : ""}` : `E${ended}`;
}

export function coincidentResume(step: number, markers: {step: number}[], toX: (step: number) => number): boolean {
  return markers.some(m => Math.abs(toX(m.step) - toX(step)) < 3);
}
