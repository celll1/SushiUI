import type { DiTRewiringModelInfo } from "@/utils/api";

export interface IrisBlockInspection {
  modelPath: string;
  method: string;
  info: DiTRewiringModelInfo;
}

export function irisBlockSwapLayerCount(
  inspection: IrisBlockInspection | null,
  modelPath: string,
  method: string,
): number | null {
  if (!inspection || inspection.modelPath !== modelPath || inspection.method !== method
      || inspection.info?.architecture !== "iris_3b") return null;
  const streams = inspection.info.streams;
  if (!Array.isArray(streams) || streams.length < 1 || streams.length > 2) return null;
  const names = new Set<string>();
  let count = 0;
  for (const stream of streams) {
    if (!stream || !["main", "pixel"].includes(stream.name) || names.has(stream.name)
        || !Number.isSafeInteger(stream.block_count) || stream.block_count < 1) return null;
    names.add(stream.name);
    count += stream.block_count;
  }
  return names.has("main") && Number.isSafeInteger(count) ? count : null;
}
