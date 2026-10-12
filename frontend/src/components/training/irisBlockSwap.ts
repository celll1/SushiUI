import type { DiTRewiringModelInfo, DiTRewiringSpec } from "@/utils/api";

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


export function irisHybridBlockSwapActive(
  inspection: IrisBlockInspection | null,
  modelPath: string,
  method: string,
  mode: string | undefined,
  spec: DiTRewiringSpec | null | undefined,
  blocks: number,
): boolean {
  if (!Number.isSafeInteger(blocks) || blocks <= 0) return false;
  if (spec) return spec.architecture === "iris_3b" && spec.method === "hybrid_unet_ssdit";
  if (mode === "configure" || irisBlockSwapLayerCount(inspection, modelPath, method) === null) return false;
  return inspection?.info.topology?.architecture === "iris_3b"
    && inspection.info.topology.method === "hybrid_unet_ssdit";
}
