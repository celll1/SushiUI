import type { OutpaintParams } from "./api";

export function outpaintQueueParams(
  params: OutpaintParams,
  hasNext: boolean | undefined,
  loadedArch: string | undefined,
): OutpaintParams {
  return loadedArch === "moss_image" && hasNext !== undefined
    ? { ...params, keep_models_hot: hasNext }
    : params;
}
