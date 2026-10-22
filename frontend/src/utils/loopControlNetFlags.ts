import type { ControlNetConfig } from "./api";

export function loopConditionSelectorEntries<T extends ControlNetConfig & { useLoopImage?: boolean }>(entries: T[]) {
  return entries.map(({ useLoopImage, ...entry }) => ({ ...entry, use_input_image: useLoopImage }));
}

export function restoreLoopConditionEntries(entries: ControlNetConfig[]) {
  return entries.map(({ use_input_image, ...entry }) => ({
    ...entry,
    useLoopImage: use_input_image ?? true,
  }));
}
