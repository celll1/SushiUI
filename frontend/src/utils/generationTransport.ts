import type { ModelInfo } from "./api";

export type GenerationModality = "image" | "video" | "audio";

export function appendGenerationScalar(form: FormData, params: object, key: string): void {
  const value = (params as Record<string, unknown>)[key];
  if (value !== undefined && value !== null) form.append(key, String(value));
}

export function appendGenerationJson(form: FormData, params: object, key: string): void {
  const value = (params as Record<string, unknown>)[key];
  if (value !== undefined && value !== null) form.append(key, JSON.stringify(value));
}

export function generationArchitectureFields(info: ModelInfo, modality: GenerationModality): Record<string, string[]> {
  const policy = info?.generation_parameter_architectures?.[modality]
    ?? (modality === "image" ? info?.image_parameter_architectures : undefined);
  if (!info?.type || !policy) throw new Error("Refresh model information with the matching backend before generating.");
  return policy;
}

export function selectGenerationParameters<T extends object>(params: T, info: ModelInfo, modality: GenerationModality): T {
  const selected = {...params};
  for (const [key, owners] of Object.entries(generationArchitectureFields(info, modality))) {
    if (!owners.includes(info.type)) delete (selected as Record<string, unknown>)[key];
  }
  return selected;
}

export function pruneGenerationPayload(payload: object | FormData, info: ModelInfo, modality: GenerationModality): void {
  for (const [key, owners] of Object.entries(generationArchitectureFields(info, modality))) {
    if (!owners.includes(info.type)) {
      if (payload instanceof FormData) payload.delete(key);
      else delete (payload as Record<string, unknown>)[key];
    }
  }
}
