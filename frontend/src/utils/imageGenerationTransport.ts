import type { GenerationParams } from "./api";
import { resolveSparseAttention, resolveGlobalAttentionImpl, resolveGlobalAttentionType } from "./attentionSettings";
import type { ModelInfo } from "./api";

export function imageArchitectureFields(info: ModelInfo): Record<string, string[]> {
  if (!info?.type || !info.image_parameter_architectures) {
    throw new Error("Refresh the model information with the matching backend before generating.");
  }
  return info.image_parameter_architectures;
}

export function selectImageParameters<T extends GenerationParams>(params: T, info: ModelInfo): T {
  const selected = { ...params };
  for (const [key, owners] of Object.entries(imageArchitectureFields(info))) {
    if (!owners.includes(info.type)) delete (selected as Record<string, unknown>)[key];
  }
  return selected;
}

export function pruneImageForm(form: FormData, info: ModelInfo): void {
  for (const [key, owners] of Object.entries(imageArchitectureFields(info))) {
    if (!owners.includes(info.type)) form.delete(key);
  }
}

export function resolveImageAttention<T extends GenerationParams>(params: T) {
  return {
    ...params,
    sparse_attention: resolveSparseAttention(params.sparse_attention),
    attention_type: resolveGlobalAttentionType(params.attention_type),
    attention_impl: resolveGlobalAttentionImpl(params.attention_impl),
  };
}

export function appendImageOptimizationFlags(form: FormData, params: GenerationParams): void {
  for (const key of ["anima_cfg_batch", "anima_fuse_pointwise", "anima_reuse_allocator",
    "cross_attention_kv_cache", "cross_attention_kv_cache_max_mb"] as const) {
    if (params[key] !== undefined) form.append(key, String(params[key]));
  }
}

export function appendImagePartitions(form: FormData, params: GenerationParams): void {
  if (params.ming_image_01_layers !== undefined) form.append("ming_image_01_layers", String(params.ming_image_01_layers));
  for (const key of ["ming_image_01_partition", "anima_partition", "sd_partition", "qwen_image_21_partition"] as const) {
    if (params[key]) form.append(key, JSON.stringify(params[key]));
  }
}

export function appendImageCompileSelection(form: FormData, params: GenerationParams): void {
  if (params.use_torch_compile != null) form.append("use_torch_compile", String(params.use_torch_compile));
}

export function appendImageFlattenSelection(form: FormData, params: GenerationParams): void {
  for (const key of ["flatten_in_loop", "flatten_in_loop_last_steps", "flatten_in_loop_min_region"] as const) {
    if (params[key] != null) form.append(key, String(params[key]));
  }
}

export function appendImageComponentSelection(form: FormData, params: GenerationParams): void {
  if (params.ref_images?.length) {
    for (const image of params.ref_images) form.append("ref_images", image);
  }
  for (const key of ["vision_encoder_path", "vae_path", "text_encoder_path"] as const) {
    if (params[key]) form.append(key, params[key]);
  }
}
