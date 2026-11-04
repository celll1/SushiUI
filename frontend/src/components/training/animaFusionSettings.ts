import type { TrainingRunCreateRequest } from "@/utils/api";

export const ANIMA_FUSION_KEYS = ["anima_fuse_pointwise", "anima_fusion_mode"] as const;
export type AnimaFusionSettings = Pick<TrainingRunCreateRequest, typeof ANIMA_FUSION_KEYS[number]>;

export function resolveAnimaFusionSettings(
  params: Partial<TrainingRunCreateRequest>, defaults: Record<string, unknown> | null,
  architecture: string | undefined, method: string, explicitKeys: ReadonlySet<string>,
): AnimaFusionSettings {
  const scoped = architecture === "anima" && method === "full_finetune"
    ? defaults?._anima_full_fusion_defaults as AnimaFusionSettings | undefined : undefined;
  const common = defaults as AnimaFusionSettings | null;
  return {
    anima_fuse_pointwise: explicitKeys.has("anima_fuse_pointwise") ? params.anima_fuse_pointwise
      : scoped?.anima_fuse_pointwise ?? common?.anima_fuse_pointwise,
    anima_fusion_mode: explicitKeys.has("anima_fusion_mode") ? params.anima_fusion_mode
      : scoped?.anima_fusion_mode ?? common?.anima_fusion_mode,
  };
}
