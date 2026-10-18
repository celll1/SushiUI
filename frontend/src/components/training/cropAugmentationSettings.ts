import type { TrainingRunCreateRequest } from "@/utils/api";

export interface CropAugmentationSettings {
  crop_augment_enable: boolean;
  crop_full_image_prob: number;
  crop_max_bucket_prob: number;
  crop_min_area_ratio: number;
  crop_min_short_side_px: number;
  crop_aspect_mode: string;
  crop_position_mode: string;
  crop_smaller_bucket_mode: string;
  crop_smaller_scale_range: [number, number];
  full_crop_position_mode: string;
  crop_microcond_mode: string;
  crop_plan_seed: number;
}
export const CROP_SETTING_KEYS = ["crop_augment_enable", "crop_full_image_prob", "crop_max_bucket_prob",
  "crop_min_area_ratio", "crop_min_short_side_px", "crop_aspect_mode", "crop_position_mode",
  "crop_smaller_bucket_mode", "crop_smaller_scale_range", "full_crop_position_mode", "crop_microcond_mode", "crop_plan_seed",
] as const satisfies readonly (keyof CropAugmentationSettings)[];

export function resolveCropAugmentationSettings(params: Partial<TrainingRunCreateRequest>, defaults?: Partial<TrainingRunCreateRequest> | null): CropAugmentationSettings | undefined {
  const values = Object.fromEntries(CROP_SETTING_KEYS.map(key => [key, params[key] !== undefined ? params[key] : defaults?.[key]]));
  if (values.crop_smaller_scale_range == null) values.crop_smaller_scale_range = defaults?.crop_smaller_scale_range;
  for (const key of CROP_SETTING_KEYS) {
    const value = values[key];
    if (key === "crop_augment_enable") { if (typeof value !== "boolean") return undefined; }
    else if (key === "crop_smaller_scale_range") {
      if (!Array.isArray(value) || value.length !== 2 || value.some(v => typeof v !== "number" || !Number.isFinite(v))) return undefined;
    } else if (["crop_aspect_mode", "crop_position_mode", "crop_smaller_bucket_mode", "full_crop_position_mode", "crop_microcond_mode"].includes(key)) {
      if (typeof value !== "string") return undefined;
    } else if (typeof value !== "number" || !Number.isFinite(value)) return undefined;
  }
  return values as unknown as CropAugmentationSettings;
}

export function preserveCropAugmentationOverrides<T extends Partial<TrainingRunCreateRequest>>(base: T, previous: Partial<TrainingRunCreateRequest>): T {
  const next = { ...base } as Record<string, unknown>;
  if (previous.crop_augment_enable === undefined) return base;
  for (const key of [...CROP_SETTING_KEYS, "enable_bucketing", "base_resolutions", "bucket_strategy", "multi_resolution_mode"] as const) {
    if (previous[key] !== undefined) next[key] = previous[key];
  }
  return next as T;
}

export interface ResolutionCurriculumSettings {
  res_curriculum_enable: boolean;
  res_curriculum_warmup_steps: number;
  res_curriculum_warmup_scale: number;
}
export const CURRICULUM_SETTING_KEYS = ["res_curriculum_enable", "res_curriculum_warmup_steps", "res_curriculum_warmup_scale"] as const;

export function resolveResolutionCurriculumSettings(params: Partial<TrainingRunCreateRequest>, defaults?: Partial<TrainingRunCreateRequest> | null): ResolutionCurriculumSettings | undefined {
  const values = Object.fromEntries(CURRICULUM_SETTING_KEYS.map(key => [key, params[key] !== undefined ? params[key] : defaults?.[key]]));
  if (typeof values.res_curriculum_enable !== "boolean" || typeof values.res_curriculum_warmup_steps !== "number" || !Number.isFinite(values.res_curriculum_warmup_steps) || typeof values.res_curriculum_warmup_scale !== "number" || !Number.isFinite(values.res_curriculum_warmup_scale)) return undefined;
  return values as unknown as ResolutionCurriculumSettings;
}

export function preserveResolutionCurriculumOverrides<T extends Partial<TrainingRunCreateRequest>>(base: T, previous: Partial<TrainingRunCreateRequest>): T {
  if (!CURRICULUM_SETTING_KEYS.some(key => previous[key] !== undefined)) return base;
  const next = { ...base } as Record<string, unknown>;
  for (const key of [...CURRICULUM_SETTING_KEYS, "enable_bucketing", "base_resolutions", "bucket_strategy", "multi_resolution_mode"] as const) {
    if (previous[key] !== undefined) next[key] = previous[key];
  }
  return next as T;
}
