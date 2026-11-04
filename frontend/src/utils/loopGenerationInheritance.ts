/**
 * Loop Generation setting inheritance — shared source of truth.
 *
 * Loop-generation steps inherit their parameters from the "main" generation
 * parameters. Inheritance is organized into genres. Each genre either:
 *   - is copied wholesale from the main params (genre toggle ON), or
 *   - falls back to the CURRENT MAIN VALUES per-field (genre toggle OFF),
 *     with any explicit per-step override still winning.
 *
 * This module is the single place where the genre -> field mapping lives, so
 * that new fields are added once and every panel stays consistent.
 *
 * IMPORTANT: hardcoded literal fallbacks (steps||20, cfg||7, nag_scale??5.0 ...)
 * must NOT be reintroduced in the panels. When a genre toggle is OFF, the
 * fallback is always the corresponding main value (mainParams.X).
 */

import type { LoopGenerationConfig, LoopGenerationStep } from "@/components/generation/LoopGenerationPanel";
import type { ModelInfo } from "@/utils/api";

/**
 * Genre -> list of stepParams keys it governs.
 *
 * - sampling / cfgSchedule / nag have per-step override UI in LoopGenerationPanel
 *   and are gated by their own genre toggle (use_main_sampling, ...).
 * - acceleration / postProcess currently have NO per-step override UI, so they
 *   are always inherited from main. They are listed here for documentation and
 *   so future per-step fields can be added in exactly one place.
 * - modelEnvironment params are model-global (mutate the pipeline, not a single
 *   image). They are ALWAYS inherited from main implicitly (no toggle).
 */
export const LOOP_GENRE_FIELDS = {
  sampling: [
    "steps",
    "cfg_scale",
    "sampler",
    "schedule_type",
    "seed",
    "ancestral_seed",
  ],
  cfgSchedule: [
    "cfg_schedule_type",
    "cfg_schedule_min",
    "cfg_schedule_max",
    "cfg_schedule_power",
    "cfg_rescale_snr_alpha",
    "dynamic_threshold_percentile",
    "dynamic_threshold_mimic_scale",
  ],
  nag: [
    "nag_enable",
    "nag_scale",
    "nag_tau",
    "nag_alpha",
    "nag_sigma_end",
    "nag_negative_prompt",
  ],
  acceleration: [
    "spectrum_enable",
    "spectrum_w",
    "spectrum_w_decay",
    "spectrum_delta_cap",
    "spectrum_m",
    "spectrum_lam",
    "spectrum_warmup_steps",
    "spectrum_window_size",
    "spectrum_flex_window",
    "spectrum_tail",
    "spectrum_feature_mode",
    "spectrum_cache_branch",
    "spectrum_max_cache",
    "fbcache_enable",
    "fbcache_threshold",
    "fbcache_warmup_steps",
  ],
  postProcess: [
    "color_flatten_strength",
    "flatten_in_loop",
    "flatten_in_loop_last_steps",
    "flatten_in_loop_min_region",
    "vae_drift_correction", // img2img / inpaint only
  ],
  /**
   * Model / Environment (model-global). Always inherited from main; never
   * varies per loop step. Block swap + text_encoder_quantization were
   * previously NOT inherited (coverage gaps) and are now included here.
   */
  modelEnvironment: [
    "ming_image_01_layers",
    "ming_image_01_partition",
    "anima_partition",
    "sd_partition",
    "unet_quantization",
    // Quantized GEMM path: model-global (it forces process-level flags), so a
    // loop step must not silently revert to the process default mid-loop.
    "quantized_gemm_mode",
    "text_encoder_quantization",
    "cpu_text_encoding",
    "use_torch_compile",
    "vae_tiling",
    "vae_tile_threshold",
    "vae_tile_mode",
    "vae_tile_global_norm",
    "attention_type",
    "attention_impl",
    "sparse_attention",
    "attention_method",
    "h3_attention_temporal_radius",
    "h3_attention_spatial_radius",
    "enable_block_swap",
    "blocks_to_swap",
    "block_swap_h2d_only",
    "block_swap_ring_size",
  ],
} as const;

/**
 * Copy every model-global (Model/Environment) field from mainParams into target.
 * These are inherited implicitly by loop generation (no per-step variation),
 * including the previously-missing text_encoder_quantization + block swap group.
 */
export function applyModelEnvironmentInheritance(
  target: Record<string, any>,
  mainParams: Record<string, any>,
): void {
  for (const key of LOOP_GENRE_FIELDS.modelEnvironment) {
    target[key] = mainParams[key];
  }
}

/**
 * Backward-compatible migration for a stored LoopGenerationConfig.
 *
 * Older configs only had a single `useMainSettings` boolean per step, which
 * governed sampling + Advanced CFG + NAG together. New configs use independent
 * genre toggles (use_main_sampling / use_main_cfg_schedule / use_main_nag).
 *
 * Migration rule: if a genre toggle is missing on a step, seed it from the
 * legacy `useMainSettings` value (defaulting to true when that is also absent).
 * This preserves the exact behavior existing users currently see.
 */
export function migrateLoopGenerationConfig(
  config: LoopGenerationConfig,
): LoopGenerationConfig {
  if (!config || !Array.isArray(config.steps)) {
    return config;
  }

  const migrated: LoopGenerationConfig = {
    ...config,
    // Older configs predate decodeMode; default to "every" (= current/legacy
    // behavior: every step full-decodes + galleries).
    decodeMode: config.decodeMode ?? "every",
    steps: config.steps.map((step) => migrateLoopGenerationStep(step)),
  };
  return migrated;
}

// ---------------------------------------------------------------------------
// Decode-mode directive — heavy-decoder-aware loop generation
// ---------------------------------------------------------------------------
// See scratchpad/loop_decode_mode_design.md. Computes the per-step
// `loop_decode` ("full"|"cheap"|"none") + `skip_gallery` directive a loop
// step (or the main generation step that starts a loop) should send to the
// backend, given the panel's decodeMode setting.

export type LoopDecodeMode = "every" | "final-cheap" | "final-only";

export interface LoopDecodeDirective {
  loop_decode: "full" | "cheap" | "none";
  skip_gallery: boolean;
}

/**
 * @param decodeMode          LoopGenerationConfig.decodeMode.
 * @param isFinalStep         True for the last enabled step (or the main step
 *                            when no loop steps follow it).
 * @param resizeMode          The step's upscale resize_mode ("image"|"latent").
 *                            For the MAIN step (which has no resize_mode of its
 *                            own), pass "latent" — this is moot when
 *                            supportsLatentPassthrough is used to gate it, and
 *                            correctly forces "none" for final-only when the
 *                            main step is not itself final.
 * @param supportsLatentPassthrough  False for inpaint (backend rejects
 *                            loop_decode="none" / input_latent_id for inpaint;
 *                            true for txt2img/img2img main + loop steps).
 */
export function computeLoopDecodeDirective(opts: {
  decodeMode: LoopDecodeMode;
  isFinalStep: boolean;
  resizeMode?: "image" | "latent";
  supportsLatentPassthrough: boolean;
}): LoopDecodeDirective {
  const { decodeMode, isFinalStep, resizeMode, supportsLatentPassthrough } = opts;

  // The final enabled step in the loop (or the main step when it is not
  // followed by any loop steps) always full-decodes + galleries — this is
  // where a heavy decoder (e.g. PiD) runs.
  if (isFinalStep) {
    return { loop_decode: "full", skip_gallery: false };
  }

  switch (decodeMode) {
    case "every":
      return { loop_decode: "full", skip_gallery: false };
    case "final-cheap":
      return { loop_decode: "cheap", skip_gallery: false };
    case "final-only":
      if (supportsLatentPassthrough && resizeMode === "latent") {
        // No decode at all — the latent is cached server-side and chained
        // via input_latent_id to the next step.
        return { loop_decode: "none", skip_gallery: false };
      }
      // resize_mode === "image", or this panel/step can't latent-passthrough
      // (inpaint): decode with the cheap/embedded VAE, chain via the saved
      // image file, but never gallery an intermediate (never runs PiD).
      return { loop_decode: "cheap", skip_gallery: true };
    default:
      return { loop_decode: "full", skip_gallery: false };
  }
}

export function migrateLoopGenerationStep(
  step: LoopGenerationStep,
): LoopGenerationStep {
  // Legacy single flag; default to true (old default) when absent.
  const legacy = step.useMainSettings ?? true;

  return {
    ...step,
    useMainSettings: legacy,
    use_main_sampling: step.use_main_sampling ?? legacy,
    use_main_cfg_schedule: step.use_main_cfg_schedule ?? legacy,
    use_main_nag: step.use_main_nag ?? legacy,
  };
}


export function prepareIrisLoopConditions<T extends {
  is_style_transfer?: boolean; use_input_image?: boolean; useLoopImage?: boolean; image_base64?: string;
}>(arch: string | undefined, conditions: T[]): { conditions: T[]; needsImage: boolean } {
  if (arch !== "iris_3b") return { conditions, needsImage: conditions.length > 0 };
  return {
    conditions: conditions.map(cn => cn.useLoopImage && !cn.is_style_transfer
      ? { ...cn, use_input_image: true, image_base64: undefined } : cn),
    needsImage: conditions.some(cn => cn.is_style_transfer && cn.useLoopImage),
  };
}


export type LoopDimensionMultiples = { width: number; height: number };

type LoopGeometryModel = Partial<Pick<ModelInfo, "type" | "generation_dimension_multiples"
  | "dit_rewiring_token_stride" | "dit_rewiring_spec" | "token_pixel_width" | "latent_pixel_stride">>;

export function loopDimensionMultiples(model: LoopGeometryModel | null | undefined,
  strict = false): LoopDimensionMultiples | undefined {
  if (!model) return undefined;
  const integer = (value: number) => {
    if (!Number.isSafeInteger(value) || value < 1) throw new Error("Invalid model grid");
    return value;
  };
  const gcd = (a: number, b: number): number => b ? gcd(b, a % b) : a;
  const lcm = (a: number, b: number) => integer(a / gcd(a, b) * b);
  try {
    const declared = model.generation_dimension_multiples;
    if (declared) return { width: integer(declared.width), height: integer(declared.height) };
    if (model.type === "iris_3b") throw new Error("Missing Iris geometry");
    const spec = model.dit_rewiring_spec;
    const stride = model.dit_rewiring_token_stride ?? model.token_pixel_width ?? model.latent_pixel_stride;
    if (stride == null && !spec) return undefined;
    integer(stride!);
    let height = 1, width = 1;
    const factors = new Map<string, [number, number]>();
    for (const region of spec?.regions ?? []) {
      const parent = region.parent == null ? [1, 1] : factors.get(region.parent);
      if (!parent || factors.has(region.id)) throw new Error("Invalid model topology");
      const h = integer(parent[0] * integer(region.down_factor[0]));
      const w = integer(parent[1] * integer(region.down_factor[1]));
      height = lcm(height, h);
      width = lcm(width, w);
      // Phase regions validate divisibility but retain their parent's grid.
      factors.set(region.id, spec?.phase_regions?.includes(region.id) ? [parent[0], parent[1]] : [h, w]);
    }
    const parent = spec?.parent_grid;
    if (parent) {
      const source = integer(parent.source_stride), target = integer(parent.target_stride);
      height = integer(source * height / gcd(target, source * height));
      if ((parent.dimensions ?? 2) === 2) width = integer(source * width / gcd(target, source * width));
    } else if (spec?.token_lift) {
      height /= gcd(height, 2);
      width /= gcd(width, 2);
    }
    return { width: integer(stride! * width), height: integer(stride! * height) };
  } catch {
    if (strict) throw new Error("Loop model geometry is unavailable. Reload the model before queueing the loop.");
    return undefined;
  }
}

export function roundLoopDimension(value: number, multiple?: number): number {
  if (!Number.isFinite(value) || value <= 0)
    throw new Error("Loop dimensions must be finite and positive.");
  if (multiple == null) return Math.round(value);
  if (!Number.isInteger(multiple) || multiple < 1)
    throw new Error("Loop dimension multiple must be a positive integer.");
  return Math.max(multiple, Math.round(value / multiple) * multiple);
}


export function validateFrozenLoopGeometry(dimensions: LoopDimensionMultiples | undefined,
  model: LoopGeometryModel | null | undefined): void {
  if (dimensions == null) return;
  const loaded = loopDimensionMultiples(model, true);
  if (loaded?.width !== dimensions.width || loaded?.height !== dimensions.height)
    throw new Error("Loop model geometry changed after queueing. Requeue the loop for the loaded model.");
}
