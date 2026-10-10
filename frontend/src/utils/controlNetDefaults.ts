import type { ControlNetConfig, ControlNetItemDefaults } from "./api";

export function createControlNetItem(
  defaults: ControlNetItemDefaults | null | undefined,
  modelPath: string,
): ControlNetConfig | null {
  if (!defaults) return null;
  return {
    model_path: modelPath,
    image_base64: defaults.image_base64 ?? undefined,
    strength: defaults.strength,
    start_step: defaults.start_step,
    end_step: defaults.end_step,
    layer_weights: defaults.layer_weights ? { ...defaults.layer_weights } : undefined,
    prompt: defaults.prompt ?? undefined,
    is_lllite: defaults.is_lllite,
    is_reference_guide: defaults.is_reference_guide,
    preprocessor: defaults.preprocessor ?? undefined,
    enable_preprocessor: defaults.enable_preprocessor,
    is_style_transfer: defaults.is_style_transfer,
  };
}
