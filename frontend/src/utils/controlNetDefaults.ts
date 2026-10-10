import type { ControlNetConfig, ControlNetItemDefaults, ControlNetPreprocessorParams } from "./api";

export function createControlNetItem(
  defaults: ControlNetItemDefaults | null | undefined,
  modelPath: string,
  processorDefaults?: ControlNetPreprocessorParams,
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
    use_input_image: defaults.use_input_image,
    preprocessor_params: defaults.preprocessor_params
      ? { ...defaults.preprocessor_params }
      : processorDefaults ? { ...processorDefaults } : undefined,
  };
}
