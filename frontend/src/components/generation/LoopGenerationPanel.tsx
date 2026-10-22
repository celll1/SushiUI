"use client";

import { useState, useEffect } from "react";
import { roundLoopDimension } from "@/utils/loopGenerationInheritance";
import Button from "../common/Button";
import Slider from "../common/Slider";
import Select from "../common/Select";
import Input from "../common/Input";
import ControlNetSelector from "../common/ControlNetSelector";

export interface LoopGenerationStep {
  id: string;
  enabled: boolean;

  // Size settings
  sizeMode: "absolute" | "scale";
  width?: number;
  height?: number;
  scale?: number;
  linkAspectRatio: boolean;
  resizeMode: "image" | "latent";
  resamplingMethod: "lanczos" | "bicubic" | "bilinear" | "nearest";

  // Generation settings
  denoisingStrength: number;
  doFullSteps: boolean;
  useMainSettings: boolean; // Legacy combined toggle (kept for migration; see use_main_* below)
  // Genre toggles (replace the single useMainSettings). When OFF, the step's
  // per-genre fields are used, falling back to the CURRENT MAIN VALUES.
  use_main_sampling?: boolean; // steps / cfg_scale / sampler / schedule / seed / ancestral_seed
  use_main_cfg_schedule?: boolean; // Advanced CFG (cfg_schedule_*, dynamic thresholding)
  use_main_nag?: boolean; // NAG (nag_*)
  useMainLoRAs: boolean; // Inherit LoRAs from main generation
  useMainControlNets: boolean; // Inherit ControlNets from main generation
  useMainRefImages: boolean; // Inherit reference images from main generation
  steps?: number;
  cfgScale?: number;
  sampler?: string;
  scheduleType?: string;
  seed?: number;
  ancestralSeed?: number;

  // Advanced CFG parameters (only used when useMainSettings is false)
  cfg_schedule_type?: string;
  cfg_schedule_min?: number;
  cfg_schedule_max?: number;
  cfg_schedule_power?: number;
  cfg_rescale_snr_alpha?: number;
  dynamic_threshold_percentile?: number;
  dynamic_threshold_mimic_scale?: number;

  // NAG parameters (only used when useMainSettings is false)
  nag_enable?: boolean;
  nag_scale?: number;
  nag_tau?: number;
  nag_alpha?: number;
  nag_sigma_end?: number;
  nag_negative_prompt?: string;

  // ControlNet
  controlnets: Array<{
    model_path: string;
    image_base64?: string;
    useLoopImage: boolean; // Use generated image from loop vs custom image
    strength: number;
    start_step: number;
    end_step: number;
    layer_weights?: { [layerName: string]: number };
    prompt?: string;
    is_lllite: boolean;
    is_reference_guide?: boolean;
    preprocessor?: string;
    enable_preprocessor: boolean;
    is_style_transfer?: boolean;
    style_adain_strength?: number;
    style_blocks?: string;
    style_low_scale_end?: number;
    style_beta?: number;
    style_value_mode?: string;
    style_ref_value_mix?: number;
    style_late_release?: number;
    style_rope_offset?: boolean;
    style_combine_mode?: string;
    style_guidance_scale?: number;
  }>;

  // Inpaint specific
  keepMask?: boolean;
}

export interface LoopGenerationConfig {
  enabled: boolean;
  steps: LoopGenerationStep[];
  // Heavy-decoder-aware decode mode (see docs/scratchpad loop_decode_mode_design.md):
  //  - "every": every step full-decodes + galleries (current/legacy behavior).
  //  - "final-cheap": intermediate steps decode with the cheap/embedded VAE +
  //    gallery; only the final step full-decodes (e.g. runs PiD).
  //  - "final-only": intermediate steps with a latent resize mode skip decode
  //    entirely (latent passthrough, no gallery); intermediate steps with an
  //    image resize mode fall back to a cheap decode (no gallery); only the
  //    final step full-decodes + galleries.
  decodeMode: "every" | "final-cheap" | "final-only";
}

interface LoopGenerationPanelProps {
  arch?: string;
  dimensionMultiples?: {width: number; height: number};
  config: LoopGenerationConfig;
  onChange: (config: LoopGenerationConfig) => void;
  mode: "txt2img" | "img2img" | "inpaint";
  mainWidth: number;
  mainHeight: number;
  samplers?: Array<{ id: string; name: string }>;
  scheduleTypes?: Array<{ id: string; name: string }>;
}

export default function LoopGenerationPanel({
  arch,
  dimensionMultiples,
  config,
  onChange,
  mode,
  mainWidth,
  mainHeight,
  samplers = [],
  scheduleTypes = [],
}: LoopGenerationPanelProps) {
  const [expandedStep, setExpandedStep] = useState<string | null>(null);
  const [showAdvancedCFG, setShowAdvancedCFG] = useState(false);

  useEffect(() => {
    const savedShowAdvancedCFG = localStorage.getItem('show_advanced_cfg');
    if (savedShowAdvancedCFG === 'true') {
      setShowAdvancedCFG(true);
    }
  }, []);

  const widthStep = dimensionMultiples?.width ?? 8;
  const heightStep = dimensionMultiples?.height ?? 8;
  const roundDimension = (value: number, axis: "width" | "height") => roundLoopDimension(value, axis === "width" ? widthStep : heightStep);

  const addStep = () => {
    // Calculate initial size based on previous step's output
    let initialWidth = mainWidth;
    let initialHeight = mainHeight;

    if (config.steps.length > 0) {
      const lastStep = config.steps[config.steps.length - 1];
      initialWidth = lastStep.width || mainWidth;
      initialHeight = lastStep.height || mainHeight;
    }

    const sendSizeMode = (typeof window !== 'undefined'
      ? localStorage.getItem('send_size_mode')
      : null) as "absolute" | "scale" | null;
    const sendDefaultScale = typeof window !== 'undefined'
      ? parseFloat(localStorage.getItem('send_default_scale') || '1.0')
      : 1.0;

    const newStep: LoopGenerationStep = {
      id: `step_${Date.now()}`,
      enabled: true,
      sizeMode: sendSizeMode === 'scale' ? 'scale' : 'absolute',
      width: sendSizeMode === 'scale'
        ? roundLoopDimension(initialWidth * sendDefaultScale, dimensionMultiples?.width ?? 64)
        : dimensionMultiples ? roundDimension(initialWidth, "width") : initialWidth,
      height: sendSizeMode === 'scale'
        ? roundLoopDimension(initialHeight * sendDefaultScale, dimensionMultiples?.height ?? 64)
        : dimensionMultiples ? roundDimension(initialHeight, "height") : initialHeight,
      scale: sendSizeMode === 'scale' ? sendDefaultScale : 1.0,
      linkAspectRatio: true,
      resizeMode: "latent",
      resamplingMethod: "lanczos",
      denoisingStrength: 0.5,
      doFullSteps: true,  // Default ON
      useMainSettings: true,
      use_main_sampling: true, // Default: inherit sampling from main
      use_main_cfg_schedule: true, // Default: inherit Advanced CFG from main
      use_main_nag: true, // Default: inherit NAG from main
      useMainLoRAs: true, // Default: inherit LoRAs
      useMainControlNets: false, // Default: don't inherit ControlNets (use loop image instead)
      useMainRefImages: true, // Default: inherit reference images from main
      controlnets: [],
      keepMask: mode === "inpaint",
    };

    onChange({
      ...config,
      steps: [...config.steps, newStep],
    });
    setExpandedStep(newStep.id);
  };

  const removeStep = (id: string) => {
    onChange({
      ...config,
      steps: config.steps.filter(s => s.id !== id),
    });
  };

  const duplicateStep = (step: LoopGenerationStep) => {
    const newStep = {
      ...step,
      id: `step_${Date.now()}`,
    };
    onChange({
      ...config,
      steps: [...config.steps, newStep],
    });
  };

  const updateStep = (id: string, updates: Partial<LoopGenerationStep>) => {
    onChange({
      ...config,
      steps: config.steps.map(s => s.id === id ? { ...s, ...updates } : s),
    });
  };

  const updateStepWithAspectRatio = (id: string, field: "width" | "height", e: React.ChangeEvent<HTMLInputElement>) => {
    const raw = parseInt(e.target.value);
    if (!Number.isFinite(raw) || raw <= 0) return;
    const value = dimensionMultiples ? roundDimension(raw, field) : raw;
    const step = config.steps.find(s => s.id === id);
    if (!step) return;

    if (step.linkAspectRatio) {
      const aspectRatio = mainWidth / mainHeight;
      if (field === "width") {
        const newHeight = roundDimension(value / aspectRatio, "height");
        updateStep(id, { width: value, height: newHeight });
      } else {
        const newWidth = roundDimension(value * aspectRatio, "width");
        updateStep(id, { width: newWidth, height: value });
      }
    } else {
      updateStep(id, { [field]: value });
    }
  };

  const updateStepScale = (id: string, e: React.ChangeEvent<HTMLInputElement>) => {
    const newScale = parseFloat(e.target.value);
    if (!Number.isFinite(newScale) || newScale <= 0) return;

    // Calculate base size for this step (output of previous step)
    const currentIndex = config.steps.findIndex(s => s.id === id);
    let baseWidth = mainWidth;
    let baseHeight = mainHeight;

    if (currentIndex > 0) {
      // Use previous step's output size as base
      const prevStep = config.steps[currentIndex - 1];
      baseWidth = prevStep.width || mainWidth;
      baseHeight = prevStep.height || mainHeight;
    }

    const scaledWidth = roundDimension(baseWidth * newScale, "width");
    const scaledHeight = roundDimension(baseHeight * newScale, "height");
    updateStep(id, { scale: newScale, width: scaledWidth, height: scaledHeight });
  };

  const updateStepSizeMode = (id: string, newMode: "absolute" | "scale") => {
    const step = config.steps.find(s => s.id === id);
    if (!step) return;

    if (newMode === "scale") {
      // Calculate base size for this step (output of previous step)
      const currentIndex = config.steps.findIndex(s => s.id === id);
      let baseWidth = mainWidth;
      let baseHeight = mainHeight;

      if (currentIndex > 0) {
        // Use previous step's output size as base
        const prevStep = config.steps[currentIndex - 1];
        baseWidth = prevStep.width || mainWidth;
        baseHeight = prevStep.height || mainHeight;
      }

      // Switch to scale mode - calculate scale based on current dimensions or use default
      const currentScale = step.scale || 1.0;
      const scaledWidth = roundDimension(baseWidth * currentScale, "width");
      const scaledHeight = roundDimension(baseHeight * currentScale, "height");
      updateStep(id, { sizeMode: newMode, width: scaledWidth, height: scaledHeight });
    } else {
      updateStep(id, { sizeMode: newMode });
    }
  };

  const moveStep = (id: string, direction: "up" | "down") => {
    const index = config.steps.findIndex(s => s.id === id);
    if (index === -1) return;
    if (direction === "up" && index === 0) return;
    if (direction === "down" && index === config.steps.length - 1) return;

    const newSteps = [...config.steps];
    const targetIndex = direction === "up" ? index - 1 : index + 1;
    [newSteps[index], newSteps[targetIndex]] = [newSteps[targetIndex], newSteps[index]];

    onChange({
      ...config,
      steps: newSteps,
    });
  };

  return (
    <div className="bg-gray-800 rounded-lg p-4 space-y-3">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <input
            type="checkbox"
            checked={config.enabled}
            onChange={(e) => onChange({ ...config, enabled: e.target.checked })}
            className="cursor-pointer"
          />
          <h3 className="text-sm font-semibold text-gray-200">Loop Generation</h3>
        </div>
        <Button
          onClick={addStep}
          variant="secondary"
          className="text-xs px-2 py-1"
          disabled={!config.enabled}
        >
          + Add Step
        </Button>
      </div>

      {config.enabled && (
        <Select
          label="Decode Mode"
          options={[
            { value: "every", label: "Decode every step" },
            { value: "final-cheap", label: arch === "iris_3b" ? "Save RGB at every step" : "Final step full-decode, intermediates cheap VAE" },
            { value: "final-only", label: arch === "iris_3b" ? "Final step only (float RGB; image resize steps save without gallery)" : "Final step only (latent passthrough; image-upscale steps fall back to cheap VAE)" },
          ]}
          value={config.decodeMode ?? "every"}
          onChange={(e) => onChange({ ...config, decodeMode: e.target.value as "every" | "final-cheap" | "final-only" })}
        />
      )}

      {config.enabled && config.steps.length === 0 && (
        <div className="text-xs text-gray-400 text-center py-4">
          No loop steps configured. Click &quot;Add Step&quot; to create one.
        </div>
      )}

      {config.enabled && config.steps.map((step, index) => (
        <div
          key={step.id}
          className={`border rounded-lg transition-colors ${
            step.enabled ? "border-gray-600 bg-gray-750" : "border-gray-700 bg-gray-800 opacity-60"
          }`}
        >
          {/* Step Header */}
          <div className="flex items-center justify-between p-2 border-b border-gray-700">
            <div className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={step.enabled}
                onChange={(e) => updateStep(step.id, { enabled: e.target.checked })}
                className="cursor-pointer"
              />
              <button
                onClick={() => setExpandedStep(expandedStep === step.id ? null : step.id)}
                className="text-xs font-medium text-gray-200 hover:text-white"
              >
                Step {index + 1} {expandedStep === step.id ? "▼" : "▶"}
              </button>
            </div>
            <div className="flex items-center gap-1">
              <Button
                onClick={() => moveStep(step.id, "up")}
                variant="secondary"
                className="text-xs px-1 py-0.5"
                disabled={index === 0}
              >
                ↑
              </Button>
              <Button
                onClick={() => moveStep(step.id, "down")}
                variant="secondary"
                className="text-xs px-1 py-0.5"
                disabled={index === config.steps.length - 1}
              >
                ↓
              </Button>
              <Button
                onClick={() => duplicateStep(step)}
                variant="secondary"
                className="text-xs px-2 py-0.5"
              >
                Copy
              </Button>
              <Button
                onClick={() => removeStep(step.id)}
                variant="secondary"
                className="text-xs px-2 py-0.5"
              >
                Remove
              </Button>
            </div>
          </div>

          {/* Step Settings (Expanded) */}
          {expandedStep === step.id && (
            <div className="p-3 space-y-3">
              {/* Size Settings */}
              <div>
                <div className="flex items-center justify-between mb-2">
                  <h4 className="text-xs font-semibold text-gray-300">Size</h4>
                  <div className="flex gap-1">
                    <Button
                      onClick={() => updateStepSizeMode(step.id, "absolute")}
                      variant={step.sizeMode === "absolute" ? "primary" : "secondary"}
                      size="sm"
                      className="text-xs px-2 py-0.5"
                    >
                      Absolute
                    </Button>
                    <Button
                      onClick={() => updateStepSizeMode(step.id, "scale")}
                      variant={step.sizeMode === "scale" ? "primary" : "secondary"}
                      size="sm"
                      className="text-xs px-2 py-0.5"
                    >
                      Scale
                    </Button>
                  </div>
                </div>

                {step.sizeMode === "absolute" ? (
                  <div className="space-y-2">
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                      <Slider
                        label="Width"
                        value={step.width || mainWidth}
                        onChange={(e) => updateStepWithAspectRatio(step.id, "width", e)}
                        min={Math.ceil(64 / widthStep) * widthStep}
                        max={Math.max(widthStep, Math.floor(2048 / widthStep) * widthStep)}
                        step={widthStep}
                      />
                      <Slider
                        label="Height"
                        value={step.height || mainHeight}
                        onChange={(e) => updateStepWithAspectRatio(step.id, "height", e)}
                        min={Math.ceil(64 / heightStep) * heightStep}
                        max={Math.max(heightStep, Math.floor(2048 / heightStep) * heightStep)}
                        step={heightStep}
                      />
                    </div>
                    <div className="flex items-center gap-2">
                      <input
                        type="checkbox"
                        checked={step.linkAspectRatio}
                        onChange={(e) => updateStep(step.id, { linkAspectRatio: e.target.checked })}
                        className="cursor-pointer"
                      />
                      <label className="text-xs text-gray-400">Link to main aspect ratio</label>
                    </div>
                  </div>
                ) : (
                  <div>
                    <Slider
                      label={`Scale (${(() => {
                        const currentIndex = config.steps.findIndex(s => s.id === step.id);
                        let baseWidth = mainWidth;
                        let baseHeight = mainHeight;

                        if (currentIndex > 0) {
                          // Use previous step's output size as base
                          const prevStep = config.steps[currentIndex - 1];
                          baseWidth = prevStep.width || mainWidth;
                          baseHeight = prevStep.height || mainHeight;
                        }

                        const scale = step.scale || 1.0;
                        const outputWidth = roundDimension(baseWidth * scale, "width");
                        const outputHeight = roundDimension(baseHeight * scale, "height");
                        return `${outputWidth}x${outputHeight}`;
                      })()})`}
                      value={step.scale || 1.0}
                      onChange={(e) => updateStepScale(step.id, e)}
                      min={0.25}
                      max={4.0}
                      step={0.25}
                    />
                    <p className="text-xs text-gray-500 mt-1">
                      Base: {(() => {
                        // Calculate input size for this step (output of previous step)
                        const currentIndex = config.steps.findIndex(s => s.id === step.id);
                        if (currentIndex === 0) {
                          // First step uses main generation output
                          return `${mainWidth}x${mainHeight}`;
                        }
                        // Previous step's output size
                        const prevStep = config.steps[currentIndex - 1];
                        const prevWidth = prevStep.width || mainWidth;
                        const prevHeight = prevStep.height || mainHeight;
                        return `${prevWidth}x${prevHeight}`;
                      })()}
                    </p>
                  </div>
                )}

                <div className="mt-2 grid grid-cols-1 sm:grid-cols-2 gap-4">
                  <Select
                    label="Resize Mode"
                    options={[
                      { value: "image", label: "Resize Image" },
                      { value: "latent", label: arch === "iris_3b" ? "Resize Float RGB" : "Resize Latent" },
                    ]}
                    value={step.resizeMode}
                    onChange={(e) => updateStep(step.id, { resizeMode: e.target.value as "image" | "latent" })}
                  />
                  <Select
                    label="Resampling Method"
                    options={[
                      { value: "lanczos", label: "Lanczos (High Quality)" },
                      { value: "bicubic", label: "Bicubic" },
                      { value: "bilinear", label: "Bilinear" },
                      { value: "nearest", label: "Nearest (Pixelated)" },
                    ]}
                    value={step.resamplingMethod}
                    onChange={(e) => updateStep(step.id, { resamplingMethod: e.target.value as "lanczos" | "bicubic" | "bilinear" | "nearest" })}
                  />
                </div>
              </div>

              {/* Generation Settings */}
              <div>
                <h4 className="text-xs font-semibold text-gray-300 mb-2">Generation</h4>
                <div className="space-y-2">
                  <Slider
                    label="Denoising Strength"
                    value={step.denoisingStrength}
                    onChange={(e) => updateStep(step.id, { denoisingStrength: parseFloat(e.target.value) })}
                    min={0}
                    max={1}
                    step={0.05}
                  />
                  <div className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      checked={step.doFullSteps}
                      onChange={(e) => updateStep(step.id, { doFullSteps: e.target.checked })}
                      className="cursor-pointer"
                    />
                    <label className="text-xs text-gray-400">Do Full Steps (ignore denoising for step count)</label>
                  </div>
                  <div className="space-y-2">
                    <div className="flex items-center gap-2">
                      <input
                        type="checkbox"
                        checked={step.use_main_sampling ?? step.useMainSettings ?? true}
                        onChange={(e) => updateStep(step.id, { use_main_sampling: e.target.checked })}
                        className="cursor-pointer"
                      />
                      <label className="text-xs text-gray-400">Use Main Sampling (steps, CFG, sampler, scheduler, seed)</label>
                    </div>
                    <div className="flex items-center gap-2">
                      <input
                        type="checkbox"
                        checked={step.use_main_cfg_schedule ?? step.useMainSettings ?? true}
                        onChange={(e) => updateStep(step.id, { use_main_cfg_schedule: e.target.checked })}
                        className="cursor-pointer"
                      />
                      <label className="text-xs text-gray-400">Use Main Advanced CFG</label>
                    </div>
                    <div className="flex items-center gap-2">
                      <input
                        type="checkbox"
                        checked={step.use_main_nag ?? step.useMainSettings ?? true}
                        onChange={(e) => updateStep(step.id, { use_main_nag: e.target.checked })}
                        className="cursor-pointer"
                      />
                      <label className="text-xs text-gray-400">Use Main NAG</label>
                    </div>
                    <div className="flex items-center gap-2">
                      <input
                        type="checkbox"
                        checked={step.useMainLoRAs}
                        onChange={(e) => updateStep(step.id, { useMainLoRAs: e.target.checked })}
                        className="cursor-pointer"
                      />
                      <label className="text-xs text-gray-400">Use Main LoRAs</label>
                    </div>
                    <div className="flex items-center gap-2">
                      <input
                        type="checkbox"
                        checked={step.useMainControlNets}
                        onChange={(e) => updateStep(step.id, { useMainControlNets: e.target.checked })}
                        className="cursor-pointer"
                      />
                      <label className="text-xs text-gray-400">Use Main ControlNets</label>
                    </div>
                    <div className="flex items-center gap-2">
                      <input
                        type="checkbox"
                        checked={step.useMainRefImages ?? true}
                        onChange={(e) => updateStep(step.id, { useMainRefImages: e.target.checked })}
                        className="cursor-pointer"
                      />
                      <label className="text-xs text-gray-400">Use Main Reference Images</label>
                    </div>
                  </div>

                  {(!step.use_main_sampling || !step.use_main_cfg_schedule || !step.use_main_nag) && (
                    <div className="space-y-3 mt-2">
                      {!step.use_main_sampling && (
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                        <Slider
                          label="Steps"
                          value={step.steps || 20}
                          onChange={(e) => updateStep(step.id, { steps: parseInt(e.target.value) })}
                          min={1}
                          max={150}
                          step={1}
                        />
                        <Slider
                          label="CFG Scale"
                          value={step.cfgScale || 7}
                          onChange={(e) => updateStep(step.id, { cfgScale: parseFloat(e.target.value) })}
                          min={1}
                          max={30}
                          step={0.5}
                        />
                      </div>
                      )}

                      {/* Advanced CFG Settings for Loop Step */}
                      {!step.use_main_cfg_schedule && showAdvancedCFG && !step.nag_enable && (
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                          {/* Dynamic CFG Scheduling */}
                          <div className="space-y-3">
                              <label className="block text-sm font-medium text-gray-300">
                                Dynamic CFG Schedule
                              </label>
                              <select
                                value={step.cfg_schedule_type || "constant"}
                                onChange={(e) => updateStep(step.id, { cfg_schedule_type: e.target.value })}
                                className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded-md text-white focus:outline-none focus:ring-2 focus:ring-blue-500"
                              >
                                <option value="constant">Constant (no scheduling)</option>
                                <option value="linear">Linear (noise → clean)</option>
                                <option value="quadratic">Quadratic (noise → clean)</option>
                                <option value="cosine">Cosine (noise → clean)</option>
                                <option value="exponential">Exponential (noise → clean)</option>
                                <option value="snr_based">SNR-Based Adaptive</option>
                              </select>

                              {step.cfg_schedule_type && step.cfg_schedule_type !== "constant" && step.cfg_schedule_type !== "snr_based" && (
                                <>
                                  <Slider
                                    label="CFG Start (noise)"
                                    value={step.cfg_schedule_min ?? 1.0}
                                    onChange={(e) => updateStep(step.id, { cfg_schedule_min: parseFloat(e.target.value) })}
                                    min={1}
                                    max={15}
                                    step={0.5}
                                  />
                                  <Slider
                                    label="CFG End (clean)"
                                    value={step.cfg_schedule_max ?? step.cfgScale ?? 7.0}
                                    onChange={(e) => updateStep(step.id, { cfg_schedule_max: parseFloat(e.target.value) })}
                                    min={1}
                                    max={30}
                                    step={0.5}
                                  />
                                  {(step.cfg_schedule_type === "quadratic" || step.cfg_schedule_type === "exponential") && (
                                    <Slider
                                      label="Power (curve steepness)"
                                      value={step.cfg_schedule_power ?? 2.0}
                                      onChange={(e) => updateStep(step.id, { cfg_schedule_power: parseFloat(e.target.value) })}
                                      min={0.5}
                                      max={4.0}
                                      step={0.1}
                                    />
                                  )}
                                </>
                              )}
                              {step.cfg_schedule_type === "snr_based" && (
                                <Slider
                                  label="SNR Alpha (0=off, 0.1-0.5 typical)"
                                  value={step.cfg_rescale_snr_alpha ?? 0.0}
                                  onChange={(e) => updateStep(step.id, { cfg_rescale_snr_alpha: parseFloat(e.target.value) })}
                                  min={0}
                                  max={1.0}
                                  step={0.05}
                                />
                              )}
                            </div>

                            {/* Dynamic Thresholding */}
                            <div className="space-y-3">
                              <div className="flex items-center gap-2">
                                <input
                                  type="checkbox"
                                  checked={(step.dynamic_threshold_percentile ?? 0) > 0}
                                  onChange={(e) => updateStep(step.id, {
                                    dynamic_threshold_percentile: e.target.checked ? 99.5 : 0
                                  })}
                                  className="w-4 h-4 text-blue-600 bg-gray-700 border-gray-600 rounded focus:ring-blue-500 focus:ring-2"
                                />
                                <label className="text-sm font-medium text-gray-300">
                                  Dynamic Thresholding
                                </label>
                              </div>
                              {(step.dynamic_threshold_percentile ?? 0) > 0 && (
                                <>
                                  <Slider
                                    label="Threshold Percentile"
                                    value={step.dynamic_threshold_percentile ?? 99.5}
                                    onChange={(e) => updateStep(step.id, { dynamic_threshold_percentile: parseFloat(e.target.value) })}
                                    min={90}
                                    max={100}
                                    step={0.5}
                                  />
                                  <Slider
                                    label="Mimic Scale (static clamp)"
                                    value={step.dynamic_threshold_mimic_scale ?? 7.0}
                                    onChange={(e) => updateStep(step.id, { dynamic_threshold_mimic_scale: parseFloat(e.target.value) })}
                                    min={1}
                                    max={30}
                                    step={0.5}
                                  />
                                </>
                              )}
                            </div>
                        </div>
                      )}

                      {/* NAG (Normalized Attention Guidance) */}
                      {!step.use_main_nag && showAdvancedCFG && (
                        <div className="space-y-3">
                          <div className="flex items-center gap-2">
                            <input
                              type="checkbox"
                              checked={step.nag_enable ?? false}
                              onChange={(e) => updateStep(step.id, { nag_enable: e.target.checked })}
                              className="w-4 h-4 text-blue-600 bg-gray-700 border-gray-600 rounded focus:ring-blue-500 focus:ring-2"
                            />
                            <label className="text-sm font-medium text-gray-300">
                              NAG (Normalized Attention Guidance)
                            </label>
                          </div>
                          {step.nag_enable && (
                            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                              <Slider
                                label="NAG Scale"
                                value={step.nag_scale ?? 5.0}
                                onChange={(e) => updateStep(step.id, { nag_scale: parseFloat(e.target.value) })}
                                min={1}
                                max={10}
                                step={0.5}
                              />
                              <Slider
                                label="NAG Tau (normalization threshold)"
                                value={step.nag_tau ?? 3.5}
                                onChange={(e) => updateStep(step.id, { nag_tau: parseFloat(e.target.value) })}
                                min={1.0}
                                max={5.0}
                                step={0.1}
                              />
                              <Slider
                                label="NAG Alpha (blending factor)"
                                value={step.nag_alpha ?? 0.25}
                                onChange={(e) => updateStep(step.id, { nag_alpha: parseFloat(e.target.value) })}
                                min={0.05}
                                max={1.0}
                                step={0.05}
                              />
                              <Slider
                                label="NAG Sigma End"
                                value={step.nag_sigma_end ?? 3.0}
                                onChange={(e) => updateStep(step.id, { nag_sigma_end: parseFloat(e.target.value) })}
                                min={0.0}
                                max={5.0}
                                step={0.1}
                              />
                            </div>
                          )}
                        </div>
                      )}

                      {!step.use_main_sampling && (
                      <>
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                        <Select
                          label="Sampler"
                          value={step.sampler || ""}
                          onChange={(e) => updateStep(step.id, { sampler: e.target.value })}
                          options={samplers.map(s => ({ value: s.id, label: s.name }))}
                        />
                        <Select
                          label="Scheduler"
                          value={step.scheduleType || ""}
                          onChange={(e) => updateStep(step.id, { scheduleType: e.target.value })}
                          options={scheduleTypes.map(s => ({ value: s.id, label: s.name }))}
                        />
                      </div>
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                        <div>
                          <label className="block text-sm font-medium text-gray-300 mb-1">
                            Seed
                          </label>
                          <div className="flex gap-2">
                            <Input
                              type="number"
                              value={step.seed ?? -1}
                              onChange={(e) => updateStep(step.id, { seed: parseInt(e.target.value) })}
                              className="flex-1"
                            />
                            <Button
                              onClick={() => updateStep(step.id, { seed: Math.floor(Math.random() * 2147483647) })}
                              variant="secondary"
                              size="sm"
                              title="Random seed"
                            >
                              🎲
                            </Button>
                            <Button
                              onClick={() => updateStep(step.id, { seed: -1 })}
                              variant="secondary"
                              size="sm"
                              title="Reset to random (-1)"
                            >
                              -1
                            </Button>
                          </div>
                        </div>
                        <div>
                          <label className="block text-sm font-medium text-gray-300 mb-1">
                            Ancestral Seed
                          </label>
                          <div className="flex gap-2">
                            <Input
                              type="number"
                              value={step.ancestralSeed ?? -1}
                              onChange={(e) => updateStep(step.id, { ancestralSeed: parseInt(e.target.value) })}
                              className="flex-1"
                              placeholder="-1 (use main)"
                            />
                            <Button
                              onClick={() => updateStep(step.id, { ancestralSeed: Math.floor(Math.random() * 2147483647) })}
                              variant="secondary"
                              size="sm"
                              title="Random ancestral seed"
                            >
                              🎲
                            </Button>
                            <Button
                              onClick={() => updateStep(step.id, { ancestralSeed: -1 })}
                              variant="secondary"
                              size="sm"
                              title="Use main seed (-1)"
                            >
                              -1
                            </Button>
                          </div>
                        </div>
                      </div>
                      </>
                      )}
                    </div>
                  )}
                </div>
              </div>

              {/* ControlNet (only shown when not using main ControlNets) */}
              {!step.useMainControlNets && (
                <div>
                  <h4 className="text-xs font-semibold text-gray-300 mb-2">ControlNet for Loop Step</h4>
                  <div className="space-y-2">
                    <ControlNetSelector
                      value={step.controlnets.map(cn => ({
                        model_path: cn.model_path,
                        image_base64: cn.image_base64,
                        strength: cn.strength,
                        start_step: cn.start_step,
                        end_step: cn.end_step,
                        layer_weights: cn.layer_weights,
                        prompt: cn.prompt,
                        is_lllite: cn.is_lllite,
                        is_reference_guide: cn.is_reference_guide,
                        preprocessor: cn.preprocessor,
                        enable_preprocessor: cn.enable_preprocessor,
                        is_style_transfer: cn.is_style_transfer,
                        style_adain_strength: cn.style_adain_strength,
                        style_blocks: cn.style_blocks,
                        style_low_scale_end: cn.style_low_scale_end,
                        style_beta: cn.style_beta,
                        style_value_mode: cn.style_value_mode,
                        style_ref_value_mix: cn.style_ref_value_mix,
                        style_late_release: cn.style_late_release,
                        style_rope_offset: cn.style_rope_offset,
                        style_combine_mode: cn.style_combine_mode,
                        style_guidance_scale: cn.style_guidance_scale,
                      }))}
                      onChange={(controlnets) => {
                        // Map ControlNets from selector and preserve useLoopImage flag by model_path
                        const useLoopImageMap = new Map<string, boolean>();
                        step.controlnets.forEach(cn => {
                          useLoopImageMap.set(cn.model_path, cn.useLoopImage);
                        });

                        updateStep(step.id, {
                          controlnets: controlnets.map((cn) => ({
                            ...cn,
                            // Use existing useLoopImage for same model, otherwise default to true
                            useLoopImage: useLoopImageMap.get(cn.model_path) ?? true,
                          }))
                        });
                      }}
                      storageKey={`loop_controlnet_${step.id}`}
                      hideImageInput={step.controlnets.every(cn => cn.useLoopImage ?? true)}
                      imageInputOverride={step.controlnets.length > 0 ? (
                        <div className="space-y-1 mb-2">
                          <div className="flex items-center gap-2">
                            <input
                              type="checkbox"
                              checked={step.controlnets.every(cn => cn.useLoopImage ?? true)}
                              onChange={(e) => {
                                updateStep(step.id, {
                                  controlnets: step.controlnets.map(cn => ({
                                    ...cn,
                                    useLoopImage: e.target.checked,
                                  }))
                                });
                              }}
                              className="cursor-pointer"
                            />
                            <label className="text-xs text-gray-400 cursor-pointer">
                              ✅ Use loop output as ControlNet reference
                            </label>
                          </div>
                          <p className="text-xs text-gray-500">
                            Note: Loop output image will be used at its original resolution (no upscaling). Applies to all {step.controlnets.length} ControlNet(s).
                          </p>
                        </div>
                      ) : undefined}
                    />
                  </div>
                </div>
              )}

              {/* Inpaint Specific */}
              {mode === "inpaint" && (
                <div>
                  <div className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      checked={step.keepMask ?? true}
                      onChange={(e) => updateStep(step.id, { keepMask: e.target.checked })}
                      className="cursor-pointer"
                    />
                    <label className="text-xs text-gray-400">Keep and scale mask from main generation</label>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      ))}
    </div>
  );
}
