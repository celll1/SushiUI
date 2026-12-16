"use client";

import AdvancedCfgControls from "./AdvancedCfgControls";

import AnimaOptimizationControls from "../common/AnimaOptimizationControls";
import NegativeAttentionControls from "../common/NegativeAttentionControls";
import FixedConditionKVControls from "../common/FixedConditionKVControls";

import RuntimeTextQuantization from "./RuntimeTextQuantization";
import { runtimeInt8Description } from "@/utils/archConstraints";
import { scheduleOptionsForArch, normalizeScheduleValueForArch } from "@/utils/animaSchedule";


import { useState, useEffect, useCallback, useMemo, useRef } from "react";
import { usePathname, useSearchParams } from "next/navigation";
import { ChevronLeft, ChevronRight, X, RotateCcw } from "lucide-react";
import Card from "../common/Card";
import TabbedOptions from "../common/TabbedOptions";
import Input from "../common/Input";
import NumberInput from "../common/NumberInput";
import { AceMusicEndingControls } from "./AceMusicAudioControls";
import AceMusicReferencePhrase, {
  AceMusicEditLyricsInput, AceMusicReferenceStartInput, aceMusicReferenceStart,
} from "./AceMusicReferencePhrase";
import { AceMusicGuideControls, aceMusicGuideOptional } from "./AceMusicGuideControls";
import TextareaWithTagSuggestions from "../common/TextareaWithTagSuggestions";
import Textarea, {
  GENERATION_LYRICS_HEIGHT_KEY,
  GENERATION_NEGATIVE_PROMPT_HEIGHT_KEY,
  GENERATION_PROMPT_HEIGHT_KEY,
} from "../common/Textarea";
import Button from "../common/Button";
import Slider from "../common/Slider";
import Select from "../common/Select";
import ModelLoadSection from "../common/ModelLoadSection";
import OrderedSampleReferences from "../training/OrderedSampleReferences";
import { useIrisGenerationReferences } from "./useIrisGenerationReferences";
import LoRASelector from "../common/LoRASelector";
import ControlNetSelector from "../common/ControlNetSelector";
import GenerationQueue from "../common/GenerationQueue";
import GenerationLeadGrid from "../common/GenerationLeadGrid";
import ResizableColumns, {
  GENERATION_PREVIEW_QUEUE_SPLIT_KEY,
  GENERATION_WORKSPACE_SPLIT_KEY,
} from "../common/ResizableColumns";
import OutpaintPlacementCanvas, { OutpaintPlacementParams } from "./OutpaintPlacementCanvas";
import OutpaintTimeline from "./OutpaintTimeline";
import AudioWaveformEditor, { type AudioWaveformEditorProps } from "../common/AudioWaveformEditor";
import { selectionToTrim, trimToSelection } from "@/utils/audioWaveform";
import QuantizedGemmSelect from "./QuantizedGemmSelect";
import IrisRuntimeQuantizationNotice from "./IrisRuntimeQuantizationNotice";
import IrisCompileNotice from "./IrisCompileNotice";
import IrisTextEncoderQuantizationSelect from "./IrisTextEncoderQuantizationSelect";
import MiniMaxH3ReferenceSelector from "../common/MiniMaxH3ReferenceSelector";
import H3PromptAssist from "../common/H3PromptAssist";
import Qwen21PromptUpsample from "../common/Qwen21PromptUpsample";
import MingPromptUpsample from "../common/MingPromptUpsample";
import { maybeUpsampleMingPrompt } from "@/utils/mingPromptUpsample";
import QwenPartitionControls from "../common/QwenPartitionControls";
import MingPartitionControls from "../common/MingPartitionControls";
import AnimaPartitionControls from "../common/AnimaPartitionControls";
import SDPartitionControls from "../common/SDPartitionControls";
import { imageDefaultsArchKey } from "@/utils/archConstraints";
import MingOutputGroups from "../common/MingOutputGroups";
import OutpaintCommitControls from "../common/OutpaintCommitControls";
import MossImageCacheControls from "../common/MossImageCacheControls";
import MossImageControls, { useMossImageBlockSwap } from "../common/MossImageControls";
import MingLayerControls from "../common/MingLayerControls";
import ImageViewer from "../common/ImageViewer";
import AudioPlayer from "../media/AudioPlayer";
import VideoPlayer from "../media/VideoPlayer";
import PartitionImage from "../common/PartitionImage";
import PostEditControls from "../common/PostEditControls";
import VideoAccelerationControls from "../common/VideoAccelerationControls";
import { PostEditState, NEUTRAL_POST_EDIT, buildFilterString } from "@/utils/postEdit";
import { usePostEditPreview } from "@/hooks/usePostEditPreview";
import { useSmoothProgress } from "@/hooks/useSmoothProgress";
import { useGenerationPanelProgress } from "@/hooks/useGenerationPanelProgress";
import { useVideoPlayhead } from "@/hooks/useVideoPlayhead";
import { releaseVideoFrameGrabber } from "@/utils/videoFrameGrabber";
import {
  getSamplers,
  getScheduleTypes,
  getControlNets,
  cancelGeneration,
  OutpaintParams as ApiOutpaintParams,
  OutpaintVideoParams,
  OutpaintAudioParams,
  LoRAConfig,
  ControlNetConfig,
  unetQuantizationOptions,
  normalizeUnetQuantization, normalizeIrisGenerationSwap,
  transformerQuantizationLabel,
  videoOutpaintPlacements,
  audioOutpaintPlacements,
  outpaintVideoDefaultsForArch,
  fitVideoCanvas,
  videoCanvasRule,
  videoCanvasAxisBounds,
  videoMinInferenceSteps,
  videoCanvasExceedsEnvelope,
  archSupportsFeature,
  archAcceptsNegativePrompt,
  snapUpValidVideoFrameCount,
  VIDEO_BLOCK_SWAP_MAX,
} from "@/utils/api";
import { createH3ReferenceInventory, maybeTransformH3PromptForGeneration } from "@/utils/h3PromptAssist";
import { maybeUpsampleQwen21Prompt } from "@/utils/qwen21PromptUpsample";
import { resolveBound } from "@/utils/paramBounds";
import { readGlobalAttentionType } from "@/utils/attentionSettings";
import { readStoredGenerationDisplaySettings } from "@/utils/generationDisplaySettings";
import { saveTempImage, loadTempImage, deleteTempImageRef } from "@/utils/tempImageStorage";
import {
  deleteMediaInput,
  loadMediaInput,
  OUTPAINT_VIDEO_INPUT_KEY,
  saveMediaInput,
} from "@/utils/mediaInputStorage";
import { previewStorageKeys, loadVideoPreview, saveVideoPreview, playbackUrlOf, loadAudioPreview, saveAudioPreview, saveImagePreview, clearVideoPreview, clearAudioPreview, clearImagePreview, outputExists, stripCacheBuster, withCacheBuster, imagePreviewGone } from "@/utils/previewStorage";
import { sendToPanel, sendImageToImg2Img, sendImageToInpaint, sendImageToUpscale, fetchUrlToFile, sendVideoToOutpaint, sendVideoToInpaint, sendVideoToReference, sendAudioToOutpaint, sendAudioToImg2Img } from "@/utils/sendHelpers";
import { OUTPAINT_VIDEO_PLACEMENT_RESET, type HeldOutpaintVideoPatch, type SentVideoSource, readHeldOutpaintVideoPatch, sameClip, writeHeldOutpaintVideoPatch, SENT_VIDEO_SOURCE_STORAGE_KEYS, applyPendingPatch, frameRateMismatchNote, pendingAudioPatch, pendingOutpaintVideoPatch, pendingPatchReady, readSentVideoSource, sentVideoSourceFor, sentVideoSourceForClip, usePendingMedia, videoUploadFor, writeSentVideoSource } from "@/utils/mediaTransfer";
import { clipSignatureOf } from "@/utils/videoMaskPersistence";
import { AUDIO_SEND_GRID } from "@/utils/mediaSendTargets";
import { fixFloatingPointParams } from "@/utils/numberUtils";
import { useStartup } from "@/contexts/StartupContext";
import { queueItemBelongsToPanel, useGenerationQueue } from "@/contexts/GenerationQueueContext";
import { clearForExternal } from "@/utils/externalGenerations";
import SendToStudioButton from "../studio/SendToStudioButton";

// Extends the image OutpaintParams with the video (outpaint_vid, LTX-2.3)
// AND audio (outpaint_aud, ACE-Step 1.5 extend) fields. A single unified
// `params` object is used for all three modalities -- same convention as
// Txt2ImgPanel/Img2ImgPanel's isVideo/isAudio branches -- so most fields
// (prompt/negative_prompt/width/height/seed/vae_path/text_encoder_path/
// fbcache_*/spectrum_*) are reused as-is: their numeric defaults are
// IDENTICAL between OUTPAINT_DEFAULTS (derived from INPAINT_DEFAULTS),
// OUTPAINT_VIDEO_DEFAULTS (derived from VIDEO_GEN_DEFAULTS), and
// OUTPAINT_AUDIO_DEFAULTS (derived from AUD2AUD_DEFAULTS), and mean the same
// thing across whichever routes accept them (e.g. `guidance_scale` defaults
// to 1.0 in both the video and audio dicts).
//
// `blocks_to_swap` is the one exception: the IMAGE route gates it behind a
// separate `enable_block_swap` boolean (default magnitude 20, ignored unless
// the flag is set), while the VIDEO route has no such flag -- `blocks_to_swap`
// alone is the enable signal (0 = off) with a different default (0). Sharing
// the same field across modes would silently carry the image mode's value
// into a video request (or vice versa) on a tab switch, so video keeps its
// own `video_blocks_to_swap` field instead.
interface OutpaintPanelParams extends ApiOutpaintParams {
  canvas_width: number;
  canvas_height: number;
  frame_rate?: number;
  num_inference_steps?: number;
  guidance_scale?: number;
  num_videos_per_prompt?: number;
  max_sequence_length?: number;
  audio_enable?: boolean;
  total_frames?: number;
  input_offset_frames?: number;
  input_trim_start_frames?: number;
  input_trim_end_frames?: number;
  outpaint_video_audio_mode?: "regenerate" | "preserve_input";
  // PANEL-LOCAL, never sent: which architecture `outpaint_video_audio_mode`
  // above was last resolved FOR. The backend default for that field is
  // per-architecture (`outpaint_video_arch_overlays`), so a value stored from
  // a session with a different model loaded is not a preference, it is a
  // stale default -- this marker is what tells the two apart, so switching
  // architecture re-resolves while a deliberate choice on the CURRENT
  // architecture survives reloads.
  outpaint_video_audio_mode_arch?: string | null;
  video_lossless?: boolean;
  video_blocks_to_swap?: number;
  lyrics?: string;
  inference_steps?: number;
  shift?: number;
  vocal_language?: string;
  total_duration?: number;
  input_offset_sec?: number;
  input_trim_start_sec?: number;
  input_trim_end_sec?: number;
  // --- Audio temporal outpaint, MiniMax Music 3 extend only ---
  // `music3_num_inference_steps`/`flow_guidance_scale` are already declared
  // on `GenerationParams` (inherited via `ApiOutpaintParams`) -- the same
  // fields Txt2ImgPanel's txt2aud branch uses, reused here rather than
  // duplicated. `extend_duration_sec` has no GenerationParams equivalent
  // (txt2aud's `audio_duration` means something different -- a whole new
  // song's length, not an increment), so it is declared fresh here.
  extend_duration_sec?: number;
  // ACE Music extend join (UI state): "auto" omits ace_music_extend_from_sec, "end" sends the song length,
  // "point" sends ace_music_extend_point_sec.
  ace_music_extend_from?: "auto" | "end" | "point";
  ace_music_extend_point_sec?: number | null;
  ace_music_edit_score?: string;
  ace_music_edit_lyrics?: string;
  ace_music_reference_strength?: number;
  ace_music_reference_start_sec?: number | null;
  ace_music_reference_seconds?: number | null;
  ace_music_guide_strength?: number;
  ace_music_render_mode?: "windowed" | "whole";
  ace_music_guide_span?: number;
  ace_music_guide_start_sec?: number | null;
  ace_music_guide_seconds?: number | null;
  ace_music_guide_image_id?: number | null;
  // ACE Music placement (UI state, sent as `placement`) and the extend_backward (intro) search controls.
  ace_music_placement?: "extend_forward" | "extend_backward";
  ace_music_prepend_candidates?: number;
  ace_music_prepend_score_sec?: number;
  ace_music_prepend_transition_sec?: number;
  ace_music_prepend_intro_tag?: boolean;
  // FBCache / Spectrum forecasting. Declared here because the panel reads and
  // writes them; they were used without being declared, which the LoRA
  // "apply recommended settings" path (which assigns fbcache_enable /
  // spectrum_enable) would otherwise have turned into a type error.
  fbcache_enable?: boolean;
  fbcache_threshold?: number;
  fbcache_warmup_steps?: number;
  fbcache_cache_branch?: number;
  spectrum_enable?: boolean;
  spectrum_w?: number;
  spectrum_w_decay?: number;
  spectrum_delta_cap?: number;
  spectrum_m?: number;
  spectrum_lam?: number;
  spectrum_warmup_steps?: number;
  spectrum_window_size?: number;
  spectrum_flex_window?: number;
  spectrum_tail?: number;
  spectrum_feature_mode?: string;
  spectrum_cache_branch?: number;
  spectrum_max_cache?: number;
}

// A new input clip starts unplaced and untrimmed.
const OUTPAINT_AUDIO_PLACEMENT_RESET = {
  input_offset_sec: 0, input_trim_start_sec: 0, input_trim_end_sec: 0,
  ace_music_extend_from: "auto" as const, ace_music_extend_point_sec: null,
  ace_music_placement: "extend_forward" as const,
};

// Mirrors backend OUTPAINT_DEFAULTS (backend/api/param_defaults.py) --
// derived from the full inpaint parameter set + the placement fields --
// plus OUTPAINT_VIDEO_DEFAULTS (derived from VIDEO_GEN_DEFAULTS) for the
// video branch and OUTPAINT_AUDIO_DEFAULTS (derived from AUD2AUD_DEFAULTS)
// for the audio branch. This object is a fallback only; on mount it is
// overridden by generationDefaults.outpaint / .outpaint_vid / .outpaint_aud
// fetched from GET /schema/generation-defaults (single source of truth),
// unless the user already has localStorage state.

const DEFAULT_PARAMS: OutpaintPanelParams = {
  prompt: "",
  ming_image_01_layers: undefined,
  anima_cfg_batch: undefined,
  anima_fuse_pointwise: undefined,
  anima_reuse_allocator: undefined,
  negative_attention_routing: undefined,
  negative_attention_scale: undefined,
  cross_attention_kv_cache: undefined,
  cross_attention_kv_cache_max_mb: undefined,
  moss_image_options: undefined,
  ming_image_01_partition: undefined,
  anima_partition: undefined,
  sd_partition: undefined,
  qwen_image_21_partition: undefined,
  negative_prompt: "",
  steps: 20,
  cfg_scale: 7.0,
  sampler: "euler",
  schedule_type: "uniform",
  seed: -1,
  ancestral_seed: -1,
  // Outpaint's default is full-strength generation of the surrounding canvas
  // (the placed region is preserved via the final pixel paste regardless).
  denoising_strength: 1.0,
  img2img_fix_steps: true,
  vae_drift_correction: false,
  mask_blur: 4,
  inpaint_full_res: false,
  inpaint_full_res_padding: 32,
  inpaint_fill_mode: "original",
  inpaint_fill_strength: 1.0,
  inpaint_blur_strength: 1.0,
  region_prompt: "",
  region_negative_prompt: "",
  region_prompt_strength: 1.0,
  region_prompt_method: "cfg",
  region_mask_feather: 0.0,
  seam_structure_strength: 0.0,
  seam_structure_depth: 6.0,
  seam_structure_end: 0.70,
  seam_structure_saliency: 2.0,
  seam_structure_max_area: 0.25,
  boundary_relax_strength: 0.0,
  boundary_relax_width: 3.0,
  boundary_relax_noise: 0.35,
  boundary_relax_full_until: 0.37,
  boundary_relax_end: 0.55,
  boundary_relax_paste: "feather",
  outpaint_controlnet_enable: false,
  outpaint_controlnet_mode: "crop_mask",
  outpaint_controlnet_model: "",
  outpaint_controlnet_detector: "canny",
  outpaint_controlnet_scale: 0.6,
  outpaint_controlnet_guidance_start: 0.0,
  outpaint_controlnet_guidance_end: 0.55,
  outpaint_controlnet_depth: 160,
  outpaint_controlnet_taper: 2.0,
  outpaint_controlnet_corner_radius_px: 0.0,
  outpaint_controlnet_corner_gate_radius_px: 0.0,
  outpaint_controlnet_corner_gate_min: 1.0,
  outpaint_pin_corner_relax_radius_px: 0.0,
  outpaint_pin_corner_relax_min: 1.0,
  outpaint_seam_membrane: false,
  outpaint_seam_membrane_band: 0,
  outpaint_seam_tone_strength: 0.0,
  outpaint_seam_tone_band: 0,
  outpaint_seam_offset_prop: 0.0,
  outpaint_boundary_color_strength: 0.25,
  outpaint_resample_count: 1,
  outpaint_jump_length: 4,
  outpaint_paste_feather_px: 24,
  outpaint_preserve_mode: "exact",
  outpaint_preview_unpinned_x0: false,
  resize_mode: "image",
  resampling_method: "lanczos",
  prompt_chunking_mode: "a1111",
  max_prompt_chunks: 0,
  loras: [],
  controlnets: [],
  cfg_schedule_type: "constant",
  cfg_schedule_min: 1.0,
  cfg_schedule_max: undefined,
  cfg_schedule_power: 2.0,
  cfg_rescale_snr_alpha: 0.0,
  cfg_initial_update_enabled: undefined,
  cfg_initial_update_max_rms: undefined,
  cfg_initial_update_sigma_min: undefined,
  cfg_guidance_interval_enabled: undefined,
  cfg_guidance_interval_sigma_max: undefined,
  dynamic_threshold_percentile: 0.0,
  dynamic_threshold_mimic_scale: 7.0,
  nag_enable: false,
  nag_scale: 5.0,
  nag_tau: 3.5,
  nag_alpha: 0.25,
  nag_sigma_end: 3.0,
  nag_negative_prompt: "",
  attention_type: "normal",
  unet_quantization: null,
  quantized_gemm_mode: null,
  original_size_w: 0,
  original_size_h: 0,
  original_size_scale: 1.0,
  text_encoder_quantization: null,
  cpu_text_encoding: false,
  use_torch_compile: false,
  keep_models_hot: false,
  vae_tiling: false,
  vae_tile_threshold: 0,
  vae_tile_mode: "blend",
  vae_tile_global_norm: false,
  color_flatten_strength: 0,
  flatten_in_loop: false,
  flatten_in_loop_last_steps: 3,
  flatten_in_loop_min_region: 0.02,
  spectrum_enable: false,
  fbcache_enable: false,
  fbcache_threshold: 0.12,
  fbcache_warmup_steps: 1,
  fbcache_cache_branch: 1,
  spectrum_w: 0.5,
  spectrum_w_decay: 0.0,
  spectrum_delta_cap: 0.0,
  spectrum_m: 4,
  spectrum_lam: 0.1,
  spectrum_warmup_steps: 3,
  spectrum_window_size: 4,
  spectrum_flex_window: 0.75,
  spectrum_tail: 0.12,
  spectrum_feature_mode: "output",
  spectrum_cache_branch: 1,
  spectrum_max_cache: 0,
  preview_predicted_x0: false,
  preview_decoder: "matrix",
  vision_encoder_path: null,
  vae_path: null,
  text_encoder_path: null,
  pid_sr_output: "4x",
  pid_use_gemma: false,
  pid_low_vram: false,
  pid_tile_native: 512,
  pid_tile_overlap_ratio: 0.25,
  pid_fast_large_decode: false,
  enable_block_swap: false,
  blocks_to_swap: 20,
  use_pinned_memory: false,
  block_swap_h2d_only: false,
  block_swap_ring_size: 2,
  loop_decode: "full",
  skip_gallery: false,
  canvas_width: 1536,
  canvas_height: 1536,
  place_x: 0,
  place_y: 0,
  place_width: 0,
  place_height: 0,
  input_crop_x: 0,
  input_crop_y: 0,
  input_crop_w: 0,
  input_crop_h: 0,
  outpaint_fill_mode: "replicate",
  width: 768,
  height: 512,
  frame_rate: 24.0,
  num_inference_steps: 8,
  guidance_scale: 1.0,
  num_videos_per_prompt: 1,
  max_sequence_length: 1024,
  audio_enable: true,
  total_frames: 121,
  input_offset_frames: 0,
  input_trim_start_frames: 0,
  input_trim_end_frames: 0,
  outpaint_video_audio_mode: "regenerate",
  outpaint_video_audio_mode_arch: null,
  video_lossless: false,
  video_blocks_to_swap: 0,
  fuse_output_proj: false,
  lyrics: "",
  inference_steps: 8,
  shift: 3.0,
  vocal_language: "en",
  total_duration: 60.0,
  input_offset_sec: 0.0,
  input_trim_start_sec: 0.0,
  input_trim_end_sec: 0.0,
  // --- Audio temporal outpaint, MiniMax Music 3 extend only ---
  // Mirrors param_defaults.py's OUTPAINT_AUDIO_ARCH_OVERLAYS["minimax_music3"]
  // as the fallback before GET /schema/generation-defaults answers (see the
  // resolution effect below, mirroring Txt2ImgPanel's identical pattern).
  extend_duration_sec: 30.0,
  music3_num_inference_steps: 30,
  flow_guidance_scale: 1.7,
  // Automatic = OUTPAINT_AUDIO_ARCH_OVERLAYS["ace_music"]["ace_music_extend_from_sec"] (null).
  ace_music_extend_from: "auto",
  ace_music_extend_point_sec: null,
  // Fallback mirroring AUD2AUD_GEN_ARCH_OVERLAYS["ace_music"].
  ace_music_end_allowance_sec: 10.0,
  ace_music_end_fade_sec: 2.0,
  ace_music_edit_score: "",
  ace_music_edit_lyrics: "",
  ace_music_reference_strength: 0.0,
  ace_music_reference_start_sec: null,
  ace_music_reference_seconds: null,
  ace_music_guide_strength: 0.0,
  ace_music_render_mode: "whole",
  ace_music_guide_span: 0.3,
  ace_music_guide_start_sec: null,
  ace_music_guide_seconds: null,
  ace_music_guide_image_id: null,
  ace_music_placement: "extend_forward",
  // Fallback mirroring OUTPAINT_AUDIO_ARCH_OVERLAYS["ace_music"].
  ace_music_prepend_candidates: 4,
  ace_music_prepend_score_sec: 4.0,
  ace_music_prepend_transition_sec: 2.0,
  ace_music_prepend_intro_tag: true,
};

// Image-tab outpaint options are grouped into a single-open tabbed accordion
// (see the "Outpaint Options" Card below) instead of a stack of <details>
// elements. Each tab owns a disjoint set of param keys, used both by its
// "reset to default" button and by its active-highlight predicate (which
// tabs currently have an enabled/non-neutral option, not merely "differs
// from default" -- see isOutpaintOptionsTabActive below).
type OutpaintOptionsTabId =
  | "controlnet"
  | "regional_prompt"
  | "seam"
  | "continuity"
  | "acceleration"
  | "post_process";

const OUTPAINT_OPTIONS_TABS: { id: OutpaintOptionsTabId; label: string }[] = [
  { id: "controlnet", label: "ControlNet" },
  { id: "regional_prompt", label: "Regional Prompt" },
  { id: "seam", label: "Seam（継ぎ目）" },
  { id: "continuity", label: "Continuity（連続性）" },
  { id: "acceleration", label: "Acceleration（高速化）" },
  { id: "post_process", label: "Post-process（色補正）" },
];

const OUTPAINT_OPTIONS_TAB_KEYS: Record<OutpaintOptionsTabId, (keyof OutpaintPanelParams)[]> = {
  controlnet: [
    "outpaint_controlnet_enable",
    "outpaint_controlnet_mode",
    "outpaint_controlnet_model",
    "outpaint_controlnet_detector",
    "outpaint_controlnet_scale",
    "outpaint_controlnet_guidance_start",
    "outpaint_controlnet_guidance_end",
    "outpaint_controlnet_depth",
    "outpaint_controlnet_taper",
    "outpaint_controlnet_edge_feather_px",
    "outpaint_controlnet_corner_radius_px",
    "outpaint_controlnet_corner_gate_radius_px",
    "outpaint_controlnet_corner_gate_min",
    "outpaint_pin_corner_relax_radius_px",
    "outpaint_pin_corner_relax_min",
  ],
  regional_prompt: [
    "region_prompt",
    "region_negative_prompt",
    "region_prompt_strength",
    "region_prompt_method",
    "region_mask_feather",
  ],
  seam: [
    "outpaint_seam_fix",
    "outpaint_seam_membrane",
    "outpaint_seam_membrane_band",
    "outpaint_seam_tone_strength",
    "outpaint_seam_tone_band",
    "outpaint_seam_offset_prop",
    "outpaint_paste_feather_px",
    "outpaint_preserve_mode",
  ],
  continuity: [
    "seam_structure_strength",
    "seam_structure_depth",
    "seam_structure_end",
    "seam_structure_saliency",
    "seam_structure_max_area",
    "boundary_relax_strength",
    "boundary_relax_width",
    "boundary_relax_noise",
    "boundary_relax_full_until",
    "boundary_relax_end",
    "boundary_relax_paste",
    "outpaint_boundary_color_strength",
    "outpaint_resample_count",
    "outpaint_jump_length",
    "outpaint_reference_strength",
    "outpaint_commit_strength",
    "outpaint_commit_near",
    "outpaint_commit_far",
    "outpaint_commit_distance",
  ],
  acceleration: [
    "spectrum_enable",
    "spectrum_feature_mode",
    "spectrum_cache_branch",
    "spectrum_w",
    "spectrum_w_decay",
    "spectrum_delta_cap",
    "spectrum_m",
    "spectrum_lam",
    "spectrum_warmup_steps",
    "spectrum_window_size",
    "spectrum_flex_window",
    "spectrum_tail",
    "spectrum_max_cache",
    "fbcache_enable",
    "fbcache_threshold",
    "fbcache_warmup_steps",
    "fbcache_cache_branch",
  ],
  post_process: [
    "color_flatten_strength",
    "flatten_in_loop",
    "flatten_in_loop_last_steps",
    "flatten_in_loop_min_region",
    "vae_drift_correction",
  ],
};

// "Active" means the group is currently doing something to the generation,
// not just "differs from DEFAULT_PARAMS". Two tabs are legitimately active
// out of the box because their own default is already "on":
// outpaint_paste_feather_px defaults to 24 (the tiled-VAE-style paste-band
// blend that removes the hard seam paste-line is enabled by default) and
// outpaint_boundary_color_strength defaults to 0.25 (In-loop Continuity's B1
// correction is enabled by default).
function isOutpaintOptionsTabActive(tabId: OutpaintOptionsTabId, params: OutpaintPanelParams): boolean {
  switch (tabId) {
    case "controlnet":
      return !!params.outpaint_controlnet_enable;
    case "regional_prompt":
      return !!(params.region_prompt?.trim() || params.region_negative_prompt?.trim());
    case "seam":
      return (
        Boolean(params.outpaint_seam_fix) ||
        Number(params.outpaint_seam_offset_prop ?? DEFAULT_PARAMS.outpaint_seam_offset_prop) > 0 ||
        Number(params.outpaint_seam_tone_strength ?? DEFAULT_PARAMS.outpaint_seam_tone_strength) > 0 ||
        !!params.outpaint_seam_membrane ||
        Number(params.outpaint_paste_feather_px ?? DEFAULT_PARAMS.outpaint_paste_feather_px) > 0 ||
        (params.outpaint_preserve_mode ?? "exact") !== "exact"
      );
    case "continuity":
      return (
        (params.seam_structure_strength ?? 0) > 0 ||
        Number(params.boundary_relax_strength ?? DEFAULT_PARAMS.boundary_relax_strength) > 0 ||
        (params.outpaint_boundary_color_strength ?? 0.25) !== 0 ||
        (params.outpaint_resample_count ?? 1) > 1 ||
        (params.outpaint_reference_strength ?? 0) > 0 ||
        Number(params.outpaint_commit_strength) > 0
      );
    case "acceleration":
      return !!params.spectrum_enable || !!params.fbcache_enable;
    case "post_process":
      return (
        (params.color_flatten_strength ?? 0) > 0 ||
        !!params.flatten_in_loop ||
        !!params.vae_drift_correction
      );
    default:
      return false;
  }
}

const STORAGE_KEY = "outpaint_params";
const PREVIEW_STORAGE_KEY = "outpaint_preview";
// Image + video + audio preview keys for this panel. The three are mutually
// exclusive in storage (see utils/previewStorage.ts), so the newest result is
// the only one that can be restored.
const PREVIEW_KEYS = previewStorageKeys(PREVIEW_STORAGE_KEY);
const INPUT_IMAGE_STORAGE_KEY = "outpaint_input_image";

interface OutpaintPanelProps {
  onTabChange?: (tab: "txt2img" | "img2img" | "inpaint" | "outpaint" | "upscale") => void;
}

export default function OutpaintPanel({ onTabChange }: OutpaintPanelProps = {}) {
  const { isBackendReady, modelInfo, generationDefaults, isVideo, isAudio, archCapabilities, resolveModality, refreshModelInfo, sliderBounds } = useStartup();
  const [params, setParams] = useState<OutpaintPanelParams>(DEFAULT_PARAMS);
  useEffect(() => {
    const value=(generationDefaults?.outpaint as Partial<ApiOutpaintParams> | undefined)?.outpaint_seam_fix;
    if (typeof value === "boolean") setParams(prev=>prev.outpaint_seam_fix===undefined ? {...prev,outpaint_seam_fix:value} : prev);
  },[generationDefaults,params.outpaint_seam_fix]);
  const [nativeReferenceImages, setNativeReferenceImages] = useState<File[]>([]);
  useEffect(() => {
    if (modelInfo?.type && modelInfo.type !== "moss_image") {
      setParams(previous => previous.moss_image_options === undefined ? previous : { ...previous, moss_image_options: undefined });
    }
  }, [modelInfo?.type, params.moss_image_options]);
  const [generatedImageParams, setGeneratedImageParams] = useState<OutpaintPanelParams | null>(null);
  const [isGenerating, setIsGenerating] = useState(false);
  // A generation started outside this tab is being shown (see useGenerationPanelProgress).
  const [externalActive, setExternalActive] = useState(false);
  const [generatedImage, setGeneratedImage] = useState<string | null>(null);
  const [generatedImageSeed, setGeneratedImageSeed] = useState<number | null>(null);
  const [generatedImageAncestralSeed, setGeneratedImageAncestralSeed] = useState<number | null>(null);
  // Preview zoom (image result only), mirrors Txt2ImgPanel/Img2ImgPanel/InpaintPanel.
  const [previewViewerImage, setPreviewViewerImage] = useState<string | null>(null);
  // Client-side post-edit (brightness/saturation/flatten) for the current preview image.
  // Never sent to the backend; reset to neutral on each new generated image.
  const [postEdit, setPostEdit] = useState<PostEditState>({ ...NEUTRAL_POST_EDIT });
  // Color-flatten preview for the inline result image (b/s stay as CSS filter).
  const effectiveGeneratedImage = usePostEditPreview(generatedImage, postEdit.flatten);
  useEffect(() => {
    setPostEdit({ ...NEUTRAL_POST_EDIT });
  }, [generatedImage]);

  const [inputImage, setInputImage] = useState<File | null>(null);
  const [inputImagePreview, setInputImagePreview] = useState<string | null>(null);
  const [inputImageSize, setInputImageSize] = useState<{ width: number; height: number } | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  // Video temporal outpaint input. The File is persisted in IndexedDB so the
  // clip survives panel navigation and browser reloads.
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [videoPreviewUrl, setVideoPreviewUrl] = useState<string | null>(null);
  const [videoDurationSec, setVideoDurationSec] = useState<number | null>(null);
  // The input clip's own <video>, ref'd so the Temporal Placement timeline
  // can read/drive its live playhead (useVideoPlayhead below) -- the same
  // element the panel already renders for preview, not a second one.
  const inputVideoRef = useRef<HTMLVideoElement | null>(null);
  // The uploaded clip's own pixel size, read off the <video> element's
  // metadata. Only used by the video card's Scale size mode -- the same
  // "derive the output size from the input's dimensions" the image panels'
  // img2img control has; the request itself still carries width/height.
  const [inputVideoSize, setInputVideoSize] = useState<{ width: number; height: number } | null>(null);
  const [videoSizeMode, setVideoSizeMode] = useState<"absolute" | "scale">("absolute");
  const [videoScale, setVideoScale] = useState<number>(1.0);
  // The clip's frame COUNT, which the browser does not report: it is estimated
  // from duration x frame rate (see videoRawFrames below) and can be corrected
  // by hand, because the trimmed length has to match exactly what the backend
  // decodes -- an estimate one frame out silently shifts the floor, the trim
  // handles and the effective-length display (mirrors InpaintPanel's
  // clipFramesOverride).
  const [clipFramesOverride, setClipFramesOverride] = useState<number | null>(null);
  // A sent clip's trims, applied to that clip after the new-clip reset (see usePendingMedia("outpaint.video")).
  // Mirrored to localStorage so it outlives an unmount mid-load, a tab switch or a reload.
  const [queuedVideoPatch, setQueuedVideoPatchState] = useState<HeldOutpaintVideoPatch | null>(null);
  const setQueuedVideoPatch = useCallback((next: HeldOutpaintVideoPatch | null) => {
    setQueuedVideoPatchState(next);
    writeHeldOutpaintVideoPatch(window.localStorage, next);
  }, []);
  useEffect(() => {
    setQueuedVideoPatchState(readHeldOutpaintVideoPatch(window.localStorage));
  }, []);
  const [inputVideoExpand, setInputVideoExpand] = useState(0);
  // The original a sent clip uploads at generation time, and its frame rate.
  const [sentVideoSource, setSentVideoSourceState] = useState<SentVideoSource | null>(null);
  const setSentVideoSource = useCallback((next: SentVideoSource | null) => {
    setSentVideoSourceState(next);
    writeSentVideoSource(window.localStorage, SENT_VIDEO_SOURCE_STORAGE_KEYS.outpaint, next);
  }, []);
  useEffect(() => {
    setSentVideoSourceState(readSentVideoSource(window.localStorage, SENT_VIDEO_SOURCE_STORAGE_KEYS.outpaint));
  }, []);
  // BRIDGE placement only (an architecture whose video_constraints
  // .outpaint_placements contains "bridge"): the second clip, preserved at the
  // END of the timeline, with the generated span between the two.
  const [bridgeVideoFile, setBridgeVideoFile] = useState<File | null>(null);
  const [bridgeVideoPreviewUrl, setBridgeVideoPreviewUrl] = useState<string | null>(null);
  const [bridgeVideoDurationSec, setBridgeVideoDurationSec] = useState<number | null>(null);
  // MiniMax-H3 ref2va, extend_forward only: optional image references on top
  // of the automatic source-clip video reference the backend always adds.
  // Images only -- this endpoint has no reference_videos/reference_audios
  // field (the preserved clip IS the video reference).
  const [h3ReferenceImages, setH3ReferenceImages] = useState<File[]>([]);
  const [h3ReferenceImageSize, setH3ReferenceImageSize] = useState<"max" | "match">("max");
  const h3ReferenceValue = useMemo(
    () => ({ images: h3ReferenceImages, videos: [], videoAudios: [], audios: [] }),
    [h3ReferenceImages],
  );
  const [generatedVideo, setGeneratedVideo] = useState<string | null>(null);
  // Playback source for the <video> element, when it differs from
  // generatedVideo (a video_lossless FFV1-in-mkv master no browser can
  // decode): its H.264 mp4 proxy. generatedVideo itself stays the master
  // for reference/Studio actions; inpaint/outpaint sends use this playable
  // file, which those panels must decode. Falls back to generatedVideo when null.
  const [generatedVideoPlaybackUrl, setGeneratedVideoPlaybackUrl] = useState<string | null>(null);
  const [generatedVideoInfo, setGeneratedVideoInfo] = useState<{ num_frames?: number; fps?: number; duration?: number } | null>(null);
  const [generatedVideoSeed, setGeneratedVideoSeed] = useState<number | null>(null);
  // Gallery rows of the video/audio results (null for previews stored before it was kept).
  const [generatedVideoGalleryId, setGeneratedVideoGalleryId] = useState<number | null>(null);
  const [generatedAudioGalleryId, setGeneratedAudioGalleryId] = useState<number | null>(null);
  const [generatedVideoParams, setGeneratedVideoParams] = useState<OutpaintPanelParams | null>(null);
  // The run's `warnings[]`, shown under the result (mirrors InpaintPanel's
  // generatedVideoWarnings). This is where a boundary-conditioned
  // architecture's `outpaint_video_total_frames_adjusted` warning (the
  // requested total_frames could not be reached exactly) becomes visible --
  // previously this panel discarded `result.warnings` entirely. Session-only:
  // the gallery row keeps its own copy.
  const [generatedVideoWarnings, setGeneratedVideoWarnings] = useState<string[]>([]);

  // Audio temporal outpaint input remains session-only; its result URL is
  // persisted under the panel's audio preview key.
  const [audioFile, setAudioFile] = useState<File | null>(null);
  const [audioPreviewUrl, setAudioPreviewUrl] = useState<string | null>(null);
  const [audioDurationSec, setAudioDurationSec] = useState<number | null>(null);
  // Params of a received send (utils/mediaTransfer), applied once the panel's own restores are done.
  const [queuedAudioPatch, setQueuedAudioPatch] = useState<Record<string, unknown> | null>(null);
  const [inputAudioExpand, setInputAudioExpand] = useState(0);
  const [generatedAudio, setGeneratedAudio] = useState<string | null>(null);
  const [generatedAudioInfo, setGeneratedAudioInfo] = useState<{ duration?: number; sample_rate?: number } | null>(null);
  const [generatedAudioSeed, setGeneratedAudioSeed] = useState<number | null>(null);
  const [generatedAudioParams, setGeneratedAudioParams] = useState<OutpaintPanelParams | null>(null);
  const [generatedAudioWarnings, setGeneratedAudioWarnings] = useState<string[]>([]);
  const [generatedImageWarnings, setGeneratedImageWarnings] = useState<string[]>([]);

  const [progress, setProgress] = useState(0);
  const [totalSteps, setTotalSteps] = useState(0);
  const [progressMessage, setProgressMessage] = useState("");
  // Sub-step smoothing for the bar only; the "n/total steps" text stays integer.
  const { percent: progressPercent, reportSubProgress } = useSmoothProgress(progress, totalSteps, isGenerating || externalActive);
  const [previewImage, setPreviewImage] = useState<string | null>(null);

  const [samplers, setSamplers] = useState<Array<{ id: string; name: string }>>([]);
  const [scheduleTypes, setScheduleTypes] = useState<Array<{ id: string; name: string }>>([]);
  // Model list for the "Outpaint ControlNet (structure continuity)" section --
  // reuses the same /controlnets endpoint as ControlNetSelector (single
  // source of truth for available ControlNet checkpoints).
  const [outpaintControlNetModels, setOutpaintControlNetModels] = useState<Array<{ path: string; name: string }>>([]);
  const [isMounted, setIsMounted] = useState(false);
  const [isInitialLoad, setIsInitialLoad] = useState(true);
  const mossSwapMaximum = useMossImageBlockSwap(modelInfo, params, setParams);
  const currentModelInfo = modelInfo ? { loaded: true, model_info: modelInfo } : null;
  const isIrisGeneration = currentModelInfo?.model_info?.type === "iris_3b";
  const irisReferences = useIrisGenerationReferences("outpaint_iris_reference_images");
  useEffect(() => {
    setParams((prev) => {
      const next = normalizeIrisGenerationSwap(currentModelInfo?.model_info?.type,
        currentModelInfo?.model_info?.generation_block_swap_max, prev.enable_block_swap, prev.blocks_to_swap);
      return next.enable_block_swap === prev.enable_block_swap && next.blocks_to_swap === prev.blocks_to_swap
        ? prev : { ...prev, ...next };
    });
  }, [currentModelInfo?.model_info?.type, currentModelInfo?.model_info?.generation_block_swap_max]);
  // Drop a persisted unet_quantization the loaded architecture does not offer
  // (e.g. fp8_e4m3fn carried over onto a krea2 model): otherwise the <select>
  // holds a value absent from its options and renders blank, while the panel
  // keeps sending that value.
  useEffect(() => {
    const arch = currentModelInfo?.model_info?.type as string | undefined;
    if (!archCapabilities || !arch) return;
    setParams((prev) => {
      const normalized = normalizeUnetQuantization(archCapabilities, arch, prev.unet_quantization ?? null);
      return normalized === (prev.unet_quantization ?? null) ? prev : { ...prev, unet_quantization: normalized };
    });
  }, [archCapabilities, currentModelInfo?.model_info?.type]);

  const [sendImage, setSendImage] = useState(true);
  const [sendPrompt, setSendPrompt] = useState(true);
  const [sendParameters, setSendParameters] = useState(true);

  const [developerMode, setDeveloperMode] = useState(false);
  const [showAdvancedCFG, setShowAdvancedCFG] = useState(false);
  useEffect(() => { if (params.cfg_initial_update_enabled || params.cfg_guidance_interval_enabled) setShowAdvancedCFG(true); }, [params.cfg_initial_update_enabled, params.cfg_guidance_interval_enabled]);
  // Mobile bottom-fixed generate bar expand/collapse (mirrors
  // Txt2ImgPanel/Img2ImgPanel/InpaintPanel's isMobileControlsOpen).
  const [isMobileControlsOpen, setIsMobileControlsOpen] = useState(true);

  // Lifted from OutpaintPlacementCanvas (was local child state) so panel-level
  // handlers (Send-to-Outpaint / new-image reset, "Reset Placement" button)
  // can also drive it -- see initializePlacementForImage / handleInputUpdate /
  // processImageFile. Deliberately NOT part of `params` -- must not persist to
  // the outpaint_params localStorage blob (it's a UI/session-only toggle).
  const [maintainAspect, setMaintainAspect] = useState(true);

  const pathname = usePathname();
  const searchParams = useSearchParams();
  const promptTextareaRef = useRef<HTMLTextAreaElement | null>(null);
  // Set synchronously (before any async image decode) by any "new input
  // image" entry point (Send-to-Outpaint's outpaint_input_updated listener,
  // local upload/drop via processImageFile) so that if a same-tick
  // outpaint_params_updated event also fires (the Gallery sender dispatches
  // both), handleParamsUpdate knows to force the placement-reset sentinel
  // fields onto the incoming params instead of trusting whatever place_*
  // values happened to be saved under STORAGE_KEY. Cleared by
  // initializePlacementForImage once it actually re-initializes placement
  // for the new image (i.e. once the reset has "landed").
  const placementInitPendingRef = useRef(false);
  const preserveVideoSettingsRef = useRef(false);

  // Revoke the uploaded clip's object URL on unmount / replacement to avoid
  // leaking blob URLs (createObjectURL persists until explicitly revoked).
  useEffect(() => {
    return () => {
      if (videoPreviewUrl) {
        releaseVideoFrameGrabber(videoPreviewUrl);
        URL.revokeObjectURL(videoPreviewUrl);
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [videoPreviewUrl]);

  // Same rationale as above, for the audio branch's uploaded clip.
  useEffect(() => {
    return () => {
      if (audioPreviewUrl) URL.revokeObjectURL(audioPreviewUrl);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [audioPreviewUrl]);

  // Progress arrives via the queue context's own global WebSocket subscription
  // (progressSnapshot), which keeps running while this panel is unmounted.

  // Initial load from localStorage
  useEffect(() => {
    setIsMounted(true);

    const loadInitialData = async () => {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) {
        try {
          const parsed = JSON.parse(saved);
          const merged = { ...DEFAULT_PARAMS, ...parsed };
          setParams(fixFloatingPointParams(merged));
        } catch (error) {
          console.error("[Outpaint] Failed to load saved params:", error);
        }
      }

      const savedPreview = localStorage.getItem(PREVIEW_STORAGE_KEY);
      if (savedPreview) {
        setGeneratedImage(savedPreview);
      }

      // Preview video (outpaint_vid result). Restored unconditionally: the
      // player is gated on `isVideo`, which arrives asynchronously from
      // useStartup(), so nothing renders until the loaded arch is known to be a
      // video arch. The URL is verified once the backend is ready (below).
      const savedVideo = loadVideoPreview(PREVIEW_KEYS);
      if (savedVideo) {
        setGeneratedVideo(savedVideo.url);
        setGeneratedVideoPlaybackUrl(playbackUrlOf(savedVideo));
        setGeneratedVideoInfo(savedVideo.info);
        setGeneratedVideoSeed(savedVideo.seed ?? null);
        setGeneratedVideoGalleryId(savedVideo.galleryId ?? null);
      }

      // Preview audio (outpaint_aud result). Same reasoning as the video above:
      // restored unconditionally because the <audio> render site is gated on
      // `isAudio` from useStartup(), which arrives asynchronously, so nothing
      // plays until the loaded arch is known to be an audio arch.
      const savedAudio = loadAudioPreview(PREVIEW_KEYS);
      if (savedAudio) {
        setGeneratedAudio(savedAudio.url);
        setGeneratedAudioInfo(savedAudio.info);
        setGeneratedAudioSeed(savedAudio.seed ?? null);
        setGeneratedAudioGalleryId(savedAudio.galleryId ?? null);
      }

      const savedInputRef = localStorage.getItem(INPUT_IMAGE_STORAGE_KEY);
      if (savedInputRef) {
        try {
          const imageData = await loadTempImage(savedInputRef);
          if (imageData) {
            setInputImagePreview(imageData);
            const img = new Image();
            img.onload = () => {
              setInputImageSize({ width: img.width, height: img.height });
            };
            img.src = imageData;
          }
        } catch (error) {
          console.error("[Outpaint] Failed to load input image:", error);
        }
      }

      const displaySettings = readStoredGenerationDisplaySettings();
      if (displaySettings.developerMode) setDeveloperMode(true);
      if (displaySettings.showAdvancedCFG) setShowAdvancedCFG(true);

      const savedAttentionType = readGlobalAttentionType();
      if (savedAttentionType) {
        setParams(prev => ({ ...prev, attention_type: savedAttentionType }));
      }

      setIsInitialLoad(false);
    };

    loadInitialData();
  }, []);

  useEffect(() => {
    if (!developerMode) {
      setParams(prev => (prev.use_torch_compile ? { ...prev, use_torch_compile: false } : prev));
    }
  }, [developerMode]);

  useEffect(() => {
    loadSamplers();
    loadScheduleTypes();
    loadOutpaintControlNetModels();
  }, []);

  const loadSamplers = async () => {
    try {
      const data = await getSamplers();
      setSamplers(data.samplers);
    } catch (error) {
      console.error("[Outpaint] Failed to load samplers:", error);
      setSamplers([
        { id: "euler", name: "Euler" },
        { id: "euler_ancestral", name: "Euler Ancestral" },
        { id: "dpm_pp_2m", name: "DPM++ 2M" },
        { id: "dpm_pp_2m_sde", name: "DPM++ 2M SDE" },
      ]);
    }
  };

  const loadScheduleTypes = async () => {
    try {
      const data = await getScheduleTypes();
      setScheduleTypes(data.schedule_types);
    } catch (error) {
      console.error("[Outpaint] Failed to load schedule types:", error);
      setScheduleTypes([
        { id: "uniform", name: "Uniform" },
        { id: "karras", name: "Karras" },
        { id: "exponential", name: "Exponential" },
      ]);
    }
  };

  const loadOutpaintControlNetModels = async () => {
    try {
      const data = await getControlNets();
      setOutpaintControlNetModels(data.controlnets);
    } catch (error) {
      console.error("[Outpaint] Failed to load ControlNet models:", error);
    }
  };

  // Reload temp images once the backend is ready
  useEffect(() => {
    if (!isBackendReady) return;
    // Verify the restored preview image still exists before showing it, the
    // same way the video and audio branches below do. Non-`/outputs/` values (a
    // data: URL, a blob:, a path served from elsewhere) are left untouched:
    // they cannot go missing server-side and must never be stamped or
    // discarded. The cache-busting stamp is applied only to a URL that
    // verified, and it replaces any earlier stamp rather than appending.
    const savedPreview = localStorage.getItem(PREVIEW_STORAGE_KEY);
    if (savedPreview && savedPreview.startsWith('/outputs/')) {
      const previewPath = stripCacheBuster(savedPreview);
      outputExists(previewPath).then((exists) => {
        if (!exists) {
          console.log("[Outpaint] Stored preview image is gone, clearing:", previewPath);
          clearImagePreview(PREVIEW_KEYS);
          setGeneratedImage(null);
          return;
        }
        setGeneratedImage(previewPath);
      });
    }
    // Verify the restored preview video still exists (outputs/ can be cleared,
    // or the run deleted from the gallery). No cache-busting timestamp -- an
    // .mp4 is large and its URL is stable.
    const savedVideo = loadVideoPreview(PREVIEW_KEYS);
    if (savedVideo) {
      outputExists(savedVideo.url).then((exists) => {
        if (!exists) {
          console.log("[Outpaint] Stored preview video is gone, clearing:", savedVideo.url);
          clearVideoPreview(PREVIEW_KEYS);
          setGeneratedVideo(null);
          setGeneratedVideoPlaybackUrl(null);
          setGeneratedVideoInfo(null);
          setGeneratedVideoSeed(null);
        }
      });
    }
    // Same verification for a restored preview audio clip.
    const savedAudio = loadAudioPreview(PREVIEW_KEYS);
    if (savedAudio) {
      outputExists(savedAudio.url).then((exists) => {
        if (!exists) {
          console.log("[Outpaint] Stored preview audio is gone, clearing:", savedAudio.url);
          clearAudioPreview(PREVIEW_KEYS);
          setGeneratedAudio(null);
          setGeneratedAudioInfo(null);
          setGeneratedAudioSeed(null);
        }
      });
    }
    if (!inputImagePreview) {
      const savedInputRef = localStorage.getItem(INPUT_IMAGE_STORAGE_KEY);
      if (savedInputRef) {
        loadTempImage(savedInputRef).then((imageData) => {
          if (imageData) {
            setInputImagePreview(imageData);
            const img = new Image();
            img.onload = () => setInputImageSize({ width: img.width, height: img.height });
            img.src = imageData;
          }
        }).catch((error) => console.error("[Outpaint] Failed to reload input image:", error));
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isBackendReady]);

  // Listen for input image updates from the Gallery's "Send to Outpaint"
  // (fires while this panel is already mounted). Mirrors processImageFile's
  // reset so a brand-new image re-centers/re-sizes the placement rect
  // instead of keeping the previous image's stale place_*/canvas_* geometry
  // (initializePlacementForImage bails once place_width>0).
  useEffect(() => {
    const handleInputUpdate = () => {
      const newInput = localStorage.getItem(INPUT_IMAGE_STORAGE_KEY);
      if (newInput) {
        // Set synchronously, BEFORE the async loadTempImage() below, so that if
        // the sender's paired outpaint_params_updated event fires in the same
        // tick (see handleParamsUpdate), it reliably sees the flag set and
        // preserves this reset instead of letting the incoming saved params
        // clobber it with stale place_*/crop_* geometry from a previous image.
        // Gated on `newInput` so a missing/failed temp image can't leave the ref
        // stuck-true and later wrongly zero placement on a params-only send.
        placementInitPendingRef.current = true;
        loadTempImage(newInput).then((imageData) => {
          if (imageData) {
            setInputImagePreview(imageData);
            setParams(prev => ({
              ...prev,
              place_width: 0,
              place_height: 0,
              input_crop_x: 0,
              input_crop_y: 0,
              input_crop_w: 0,
              input_crop_h: 0,
            }));
            const img = new Image();
            img.onload = () => {
              setInputImageSize({ width: img.width, height: img.height });
            };
            img.src = imageData;
          }
        }).catch((error) => console.error("[Outpaint] Failed to load updated input image:", error));
      }
    };
    window.addEventListener("outpaint_input_updated", handleInputUpdate);
    return () => window.removeEventListener("outpaint_input_updated", handleInputUpdate);
  }, []);

  // Restores the persisted clip on mount; a sent clip replaces it. The latest
  // call wins, so a slow mount restore cannot overwrite a sent clip.
  const videoInputRunSeqRef = useRef(0);
  const videoSendSeqRef = useRef(0);
  const loadVideoInputRef = useRef<(sent?: File) => Promise<boolean>>(async () => false);
  useEffect(() => {
    let cancelled = false;
    const loadVideoInput = async (sent?: File): Promise<boolean> => {
      const runId = ++videoInputRunSeqRef.current;
      const isStale = () => cancelled || runId !== videoInputRunSeqRef.current;
      try {
        const file = sent ?? await loadMediaInput(OUTPAINT_VIDEO_INPUT_KEY);
        if (!file || isStale()) return false;
        if (sent) {
          await saveMediaInput(OUTPAINT_VIDEO_INPUT_KEY, file).catch((error) => {
            console.error("[Outpaint] Failed to persist the sent video:", error);
          });
          if (isStale()) return false;
        }
        preserveVideoSettingsRef.current = !sent;
        setVideoPreviewUrl(prev => {
          if (prev) URL.revokeObjectURL(prev);
          return URL.createObjectURL(file);
        });
        setVideoFile(file);
        setVideoDurationSec(null);
        setInputVideoSize(null);
        if (sent) {
          setClipFramesOverride(null);
          setParams(prev => ({ ...prev, ...OUTPAINT_VIDEO_PLACEMENT_RESET }));
        }
        return true;
      } catch (error) {
        console.error("[Outpaint] Failed to restore input video:", error);
        return false;
      }
    };
    loadVideoInputRef.current = loadVideoInput;
    void loadVideoInput();
    return () => {
      cancelled = true;
    };
  }, []);

  // Video sent to the outpaint_vid input, taken on mount or on its event. The
  // sent trims are applied after the new-clip reset above (see queuedVideoPatch).
  // A later send, an upload or Clear during the fetch supersedes this send; an
  // unmount puts the record back. The signature-guarded source and patch are
  // persisted before the load, so an unmount mid-load cannot lose them.
  usePendingMedia("outpaint.video", async (record, receiver) => {
    const send = ++videoSendSeqRef.current;
    const input = videoInputRunSeqRef.current;
    let file: File;
    try {
      file = await fetchUrlToFile(record.url);
    } catch (error) {
      if (!receiver.isMounted()) return "restore";
      console.error("[Outpaint] Failed to load sent video:", error);
      alert(`The sent video could not be loaded: ${error instanceof Error ? error.message : String(error)}`);
      return;
    }
    if (!receiver.isMounted()) return "restore";
    if (send !== videoSendSeqRef.current || input !== videoInputRunSeqRef.current) return;
    const clip = clipSignatureOf(file);
    setSentVideoSource(clip ? sentVideoSourceFor(record, clip) : null);
    setQueuedVideoPatch(clip ? { clip, ...pendingOutpaintVideoPatch(record), createdAt: Date.now() } : null);
    if (!(await loadVideoInputRef.current(file))) return receiver.isMounted() ? undefined : "restore";
    setInputVideoExpand((n) => n + 1);
  });

  // Audio sent to the outpaint_aud input, taken on mount or on its event. A new
  // clip resets offset/trim (as processAudioFile does); the sent kept range is
  // applied after that reset once this panel's own param restores have landed.
  usePendingMedia("outpaint.audio", async (record) => {
    try {
      const file = await fetchUrlToFile(record.url);
      setAudioPreviewUrl(prev => {
        if (prev) URL.revokeObjectURL(prev);
        return URL.createObjectURL(file);
      });
      setAudioFile(file);
      setAudioDurationSec(null);
      setParams(prev => ({ ...prev, ...OUTPAINT_AUDIO_PLACEMENT_RESET }));
      setQueuedAudioPatch(pendingAudioPatch(record, "outpaint.audio"));
      setInputAudioExpand((n) => n + 1);
    } catch (error) {
      console.error("[Outpaint] Failed to load sent audio:", error);
      alert(`The sent audio could not be loaded: ${error instanceof Error ? error.message : String(error)}`);
    }
  });

  // Listen for param updates dispatched from the Gallery / other panels
  useEffect(() => {
    const handleParamsUpdate = () => {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) {
        try {
          const parsed = JSON.parse(saved);
          const merged = { ...DEFAULT_PARAMS, ...parsed };
          // If a new-input-image event (Send-to-Outpaint / upload / drop) is
          // pending in this same dispatch batch, force the placement-reset
          // sentinel fields regardless of what the sender's saved params
          // blob contains -- otherwise a "params + image" send would restore
          // the SOURCE panel's stale place_*/crop_* geometry (wrong aspect
          // for the new image) and initializePlacementForImage's
          // place_width>0 guard would then never re-run.
          if (placementInitPendingRef.current) {
            merged.place_width = 0;
            merged.place_height = 0;
            merged.place_x = 0;
            merged.place_y = 0;
            merged.input_crop_x = 0;
            merged.input_crop_y = 0;
            merged.input_crop_w = 0;
            merged.input_crop_h = 0;
          }
          setParams(fixFloatingPointParams(merged));
        } catch (error) {
          console.error("[Outpaint] Failed to parse params update:", error);
        }
      }
    };
    window.addEventListener('outpaint_params_updated', handleParamsUpdate);
    return () => window.removeEventListener('outpaint_params_updated', handleParamsUpdate);
  }, []);

  const initializePlacementForImage = useCallback((width: number, height: number) => {
    setParams(prev => {
      if ((prev.place_width ?? 0) > 0) return prev; // already customized -- don't clobber
      const roundTo16 = (v: number) => Math.max(64, Math.round(v / 16) * 16);
      const canvasW = roundTo16(width * 1.5);
      const canvasH = roundTo16(height * 1.5);
      // This branch is the actual "landing" of a pending new-image reset
      // (see placementInitPendingRef) -- clear the flag now that placement
      // has been re-initialized for the new image.
      placementInitPendingRef.current = false;
      return {
        ...prev,
        canvas_width: canvasW,
        canvas_height: canvasH,
        place_width: width,
        place_height: height,
        place_x: Math.max(0, Math.round((canvasW - width) / 2)),
        place_y: Math.max(0, Math.round((canvasH - height) / 2)),
      };
    });
  }, []);

  useEffect(() => {
    if (inputImageSize) {
      initializePlacementForImage(inputImageSize.width, inputImageSize.height);
    }
  }, [inputImageSize, initializePlacementForImage]);

  useEffect(() => {
    if (isMounted && !isInitialLoad) {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(params));
    }
  }, [params, isMounted, isInitialLoad]);

  useEffect(() => {
    if (isMounted && generatedImage) {
      saveImagePreview(PREVIEW_KEYS, generatedImage);
    }
  }, [generatedImage, isMounted]);

  // Save preview video to localStorage whenever it changes. Only the URL, the
  // frame/fps/duration line and the seed are stored -- never the clip bytes.
  useEffect(() => {
    if (isMounted && generatedVideo) {
      saveVideoPreview(PREVIEW_KEYS, {
        url: generatedVideo,
        playbackUrl: generatedVideoPlaybackUrl || undefined,
        info: generatedVideoInfo,
        seed: generatedVideoSeed,
        galleryId: generatedVideoGalleryId,
      });
    }
  }, [generatedVideo, generatedVideoPlaybackUrl, generatedVideoInfo, generatedVideoSeed, generatedVideoGalleryId, isMounted]);

  // Save preview audio to localStorage whenever it changes. Only the URL, the
  // duration/sample-rate line and the seed are stored -- never the audio bytes.
  useEffect(() => {
    if (isMounted && generatedAudio) {
      saveAudioPreview(PREVIEW_KEYS, {
        url: generatedAudio,
        info: generatedAudioInfo,
        seed: generatedAudioSeed,
        galleryId: generatedAudioGalleryId,
      });
    }
  }, [generatedAudio, generatedAudioInfo, generatedAudioSeed, generatedAudioGalleryId, isMounted]);

  // Apply backend-fetched defaults when they arrive (only if no localStorage value exists).
  // Merges the image (outpaint), video (outpaint_vid), AND audio
  // (outpaint_aud) default dicts -- they share the unified `params` object
  // (see OutpaintPanelParams). Fields whose numeric defaults are IDENTICAL
  // across dicts (prompt/negative_prompt/seed/vae_path/text_encoder_path/
  // fbcache_*/spectrum_*/loras) are already covered by the `outpaint`
  // spread, so only the video/audio-SPECIFIC fields are pulled from
  // `outpaint_vid`/`outpaint_aud` here -- notably `blocks_to_swap`, which is
  // remapped to `video_blocks_to_swap` (see OutpaintPanelParams' doc comment
  // for why a blind spread of the raw backend dict would silently clobber
  // the image mode's `blocks_to_swap` default with the video route's
  // different one). `guidance_scale` is shared verbatim between the video
  // and audio dicts (both default 1.0), so either can supply it.
  useEffect(() => {
    if (!generationDefaults) return;
    const stored = localStorage.getItem(STORAGE_KEY);
    if (!stored) {
      const vidDefaults = (generationDefaults.outpaint_vid || {}) as Record<string, unknown>;
      const audDefaults = (generationDefaults.outpaint_aud || {}) as Record<string, unknown>;
      setParams(prev => ({
        ...DEFAULT_PARAMS,
        ...(generationDefaults.outpaint as Partial<ApiOutpaintParams>),
        width: vidDefaults.width as number ?? DEFAULT_PARAMS.width,
        height: vidDefaults.height as number ?? DEFAULT_PARAMS.height,
        frame_rate: vidDefaults.frame_rate as number ?? DEFAULT_PARAMS.frame_rate,
        num_inference_steps: vidDefaults.num_inference_steps as number ?? DEFAULT_PARAMS.num_inference_steps,
        guidance_scale: (vidDefaults.guidance_scale ?? audDefaults.guidance_scale) as number ?? DEFAULT_PARAMS.guidance_scale,
        num_videos_per_prompt: vidDefaults.num_videos_per_prompt as number ?? DEFAULT_PARAMS.num_videos_per_prompt,
        max_sequence_length: vidDefaults.max_sequence_length as number ?? DEFAULT_PARAMS.max_sequence_length,
        audio_enable: (vidDefaults.audio_enable as boolean) ?? DEFAULT_PARAMS.audio_enable,
        total_frames: vidDefaults.total_frames as number ?? DEFAULT_PARAMS.total_frames,
        input_offset_frames: vidDefaults.input_offset_frames as number ?? DEFAULT_PARAMS.input_offset_frames,
        input_trim_start_frames: vidDefaults.input_trim_start_frames as number ?? DEFAULT_PARAMS.input_trim_start_frames,
        input_trim_end_frames: vidDefaults.input_trim_end_frames as number ?? DEFAULT_PARAMS.input_trim_end_frames,
        outpaint_video_audio_mode: (vidDefaults.outpaint_video_audio_mode as "regenerate" | "preserve_input") ?? DEFAULT_PARAMS.outpaint_video_audio_mode,
        video_lossless: (vidDefaults.video_lossless as boolean) ?? DEFAULT_PARAMS.video_lossless,
        video_blocks_to_swap: vidDefaults.blocks_to_swap as number ?? DEFAULT_PARAMS.video_blocks_to_swap,
        fuse_output_proj: (vidDefaults.fuse_output_proj as boolean) ?? DEFAULT_PARAMS.fuse_output_proj,
        lyrics: (audDefaults.lyrics as string) ?? DEFAULT_PARAMS.lyrics,
        inference_steps: audDefaults.inference_steps as number ?? DEFAULT_PARAMS.inference_steps,
        shift: audDefaults.shift as number ?? DEFAULT_PARAMS.shift,
        vocal_language: (audDefaults.vocal_language as string) ?? DEFAULT_PARAMS.vocal_language,
        total_duration: audDefaults.total_duration as number ?? DEFAULT_PARAMS.total_duration,
        input_offset_sec: audDefaults.input_offset_sec as number ?? DEFAULT_PARAMS.input_offset_sec,
        input_trim_start_sec: audDefaults.input_trim_start_sec as number ?? DEFAULT_PARAMS.input_trim_start_sec,
        input_trim_end_sec: audDefaults.input_trim_end_sec as number ?? DEFAULT_PARAMS.input_trim_end_sec,
      }));
    }
  }, [generationDefaults]);

  // Re-resolve `extend_duration_sec`/`music3_num_inference_steps`/
  // `flow_guidance_scale` from the schema API's `outpaint_audio_arch_overlays`
  // OVERLAY whenever the LOADED ARCHITECTURE changes -- mirrors Txt2ImgPanel's
  // identical txt2aud effect verbatim (see its comment for the full
  // rationale: reading the raw overlay directly (not a merged helper) is
  // what lets ACE-Step (no overlay entry) leave a persisted value untouched
  // instead of resetting it, and
  // `audio_defaults_arch` in the dependency list is what makes "Reset to
  // Default" re-resolve on a still-loaded Music 3 model rather than getting
  // stuck on DEFAULT_PARAMS' literals).
  //
  // Reads the architecture from `currentModelInfo` directly (not the
  // `loadedArchType` const) -- `loadedArchType` is declared further below in
  // this component, and a dependency ARRAY is evaluated during RENDER (not
  // deferred like the effect callback), so referencing it here would be a
  // temporal-dead-zone access on every render of this tab (`ReferenceError:
  // Cannot access 'loadedArchType' before initialization`), regardless of
  // modality or whether a model is loaded at all.
  useEffect(() => {
    const _arch = currentModelInfo?.model_info?.type as string | undefined;
    if (!isAudio || !_arch || !generationDefaults) return;
    setParams((prev) => {
      if (prev.audio_defaults_arch === _arch) return prev;
      // The outpaint overlay applies on top of the aud2aud one (outpaint_audio_defaults_for_arch).
      const overlay = { ...generationDefaults.aud2aud_arch_overlays?.[_arch],
        ...generationDefaults.outpaint_audio_arch_overlays?.[_arch] } as Record<string, unknown>;
      const next: OutpaintPanelParams = { ...prev, audio_defaults_arch: _arch };
      if ("extend_duration_sec" in overlay) next.extend_duration_sec = overlay.extend_duration_sec as number;
      for (const key of ["ace_music_end_allowance_sec", "ace_music_end_fade_sec", "ace_music_prepend_candidates",
        "ace_music_prepend_score_sec", "ace_music_prepend_transition_sec", "ace_music_reference_strength",
        "ace_music_guide_strength", "ace_music_guide_span"] as const) {
        if (key in overlay) next[key] = overlay[key] as number;
      }
      for (const key of ["ace_music_reference_start_sec", "ace_music_reference_seconds", "ace_music_guide_start_sec",
        "ace_music_guide_seconds", "ace_music_guide_image_id"] as const) {
        if (key in overlay) next[key] = overlay[key] as number | null;
      }
      if ("ace_music_prepend_intro_tag" in overlay) {
        next.ace_music_prepend_intro_tag = overlay.ace_music_prepend_intro_tag as boolean;
      }
      if ("ace_music_edit_score" in overlay) next.ace_music_edit_score = overlay.ace_music_edit_score as string;
      if ("ace_music_edit_lyrics" in overlay) next.ace_music_edit_lyrics = overlay.ace_music_edit_lyrics as string;
      if ("ace_music_render_mode" in overlay) {
        next.ace_music_render_mode = overlay.ace_music_render_mode as OutpaintPanelParams["ace_music_render_mode"];
      }
      if ("num_inference_steps" in overlay) next.music3_num_inference_steps = overlay.num_inference_steps as number;
      if ("flow_guidance_scale" in overlay) next.flow_guidance_scale = overlay.flow_guidance_scale as number;
      return next;
    });
  }, [isAudio, currentModelInfo, generationDefaults, params.audio_defaults_arch]);

  // Reload params/preview when navigating to /generate?tab=outpaint
  useEffect(() => {
    if (pathname === "/generate" && searchParams.get('tab') === 'outpaint' && isMounted) {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) {
        try {
          const parsed = JSON.parse(saved);
          const merged = { ...DEFAULT_PARAMS, ...parsed };
          setParams(fixFloatingPointParams(merged));
        } catch (error) {
          console.error("[Outpaint] Failed to reload params on navigation:", error);
        }
      }
    }
  }, [pathname, searchParams, isMounted]);

  // Declared after the initial restore, the defaults, the audio overlay and the
  // navigation reload effects, which all replace the keys a send sets.
  const queuedPatchArch = currentModelInfo?.model_info?.type as string | undefined;
  useEffect(() => {
    if (!queuedAudioPatch || !pendingPatchReady({
      isInitialLoad, defaultsLoaded: generationDefaults != null, isAudio, loadedArch: queuedPatchArch,
      audioDefaultsArch: params.audio_defaults_arch,
    })) return;
    setParams((prev) => applyPendingPatch(prev, OUTPAINT_AUDIO_PLACEMENT_RESET, queuedAudioPatch));
    setQueuedAudioPatch(null);
  }, [queuedAudioPatch, isInitialLoad, generationDefaults, isAudio, queuedPatchArch, params.audio_defaults_arch]);

  // Same ordering for a sent video: after the restores and the new-clip reset, and only onto the clip it came with.
  useEffect(() => {
    if (!queuedVideoPatch || isInitialLoad || generationDefaults == null || !sameClip(queuedVideoPatch.clip, clipSignatureOf(videoFile))) return;
    setParams((prev) => applyPendingPatch(prev, OUTPAINT_VIDEO_PLACEMENT_RESET, queuedVideoPatch.params));
    setClipFramesOverride(queuedVideoPatch.clipFrames);
    setQueuedVideoPatch(null);
  }, [queuedVideoPatch, isInitialLoad, generationDefaults, videoFile, setQueuedVideoPatch]);

  const resetToDefault = () => {
    setParams(DEFAULT_PARAMS);
    setQueuedVideoPatch(null);
    localStorage.removeItem(STORAGE_KEY);
  };

  const processImageFile = (file: File) => {
    if (!file.type.startsWith('image/')) {
      alert('Please upload a valid image file');
      return;
    }

    setInputImage(file);
    // A brand-new image resets the placement so it re-centers at native size
    // (mirrors handleInputUpdate's reset for the Send-to-Outpaint path).
    placementInitPendingRef.current = true;
    setParams(prev => ({
      ...prev,
      place_width: 0,
      place_height: 0,
      input_crop_x: 0,
      input_crop_y: 0,
      input_crop_w: 0,
      input_crop_h: 0,
    }));

    const reader = new FileReader();
    reader.onload = async (event) => {
      const preview = event.target?.result as string;
      setInputImagePreview(preview);

      if (isMounted) {
        const oldInputRef = localStorage.getItem(INPUT_IMAGE_STORAGE_KEY);
        if (oldInputRef) {
          await deleteTempImageRef(oldInputRef).catch(console.error);
        }
        try {
          const imageRef = await saveTempImage(preview);
          localStorage.setItem(INPUT_IMAGE_STORAGE_KEY, imageRef);
        } catch (error) {
          console.error("[Outpaint] Failed to save input image:", error);
          localStorage.setItem(INPUT_IMAGE_STORAGE_KEY, preview);
        }
      }

      const img = new Image();
      img.onload = () => {
        setInputImageSize({ width: img.width, height: img.height });
      };
      img.src = preview;
    };
    reader.readAsDataURL(file);
  };

  const handleImageUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) processImageFile(file);
  };

  const handleDragOver = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(true);
  };

  const handleDragLeave = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) processImageFile(file);
  };

  const handleClearInputImage = async () => {
    setInputImage(null);
    setInputImagePreview(null);
    setInputImageSize(null);
    setParams(prev => ({ ...prev, place_width: 0, place_height: 0 }));
    if (isMounted) {
      const inputRef = localStorage.getItem(INPUT_IMAGE_STORAGE_KEY);
      if (inputRef) {
        await deleteTempImageRef(inputRef).catch(console.error);
      }
      localStorage.removeItem(INPUT_IMAGE_STORAGE_KEY);
    }
  };

  const handlePlacementChange = (patch: Partial<OutpaintPlacementParams>) => {
    setParams(prev => ({ ...prev, ...patch }));
  };


  const processVideoFile = (file: File) => {
    if (!file.type.startsWith('video/')) {
      alert('Please upload a valid video file');
      return;
    }
    preserveVideoSettingsRef.current = false;
    ++videoInputRunSeqRef.current;
    setQueuedVideoPatch(null);
    setSentVideoSource(null);
    setVideoFile(file);
    setVideoDurationSec(null);
    setClipFramesOverride(null);
    // Forget the previous clip's dimensions so the metadata handler below
    // treats this upload as a new clip and re-defaults the canvas to 1x of it.
    setInputVideoSize(null);
    // A brand-new clip resets the placement so it doesn't inherit the
    // previous clip's stale offset/trim (mirrors processImageFile's
    // place_width=0 reset).
    setParams(prev => ({ ...prev, input_offset_frames: 0, input_trim_start_frames: 0, input_trim_end_frames: 0 }));
    setVideoPreviewUrl(prev => {
      if (prev) URL.revokeObjectURL(prev);
      return URL.createObjectURL(file);
    });
    void saveMediaInput(OUTPAINT_VIDEO_INPUT_KEY, file).catch((error) => {
      console.error("[Outpaint] Failed to persist input video:", error);
    });
  };

  const handleVideoUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) processVideoFile(file);
  };

  // Scale is relative to the input clip, and 1x is THE DEFAULT: temporal
  // outpaint extends a clip at its own resolution as a rule. `fitVideoCanvas`
  // resolves "the clip's own resolution" into a canvas the loaded architecture
  // actually accepts (pixel_align, and the max_pixel_hw envelope where it has
  // one) — 1x is not always literally reachable, and what the user sees when it
  // is not is the note under the control.
  const fitCanvas = (srcWidth: number, srcHeight: number, scaleValue: number) =>
    fitVideoCanvas(archCapabilities, loadedArchType, srcWidth, srcHeight, scaleValue);

  const handleVideoScaleChange = (newScale: number) => {
    setVideoScale(newScale);
    if (inputVideoSize) {
      const fitted = fitCanvas(inputVideoSize.width, inputVideoSize.height, newScale);
      setParams(prev => ({ ...prev, width: fitted.width, height: fitted.height }));
    }
  };

  const handleVideoSizeModeChange = (newMode: "absolute" | "scale") => {
    setVideoSizeMode(newMode);
    if (newMode === "scale" && inputVideoSize) {
      const fitted = fitCanvas(inputVideoSize.width, inputVideoSize.height, videoScale);
      setParams(prev => ({ ...prev, width: fitted.width, height: fitted.height }));
    }
  };

  const handleVideoLoadedMetadata = (e: React.SyntheticEvent<HTMLVideoElement>) => {
    const duration = e.currentTarget.duration;
    if (Number.isFinite(duration) && duration > 0) {
      setVideoDurationSec(duration);
    }
    const { videoWidth, videoHeight } = e.currentTarget;
    if (videoWidth > 0 && videoHeight > 0) {
      // Only a NEW clip re-defaults the canvas. `loadedmetadata` fires again
      // whenever the <video> remounts (tab switch, collapse/expand), and a
      // canvas the user chose must survive that -- processVideoFile clears
      // inputVideoSize, so an actual upload always counts as new.
      const isNewClip =
        !inputVideoSize
        || inputVideoSize.width !== videoWidth
        || inputVideoSize.height !== videoHeight;
      setInputVideoSize({ width: videoWidth, height: videoHeight });
      if (isNewClip && !preserveVideoSettingsRef.current) {
        // 1x ON THE CLIP THAT WAS JUST LOADED is the default canvas, whatever
        // width/height were carried over from an earlier run or another clip:
        // temporal outpaint extends at the source resolution as a rule, and any
        // other canvas has to be asked for. The note under the size control
        // states the resolved canvas either way.
        setVideoScale(1.0);
        const fitted = fitCanvas(videoWidth, videoHeight, 1.0);
        setParams(prev => ({ ...prev, width: fitted.width, height: fitted.height }));
      }
      preserveVideoSettingsRef.current = false;
    }
  };

  const handleClearVideo = () => {
    if (videoPreviewUrl) {
      releaseVideoFrameGrabber(videoPreviewUrl);
      URL.revokeObjectURL(videoPreviewUrl);
    }
    ++videoInputRunSeqRef.current;
    setQueuedVideoPatch(null);
    setSentVideoSource(null);
    setVideoFile(null);
    setVideoPreviewUrl(null);
    setVideoDurationSec(null);
    setClipFramesOverride(null);
    setInputVideoSize(null);
    // Scale mode has nothing to scale from once the clip is gone.
    setVideoSizeMode("absolute");
    setParams(prev => ({ ...prev, input_offset_frames: 0, input_trim_start_frames: 0, input_trim_end_frames: 0 }));
    void deleteMediaInput(OUTPAINT_VIDEO_INPUT_KEY).catch((error) => {
      console.error("[Outpaint] Failed to clear persisted input video:", error);
    });
  };

  const handleBridgeVideoUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (!file.type.startsWith('video/')) {
      alert('Please upload a valid video file');
      return;
    }
    if (bridgeVideoPreviewUrl) URL.revokeObjectURL(bridgeVideoPreviewUrl);
    setBridgeVideoFile(file);
    setBridgeVideoDurationSec(null);
    setBridgeVideoPreviewUrl(URL.createObjectURL(file));
  };

  const handleClearBridgeVideo = () => {
    if (bridgeVideoPreviewUrl) URL.revokeObjectURL(bridgeVideoPreviewUrl);
    setBridgeVideoFile(null);
    setBridgeVideoPreviewUrl(null);
    setBridgeVideoDurationSec(null);
  };

  // --- Placement, from the loaded architecture's own conditioning rule ---
  //
  // `outpaint_placements` (GET /schema/arch-capabilities -> video_constraints)
  // is the single source: ["free"] means the clip can sit anywhere in the
  // timeline (LTX-2.3 conditions on an arbitrary latent index), while a
  // boundary-conditioned architecture (MiniMax-H3 conditions on the first
  // and/or last frame of the span it generates) lists only the placements it
  // can anchor. No arch name appears here.
  const loadedArchType = currentModelInfo?.model_info?.type as string | undefined;
  const imageDefaultsArch = imageDefaultsArchKey(loadedArchType, modelInfo?.profile);
  // Audio-arch dispatch, same convention as Txt2ImgPanel's `isMusic3`: MiniMax
  // Music 3's extend mechanism (placement/extend_duration_sec/
  // music3_num_inference_steps/flow_guidance_scale) is a materially
  // different request shape from ACE-Step's timeline-placement outpaint, so
  // every audio-branch render/queue site below distinguishes the two rather
  // than assuming ACE-Step's shape whenever `isAudio` is true.
  const isMusic3 = loadedArchType === "minimax_music3";
  // ACE Music V1 Flash extends like Music 3 (extend_forward + extend_duration_sec, no timeline placement).
  const isAceMusic = loadedArchType === "ace_music";
  const isForwardExtendMusic = isMusic3 || isAceMusic;
  const aceMusicPrependSelected = (params.ace_music_placement ?? "extend_forward") === "extend_backward";
  // Applies a LoRA's own declared recommended settings (from its file
  // metadata) to params, like any ordinary user edit -- see Txt2ImgPanel's
  // twin of this function for the full rationale.
  const applyLoraRecommended = (settings: Record<string, unknown>): string[] => {
    const skipped: string[] = [];
    const updates: Partial<OutpaintPanelParams> = {};
    if (typeof settings.num_inference_steps === "number") {
      if (isVideo) updates.num_inference_steps = settings.num_inference_steps;
      else if (isAudio) updates.inference_steps = settings.num_inference_steps;
      else updates.steps = settings.num_inference_steps;
    }
    if (typeof settings.fbcache_enable === "boolean") {
      if (isAudio) skipped.push("fbcache_enable");
      else updates.fbcache_enable = settings.fbcache_enable;
    }
    if (typeof settings.spectrum_enable === "boolean") {
      if (isAudio) skipped.push("spectrum_enable");
      else updates.spectrum_enable = settings.spectrum_enable;
    }
    setParams({ ...params, ...updates });
    return skipped;
  };
  // Hide Spectrum/FBCache when the loaded sampler does not consume them; H3 now
  // supports both. This matches the other panels' leaf-control convention.
  const supportsSpectrum = archSupportsFeature(archCapabilities, loadedArchType, "spectrum");
  const supportsFbcache = archSupportsFeature(archCapabilities, loadedArchType, "fbcache");
  const supportsFuseOutputProj = archSupportsFeature(archCapabilities, loadedArchType, "fuse_output_proj");
  // The value the Block Swap checkbox writes when turned ON (backend SSOT:
  // param_defaults.VIDEO_GEN_DEFAULTS["blocks_to_swap_enabled_default"]). The
  // `?? 40` fallback only matters before /schema/generation-defaults answers.
  const videoBlocksToSwapEnabledDefault =
    (generationDefaults?.outpaint_vid as Record<string, unknown> | undefined)
      ?.blocks_to_swap_enabled_default as number ?? 40;
  const supportsNegativePrompt = !isAudio
    && archAcceptsNegativePrompt(archCapabilities, loadedArchType, params.negative_attention_routing);
  const outpaintPlacements = videoOutpaintPlacements(archCapabilities, loadedArchType);
  const boundaryPlacementOnly = !outpaintPlacements.includes("free");
  // The audio equivalent, for MiniMax Music 3's "Extend" card below. Empty
  // for ACE-Step (no enumerated placement at all -- see
  // `audioOutpaintPlacements`'s own doc comment).
  const musicOutpaintPlacements = audioOutpaintPlacements(archCapabilities, loadedArchType);
  // MiniMax-H3 ref2va: direct variant check, matching Txt2ImgPanel/Img2ImgPanel
  // (there is no per-variant capability key). Reference conditioning on this
  // panel is offered only on extend_forward -- the ONLY row the backend's
  // ref2va partition/placement gate allows (see the gate in routes.py).
  const isRef2Va =
    loadedArchType === "minimax_h3" &&
    (currentModelInfo?.model_info?.variant as string | undefined) === "ref2va";

  // Backend rule (LTX-2.3): total_frames must satisfy (n-1) % 8 == 0, minimum 9.
  // On a boundary-conditioned architecture the grid binds the GENERATED span,
  // not this number (the preserved frames are pasted, never sampled), so the
  // total is left alone and the backend reports the effective length it
  // resolved to.
  const snapTotalFrames = (n: number): number =>
    boundaryPlacementOnly ? Math.max(2, Math.round(n)) : Math.max(9, n - (n % 8) + 1);

  // Nearest valid LTX-2.3 latent-frame pixel start: {0, 1, 9, 17, ..., 8k+1}.
  // A UX nicety only -- the backend re-snaps (and warns) server-side
  // regardless (see OUTPAINT_VIDEO_DEFAULTS.input_offset_frames).
  const snapLtxOffset = (raw: number): number => {
    const r = Math.round(raw);
    if (r <= 0) return 0;
    const k = Math.max(1, Math.round((r - 1) / 8));
    const candidates = [0, 1, 8 * k + 1];
    return candidates.reduce((best, c) => (Math.abs(r - c) < Math.abs(r - best) ? c : best), candidates[0]);
  };

  // Full length (frames) of the uploaded clip, before trim -- the timeline's
  // rawSegmentLength. The browser reports duration, not an exact frame count,
  // and there is no temporal resample in the H3/LTX-2.3 outpaint path (the
  // backend keeps every decoded frame at the clip's own probed fps -- see
  // backend/utils/video_utils.py), so a fixed-fps estimate can be off by
  // however many frames the clip's real fps differs from `frame_rate`.
  // `clipFramesOverride` lets that be corrected by hand (mirrors
  // InpaintPanel's clipFramesOverride), and the floor/trim bounds/effective
  // length below all derive from `videoRawFrames`, not the raw estimate.
  const estimatedVideoRawFrames = videoDurationSec != null
    ? Math.max(1, Math.round(videoDurationSec * (params.frame_rate ?? 24.0)))
    : 0;
  const videoRawFrames = clipFramesOverride ?? estimatedVideoRawFrames;
  const activeSentVideoSource = sentVideoSourceForClip(sentVideoSource, clipSignatureOf(videoFile));
  const sentVideoRateNote = frameRateMismatchNote(activeSentVideoSource?.fps ?? null, params.frame_rate ?? 24.0, clipFramesOverride != null);
  // The Temporal Placement timeline's synced playhead/seek/loop, against the
  // SAME <video> rendered below -- attachKey is the preview URL so the hook
  // re-attaches whenever a new clip is loaded into that element.
  const inputVideoPlayer = useVideoPlayhead(inputVideoRef, params.frame_rate ?? 24.0, videoPreviewUrl);
  const videoPlacedFrames = Math.max(
    1,
    videoRawFrames - (params.input_trim_start_frames ?? 0) - (params.input_trim_end_frames ?? 0)
  );
  // The bridge clip (BRIDGE placement only) has no trim control -- its full
  // probed length is what the backend preserves at the end of the timeline
  // (see `tail_frames` in generation_utils.plan_video_outpaint_placement).
  const bridgeFrames = bridgeVideoFile && bridgeVideoDurationSec != null
    ? Math.max(1, Math.round(bridgeVideoDurationSec * (params.frame_rate ?? 24.0)))
    : 0;
  const videoConstraints = loadedArchType ? archCapabilities?.video_constraints?.[loadedArchType] : undefined;
  // `shared` mirrors plan_video_outpaint_placement: the generated span's
  // first (and, for a bridge, last) frame is the SAME instant as the
  // preserved boundary frame it anchors to, so it is emitted once rather than
  // twice -- 1 shared frame for an extend, 2 for a bridge (one at each end).
  // `bridgeVideoFile` (rather than `videoPlacement`, declared below from it)
  // is the placement test here: it is the same underlying fact and using it
  // directly avoids a temporal-dead-zone reference to a later `const`.
  const sharedAnchorFrames = bridgeVideoFile ? 2 : 1;
  const preservedFrames = videoPlacedFrames + (bridgeVideoFile ? bridgeFrames : 0);
  // On a boundary-conditioned architecture the preserved clip(s) are PASTED,
  // not resampled, so a `total_frames` shorter than the preserved span itself
  // plus the model's shortest generated span is not a request the backend can
  // fill. This floor keeps that combination off the control rather than only
  // catching it after Generate is pressed.
  const boundaryTotalFramesFloor =
    boundaryPlacementOnly && videoConstraints && videoDurationSec != null
      && (!bridgeVideoFile || bridgeVideoDurationSec != null)
      ? preservedFrames + videoConstraints.min_frames - sharedAnchorFrames
      : undefined;
  // The largest `total_frames` for which the generated span still needs the
  // full amount this model can produce -- past this point extra requested
  // total is not reachable (the generated span is already at `max_frames`,
  // see snapUpValidVideoFrameCount), so the control's ceiling is set here
  // rather than leaving an unbounded value representable in the first place.
  // `undefined` when the arch declares no `max_frames` (unbounded).
  const boundaryTotalFramesCeiling =
    boundaryPlacementOnly && videoConstraints && videoConstraints.max_frames != null && videoDurationSec != null
      && (!bridgeVideoFile || bridgeVideoDurationSec != null)
      ? preservedFrames + videoConstraints.max_frames - sharedAnchorFrames
      : undefined;
  // The only two offsets a boundary-conditioned architecture accepts: flush
  // with the start of the timeline, or flush with its end.
  const boundaryEndOffset = Math.max(0, (params.total_frames ?? 0) - videoPlacedFrames);
  const snapBoundaryOffset = (raw: number): number =>
    Math.abs(raw - 0) <= Math.abs(raw - boundaryEndOffset) ? 0 : boundaryEndOffset;
  // The placement is DERIVED from the offset + whether a bridge clip is
  // present, so there is one source of truth for it (the same derivation the
  // backend does) rather than a second selector state that can disagree.
  const videoPlacement: "extend_forward" | "extend_backward" | "bridge" =
    bridgeVideoFile ? "bridge"
      : (params.input_offset_frames ?? 0) === 0 ? "extend_forward"
        : "extend_backward";
  const setVideoPlacement = (next: "extend_forward" | "extend_backward" | "bridge") => {
    if (next !== "bridge" && bridgeVideoFile) handleClearBridgeVideo();
    setParams(prev => ({
      ...prev,
      input_offset_frames: next === "extend_backward" ? boundaryEndOffset : 0,
    }));
  };

  // A `total_frames` the loaded architecture cannot serve at all -- below the
  // shortest span it can generate -- is replaced by that architecture's own
  // default from the SAME overlay chain the backend resolves from. Mirrors
  // Txt2ImgPanel's normalizeVideoFrames effect: otherwise a value carried over
  // from another architecture sits in the control and is sent anyway, only to
  // be bumped server-side with a warning.
  useEffect(() => {
    if (!archCapabilities || !loadedArchType || !generationDefaults) return;
    const constraints = archCapabilities.video_constraints?.[loadedArchType];
    if (!constraints) return;
    const archDefault = outpaintVideoDefaultsForArch(generationDefaults, loadedArchType)
      .total_frames as number | undefined;
    setParams(prev => (
      (prev.total_frames ?? 0) < constraints.min_frames && archDefault != null
        ? { ...prev, total_frames: archDefault }
        : prev
    ));
  }, [archCapabilities, generationDefaults, loadedArchType]);

  // On a boundary-conditioned architecture, once a clip is loaded a
  // `total_frames` below `preservedFrames + min_frames - sharedAnchorFrames`
  // cannot be filled (the preserved span alone already exceeds it, or leaves
  // less than the shortest generated span the model can produce). Raised
  // rather than clamped silently in the request path, so the control itself
  // always shows the value that will actually be sent.
  // When the current placement is `extend_backward` (offset = total -
  // placed, so the clip stays flush with the END of the timeline),
  // `input_offset_frames` must move together with `total_frames` in the
  // same update -- otherwise the backend's `offset + placed === total`
  // check for that placement fails against the stale offset.
  useEffect(() => {
    if (boundaryTotalFramesFloor == null) return;
    setParams(prev => {
      if ((prev.total_frames ?? 0) >= boundaryTotalFramesFloor) return prev;
      const wasExtendBackward = !bridgeVideoFile && (prev.input_offset_frames ?? 0) !== 0;
      return {
        ...prev,
        total_frames: boundaryTotalFramesFloor,
        input_offset_frames: wasExtendBackward
          ? Math.max(0, boundaryTotalFramesFloor - videoPlacedFrames)
          : prev.input_offset_frames,
      };
    });
  }, [boundaryTotalFramesFloor, videoPlacedFrames, bridgeVideoFile]);

  // `extend_backward` requires `offset + head_frames === total_frames`
  // EXACTLY (generation_utils.plan_video_outpaint_placement's `elif offset +
  // head_frames == requested_total` branch); any other offset is refused
  // with a 400. The timeline lets `total_frames`, `input_trim_start_frames`
  // and `input_trim_end_frames` change independently of `offset` -- most
  // notably OutpaintTimeline's right-trim-handle drag, which changes
  // `trimEnd` (and therefore `videoPlacedFrames`) without touching `offset`
  // (its left-trim-handle drag already compensates `offset` by the same
  // delta it applies to `trimStart`, which is what keeps ITS invariant
  // intact) -- so whenever the head length or the total changes while
  // `extend_backward` is selected, `offset` is re-derived here rather than
  // left to go stale until the backend refuses the request.
  useEffect(() => {
    if (videoPlacement !== "extend_backward") return;
    const correctOffset = Math.max(0, (params.total_frames ?? 0) - videoPlacedFrames);
    setParams(prev => (
      (prev.input_offset_frames ?? 0) === correctOffset ? prev : { ...prev, input_offset_frames: correctOffset }
    ));
  }, [videoPlacement, videoPlacedFrames, params.total_frames]);

  // Pre-generate feedback for a boundary-conditioned architecture (see G1):
  // the GENERATED span -- not the requested total -- is what has to land on
  // this model's own valid-length grid (plan_video_outpaint_placement /
  // TemporalSpec.snap_length), so `total_frames` can silently resolve to a
  // much shorter effective output than requested. Computed here with the
  // SAME arithmetic the backend applies (snapUpValidVideoFrameCount mirrors
  // TemporalSpec.snap_length),
  // so the effective length is known before Generate is pressed rather than
  // only surfacing in a warning after the run.
  const requestedGeneratedFrames = boundaryPlacementOnly
    ? Math.max(1, (params.total_frames ?? 0) - preservedFrames + sharedAnchorFrames)
    : 0;
  const effectiveGeneratedFrames = boundaryPlacementOnly && videoConstraints
    ? (snapUpValidVideoFrameCount(archCapabilities, loadedArchType, requestedGeneratedFrames) ?? requestedGeneratedFrames)
    : 0;
  const effectiveTotalFrames = boundaryPlacementOnly && videoConstraints
    ? preservedFrames + effectiveGeneratedFrames - sharedAnchorFrames
    : (params.total_frames ?? 0);

  // The audio mode's DEFAULT is per-architecture too, and unlike total_frames
  // there is no invalid value to detect: "regenerate" is selectable
  // everywhere, it just means something different per architecture (on one
  // that generates audio only for the frames it generates, it leaves the
  // preserved span silent, which is why that architecture's default is
  // "preserve_input"). So the trigger is the ARCHITECTURE changing rather than
  // the value being out of range: re-resolve from the same overlay chain the
  // backend resolves from, and record which arch the answer belongs to. A
  // choice the user makes afterwards leaves the marker matching and is
  // therefore never overwritten, including across reloads.
  const archAudioMode =
    (outpaintVideoDefaultsForArch(generationDefaults, loadedArchType)
      .outpaint_video_audio_mode as "regenerate" | "preserve_input" | undefined)
    ?? DEFAULT_PARAMS.outpaint_video_audio_mode!;
  useEffect(() => {
    if (!generationDefaults || !loadedArchType) return;
    const resolved = outpaintVideoDefaultsForArch(generationDefaults, loadedArchType)
      .outpaint_video_audio_mode as "regenerate" | "preserve_input" | undefined;
    setParams(prev => (
      prev.outpaint_video_audio_mode_arch === loadedArchType
        ? prev
        : {
          ...prev,
          outpaint_video_audio_mode: resolved ?? prev.outpaint_video_audio_mode,
          outpaint_video_audio_mode_arch: loadedArchType,
        }
    ));
  }, [generationDefaults, loadedArchType]);

  // Re-resolve `steps`/`cfg_scale` from the schema API's per-arch IMAGE
  // overlay (backend IMAGE_GEN_ARCH_OVERLAYS -- NOT the merged `outpaint`
  // base) whenever the LOADED ARCHITECTURE changes -- mirrors this panel's
  // own `outpaint_video_audio_mode_arch` effect just above (and
  // Txt2ImgPanel's identical image-defaults effect verbatim), including the
  // revert-to-base behavior when leaving an overlay-carrying arch
  // (steps/cfg_scale apply to every architecture).
  useEffect(() => {
    if (isVideo || isAudio || !imageDefaultsArch || !generationDefaults) return;
    setParams((prev) => {
      if (prev.image_defaults_arch === imageDefaultsArch) return prev;
      const overlay = (generationDefaults.image_arch_overlays?.[imageDefaultsArch] || {}) as Record<string, unknown>;
      const prevHadOverlay = prev.image_defaults_arch
        && generationDefaults.image_arch_overlays?.[prev.image_defaults_arch];
      const base = generationDefaults.outpaint as Record<string, unknown> | undefined;
      const next: OutpaintPanelParams = { ...prev, image_defaults_arch: imageDefaultsArch };
      if ("steps" in overlay) next.steps = overlay.steps as number;
      else if (prevHadOverlay && base?.steps !== undefined) next.steps = base.steps as number;
      if ("cfg_scale" in overlay) next.cfg_scale = overlay.cfg_scale as number;
      else if (prevHadOverlay && base?.cfg_scale !== undefined) next.cfg_scale = base.cfg_scale as number;
      if ("sampler" in overlay) next.sampler = overlay.sampler as typeof next.sampler;
      else if (prevHadOverlay && base?.sampler !== undefined) next.sampler = base.sampler as typeof next.sampler;
      return next;
    });
  }, [isVideo, isAudio, imageDefaultsArch, generationDefaults, params.image_defaults_arch]);


  const processAudioFile = (file: File) => {
    if (!file.type.startsWith('audio/')) {
      alert('Please upload a valid audio file');
      return;
    }
    if (audioPreviewUrl) {
      URL.revokeObjectURL(audioPreviewUrl);
    }
    setAudioFile(file);
    setAudioDurationSec(null);
    // A brand-new clip resets the placement so it doesn't inherit the
    // previous clip's stale offset/trim (mirrors processVideoFile's reset).
    setParams(prev => ({ ...prev, ...OUTPAINT_AUDIO_PLACEMENT_RESET }));
    setAudioPreviewUrl(URL.createObjectURL(file));
  };

  const handleAudioUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) processAudioFile(file);
  };

  const handleAudioDuration = (duration: number) => {
    if (Number.isFinite(duration) && duration > 0) {
      setAudioDurationSec(duration);
    }
  };

  const handleClearAudio = () => {
    if (audioPreviewUrl) {
      URL.revokeObjectURL(audioPreviewUrl);
    }
    setAudioFile(null);
    setAudioPreviewUrl(null);
    setAudioDurationSec(null);
    setParams(prev => ({ ...prev, ...OUTPAINT_AUDIO_PLACEMENT_RESET }));
  };

  // Backend rule: total_duration must be in (0, 240] seconds. A UX nicety
  // only -- the backend re-validates/clamps regardless (see
  // OUTPAINT_AUDIO_DEFAULTS.total_duration).
  const clampAudioTotalDuration = (n: number): number => Math.min(240, Math.max(0.1, n));

  // ACE-Step VAE latent frame; the Temporal Placement timeline's trim grid.
  const audioTrimGridSec = AUDIO_SEND_GRID.outpaintKept.snap;

  // The waveform selection is the kept span [trim_start, duration - trim_end].
  const inputAudioEditorBinding = ((): Omit<AudioWaveformEditorProps, "src"> => {
    if (isForwardExtendMusic) return { selectionMode: "none" };
    const raw = audioDurationSec;
    return {
      selectionMode: "range",
      selection: raw != null
        ? trimToSelection(params.input_trim_start_sec ?? 0, params.input_trim_end_sec ?? 0, raw)
        : null,
      snapSeconds: audioTrimGridSec,
      minLength: audioTrimGridSec,
      selectionLabel: "Kept input",
      onSelectionChange: (range) => {
        if (raw == null) return;
        const { trimStart, trimEnd } = selectionToTrim(range, raw, audioTrimGridSec, audioTrimGridSec);
        setParams(prev => ({ ...prev, input_trim_start_sec: trimStart, input_trim_end_sec: trimEnd }));
      },
    };
  })();

  const sendToTxt2Img = () => {
    if (!generatedImage) {
      alert("No image to send");
      return;
    }
    if (sendPrompt) {
      const txt2imgParams = JSON.parse(localStorage.getItem("txt2img_params") || "{}");
      txt2imgParams.prompt = params.prompt;
      txt2imgParams.negative_prompt = params.negative_prompt;
      localStorage.setItem("txt2img_params", JSON.stringify(txt2imgParams));
    }
    if (sendParameters) {
      const txt2imgParams = JSON.parse(localStorage.getItem("txt2img_params") || "{}");
      txt2imgParams.steps = params.steps;
      txt2imgParams.cfg_scale = params.cfg_scale;
      txt2imgParams.sampler = params.sampler;
      txt2imgParams.schedule_type = params.schedule_type;
      txt2imgParams.seed = params.seed;
      txt2imgParams.width = params.canvas_width;
      txt2imgParams.height = params.canvas_height;
      localStorage.setItem("txt2img_params", JSON.stringify(txt2imgParams));
    }
    if (onTabChange) onTabChange("txt2img");
  };

  const sendToImg2Img = async () => {
    if (!generatedImage) {
      alert("No image to send");
      return;
    }
    const sourceParams = generatedImageParams || params;
    if (sendImage) {
      try {
        await sendImageToImg2Img(generatedImage);
      } catch (error) {
        console.error("[Outpaint] Failed to send image to img2img:", error);
      }
    }
    sendToPanel(sourceParams as any, "img2img_params", {
      sendPrompt,
      sendParameters,
      includeDenoising: true,
      dispatchEvent: "img2img_params_updated",
    });
    if (onTabChange) onTabChange("img2img");
  };

  const sendToInpaintPanel = async () => {
    if (!generatedImage) {
      alert("No image to send");
      return;
    }
    if (sendImage) {
      try {
        await sendImageToInpaint(generatedImage);
      } catch (error) {
        console.error("[Outpaint] Failed to send image to inpaint:", error);
      }
    }
    if (onTabChange) onTabChange("inpaint");
  };

  const sendToUpscale = async () => {
    if (!generatedImage) {
      alert("No image to send");
      return;
    }
    if (sendImage) {
      try {
        await sendImageToUpscale(generatedImage);
      } catch (error) {
        console.error("[Outpaint] Failed to send image to upscale:", error);
      }
    }
    if (onTabChange) onTabChange("upscale");
  };

  // Outpaint's own outpaint_vid result -> Outpaint again (self-send = iterate
  // an extend, e.g. keep pushing the clip further out).
  // The result plays from its proxy in the receiving panel and uploads the original.
  const resultVideoInfo = () => ({
    fps: generatedVideoInfo?.fps ?? null,
    numFrames: generatedVideoInfo?.num_frames ?? null,
    frames: null,
    masterUrl: generatedVideo,
  });

  const sendVideoResultToOutpaint = async () => {
    if (!generatedVideo) {
      alert("No video to send");
      return;
    }
    try {
      await sendVideoToOutpaint(generatedVideoPlaybackUrl || generatedVideo, { galleryId: generatedVideoGalleryId, video: resultVideoInfo() });
    } catch (error) {
      console.error("[Outpaint] Failed to reuse video as outpaint input:", error);
      alert("Failed to send the video to outpaint");
      return;
    }
    if (onTabChange) onTabChange("outpaint");
  };

  // Outpaint's own outpaint_vid result -> Inpaint's temporal inpaint clip input.
  const sendVideoResultToInpaint = async () => {
    if (!generatedVideo) {
      alert("No video to send");
      return;
    }
    try {
      await sendVideoToInpaint(generatedVideoPlaybackUrl || generatedVideo, { galleryId: generatedVideoGalleryId, video: resultVideoInfo() });
    } catch (error) {
      console.error("[Outpaint] Failed to send video to inpaint:", error);
      alert("Failed to send the video to inpaint");
      return;
    }
    if (onTabChange) onTabChange("inpaint");
  };

  // Outpaint's own outpaint_vid result -> the ref2va reference track
  // (whole-clip conditioning, not a placement anchor -- see sendVideoToReference).
  const sendVideoResultToReference = () => {
    if (!generatedVideo) {
      alert("No video to send");
      return;
    }
    void sendVideoToReference(generatedVideo);
    if (onTabChange) onTabChange("txt2img");
  };

  // Outpaint's own outpaint_aud result -> Outpaint again (self-send = iterate
  // an extend).
  const sendAudioResultToOutpaint = () => {
    if (!generatedAudio) {
      alert("No audio to send");
      return;
    }
    void sendAudioToOutpaint(generatedAudio, { galleryId: generatedAudioGalleryId, lyrics: generatedAudioParams?.lyrics ?? null });
    if (onTabChange) onTabChange("outpaint");
  };

  // Outpaint's own outpaint_aud result -> Img2Img as the aud2aud reference clip.
  const sendAudioResultToImg2Img = () => {
    if (!generatedAudio) {
      alert("No audio to send");
      return;
    }
    void sendAudioToImg2Img(generatedAudio, { galleryId: generatedAudioGalleryId, lyrics: generatedAudioParams?.lyrics ?? null });
    if (onTabChange) onTabChange("img2img");
  };

  const { addToQueue, currentItem, progressSnapshot, externalGenerations, completedResults } = useGenerationQueue();

  const clearGeneratedOutputs = () => {
    setGeneratedImage(null);
    setGeneratedImageWarnings([]);
    setGeneratedVideo(null);
    setGeneratedVideoPlaybackUrl(null);
    setGeneratedVideoInfo(null);
    setGeneratedVideoSeed(null);
    setGeneratedVideoGalleryId(null);
    setGeneratedVideoWarnings([]);
    setGeneratedAudio(null);
    setGeneratedAudioInfo(null);
    setGeneratedAudioSeed(null);
    setGeneratedAudioGalleryId(null);
    setGeneratedAudioWarnings([]);
  };

  useGenerationPanelProgress({
    panel: "outpaint",
    completedRevision: completedResults.outpaint?.revision,
    externalGenerations,
    setExternalActive,
    onExternalStart: () => clearForExternal([
      [generatedImage, setGeneratedImage, null],
      [generatedImageWarnings, setGeneratedImageWarnings, []],
      [generatedVideo, setGeneratedVideo, null],
      [generatedVideoPlaybackUrl, setGeneratedVideoPlaybackUrl, null],
      [generatedVideoInfo, setGeneratedVideoInfo, null],
      [generatedVideoSeed, setGeneratedVideoSeed, null],
      [generatedVideoGalleryId, setGeneratedVideoGalleryId, null],
      [generatedVideoWarnings, setGeneratedVideoWarnings, []],
      [generatedAudio, setGeneratedAudio, null],
      [generatedAudioInfo, setGeneratedAudioInfo, null],
      [generatedAudioSeed, setGeneratedAudioSeed, null],
      [generatedAudioGalleryId, setGeneratedAudioGalleryId, null],
      [generatedAudioWarnings, setGeneratedAudioWarnings, []],
    ]),
    currentItem,
    progressSnapshot,
    reportSubProgress,
    setIsGenerating,
    setProgress,
    setTotalSteps,
    setProgressMessage,
    setPreviewImage,
    onItemStart: clearGeneratedOutputs,
  });

  useEffect(() => {
    const result = completedResults.outpaint;
    if (!result || queueItemBelongsToPanel(currentItem, "outpaint")) return;
    setPreviewImage(null);
    if (result.kind === "image") {
      setGeneratedImage(result.url);
      setGeneratedImageSeed(result.seed ?? null);
      setGeneratedImageAncestralSeed(result.ancestralSeed ?? null);
      setGeneratedImageParams(result.params as OutpaintPanelParams);
      setGeneratedImageWarnings(result.warnings ?? []);
      setGeneratedVideo(null);
      setGeneratedAudio(null);
    } else if (result.kind === "video") {
      setGeneratedVideo(result.url);
      setGeneratedVideoPlaybackUrl(result.playbackUrl || null);
      setGeneratedVideoInfo(result.info as typeof generatedVideoInfo);
      setGeneratedVideoSeed(result.seed ?? null);
      setGeneratedVideoGalleryId(result.galleryId ?? null);
      setGeneratedVideoParams(result.params as OutpaintPanelParams);
      setGeneratedVideoWarnings(result.warnings ?? []);
      setGeneratedImage(null);
      setGeneratedAudio(null);
    } else if (result.kind === "audio") {
      setGeneratedAudio(result.url);
      setGeneratedAudioInfo(result.info as typeof generatedAudioInfo);
      setGeneratedAudioSeed(result.seed ?? null);
      setGeneratedAudioGalleryId(result.galleryId ?? null);
      setGeneratedAudioParams(result.params as OutpaintPanelParams);
      setGeneratedAudioWarnings(result.warnings ?? []);
      setGeneratedImage(null);
      setGeneratedVideo(null);
    }
  }, [completedResults.outpaint, currentItem]);

  const [visibility] = useState({ lora: true, controlnet: true });

  const handleAddToQueue = async () => {
    if (!params.prompt) {
      alert("Please enter a prompt");
      return;
    }

    // Which endpoint this request goes to is decided from a FRESH read of
    // GET /models/current, not from the cached isVideo/isAudio render flags:
    // the model can change under an open page (API call, backend restart,
    // second tab), and routing an image request at a video model costs a 400
    // whose message is about the wrong thing. The cached flags remain the
    // render-time hint; only the dispatch decision is re-verified.
    const modality = await resolveModality();
    const irisFiles = irisReferences.snapshot();
    if (modality.modelInfo?.type === "iris_3b" && irisFiles === null) {
      alert("Wait for Iris reference images to finish loading, or resolve the image error before generating.");
      return;
    }
    if (modality.modelInfo?.type === "ming_image_01" && modality.modelInfo.profile === "layer_decompose") {
      alert("Ming Layer supports txt2img with references and img2img. Load the Design checkpoint for outpaint.");
      return;
    }
    const videoMode = modality.isVideo;
    const audioMode = modality.isAudio;

    if (videoMode && modality.modelInfo?.type === "minimax_h3" && modality.modelInfo?.variant === "hybrid") {
      alert("A merged MiniMax-H3 checkpoint is released for text-to-video only, which is the Txt2Img tab with this model loaded. Extending a clip is refused: it was not part of the comparison that released the merge.");
      return;
    }

    const { replaceWildcardsInPrompt } = await import("@/utils/wildcardStorage");
    let processedPrompt = await replaceWildcardsInPrompt(params.prompt);
    const processedNegativePrompt = supportsNegativePrompt
      ? await replaceWildcardsInPrompt(params.negative_prompt || "")
      : "";

    if (!videoMode && !audioMode && modality.modelInfo?.type === "qwen_image_21" && inputImagePreview) {
      try {
        const upsampled = await maybeUpsampleQwen21Prompt({
          prompt: processedPrompt,
          mode: "i2i",
          images: [inputImagePreview],
        });
        if (upsampled) processedPrompt = upsampled.prompt;
      } catch (error: any) {
        alert(error?.message || "Qwen 2.1 prompt upsampling failed");
        return;
      }
    }

    if (!videoMode && !audioMode && modality.modelInfo?.type === "ming_image_01") {
      try {
        const upsampled = await maybeUpsampleMingPrompt({
          prompt: processedPrompt, mode: "i2i", images: [inputImagePreview!],
          width: params.canvas_width, height: params.canvas_height, layers: params.ming_image_01_layers,
        });
        if (upsampled) processedPrompt = upsampled.prompt;
      } catch (error: any) {
        alert(error?.response?.data?.detail || error?.message || "Ming prompt rewriting failed");
        return;
      }
    }

    if (videoMode && modality.modelInfo?.type === "minimax_h3") {
      try {
        const assisted = await maybeTransformH3PromptForGeneration({
          prompt: processedPrompt,
          mode: modality.modelInfo?.variant === "ref2va" ? "ref2va" : "t2va",
          // duration_seconds tells Prompt Assist how long a timeline to write
          // shots against (see backend/core/extensions/
          // minimax_h3_prompt_assistant.py's shot-timestamp validation: "A
          // shot timestamp is outside the target duration"). The model only
          // GENERATES the new span -- the preserved clip is pasted, not
          // sampled -- so that is the timeline Prompt Assist's shots have to
          // fit inside, not the requested total (which includes the
          // preserved frames and, on a boundary-conditioned architecture, may
          // not even be the length actually generated -- see G1).
          durationSeconds: (boundaryPlacementOnly && videoDurationSec != null
            ? effectiveGeneratedFrames
            : (params.total_frames ?? 121)) / (params.frame_rate ?? 24),
          references: createH3ReferenceInventory({
            pictures: h3ReferenceImages.length,
            videos: 1 + (bridgeVideoFile ? 1 : 0),
          }),
        });
        processedPrompt = assisted.prompt;
      } catch (error: any) {
        alert(error?.message || "MiniMax H3 Prompt Assist failed");
        return;
      }
    }

    // Video mode: a video model (LTX-2.3) is loaded -> enqueue an
    // outpaint_vid item using the uploaded clip. No loop-generation (matches
    // Upscale + the video/audio branches of the merged txt2img/img2img panels).
    if (videoMode) {
      if (!videoFile) {
        alert("Please upload an input video clip");
        return;
      }
      const videoParams: OutpaintVideoParams = {
        prompt: processedPrompt,
        negative_prompt: processedNegativePrompt,
        width: params.width,
        height: params.height,
        total_frames: params.total_frames,
        frame_rate: params.frame_rate,
        num_inference_steps: params.num_inference_steps,
        guidance_scale: params.guidance_scale,
        seed: params.seed,
        num_videos_per_prompt: params.num_videos_per_prompt,
        max_sequence_length: params.max_sequence_length,
        audio_enable: params.audio_enable,
        input_offset_frames: params.input_offset_frames,
        input_trim_start_frames: params.input_trim_start_frames,
        input_trim_end_frames: params.input_trim_end_frames,
        outpaint_video_audio_mode: params.outpaint_video_audio_mode,
        video_lossless: params.video_lossless,
        blocks_to_swap: params.video_blocks_to_swap,
        fuse_output_proj: params.fuse_output_proj,
        fbcache_enable: params.fbcache_enable,
        fbcache_threshold: params.fbcache_threshold,
        fbcache_warmup_steps: params.fbcache_warmup_steps,
        spectrum_enable: params.spectrum_enable,
        spectrum_w: params.spectrum_w,
        spectrum_w_decay: params.spectrum_w_decay,
        spectrum_delta_cap: params.spectrum_delta_cap,
        spectrum_m: params.spectrum_m,
        spectrum_lam: params.spectrum_lam,
        spectrum_warmup_steps: params.spectrum_warmup_steps,
        spectrum_window_size: params.spectrum_window_size,
        spectrum_flex_window: params.spectrum_flex_window,
        spectrum_tail: params.spectrum_tail,
        spectrum_max_cache: params.spectrum_max_cache,
        vae_path: params.vae_path,
        text_encoder_path: params.text_encoder_path,
        // Only "int8" is applied on LTX-2.3 (one-time in-place conversion of the
        // video DiT); other values warn and are ignored server-side.
        unet_quantization: params.unet_quantization,
        // ltx2 is in quantized_linear_archs, so the QuantizedGemmSelect control
        // is rendered for a loaded LTX-2.3 model and must actually be sent.
        quantized_gemm_mode: params.quantized_gemm_mode,
        // MiniMax-H3 ref2va, extend_forward only. Sent unconditionally (the
        // backend ignores it when there is nothing to size); the images
        // themselves ride on the queue item like inputVideo/bridgeVideo.
        reference_image_size: h3ReferenceImageSize,
        // Applied by MiniMax-H3; accepted-and-warned by LTX-2.3 (no video LoRA
        // loader). Same selector/list as image outpaint's `params.loras`.
        loras: params.loras,
      };
      addToQueue({
        type: "outpaint_vid",
        panel: "outpaint",
        params: videoParams as any,
        inputVideo: videoUploadFor(sentVideoSource, videoFile, clipSignatureOf(videoFile)) ?? videoFile,
        // Bridge placement only; undefined otherwise, and the backend refuses
        // it on an architecture that has no bridge placement.
        bridgeVideo: bridgeVideoFile || undefined,
        // MiniMax-H3 ref2va, extend_forward only; empty otherwise (the
        // backend gate refuses reference_images on every other row, so an
        // empty list is a no-op request there rather than a wrong one).
        referenceImages: isRef2Va && videoPlacement === "extend_forward" ? h3ReferenceImages : undefined,
        prompt: processedPrompt,
      });
      return;
    }

    // Audio mode: an audio model (ACE-Step 1.5 or MiniMax Music 3) is loaded
    // -> enqueue an outpaint_aud item using the uploaded/selected reference
    // clip. No loop-generation (matches Upscale + the video/audio branches of
    // the merged txt2img/img2img panels). No negative_prompt (the audio
    // route has no such field).
    if (audioMode) {
      const freshIsAceMusic = modality.modelInfo?.type === "ace_music";
      if (!audioFile) {
        alert(isMusic3
          ? "Please select a MiniMax Music 3 song from the gallery (\"Send to Outpaint\") to extend"
          : freshIsAceMusic
            ? "Please select an ACE Music song from the gallery (\"Send to Outpaint\") to extend"
            : "Please upload a reference audio clip");
        return;
      }
      // Not yet resolved for this arch (out-of-band model switch): use its overlay, as the effect would.
      const aceMusicExtendSec = params.audio_defaults_arch === "ace_music"
        ? params.extend_duration_sec
        : generationDefaults?.outpaint_audio_arch_overlays?.ace_music?.extend_duration_sec as number | undefined;
      if (freshIsAceMusic && audioDurationSec != null && aceMusicExtendSec != null
          && audioDurationSec + aceMusicExtendSec > 600) {
        alert(`ACE Music songs are limited to 600 s; this song is ${audioDurationSec.toFixed(2)} s long.`);
        return;
      }
      const aceMusicPrepend = (params.ace_music_placement ?? "extend_forward") === "extend_backward";
      if (freshIsAceMusic && aceMusicPrepend && aceMusicExtendSec != null && aceMusicExtendSec < 2) {
        alert("An ACE Music intro must be at least 2 s long.");
        return;
      }
      const aceMusicExtendFrom = aceMusicPrepend ? "auto" : params.ace_music_extend_from ?? "auto";
      let aceMusicExtendFromSec: number | undefined;
      if (freshIsAceMusic && aceMusicExtendFrom === "end") {
        if (audioDurationSec == null) {
          alert("The song length is not known yet; wait for the song to load or choose Automatic.");
          return;
        }
        aceMusicExtendFromSec = audioDurationSec;
      } else if (freshIsAceMusic && aceMusicExtendFrom === "point") {
        const pointSec = params.ace_music_extend_point_sec;
        if (pointSec == null || !(pointSec > 0) || (audioDurationSec != null && pointSec > audioDurationSec)) {
          alert(`Set the extend point in seconds, above 0${audioDurationSec != null
            ? ` and at most the song length (${audioDurationSec.toFixed(2)} s)` : ""}.`);
          return;
        }
        aceMusicExtendFromSec = pointSec;
      }
      const audioParams: OutpaintAudioParams = {
        // MiniMax Music 3: ALWAYS sent empty, never `processedPrompt`/
        // `params.lyrics` -- the backend warns whenever a supplied non-empty
        // prompt/lyrics differs from the sidecar's own stored value (it is
        // always ignored either way), and since these fields are rendered
        // disabled on this architecture there would be no way to clear that
        // warning short of typing into a field the UI itself refuses to let
        // the user edit. ACE-Step is unaffected: it still gets the real
        // caption/lyrics text.
        prompt: isMusic3 || freshIsAceMusic ? "" : processedPrompt,
        lyrics: isMusic3 || freshIsAceMusic ? "" : params.lyrics,
        seed: params.seed,
        // ACE-Step controls and timeline placement must not leak into ACE Music's request.
        ...(freshIsAceMusic ? {} : {
          inference_steps: params.inference_steps,
          guidance_scale: params.guidance_scale,
          shift: params.shift,
          vocal_language: params.vocal_language,
          total_duration: params.total_duration,
          input_offset_sec: params.input_offset_sec,
          input_trim_start_sec: params.input_trim_start_sec,
          input_trim_end_sec: params.input_trim_end_sec,
        }),
        loras: freshIsAceMusic ? [] : params.loras,
        // MiniMax Music 3 / ACE Music extend only. `placement` is REQUIRED with no
        // default (see OutpaintAudioParams's own field docstring) -- omitted
        // entirely, not sent as undefined/null, when neither architecture is
        // loaded, so ACE-Step's request is byte-for-byte what it always
        // was.
        ...(freshIsAceMusic && aceMusicPrepend ? {
          placement: "extend_backward" as const,
          extend_duration_sec: aceMusicExtendSec,
          ...(params.audio_defaults_arch === "ace_music" ? {
            ace_music_prepend_candidates: params.ace_music_prepend_candidates,
            ace_music_prepend_score_sec: params.ace_music_prepend_score_sec,
            ace_music_prepend_transition_sec: params.ace_music_prepend_transition_sec,
            ace_music_prepend_intro_tag: params.ace_music_prepend_intro_tag,
          } : {}),
        } : freshIsAceMusic ? {
          placement: "extend_forward" as const,
          extend_duration_sec: aceMusicExtendSec,
          ace_music_extend_from_sec: aceMusicExtendFromSec,
          ace_music_edit_score: params.ace_music_edit_score,
          ace_music_edit_lyrics: params.ace_music_edit_lyrics,
          // Not yet resolved for this arch: omitted, so the server overlay applies.
          ...(params.audio_defaults_arch === "ace_music" ? {
            ace_music_end_allowance_sec: params.ace_music_end_allowance_sec,
            ace_music_end_fade_sec: params.ace_music_end_fade_sec,
            ace_music_reference_strength: params.ace_music_reference_strength,
            ace_music_guide_strength: params.ace_music_guide_strength,
            ace_music_render_mode: params.ace_music_render_mode,
            ace_music_guide_span: params.ace_music_guide_span,
          } : {}),
          ...aceMusicReferenceStart(params.ace_music_reference_strength, params.ace_music_reference_start_sec,
            params.ace_music_reference_seconds),
          ...aceMusicGuideOptional(params),
        } : isMusic3 ? {
          placement: "extend_forward" as const,
          extend_duration_sec: params.extend_duration_sec,
          num_inference_steps: params.music3_num_inference_steps,
          flow_guidance_scale: params.flow_guidance_scale,
        } : {}),
        // Weight-only quantization (both axes). The panel controls are rendered
        // from arch capabilities, and `acestep` is now in runtime_int8_archs +
        // quantized_linear_archs, so these must be carried into the audio
        // params or the UI value is silently dropped. ACE Music refuses non-default values.
        unet_quantization: freshIsAceMusic ? undefined : params.unet_quantization,
        quantized_gemm_mode: freshIsAceMusic ? undefined : params.quantized_gemm_mode,
        blocks_to_swap: !freshIsAceMusic && params.enable_block_swap ? params.blocks_to_swap : 0,
        use_pinned_memory: freshIsAceMusic ? undefined : params.use_pinned_memory,
        block_swap_ring_size: freshIsAceMusic ? undefined : params.block_swap_ring_size,
      };
      addToQueue({
        type: "outpaint_aud",
        panel: "outpaint",
        params: audioParams as any,
        inputAudio: audioFile,
        prompt: processedPrompt,
      });
      return;
    }

    if (!inputImagePreview) {
      alert("Please upload an input image");
      return;
    }

    // NOTE: Loop Generation is intentionally out of scope for the Outpaint
    // tab (all phases) -- matches Upscale + the video/audio branches of the
    // merged txt2img/img2img panels. No stepParams / loop group wiring here.
    addToQueue({
      type: "outpaint",
      panel: "outpaint",
      params: {
        ...params,
        ...(modality.modelInfo?.type === "iris_3b" ? { ref_images: irisFiles ?? [] } : {}),
        prompt: processedPrompt,
        negative_prompt: processedNegativePrompt,
        ...(loadedArchType === "moss_image" ? { ref_images: nativeReferenceImages.length ? [...nativeReferenceImages] : undefined } : {}),
        // Frozen at enqueue: the dispatcher has no view of this panel's UI state.
        developer_mode: developerMode,
        ...(showAdvancedCFG ? {} : {
          cfg_schedule_type: "constant",
          cfg_rescale_snr_alpha: 0.0,
          cfg_initial_update_enabled: false,
          cfg_initial_update_max_rms: undefined,
          cfg_initial_update_sigma_min: undefined,
          cfg_guidance_interval_enabled: false,
          cfg_guidance_interval_sigma_max: undefined,
          dynamic_threshold_percentile: 0.0,
        }),
      },
      inputImage: inputImagePreview,
      prompt: processedPrompt,
    });
  };

  const placementParams: OutpaintPlacementParams = {
    canvas_width: params.canvas_width ?? 1536,
    canvas_height: params.canvas_height ?? 1536,
    place_x: params.place_x ?? 0,
    place_y: params.place_y ?? 0,
    place_width: params.place_width || inputImageSize?.width || 1024,
    place_height: params.place_height || inputImageSize?.height || 1024,
    input_crop_x: params.input_crop_x ?? 0,
    input_crop_y: params.input_crop_y ?? 0,
    input_crop_w: params.input_crop_w ?? 0,
    input_crop_h: params.input_crop_h ?? 0,
    outpaint_fill_mode: params.outpaint_fill_mode || "replicate",
    mask_blur: params.mask_blur ?? 4,
  };

  // Per-tab body content for the "Outpaint Options" TabbedOptions instance
  // below. Every control here is unchanged from its original inline
  // location (same param binding / handler / conditional reveal) -- only
  // the container changed (see OUTPAINT_OPTIONS_TABS / OUTPAINT_OPTIONS_TAB_KEYS
  // / isOutpaintOptionsTabActive above, and frontend/src/components/common/
  // TabbedOptions.tsx for the shared chrome).
  const outpaintOptionsTabRender: Record<OutpaintOptionsTabId, () => JSX.Element> = {
    controlnet: () => (
      <div className="space-y-3">
        {/* Outpaint ControlNet (structure continuity): synthesizes an
            edge-extrapolation control image (canny/lineart) from the
            placed region and conditions the generated surround with it,
            tapering out with distance/schedule progress. See
            backend/api/routes.py generate_outpaint outpaint_controlnet_*
            Form params. */}
        <p className="text-xs text-gray-500">
          MOSS-Image supports edge extrapolation with a native RGB Control artifact, or crop-mask conditioning with a native outpaint artifact. SD/SDXL support their corresponding ControlNet models.
          {loadedArchType === "moss_image" ? "MOSS preserves the placed source pixels exactly and can combine this with other native Control entries." : "Mutually exclusive with a user-supplied ControlNet/LLLite above; forces Boundary Relax Paste Mode to Exact and disables Seam Structure Continuity while active."}
        </p>
        <div className="flex items-center space-x-2">
          <input
            type="checkbox"
            id="outpaint_controlnet_enable"
            checked={params.outpaint_controlnet_enable ?? false}
            onChange={(e) => setParams({ ...params, outpaint_controlnet_enable: e.target.checked })}
            disabled={isGenerating}
            className="w-4 h-4"
          />
          <label htmlFor="outpaint_controlnet_enable" className="text-sm text-gray-300">
            Enable
          </label>
        </div>
        {params.outpaint_controlnet_enable && (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <Select
              label="Mode"
              options={[
                { value: "edge_extrapolate", label: "Edge extrapolate (anytest)" },
                { value: "crop_mask", label: "Crop mask (trained outpaint CN)" },
              ]}
              value={params.outpaint_controlnet_mode || "edge_extrapolate"}
              onChange={(e) => setParams({ ...params, outpaint_controlnet_mode: e.target.value })}
            />
            <p className="text-xs text-gray-500 sm:col-span-2">
              {params.outpaint_controlnet_mode === "crop_mask"
                ? "Crop mask: builds the trained 4-channel crop+mask conditioning. Requires a ControlNet trained with conditioning_mode=outpaint (SD diffusers directory or MOSS native artifact, including its mask ablation). Detector/depth/taper do not apply."
                : "Edge extrapolate: detects and extrapolates boundary-crossing edges over a guessed geometry (any structure ControlNet)."}
            </p>
            <Select
              label="ControlNet Model"
              options={
                outpaintControlNetModels.length > 0
                  ? outpaintControlNetModels.map((m) => ({ value: m.path, label: m.name }))
                  : [{ value: "", label: "No ControlNet models found" }]
              }
              value={params.outpaint_controlnet_model || ""}
              onChange={(e) => setParams({ ...params, outpaint_controlnet_model: e.target.value })}
              disabled={isGenerating || outpaintControlNetModels.length === 0}
            />
            <Select
              label="Detector"
              options={[
                { value: "canny", label: "Canny" },
                { value: "lineart", label: "Lineart" },
                { value: "lineart_anime", label: "Lineart (Anime)" },
              ]}
              value={params.outpaint_controlnet_detector || "canny"}
              onChange={(e) => setParams({ ...params, outpaint_controlnet_detector: e.target.value })}
            />
            <Slider
              label="Conditioning Scale"
              min={0.0}
              max={1.5}
              step={0.05}
              value={params.outpaint_controlnet_scale ?? 0.6}
              onChange={(e) => setParams({ ...params, outpaint_controlnet_scale: parseFloat(e.target.value) })}
            />
            <Slider
              label="Guidance Start (schedule progress)"
              min={0}
              max={1}
              step={0.05}
              value={params.outpaint_controlnet_guidance_start ?? 0.0}
              onChange={(e) => setParams({ ...params, outpaint_controlnet_guidance_start: parseFloat(e.target.value) })}
            />
            <Slider
              label="Guidance End (schedule progress)"
              min={0}
              max={1}
              step={0.05}
              value={params.outpaint_controlnet_guidance_end ?? 0.55}
              onChange={(e) => setParams({ ...params, outpaint_controlnet_guidance_end: parseFloat(e.target.value) })}
            />
            <Slider
              label="Extrapolation Depth (px)"
              min={32}
              max={320}
              step={16}
              value={params.outpaint_controlnet_depth ?? 160}
              onChange={(e) => setParams({ ...params, outpaint_controlnet_depth: parseFloat(e.target.value) })}
            />
            <Slider
              label="Confidence Taper"
              min={0.5}
              max={4.0}
              step={0.25}
              value={params.outpaint_controlnet_taper ?? 2.0}
              onChange={(e) => setParams({ ...params, outpaint_controlnet_taper: parseFloat(e.target.value) })}
            />
            {params.outpaint_controlnet_mode === "crop_mask" && (
              <>
                {typeof generationDefaults?.outpaint?.outpaint_controlnet_edge_feather_px === "number" && <Slider
                  label="Condition Edge Feather (px)"
                  min={0} max={64} step={1}
                  value={Number(params.outpaint_controlnet_edge_feather_px ?? generationDefaults?.outpaint?.outpaint_controlnet_edge_feather_px)}
                  onChange={(e) => setParams({ ...params, outpaint_controlnet_edge_feather_px: Number(e.target.value) })}
                />}
                <Slider
                  label="Corner Residual Gate Radius (px)"
                  min={0}
                  max={64}
                  step={2}
                  value={params.outpaint_controlnet_corner_gate_radius_px ?? 0.0}
                  onChange={(e) => setParams({ ...params, outpaint_controlnet_corner_gate_radius_px: parseFloat(e.target.value) })}
                />
                <Slider
                  label="Corner Residual Gate Min"
                  min={0}
                  max={1}
                  step={0.05}
                  value={params.outpaint_controlnet_corner_gate_min ?? 1.0}
                  onChange={(e) => setParams({ ...params, outpaint_controlnet_corner_gate_min: parseFloat(e.target.value) })}
                />
                <p className="text-xs text-gray-500 sm:col-span-2">
                  Attenuates the ControlNet residual in a disk of this radius around each of the 4 placed-rect corners, down to the min value at the corner center. Edges away from corners keep full residual strength. Radius 0 = disabled.
                </p>
                <Slider
                  label="Corner Conditioning Radius (px)"
                  min={0}
                  max={64}
                  step={2}
                  value={params.outpaint_controlnet_corner_radius_px ?? 0.0}
                  onChange={(e) => setParams({ ...params, outpaint_controlnet_corner_radius_px: parseFloat(e.target.value) })}
                />
                <p className="text-xs text-gray-500 sm:col-span-2">
                  Rounds the ControlNet conditioning&apos;s known/unknown boundary at each corner instead of a sharp 90-degree vertex. Only takes effect together with a nonzero edge feather. 0 = disabled.
                </p>
                <Slider
                  label="Pin Corner Relax Radius (px)"
                  min={0}
                  max={64}
                  step={2}
                  value={params.outpaint_pin_corner_relax_radius_px ?? 0.0}
                  onChange={(e) => setParams({ ...params, outpaint_pin_corner_relax_radius_px: parseFloat(e.target.value) })}
                />
                <Slider
                  label="Pin Corner Relax Min"
                  min={0}
                  max={1}
                  step={0.05}
                  value={params.outpaint_pin_corner_relax_min ?? 1.0}
                  onChange={(e) => setParams({ ...params, outpaint_pin_corner_relax_min: parseFloat(e.target.value) })}
                />
                <p className="text-xs text-gray-500 sm:col-span-2">
                  Softens the per-step known-region pin in a disk of this radius around each of the 4 placed-rect corners, down to the min value at the corner center. Edges away from corners keep the full pin. The preserved rect stays byte-exact via the final paste. Radius 0 = disabled.
                </p>
              </>
            )}
          </div>
        )}
      </div>
    ),

    regional_prompt: () => (
      <div className="space-y-3">
        {/* Regional additional prompt (image outpaint only, SD/SDXL): conditions
            ONLY the generated region, leaving the main prompt + the placed
            (preserved) region untouched. See backend/api/routes.py
            generate_outpaint region_* Form params. */}
        <p className="text-xs text-gray-500">
          Conditions only the generated region — the main prompt above and the placed (preserved) input pixels are unaffected.
          {loadedArchType === "moss_image"
            ? "MOSS Spatial CFG blends extra predictions. Attention appends read-only caption K/V with a spatial log-bias and no extra DiT forward."
            : 'Spatial CFG adds regional prediction calls. SD/SDXL Attention appends cross-attention tokens.'}
        </p>
        <TextareaWithTagSuggestions
          label="Generated-region positive prompt"
          placeholder="Additional prompt applied only in the generated region..."
          rows={2}
          value={params.region_prompt || ""}
          onChange={(e) => setParams({ ...params, region_prompt: e.target.value })}
          enableWeightControl={true}
        />
        <div className="relative">
          <TextareaWithTagSuggestions
            label="Generated-region negative prompt"
            placeholder="Additional negative prompt applied only in the generated region..."
            rows={2}
            value={params.region_negative_prompt || ""}
            onChange={(e) => setParams({ ...params, region_negative_prompt: e.target.value })}
            enableWeightControl={true}
          />
          <button
            type="button"
            onClick={() => setParams({
              ...params,
              region_negative_prompt: "ui, hud, frame, border, text, watermark, logo, letterbox, game screenshot, game ui, health bar, speech bubble, dialogue box",
            })}
            className="mt-1 px-2 py-1 text-xs bg-gray-700 hover:bg-gray-600 rounded"
          >
            Fill with chrome-suppression default
          </button>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <Slider
            label="Regional Prompt Strength"
            min={0}
            max={2}
            step={0.05}
            value={params.region_prompt_strength ?? DEFAULT_PARAMS.region_prompt_strength}
            onChange={(e) => setParams({ ...params, region_prompt_strength: parseFloat(e.target.value) })}
          />
          <Select
            label="Regional Prompt Method"
            options={[
              { value: "cfg", label: "Spatial CFG (stronger, ~2x slower)" },
              { value: "attention", label: "Attention (no extra prediction)" },
            ]}
            value={params.region_prompt_method ?? DEFAULT_PARAMS.region_prompt_method}
            onChange={(e) => setParams({ ...params, region_prompt_method: e.target.value })}
          />
          <Slider
            label="Region Mask Feather (latent px)"
            min={0}
            max={8}
            step={0.5}
            value={params.region_mask_feather ?? DEFAULT_PARAMS.region_mask_feather}
            onChange={(e) => setParams({ ...params, region_mask_feather: parseFloat(e.target.value) })}
          />
        </div>
      </div>
    ),

    seam: () => (
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 items-start">
        <div className="space-y-3">
          <div className="text-sm font-medium text-gray-300">Exposure Seam Harmonizer</div>
          <p className="text-xs text-gray-500">Matches generated-side exposure before the seam corrections and final paste. VAE reconstruction modes skip these paste corrections.</p>
          <label className="flex items-center space-x-2">
            <input type="checkbox" checked={Boolean(params.outpaint_seam_fix)} disabled={isGenerating || params.outpaint_seam_fix===undefined}
              onChange={e=>setParams({...params,outpaint_seam_fix:e.target.checked})} />
            <span>Enable exposure harmonization</span>
          </label>
        </div>
        {/* Seam Membrane: post-decode harmonic boundary-offset blend.
            Adjusts generated pixels to meet the preserved boundary
            exactly; the preserved region remains byte-identical. See
            backend/core/inference/seam_membrane.py +
            backend/api/routes.py generate_outpaint outpaint_seam_membrane*
            Form params. */}
        <div className="space-y-3">
          <div className="text-sm font-medium text-gray-300">Seam Membrane</div>
          <p className="text-xs text-gray-500">
            Solves a smooth per-channel offset field over the generated region, equal to the preserved rectangle&apos;s own pixels at the seam and diffused smoothly away from it, tapering to zero over a fixed band.
            Runs after the exposure harmonizer above and before the final unconditional paste; the preserved rectangle stays byte-identical.
          </p>
          <div className="flex items-center space-x-2">
            <input
              type="checkbox"
              id="outpaint_seam_membrane"
              checked={params.outpaint_seam_membrane ?? DEFAULT_PARAMS.outpaint_seam_membrane}
              onChange={(e) => setParams({ ...params, outpaint_seam_membrane: e.target.checked })}
              disabled={isGenerating}
              className="w-4 h-4"
            />
            <label htmlFor="outpaint_seam_membrane" className="text-sm text-gray-300">
              Enable
            </label>
          </div>
          {params.outpaint_seam_membrane && developerMode && (
            <Slider
              label="Taper Band (px, 0 = auto)"
              min={0}
              max={256}
              step={8}
              value={params.outpaint_seam_membrane_band ?? DEFAULT_PARAMS.outpaint_seam_membrane_band}
              onChange={(e) => setParams({ ...params, outpaint_seam_membrane_band: parseInt(e.target.value, 10) })}
            />
          )}
        </div>

        {/* Cross-Seam Tone Membrane ("R2"): post-decode low-frequency
            tone correction, distinct from the harmonic membrane above.
            Measures the tone step between the preserved rectangle's own
            pixels and the decoded generated pixels immediately across the
            seam and writes a decaying offset into the generated side
            only. See backend/core/inference/seam_membrane.py
            apply_cross_seam_tone + backend/api/routes.py generate_outpaint
            outpaint_seam_tone_* Form params. */}
        <div className="space-y-3">
          <div className="text-sm font-medium text-gray-300">Cross-Seam Tone Membrane</div>
          <p className="text-xs text-gray-500">
            Measures the tone step between the preserved rectangle&apos;s own pixels and the decoded generated pixels immediately across the seam, subtracts the local content gradient estimated from the preserved side, and writes a decaying offset into the generated side only, within the decay band.
            Runs after the harmonic membrane above and before the final unconditional paste; the preserved rectangle stays byte-identical.
          </p>
          <Slider
            label="Strength (0 = off)"
            min={0}
            max={2.0}
            step={0.05}
            value={params.outpaint_seam_tone_strength ?? DEFAULT_PARAMS.outpaint_seam_tone_strength}
            onChange={(e) => setParams({ ...params, outpaint_seam_tone_strength: parseFloat(e.target.value) })}
          />
          {Number(params.outpaint_seam_tone_strength ?? DEFAULT_PARAMS.outpaint_seam_tone_strength) > 0 && developerMode && (
            <Slider
              label="Decay Band (px, 0 = auto)"
              min={0}
              max={64}
              step={2}
              value={params.outpaint_seam_tone_band ?? DEFAULT_PARAMS.outpaint_seam_tone_band}
              onChange={(e) => setParams({ ...params, outpaint_seam_tone_band: parseInt(e.target.value, 10) })}
            />
          )}
        </div>

        {/* Boundary-offset propagation ("G_prop16"): post-decode, a third
            seam mechanism distinct from both membranes above. Measures the
            same offset the harmonic membrane measures (preserved pixels
            vs the decoded reconstruction of that same region, not the
            cross-seam comparison the tone membrane uses), and writes it
            directly into the generated pixels adjacent to the seam.
            Writes only generated-side pixels; the preserved region is
            unaffected. See backend/core/inference/seam_membrane.py
            apply_seam_offset_propagation + backend/api/routes.py
            generate_outpaint outpaint_seam_offset_prop Form param. */}
        <div className="space-y-3">
          <div className="text-sm font-medium text-gray-300">Boundary-Offset Propagation</div>
          <p className="text-xs text-gray-500">
            Measures the offset between the preserved rectangle&apos;s own pixels and the decoded reconstruction of that same region, and writes it directly into the generated pixels adjacent to the seam as a low-frequency term plus a short high-frequency residual term, each tapered to zero moving away from the seam.
            Writes only generated-side pixels; the preserved rectangle stays byte-identical. Runs after the cross-seam tone membrane above and before the final unconditional paste.
          </p>
          <Slider
            label="Strength (0 = off)"
            min={0}
            max={2.0}
            step={0.05}
            value={params.outpaint_seam_offset_prop ?? DEFAULT_PARAMS.outpaint_seam_offset_prop}
            onChange={(e) => setParams({ ...params, outpaint_seam_offset_prop: parseFloat(e.target.value) })}
          />
        </div>

        {/* Paste-band reconciliation feather ("Option E"): at the final
            preserved-rectangle paste, the last N rows/columns of the
            preserved rectangle at its generate-adjacent edges are blended
            from the exact input toward the decoded canvas underneath
            instead of pasted byte-exact. Independent of boundary relaxation's
            own feather paste and takes precedence over it when both are
            active. See backend/core/inference/outpaint_utils.py
            reconcile_and_paste's paste_feather_px + backend/api/routes.py
            generate_outpaint outpaint_paste_feather_px Form param. */}
        <div className="space-y-3">
          <div className="text-sm font-medium text-gray-300">Paste-Band Reconciliation Feather</div>
          <p className="text-xs text-gray-500">
            At the final preserved-rectangle paste, blends the last N rows/columns of the preserved rectangle at its generate-adjacent edges from the exact input toward the decoded canvas already underneath them, instead of pasting byte-exact.
            Independent of the boundary relaxation feather paste and takes precedence over it when both are active; only the N-row/column band loses byte-exactness.
          </p>
          <Slider
            label="Feather Width (px, 0 = off; default 24 removes the hard seam paste-line)"
            min={0}
            max={64}
            step={1}
            value={params.outpaint_paste_feather_px ?? DEFAULT_PARAMS.outpaint_paste_feather_px}
            onChange={(e) => setParams({ ...params, outpaint_paste_feather_px: parseInt(e.target.value, 10) })}
          />
        </div>

        {/* Preserved-region compositing mode: "exact" (default) is the
            current byte-exact paste, unchanged. "vae_reconstruct" outputs
            a single uniform VAE decode of the whole canvas with no paste
            at all -- the preserved region becomes a VAE reconstruction of
            the input rather than byte-identical to it, removing the hard
            raw/decoded pixel discontinuity at the boundary.
            "vae_reconstruct_hf" additionally restores the preserved
            region's own high-frequency detail on top of that uniform
            decode, tapering to zero at the boundary; implemented for
            SD1.5/SDXL, falls back to "vae_reconstruct" on other
            architectures. See backend/core/inference/outpaint_utils.py
            reconcile_and_paste's outpaint_preserve_mode + backend/api/
            routes.py generate_outpaint outpaint_preserve_mode Form param. */}
        <div className="space-y-3">
          <div className="text-sm font-medium text-gray-300">Preserved-Region Compositing Mode</div>
          <p className="text-xs text-gray-500">
            Controls how the preserved (placed input) rectangle is combined with the generated surroundings.
            &quot;Exact&quot; copies the input except for the selected paste-feather edge band. Set paste feather to 0 and BDR paste to exact/off for strict byte preservation. The other two modes replace it with a VAE
            reconstruction of the input (not byte-identical) in exchange for a boundary with no hard raw/decoded
            pixel discontinuity; &quot;VAE reconstruct + HF restore&quot; additionally restores the input&apos;s own
            high-frequency detail on top of that reconstruction (implemented for SD1.5/SDXL/MOSS).
          </p>
          <Select
            label="Preserve Mode"
            options={[
              { value: "exact", label: "Exact (paste feather controls the edge band)" },
              { value: "vae_reconstruct", label: "VAE reconstruct (uniform decode, not byte-identical)" },
              { value: "vae_reconstruct_hf", label: "VAE reconstruct + HF restore (not byte-identical, SD1.5/SDXL/MOSS)" },
            ]}
            value={params.outpaint_preserve_mode ?? DEFAULT_PARAMS.outpaint_preserve_mode}
            onChange={(e) => setParams({ ...params, outpaint_preserve_mode: e.target.value as "exact" | "vae_reconstruct" | "vae_reconstruct_hf" })}
          />
        </div>
      </div>
    ),

    continuity: () => (
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 items-start">
        {/* Seam Structure Continuity (SSC): continues thin structures that
            cross the region boundary (a held rod/staff, limb, torso, lines)
            into the generated region. See backend/api/routes.py
            generate_outpaint seam_structure_* Form params. */}
        <div className="space-y-3">
          <div className="text-sm font-medium text-gray-300">Seam Structure Continuity</div>
          <p className="text-xs text-gray-500">
            SD/SDXL and MOSS. Continues thin structures that cross the region boundary (a held rod/staff, limb, torso, lines) into the generated region.
            Clean prediction space, no extra model forwards. MOSS depth counts packed latent cells (normally 16 pixels). Experimental; 0 = off.
          </p>
          <Slider
            label="Seam Structure Strength"
            min={0}
            max={1.5}
            step={0.05}
            value={params.seam_structure_strength ?? DEFAULT_PARAMS.seam_structure_strength}
            onChange={(e) => setParams({ ...params, seam_structure_strength: parseFloat(e.target.value) })}
          />
          {developerMode && (
            <>
              <Slider
                label="Seam Structure Depth (latent cells)"
                min={1}
                max={24}
                step={1}
                value={params.seam_structure_depth ?? DEFAULT_PARAMS.seam_structure_depth}
                onChange={(e) => setParams({ ...params, seam_structure_depth: parseFloat(e.target.value) })}
              />
              <Slider
                label="Seam Structure End (schedule progress)"
                min={0.45}
                max={1.0}
                step={0.05}
                value={params.seam_structure_end ?? DEFAULT_PARAMS.seam_structure_end}
                onChange={(e) => setParams({ ...params, seam_structure_end: parseFloat(e.target.value) })}
              />
              <Slider
                label="Seam Structure Saliency"
                min={0}
                max={6}
                step={0.5}
                value={params.seam_structure_saliency ?? DEFAULT_PARAMS.seam_structure_saliency}
                onChange={(e) => setParams({ ...params, seam_structure_saliency: parseFloat(e.target.value) })}
              />
              <Slider
                label="Seam Structure Max Area"
                min={0.05}
                max={1.0}
                step={0.05}
                value={params.seam_structure_max_area ?? DEFAULT_PARAMS.seam_structure_max_area}
                onChange={(e) => setParams({ ...params, seam_structure_max_area: parseFloat(e.target.value) })}
              />
            </>
          )}
        </div>

        {/* Boundary Determinism Relaxation (BDR): soft-pins a narrow
            saliency-gated seam band (annealed soft->hard) so the known-side
            latent can bend to meet the continuation. See backend/api/routes.py
            generate_outpaint boundary_relax_* Form params. */}
        <div className="space-y-3">
          <div className="text-sm font-medium text-gray-300">Boundary Relaxation</div>
          <p className="text-xs text-gray-500">
            SD/SDXL/MOSS. Soft-pins a narrow saliency-gated seam band (annealed soft-&gt;hard) so the known-side latent can bend to meet the continuation.
            Most effective with Seam Structure Continuity &gt; 0. 0 = off. MOSS width counts packed latent cells; noise applies to outpaint clean projection.
          </p>
          <Slider
            label="Boundary Relax Strength"
            min={0.0}
            max={0.5}
            step={0.05}
            value={params.boundary_relax_strength ?? DEFAULT_PARAMS.boundary_relax_strength}
            onChange={(e) => setParams({ ...params, boundary_relax_strength: parseFloat(e.target.value) })}
          />
          {developerMode && (
            <>
              <Slider
                label="Boundary Relax Width (latent px)"
                min={1}
                max={6}
                step={1}
                value={params.boundary_relax_width ?? DEFAULT_PARAMS.boundary_relax_width}
                onChange={(e) => setParams({ ...params, boundary_relax_width: parseFloat(e.target.value) })}
              />
              <Slider
                label="Boundary Relax Noise"
                min={0}
                max={1}
                step={0.05}
                value={params.boundary_relax_noise ?? DEFAULT_PARAMS.boundary_relax_noise}
                onChange={(e) => setParams({ ...params, boundary_relax_noise: parseFloat(e.target.value) })}
              />
              <Slider
                label="Boundary Relax Full Until (schedule progress)"
                min={0}
                max={1}
                step={0.05}
                value={params.boundary_relax_full_until ?? DEFAULT_PARAMS.boundary_relax_full_until}
                onChange={(e) => setParams({ ...params, boundary_relax_full_until: parseFloat(e.target.value) })}
              />
              <Slider
                label="Boundary Relax End (schedule progress)"
                min={0}
                max={1}
                step={0.05}
                value={params.boundary_relax_end ?? DEFAULT_PARAMS.boundary_relax_end}
                onChange={(e) => setParams({ ...params, boundary_relax_end: parseFloat(e.target.value) })}
              />
              <Select
                label="Boundary Relax Paste Mode"
                options={[
                  { value: "feather", label: "Feather (thin model-rendered seam strip)" },
                  { value: "exact", label: "Exact (full byte-exact input)" },
                ]}
                value={params.boundary_relax_paste || "feather"}
                onChange={(e) => setParams({ ...params, boundary_relax_paste: e.target.value })}
              />
            </>
          )}
        </div>

        <div className="space-y-4 lg:col-span-2">
          <div className="text-sm font-medium text-gray-300">In-loop Continuity（境界連続性）</div>
          <div className="space-y-2">
            <p className="text-xs text-gray-500">
              B1: a weak low-frequency color/illumination correction applied to the generate region only, within a narrow collar near the preserved rectangle&apos;s boundary, active mid/late in the schedule. 0 = off. MOSS applies this in its active packed latent grid.
            </p>
            <Slider
              label="Boundary Color Strength (0 = off)"
              min={0}
              max={1.0}
              step={0.05}
              value={params.outpaint_boundary_color_strength ?? 0.25}
              onChange={(e) => setParams({ ...params, outpaint_boundary_color_strength: parseFloat(e.target.value) })}
            />
          </div>

          <div className="space-y-2">
            <p className="text-xs text-gray-500">
              B2: after a denoise step inside a mid-schedule band, jumps back the jump-back length in step indices by re-noising the whole latent (keep + generate together) and re-denoising, repeated the resample count times per band segment. 1 = off (B1 only). Values above 1 multiply the number of denoise passes actually run -- roughly 1.5-2x the requested step count at a resample count of 2. SD/SDXL require a compatible sampler (Euler, Euler Ancestral, DDIM, DDPM). MOSS supports all twelve samplers and resets solver history and reuse caches at each jump; progress counts actual visits.
            </p>
            <div className="flex items-center gap-2">
              <label htmlFor="outpaint_resample_count" className="text-xs text-gray-400">Resample Count (1 = off)</label>
              <NumberInput
                id="outpaint_resample_count"
                min={1}
                max={8}
                step={1}
                parse="int"
                value={params.outpaint_resample_count ?? 1}
                defaultValue={1}
                onCommit={(v) => setParams({ ...params, outpaint_resample_count: v })}
                className="w-20"
              />
            </div>
            {(params.outpaint_resample_count ?? 1) > 1 && (
              <div className="flex items-center gap-2 ml-6">
                <label htmlFor="outpaint_jump_length" className="text-xs text-gray-400">Jump-Back Length (steps)</label>
                <NumberInput
                  id="outpaint_jump_length"
                  min={1}
                  max={32}
                  step={1}
                  parse="int"
                  value={params.outpaint_jump_length ?? 4}
                  defaultValue={4}
                  onCommit={(v) => setParams({ ...params, outpaint_jump_length: v })}
                  className="w-20"
                />
              </div>
            )}
          </div>

          <div className="space-y-2">
            <p className="text-xs text-gray-500">
              B3 (SD/SDXL/MOSS): masked self-attention KV injection -- a noise-matched reference composite built from the preserved rectangle&apos;s own clean latents, restricted to known-region tokens via spatial masking, so generate-region self-attention queries can attend to the input&apos;s own clean features. 0 = off.
            </p>
            <Slider
              label="Reference Key Strength (0 = off)"
              min={0}
              max={1.0}
              step={0.05}
              value={params.outpaint_reference_strength ?? generationDefaults?.outpaint?.outpaint_reference_strength}
              disabled={isGenerating || !archSupportsFeature(archCapabilities,loadedArchType,"outpaint_reference") || !generationDefaults?.outpaint}
              onChange={(e) => setParams({ ...params, outpaint_reference_strength: parseFloat(e.target.value) })}
            />
          </div>
          <OutpaintCommitControls value={params} defaults={generationDefaults?.outpaint}
            supported={archSupportsFeature(archCapabilities,loadedArchType,"outpaint_commit_front")} disabled={isGenerating}
            onChange={patch=>setParams(previous=>({...previous,...patch}))} />
        </div>
      </div>
    ),

    acceleration: () => (
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 items-start">
        {loadedArchType === "moss_image" && <MossImageCacheControls value={params} defaults={generationDefaults?.outpaint}
          maximumJointBlock={mossSwapMaximum} supportsSpectrum={supportsSpectrum} supportsFbcache={supportsFbcache}
          onChange={patch => setParams(previous => ({ ...previous, ...patch }))} />}
        {supportsSpectrum && loadedArchType !== "moss_image" && (
        <div className="space-y-2">
        <div className="flex items-center gap-2">
          <input
            type="checkbox"
            id="spectrum_enable_outpaint"
            checked={params.spectrum_enable || false}
            onChange={(e) => setParams({ ...params, spectrum_enable: e.target.checked })}
            className="rounded"
          />
          <label htmlFor="spectrum_enable_outpaint" className="text-sm text-gray-300">
            Spectrum (Spectral Feature Forecasting)
          </label>
          <span className="text-xs text-gray-500">(skips U-Net steps via Chebyshev forecast; best at high step counts)</span>
        </div>
        {params.spectrum_enable && (
          <div className="ml-6 mt-1 flex items-center gap-2">
            <label className="text-xs text-gray-400">Mode</label>
            <select
              value={params.spectrum_feature_mode ?? "output"}
              onChange={(e) => setParams({ ...params, spectrum_feature_mode: e.target.value })}
              className="px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs"
            >
              <option value="output">output (black-box, max speed)</option>
              <option value="block">block (deep-feature, higher quality)</option>
            </select>
            {params.spectrum_feature_mode === "block" && (
              <label className="text-xs text-gray-400 flex items-center gap-1">
                Branch
                <input type="number" min={1} max={3} step={1}
                  value={params.spectrum_cache_branch ?? 1}
                  onChange={(e) => setParams({ ...params, spectrum_cache_branch: parseInt(e.target.value) || 1 })}
                  className="w-16 px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs" />
              </label>
            )}
          </div>
        )}
        {params.spectrum_enable && (
          <div className="ml-6 mt-1 grid grid-cols-2 gap-2">
            <label className="text-xs text-gray-400 flex items-center gap-1">Mix w
              <input type="number" min={0} max={1} step="any" value={params.spectrum_w ?? 0.5}
                onChange={(e) => setParams({ ...params, spectrum_w: parseFloat(e.target.value) })}
                className="w-20 px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs" />
            </label>
            <label className="text-xs text-gray-400 flex items-center gap-1">Mix w decay
              <input type="number" min={0} step="any" value={params.spectrum_w_decay ?? 0.0}
                onChange={(e) => setParams({ ...params, spectrum_w_decay: parseFloat(e.target.value) })}
                className="w-20 px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs" />
            </label>
            <label className="text-xs text-gray-400 flex items-center gap-1" title="Limits how far a forecast may advance past the last real pass, relative to the observed trajectory speed. 0 disables the cap.">Delta cap
              <input type="number" step="any" value={params.spectrum_delta_cap ?? 0.0}
                onChange={(e) => setParams({ ...params, spectrum_delta_cap: parseFloat(e.target.value) })}
                className="w-20 px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs" />
            </label>
            <label className="text-xs text-gray-400 flex items-center gap-1">Basis m
              <input type="number" min={1} max={8} step={1} value={params.spectrum_m ?? 4}
                onChange={(e) => setParams({ ...params, spectrum_m: parseInt(e.target.value) || 4 })}
                className="w-20 px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs" />
            </label>
            <label className="text-xs text-gray-400 flex items-center gap-1">Ridge λ
              <input type="number" min={0} step="any" value={params.spectrum_lam ?? 0.1}
                onChange={(e) => setParams({ ...params, spectrum_lam: parseFloat(e.target.value) })}
                className="w-20 px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs" />
            </label>
            <label className="text-xs text-gray-400 flex items-center gap-1">Warmup
              <input type="number" min={1} step={1} value={params.spectrum_warmup_steps ?? 3}
                onChange={(e) => setParams({ ...params, spectrum_warmup_steps: parseInt(e.target.value) || 3 })}
                className="w-20 px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs" />
            </label>
            <label className="text-xs text-gray-400 flex items-center gap-1">Window
              <input type="number" min={1} step={1} value={params.spectrum_window_size ?? 4}
                onChange={(e) => setParams({ ...params, spectrum_window_size: parseInt(e.target.value) || 4 })}
                className="w-20 px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs" />
            </label>
            <label className="text-xs text-gray-400 flex items-center gap-1">Flex
              <input type="number" min={0} max={1} step="any" value={params.spectrum_flex_window ?? 0.75}
                onChange={(e) => setParams({ ...params, spectrum_flex_window: parseFloat(e.target.value) })}
                className="w-20 px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs" />
            </label>
            <label className="text-xs text-gray-400 flex items-center gap-1">Tail
              <input type="number" min={0} max={0.5} step="any" value={params.spectrum_tail ?? 0.12}
                onChange={(e) => setParams({ ...params, spectrum_tail: parseFloat(e.target.value) })}
                className="w-20 px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs" />
            </label>
          </div>
        )}
        </div>
        )}

        {supportsFbcache && loadedArchType !== "moss_image" && (
        <div className="space-y-2">
        <div className="flex items-center gap-2 mt-2">
          <input
            type="checkbox"
            id="fbcache_enable_outpaint"
            checked={params.fbcache_enable || false}
            onChange={(e) => setParams({ ...params, fbcache_enable: e.target.checked })}
            className="rounded"
          />
          <label htmlFor="fbcache_enable_outpaint" className="text-sm text-gray-300">
            First Block Cache (dynamic caching)
          </label>
          <span className="text-xs text-gray-500">(mutually exclusive with Spectrum)</span>
        </div>
        {params.fbcache_enable && (
          <div className="ml-6 mt-1 grid grid-cols-2 gap-2">
            <label className="text-xs text-gray-400 flex items-center gap-1">Residual threshold (higher = more skips)
              <NumberInput min={0} step="any" parse="float" value={params.fbcache_threshold ?? 0.12}
                defaultValue={0.12}
                placeholder="0.12"
                onCommit={(v) => setParams({ ...params, fbcache_threshold: v })}
                className="w-20" />
            </label>
            <label className="text-xs text-gray-400 flex items-center gap-1">Warmup steps
              <NumberInput min={0} step={1} value={params.fbcache_warmup_steps ?? 1}
                defaultValue={1}
                placeholder="1"
                onCommit={(v) => setParams({ ...params, fbcache_warmup_steps: v })}
                className="w-20" />
            </label>
          </div>
        )}
        </div>
        )}
      </div>
    ),

    post_process: () => (
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 items-start">
        <div title="Applies the same chroma-smoothing as the post-edit Color Flatten at generation time, baked into the saved image; 0 = off.">
          <Slider
            label="Color Flatten（色ムラ除去）"
            min={0}
            max={100}
            step={1}
            value={params.color_flatten_strength ?? 0}
            onChange={(e) => setParams({ ...params, color_flatten_strength: parseInt(e.target.value) })}
          />
        </div>

        <div className="lg:col-span-2">
        <div className="flex items-center gap-2 mt-2">
          <input
            type="checkbox"
            id="flatten_in_loop_outpaint"
            checked={params.flatten_in_loop || false}
            onChange={(e) => setParams({ ...params, flatten_in_loop: e.target.checked })}
            className="rounded"
          />
          <label htmlFor="flatten_in_loop_outpaint" className="text-sm text-gray-300" title="During the final denoise steps, detects the flat background region and replaces it with its solid dominant color (both luma and chroma become uniform - stronger than Color Flatten); no-op when no confident flat region is found; Supported by SD/SDXL and MOSS.">
            In-loop background flatten（背景ベタ塗り化）
          </label>
        </div>
        {params.flatten_in_loop && (
          <div className="ml-6 mt-1 grid grid-cols-2 gap-2">
            <label className="text-xs text-gray-400 flex items-center gap-1" title="Number of final denoise steps to apply the correction on; more = flatter background but more subject-detail change and +decode/encode cost per step.">
              Flatten last N steps
              <NumberInput min={1} max={16} step={1}
                value={params.flatten_in_loop_last_steps ?? DEFAULT_PARAMS.flatten_in_loop_last_steps}
                defaultValue={3}
                placeholder="3"
                onCommit={(v) => setParams({ ...params, flatten_in_loop_last_steps: v })}
                className="w-20" />
            </label>
            <label className="text-xs text-gray-400 flex items-center gap-1" title="Minimum fraction of the image the detected flat region must cover; below it the feature is a no-op (protects textured backgrounds).">
              Min region fraction
              <NumberInput min={0.005} max={0.5} step="any" parse="float"
                value={params.flatten_in_loop_min_region ?? DEFAULT_PARAMS.flatten_in_loop_min_region}
                defaultValue={0.02}
                placeholder="0.02"
                onCommit={(v) => setParams({ ...params, flatten_in_loop_min_region: v })}
                className="w-20" />
            </label>
          </div>
        )}
        </div>

        <div className="flex items-center space-x-2 mt-2" title="Subtracts the VAE encode/decode round-trip color bias (measured per image) from the output; independent of denoising strength.">
          <input
            type="checkbox"
            id="vae_drift_correction_outpaint"
            checked={params.vae_drift_correction ?? false}
            onChange={(e) => setParams({ ...params, vae_drift_correction: e.target.checked })}
            className="w-4 h-4 text-blue-600 bg-gray-700 border-gray-600 rounded focus:ring-blue-500"
          />
          <label htmlFor="vae_drift_correction_outpaint" className="text-sm text-gray-300">
            VAE drift correction
          </label>
        </div>
      </div>
    ),
  };

  // ── What the chosen canvas does to the input clip ────────────────────────
  //
  // The backend fits the upload to width x height with
  // `center_crop_resize_frames` and the RESULT of that preprocessing -- not the
  // raw upload -- is what the exact-preservation guarantee is about. So the
  // panel states, factually:
  //   * whether the canvas is the clip's own resolution (preserved frames ARE
  //     the uploaded frames), and
  //   * when it is not, that the clip is centre-cropped and resized to it, and
  //     which edges that discards.
  // `videoCanvasAt1x` is the nearest canvas this architecture accepts to the
  // clip's own size; when that already differs from the clip, 1x is simply not
  // reachable here and the rule that prevents it is quoted.
  const videoCanvasAt1x = inputVideoSize
    ? fitVideoCanvas(archCapabilities, loadedArchType, inputVideoSize.width, inputVideoSize.height, 1)
    : null;
  const canvasWidth = params.width ?? 768;
  const canvasHeight = params.height ?? 512;
  const canvasIsSourceSize = !!inputVideoSize
    && canvasWidth === inputVideoSize.width
    && canvasHeight === inputVideoSize.height;
  const sourceAspect = inputVideoSize ? inputVideoSize.width / inputVideoSize.height : 0;
  const canvasAspect = canvasHeight > 0 ? canvasWidth / canvasHeight : 0;
  const canvasCropsSource = !!inputVideoSize && Math.abs(sourceAspect - canvasAspect) > 1e-3;
  const croppedEdges = sourceAspect > canvasAspect ? "left and right" : "top and bottom";

  // ── What the Absolute sliders are allowed to reach ───────────────────────
  //
  // The envelope is on the SHORT and LONG edges, not on width and height, so
  // each slider's ceiling depends on where the other one sits (see
  // videoCanvasAxisBounds). Passing the OTHER axis is what keeps 1344x768 and
  // 768x1344 both reachable while 1344x1344 is not.
  //
  // The bounds constrain the CONTROL, never the stored value: a width/height
  // carried over from an architecture with a wider envelope is left exactly as
  // the user set it (a canvas is a hard 400 server-side precisely because it is
  // not something to change under a caller), and `videoCanvasOverEnvelope`
  // states the mismatch instead.
  const videoWidthBounds = videoCanvasAxisBounds(archCapabilities, loadedArchType, canvasHeight);
  const videoHeightBounds = videoCanvasAxisBounds(archCapabilities, loadedArchType, canvasWidth);
  const videoCanvasOverEnvelope = videoCanvasExceedsEnvelope(
    archCapabilities, loadedArchType, canvasWidth, canvasHeight);
  const promptPanel = isAudio ? (
    <Card title="Prompt">
      <Textarea
        label="Caption"
        placeholder={isForwardExtendMusic ? "Reused from the extended song's own sidecar; not sent here" : "Describe the music (genre, mood, instruments)..."}
        rows={3}
        resizeStorageKey={GENERATION_PROMPT_HEIGHT_KEY}
        value={params.prompt}
        onChange={(e) => setParams({ ...params, prompt: e.target.value })}
        disabled={isForwardExtendMusic}
        title={isMusic3 ? "MiniMax Music 3 extend always reuses the original song's own caption; this field has no effect."
          : isAceMusic ? "ACE Music extend reuses the original song's own caption; this field has no effect." : undefined}
      />
      <Textarea
        label="Lyrics"
        placeholder={isForwardExtendMusic ? "Reused from the extended song's own sidecar; not sent here" : "Enter lyrics (optional)..."}
        rows={3}
        resizeStorageKey={GENERATION_LYRICS_HEIGHT_KEY}
        value={params.lyrics ?? ""}
        onChange={(e) => setParams({ ...params, lyrics: e.target.value })}
        disabled={isForwardExtendMusic}
        title={isMusic3 ? "MiniMax Music 3 extend always reuses the original song's own lyrics; this field has no effect."
          : isAceMusic ? "ACE Music extend reuses the original song's own lyrics; this field has no effect." : undefined}
      />
      <Textarea
        label="Negative Prompt"
        placeholder="Negative prompting is unavailable for this model"
        rows={2}
        resizeStorageKey={GENERATION_NEGATIVE_PROMPT_HEIGHT_KEY}
        value={params.negative_prompt || ""}
        onChange={(e) => setParams({ ...params, negative_prompt: e.target.value })}
        disabled
        title="Audio generation does not accept negative-prompt conditioning."
      />
      {isMusic3 ? (
        <p className="text-xs text-gray-500">
          Caption and lyrics are always the original song&apos;s own, read from its frame-code sidecar -- the
          checkpoint was trained to condition a whole song on one caption/lyrics pair, so switching them
          mid-song is not offered. Negative prompt is unavailable for audio generation; the saved value is
          preserved.
        </p>
      ) : (
        <p className="text-xs text-gray-500">Unavailable for audio generation; the saved value is preserved.</p>
      )}
    </Card>
  ) : (
    <Card title="Prompt">
      <TextareaWithTagSuggestions
        label="Positive Prompt"
        placeholder="Enter your prompt here..."
        rows={3}
        resizeStorageKey={GENERATION_PROMPT_HEIGHT_KEY}
        value={params.prompt}
        onChange={(e) => {
          setParams({ ...params, prompt: e.target.value });
          if (e.target) promptTextareaRef.current = e.target as HTMLTextAreaElement;
        }}
        suggestionMode={loadedArchType === "minimax_h3" ? "h3" : "tags"}
        enableWeightControl
      />
      {loadedArchType === "minimax_h3" && (
        <H3PromptAssist
          prompt={params.prompt}
          onApply={(prompt) => setParams((previous) => ({ ...previous, prompt }))}
          suggestedMode={isRef2Va ? "ref2va" : "t2va"}
          // Same reasoning as the Generate-time call above: Prompt Assist's
          // shots have to fit inside the span this model actually
          // GENERATES, not the requested total (see G1/G6).
          durationSeconds={(boundaryPlacementOnly && videoDurationSec != null
            ? effectiveGeneratedFrames
            : (params.total_frames ?? 121)) / (params.frame_rate ?? 24)}
          references={createH3ReferenceInventory({
            pictures: h3ReferenceImages.length,
            videos: 1 + (bridgeVideoFile ? 1 : 0),
          })}
        />
      )}
      {loadedArchType === "qwen_image_21" && inputImagePreview && (
        <Qwen21PromptUpsample
          prompt={params.prompt}
          mode="i2i"
          images={[inputImagePreview]}
          onApply={(prompt) => setParams((previous) => ({ ...previous, prompt }))}
        />
      )}
      {loadedArchType === "ming_image_01" && currentModelInfo?.model_info?.profile === "generation_edit" && inputImagePreview && (
        <MingPromptUpsample key={currentModelInfo?.model_info?.source}
          prompt={params.prompt} mode={"i2i"} images={[inputImagePreview!]}
          width={params.canvas_width} height={params.canvas_height} layers={params.ming_image_01_layers}
          onApply={prompt => setParams(previous => ({ ...previous, prompt }))} />
      )}
        {loadedArchType === "moss_image" && (
          <Card title="MOSS-Image (Reference Images, Experimental)" collapsible defaultCollapsed>
            <p className="mb-2 text-xs text-gray-400">References condition the positive branch through a saved or resident SigLIP2 asset, otherwise native Qwen. Resident selections must match saved assets. Images and prompt share the MOSS token budget. Qwen requires a local reference processor bundle; SigLIP2 requires its portable or locally cached processor. Quality is experimental.</p>
            <input type="file" accept="image/png,image/jpeg,image/webp" multiple
              onChange={event => { setNativeReferenceImages(Array.from(event.target.files ?? [])); event.target.value = ""; }} />
            {nativeReferenceImages.length > 0 && (
              <div className="mt-2 text-xs text-gray-400">
                <p>{nativeReferenceImages.map(file => file.name).join(", ")}</p>
                <Button variant="secondary" size="sm" onClick={() => setNativeReferenceImages([])}>Clear references</Button>
              </div>
            )}
          </Card>
        )}
      <FixedConditionKVControls params={params} onChange={changes => setParams(previous => ({ ...previous, ...changes }))} />
      <AnimaOptimizationControls params={params} onChange={changes => setParams(previous => ({ ...previous, ...changes }))} />
      <MossImageControls mode="outpaint" value={params.moss_image_options}
        onChange={moss_image_options => setParams(previous => ({ ...previous, moss_image_options }))} />
      <MingLayerControls mode="outpaint" value={params.ming_image_01_layers}
        onChange={ming_image_01_layers => setParams(previous => ({ ...previous, ming_image_01_layers }))} />
      {loadedArchType === "qwen_image_21" && (
        <QwenPartitionControls value={params.qwen_image_21_partition}
          width={params.canvas_width} height={params.canvas_height}
          onChange={(qwen_image_21_partition) => setParams(previous => ({ ...previous, qwen_image_21_partition }))} />
      )}
      <AnimaPartitionControls value={params.anima_partition} width={params.canvas_width} height={params.canvas_height}
        onChange={anima_partition => setParams(previous => ({ ...previous, anima_partition }))} />
      <SDPartitionControls value={params.sd_partition} width={params.canvas_width} height={params.canvas_height}
        onChange={sd_partition => setParams(previous => ({ ...previous, sd_partition }))} />
      <MingPartitionControls value={params.ming_image_01_partition} layers={params.ming_image_01_layers}
        width={params.canvas_width} height={params.canvas_height}
        onChange={ming_image_01_partition => setParams(previous => ({ ...previous, ming_image_01_partition }))} />
      <TextareaWithTagSuggestions
        label="Negative Prompt"
        placeholder={supportsNegativePrompt ? "Enter negative prompt..." : "Negative prompting is unavailable for this model"}
        rows={2}
        resizeStorageKey={GENERATION_NEGATIVE_PROMPT_HEIGHT_KEY}
        value={params.negative_prompt || ""}
        onChange={(e) => setParams({ ...params, negative_prompt: e.target.value })}
        suggestionMode={loadedArchType === "minimax_h3" ? "h3" : "tags"}
        enableWeightControl
        disabled={!supportsNegativePrompt}
        title={!supportsNegativePrompt ? "The loaded model does not accept negative-prompt conditioning." : undefined}
      />
      {!supportsNegativePrompt && (
        <p className="text-xs text-gray-500">Unavailable for the loaded model; the saved value is preserved.</p>
      )}
      <NegativeAttentionControls params={params} onChange={changes => setParams(previous => ({ ...previous, ...changes }))} />
      {!isVideo && developerMode && (
        <div className="mt-3 flex items-center space-x-2">
          <input
            type="checkbox"
            id="outpaint_preview_unpinned_x0"
            checked={params.outpaint_preview_unpinned_x0 ?? false}
            onChange={(e) => setParams({ ...params, outpaint_preview_unpinned_x0: e.target.checked })}
            disabled={isGenerating}
            className="h-4 w-4"
          />
          <label htmlFor="outpaint_preview_unpinned_x0" className="text-sm text-gray-300">
            Preview: show unpinned prediction
          </label>
        </div>
      )}
    </Card>
  );

  return (
    <ResizableColumns
      storageKey={GENERATION_WORKSPACE_SPLIT_KEY}
      label="Settings and preview width"
      defaultPrimaryPercent={46}
      minPrimaryPercent={34}
      maxPrimaryPercent={66}
      minPrimaryPx={360}
      minSecondaryPx={540}
    >
      {/* Parameters Panel */}
      <div className="generation-settings space-y-2">
        <ModelLoadSection
          onModelLoad={async () => {
            const loaded = await refreshModelInfo();
            const modelType = loaded?.type;
            if (modelType === "zimage" || modelType === "flux2") {
              setParams(prev => ({ ...prev, sampler: "euler", schedule_type: "flow" }));
            } else if (modelType === "anima") {
              setParams(prev => ({ ...prev, sampler: "euler", schedule_type: prev.schedule_type === "adaptive_dual" ? "adaptive_dual" : "uniform" }));
            }
          }}
          visionEncoderPath={params.vision_encoder_path ?? null}
          onVisionEncoderChange={(path) => setParams({ ...params, vision_encoder_path: path })}
          vaePath={params.vae_path ?? null}
          onVaePathChange={(path) => setParams({ ...params, vae_path: path })}
          textEncoderPath={params.text_encoder_path ?? null}
          onTextEncoderChange={(path) => setParams({ ...params, text_encoder_path: path })}
          pidSrOutput={params.pid_sr_output ?? "4x"}
          onPidSrOutputChange={(value) => setParams({ ...params, pid_sr_output: value })}
          pidUseGemma={params.pid_use_gemma ?? false}
          onPidUseGemmaChange={(value) => setParams({ ...params, pid_use_gemma: value })}
          pidLowVram={params.pid_low_vram ?? false}
          onPidLowVramChange={(value) => setParams({ ...params, pid_low_vram: value })}
          pidTileNative={params.pid_tile_native ?? 512}
          onPidTileNativeChange={(value) => setParams({ ...params, pid_tile_native: value })}
          pidTileOverlapRatio={params.pid_tile_overlap_ratio ?? 0.25}
          onPidTileOverlapRatioChange={(value) => setParams({ ...params, pid_tile_overlap_ratio: value })}
          pidFastLargeDecode={params.pid_fast_large_decode ?? false}
          onPidFastLargeDecodeChange={(value) => setParams({ ...params, pid_fast_large_decode: value })}
          storageKeyPrefix="outpaint"
        />

        {isIrisGeneration && <Card title="Iris-3B Reference Images" collapsible defaultCollapsed={false}>
          <OrderedSampleReferences paths={irisReferences.paths} disabled={isGenerating}
            label="Reference images"
            description="Images guide the prompt in the order shown. Large images may exceed the model's reference token budget."
            onBusyChange={irisReferences.uploadBusy} onChange={irisReferences.change} />
          {irisReferences.busy && <p className="text-xs text-gray-400">Preparing reference images…</p>}
          {irisReferences.error && <div className="space-y-1">
            <p className="text-xs text-red-400">{irisReferences.error}</p>
            <button type="button" disabled={isGenerating || irisReferences.busy}
              onClick={() => irisReferences.change([])} className="text-xs text-blue-400">Clear saved reference images</button>
          </div>}
        </Card>}

        <GenerationLeadGrid
          prompt={promptPanel}
          conditioning={(
            <>
        {!isVideo && !isAudio && (
        <Card
          title="Input Image"
          collapsible={true}
          defaultCollapsed={false}
          storageKey="outpaint_input_collapsed"
          collapsedPreview={
            inputImagePreview ? (
              <span className="text-green-400 text-sm">✓ Image loaded</span>
            ) : (
              <span className="text-gray-500 text-sm">No image</span>
            )
          }
        >
          <div className="space-y-2">
            <div className="flex gap-2">
              <input
                type="file"
                accept="image/png,image/jpeg,image/jpg,image/webp"
                onChange={handleImageUpload}
                className="block w-full text-sm text-gray-400
                  file:mr-4 file:py-2 file:px-4
                  file:rounded-lg file:border-0
                  file:text-sm file:font-medium
                  file:bg-blue-600 file:text-white
                  hover:file:bg-blue-700
                  file:cursor-pointer cursor-pointer"
              />
              {inputImagePreview && (
                <Button onClick={handleClearInputImage} variant="secondary" size="sm" title="Clear input image">
                  Clear
                </Button>
              )}
            </div>
            <div
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
              className={`h-[clamp(10rem,22vh,13rem)] bg-gray-800 rounded-lg overflow-hidden border-2 border-dashed transition-colors relative ${
                isDragging ? 'border-blue-500 bg-gray-700' : 'border-gray-600'
              }`}
            >
              {inputImagePreview ? (
                <img src={inputImagePreview} alt="Input" className="w-full h-full object-contain" />
              ) : (
                <div className="w-full h-full flex items-center justify-center">
                  <p className="text-gray-500 text-center px-4">
                    {isDragging ? 'Drop image here' : 'Drag and drop an image here or use the file picker above'}
                  </p>
                </div>
              )}
            </div>
          </div>
        </Card>
        )}

        {isVideo && (
        <Card
          title="Input Video"
          collapsible={true}
          defaultCollapsed={false}
          storageKey="outpaint_video_input_collapsed"
          expandSignal={inputVideoExpand}
          collapsedPreview={
            videoPreviewUrl ? (
              <span className="text-green-400 text-sm">✓ Clip loaded</span>
            ) : (
              <span className="text-gray-500 text-sm">No clip</span>
            )
          }
        >
          <div className="space-y-2">
            <div className="flex gap-2">
              <input
                type="file"
                accept="video/mp4,video/webm"
                onChange={handleVideoUpload}
                className="block w-full text-sm text-gray-400
                  file:mr-4 file:py-2 file:px-4
                  file:rounded-lg file:border-0
                  file:text-sm file:font-medium
                  file:bg-blue-600 file:text-white
                  hover:file:bg-blue-700
                  file:cursor-pointer cursor-pointer"
              />
              {videoPreviewUrl && (
                <Button onClick={handleClearVideo} variant="secondary" size="sm" title="Clear input video">
                  Clear
                </Button>
              )}
            </div>
            <div className="h-[clamp(10rem,22vh,13rem)] bg-gray-800 rounded-lg overflow-hidden border-2 border-dashed border-gray-600">
              {videoPreviewUrl ? (
                <video
                  ref={inputVideoRef}
                  src={videoPreviewUrl}
                  onLoadedMetadata={handleVideoLoadedMetadata}
                  className="w-full h-full object-contain"
                  controls
                  muted
                  playsInline
                />
              ) : (
                <div className="w-full h-full flex items-center justify-center">
                  <p className="text-gray-500 text-center px-4">Use the file picker above to select an mp4/webm clip</p>
                </div>
              )}
            </div>
            {videoDurationSec != null && (
              <div className="space-y-2">
                <div>
                  <label className="block text-xs text-gray-400 mb-1">Clip frames</label>
                  <NumberInput
                    label="Clip frames"
                    value={videoRawFrames}
                    onCommit={(v) => setClipFramesOverride(Math.max(1, v))}
                    min={1}
                    step={1}
                    parse="int"
                    className="w-32"
                  />
                </div>
                <p className="text-xs text-gray-500">
                  {videoDurationSec.toFixed(2)}s · about {estimatedVideoRawFrames} frames at {params.frame_rate ?? 24.0} fps.
                  The browser reports duration rather than an exact frame count, and this endpoint keeps
                  every decoded frame at the clip&apos;s own rate (no resample); correct Clip frames when it
                  differs from the clip&apos;s real frame count.
                  Non-÷32 resolutions are center-cropped/resized once to width×height; the resized frames become the exact-preserved content.
                </p>
                {activeSentVideoSource?.uploadUrl && (
                  <p className="text-xs text-gray-400">
                    Plays the browser-playable copy; generation uploads the original file {activeSentVideoSource.uploadUrl.split("/").pop()}.
                  </p>
                )}
                {sentVideoRateNote && <p className="text-xs text-amber-400">{sentVideoRateNote}</p>}
              </div>
            )}
          </div>
        </Card>
        )}

        {isAudio && (
        <Card
          title="Input Audio"
          collapsible={true}
          defaultCollapsed={false}
          storageKey="outpaint_audio_input_collapsed"
          expandSignal={inputAudioExpand}
          collapsedPreview={
            audioPreviewUrl ? (
              <span className="text-green-400 text-sm">✓ Audio loaded</span>
            ) : (
              <span className="text-gray-500 text-sm">No audio</span>
            )
          }
        >
          <div className="space-y-4">
            <div className="flex gap-2">
              <input
                type="file"
                accept="audio/*"
                onChange={handleAudioUpload}
                className="block w-full text-sm text-gray-400
                  file:mr-4 file:py-2 file:px-4
                  file:rounded-lg file:border-0
                  file:text-sm file:font-medium
                  file:bg-blue-600 file:text-white
                  hover:file:bg-blue-700
                  file:cursor-pointer cursor-pointer"
              />
              {audioPreviewUrl && (
                <Button onClick={handleClearAudio} variant="secondary" size="sm" title="Clear input audio">
                  Clear
                </Button>
              )}
            </div>
            {audioPreviewUrl ? (
              <AudioWaveformEditor
                src={audioPreviewUrl}
                onDurationChange={handleAudioDuration}
                {...inputAudioEditorBinding}
              />
            ) : (
              <div className="bg-gray-800 rounded-lg border-2 border-dashed border-gray-600 py-6">
                <p className="text-gray-500 text-center text-sm px-4">
                  {isForwardExtendMusic
                    ? `Use "Send to Outpaint" on ${isMusic3 ? "a MiniMax Music 3" : "an ACE Music"} song from the gallery, or the file picker above to select an unmodified copy of one`
                    : "Use the file picker above to select an audio clip to extend"}
                </p>
              </div>
            )}
            {audioDurationSec != null && !isForwardExtendMusic && (
              <p className="text-xs text-gray-500">
                Clip length: {audioDurationSec.toFixed(2)}s. Uploads not already 48kHz/16-bit stereo are
                resampled/requantized once during normalization; the placed span is otherwise sample-exact.
              </p>
            )}
            {isMusic3 && (
              <p className="text-xs text-gray-500">
                Only a song this server already generated (MiniMax Music 3 txt2aud, or a previous extend) can
                be extended: the server matches the file by content against the gallery to find the frame-code
                sidecar saved next to it, so an edited/re-encoded copy or an unrelated upload is refused. A song
                generated before this feature existed has no sidecar and cannot be extended either. The
                original audio is preserved exactly; only newly generated material is appended after it.
              </p>
            )}
            {isAceMusic && (
              <p className="text-xs text-gray-500">
                Only a song this server generated with ACE Music (txt2aud, a previous extend, or an edit) can be
                extended: the server matches the file by content against the gallery to find the token/latent
                sidecar saved next to it, so an edited/re-encoded copy or an unrelated upload is refused.
              </p>
            )}
          </div>
        </Card>
        )}
            </>
          )}
        />

        {/* Outpaint Options: a single-open tabbed accordion (chrome shared
            via frontend/src/components/common/TabbedOptions.tsx). Every
            control below is unchanged from its original location (same
            param binding / handler / conditional reveal) -- only the
            container changed. See OUTPAINT_OPTIONS_TAB_KEYS /
            isOutpaintOptionsTabActive / outpaintOptionsTabRender above. */}
        {!isVideo && !isAudio && (
          <TabbedOptions<OutpaintPanelParams>
            cardTitle="Outpaint Options"
            params={params}
            setParams={setParams}
            defaultParams={DEFAULT_PARAMS}
            tabs={OUTPAINT_OPTIONS_TABS.map((tab) => ({
              id: tab.id,
              label: tab.label,
              keys: OUTPAINT_OPTIONS_TAB_KEYS[tab.id],
              isActive: (p: OutpaintPanelParams) => isOutpaintOptionsTabActive(tab.id, p),
              render: outpaintOptionsTabRender[tab.id],
            }))}
          />
        )}

        {!isVideo && !isAudio && (
        <Card title="Placement">
          <OutpaintPlacementCanvas
            inputImagePreview={inputImagePreview}
            inputImageSize={inputImageSize}
            params={placementParams}
            onChange={handlePlacementChange}
            maintainAspect={maintainAspect}
            onMaintainAspectChange={setMaintainAspect}
          />
        </Card>
        )}

        {isVideo && (
        <Card title="Temporal Placement">
          {boundaryPlacementOnly && (
            <div className="mb-4 space-y-3">
              <Select
                label="Placement"
                value={videoPlacement}
                onChange={(e) => setVideoPlacement(e.target.value as "extend_forward" | "extend_backward" | "bridge")}
                options={[
                  ...(outpaintPlacements.includes("extend_forward")
                    ? [{ value: "extend_forward", label: "Extend forward (generate after the clip)" }] : []),
                  ...(outpaintPlacements.includes("extend_backward")
                    ? [{ value: "extend_backward", label: "Extend backward (generate before the clip)" }] : []),
                  ...(outpaintPlacements.includes("bridge")
                    ? [{ value: "bridge", label: "Bridge (generate between two clips)" }] : []),
                ]}
              />
              <p className="text-xs text-gray-500">
                This model conditions on the first and/or last frame of the span it generates, so the
                input clip must sit at the start or the end of the timeline, or at both ends of a
                bridge. Interior source motion is not provided to the model. The generated span, not
                the requested total, is what has to be a length the model can produce; the effective
                output length is shown below before Generate and reported again with the result.
              </p>
              {videoConstraints && (params.total_frames ?? 0) > 0 && (
                <p className="text-xs text-gray-500">
                  Requested total: {params.total_frames} frames. Preserved
                  {videoPlacement === "bridge" ? ` (${videoPlacedFrames} head + ${bridgeFrames} bridge)` : ""}:{" "}
                  {preservedFrames} frames. Generated span: {effectiveGeneratedFrames} frames (this model
                  generates {videoConstraints.min_frames}
                  {videoConstraints.max_frames != null ? `-${videoConstraints.max_frames}` : "+"} frames per
                  request). Effective output length: {effectiveTotalFrames} frames (
                  {(effectiveTotalFrames / (params.frame_rate ?? 24.0)).toFixed(2)}s).
                  {effectiveTotalFrames !== (params.total_frames ?? 0) && (
                    <span className="text-yellow-400">
                      {" "}This does not match the requested {params.total_frames} frames; the effective
                      output will be {effectiveTotalFrames} frames.
                    </span>
                  )}
                </p>
              )}
              {videoPlacement === "bridge" && (
                <div className="space-y-2">
                  <label className="block text-xs text-gray-400">Second clip (preserved at the end)</label>
                  {bridgeVideoPreviewUrl ? (
                    <div className="space-y-2">
                      <video
                        src={bridgeVideoPreviewUrl}
                        className="w-full max-h-40 rounded border border-gray-700"
                        controls
                        onLoadedMetadata={(e) => {
                          const d = e.currentTarget.duration;
                          if (Number.isFinite(d) && d > 0) setBridgeVideoDurationSec(d);
                        }}
                      />
                      <button
                        type="button"
                        onClick={handleClearBridgeVideo}
                        className="text-xs text-gray-400 hover:text-gray-200 underline"
                      >
                        Remove second clip
                      </button>
                    </div>
                  ) : (
                    <input type="file" accept="video/*" onChange={handleBridgeVideoUpload}
                           className="block w-full text-xs text-gray-300" />
                  )}
                  {bridgeVideoDurationSec != null && (
                    <p className="text-xs text-gray-500">
                      {bridgeVideoDurationSec.toFixed(2)}s (~{Math.round(bridgeVideoDurationSec * (params.frame_rate ?? 24.0))} frames) preserved at the end.
                    </p>
                  )}
                </div>
              )}
            </div>
          )}
          <OutpaintTimeline
            totalUnits={params.total_frames ?? 121}
            onTotalUnitsChange={(v) => setParams(prev => ({ ...prev, total_frames: v }))}
            totalUnitsSnapFn={snapTotalFrames}
            totalUnitsMin={boundaryPlacementOnly ? (boundaryTotalFramesFloor ?? 9) : 9}
            totalUnitsMax={boundaryPlacementOnly ? boundaryTotalFramesCeiling : undefined}
            totalUnitsStep={boundaryPlacementOnly ? 1 : 8}
            rawSegmentLength={videoRawFrames}
            trimStart={params.input_trim_start_frames ?? 0}
            onTrimStartChange={(v) => setParams(prev => ({ ...prev, input_trim_start_frames: v }))}
            trimEnd={params.input_trim_end_frames ?? 0}
            onTrimEndChange={(v) => setParams(prev => ({ ...prev, input_trim_end_frames: v }))}
            offset={params.input_offset_frames ?? 0}
            onOffsetChange={(v) => setParams(prev => ({ ...prev, input_offset_frames: v }))}
            offsetSnapFn={boundaryPlacementOnly ? snapBoundaryOffset : snapLtxOffset}
            gridSize={boundaryPlacementOnly ? 1 : 8}
            minSegmentLength={1}
            unitRate={params.frame_rate ?? 24.0}
            unitLabel="frames"
            disabled={!videoPreviewUrl}
            videoSrc={videoPreviewUrl}
            player={inputVideoPlayer}
          />
          <p className="text-xs text-gray-500 mt-2">
            {boundaryPlacementOnly
              ? "Dragging the clip snaps it to the start or the end of the timeline -- the only two offsets this model can anchor. A mid-timeline offset is refused by the backend rather than approximated."
              : "Offset is snapped to the nearest valid LTX-2.3 latent frame index (0, 1, 9, 17, ...); the backend re-snaps and warns if it differs."}
          </p>
          {boundaryPlacementOnly && boundaryTotalFramesFloor != null && (
            <p className="text-xs text-gray-500 mt-1">
              Total frames cannot go below {boundaryTotalFramesFloor}: the preserved clip{videoPlacement === "bridge" ? "s are" : " is"} placed, not
              resampled, so this is the {preservedFrames}-frame preserved length
              {videoPlacement === "bridge" ? ` (${videoPlacedFrames} head + ${bridgeFrames} bridge)` : ""} plus this
              model&apos;s {videoConstraints?.min_frames}-frame shortest generated span, minus the{" "}
              {sharedAnchorFrames} frame{sharedAnchorFrames > 1 ? "s" : ""} shared between them as anchor
              {sharedAnchorFrames > 1 ? "s" : ""}.
            </p>
          )}
          {boundaryPlacementOnly && boundaryTotalFramesCeiling != null && (
            <p className="text-xs text-gray-500 mt-1">
              Total frames cannot go above {boundaryTotalFramesCeiling}: past that point the generated
              span is already at this model&apos;s {videoConstraints?.max_frames}-frame longest generated
              span, so a larger requested total does not reach a longer effective output.
            </p>
          )}
        </Card>
        )}

        {/* MiniMax-H3 ref2va, extend_forward only -- the ONLY row the backend's
            partition/placement gate allows references on (extend_backward and
            bridge are refused outright there). The preserved clip is ALWAYS
            the video reference; this adds optional images on top. Does NOT
            hold identity across the join -- that is what A-V8 measures, and
            no claim of it is made here. */}
        {isVideo && isRef2Va && videoPlacement === "extend_forward" && (
          <MiniMaxH3ReferenceSelector
            value={h3ReferenceValue}
            onChange={(next) => setH3ReferenceImages(next.images)}
            referenceImageSize={h3ReferenceImageSize}
            onReferenceImageSizeChange={setH3ReferenceImageSize}
            disabled={isGenerating}
            storageKey="outpaint_h3_reference_images"
            imagesOnly
          />
        )}
        {isVideo && isRef2Va && videoPlacement !== "extend_forward" && (
          <p className="text-xs text-gray-500 -mt-2">
            Reference images are offered only for the extend-forward
            placement on this checkpoint (extend-backward and bridge are
            refused on ref2va -- unmeasured, not a UI limitation).
          </p>
        )}

        {/* No ref2va transformer loaded: explain the absent References card
            rather than leaving it silently missing (mirror of the backend's
            own reference_images gate in generation_utils.py). A hybrid
            checkpoint is excluded: references are not what stops it -- that
            gate refuses every outpaint row for it, with or without them, and
            this panel already refuses to enqueue one. */}
        {isVideo && loadedArchType === "minimax_h3" && !isRef2Va
          && (currentModelInfo?.model_info?.variant as string | undefined) !== "hybrid" && (
          <p className="text-xs text-gray-500 -mt-2">
            Reference images need the MiniMax-H3 ref2va transformer -- fl2va
            was never trained to read reference rows.
            {!(currentModelInfo?.model_info?.variant as string | undefined) && (
              " The variant is read off the DiT filename, so a renamed "
              + "checkpoint reads as unidentified and is treated the same as "
              + "fl2va here."
            )}
          </p>
        )}

        {isAudio && !isForwardExtendMusic && (
        <Card title="Temporal Placement">
          <OutpaintTimeline
            totalUnits={params.total_duration ?? 60.0}
            onTotalUnitsChange={(v) => setParams(prev => ({ ...prev, total_duration: v }))}
            totalUnitsSnapFn={clampAudioTotalDuration}
            totalUnitsMin={0.1}
            totalUnitsStep="any"
            rawSegmentLength={audioDurationSec ?? 0}
            trimStart={params.input_trim_start_sec ?? 0}
            onTrimStartChange={(v) => setParams(prev => ({ ...prev, input_trim_start_sec: v }))}
            trimEnd={params.input_trim_end_sec ?? 0}
            onTrimEndChange={(v) => setParams(prev => ({ ...prev, input_trim_end_sec: v }))}
            offset={params.input_offset_sec ?? 0}
            onOffsetChange={(v) => setParams(prev => ({ ...prev, input_offset_sec: v }))}
            gridSize={audioTrimGridSec}
            minSegmentLength={audioTrimGridSec}
            unitRate={1}
            unitLabel="s"
            unitParse="float"
            disabled={!audioPreviewUrl}
          />
          <p className="text-xs text-gray-500 mt-2">
            Offset/trim are snapped to the ACE-Step VAE&apos;s latent frame rate (1/25s); the backend re-snaps and clamps regardless.
          </p>
        </Card>
        )}

        {isAudio && isForwardExtendMusic && (
        <Card title="Extend">
          <div className="space-y-3">
            {musicOutpaintPlacements.length > 0 && (
              <Select
                label="Placement"
                value={isAceMusic ? params.ace_music_placement ?? "extend_forward" : "extend_forward"}
                onChange={(e) => setParams({ ...params,
                  ace_music_placement: e.target.value as "extend_forward" | "extend_backward" })}
                disabled={!isAceMusic}
                options={musicOutpaintPlacements.map((p) => ({
                  value: p,
                  label: p === "extend_forward" ? "Extend forward (append after the song's current end)"
                    : p === "extend_backward" ? "Extend backward (intro)" : p,
                }))}
              />
            )}
            <div>
              <label className="block text-sm font-medium text-gray-300 mb-1">
                {!isAceMusic ? "Extend duration upper bound (seconds)"
                  : aceMusicPrependSelected ? "Intro length (seconds, at least 2)"
                    : "Extend duration (seconds added to the song length in the plan)"}
              </label>
              <NumberInput
                label="Extend duration upper bound (seconds)"
                value={params.extend_duration_sec ?? DEFAULT_PARAMS.extend_duration_sec!}
                onCommit={(v) => setParams({ ...params, extend_duration_sec: v })}
                min={1}
                max={isAceMusic ? 600 : 360}
                step="any"
                parse="float"
                className="w-full"
              />
            </div>
            {isAceMusic && aceMusicPrependSelected ? (
              <>
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                  {([
                    ["ace_music_prepend_candidates", "Intro candidates", 1, 8, "int"],
                    ["ace_music_prepend_score_sec", "Opening scored (seconds)", 0.5, 20, "float"],
                    ["ace_music_prepend_transition_sec", "Re-rendered start (seconds)", 0.5, 10, "float"],
                  ] as const).map(([key, label, min, max, parse]) => (
                    <label key={key} className="block text-xs font-medium text-gray-400">
                      {label}
                      <NumberInput label={label} value={(params[key] ?? DEFAULT_PARAMS[key]) as number}
                        onCommit={(v) => setParams({ ...params, [key]: v })} min={min} max={max} parse={parse}
                        step={parse === "int" ? 1 : "any"} className="mt-1 w-full" />
                    </label>
                  ))}
                </div>
                <label className="flex items-center gap-2 text-sm text-gray-300">
                  <input type="checkbox"
                    checked={params.ace_music_prepend_intro_tag ?? DEFAULT_PARAMS.ace_music_prepend_intro_tag ?? true}
                    onChange={(e) => setParams({ ...params, ace_music_prepend_intro_tag: e.target.checked })} />
                  Put an [Intro] section before the lyrics (songs with sung words whose lyrics do not start with one;
                  also used by later edits)
                </label>
                <p className="text-xs text-gray-500">
                  The language model is causal, so the intro is searched for: it writes this many intros after the
                  song&apos;s plan (with its duration grown by the intro length), each with its own seed, and scores
                  every intro length within half a bar of the requested one (from the plan&apos;s tempo and time
                  signature, 1 s without them; 0.5-3 s; never below 2 s) by the mean log-probability it gives the
                  original opening (the scored seconds of its music tokens). The intro and length with the highest
                  mean log-probability are kept, so the intro can be up to half a bar shorter or longer than
                  requested. The intro replaces the original&apos;s lead-in (the frames before the song first comes
                  within 12 dB of its median level, at most 0.96 s). The DiT renders the intro and re-renders the re-rendered-start seconds after the lead-in to
                  join them; the original from there on is kept sample for sample, after a 10 ms crossfade that ends
                  at that point. Every candidate costs one sampling pass and one scoring pass per intro length. A song
                  is limited to 600 s in total. Without the [Intro] section, an intro of a song with lyrics can sing
                  the opening lines that the original then repeats.
                </p>
              </>
            ) : isAceMusic ? (
              <>
                <Select
                  label="Extend from"
                  value={params.ace_music_extend_from ?? "auto"}
                  onChange={(e) => setParams({ ...params, ace_music_extend_from: e.target.value as "auto" | "end" | "point" })}
                  options={[
                    { value: "auto", label: "Automatic" },
                    { value: "end", label: "Song end" },
                    { value: "point", label: "Point in seconds" },
                  ]}
                />
                {(params.ace_music_extend_from ?? "auto") === "point" && (
                  <div>
                    <label className="block text-sm font-medium text-gray-300 mb-1">Extend point (seconds)</label>
                    <NumberInput
                      label="Extend point (seconds)"
                      value={params.ace_music_extend_point_sec ?? 0}
                      onCommit={(v) => setParams({ ...params, ace_music_extend_point_sec: v })}
                      min={0.08}
                      max={audioDurationSec ?? 600}
                      step="any"
                      parse="float"
                      className="w-full"
                    />
                  </div>
                )}
                <div>
                  <Textarea label="Score from the join point (ABC, optional)" rows={4}
                    value={params.ace_music_edit_score ?? ""}
                    onChange={(e) => setParams({ ...params, ace_music_edit_score: e.target.value })}
                    placeholder={"X:1\nM:4/4\nL:1/8\nK:C\nCDEF GABc|"} />
                  <p className="mt-1 text-xs text-gray-500">
                    Empty keeps the song&apos;s score. Bars before the join should be the song&apos;s own bars.
                  </p>
                  <AceMusicEditLyricsInput value={params.ace_music_edit_lyrics}
                    onChange={(v) => setParams({ ...params, ace_music_edit_lyrics: v })} />
                </div>
                <div>
                  <Slider
                    label="Reference strength (pull toward the song's own notes, 0 = none)"
                    min={0}
                    max={20}
                    step={0.5}
                    value={params.ace_music_reference_strength ?? DEFAULT_PARAMS.ace_music_reference_strength ?? 0}
                    onChange={(e) => setParams({ ...params, ace_music_reference_strength: parseFloat(e.target.value) })}
                  />
                  <AceMusicReferenceStartInput value={params.ace_music_reference_start_sec}
                  seconds={params.ace_music_reference_seconds}
                  onSecondsChange={(v) => setParams({ ...params, ace_music_reference_seconds: v })}
                    strength={params.ace_music_reference_strength}
                    emptyMeaning="The song's frames after the join (none at its end)"
                    onChange={(v) => setParams({ ...params, ace_music_reference_start_sec: v })} />
                </div>
                <AceMusicGuideControls params={params} defaults={DEFAULT_PARAMS} onChange={setParams}
                  emptyStartMeaning="Frames after the join"
                  note="From the song's end an empty start has no frames to guide toward." />
                <AceMusicReferencePhrase mode="insert" targetAudio={audioFile}
                  defaultAtSec={(params.ace_music_extend_from ?? "auto") === "point"
                    ? params.ace_music_extend_point_sec ?? null : audioDurationSec}
                  onBuilt={(r) => setParams((prev) => ({ ...prev, ace_music_edit_score: r.score,
                    ace_music_extend_from: "point", ace_music_extend_point_sec: r.edit_start_sec }))} />
                <AceMusicEndingControls params={params} defaults={DEFAULT_PARAMS} onChange={setParams}
                  allowanceLabel="End allowance (seconds past the new plan duration, 0 = release budget)" />
                <p className="text-xs text-gray-500">
                  Extend forward continues the song with the causal language model. Audio before the extend point is
                  kept and the audio after it is regenerated. Automatic: when the language model ended the song with
                  its stop token, the point is where the ending starts (after the last 40 ms frame whose next 3 s are
                  within 12 dB of the song&apos;s median level, at most 20 s before the end); otherwise the song end.
                  A point inside the song is floored to an even 40 ms frame. The last 0.1 s before the point is
                  crossfaded into the new audio. When the language model ended the song, a point (or Song end) after
                  the start of that ending moves back to it, with a warning (in testing, continuations past a finished
                  song&apos;s ending were noise). Song end on a song cut at its budget keeps the whole song. If the song&apos;s own
                  ending was faded at its token budget, the kept part of that fade is replaced by the unfaded audio.
                  The plan duration becomes the song length plus the extend duration; the language model cannot stop
                  before half of the new tokens that plan places after the point, and may write up to the end
                  allowance past it. A song is limited to 600 s in total.
                </p>
              </>
            ) : (
              <p className="text-xs text-gray-500">
                Only forward extension is possible: MiniMax Music 3&apos;s autoregressive stage is a causal language
                model, so it can only continue a song forward from its own end -- backward extension and
                regenerating a span in the middle are not possible. The extend duration above is an upper
                bound, not a target; the model may stop generating before it is reached. The original audio is
                preserved exactly, sample for sample; only the newly generated tail is appended after it.
              </p>
            )}
          </div>
        </Card>
        )}

        {!isVideo && !isAudio && (
        <Card title="Parameters">
          <div className="space-y-4">
            <Slider
              label="Denoising Strength"
              min={0}
              max={1}
              step={0.05}
              value={params.denoising_strength ?? 1.0}
              onChange={(e) => setParams({ ...params, denoising_strength: parseFloat(e.target.value) })}
            />
            <div className="flex items-center space-x-2">
              <input
                type="checkbox"
                id="outpaint_fix_steps"
                checked={params.img2img_fix_steps ?? true}
                onChange={(e) => setParams({ ...params, img2img_fix_steps: e.target.checked })}
                className="w-4 h-4 text-blue-600 bg-gray-700 border-gray-600 rounded focus:ring-blue-500"
              />
              <label htmlFor="outpaint_fix_steps" className="text-sm text-gray-300">
                Do full steps (ensures complete denoising regardless of strength)
              </label>
            </div>

            <Select
              label="Masked Content Fill (generated region)"
              options={[
                { value: "original", label: "Original" },
                { value: "blur", label: "Blur" },
                { value: "noise", label: "Latent Noise" },
                { value: "erase", label: "Latent Nothing" },
              ]}
              value={params.inpaint_fill_mode || "original"}
              onChange={(e) => setParams({ ...params, inpaint_fill_mode: e.target.value })}
            />
            {params.inpaint_fill_mode && params.inpaint_fill_mode !== "original" && (
              <>
                <Slider
                  label="Fill Strength"
                  min={0}
                  max={1}
                  step={0.05}
                  value={params.inpaint_fill_strength ?? 1.0}
                  onChange={(e) => setParams({ ...params, inpaint_fill_strength: parseFloat(e.target.value) })}
                />
                {params.inpaint_fill_mode === "blur" && (
                  <Slider
                    label="Blur Strength"
                    min={0.1}
                    max={5.0}
                    step={0.1}
                    value={params.inpaint_blur_strength ?? 1.0}
                    onChange={(e) => setParams({ ...params, inpaint_blur_strength: parseFloat(e.target.value) })}
                  />
                )}
              </>
            )}

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <Slider
                label="Steps"
                min={1}
                max={resolveBound("steps_max", generationDefaults?.param_bounds, sliderBounds, params.steps)}
                step={1}
                value={params.steps ?? 20}
                onChange={(e) => setParams({ ...params, steps: parseInt(e.target.value) })}
              />
              <Slider
                label="CFG Scale"
                min={0}
                max={resolveBound("cfg_scale_max", generationDefaults?.param_bounds, sliderBounds, params.cfg_scale)}
                step={0.5}
                value={params.cfg_scale ?? 7.0}
                onChange={(e) => setParams({ ...params, cfg_scale: parseFloat(e.target.value) })}
              />
              {typeof generationDefaults?.outpaint?.timestep_shift === "number" && archSupportsFeature(archCapabilities, loadedArchType, "timestep_shift") && (
                <Slider label="Timestep Shift" min={0.1} max={10} step={0.1}
                  value={params.timestep_shift ?? generationDefaults.outpaint.timestep_shift}
                  onChange={(e) => setParams({ ...params, timestep_shift: parseFloat(e.target.value) })} />
              )}
              {generationDefaults?.outpaint && archSupportsFeature(archCapabilities, loadedArchType, "cfg_norm") && (
                <Select label="CFG Norm" options={[{value: "none", label: "None"}, {value: "global", label: "Global"}, {value: "channel", label: "Channel"}]}
                  value={params.cfg_norm ?? generationDefaults.outpaint.cfg_norm}
                  onChange={(e) => setParams({ ...params, cfg_norm: e.target.value as ApiOutpaintParams["cfg_norm"] })} />
              )}
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <Select
                label="Sampler"
                options={samplers.map(s => ({ value: s.id, label: s.name }))}
                value={params.sampler || "euler"}
                onChange={(e) => setParams({ ...params, sampler: e.target.value })}
              />
              <Select
                label="Schedule Type"
                options={scheduleOptionsForArch(loadedArchType, scheduleTypes)}
                value={normalizeScheduleValueForArch(loadedArchType, params.schedule_type)}
                onChange={(e) => setParams({ ...params, schedule_type: e.target.value })}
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
                    value={params.seed ?? -1}
                    onChange={(e) => setParams({ ...params, seed: parseInt(e.target.value) })}
                    className="flex-1"
                  />
                  <Button
                    onClick={() => setParams({ ...params, seed: Math.floor(Math.random() * 2147483647) })}
                    variant="secondary"
                    size="sm"
                    title="Random seed"
                  >
                    🎲
                  </Button>
                  <Button
                    onClick={() => setParams({ ...params, seed: -1 })}
                    variant="secondary"
                    size="sm"
                    title="Reset to random (-1)"
                  >
                    -1
                  </Button>
                  <Button
                    onClick={() => generatedImageSeed !== null && setParams({ ...params, seed: generatedImageSeed })}
                    variant="secondary"
                    size="sm"
                    title="Use seed from preview image"
                    disabled={generatedImageSeed === null}
                  >
                    ♻️
                  </Button>
                </div>
              </div>
              <div>
                <label className="block text-sm font-medium text-gray-300 mb-1">
                  Ancestral Seed
                  <span className="text-xs text-gray-500 ml-2">(for Euler a, DPM2 a, etc.)</span>
                </label>
                <div className="flex gap-2">
                  <Input
                    type="number"
                    value={params.ancestral_seed ?? -1}
                    onChange={(e) => setParams({ ...params, ancestral_seed: parseInt(e.target.value) })}
                    className="flex-1"
                    placeholder="-1 (use main seed)"
                  />
                  <Button
                    onClick={() => setParams({ ...params, ancestral_seed: Math.floor(Math.random() * 2147483647) })}
                    variant="secondary"
                    size="sm"
                    title="Random ancestral seed"
                  >
                    🎲
                  </Button>
                  <Button
                    onClick={() => setParams({ ...params, ancestral_seed: -1 })}
                    variant="secondary"
                    size="sm"
                    title="Use main seed (-1)"
                  >
                    -1
                  </Button>
                  <Button
                    onClick={() => generatedImageAncestralSeed !== null && generatedImageAncestralSeed !== -1 && setParams({ ...params, ancestral_seed: generatedImageAncestralSeed })}
                    variant="secondary"
                    size="sm"
                    title="Use ancestral seed from preview image"
                    disabled={generatedImageAncestralSeed === null || generatedImageAncestralSeed === -1}
                  >
                    ♻️
                  </Button>
                </div>
                <p className="text-xs text-gray-500 mt-1">
                  -1 = use main seed (default). Set a different value to vary details while keeping composition.
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2">
              <input
                type="checkbox"
                id="outpaint_show_advanced_cfg"
                checked={showAdvancedCFG}
                onChange={(e) => {
                  setShowAdvancedCFG(e.target.checked);
                  localStorage.setItem('show_advanced_cfg', String(e.target.checked));
                }}
                className="rounded"
              />
              <label htmlFor="outpaint_show_advanced_cfg" className="text-sm text-gray-300">
                Show Advanced CFG / NAG
              </label>
            </div>

            {showAdvancedCFG && (
              <div className="space-y-3">
                <AdvancedCfgControls values={params} onChange={patch => setParams(prev => ({...prev, ...patch}))} />

                <div className="flex items-center gap-2">
                  <input
                    type="checkbox"
                    checked={params.nag_enable || false}
                    onChange={(e) => setParams({ ...params, nag_enable: e.target.checked })}
                    className="w-4 h-4 text-blue-600 bg-gray-700 border-gray-600 rounded focus:ring-blue-500 focus:ring-2"
                  />
                  <label className="text-sm font-medium text-gray-300">NAG (Normalized Attention Guidance)</label>
                </div>
                {params.nag_enable && (
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                    <Slider
                      label="NAG Scale"
                      min={1}
                      max={10}
                      step={0.5}
                      value={params.nag_scale ?? (generationDefaults?.outpaint.nag_scale as number)}
                      onChange={(e) => setParams({ ...params, nag_scale: parseFloat(e.target.value) })}
                    />
                    <Slider
                      label="NAG Tau"
                      min={1.0}
                      max={5.0}
                      step={0.1}
                      value={params.nag_tau ?? (generationDefaults?.outpaint.nag_tau as number)}
                      onChange={(e) => setParams({ ...params, nag_tau: parseFloat(e.target.value) })}
                    />
                    <Slider
                      label="NAG Alpha"
                      min={0.05}
                      max={1.0}
                      step={0.05}
                      value={params.nag_alpha ?? (generationDefaults?.outpaint.nag_alpha as number)}
                      onChange={(e) => setParams({ ...params, nag_alpha: parseFloat(e.target.value) })}
                    />
                    <Slider
                      label="NAG Sigma End"
                      min={0.0}
                      max={5.0}
                      step={0.1}
                      value={params.nag_sigma_end ?? (generationDefaults?.outpaint.nag_sigma_end as number)}
                      onChange={(e) => setParams({ ...params, nag_sigma_end: parseFloat(e.target.value) })}
                    />
                  </div>
                )}
              </div>
            )}

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <Select
                label="Prompt Chunking Mode"
                options={[
                  { value: "a1111", label: "A1111 (Separate chunks)" },
                  { value: "sd_scripts", label: "sd-scripts (Single BOS/EOS)" },
                  { value: "nobos", label: "No BOS/EOS" },
                ]}
                value={params.prompt_chunking_mode || "a1111"}
                onChange={(e) => setParams({ ...params, prompt_chunking_mode: e.target.value })}
              />
              <Select
                label="Max Chunks"
                options={[
                  { value: "0", label: "Unlimited" },
                  { value: "1", label: "1 chunk (75 tokens)" },
                  { value: "2", label: "2 chunks (150 tokens)" },
                  { value: "3", label: "3 chunks (225 tokens)" },
                  { value: "4", label: "4 chunks (300 tokens)" },
                ]}
                value={String(params.max_prompt_chunks || 0)}
                onChange={(e) => setParams({ ...params, max_prompt_chunks: parseInt(e.target.value) })}
              />
            </div>

            {/* Model / Environment — pipeline-global settings, applied last */}
            <details className="bg-gray-800/40 border border-gray-700 rounded-lg p-3 mt-4">
              <summary className="text-sm font-semibold text-gray-300 cursor-pointer select-none">
                Model / Environment
              </summary>
              <div className="mt-3 space-y-3">
                {(currentModelInfo?.model_info?.type === "zimage" || currentModelInfo?.model_info?.type === "flux2" || currentModelInfo?.model_info?.type === "anima") ? (
                  <>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                      <Select
                        label={`Transformer Quantization (${currentModelInfo?.model_info?.type === "flux2" ? "FLUX.2" : "Z-Image"})`}
                        value={params.unet_quantization || "none"}
                        onChange={(e) => setParams({ ...params, unet_quantization: e.target.value === "none" ? null : e.target.value })}
                        options={unetQuantizationOptions(archCapabilities, currentModelInfo?.model_info?.type as string | undefined)}
                      />
                      <Select
                        label={`Text Encoder Quantization (${currentModelInfo?.model_info?.type === "flux2" ? "Qwen3" : "Gemma2"})`}
                        value={params.text_encoder_quantization || "none"}
                        onChange={(e) => setParams({ ...params, text_encoder_quantization: e.target.value === "none" ? null : e.target.value })}
                        options={[
                          { value: "none", label: "None" },
                          { value: "fp8_e4m3fn", label: "FP8 E4M3 (Recommended)" },
                          { value: "fp8_e5m2", label: "FP8 E5M2" },
                        ]}
                      />
                    </div>
                    {!isIrisGeneration && params.unet_quantization && params.unet_quantization !== "none" && params.unet_quantization !== "int8" && (
                      <div className="bg-blue-900/20 border border-blue-600/30 rounded-lg p-3">
                        <p className="text-xs text-blue-200">
                          Transformer FP8 reduces VRAM. Weights are dequantized back to full precision per operation during inference, so generation is slower than without quantization.
                        </p>
                      </div>
                    )}
                    {!isIrisGeneration && params.unet_quantization === "int8" && (
                      <div className="bg-blue-900/20 border border-blue-600/30 rounded-lg p-3">
                        <p className="text-xs text-blue-200">
                          {runtimeInt8Description(currentModelInfo?.model_info?.type as string | undefined)}
                        </p>
                      </div>
                    )}
                  </>
                ) : (
                  <>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                      {/* Only SD1.5/SDXL have a U-Net; every other arch here is a
                          DiT, so the label follows the loaded architecture. */}
                      <Select
                        label={transformerQuantizationLabel(currentModelInfo?.model_info?.type as string | undefined)}
                        value={params.unet_quantization || "none"}
                        onChange={(e) => setParams({ ...params, unet_quantization: e.target.value === "none" ? null : e.target.value })}
                        options={unetQuantizationOptions(archCapabilities, currentModelInfo?.model_info?.type as string | undefined)}
                      />
                    </div>
                    {!isIrisGeneration && params.unet_quantization && params.unet_quantization !== "none" && params.unet_quantization !== "int8" && (
                      <div className="bg-yellow-900/20 border border-yellow-600/30 rounded-lg p-3">
                        <p className="text-xs text-yellow-200">
                          Quantization reduces VRAM but may affect quality. FP8 weights are dequantized back to full precision per operation during inference, so generation is slower than without quantization. Original model kept on CPU.
                        </p>
                      </div>
                    )}
                    {!isIrisGeneration && params.unet_quantization === "int8" && (
                      <div className="bg-blue-900/20 border border-blue-600/30 rounded-lg p-3">
                        <p className="text-xs text-blue-200">
                          {runtimeInt8Description(currentModelInfo?.model_info?.type as string | undefined)}
                        </p>
                      </div>
                    )}
                  </>
                )}

                <IrisTextEncoderQuantizationSelect
                  arch={currentModelInfo?.model_info?.type as string | undefined}
                  capabilities={archCapabilities}
                  value={params.text_encoder_quantization ?? null}
                  onChange={value => setParams({...params, text_encoder_quantization: value})}
                />
                <IrisRuntimeQuantizationNotice
                  arch={currentModelInfo?.model_info?.type as string | undefined}
                  value={params.unet_quantization ?? null}
                  textValue={params.text_encoder_quantization ?? null}
        />
                <RuntimeTextQuantization
                  caps={archCapabilities}
                  arch={currentModelInfo?.model_info?.type as string | undefined}
                  value={params.text_encoder_quantization}
                  transformerValue={params.unet_quantization}
                  onChange={(value) => setParams({ ...params, text_encoder_quantization: value })}
                />
                <QuantizedGemmSelect
                  arch={currentModelInfo?.model_info?.type as string | undefined}
                  value={params.quantized_gemm_mode ?? null}
                  onChange={(v) => setParams({ ...params, quantized_gemm_mode: v })}
                />

                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={params.cpu_text_encoding ?? false}
                    onChange={(e) => setParams({ ...params, cpu_text_encoding: e.target.checked })}
                    className="w-4 h-4 rounded border-gray-600 bg-gray-700 text-blue-500 focus:ring-blue-500"
                  />
                  <span className="text-sm text-gray-300">CPU Text Encoding</span>
                </label>

                <div className="flex items-center gap-2">
                  <input
                    type="checkbox"
                    id="outpaint_vae_tiling"
                    checked={params.vae_tiling || false}
                    onChange={(e) => setParams({ ...params, vae_tiling: e.target.checked })}
                    className="rounded"
                  />
                  <label htmlFor="outpaint_vae_tiling" className="text-sm text-gray-300">VAE Tiling</label>
                  <span className="text-xs text-gray-500">(tiled decode for large canvases, saves VRAM)</span>
                </div>
                {params.vae_tiling && (
                  <>
                  {modelInfo?.type === "moss_image" && <p className="text-xs text-gray-500 ml-6">MOSS rounds budgets down to its tile grid; context uses Blend when the budget is too small. Actual settings are saved with the image.</p>}
                  <div className="flex items-center gap-2 ml-6">
                    <label htmlFor="outpaint_vae_tile_threshold" className="text-xs text-gray-400">Tile threshold (px)</label>
                    <NumberInput
                      id="outpaint_vae_tile_threshold"
                      min={0}
                      step={128}
                      value={params.vae_tile_threshold ?? 0}
                      defaultValue={0}
                      onCommit={(v) => setParams({ ...params, vae_tile_threshold: v })}
                      className="w-24"
                    />
                  </div>
                  <div className="flex items-center gap-2 ml-6 mt-1">
                    <label htmlFor="outpaint_vae_tile_mode" className="text-xs text-gray-400">Tile join</label>
                    <select
                      id="outpaint_vae_tile_mode"
                      value={params.vae_tile_mode ?? "blend"}
                      onChange={(e) => setParams({ ...params, vae_tile_mode: e.target.value })}
                      className="px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs"
                    >
                      <option value="blend">Blend (overlapping tiles, cross-faded together)</option>
                      <option value="context">Context margin (16 latent cells of real neighbouring context, discarded after decode)</option>
                    </select>
                  </div>
                  <div className="flex items-center gap-2 ml-6 mt-1">
                    <input
                      type="checkbox"
                      id="outpaint_vae_tile_global_norm"
                      checked={params.vae_tile_global_norm || false}
                      onChange={(e) => setParams({ ...params, vae_tile_global_norm: e.target.checked })}
                      className="rounded"
                    />
                    <label htmlFor="outpaint_vae_tile_global_norm" className="text-xs text-gray-400">Global GroupNorm statistics</label>
                    <span className="text-xs text-gray-500">
                      decodes twice (whole-image GroupNorm statistics instead of per-tile);
                      measured on SDXL: per-tile offset 1.32 &rarr; 0.037 /255, decode time x2,
                      peak memory unchanged. The x2 applies to every VAE decode in the request,
                      including the in-loop decodes of In-Loop Flatten and VAE Drift Correction.
                      No effect on Anima/Krea2
                    </span>
                  </div>
                  </>
                )}

                {developerMode && (
                  <>
                    <div className="flex items-center gap-2 mt-2">
                      <input
                        type="checkbox"
                        id="outpaint_use_torch_compile"
                        checked={params.use_torch_compile || false}
                        onChange={(e) => setParams({ ...params, use_torch_compile: e.target.checked })}
                        className="rounded"
                      />
                      <label htmlFor="outpaint_use_torch_compile" className="text-sm text-gray-300">
                        torch.compile (Experimental, slow first run)
                      </label>
                    </div>
                    {params.use_torch_compile && currentModelInfo?.model_info?.type === "iris_3b" && <IrisCompileNotice />}

                    {archSupportsFeature(archCapabilities, loadedArchType, "block_swap") && currentModelInfo?.model_info?.generation_block_swap_max !== 0 && (<>
                    <div className="flex items-center gap-2 mt-4">
                      <input
                        type="checkbox"
                        id="outpaint_enable_block_swap"
                        checked={params.enable_block_swap || false}
                        onChange={(e) => setParams({ ...params, enable_block_swap: e.target.checked })}
                        className="rounded"
                      />
                      <label htmlFor="outpaint_enable_block_swap" className="text-sm text-gray-300">
                        Block Swap (Transformer offloading)
                      </label>
                    </div>
                    {params.enable_block_swap && (
                      <div className="space-y-3 mt-2 p-3 bg-blue-900/20 border border-blue-600/30 rounded-lg">
                        <Slider
                          label="Blocks to Swap"
                          min={mossSwapMaximum === undefined ? 1 : 0}
                          max={mossSwapMaximum ?? currentModelInfo?.model_info?.generation_block_swap_max ?? 29}
                          step={1}
                          value={params.blocks_to_swap ?? 20}
                          onChange={(e) => setParams({ ...params, blocks_to_swap: parseInt(e.target.value) })}
                        />
                        <div className="flex items-center gap-2">
                          <input
                            type="checkbox"
                            id="outpaint_use_pinned_memory"
                            checked={params.use_pinned_memory || false}
                            onChange={(e) => setParams({ ...params, use_pinned_memory: e.target.checked })}
                            className="rounded"
                          />
                          <label htmlFor="outpaint_use_pinned_memory" className="text-xs text-gray-300">
                            Use Pinned Memory (faster transfer, more RAM)
                          </label>
                        </div>
                        <Slider
                          label="Ring Size (GPU weight buffer slots)"
                          min={1}
                          max={4}
                          step={1}
                          value={params.block_swap_ring_size || 2}
                          onChange={(e) => setParams({ ...params, block_swap_ring_size: parseInt(e.target.value) })}
                        />
                        <p className="text-xs text-blue-200">
                          Inference uses immutable CPU masters and H2D-only transfers automatically.
                        </p>
                      </div>
                    )}
                    </>)}
                  </>
                )}
              </div>
            </details>

          </div>
        </Card>
        )}

        {isVideo && (
        <Card title="Video">
          {/* Resolution in the image models' Parameters-card shape: labelled
              sliders with a numeric entry beside them (common/Slider) in the
              same two-column grid, plus the Absolute/Scale size mode -- Scale
              derives width/height from the uploaded clip's own dimensions,
              rounded onto the ÷32 grid these controls advertise. */}
          <div className="mb-4">
            <div className="flex items-center justify-between mb-2">
              <label className="block text-sm font-medium text-gray-300">
                Size Mode
              </label>
              <div className="flex gap-2">
                <Button
                  onClick={() => handleVideoSizeModeChange("absolute")}
                  variant={videoSizeMode === "absolute" ? "primary" : "secondary"}
                  size="sm"
                >
                  Absolute
                </Button>
                <Button
                  onClick={() => handleVideoSizeModeChange("scale")}
                  variant={videoSizeMode === "scale" ? "primary" : "secondary"}
                  size="sm"
                  disabled={!inputVideoSize}
                  title={!inputVideoSize ? "Load an input clip first" : ""}
                >
                  Scale
                </Button>
              </div>
            </div>

            {videoSizeMode === "absolute" ? (
              <div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  <Slider
                    label={`Width (÷${videoWidthBounds.step})`}
                    min={videoWidthBounds.min}
                    max={videoWidthBounds.max}
                    step={videoWidthBounds.step}
                    value={canvasWidth}
                    onChange={(e) => setParams({ ...params, width: parseInt(e.target.value) })}
                  />
                  <Slider
                    label={`Height (÷${videoHeightBounds.step})`}
                    min={videoHeightBounds.min}
                    max={videoHeightBounds.max}
                    step={videoHeightBounds.step}
                    value={canvasHeight}
                    onChange={(e) => setParams({ ...params, height: parseInt(e.target.value) })}
                  />
                </div>
                {/* Why a slider stops where it does. Only rendered for an
                    architecture that HAS an envelope -- LTX-2.3 declares none,
                    so it keeps its full range and says nothing about a cap. */}
                {videoWidthBounds.capped && (
                  <p className="text-xs text-gray-500 mt-1">
                    {videoCanvasRule(archCapabilities, loadedArchType)}. The cap is on the
                    short and long edges rather than on width and height, so each slider
                    stops at the largest edge the other axis currently allows.
                  </p>
                )}
                {videoCanvasOverEnvelope && (
                  <p className="text-xs text-amber-400 mt-1">
                    The canvas is {canvasWidth}x{canvasHeight}, which is outside this
                    model&apos;s envelope. The value is kept as set — it is not moved for
                    you — and this model refuses it, so change it before generating.
                  </p>
                )}
              </div>
            ) : (
              <div>
                <Slider
                  label={`Scale (${params.width}x${params.height})`}
                  min={0.25}
                  max={4.0}
                  step={0.25}
                  value={videoScale}
                  onChange={(e) => handleVideoScaleChange(parseFloat(e.target.value))}
                />
                {inputVideoSize && (
                  <p className="text-xs text-gray-500 mt-1">
                    Input clip: {inputVideoSize.width}x{inputVideoSize.height} ·{" "}
                    {videoCanvasRule(archCapabilities, loadedArchType)}
                  </p>
                )}
              </div>
            )}

            {/* WHAT THE CANVAS DOES TO THE INPUT CLIP. The backend fits the
                upload to width x height (centre-crop to the canvas aspect
                ratio, then resize) and the preserved span is that fitted
                result, so a canvas that is not the clip's own size changes
                both what "preserved" means and, at a different aspect ratio,
                how much of the frame survives. Stated, not advised. */}
            {inputVideoSize && (
              <div className="mt-2 space-y-1 text-xs">
                {canvasIsSourceSize ? (
                  <p className="text-gray-500">
                    The canvas is the input clip&apos;s own resolution, so the preserved
                    frames are the uploaded frames.
                  </p>
                ) : (
                  <p className="text-amber-400">
                    The canvas is {canvasWidth}x{canvasHeight}; the input clip is{" "}
                    {inputVideoSize.width}x{inputVideoSize.height}. The clip is fitted to
                    the canvas once — centre-cropped to the canvas aspect ratio, then
                    resized — and it is that fitted version, not the upload, that is
                    preserved frame for frame.
                    {canvasCropsSource && (
                      <>
                        {" "}The two aspect ratios differ, so the {croppedEdges} edges of
                        the clip are discarded by the crop.
                      </>
                    )}
                  </p>
                )}
                {videoCanvasAt1x && !videoCanvasAt1x.matchesSource && (
                  <p className="text-gray-500">
                    1x is not reachable for this clip on this model:{" "}
                    {videoCanvasRule(archCapabilities, loadedArchType)}. The nearest
                    canvas is {videoCanvasAt1x.width}x{videoCanvasAt1x.height}.
                  </p>
                )}
              </div>
            )}
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 mt-2">
            <Slider
              label="Steps"
              // Arch floor, not 1: `validate_video_steps` answers 400 below
              // it (MiniMax-H3 declares 2 -- its steps are sigma grid points,
              // so 1 evaluates nothing).
              min={videoMinInferenceSteps(archCapabilities, loadedArchType)}
              max={100}
              step={1}
              value={params.num_inference_steps ?? 8}
              onChange={(e) => setParams({ ...params, num_inference_steps: parseInt(e.target.value) })}
            />
            <Slider
              label="Guidance Scale"
              min={0}
              max={20}
              step={0.1}
              value={params.guidance_scale ?? 1.0}
              onChange={(e) => setParams({ ...params, guidance_scale: parseFloat(e.target.value) })}
            />
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 mt-2">
            <Slider
              label="Frame Rate (fps)"
              min={1}
              max={resolveBound("video_frame_rate_max", generationDefaults?.param_bounds, sliderBounds, params.frame_rate ?? 24.0)}
              step={1}
              value={params.frame_rate ?? 24.0}
              onChange={(e) => setParams({ ...params, frame_rate: parseFloat(e.target.value) })}
            />
            {/* Seed: the image path's control (same label styling, same
                randomise / reset-to--1 / reuse-the-result's-seed buttons). */}
            <div>
              <label className="block text-sm font-medium text-gray-300 mb-1">Seed</label>
              <div className="flex gap-2">
                <NumberInput
                  value={params.seed ?? -1}
                  onCommit={(v) => setParams({ ...params, seed: v })}
                  parse="int"
                  className="flex-1 min-w-0"
                />
                <Button
                  onClick={() => setParams({ ...params, seed: Math.floor(Math.random() * 2147483647) })}
                  variant="secondary"
                  size="sm"
                  title="Random seed"
                >
                  🎲
                </Button>
                <Button
                  onClick={() => setParams({ ...params, seed: -1 })}
                  variant="secondary"
                  size="sm"
                  title="Reset to random (-1)"
                >
                  -1
                </Button>
                <Button
                  onClick={() => generatedVideoSeed !== null && setParams({ ...params, seed: generatedVideoSeed })}
                  variant="secondary"
                  size="sm"
                  title="Use seed from result video"
                  disabled={generatedVideoSeed === null}
                >
                  ♻️
                </Button>
              </div>
            </div>
          </div>

          <label className="flex items-center gap-2 cursor-pointer mt-2">
            <input
              type="checkbox"
              checked={params.audio_enable ?? true}
              onChange={(e) => setParams({ ...params, audio_enable: e.target.checked })}
              className="rounded"
            />
            <span className="text-gray-300 text-sm">Audio</span>
          </label>

          {params.audio_enable && (
            <div className="ml-6 mt-1">
              <Select
                label="Audio mode"
                value={params.outpaint_video_audio_mode || archAudioMode}
                onChange={(e) => setParams({ ...params, outpaint_video_audio_mode: e.target.value as "regenerate" | "preserve_input" })}
                options={[
                  { value: "regenerate", label: boundaryPlacementOnly ? "Regenerate (generated span only)" : "Regenerate whole track" },
                  { value: "preserve_input", label: "Preserve input clip audio" },
                ]}
              />
              <p className="text-xs text-gray-500 mt-1">
                &quot;Preserve input clip audio&quot; mutes the generated track over the placed span and mixes the uploaded clip&apos;s own audio in instead; falls back to &quot;regenerate&quot; (with a warning) if the clip has no audio stream.
              </p>
              {boundaryPlacementOnly && (
                <p className="text-xs text-gray-500 mt-1">
                  This model generates audio jointly with video, so it produces audio only for the
                  frames it generates. Under &quot;Regenerate&quot; the preserved span carries no audio and is
                  silent; &quot;Preserve input clip audio&quot; is what fills it
                  {archAudioMode === "preserve_input" && ", and is this model's default for that reason"}.
                </p>
              )}
            </div>
          )}

          <div className="flex items-center gap-2 mt-3">
            <input
              type="checkbox"
              id="outpaint_video_lossless"
              checked={params.video_lossless ?? false}
              onChange={(e) => setParams({ ...params, video_lossless: e.target.checked })}
              className="rounded"
            />
            <label htmlFor="outpaint_video_lossless" className="text-sm text-gray-300">Lossless (FFV1)</label>
          </div>
          {params.video_lossless && (
            <p className="text-xs text-gray-500 ml-6">
              Bit-exact frames, much larger file size, and generally not playable in a browser&apos;s native video element (FFV1 has no mainstream browser decoder).
            </p>
          )}

          <VideoAccelerationControls
            idPrefix="outpaint_vid"
            values={params}
            onChange={(patch) => setParams({ ...params, ...patch })}
            supportsSpectrum={supportsSpectrum}
            supportsFbcache={supportsFbcache}
            supportsFuseOutputProj={supportsFuseOutputProj}
            blocksToSwapEnabledDefault={videoBlocksToSwapEnabledDefault}
            blockSwapMax={VIDEO_BLOCK_SWAP_MAX}
          />
        </Card>
        )}

        {isVideo && visibility.lora && (
          <LoRASelector
            value={params.loras || []}
            onChange={(loras: LoRAConfig[]) => setParams({ ...params, loras })}
            disabled={isGenerating}
            storageKey="outpaint_video_lora_collapsed"
            loadedArch={loadedArchType}
            onApplyRecommended={applyLoraRecommended}
          />
        )}

        {isAudio && !isForwardExtendMusic && (
        <Card title="Audio Settings">

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 mt-2">
            <div>
              <label className="block text-sm font-medium text-gray-300 mb-1">Steps</label>
              <NumberInput
                label="Steps"
                value={params.inference_steps ?? 8}
                onCommit={(v) => setParams({ ...params, inference_steps: v })}
                min={1}
                max={100}
                step={1}
                parse="int"
                className="w-full"
              />
            </div>
            <div>
              <label className="block text-sm font-medium text-gray-300 mb-1">Shift</label>
              <NumberInput
                label="Shift"
                value={params.shift ?? 3.0}
                onCommit={(v) => setParams({ ...params, shift: v })}
                min={0}
                max={20}
                step="any"
                parse="float"
                className="w-full"
              />
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 mt-2">
            <div>
              <label className="block text-sm font-medium text-gray-300 mb-1">Guidance Scale</label>
              <NumberInput
                label="Guidance Scale"
                value={params.guidance_scale ?? 1.0}
                onCommit={(v) => setParams({ ...params, guidance_scale: v })}
                min={0}
                max={20}
                step="any"
                parse="float"
                className="w-full"
              />
            </div>
            <div>
              <label className="block text-xs text-gray-400 mb-1">Seed</label>
              <div className="flex gap-1">
                <NumberInput
                  value={params.seed ?? -1}
                  onCommit={(v) => setParams({ ...params, seed: v })}
                  parse="int"
                  className="flex-1 min-w-0"
                />
                <Button
                  onClick={() => setParams({ ...params, seed: Math.floor(Math.random() * 2147483647) })}
                  variant="secondary"
                  size="sm"
                  title="Random seed"
                >
                  🎲
                </Button>
                <Button
                  onClick={() => setParams({ ...params, seed: -1 })}
                  variant="secondary"
                  size="sm"
                  title="Reset to random (-1)"
                >
                  -1
                </Button>
                <Button
                  onClick={() => generatedAudioSeed !== null && setParams({ ...params, seed: generatedAudioSeed })}
                  variant="secondary"
                  size="sm"
                  title="Use seed from result audio"
                  disabled={generatedAudioSeed === null}
                >
                  ♻️
                </Button>
              </div>
            </div>
          </div>

          <Select
            label="Vocal Language"
            value={params.vocal_language ?? "en"}
            onChange={(e) => setParams({ ...params, vocal_language: e.target.value })}
            options={[
              { value: "en", label: "English" },
              { value: "zh", label: "Chinese" },
              { value: "ja", label: "Japanese" },
              { value: "ko", label: "Korean" },
              { value: "es", label: "Spanish" },
              { value: "fr", label: "French" },
              { value: "de", label: "German" },
              { value: "ru", label: "Russian" },
              { value: "it", label: "Italian" },
              { value: "pt", label: "Portuguese" },
            ]}
          />
        </Card>
        )}

        {isAudio && isForwardExtendMusic && (
        <Card title={isAceMusic ? "Audio Settings (ACE Music V1 Flash)" : "Audio Settings"}>
          {isMusic3 && (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 mt-2">
            <div>
              <label className="block text-sm font-medium text-gray-300 mb-1">Steps (per chunk)</label>
              <NumberInput
                label="Steps (per chunk)"
                value={params.music3_num_inference_steps ?? DEFAULT_PARAMS.music3_num_inference_steps!}
                onCommit={(v) => setParams({ ...params, music3_num_inference_steps: v })}
                min={1}
                max={100}
                step={1}
                parse="int"
                className="w-full"
              />
              <p className="text-xs text-gray-500 mt-1">
                Flow-matching steps per 200-frame window of the newly generated tail, not per song.
              </p>
            </div>
            <div>
              <label className="block text-sm font-medium text-gray-300 mb-1">Flow Guidance Scale</label>
              <NumberInput
                label="Flow Guidance Scale"
                value={params.flow_guidance_scale ?? DEFAULT_PARAMS.flow_guidance_scale!}
                onCommit={(v) => setParams({ ...params, flow_guidance_scale: v })}
                min={0.01}
                max={20}
                step="any"
                parse="float"
                className="w-full"
              />
            </div>
          </div>
          )}

          <div>
            <label className="block text-xs text-gray-400 mb-1">Seed</label>
            <div className="flex gap-1">
              <NumberInput
                value={params.seed ?? -1}
                onCommit={(v) => setParams({ ...params, seed: v })}
                parse="int"
                className="flex-1 min-w-0"
              />
              <Button
                onClick={() => setParams({ ...params, seed: Math.floor(Math.random() * 2147483647) })}
                variant="secondary"
                size="sm"
                title="Random seed"
              >
                🎲
              </Button>
              <Button
                onClick={() => setParams({ ...params, seed: -1 })}
                variant="secondary"
                size="sm"
                title="Reset to random (-1)"
              >
                -1
              </Button>
              <Button
                onClick={() => generatedAudioSeed !== null && setParams({ ...params, seed: generatedAudioSeed })}
                variant="secondary"
                size="sm"
                title="Use seed from result audio"
                disabled={generatedAudioSeed === null}
              >
                ♻️
              </Button>
            </div>
          </div>
          <p className="text-xs text-gray-500 mt-2">
            The extended song&apos;s caption and lyrics are always the original song&apos;s own -- they are read from
            the {isAceMusic ? "token/latent" : "frame-code"} sidecar saved next to it, not from the Prompt/Lyrics
            fields above.
          </p>
        </Card>
        )}

        {!isVideo && !isAceMusic && visibility.lora && (
          <LoRASelector
            value={params.loras || []}
            onChange={(loras: LoRAConfig[]) => setParams({ ...params, loras })}
            disabled={isGenerating}
            storageKey="outpaint_lora_collapsed"
            loadedArch={loadedArchType}
            onApplyRecommended={applyLoraRecommended}
          />
        )}

        {!isVideo && !isAudio && visibility.controlnet && (
          <ControlNetSelector
            partitionParams={params}
            value={params.controlnets || []}
            onChange={(controlnets: ControlNetConfig[]) => setParams({ ...params, controlnets })}
            disabled={isGenerating}
            storageKey="outpaint_controlnet_collapsed"
            inputImagePreview={inputImagePreview}
          />
        )}

        {/* Loop Generation is intentionally NOT implemented for Outpaint
            (all phases) -- see the design doc §3.3 / §7 decision 9. */}
      </div>

      {/* Preview Panel */}
      <div className="space-y-4 pb-16 lg:pb-0">
        <Card title="Preview">
          <ResizableColumns
            storageKey={GENERATION_PREVIEW_QUEUE_SPLIT_KEY}
            label="Preview and queue width"
            defaultPrimaryPercent={68}
            minPrimaryPercent={55}
            maxPrimaryPercent={82}
            minPrimaryPx={300}
            minSecondaryPx={200}
            className="lg:h-[800px]"
          >
            <div className="flex-1 flex flex-col space-y-2 min-w-0">
              {/* Action Buttons - Desktop only (hidden on mobile, which uses the
                  fixed bottom bar below instead, mirrors
                  Txt2ImgPanel/Img2ImgPanel/InpaintPanel). */}
              <div className="hidden lg:flex gap-2">
                <Button
                  onClick={handleAddToQueue}
                  variant="primary"
                  size="lg"
                  className="flex-1"
                  disabled={isVideo ? !videoFile : isAudio ? !audioFile : !inputImagePreview}
                >
                  {isGenerating ? "Add to Queue" : "Generate"}
                </Button>
                {isGenerating && (
                  <Button
                    onClick={async () => {
                      try {
                        await cancelGeneration();
                      } catch (error) {
                        console.error("[Outpaint] Failed to cancel generation:", error);
                      }
                    }}
                    variant="secondary"
                    size="lg"
                    title="Cancel generation and move to next"
                  >
                    Cancel
                  </Button>
                )}
                <Button onClick={resetToDefault} disabled={isGenerating} variant="secondary" size="lg">
                  Reset
                </Button>
              </div>

              {/* Action Buttons - Mobile only (fixed bar at bottom with inline toggle).
                  Mirrors Txt2ImgPanel/Img2ImgPanel/InpaintPanel's mobile bottom bar --
                  shares handleAddToQueue/cancelGeneration/resetToDefault with the
                  desktop button above (no generateForever/long-press here since
                  Outpaint doesn't implement that feature). */}
              <div className={`lg:hidden fixed bottom-0 z-40 bg-gray-900 border-t transition-all ${isMobileControlsOpen ? 'left-0 right-0 border-gray-700' : 'left-auto right-0 border-l border-gray-700'}`}>
                <div className="flex gap-2 p-3 items-center">
                  {isMobileControlsOpen && (
                    <>
                      <Button
                        onClick={handleAddToQueue}
                        disabled={isVideo ? !videoFile : isAudio ? !audioFile : !inputImagePreview}
                        className="flex-1"
                        size="lg"
                      >
                        {isGenerating ? "Add Queue" : "Generate"}
                      </Button>
                      {isGenerating && (
                        <button
                          onClick={async () => {
                            try {
                              await cancelGeneration();
                            } catch (error) {
                              console.error("[Outpaint] Failed to cancel generation:", error);
                            }
                          }}
                          className="p-3 bg-gray-800 hover:bg-gray-700 text-white rounded transition-colors"
                          title="Cancel generation"
                        >
                          <X className="h-6 w-6" />
                        </button>
                      )}
                      <button
                        onClick={resetToDefault}
                        disabled={isGenerating}
                        className="p-3 bg-gray-800 hover:bg-gray-700 text-white rounded transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
                        title="Reset to default"
                      >
                        <RotateCcw className="h-6 w-6" />
                      </button>
                    </>
                  )}

                  {/* Toggle button (always visible on the right) */}
                  <button
                    onClick={() => setIsMobileControlsOpen(!isMobileControlsOpen)}
                    className="p-2 text-gray-400 hover:text-white transition-colors flex-shrink-0"
                  >
                    {isMobileControlsOpen ? <ChevronRight className="h-6 w-6" /> : <ChevronLeft className="h-6 w-6" />}
                  </button>
                </div>
              </div>

              {(isGenerating || externalActive) && (
                <div className="space-y-1">
                  <div className="flex justify-between text-xs text-gray-400">
                    <span>{progressMessage || "Generating..."}</span>
                    <span>{Math.min(progress, totalSteps)}/{totalSteps} steps</span>
                  </div>
                  <div className="w-full bg-gray-700 rounded-full h-2">
                    <div
                      className="bg-blue-600 h-2 rounded-full transition-all duration-200"
                      style={{ width: `${progressPercent}%` }}
                    />
                  </div>
                </div>
              )}

              <div
                className="relative w-full aspect-square max-h-[500px] lg:max-h-none bg-gray-800 rounded-lg flex items-center justify-center cursor-pointer"
                onDoubleClick={() => {
                  if (!isGenerating && !isVideo && !isAudio && generatedImage) {
                    setPreviewViewerImage(generatedImage);
                  }
                }}
              >
                {isVideo && generatedVideo ? (
                  <div className="w-full space-y-2">
                    <VideoPlayer
                      key={generatedVideoPlaybackUrl || generatedVideo}
                      variant="compact"
                      imageId={generatedVideoGalleryId}
                      src={generatedVideoPlaybackUrl || generatedVideo}
                      autoPlay
                      initialMuted
                      initialLoop
                      metadataFps={generatedVideoInfo?.fps}
                      metadataFrames={generatedVideoInfo?.num_frames ?? null}
                      videoClassName="max-h-[60vh] w-full object-contain"
                      downloadUrl={generatedVideo}
                      onPlaybackError={() => {
                        // The file is gone (outputs/ cleared, run deleted) --
                        // show an empty preview rather than a dead player.
                        console.warn("[Outpaint] Preview video failed to load, clearing:", generatedVideo);
                        clearVideoPreview(PREVIEW_KEYS);
                        setGeneratedVideo(null);
                        setGeneratedVideoPlaybackUrl(null);
                        setGeneratedVideoInfo(null);
                        setGeneratedVideoSeed(null);
                      }}
                    />
                    {generatedVideoInfo && (
                      <div className="text-xs text-gray-400">
                        {generatedVideoInfo.num_frames != null && <span>{generatedVideoInfo.num_frames} frames</span>}
                        {generatedVideoInfo.fps != null && <span> · {generatedVideoInfo.fps} fps</span>}
                        {generatedVideoInfo.duration != null && Number.isFinite(Number(generatedVideoInfo.duration)) && <span> · {Number(generatedVideoInfo.duration).toFixed(2)}s</span>}
                      </div>
                    )}
                    {generatedVideoWarnings.length > 0 && (
                      <ul className="text-xs text-amber-400 list-disc pl-4 space-y-1">
                        {generatedVideoWarnings.map((w, i) => <li key={i}>{w}</li>)}
                      </ul>
                    )}
                  </div>
                ) : isAudio && generatedAudio ? (
                  <div className="w-full space-y-2">
                    <AudioPlayer
                      variant="compact"
                      imageId={generatedAudioGalleryId}
                      src={generatedAudio}
                      downloadUrl={generatedAudio}
                      onPlaybackError={() => {
                        // The file is gone (outputs/ cleared, run deleted) --
                        // show an empty preview rather than a dead player.
                        console.warn("[Outpaint] Preview audio failed to load, clearing:", generatedAudio);
                        clearAudioPreview(PREVIEW_KEYS);
                        setGeneratedAudio(null);
                        setGeneratedAudioInfo(null);
                        setGeneratedAudioSeed(null);
                      }}
                    />
                    {generatedAudioInfo && (
                      <div className="text-xs text-gray-400">
                        {generatedAudioInfo.duration != null && Number.isFinite(Number(generatedAudioInfo.duration)) && <span>{Number(generatedAudioInfo.duration).toFixed(2)}s</span>}
                        {generatedAudioInfo.sample_rate != null && <span> · {generatedAudioInfo.sample_rate} Hz</span>}
                      </div>
                    )}
                    {generatedAudioWarnings.length > 0 && (
                      <ul className="text-xs text-amber-400 list-disc pl-4 space-y-1">
                        {generatedAudioWarnings.map((w, i) => <li key={i}>{w}</li>)}
                      </ul>
                    )}
                  </div>
                ) : generatedImage ? (
                  <div className="relative max-w-full max-h-full flex flex-col items-center gap-2">
                    <PartitionImage
                      partition={generatedImageParams}
                      src={effectiveGeneratedImage ?? generatedImage}
                      alt="Generated"
                      className="max-w-full max-h-full rounded-lg"
                      style={{ filter: buildFilterString(postEdit) }}
                      onError={() => {
                        // The file went away while the panel was open -- show an
                        // empty preview rather than a broken image, same as the
                        // video/audio players above. Confirmed with a HEAD first,
                        // so a hot reload or a backend blip cannot discard a
                        // result that is still on disk (see helper).
                        imagePreviewGone(effectiveGeneratedImage ?? generatedImage, generatedImage).then((gone) => {
                          if (!gone) return;
                          console.warn("[Outpaint] Preview image failed to load, clearing:", generatedImage);
                          clearImagePreview(PREVIEW_KEYS);
                          setGeneratedImage(null);
                        });
                      }}
                    />
                    {generatedImageWarnings.length > 0 && (
                      <ul className="text-xs text-amber-400 list-disc pl-4 space-y-1 w-full">
                        {generatedImageWarnings.map((w, i) => <li key={i}>{w}</li>)}
                      </ul>
                    )}
                  </div>
                ) : previewImage ? (
                  <PartitionImage
                    partition={queueItemBelongsToPanel(currentItem, "outpaint") && progressSnapshot?.itemId === currentItem.id ? progressSnapshot.partitionActual : null}
                    src={`data:image/jpeg;base64,${previewImage}`}
                    alt="Preview"
                    className="max-w-full max-h-full rounded-lg opacity-80"
                  />
                ) : (
                  <p className="text-gray-500">No image/video/audio generated yet</p>
                )}
              </div>

              <MingOutputGroups panel="outpaint" selectedUrl={generatedImage} disabled={isGenerating}
                onSelect={(url, seed) => {
                  setGeneratedImage(url);
                  setGeneratedImageSeed(seed);
                  setGeneratedImageAncestralSeed(seed);
                  setGeneratedImageParams(previous => ({ ...(previous || params), seed, ancestral_seed: seed }));
                }} />

              {/* Post-Edit controls (client-side brightness/saturation/flatten) */}
              {!isVideo && !isAudio && generatedImage && (
                <PostEditControls value={postEdit} onChange={setPostEdit} />
              )}

              {!isVideo && !isAudio && generatedImage && (
                <div className="space-y-3 mt-4">
                  <div className="flex flex-wrap gap-2 text-sm">
                    <label className="flex items-center gap-2 cursor-pointer">
                      <input type="checkbox" checked={sendImage} onChange={(e) => setSendImage(e.target.checked)} className="rounded" />
                      <span className="text-gray-300">Send image</span>
                    </label>
                    <label className="flex items-center gap-2 cursor-pointer">
                      <input type="checkbox" checked={sendPrompt} onChange={(e) => setSendPrompt(e.target.checked)} className="rounded" />
                      <span className="text-gray-300">Send prompt</span>
                    </label>
                    <label className="flex items-center gap-2 cursor-pointer">
                      <input type="checkbox" checked={sendParameters} onChange={(e) => setSendParameters(e.target.checked)} className="rounded" />
                      <span className="text-gray-300">Send parameters</span>
                    </label>
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
                    <Button onClick={sendToTxt2Img} variant="secondary" size="sm" disabled={!sendPrompt && !sendParameters}>
                      Send to txt2img
                    </Button>
                    <Button onClick={sendToImg2Img} variant="secondary" size="sm" disabled={!sendImage && !sendPrompt && !sendParameters}>
                      Send to img2img
                    </Button>
                    <Button onClick={sendToInpaintPanel} variant="secondary" size="sm" disabled={!sendImage && !sendPrompt && !sendParameters}>
                      Send to inpaint
                    </Button>
                    <Button onClick={sendToUpscale} variant="secondary" size="sm" disabled={!generatedImage}>
                      Send to Upscale
                    </Button>
                    <SendToStudioButton
                      media={{
                        kind: "image",
                        url: stripCacheBuster(generatedImage),
                        masterUrl: stripCacheBuster(generatedImage),
                        name: stripCacheBuster(generatedImage).split("/").pop() || "Generated image",
                        width: generatedImageParams?.width,
                        height: generatedImageParams?.height,
                      }}
                      parameters={generatedImageParams || params}
                      sendMedia={sendImage}
                      sendPrompt={sendPrompt}
                      sendParameters={sendParameters}
                    />
                  </div>
                </div>
              )}

              {isVideo && generatedVideo && (
                <div className="space-y-3 mt-4">
                  <div className="grid grid-cols-2 gap-2">
                    <Button onClick={sendVideoResultToInpaint} variant="secondary" size="sm">
                      Send to inpaint
                    </Button>
                    <Button onClick={sendVideoResultToOutpaint} variant="secondary" size="sm">
                      Send to outpaint
                    </Button>
                    <Button
                      onClick={sendVideoResultToReference}
                      variant="secondary"
                      size="sm"
                      className="col-span-2"
                      title="Condition a new generation on this whole clip (MiniMax-H3 ref2va). Regenerates everything; use Send to outpaint to extend the clip in place instead."
                    >
                      Use as reference video
                    </Button>
                    <SendToStudioButton
                      className="col-span-2"
                      media={{
                        kind: "video",
                        url: generatedVideoPlaybackUrl || generatedVideo,
                        masterUrl: generatedVideo,
                        galleryId: generatedVideoGalleryId ?? undefined,
                        name: generatedVideo.split("/").pop() || "Generated video",
                        width: params.width,
                        height: params.height,
                        duration: generatedVideoInfo?.duration,
                      }}
                      parameters={{
                        ...(generatedVideoParams || params),
                        num_frames: generatedVideoInfo?.num_frames ?? generatedVideoParams?.total_frames ?? params.total_frames,
                        frame_rate: generatedVideoInfo?.fps ?? generatedVideoParams?.frame_rate ?? params.frame_rate,
                        seed: generatedVideoSeed ?? generatedVideoParams?.seed ?? params.seed,
                      }}
                    />
                  </div>
                </div>
              )}

              {isAudio && generatedAudio && (
                <div className="space-y-3 mt-4">
                  <div className="grid grid-cols-2 gap-2">
                    <Button onClick={sendAudioResultToOutpaint} variant="secondary" size="sm">
                      Send to outpaint
                    </Button>
                    <Button onClick={sendAudioResultToImg2Img} variant="secondary" size="sm">
                      Send to img2img
                    </Button>
                    <SendToStudioButton
                      className="col-span-2"
                      media={{
                        kind: "audio",
                        url: generatedAudio,
                        masterUrl: generatedAudio,
                        galleryId: generatedAudioGalleryId ?? undefined,
                        name: generatedAudio.split("/").pop() || "Generated audio",
                        duration: generatedAudioInfo?.duration,
                      }}
                      parameters={{ ...(generatedAudioParams || params), seed: generatedAudioSeed ?? generatedAudioParams?.seed ?? params.seed }}
                    />
                  </div>
                </div>
              )}
            </div>

            <div className="w-full">
              <GenerationQueue currentStep={progress} />
            </div>
          </ResizableColumns>
        </Card>
      </div>

      {/* Preview Image Viewer (image result only) */}
      {previewViewerImage && (
        <ImageViewer
          imageUrl={previewViewerImage}
          partition={generatedImageParams}
          onClose={() => setPreviewViewerImage(null)}
          postEdit={postEdit}
          onPostEditChange={setPostEdit}
        />
      )}
    </ResizableColumns>
  );
}
