"use client";

// The generation queue's dispatch loop. Headless and mounted once at the root,
// because /generate truly unmounts a panel on tab switch: while each panel
// owned its own processQueue, switching away from the panel that claimed the
// running item's type left it with no dispatcher and it stalled forever.
//
// Everything this needs is either on the QueueItem (frozen at enqueue time --
// see freezeDispatchState in the panels) or in a context; it never reads panel
// state. Panels render `progressSnapshot` and `completedResults` instead.

import { useCallback, useEffect, useRef } from "react";
import { assertQueuedModelIdentity, assertGenerationRequestCurrent, requestOptionsForItem,
  generationCancellationVersion, usesInferenceModel, cancelledBeforeDispatch } from "@/utils/generationIdentity";
import { isGenerationCancelled } from "@/utils/generationErrors";
import { roundLoopDimension, validateFrozenLoopGeometry } from "@/utils/loopGenerationInheritance";
import { partitionResultParameters } from "@/utils/partitionOverlay";
import { QueueItem, typeToPanel, useGenerationQueue } from "@/contexts/GenerationQueueContext";
import { useStartup } from "@/contexts/StartupContext";
import { advanceVideoChain } from "@/utils/videoChain";
import { outpaintQueueParams } from "@/utils/outpaintQueueParams";
import { galleryIdOf, resultGalleryId } from "@/utils/galleryLink";
import { EMPTY_MINIMAX_H3_REFERENCES } from "../common/MiniMaxH3ReferenceSelector";
import {
  generateAud2Aud,
  generateImg2Img,
  generateImg2Txt,
  generateImg2ImgTrainingPreview,
  generateImg2Vid,
  generateRef2Vid,
  generateTxt2Aud,
  generateTxt2Img,
  generateTxt2ImgTrainingPreview,
  generateTxt2Vid,
  Aud2AudParams,
  GenerationParams,
  Img2ImgParams,
  Img2TxtParams,
  Img2VidParams,
  Ref2VidParams,
  Txt2AudParams,
  Txt2VidParams,
  generateInpaint,
  generateInpaintTrainingPreview,
  generateInpaintVideo,
  imageSourceToBase64,
  isLatentOnlyResult,
  InpaintParams,
  InpaintVideoParams,
  generateOutpaint,
  generateOutpaintAudio,
  generateOutpaintVideo,
  generateUpscale,
  generateIrisDownstream,
  IrisDownstreamParams,
  getResultFilename,
  getImageResultFiles,
  getResultPlaybackFilename,
  getResultSeed,
  getResultAncestralSeed,
  isGenerationStalledError,
  OutpaintParams,
  OutpaintAudioParams,
  OutpaintVideoParams,
  UpscaleParams,
} from "@/utils/api";

// Every QueueItem type. Kept explicit rather than implied: `startNextInQueue`
// takes it as the claim list, which is also how the no-model hold gate below
// narrows what may dispatch.
const CLAIMED_TYPES: readonly QueueItem["type"][] = [
  "upscale",
  "iris_downstream",
  "outpaint",
  "outpaint_vid",
  "outpaint_aud",
  "inpaint",
  "inpaint_vid",
  "txt2img",
  "img2img",
  "img2txt",
  "txt2vid",
  "img2vid",
  "ref2vid",
  "txt2aud",
  "aud2aud",
  "chain_vid",
];

const resultWarnings = (result: any): string[] =>
  (result?.warnings || []).map((w: any) => (typeof w === "string" ? w : w?.message)).filter(Boolean);

const errorDetail = (error: any) =>
  error?.response?.data?.detail || error?.message || "Unknown error";

// Types that do not need a loaded diffusion model: an upscale can run on a
// spandrel checkpoint alone, and UpscalePanel never held its queue on
// `modelLoaded`. Everything else waits, since a queue can outlive a backend
// restart and dispatching then earns a 400 about the wrong thing.
const NO_MODEL_REQUIRED: readonly QueueItem["type"][] = ["upscale", "iris_downstream"];

const RESCHEDULE_MS = 100;

// The training-preview endpoints answer with a blob, not the usual generation
// response; give downstream `result.*` readers the shape they expect.
const synthesizedPreviewResult = (
  preview: { blob: Blob; seed?: string; requestId?: string; filename?: string },
  imageUrl: string,
  params: any,
) => ({
  success: true,
  actual_seed: preview.seed ? Number(preview.seed) : -1,
  actual_ancestral_seed: -1,
  image: {
    filename: preview.filename ?? `preview_${preview.requestId ?? "training"}.png`,
    filepath: imageUrl,
    seed: preview.seed ? Number(preview.seed) : -1,
    ancestral_seed: -1,
    prompt: params.prompt,
    negative_prompt: params.negative_prompt,
    width: params.width,
    height: params.height,
    metadata: {},
    size_bytes: preview.blob.size,
  },
});

// An item that generates with an active training run's model needs no loaded inference model.
function claimable(item: QueueItem, modelLoaded: boolean): boolean {
  return CLAIMED_TYPES.includes(item.type) &&
    (modelLoaded || NO_MODEL_REQUIRED.includes(item.type) || !usesInferenceModel(item));
}

export default function GenerationQueueProcessor() {
  const {
    queue,
    currentItem,
    startNextInQueue,
    completeCurrentItem,
    failCurrentItem,
    updateQueueItemByLoop,
    getLoopGroupItems,
    cancelLoopGroup,
    publishCompletedResult,
    publishFailure,
    appendResult,
    chainPause,
    pauseChain,
    setChainStoppedMessage,
  } = useGenerationQueue();
  const { modelLoaded, modelInfo, archCapabilities, resolveModality } = useStartup();

  // advanceVideoChain wants the whole queue; a ref keeps it current inside a
  // callback that started before the last patch landed.
  const queueRef = useRef(queue);
  queueRef.current = queue;

  // Stands in for the panel-local `generatedImage` the old dispatch loops used
  // as a fallback input for a loop step whose predecessor left one behind.
  const lastImageUrlRef = useRef<Partial<Record<string, string>>>({});

  // Re-entrancy guard, synchronous where `currentItem` is a render behind.
  const busyRef = useRef(false);
  const processRef = useRef<() => Promise<void>>();
  // The object URL of the last training preview that the backend did NOT
  // persist. Owned here rather than by a panel so it is not revoked by a tab
  // switch, which would blank a preview that is still the current result.
  const previewBlobUrlRef = useRef<string | null>(null);

  const scheduleNext = useCallback(() => {
    setTimeout(() => { void processRef.current?.(); }, RESCHEDULE_MS);
  }, []);

  // Prefer the stable /outputs/ URL when the preview was saved; fall back to a
  // transient blob URL.
  const trainingPreviewUrl = useCallback((preview: { filename?: string; blob: Blob }) => {
    if (preview.filename) return `/outputs/${preview.filename}`;
    if (previewBlobUrlRef.current) URL.revokeObjectURL(previewBlobUrlRef.current);
    previewBlobUrlRef.current = URL.createObjectURL(preview.blob);
    return previewBlobUrlRef.current;
  }, []);

  const appendImageResults = useCallback((result: any, fallbackUrl?: string) => {
    const files = getImageResultFiles(result);
    if (!files.length && fallbackUrl) appendResult({ url: fallbackUrl, kind: "image", galleryId: resultGalleryId(result) });
    files.forEach(file => appendResult({ url: `/outputs/${file.filename}`, kind: "image",
      galleryId: galleryIdOf(file.image?.id), groupId: file.groupId,
      label: file.role === "auxiliary_canvas" ? "Auxiliary canvas" : file.role?.replace("layer_", "Layer "),
    }));
  }, [appendResult]);

  const runIrisDownstream = useCallback(async (item: QueueItem) => {
    try {
      if (!item.inputImage) throw new Error("No Iris input image available");
      const result = await generateIrisDownstream(item.params as IrisDownstreamParams, item.inputImage,
        {clientRequestId: item.id});
      const url = `/outputs/${result.image.filename}`;
      const galleryId = resultGalleryId(result);
      publishCompletedResult({ panel: "iris_downstream", kind: "image", url, galleryId,
        info: { width: result.image.width, height: result.image.height, depthImageId: result.depth_image_id ?? undefined },
        params: item.params, warnings: result.warnings?.map((entry: {message: string}) => entry.message) });
      appendResult({ url, kind: "image", galleryId });
      busyRef.current = false;
      completeCurrentItem();
      scheduleNext();
    } catch (error: any) {
      const cancelled = isGenerationCancelled(error);
      busyRef.current = false;
      publishFailure({ panel: "iris_downstream", itemId: item.id, cancelled });
      failCurrentItem(isGenerationStalledError(error) ? error.message : errorDetail(error));
      scheduleNext();
    }
  }, [appendResult, completeCurrentItem, failCurrentItem, publishCompletedResult, publishFailure, scheduleNext]);

  const runUpscale = useCallback(async (item: QueueItem) => {
    try {
      const inputImage = item.inputImage;
      if (!inputImage) {
        throw new Error("No input image available for upscale generation");
      }

      const result = await generateUpscale(item.params as UpscaleParams, inputImage, {clientRequestId: item.id});
      const url = `/outputs/${result.image.filename}`;
      const info = { width: result.image.width, height: result.image.height };
      const galleryId = resultGalleryId(result);
      publishCompletedResult({ panel: "upscale", kind: "image", url, galleryId, info, params: item.params });
      appendResult({ url, kind: "image", galleryId });

      busyRef.current = false;
      completeCurrentItem();
      scheduleNext();
    } catch (error: any) {
      console.error("[Queue] Upscale generation failed:", error);
      // alert() blocks the JS thread; release the guard and requeue before
      // showing it, or the auto-start effect sees a stale busy flag until the
      // dialog closes.
      busyRef.current = false;
      failCurrentItem();
      scheduleNext();
      alert(isGenerationStalledError(error) ? error.message : "Upscale generation failed. Please check console for details.");
    }
  }, [publishCompletedResult, appendResult, completeCurrentItem, failCurrentItem, scheduleNext]);

  // Feed the loop group's NEXT step from the step that just finished: its input
  // (image or cached latent), the TIPO-expanded prompt, the compounded scale
  // size, and a fresh base64 for any per-step ControlNet set to reuse the loop
  // image. The step config read here was frozen at enqueue time.
  const advanceLoopGroup = useCallback(async (
    item: QueueItem,
    result: any,
    imageUrl: string | undefined,
    opts: { latentPassthrough: boolean },
  ) => {
    const groupId = item.loopGroupId;
    if (groupId === undefined) return;
    const nextIndex = (item.loopStepIndex ?? -1) + 1;
    const stepConfigOf = (index: number) =>
      getLoopGroupItems(groupId).find((queued) => queued.loopStepIndex === index)?.loopStepConfig;

    if (opts.latentPassthrough && isLatentOnlyResult(result)) {
      // Iris source conditions already carry use_input_image for cached RGB.
      // Compound scale from this request's dimensions, not the initial main size.
      updateQueueItemByLoop(groupId, nextIndex, {
        inputLatentId: result.latent_id,
        inputImage: undefined,
      });
      const nextStepConfig = stepConfigOf(nextIndex);
      const currentWidth = (item.params as any).width;
      const currentHeight = (item.params as any).height;
      if (nextStepConfig?.sizeMode === "scale" && currentWidth && currentHeight) {
        const scale = nextStepConfig.scale || 1.0;
        updateQueueItemByLoop(groupId, nextIndex, (queued) => ({
          params: {
            ...queued.params,
            width: roundLoopDimension(currentWidth * scale, nextStepConfig.dimensionMultiples?.width),
            height: roundLoopDimension(currentHeight * scale, nextStepConfig.dimensionMultiples?.height),
          } as any,
        }));
      }
      return;
    }

    updateQueueItemByLoop(groupId, nextIndex, opts.latentPassthrough
      ? { inputImage: imageUrl, inputLatentId: undefined }
      : { inputImage: imageUrl });

    if (item.loopStepIndex === -1 && (item.params as any).use_tipo && result.image?.prompt) {
      for (const stepItem of getLoopGroupItems(groupId)) {
        if (!stepItem.isLoopStep || stepItem.loopStepIndex === undefined) continue;
        updateQueueItemByLoop(groupId, stepItem.loopStepIndex, (queued) => ({
          params: { ...queued.params, prompt: result.image.prompt } as any,
        }));
      }
    }

    const stepConfig = stepConfigOf(nextIndex);
    const needsImageData = !!stepConfig && (
      (!stepConfig.useMainControlNets && stepConfig.controlnets && stepConfig.controlnets.length > 0) ||
      stepConfig.sizeMode === "scale");
    if (!needsImageData || !imageUrl) return;

    const imageBlob = await (await fetch(imageUrl)).blob();

    if (stepConfig!.sizeMode === "scale" && stepConfig!.scale) {
      const objectUrl = URL.createObjectURL(imageBlob);
      const size = await new Promise<{ width: number; height: number }>((resolve) => {
        const img = new Image();
        img.onload = () => resolve({ width: img.width, height: img.height });
        img.src = objectUrl;
      });
      URL.revokeObjectURL(objectUrl);
      if (size.width && size.height) {
        updateQueueItemByLoop(groupId, nextIndex, (queued) => ({
          params: {
            ...queued.params,
            width: roundLoopDimension(size.width * stepConfig!.scale!, stepConfig!.dimensionMultiples?.width),
            height: roundLoopDimension(size.height * stepConfig!.scale!, stepConfig!.dimensionMultiples?.height),
          } as any,
        }));
      }
    }

    if (!stepConfig!.useMainControlNets && stepConfig!.controlnets?.length) {
      const imageBase64 = await new Promise<string>((resolve) => {
        const reader = new FileReader();
        reader.onloadend = () => resolve(String(reader.result).split(",")[1]);
        reader.readAsDataURL(imageBlob);
      });
      updateQueueItemByLoop(groupId, nextIndex, (queued) => ({
        params: {
          ...queued.params,
          controlnets: stepConfig!.controlnets.map((cn) =>
            cn.useLoopImage ? { ...cn, image_base64: imageBase64 } : cn),
        } as any,
      }));
    }
  }, [getLoopGroupItems, updateQueueItemByLoop]);

  const runOutpaintVideo = useCallback(async (item: QueueItem) => {
    try {
      const clip = item.inputVideo;
      if (!clip) {
        throw new Error("No input video available for video outpaint generation");
      }
      const result = await generateOutpaintVideo(
        item.params as OutpaintVideoParams, clip, item.bridgeVideo, item.referenceImages, requestOptionsForItem(item));
      const url = `/outputs/${getResultFilename(result)}`;
      const playback = `/outputs/${getResultPlaybackFilename(result)}`;
      const playbackUrl = playback !== url ? playback : undefined;
      const info = { num_frames: result.image?.num_frames, fps: result.image?.fps, duration: result.image?.duration };
      const galleryId = resultGalleryId(result);
      publishCompletedResult({
        panel: "outpaint", kind: "video", url, playbackUrl, galleryId, info,
        seed: getResultSeed(result), params: item.params, warnings: resultWarnings(result),
      });
      appendResult({ url, kind: "video", playbackUrl, galleryId });

      busyRef.current = false;
      completeCurrentItem();
      scheduleNext();
    } catch (error: any) {
      console.error("[Queue] Video outpaint generation failed:", error);
      busyRef.current = false;
      failCurrentItem();
      scheduleNext();
      alert(isGenerationStalledError(error)
        ? error.message
        : `Video outpaint generation failed: ${errorDetail(error)}`);
    }
  }, [publishCompletedResult, appendResult, completeCurrentItem, failCurrentItem, scheduleNext]);

  const runOutpaintAudio = useCallback(async (item: QueueItem) => {
    try {
      const referenceAudio = item.inputAudio;
      if (!referenceAudio) {
        throw new Error("No reference audio available for audio outpaint generation");
      }
      const result = await generateOutpaintAudio(item.params as OutpaintAudioParams, referenceAudio, requestOptionsForItem(item));
      const url = `/outputs/${result.image.filename}`;
      const info = { duration: result.image?.duration, sample_rate: result.image?.sample_rate };
      const galleryId = resultGalleryId(result);
      publishCompletedResult({
        panel: "outpaint", kind: "audio", url, galleryId, info,
        seed: getResultSeed(result), params: item.params, warnings: resultWarnings(result),
      });
      appendResult({ url, kind: "audio", galleryId });

      busyRef.current = false;
      completeCurrentItem();
      scheduleNext();
    } catch (error: any) {
      console.error("[Queue] Audio outpaint generation failed:", error);
      busyRef.current = false;
      failCurrentItem();
      scheduleNext();
      alert(isGenerationStalledError(error)
        ? error.message
        : `Audio outpaint generation failed: ${errorDetail(error)}`);
    }
  }, [publishCompletedResult, appendResult, completeCurrentItem, failCurrentItem, scheduleNext]);

  const runOutpaintImage = useCallback(async (item: QueueItem) => {
    try {
      const itemParams = outpaintQueueParams(item.params as OutpaintParams, item.hasNextQueuedItem, modelInfo?.type);
      const result = await generateOutpaint(itemParams, item.inputImage!, requestOptionsForItem(item));
      if (!result.success) {
        throw new Error("Outpaint generation did not succeed");
      }
      const url = `/outputs/${getResultFilename(result)}`;
      const seed = getResultSeed(result);
      const ancestralSeed = getResultAncestralSeed(result);
      publishCompletedResult({
        imageGroups: result.groups,
        panel: "outpaint",
        kind: "image",
        url,
        galleryId: resultGalleryId(result),
        seed,
        ancestralSeed,
        params: { ...itemParams, ...partitionResultParameters(result), seed, ancestral_seed: ancestralSeed ?? -1 },
        warnings: resultWarnings(result),
      });
      appendImageResults(result, url);

      busyRef.current = false;
      completeCurrentItem();
      scheduleNext();
    } catch (error: any) {
      console.error("[Queue] Outpaint generation failed:", error);
      busyRef.current = false;
      failCurrentItem();
      scheduleNext();
      alert(isGenerationStalledError(error)
        ? error.message
        : `Outpaint generation failed: ${errorDetail(error)}`);
    }
  }, [modelInfo?.type, publishCompletedResult, appendImageResults, completeCurrentItem, failCurrentItem, scheduleNext]);

  const runInpaintVideo = useCallback(async (item: QueueItem) => {
    try {
      const clip = item.inputVideo;
      if (!clip) throw new Error("No input video available for video inpaint generation");
      const result = await generateInpaintVideo(
        item.params as InpaintVideoParams, clip, item.spatialMaskFiles, item.references, requestOptionsForItem(item));
      const url = `/outputs/${getResultFilename(result)}`;
      const playback = `/outputs/${getResultPlaybackFilename(result)}`;
      const playbackUrl = playback !== url ? playback : undefined;
      const info = {
        num_frames: result.image?.num_frames,
        fps: result.image?.fps,
        duration: result.image?.duration,
      };
      const galleryId = resultGalleryId(result);
      publishCompletedResult({
        panel: "inpaint", kind: "video", url, playbackUrl, galleryId, info,
        seed: getResultSeed(result), params: item.params, warnings: resultWarnings(result),
      });
      appendResult({ url, kind: "video", playbackUrl, galleryId });

      busyRef.current = false;
      completeCurrentItem();
      scheduleNext();
    } catch (error: any) {
      console.error("[Queue] Video inpaint generation failed:", error);
      busyRef.current = false;
      failCurrentItem();
      scheduleNext();
      alert(isGenerationStalledError(error)
        ? error.message
        : `Video inpaint generation failed: ${errorDetail(error)}`);
    }
  }, [publishCompletedResult, appendResult, completeCurrentItem, failCurrentItem, scheduleNext]);

  const runInpaint = useCallback(async (item: QueueItem) => {
    // Explicit allowlist rather than a spread: `item.params` also carries
    // panel-only keys (TIPO config among them) that inpaint must not send.
    const p = item.params as any;
    let apiParams: InpaintParams = {
      prompt: p.prompt,
      negative_prompt: p.negative_prompt,
      steps: p.steps,
      cfg_scale: p.cfg_scale,
      timestep_shift: p.timestep_shift,
      img_cfg_scale: p.img_cfg_scale,
      cfg_norm: p.cfg_norm,
      sensenova_mot_phase_eviction: p.sensenova_mot_phase_eviction,
      sensenova_kv_cache_streaming: p.sensenova_kv_cache_streaming,
      ming_image_01_layers: p.ming_image_01_layers,
      moss_image_options: p.moss_image_options,
      ming_image_01_partition: p.ming_image_01_partition,
      anima_partition: p.anima_partition,
      sd_partition: p.sd_partition,
      qwen_image_21_partition: p.qwen_image_21_partition,
      anima_cfg_batch: p.anima_cfg_batch,
      anima_fuse_pointwise: p.anima_fuse_pointwise,
      anima_reuse_allocator: p.anima_reuse_allocator,
      negative_attention_routing: p.negative_attention_routing,
      negative_attention_scale: p.negative_attention_scale,
      cross_attention_kv_cache: p.cross_attention_kv_cache,
      cross_attention_kv_cache_max_mb: p.cross_attention_kv_cache_max_mb,
      qwen_image_21_kv_cache: p.qwen_image_21_kv_cache,
      sampler: p.sampler,
      prompt_chunking_mode: p.prompt_chunking_mode,
      max_prompt_chunks: p.max_prompt_chunks,
      schedule_type: p.schedule_type,
      seed: p.seed,
      ancestral_seed: p.ancestral_seed,
      width: p.width,
      height: p.height,
      denoising_strength: p.denoising_strength,
      img2img_fix_steps: p.img2img_fix_steps,
      vae_drift_correction: p.vae_drift_correction,
      mask_blur: p.mask_blur,
      inpaint_full_res: p.inpaint_full_res,
      inpaint_full_res_padding: p.inpaint_full_res_padding,
      inpaint_fill_mode: p.inpaint_fill_mode,
      inpaint_fill_strength: p.inpaint_fill_strength,
      inpaint_blur_strength: p.inpaint_blur_strength,
      inpaint_soft_edge: p.inpaint_soft_edge,
      inpaint_soft_edge_max_sigma: p.inpaint_soft_edge_max_sigma,
      region_prompt: p.region_prompt,
      region_negative_prompt: p.region_negative_prompt,
      region_prompt_strength: p.region_prompt_strength,
      region_prompt_method: p.region_prompt_method,
      region_mask_feather: p.region_mask_feather,
      seam_structure_strength: p.seam_structure_strength,
      seam_structure_depth: p.seam_structure_depth,
      seam_structure_end: p.seam_structure_end,
      seam_structure_saliency: p.seam_structure_saliency,
      seam_structure_max_area: p.seam_structure_max_area,
      boundary_relax_strength: p.boundary_relax_strength,
      boundary_relax_width: p.boundary_relax_width,
      boundary_relax_noise: p.boundary_relax_noise,
      boundary_relax_full_until: p.boundary_relax_full_until,
      boundary_relax_end: p.boundary_relax_end,
      boundary_relax_paste: p.boundary_relax_paste,
      resize_mode: p.resize_mode,
      resampling_method: p.resampling_method,
      loras: p.loras,
      controlnets: p.controlnets,
      developer_mode: p.developer_mode,
      cfg_schedule_type: p.cfg_schedule_type,
      cfg_schedule_min: p.cfg_schedule_min,
      cfg_schedule_max: p.cfg_schedule_max,
      cfg_schedule_power: p.cfg_schedule_power,
      cfg_rescale_snr_alpha: p.cfg_rescale_snr_alpha,
      cfg_initial_update_enabled: p.cfg_initial_update_enabled,
      cfg_initial_update_max_rms: p.cfg_initial_update_max_rms,
      cfg_initial_update_sigma_min: p.cfg_initial_update_sigma_min,
      cfg_guidance_interval_enabled: p.cfg_guidance_interval_enabled,
      cfg_guidance_interval_sigma_max: p.cfg_guidance_interval_sigma_max,
      initial_noise_lowfreq_strength: p.initial_noise_lowfreq_strength,
      initial_noise_lowfreq_grid: p.initial_noise_lowfreq_grid,
      dynamic_threshold_percentile: p.dynamic_threshold_percentile,
      dynamic_threshold_mimic_scale: p.dynamic_threshold_mimic_scale,
      nag_enable: p.nag_enable,
      nag_scale: p.nag_scale,
      nag_tau: p.nag_tau,
      nag_alpha: p.nag_alpha,
      nag_sigma_end: p.nag_sigma_end,
      nag_negative_prompt: p.nag_negative_prompt,
      unet_quantization: p.unet_quantization,
      quantized_gemm_mode: p.quantized_gemm_mode,
      cpu_text_encoding: p.cpu_text_encoding,
      text_encoder_quantization: p.text_encoder_quantization,
      original_size_w: p.original_size_w,
      original_size_h: p.original_size_h,
      original_size_scale: p.original_size_scale,
      attention_type: p.attention_type,
      attention_impl: p.attention_impl,
      sparse_attention: p.sparse_attention,
      vision_encoder_path: p.vision_encoder_path,
      vae_path: p.vae_path,
      text_encoder_path: p.text_encoder_path,
      pid_sr_output: p.pid_sr_output,
      pid_use_gemma: p.pid_use_gemma,
      pid_low_vram: p.pid_low_vram,
      pid_tile_native: p.pid_tile_native,
      pid_tile_overlap_ratio: p.pid_tile_overlap_ratio,
      pid_fast_large_decode: p.pid_fast_large_decode,
      spectrum_enable: p.spectrum_enable,
      fbcache_enable: p.fbcache_enable,
      fbcache_threshold: p.fbcache_threshold,
      fbcache_warmup_steps: p.fbcache_warmup_steps,
      fbcache_cache_branch: p.fbcache_cache_branch,
      spectrum_w: p.spectrum_w,
      spectrum_w_decay: p.spectrum_w_decay,
      spectrum_delta_cap: p.spectrum_delta_cap,
      spectrum_m: p.spectrum_m,
      spectrum_lam: p.spectrum_lam,
      spectrum_warmup_steps: p.spectrum_warmup_steps,
      spectrum_window_size: p.spectrum_window_size,
      spectrum_flex_window: p.spectrum_flex_window,
      spectrum_tail: p.spectrum_tail,
      spectrum_feature_mode: p.spectrum_feature_mode,
      spectrum_cache_branch: p.spectrum_cache_branch,
      spectrum_max_cache: p.spectrum_max_cache,
      vae_tiling: p.vae_tiling,
      vae_tile_threshold: p.vae_tile_threshold,
      vae_tile_mode: p.vae_tile_mode,
      vae_tile_global_norm: p.vae_tile_global_norm,
      color_flatten_strength: p.color_flatten_strength,
      flatten_in_loop: p.flatten_in_loop,
      flatten_in_loop_last_steps: p.flatten_in_loop_last_steps,
      flatten_in_loop_min_region: p.flatten_in_loop_min_region,
      enable_block_swap: p.enable_block_swap,
      blocks_to_swap: p.blocks_to_swap,
      use_pinned_memory: p.use_pinned_memory,
      block_swap_h2d_only: p.block_swap_h2d_only,
      block_swap_ring_size: p.block_swap_ring_size,
      keep_models_hot: p.keep_models_hot,
      use_torch_compile: p.use_torch_compile,
      preview_predicted_x0: p.preview_predicted_x0,
      preview_decoder: p.preview_decoder,
      // Inpaint never uses loop_decode "none" (the backend rejects it);
      // intermediate loop steps fall back to "cheap" + skip_gallery.
      loop_decode: p.loop_decode,
      skip_gallery: p.skip_gallery,
    };
    if (p.ref_images && p.ref_images.length > 0) {
      apiParams = { ...apiParams, ref_images: p.ref_images };
    }

    try {
      validateFrozenLoopGeometry(item.loopStepConfig?.dimensionMultiples, modelInfo);
      let result: any;
      let imageUrl: string;

      if (item.useTrainingModel && item.trainingRunId) {
        const preview = await generateInpaintTrainingPreview({
          ...(apiParams as any),
          init_image_base64: await imageSourceToBase64(item.inputImage!),
          mask_image_base64: await imageSourceToBase64(item.maskImage!),
          denoising_strength: apiParams.denoising_strength ?? 0.75,
          run_id: item.trainingRunId,
          save_to_gallery: item.savePreviewToGallery ?? false,
        });
        imageUrl = trainingPreviewUrl(preview);
        result = {
          success: true,
          actual_seed: preview.seed ? Number(preview.seed) : -1,
          image: {
            filename: preview.filename ?? `preview_${preview.requestId ?? "training"}.png`,
            filepath: imageUrl,
            seed: preview.seed ? Number(preview.seed) : -1,
            ancestral_seed: -1,
            prompt: apiParams.prompt,
            negative_prompt: apiParams.negative_prompt,
            width: apiParams.width,
            height: apiParams.height,
          },
        };
      } else {
        result = await generateInpaint(apiParams, item.inputImage!, item.maskImage!, requestOptionsForItem(item));
        // skip_gallery=true (a "cheap" intermediate loop step) answers with a
        // top-level filename and no nested `image` object.
        imageUrl = result.success ? `/outputs/${getResultFilename(result)}` : "";
      }

      if (!result.success) {
        busyRef.current = false;
        publishFailure({ panel: "inpaint", itemId: item.id, cancelled: false });
        failCurrentItem();
        scheduleNext();
        alert("Generation failed");
        return;
      }

      const seed = getResultSeed(result);
      const ancestralSeed = getResultAncestralSeed(result);
      if (imageUrl) {
        publishCompletedResult({
          imageGroups: result.groups,
          panel: "inpaint",
          kind: "image",
          url: imageUrl,
          galleryId: resultGalleryId(result),
          seed,
          ancestralSeed,
          params: {
            ...item.params,
            seed,
            ancestral_seed: ancestralSeed ?? -1,
            width: result.image?.width ?? p.width,
            height: result.image?.height ?? p.height,
            ...partitionResultParameters(result),
          },
          ephemeral: isLatentOnlyResult(result) || !result.image,
        });
        appendImageResults(result, imageUrl);
      }

      await advanceLoopGroup(item, result, imageUrl, { latentPassthrough: false });

      busyRef.current = false;
      completeCurrentItem();
      scheduleNext();
    } catch (error: any) {
      console.error("[Queue] Inpaint generation failed:", error);
      const cancelled = isGenerationCancelled(error);
      busyRef.current = false;
      publishFailure({ panel: "inpaint", itemId: item.id, cancelled });
      failCurrentItem();
      scheduleNext();
      if (!cancelled) {
        alert(isGenerationStalledError(error)
          ? error.message
          : "Generation failed: " + (error instanceof Error ? error.message : String(error)));
      }
    }
  }, [advanceLoopGroup, appendImageResults, completeCurrentItem, failCurrentItem, publishCompletedResult, publishFailure, scheduleNext, trainingPreviewUrl, modelInfo]);

  // Shared tail for every video item: publish the clip, then let
  // advanceVideoChain feed this chain's next segment (a no-op for an unchained
  // item) or hold the queue on a drift pause.
  // `onFailure` performs any cascade-cancel synchronously and RETURNS the alert
  // to show, if any: alert() blocks the JS thread, so the queue has to be
  // re-scheduled first or the auto-start effect sees stale state until the
  // dialog closes.
  const runVideoItem = useCallback(async (
    item: QueueItem,
    invoke: () => Promise<any>,
    onFailure: (error: any, cancelled: boolean) => (() => void) | void,
  ) => {
    const panel = item.panel ?? typeToPanel(item.type);
    try {
      const result = await invoke();
      const url = `/outputs/${getResultFilename(result)}`;
      const playbackFilename = getResultPlaybackFilename(result);
      const playbackFull = playbackFilename ? `/outputs/${playbackFilename}` : url;
      const playbackUrl = playbackFull !== url ? playbackFull : undefined;
      const info = {
        num_frames: result.image?.num_frames,
        fps: result.image?.fps,
        duration: result.image?.duration,
      };
      const galleryId = resultGalleryId(result);
      publishCompletedResult({
        panel, kind: "video", url, playbackUrl, galleryId, info,
        seed: getResultSeed(result), params: item.params, warnings: resultWarnings(result),
      });
      appendResult({ url, kind: "video", playbackUrl, galleryId });

      const chainOutcome = await advanceVideoChain({
        caps: archCapabilities,
        arch: modelInfo?.type as string | undefined,
        queue: queueRef.current,
        completedItem: item,
        resultFrames: result.image?.num_frames,
        resultVideoUrl: url,
        updateQueueItemByLoop,
        cancelLoopGroup,
      });
      // A drift pause leaves the next chain_vid item deliberately unpatched;
      // holding the queue is what stops it dispatching into a "no input video"
      // failure before the user has answered the dialog.
      if (chainOutcome.driftPause) pauseChain(chainOutcome.driftPause);
      setChainStoppedMessage(chainOutcome.message ?? null);

      busyRef.current = false;
      completeCurrentItem();
      if (!chainOutcome.driftPause) scheduleNext();
    } catch (error: any) {
      console.error(`[Queue] ${item.type} generation failed:`, error);
      const cancelled = isGenerationCancelled(error);
      busyRef.current = false;
      // No publishFailure: restore-on-cancel is an image-run contract, and a
      // cancelled video run must not resurrect a stale still into the slot the
      // user was making a clip in.
      failCurrentItem();
      const showAlert = onFailure(error, cancelled);
      scheduleNext();
      showAlert?.();
    }
  }, [appendResult, archCapabilities, cancelLoopGroup, completeCurrentItem, failCurrentItem,
      modelInfo?.type, pauseChain, publishCompletedResult, scheduleNext,
      setChainStoppedMessage, updateQueueItemByLoop]);

  // Cascade-cancel for a failed chain segment: every remaining pending step of
  // the group only gets its `inputVideo` from a predecessor that SUCCEEDED, so
  // leaving them queued produces one generic failure alert per segment.
  const failChainSegment = useCallback((item: QueueItem, cancelled: boolean) => {
    if (item.loopGroupId) cancelLoopGroup(item.loopGroupId);
    const completedSegments = (item.loopStepIndex ?? -1) + 1;
    const reason = cancelled ? "cancelled" : "stopped: a segment failed";
    return () => alert(completedSegments > 0
      ? `Video chain ${reason}. ${completedSegments} segment(s) completed before this are saved to the gallery.`
      : `Video chain ${reason} before any segment completed.`);
  }, [cancelLoopGroup]);

  const runTxt2Vid = useCallback((item: QueueItem) => runVideoItem(
    item,
    () => item.type === "ref2vid"
      ? generateRef2Vid(item.params as Ref2VidParams, item.references ?? EMPTY_MINIMAX_H3_REFERENCES, requestOptionsForItem(item))
      : generateTxt2Vid(item.params as Txt2VidParams, requestOptionsForItem(item)),
    (error, cancelled) => {
      if (!!item.loopGroupId && item.chainTargetFrames != null) return failChainSegment(item, cancelled);
      if (cancelled) return;
      return () => alert(isGenerationStalledError(error)
        ? error.message
        : `${item.type} generation failed: ${error?.response?.data?.detail || error?.response?.data?.error || "see the console for details."}`);
    },
  ), [runVideoItem, failChainSegment]);

  const runImg2Vid = useCallback((item: QueueItem) => runVideoItem(
    item,
    () => {
      const keyframe = item.inputImage;
      if (!keyframe) throw new Error("No keyframe image available for img2vid generation");
      // The uploaded audio track rides on the ITEM (it is a File); the sender
      // reads it off the params object, so it is merged in here at dispatch.
      return generateImg2Vid({ ...(item.params as Img2VidParams), input_audio: item.inputAudio ?? null }, keyframe, requestOptionsForItem(item));
    },
    (error, cancelled) => {
      if (!!item.loopGroupId && item.chainTargetFrames != null) return failChainSegment(item, cancelled);
      if (cancelled) return;
      return () => alert(isGenerationStalledError(error)
        ? error.message
        : "img2vid generation failed. Please check console for details.");
    },
  ), [runVideoItem, failChainSegment]);

  const runChainVid = useCallback((item: QueueItem) => runVideoItem(
    item,
    () => {
      const clip = item.inputVideo;
      if (!clip) {
        throw new Error("No input video available for this chain segment (the previous segment has not finished yet)");
      }
      return generateOutpaintVideo(item.params as OutpaintVideoParams, clip, undefined, item.referenceImages, requestOptionsForItem(item));
    },
    (error, cancelled) => {
      if (item.loopGroupId) cancelLoopGroup(item.loopGroupId);
      const completedSegments = (item.loopStepIndex ?? -1) + 1;
      if (!cancelled) {
        const detail = isGenerationStalledError(error)
          ? error.message
          : (error?.response?.data?.detail || error?.message || "see the console for details.");
        return () => alert(completedSegments > 0
          ? `Video chain stopped: segment failed (${detail}). ${completedSegments} segment(s) completed before this are saved to the gallery.`
          : `Video chain stopped: segment failed (${detail}).`);
      }
      return () => alert(completedSegments > 0
        ? `Video chain cancelled. ${completedSegments} segment(s) completed before the cancel are saved to the gallery.`
        : "Video chain cancelled before any segment completed.");
    },
  ), [runVideoItem, cancelLoopGroup]);

  const runAudio = useCallback(async (item: QueueItem) => {
    const panel = item.panel ?? typeToPanel(item.type);
    try {
      let result: any;
      if (item.type === "aud2aud") {
        if (!item.inputAudio) throw new Error("No reference audio available for aud2aud generation");
        result = await generateAud2Aud(item.params as Aud2AudParams, item.inputAudio, requestOptionsForItem(item));
      } else {
        result = await generateTxt2Aud(item.params as Txt2AudParams, requestOptionsForItem(item));
      }
      const url = `/outputs/${result.image.filename}`;
      const info = { duration: result.image.duration, sample_rate: result.image.sample_rate };
      const galleryId = resultGalleryId(result);
      publishCompletedResult({
        panel, kind: "audio", url, galleryId, info, warnings: resultWarnings(result),
        params: { ...(item.params as GenerationParams), seed: getResultSeed(result) ?? (item.params as GenerationParams).seed },
      });
      appendResult({ url, kind: "audio", galleryId });

      busyRef.current = false;
      completeCurrentItem();
      scheduleNext();
    } catch (error: any) {
      console.error(`[Queue] ${item.type} generation failed:`, error);
      busyRef.current = false;
      failCurrentItem();
      scheduleNext();
      if (item.type === "aud2aud") {
        alert(isGenerationStalledError(error)
          ? error.message
          : "aud2aud generation failed. Please check console for details.");
      } else {
        // Surface the backend's own refusal text (MiniMax Music 3's empty-lyrics
        // and audio_duration 400s) rather than a generic "check console".
        alert(isGenerationStalledError(error)
          ? error.message
          : `txt2aud generation failed: ${error?.response?.data?.detail || error?.response?.data?.error || "see the console for details."}`);
      }
    }
  }, [appendResult, completeCurrentItem, failCurrentItem, publishCompletedResult, scheduleNext]);

  const runImg2Txt = useCallback(async (item: QueueItem) => {
    try {
      const frozen = item.modelIdentity;
      const loadedArch = modelInfo?.type;
      if (!loadedArch
          || !archCapabilities?.text_output_modes?.[loadedArch]?.includes("img2txt")) {
        throw new Error("The loaded model no longer advertises img2txt support.");
      }
      if (frozen && (frozen.type !== modelInfo.type || frozen.source !== modelInfo.source)) {
        throw new Error("The loaded model changed after this img2txt request was queued. Requeue it for the current model.");
      }

      const result = await generateImg2Txt(item.params as Img2TxtParams, requestOptionsForItem(item));
      publishCompletedResult({
        panel: "img2txt",
        kind: "text",
        rawText: result.raw_text,
        structured: result.structured,
        parseWarning: result.parse_warning,
        effectiveInstruction: result.effective_instruction,
        promptTemplateVersion: result.prompt_template_version,
        task: result.task,
        seed: result.actual_seed,
        model: result.model,
        timing: result.timing,
        params: { ...(item.params as Img2TxtParams), seed: result.actual_seed },
        warnings: resultWarnings(result),
      });
      // Text deliberately has no URL and never enters the media result feed.
      busyRef.current = false;
      completeCurrentItem();
      scheduleNext();
    } catch (error: any) {
      console.error("[Queue] img2txt generation failed:", error);
      busyRef.current = false;
      failCurrentItem();
      scheduleNext();
      if (!isGenerationCancelled(error)) {
        alert(`img2txt generation failed: ${errorDetail(error)}`);
      }
    }
  }, [archCapabilities, completeCurrentItem, failCurrentItem, modelInfo, publishCompletedResult, scheduleNext]);

  const runImage = useCallback(async (item: QueueItem) => {
    const panel = item.panel ?? typeToPanel(item.type);
    const params = item.params as Img2ImgParams;
    // The run is chosen at enqueue time; a training started since then must not
    // capture an already-queued item.
    const runId = item.trainingRunId;
    try {
      validateFrozenLoopGeometry(item.loopStepConfig?.dimensionMultiples, modelInfo);
      let result: any;
      let imageUrl: string | undefined;

      if (item.type === "txt2img") {
        if (item.useTrainingModel && runId) {
          const preview = await generateTxt2ImgTrainingPreview({
            ...(params as GenerationParams),
            run_id: runId,
            save_to_gallery: item.savePreviewToGallery ?? false,
          });
          imageUrl = trainingPreviewUrl(preview);
          result = synthesizedPreviewResult(preview, imageUrl, params);
        } else {
          result = await generateTxt2Img(params as GenerationParams, requestOptionsForItem(item));
          // loop_decode="none" (decodeMode "final-only" with loop steps to
          // follow) answers with { latent_id, actual_seed } and no image.
          imageUrl = isLatentOnlyResult(result) ? undefined : `/outputs/${getResultFilename(result)}`;
        }
      } else {
        const inputImage = item.inputLatentId
          ? undefined
          : (item.inputImage || lastImageUrlRef.current[panel]);
        if (!item.inputLatentId && !inputImage) {
          throw new Error("No input image available for img2img generation");
        }
        if (item.useTrainingModel && runId) {
          if (!inputImage) {
            // The training-preview endpoint takes init_image_base64; it knows
            // nothing about loop_decode/input_latent_id.
            throw new Error("Training-preview generation requires an input image (latent passthrough is not supported)");
          }
          const preview = await generateImg2ImgTrainingPreview({
            ...(params as any),
            init_image_base64: await imageSourceToBase64(inputImage),
            denoising_strength: params.denoising_strength ?? 0.75,
            run_id: runId,
            save_to_gallery: item.savePreviewToGallery ?? false,
          });
          imageUrl = trainingPreviewUrl(preview);
          result = synthesizedPreviewResult(preview, imageUrl, params);
        } else {
          result = await generateImg2Img(params, inputImage, item.inputLatentId, requestOptionsForItem(item));
          imageUrl = isLatentOnlyResult(result) ? undefined : `/outputs/${getResultFilename(result)}`;
        }
      }

      const seed = getResultSeed(result);
      const ancestralSeed = getResultAncestralSeed(result);
      // A latent-only step has nothing to display: leave the panel showing what
      // it already had rather than pointing it at an undefined URL.
      if (imageUrl) {
        lastImageUrlRef.current[panel] = imageUrl;
        publishCompletedResult({
          imageGroups: result.groups,
          panel,
          kind: "image",
          url: imageUrl,
          galleryId: resultGalleryId(result),
          seed,
          ancestralSeed,
          params: {
            ...item.params,
            seed,
            ancestral_seed: ancestralSeed ?? -1,
            width: result.image?.width ?? params.width,
            height: result.image?.height ?? params.height,
            ...partitionResultParameters(result),
          },
          ...(item.tipoWriteBack && !item.isLoopStep && result.image?.prompt
            ? { tipo: { ...item.tipoWriteBack, prompt: result.image.prompt } } : {}),
        });
        appendImageResults(result, imageUrl);
      }

      await advanceLoopGroup(item, result, imageUrl, { latentPassthrough: true });

      busyRef.current = false;
      completeCurrentItem();
      scheduleNext();
    } catch (error: any) {
      console.error(`[Queue] ${item.type} generation failed:`, error);
      const cancelled = isGenerationCancelled(error);
      const message = isGenerationStalledError(error)
        ? error.message
        : `Generation failed: ${errorDetail(error)}`;
      busyRef.current = false;
      publishFailure({ panel, itemId: item.id, cancelled });
      // Keep image failures non-modal so a browser dialog cannot capture the
      // tab's keyboard and pointer input after a backend error.
      failCurrentItem(message);
      scheduleNext();
    }
  }, [advanceLoopGroup, appendImageResults, completeCurrentItem, failCurrentItem,
      publishCompletedResult, publishFailure, scheduleNext, trainingPreviewUrl, modelInfo]);

  const dispatch = useCallback(async (nextItem: QueueItem) => {
    switch (nextItem.type) {
      case "iris_downstream":
        await runIrisDownstream(nextItem);
        return;
      case "upscale":
        await runUpscale(nextItem);
        return;
      case "outpaint":
        await runOutpaintImage(nextItem);
        return;
      case "outpaint_vid":
        await runOutpaintVideo(nextItem);
        return;
      case "outpaint_aud":
        await runOutpaintAudio(nextItem);
        return;
      case "inpaint":
        await runInpaint(nextItem);
        return;
      case "inpaint_vid":
        await runInpaintVideo(nextItem);
        return;
      case "txt2img":
      case "img2img":
        await runImage(nextItem);
        return;
      case "img2txt":
        await runImg2Txt(nextItem);
        return;
      case "txt2vid":
      case "ref2vid":
        await runTxt2Vid(nextItem);
        return;
      case "img2vid":
        await runImg2Vid(nextItem);
        return;
      case "chain_vid":
        await runChainVid(nextItem);
        return;
      case "txt2aud":
      case "aud2aud":
        await runAudio(nextItem);
        return;
      default:
        // Unreachable: CLAIMED_TYPES is exactly the set handled above.
        console.error("[Queue] No dispatch branch for claimed type:", nextItem.type);
        failCurrentItem();
        return;
    }
  }, [failCurrentItem, runIrisDownstream, runUpscale, runOutpaintImage, runOutpaintVideo, runOutpaintAudio,
      runInpaint, runInpaintVideo, runImage, runImg2Txt, runTxt2Vid, runImg2Vid, runChainVid, runAudio]);

  const process = useCallback(async () => {
    if (busyRef.current) return;

    const nextItem = startNextInQueue((item) => claimable(item, modelLoaded));
    if (!nextItem) return;

    busyRef.current = true;
    // Each branch clears the guard and settles its own item; this is only a
    // backstop against a branch throwing outside its own try. Without it the
    // item would stay "generating" forever and the auto-start effect, which
    // requires currentItem === null, could never re-enter -- stalling the whole
    // app rather than one panel.
    try {
      const dispatchOptions = {expectedModel: nextItem.generationIdentity, cancelVersion: generationCancellationVersion(),
        clientRequestId: nextItem.id};
      if (usesInferenceModel(nextItem)) {
        const current = await resolveModality();
        if (!current.fresh) throw new Error("Could not confirm the current model. Retry when the backend is reachable.");
        assertQueuedModelIdentity(nextItem, current.modelInfo);
      }
      assertGenerationRequestCurrent(dispatchOptions);
      if (!queueRef.current.some(item => item.id === nextItem.id)) throw cancelledBeforeDispatch();
      await dispatch({...nextItem, dispatchOptions});
    } catch (error) {
      console.error("[Queue] Dispatch refused or threw outside its own handler:", error);
      publishFailure({panel: typeToPanel(nextItem.type), itemId: nextItem.id, cancelled: isGenerationCancelled(error)});
      failCurrentItem(errorDetail(error));
      scheduleNext();
    } finally {
      busyRef.current = false;
    }
  }, [modelLoaded, startNextInQueue, dispatch, failCurrentItem, publishFailure, resolveModality, scheduleNext]);

  processRef.current = process;

  useEffect(() => {
    // Items held by a video-chain drift pause are not pending WORK: the queue
    // refuses to dispatch them until the user answers the dialog, so counting
    // them here would re-enter process() on every render for an item that
    // cannot start.
    const pausedGroupId = chainPause?.loopGroupId;
    const hasPending = queue.some((item) =>
      item.status === "pending" &&
      claimable(item, modelLoaded) &&
      !(pausedGroupId !== undefined && item.loopGroupId === pausedGroupId));

    if (hasPending && currentItem === null && !busyRef.current) {
      void process();
    }
  }, [queue, currentItem, process, modelLoaded, chainPause]);

  return null;
}
