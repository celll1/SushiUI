import { saveTempImage, deleteTempImageRef } from "./tempImageStorage";
import { roundFloat } from "./numberUtils";
import type { AudioTimeRange } from "./audioWaveform";
import { type PendingMediaSlot, type PendingVideoInfo, deliverPendingMedia } from "./mediaTransfer";

/**
 * Common parameters that can be sent between panels
 */
interface BaseSendParams {
  prompt: string;
  negative_prompt?: string;
  steps?: number;
  cfg_scale?: number;
  sampler?: string;
  schedule_type?: string;
  seed?: number;
  ancestral_seed?: number;
  width?: number;
  height?: number;
  // Advanced CFG parameters
  cfg_schedule_type?: string;
  cfg_schedule_min?: number;
  cfg_schedule_max?: number;
  cfg_schedule_power?: number;
  cfg_rescale_snr_alpha?: number;
  dynamic_threshold_percentile?: number;
  dynamic_threshold_mimic_scale?: number;
  // NAG parameters
  nag_enable?: boolean;
  nag_scale?: number;
  nag_tau?: number;
  nag_alpha?: number;
  nag_sigma_end?: number;
  nag_negative_prompt?: string;
  // Attention processor type
  attention_type?: string;
  attention_impl?: string;
  attention_method?: string;
  h3_attention_temporal_radius?: number;
  h3_attention_spatial_radius?: number;
}

/**
 * Extended parameters with denoising strength for img2img/inpaint
 */
interface ExtendedSendParams extends BaseSendParams {
  denoising_strength?: number;
}

/**
 * Sends prompt and/or parameters to target panel's localStorage
 *
 * @param sourceParams - Source parameters to send
 * @param targetStorageKey - Target panel's localStorage key
 * @param options - Options for what to send
 */
export function sendToPanel(
  sourceParams: ExtendedSendParams,
  targetStorageKey: string,
  options: {
    sendPrompt?: boolean;
    sendParameters?: boolean;
    includeDenoising?: boolean;
    dispatchEvent?: string;
  } = {}
): void {
  const {
    sendPrompt = true,
    sendParameters = true,
    includeDenoising = false,
    dispatchEvent
  } = options;

  const targetParams = JSON.parse(localStorage.getItem(targetStorageKey) || "{}");

  if (sendPrompt) {
    targetParams.prompt = sourceParams.prompt;
    targetParams.negative_prompt = sourceParams.negative_prompt;
  }

  if (sendParameters) {
    targetParams.steps = sourceParams.steps;
    targetParams.cfg_scale = sourceParams.cfg_scale !== undefined ? roundFloat(sourceParams.cfg_scale, 2) : sourceParams.cfg_scale;
    targetParams.sampler = sourceParams.sampler;
    targetParams.schedule_type = sourceParams.schedule_type;
    targetParams.seed = sourceParams.seed;
    targetParams.ancestral_seed = sourceParams.ancestral_seed;
    targetParams.width = sourceParams.width;
    targetParams.height = sourceParams.height;

    if (sourceParams.cfg_schedule_type !== undefined) {
      targetParams.cfg_schedule_type = sourceParams.cfg_schedule_type;
    }
    if (sourceParams.cfg_schedule_min !== undefined) {
      targetParams.cfg_schedule_min = sourceParams.cfg_schedule_min;
    }
    if (sourceParams.cfg_schedule_max !== undefined) {
      targetParams.cfg_schedule_max = sourceParams.cfg_schedule_max;
    }
    if (sourceParams.cfg_schedule_power !== undefined) {
      targetParams.cfg_schedule_power = sourceParams.cfg_schedule_power;
    }
    if (sourceParams.cfg_rescale_snr_alpha !== undefined) {
      targetParams.cfg_rescale_snr_alpha = sourceParams.cfg_rescale_snr_alpha;
    }
    if (sourceParams.dynamic_threshold_percentile !== undefined) {
      targetParams.dynamic_threshold_percentile = sourceParams.dynamic_threshold_percentile;
    }
    if (sourceParams.dynamic_threshold_mimic_scale !== undefined) {
      targetParams.dynamic_threshold_mimic_scale = sourceParams.dynamic_threshold_mimic_scale;
    }

    if (sourceParams.nag_enable !== undefined) {
      targetParams.nag_enable = sourceParams.nag_enable;
    }
    if (sourceParams.nag_scale !== undefined) {
      targetParams.nag_scale = sourceParams.nag_scale;
    }
    if (sourceParams.nag_tau !== undefined) {
      targetParams.nag_tau = sourceParams.nag_tau;
    }
    if (sourceParams.nag_alpha !== undefined) {
      targetParams.nag_alpha = sourceParams.nag_alpha;
    }
    if (sourceParams.nag_sigma_end !== undefined) {
      targetParams.nag_sigma_end = sourceParams.nag_sigma_end;
    }
    if (sourceParams.nag_negative_prompt !== undefined) {
      targetParams.nag_negative_prompt = sourceParams.nag_negative_prompt;
    }

    if (sourceParams.attention_type !== undefined) {
      targetParams.attention_type = sourceParams.attention_type;
    }
    if (sourceParams.attention_impl !== undefined) {
      targetParams.attention_impl = sourceParams.attention_impl;
    }
    if (sourceParams.attention_method !== undefined) {
      targetParams.attention_method = sourceParams.attention_method;
    }
    if (sourceParams.h3_attention_temporal_radius !== undefined) {
      targetParams.h3_attention_temporal_radius = sourceParams.h3_attention_temporal_radius;
    }
    if (sourceParams.h3_attention_spatial_radius !== undefined) {
      targetParams.h3_attention_spatial_radius = sourceParams.h3_attention_spatial_radius;
    }

    if (includeDenoising && sourceParams.denoising_strength !== undefined) {
      targetParams.denoising_strength = roundFloat(sourceParams.denoising_strength, 2);
    }
  }

  if (sendPrompt || sendParameters) {
    localStorage.setItem(targetStorageKey, JSON.stringify(targetParams));

    if (dispatchEvent) {
      window.dispatchEvent(new Event(dispatchEvent));
    }
  }
}

function readBlobAsDataUrl(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onloadend = () => resolve(reader.result as string);
    reader.onerror = reject;
    reader.readAsDataURL(blob);
  });
}

async function fetchImageAsDataUrl(imageUrl: string): Promise<string> {
  const response = await fetch(imageUrl);
  return readBlobAsDataUrl(await response.blob());
}

async function storePanelImage(
  base64Image: string,
  storageKey: string,
  eventName: string,
  options: { deletePrevious?: boolean; removeKeys?: string[] } = {},
): Promise<void> {
  if (options.deletePrevious) {
    const oldRef = localStorage.getItem(storageKey);
    if (oldRef) await deleteTempImageRef(oldRef);
  }
  const ref = await saveTempImage(base64Image);
  localStorage.setItem(storageKey, ref);
  for (const key of options.removeKeys ?? []) localStorage.removeItem(key);
  window.dispatchEvent(new Event(eventName));
}

/**
 * Sends image to img2img panel
 */
export async function sendImageToImg2Img(
  imageUrl: string,
  storageKey: string = "img2img_input_image"
): Promise<void> {
  const base64Image = await fetchImageAsDataUrl(imageUrl);
  await storePanelImage(base64Image, storageKey, "img2img_input_updated", {
    deletePrevious: true,
  });
}

/**
 * Sends image to inpaint panel (clears mask)
 */
export async function sendImageToInpaint(
  imageUrl: string,
  inputStorageKey: string = "inpaint_input_image",
  maskStorageKey: string = "inpaint_mask_image"
): Promise<void> {
  const base64Image = await fetchImageAsDataUrl(imageUrl);
  await storePanelImage(base64Image, inputStorageKey, "inpaint_input_updated", {
    removeKeys: [maskStorageKey],
  });
}

/**
 * Sends image to outpaint panel (no mask -- outpaint builds its own canvas +
 * mask server-side from the placement fields).
 */
export async function sendImageToOutpaint(
  imageUrl: string,
  storageKey: string = "outpaint_input_image"
): Promise<void> {
  const base64Image = await fetchImageAsDataUrl(imageUrl);
  await storePanelImage(base64Image, storageKey, "outpaint_input_updated", {
    deletePrevious: true,
  });
}

/**
 * Sends base64 image to outpaint panel (no fetching needed)
 */
export async function sendBase64ImageToOutpaint(
  base64Image: string,
  storageKey: string = "outpaint_input_image"
): Promise<void> {
  await storePanelImage(base64Image, storageKey, "outpaint_input_updated");
}

/**
 * Sends base64 image to img2img panel (no fetching needed)
 */
export async function sendBase64ImageToImg2Img(
  base64Image: string,
  storageKey: string = "img2img_input_image"
): Promise<void> {
  await storePanelImage(base64Image, storageKey, "img2img_input_updated");
}

/**
 * Sends base64 image from txt2img to inpaint (no fetching needed)
 */
export async function sendBase64ImageToInpaint(
  base64Image: string,
  inputStorageKey: string = "inpaint_input_image",
  maskStorageKey: string = "inpaint_mask_image"
): Promise<void> {
  await storePanelImage(base64Image, inputStorageKey, "inpaint_input_updated", {
    removeKeys: [maskStorageKey],
  });
}

/**
 * Sends image to upscale panel
 */
export async function sendImageToUpscale(
  imageUrl: string,
  storageKey: string = "upscale_input_image"
): Promise<void> {
  const base64Image = await fetchImageAsDataUrl(imageUrl);
  await storePanelImage(base64Image, storageKey, "upscale_input_updated", {
    deletePrevious: true,
  });
}

/**
 * Sends base64 image to upscale panel (no fetching needed)
 */
export async function sendBase64ImageToUpscale(
  base64Image: string,
  storageKey: string = "upscale_input_image"
): Promise<void> {
  await storePanelImage(base64Image, storageKey, "upscale_input_updated");
}

/**
 * Sends image to img2vid panel (keyframe). P3b gallery frame-grab targets this.
 */
export async function sendImageToImg2Vid(
  imageUrl: string,
  storageKey: string = "img2vid_input_image"
): Promise<void> {
  const base64Image = await fetchImageAsDataUrl(imageUrl);
  await storePanelImage(base64Image, storageKey, "img2vid_input_updated", {
    deletePrevious: true,
  });
}

/**
 * Sends base64 image to img2vid panel (no fetching needed)
 */
export async function sendBase64ImageToImg2Vid(
  base64Image: string,
  storageKey: string = "img2vid_input_image"
): Promise<void> {
  await storePanelImage(base64Image, storageKey, "img2vid_input_updated");
}

/**
 * Fetches a URL (e.g. `/outputs/<filename>` or a blob: URL) and materializes
 * it as a File. Video/audio results are too large for the base64 +
 * localStorage transport used by images, so the video/audio send-to helpers
 * below just hand off the URL string; the receiving panel calls this to get
 * a real File for its videoFile/audioFile/referenceAudioFile state (queue
 * items require a File, not a URL).
 */
export async function fetchUrlToFile(url: string, filename?: string): Promise<File> {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to fetch media (${response.status} ${response.statusText})`);
  }
  const blob = await response.blob();
  const name = filename || url.split("/").pop()?.split("?")[0] || "file";
  return new File([blob], name, { type: blob.type });
}

export interface VideoSendOptions {
  galleryId?: number | null;
  intent?: string;
  /** Seconds of `video.frames`. */
  range?: AudioTimeRange | null;
  params?: Record<string, unknown>;
  video?: PendingVideoInfo | null;
}

function deliverVideo(slot: "inpaint.video" | "outpaint.video", url: string, options: VideoSendOptions): Promise<void> {
  return deliverPendingMedia({
    slot, kind: "video", url, galleryId: options.galleryId ?? null, range: options.range ?? null, point: null,
    intent: options.intent ?? "input", arch: null, params: options.params ?? {}, lyrics: null, video: options.video ?? null,
  });
}

/**
 * A playable clip to Outpaint's outpaint_vid input, read on Outpaint's mount if it is not mounted now.
 * Rejects when the send could not be queued.
 */
export function sendVideoToOutpaint(videoUrl: string, options: VideoSendOptions = {}): Promise<void> {
  return deliverVideo("outpaint.video", videoUrl, options);
}

/** A playable clip to Inpaint's temporal-inpaint input; see sendVideoToOutpaint. */
export function sendVideoToInpaint(videoUrl: string, options: VideoSendOptions = {}): Promise<void> {
  return deliverVideo("inpaint.video", videoUrl, options);
}

interface WholeMediaSendOptions {
  galleryId?: number | null;
  lyrics?: string | null;
}

async function deliverWholeMedia(slot: PendingMediaSlot, kind: "audio" | "video", url: string, options: WholeMediaSendOptions): Promise<void> {
  try {
    await deliverPendingMedia({
      slot, kind, url, galleryId: options.galleryId ?? null, range: null, point: null,
      intent: "input", arch: null, params: {}, lyrics: options.lyrics ?? null,
    });
  } catch (error) {
    console.error(`[sendHelpers] Failed to queue ${slot}:`, error);
  }
}

/** Whole clip to Outpaint's outpaint_aud input; read on Outpaint's mount if it is not mounted now. */
export function sendAudioToOutpaint(audioUrl: string, options: WholeMediaSendOptions = {}): Promise<void> {
  return deliverWholeMedia("outpaint.audio", "audio", audioUrl, options);
}

/** Whole clip to Img2Img's aud2aud reference input; read on Img2Img's mount if it is not mounted now. */
export function sendAudioToImg2Img(audioUrl: string, options: WholeMediaSendOptions = {}): Promise<void> {
  return deliverWholeMedia("img2img.audio", "audio", audioUrl, options);
}

/**
 * Appends a video to the MiniMax-H3 ref2va reference track (`h3References.videos`)
 * of `target` -- whole-clip conditioning, not a placement anchor.
 */
export function sendVideoToReference(videoUrl: string, target: "txt2img" | "img2img" = "txt2img"): Promise<void> {
  return deliverWholeMedia(`${target}.reference_video`, "video", videoUrl, {});
}
