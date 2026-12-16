import { generationRequestConfig, noteGenerationCancellation, assertGenerationRequestCurrent, type GenerationRequestOptions } from "./generationIdentity";
import { resolveImageAttention, appendImageOptimizationFlags, appendImagePartitions,
  appendImageCompileSelection, appendImageFlattenSelection, appendImageComponentSelection,
  selectImageParameters, pruneImageForm } from "./imageGenerationTransport";
import { appendMossImageOptions } from "./mossImageOptions";
import { appendGenerationScalar, appendGenerationJson, selectGenerationParameters, pruneGenerationPayload } from "./generationTransport";
import axios from "axios";

export interface CaptionerOptions {
  tag_source: "predicted" | "provided" | "merged";
  tags: string[];
  max_new_tokens: number;
  device: "cpu" | "cuda:0";
}
export interface CaptionerDefaults extends CaptionerOptions {
  save_caption_type: string;
  max_image_bytes: number;
}
export interface CaptionerStatus {
  loaded: boolean;
  path?: string;
  language?: string;
  max_new_tokens?: number;
  max_num_patches?: number;
  tagger_weights_hash?: string;
}
export interface CaptionerPreview {
  caption: string;
  image_hash: string;
  model_identity: string;
  dataset_id?: number;
  item_id?: number;
  dataset_revision?: number;
  run_id?: string;
  checkpoint?: string;
  termination: "eos" | "length_limit";
  token_count: number;
  warnings: string[];
  used_tags: Array<{name: string; source: "predicted" | "provided"; score: number | null; score_calibrated: boolean}>;
  timings_ms: Record<string, number>;
}
export const getCaptionerDefaults = async (): Promise<CaptionerDefaults> =>
  (await api.get("/schema/captioner-defaults")).data;
export const getCaptionerStatus = async (): Promise<CaptionerStatus> =>
  (await api.get("/captioner/status")).data;
export const loadCaptioner = async (path: string): Promise<CaptionerStatus> =>
  (await api.post("/captioner/load", {path})).data;
export const unloadCaptioner = async (): Promise<CaptionerStatus> =>
  (await api.post("/captioner/unload")).data;
export const predictCaptioner = async (image: File, requestId: string, options: CaptionerOptions): Promise<CaptionerPreview> => {
  const form = new FormData();
  form.append("image", image);
  form.append("request_id", requestId);
  form.append("tag_source", options.tag_source);
  form.append("tags", JSON.stringify(options.tags));
  form.append("max_new_tokens", String(options.max_new_tokens));
  form.append("device", options.device);
  return (await api.post("/captioner/predict", form, {headers: {"Content-Type": "multipart/form-data"}})).data;
};
export const predictCaptionerItem = async (datasetId: number, itemId: number, requestId: string, options: CaptionerOptions): Promise<CaptionerPreview> =>
  (await api.post("/captioner/predict-item", {...options, dataset_id: datasetId, item_id: itemId, request_id: requestId})).data;
export const cancelCaptionerRequest = async (requestId: string): Promise<void> => {
  await api.post(`/captioner/requests/${requestId}/cancel`);
};
export const saveCaptionerPreview = async (preview: CaptionerPreview, captionType: string): Promise<{dataset_revision: number; caption_id: number}> => {
  if (preview.dataset_id === undefined || preview.item_id === undefined || preview.dataset_revision === undefined) {
    throw new Error("Dataset preview is required for caption persistence");
  }
  return (await api.post("/captioner/save", {dataset_id: preview.dataset_id, item_id: preview.item_id,
    dataset_revision: preview.dataset_revision, image_hash: preview.image_hash, caption: preview.caption,
    caption_type: captionType})).data;
};

export interface CaptionerTrainingConfig {
  device: "cpu" | "cuda:0";
  max_num_patches: number;
  allowed_categories: string[];
  max_concepts: number;
  hidden_dim: number;
  heads: number;
  layers: number;
  ffn_dim: number;
  visual_queries: number;
  max_length: number;
  dropout: number;
  vocab_size: number;
  tokenizer_min_frequency: number;
  learning_rate: number;
  weight_decay: number;
  warmup_ratio: number;
  epochs: number;
  batch_size: number;
  label_smoothing: number;
  max_grad_norm: number;
  seed: number;
  val_ratio: number;
  test_ratio: number;
  near_duplicate_distance: number;
  concept_dropout: number;
  all_concept_dropout: number;
  source_weights: {predicted: number; provided: number; merged: number};
  cache_max_gb: number;
  save_every_steps: number;
  use_tag_aliases: boolean;
  language: string;
}
export interface CaptionerRunDefaults {
  run_name: string;
  output_dir: string | null;
  vision_encoder_path: string;
  lora_rank: number;
  lora_alpha: number;
  resume: boolean;
  checkpoint: string;
  after_id: number;
  event_limit: number;
}
export interface CaptionerTaggerConfig {
  checkpoint_path: string;
  vocab_path: string;
  vision_encoder_path: string;
  lora_rank: number;
  lora_alpha: number;
}
export interface CaptionerDatasetConfig {
  dataset_id: number;
  input_tag_caption_types: string[];
  target_caption_types: string[];
  filters: {item_ids?: number[]; min_width?: number; min_height?: number};
}
export interface CaptionerRunCreateRequest {
  run_name: string;
  output_dir: string | null;
  tagger: CaptionerTaggerConfig;
  dataset_configs: CaptionerDatasetConfig[];
  config: CaptionerTrainingConfig;
}
export interface CaptionerTrainingRun extends Omit<CaptionerRunCreateRequest, "output_dir"> {
  run_id: string;
  output_dir: string;
  status: "pending" | "starting" | "running" | "stopping" | "stopped" | "completed" | "failed" | "interrupted";
  progress: Record<string, unknown>;
  checkpoints: string[];
  resume_seq: number;
  error: string | null;
  alias_count: number;
  created_at: string | null;
  updated_at: string | null;
}
export interface CaptionerTrainingEvent {
  id: number;
  run_id: string;
  resume_seq: number;
  payload: Record<string, unknown>;
  timestamp: string;
}
export const getCaptionerTrainingDefaults = async (): Promise<CaptionerTrainingConfig> =>
  (await api.get("/schema/captioner-training-defaults")).data;
export const getCaptionerRunDefaults = async (): Promise<CaptionerRunDefaults> =>
  (await api.get("/schema/captioner-run-defaults")).data;
export const listCaptionerRuns = async (): Promise<{runs: CaptionerTrainingRun[]}> =>
  (await api.get("/captioner-training/runs")).data;
export const getCaptionerRun = async (runId: string): Promise<CaptionerTrainingRun> =>
  (await api.get(`/captioner-training/runs/${runId}`)).data;
export const createCaptionerRun = async (request: CaptionerRunCreateRequest): Promise<CaptionerTrainingRun> =>
  (await api.post("/captioner-training/runs", request)).data;
export const startCaptionerRun = async (runId: string, resume: boolean, checkpoint: string): Promise<CaptionerTrainingRun> =>
  (await api.post(`/captioner-training/runs/${runId}/start`, {resume, checkpoint})).data;
export const stopCaptionerRun = async (runId: string): Promise<CaptionerTrainingRun> =>
  (await api.post(`/captioner-training/runs/${runId}/stop`)).data;
export const getCaptionerRunEvents = async (runId: string, afterId: number, limit: number): Promise<{events: CaptionerTrainingEvent[]}> =>
  (await api.get(`/captioner-training/runs/${runId}/events`, {params: {after_id: afterId, limit}})).data;
export const exportCaptionerRun = async (runId: string, checkpoint: string): Promise<{path: string}> =>
  (await api.post(`/captioner-training/runs/${runId}/export`, {checkpoint})).data;
export const sampleCaptionerRun = async (runId: string, checkpoint: string, datasetId: number,
  itemId: number, requestId: string, options: CaptionerOptions): Promise<CaptionerPreview> =>
  (await api.post(`/captioner-training/runs/${runId}/sample`, {checkpoint, dataset_id: datasetId,
    item_id: itemId, request_id: requestId, ...options})).data;

export interface CaptionerBatchDefaults {retry_failed: boolean; offset: number; limit: number; max_items: number}
export interface CaptionerBatch {
  job_id: string;
  dataset_id: number;
  bundle_path: string;
  manifest_hash: string;
  options: CaptionerOptions;
  status: "pending" | "running" | "stopping" | "stopped" | "completed" | "failed" | "interrupted";
  counts: Record<string, number>;
  total: number;
  error: string | null;
  error_code: string | null;
  created_at: string;
  updated_at: string;
}
export interface CaptionerBatchItem {
  item_id: number;
  position: number;
  status: "pending" | "running" | "completed" | "failed";
  attempts: number;
  preview: CaptionerPreview | null;
  error: string | null;
  error_code: string | null;
  saved: {caption_id: number; caption: string; caption_type: string; dataset_revision: number} | null;
  pending_save: boolean;
  reviewed_caption: string | null;
  reviewed_caption_type: string | null;
}
export const getCaptionerBatchDefaults = async (): Promise<CaptionerBatchDefaults> =>
  (await api.get("/schema/captioner-batch-defaults")).data;
export const listCaptionerBatches = async (): Promise<{batches: CaptionerBatch[]}> =>
  (await api.get("/captioner/batches")).data;
export const getCaptionerBatch = async (jobId: string): Promise<CaptionerBatch> =>
  (await api.get(`/captioner/batches/${jobId}`)).data;
export const createCaptionerBatch = async (request: CaptionerOptions & {bundle_path: string; dataset_id: number; item_ids: number[]}): Promise<CaptionerBatch> =>
  (await api.post("/captioner/batches", request)).data;
export const startCaptionerBatch = async (jobId: string, retryFailed: boolean): Promise<CaptionerBatch> =>
  (await api.post(`/captioner/batches/${jobId}/start`, {retry_failed: retryFailed})).data;
export const stopCaptionerBatch = async (jobId: string): Promise<CaptionerBatch> =>
  (await api.post(`/captioner/batches/${jobId}/stop`)).data;
export const getCaptionerBatchResults = async (jobId: string, offset: number, limit: number): Promise<{items: CaptionerBatchItem[]; offset: number; total: number}> =>
  (await api.get(`/captioner/batches/${jobId}/results`, {params: {offset, limit}})).data;
export const saveCaptionerBatchItem = async (jobId: string, itemId: number, preview: CaptionerPreview,
  caption: string, captionType: string): Promise<{caption_id: number; dataset_revision: number}> => {
  if (preview.dataset_revision === undefined) throw new Error("Batch preview revision is missing");
  return (await api.post(`/captioner/batches/${jobId}/items/${itemId}/save`, {caption, caption_type: captionType,
    dataset_revision: preview.dataset_revision, image_hash: preview.image_hash})).data;
};
import { wsClient } from "./websocket";
import { resolveSparseAttention, resolveGlobalAttentionImpl, resolveGlobalAttentionMethod, resolveGlobalAttentionType } from "./attentionSettings";
import { trainingFeatureUnsupportedReason } from "./trainingCapabilities";
import type { TrainingFeatureAdvisory, TrainingFeatureRefusal, TrainingRequiredValue } from "./trainingCapabilities";
export type { TrainingFeatureAdvisory, TrainingFeatureRefusal, TrainingRequiredValue } from "./trainingCapabilities";

const api = axios.create({
  baseURL: "/api/v1",
  headers: {
    "Content-Type": "application/json",
  },
  // Default timeout for ordinary (non-generation) requests. Generation
  // endpoints call postGenerationRequest() below instead, which is not
  // bound to a fixed ceiling.
  timeout: 600000, // 10 minutes in milliseconds
});

api.interceptors.request.use(
  (config) => {
    const token = sessionStorage.getItem("auth_token");
    if (token) {
      config.headers.Authorization = `Bearer ${token}`;
    }
    return config;
  },
  (error) => {
    return Promise.reject(error);
  }
);

api.interceptors.response.use(
  (response) => response,
  (error) => {
    if (error.response?.status === 401) {
      // Token is invalid or expired
      sessionStorage.removeItem("auth_token");
      // Only redirect if not already on login page
      if (typeof window !== "undefined" && !window.location.pathname.includes("/login")) {
        window.location.href = "/login";
      }
    }
    return Promise.reject(error);
  }
);

// ---------------------------------------------------------------------------
// Generation request dispatch: no fixed timeout ceiling
// ---------------------------------------------------------------------------
// A generation's wall-clock time scales with frames/steps/resolution (a
// video run can legitimately take >10 minutes), so a fixed axios timeout
// eventually reports a request as "failed" while the backend is still
// working -- and by then it usually finishes and saves anyway. Instead,
// while the SSE progress channel (websocket.ts) is open, we let the request
// run as long as that channel keeps proving the backend process is alive
// (its 30s "ping" heartbeat continues even through phases, like VAE decode,
// that emit no per-step "progress" message) and only abort if the channel
// itself goes stale or drops. If the channel was never connected in the
// first place, there's no liveness evidence to lean on, so we fall back to
// the previous fixed ceiling.
const GENERATION_NO_CHANNEL_TIMEOUT_MS = 600000;
const GENERATION_STALL_TIMEOUT_MS = 90000; // 3x the server's 30s ping cadence

/** Thrown when the SSE progress channel goes stale mid-generation. Distinct
 *  from a real backend failure (4xx/5xx REST response): the backend may
 *  still be running and will save its result to the gallery when it
 *  finishes -- the client just lost its ability to keep waiting for it. */
export class GenerationStalledError extends Error {
  code = "SUSHIUI_GENERATION_STALLED";
  constructor() {
    super(
      "Lost contact with the server's progress channel mid-generation. " +
      "The backend may still be running and will save its result to the " +
      "gallery if it finishes -- check there before retrying."
    );
    this.name = "GenerationStalledError";
  }
}

/** True for the stall abort thrown by postGenerationRequest() -- callers use
 *  this to show "lost contact, may still finish" instead of "generation
 *  failed" for what is not necessarily a real failure. */
export function isGenerationStalledError(error: any): boolean {
  return error?.code === "SUSHIUI_GENERATION_STALLED";
}

/** True for the 500 the Next dev proxy SYNTHESIZES when it severs the upstream
 *  socket mid-generation -- not a backend failure.
 *
 *  When the dev server's http-proxy aborts the connection to the backend it
 *  answers the browser itself with `res.statusCode = 500; res.end("Internal
 *  Server Error")` (node_modules/next/dist/server/lib/router-utils/proxy-request.js).
 *  The backend never sees this: it keeps generating, keeps emitting progress on
 *  the SSE channel, and saves its result on completion -- so reporting it to
 *  the user as "generation failed" is wrong.
 *
 *  The signature is unambiguous because SushiUI's own 500s never look like
 *  this: every backend error goes through generic_error_handler
 *  (backend/api/error_handlers.py:177), which returns a JSON ErrorResponse
 *  object.  A 500 whose body is the bare STRING "Internal Server Error" can
 *  therefore only have been written by the proxy. */
function isProxySynthesized500(error: any): boolean {
  return (
    error?.response?.status === 500 &&
    typeof error?.response?.data === "string" &&
    error.response.data.trim() === "Internal Server Error"
  );
}

async function postGenerationRequest<T = any>(url: string, data: any, config: any = {}, requestOptions?: GenerationRequestOptions) {
  config = generationRequestConfig(config, requestOptions);
  if (typeof window === "undefined" || !wsClient.isConnected()) {
    return api.post<T>(url, data, { ...config, timeout: GENERATION_NO_CHANNEL_TIMEOUT_MS });
  }

  const controller = new AbortController();
  // Judge staleness by message age alone, not live readyState: the client
  // auto-reconnects a dropped SSE connection after 3s (see websocket.ts), so
  // treating a momentary reconnect as an instant stall would abort a
  // generation over a blip the channel already recovered from.
  const watchdog = setInterval(() => {
    if (wsClient.msSinceLastMessage() > GENERATION_STALL_TIMEOUT_MS) {
      controller.abort();
    }
  }, 5000);

  try {
    return await api.post<T>(url, data, { ...config, timeout: 0, signal: controller.signal });
  } catch (error: any) {
    if (controller.signal.aborted) {
      throw new GenerationStalledError();
    }
    if (isProxySynthesized500(error)) {
      // The dev proxy cut the socket; the backend is still working. Same user
      // situation as a stale progress channel, so report it the same way
      // instead of as a generation failure.
      console.warn(
        "[API] Dev proxy severed the request to " + url +
        " and answered 500 itself; the backend generation is unaffected and " +
        "will still save. See the dev server log for the '[proxy-abort ...]' line."
      );
      throw new GenerationStalledError();
    }
    throw error;
  } finally {
    clearInterval(watchdog);
  }
}

// Helper function to load ControlNet images from temp storage
const loadControlNetImages = async (
  controlnets: ControlNetConfig[] | undefined,
  storageKey: string
): Promise<ControlNetConfig[]> => {
  if (!controlnets || controlnets.length === 0) {
    return controlnets || [];
  }

  console.log(`[API] Loading ControlNet images from temp storage (${storageKey})...`);
  const { loadTempImage } = await import('./tempImageStorage');

  const IMAGE_STORAGE_KEY = `${storageKey}_images`;
  const stored = localStorage.getItem(IMAGE_STORAGE_KEY);
  const storedLength = stored ? stored.length : 0;
  console.log(`[API] localStorage key: ${IMAGE_STORAGE_KEY} (${storedLength} chars)`);
  const imageRefs: { [index: number]: string } = stored ? JSON.parse(stored) : {};
  console.log('[API] imageRefs count:', Object.keys(imageRefs).length);

  const loadedControlnets = await Promise.all(
    controlnets.map(async (cn, index) => {
      // If use_input_image is true, don't need to load image (backend will use input image)
      if (cn.use_input_image) {
        console.log(`[API] ControlNet ${index}: use_input_image=true, skipping image load`);
        return { ...cn, image_base64: undefined };
      }

      // If image_base64 is already set (e.g., from loop generation), use it directly
      if (cn.image_base64) {
        console.log(`[API] ControlNet ${index}: image_base64 already set (length: ${cn.image_base64.length}), skipping localStorage load`);
        return cn;
      }

      const imageRef = imageRefs[index];
      console.log(`[API] ControlNet ${index}: imageRef = ${imageRef ? 'exists' : 'none'}`);
      if (imageRef) {
        const imageData = await loadTempImage(imageRef);
        const imageDataLength = imageData?.length || 0;
        console.log(`[API] ControlNet ${index}: loaded image data (${imageDataLength} chars)`);
        const base64Data = imageData.startsWith('data:')
          ? imageData.split(',')[1]
          : imageData;
        const base64Length = base64Data?.length || 0;
        console.log(`[API] ControlNet ${index}: base64 (${base64Length} chars)`);
        return {
          ...cn,
          image_base64: base64Data,
        };
      }
      console.log(`[API] ControlNet ${index}: No imageRef, using fallback`);
      return {
        ...cn,
        image_base64: cn.image_base64,
      };
    })
  );

  console.log('[API] Final controlnets:', loadedControlnets.map((cn, i) => ({
    index: i,
    has_image: !!cn.image_base64,
    length: cn.image_base64?.length
  })));

  return loadedControlnets;
};

// What was taken from a MiniMax-H3 overlay checkpoint, minus the file identities.
export interface MiniMaxH3HybridRecipe {
  preset: "block_range_adaln";
  block_range_start: number;
  /** Inclusive. */
  block_range_end: number;
  final_adaln_from_overlay: boolean;
}

// Which two MiniMax-H3 checkpoints the loaded DiT was merged from. File names
// only, never paths. Read `compatibility_digest`, not `model_hash`, to tell two
// hybrids apart: the hash is the BASE file's alone, so every hybrid on one base
// reports the same one here and in the gallery.
export interface MiniMaxH3HybridProvenance {
  variant: "hybrid";
  base_variant: string | null;
  overlay_variant: string | null;
  base_file: string;
  overlay_file: string;
  hybrid_recipe: MiniMaxH3HybridRecipe;
  compatibility_digest: string;
  quantization_format?: string;
  overlay_key_count?: number;
}

export interface MingGlobalSummaryInfo {
  parameters: number; storage_bytes: number; loaded_in_model: boolean;
  metadata: { schema_version: 1; algorithm: "ming_partition_global"; latent_channels: number;
    hidden_dim: number; rank: number; summary_tokens: number; target_patch_size: 2; coordinate_axes: string[] };
}

export interface PortableTextEncoderReference {
  schema_version: 1;
  component: "text_encoder";
  te_type: string;
  format: "single_file" | "hf_directory";
  sha256: string;
  size: number;
  source?: { repo_id: string; revision: string; path: string };
}

export interface ModelInfo {
  generation_parameter_architectures?: Record<"image" | "video" | "audio", Record<string, string[]>>;
  image_parameter_architectures?: Record<string, string[]>;
  anima_partition_geometry?: { pixel_token_stride: number; grid_multiple: number; minimum_halo_tokens: number;
    token_multiplier: number; global_adapter: boolean; execution?: "local" | "stagewise_v1" };
  partition_pixel_stride?: number;
  partition_conditioning?: { supported: boolean; controlnet: boolean; reference_guide: boolean; style_transfer: boolean; lllite?: boolean };
  text_encoder_reference?: PortableTextEncoderReference | null;
  text_encoder_file?: string | null;
  generation_dimension_multiples?: { width: number; height: number };
  generation_block_swap_max?: number;
  generation_style_block_max?: number;
  loaded_video_constraints?: VideoConstraints;
  source_type: string;
  source: string;
  type: "iris_3b" | "moss_image" | "sd15" | "sdxl" | "zimage" | "flux2" | "anima" | "lens" | "ideogram4" | "minit2i" | "krea2" | "qwen_image_21" | "ming_image_01" | "sensenova" | "ltx2" | "acestep" | "minimax_h3" | "minimax_music3" | "yue2" | "ace_music";
  is_v_prediction: boolean;
  generation_available?: boolean;
  profile?: "generation_edit" | "layer_decompose";
  ming_partition_global?: MingGlobalSummaryInfo | null;
  component_parameter_counts?: Record<string, {
    parameters: number; trainable_parameters: number; logical_parameter_bytes: number;
    bytes_by_dtype: Record<string, number>; logical_bytes_by_device: Record<string, number>;
  }>;
  main_blocks?: number;
  noise_refiner_blocks?: number;
  context_refiner_blocks?: number;
  total_loaded_parameters?: number;
  trainable_parameters?: number;
  conditioner_cacheable?: boolean;
  serialized_storage?: Record<string, {tensor_count: number; tensor_elements: number; storage_bytes: number; bytes_by_dtype: Record<string, number>}>;
  dit_rewiring_spec?: DiTRewiringSpec | null;
  dit_rewiring_parameter_counts?: DiTRewiringParameterCounts | null;
  dit_rewiring_token_stride?: number;
  dit_rewiring_temporal_geometry?: DiTRewiringTemporalGeometry;
  dit_rewiring_video_geometry?: DiTRewiringVideoGeometry;
  model_hash: string;
  // Model-list entry fields (from GET /models)
  name?: string;
  path?: string;
  architecture?: string;
  vae_type?: string;  // MiniT2I: "none" (pixel) | "sdxl" | "flux1" (latent)
  // Latent channels the loaded model runs with (GET /models/current). The
  // architecture's own count unless the checkpoint declares a swapped VAE.
  latent_channels?: number | null;
  packed_latent_channels?: number;
  latent_pixel_stride?: number;
  // The four below are present only when the loaded checkpoint declares a VAE
  // that is not the architecture's own. struct_native answers "same latent
  // shape", identity_native "same VAE weights": a fine-tuned copy of the
  // native VAE is struct_native=true, identity_native=false.
  vae_struct_native?: boolean;
  vae_identity_native?: boolean;
  vae_provenance?: string | null;
  vae_hash?: string | null;
  // SenseNova only: pixel width of one generation token, which the canvas must
  // be a multiple of. 32 in pixel space; 4 * vae_scale_factor once the
  // checkpoint declares a VAE. Absent for every other architecture.
  token_pixel_width?: number | null;
  // MiniMax-H3: "fl2va" | "ref2va" for a single checkpoint, "hybrid" for a
  // merged pair. Only a hybrid carries the three provenance fields after it.
  variant?: string | null;
  // Qwen-Image 2.1 component formats ("bf16" or "int8_convrot").
  transformer_variant?: string | null;
  text_encoder_variant?: string | null;
  base_variant?: string | null;
  overlay_variant?: string | null;
  hybrid?: MiniMaxH3HybridProvenance | null;
}

export type ComponentSlotId = "text_encoder" | "vision_encoder" | "backbone" | "vae" | "audio_vae";
export type ComponentOrigin = "embedded_checkpoint" | "model_tree" | "architecture_default" | "selected_external" | "unused" | "unavailable";

export interface ComponentCandidate {
  candidate_id: string;
  slot: ComponentSlotId;
  kind: "text_encoder" | "vision_encoder" | "transformer" | "unet" | "vae" | "audio_vae";
  display_name: string;
  origin: ComponentOrigin;
  path_display?: string | null;
  container_size_bytes?: number | null;
  estimated_component_size_bytes?: number | null;
  compatibility: "compatible" | "unknown" | "incompatible";
  compatibility_reason?: string | null;
  switchable: boolean;
  switch_reason?: string | null;
  is_current: boolean;
  load_strategy: "none" | "standalone" | "embedded_extract" | "architecture_resolved" | "unsupported";
  variant?: string | null;
  // MiniMax-H3 text encoders: a converted small encoder conditions only through
  // the trained projection named here. `agreement` is recorded for that exact
  // (encoder, projection) pair, so it is never carried over to another one.
  requires_projection?: boolean;
  projection?: string | null;
  // Every projection declaring this encoder's width. With more than one usable
  // entry the backend refuses to choose, so the switch must name one.
  projection_candidates?: MiniMaxH3ProjectionCandidate[];
  agreement?: MiniMaxH3TeAgreement | null;
}

export interface EffectiveComponent {
  candidate_id: string;
  slot: ComponentSlotId;
  kind: string;
  display_name: string;
  origin: ComponentOrigin;
  residency: "resident" | "configured" | "unloaded" | "unavailable";
  embedded: boolean;
  path_display?: string | null;
  container_size_bytes?: number | null;
}

export interface ComponentSlotState {
  slot: ComponentSlotId;
  visible: boolean;
  current: EffectiveComponent | null;
  runtime_override: EffectiveComponent | null;
  switchable: boolean;
  reason?: string | null;
  candidates: ComponentCandidate[];
}

export interface CurrentComponentsResponse {
  loaded: boolean;
  model_revision: number;
  component_revision: number;
  health: "ready" | "mutating" | "degraded" | "unloaded";
  architecture: string | null;
  operation?: Record<string, unknown> | null;
  slots: ComponentSlotState[];
}

// The family a checkpoint IS, per core/adapters/codec.py. "unknown" is
// reported rather than guessed as "lora", and is not an error: the file is
// still listed and still applied.
export type AdapterFamily = "lora" | "loha" | "lokr" | "dora" | "doha" | "dokr";
export type DetectedAdapterType = AdapterFamily | "unknown";
// What a request may assert on a loras[] item. "auto" detects; any other
// value must match the file (400 "lora_adapter_type_mismatch") and never
// converts it.
export type AdapterTypeAssertion = "auto" | AdapterFamily;
export const ADAPTER_TYPE_AUTO = "auto";

export interface LoRAConfig {
  path: string;
  strength: number;
  apply_to_text_encoder: boolean;
  apply_to_unet: boolean;
  unet_layer_weights: {
    [layerName: string]: number;
  };
  step_range: [number, number];
  // Optional: omitted means "auto" server-side (backend LORA_ITEM_DEFAULTS).
  adapter_type?: AdapterTypeAssertion;
}

// Architecture detected from a LoRA file's own key names at scan time
// (NOT the currently loaded model). "unknown" is a first-class value.
export type LoRAArch =
  | "sd15" | "sdxl" | "zimage" | "anima" | "lens" | "ideogram4" | "minit2i"
  | "krea2" | "qwen_image_21" | "ming_image_01" | "iris_3b" | "moss_image" | "flux2" | "ltx2" | "minimax_h3" | "acestep" | "sensenova" | "yue2"
  | "ace_music" | "unknown";

// What GET /loras reports per file, detected from the file, never from the
// loaded model.
export interface LoRAAdapterDetection {
  adapter_type: DetectedAdapterType;
  adapter_algorithm: "lora" | "loha" | "lokr" | "unknown";
  weight_decompose: boolean;
  adapter_format: "sushiui_canonical" | "lycoris_kohya" | "diffusers_peft" | "unknown";
  // "ok" = nothing in the file's own description refuses it (ordinary LoRA is
  // always ok: the engine does not validate it either); "unknown" = the algebra
  // could not be named; "invalid" = a named LyCORIS algebra whose declaration
  // is inconsistent. NEVER means "this build has not enabled that family" --
  // that is ArchCapabilities.adapter_families.
  adapter_state: "ok" | "unknown" | "invalid";
  adapter_state_reason: string | null;
  adapter_rank: number | null;
  adapter_alpha: number | null;
  // Which latent space the file was trained in, read from its own
  // `sushi.base.*` metadata; all null when the file declares none (every
  // adapter SushiUI trains does, a third-party one generally does not). A VAE
  // swap resizes only conv_in/conv_out or the patch embedder, which no adapter
  // targets, so a mismatch here is invisible to every shape-based check --
  // applying one whose base_latent_channels disagrees with the loaded model's
  // latent_channels is refused with `lora_incompatible`.
  base_latent_channels: number | null;
  base_vae_type: string | null;
  base_vae_hash: string | null;
  base_vae_struct_native: boolean | null;
  base_vae_identity_native: boolean | null;
}

export interface LoRAListEntry extends Partial<LoRAAdapterDetection> {
  name: string;
  path: string;
  arch: LoRAArch;
}

// Sampling settings a step-distillation LoRA declares itself distilled for,
// parsed only from fields the LoRA file's own safetensors metadata declares.
export interface LoRARecommendedSettings {
  num_inference_steps: number;
  fbcache_enable: boolean;
  spectrum_enable: boolean;
  source: "student_steps";
}

export interface LoRAInfo extends Partial<LoRAAdapterDetection> {
  name: string;
  path: string;
  arch?: LoRAArch;
  size: number;
  exists: boolean;
  layers: string[];
  // Only present on GET /loras/{lora_name}; null when the file's metadata
  // declares nothing recognized -- never a guessed/invented recommendation.
  recommended?: LoRARecommendedSettings | null;
  partition_guidance?: {
    halo_tokens: number;
    halo_pixels: number;
    training_halo_tokens: number | null;
    source: "file_metadata" | "sushiui_default";
  } | null;
}

export interface ControlNetPreprocessorParams {
  low_threshold?: number;
  high_threshold?: number;
  down_sampling_rate?: number;
  sharpness?: number;
  kernel_size?: number;
  blur_strength?: number | null;
}

export interface ControlNetConfig {
  model_path: string;
  image_base64?: string;
  strength: number;
  start_step: number;
  end_step: number;
  layer_weights?: Record<string, number>;
  prompt?: string;
  is_lllite: boolean;
  is_reference_guide?: boolean;
  preprocessor?: string;
  enable_preprocessor: boolean;
  use_input_image?: boolean;
  preprocessor_params?: ControlNetPreprocessorParams | null;
  is_style_transfer?: boolean;
  style_transfer_type?: "style" | "character";
  style_adain_strength?: number;
  style_blocks?: string;
  style_high_scale_start?: number;
  style_high_scale_end?: number;
  style_low_scale_start?: number;
  style_low_scale_end?: number;
  style_beta?: number;
  style_value_mode?: string;
  style_value_adain_strength?: number;
  style_ref_value_mix?: number;
  style_late_release?: number;
  style_rope_offset?: number;
  style_combine_mode?: string;  // "stack" | "common_concept" — multi-reference combine mode (N-ref style transfer only)
  style_guidance_scale?: number;  // extra guidance pass strengthening style independently of cfg_scale (0/undefined = off)
}

// Per-generation quantized-GEMM path selection. One axis, not two booleans:
// whether a checkpoint's quantized Linear layers are FP8 or INT8 is fixed by
// the checkpoint format, so the caller only chooses W8A8 vs dequantized.
// `null` (or an absent field) means "do not touch the process-level setting".
export type QuantizedGemmMode = "w8a8" | "dequant" | null;

export type QwenPartitionSplit = {
  axis: "x" | "y";
  ratio: number;
  first: QwenPartitionSplit | null;
  second: QwenPartitionSplit | null;
};

export interface QwenPartitionConfig {
  version: 1;
  mode: "off" | "auto" | "manual";
  max_target_tokens: number;
  layout: QwenPartitionSplit | null;
  halo_tokens: number;
}

export interface MossImageOptions {
  fuse_qkv: boolean;
  max_sequence_length: number;
  shift: number;
  uncond_skip_layers: number[];
  slg_layers: number[];
  slg_scale: number;
  slg_start: number;
  slg_stop: number;
}

// ACE Music V1 Flash request controls (backend AUDIO_GEN_ARCH_OVERLAYS["ace_music"]).
export interface AceMusicParams {
  ace_music_auto_duration?: boolean;
  ace_music_abc?: boolean;
  ace_music_score?: string;
  ace_music_bpm?: number | null;
  ace_music_keyscale?: string;
  ace_music_timesignature?: string;
  ace_music_language?: string;
  ace_music_sampler?: "midpoint" | "ab3" | "euler16" | "euler50" | "euler";
  ace_music_steps?: number | null;
  ace_music_render_mode?: "windowed" | "whole";
  ace_music_redo?: 12 | 16 | 32;
  ace_music_loop_depth?: 1 | 2 | 3;
  ace_music_decoder_half?: boolean;
  ace_music_listening_master?: boolean;
  ace_music_penalty_window?: number;
  ace_music_end_allowance_sec?: number;
  ace_music_end_fade_sec?: number;
  ace_music_head_silence_sec?: number;
  ace_music_tail_silence_sec?: number;
  keep_models_hot?: boolean;
}

export interface GenerationParams extends AceMusicParams {
  prompt: string;
  batch_size?: number;
  developer_mode?: boolean;
  negative_prompt?: string;
  steps?: number;
  cfg_scale?: number;
  // Fixed sampling shift for Anima and SenseNova flow samplers.
  timestep_shift?: number;
  anima_effective_shift?: number;
  anima_effective_schedule_type?: string;
  // SenseNova U1.5 second CFG scale (it2i_generate reference-image editing path),
  // active only alongside cfg_scale when ref_images is supplied. Every other
  // architecture ignores it.
  img_cfg_scale?: number;
  // SenseNova U1.5 CFG-overshoot clamp applied before the Euler step; every
  // other architecture ignores it.
  cfg_norm?: "none" | "global" | "channel";
  // SenseNova U1.5 per-phase weight-half CPU eviction; every other
  // architecture ignores it.
  sensenova_mot_phase_eviction?: boolean;
  // SenseNova U1.5 per-layer prefix KV cache CPU streaming; every other
  // architecture ignores it.
  sensenova_kv_cache_streaming?: boolean;
  anima_cfg_batch?: boolean;
  anima_fuse_pointwise?: boolean;
  anima_reuse_allocator?: boolean;
  negative_attention_routing?: boolean;
  negative_attention_scale?: number;
  cross_attention_kv_cache?: boolean;
  cross_attention_kv_cache_max_mb?: number;
  qwen_image_21_kv_cache?: boolean;
  ming_image_01_layers?: number;
  moss_image_options?: Partial<MossImageOptions>;
  ming_image_01_partition?: QwenPartitionConfig | null;
  anima_partition?: QwenPartitionConfig | null;
  sd_partition?: QwenPartitionConfig | null;
  qwen_image_21_partition?: QwenPartitionConfig | null;
  sampler?: string;
  schedule_type?: string;
  seed?: number;
  ancestral_seed?: number;
  width?: number;
  height?: number;
  model?: string;
  loras?: LoRAConfig[];
  prompt_chunking_mode?: string;
  max_prompt_chunks?: number;
  controlnets?: ControlNetConfig[];
  // Dynamic CFG scheduling
  cfg_schedule_type?: string;
  cfg_schedule_min?: number;
  cfg_schedule_max?: number;
  cfg_schedule_power?: number;
  cfg_rescale_snr_alpha?: number;
  cfg_initial_update_enabled?: boolean;
  cfg_initial_update_max_rms?: number;
  cfg_initial_update_sigma_min?: number;
  cfg_guidance_interval_enabled?: boolean;
  cfg_guidance_interval_sigma_max?: number;
  // txt2img starting-noise low-frequency field (0 = off)
  initial_noise_lowfreq_strength?: number;
  initial_noise_lowfreq_grid?: number;
  // Dynamic thresholding
  dynamic_threshold_percentile?: number;
  dynamic_threshold_mimic_scale?: number;
  // NAG (Normalized Attention Guidance)
  nag_enable?: boolean;
  nag_scale?: number;
  nag_tau?: number;
  nag_alpha?: number;
  nag_sigma_end?: number;
  nag_negative_prompt?: string;
  sparse_attention?: string;
  attention_type?: string;
  attention_impl?: string;
  // SDXL micro-conditioning override (inference): original_size for time_ids.
  // Explicit w/h (0/undefined = auto), else output size * scale. crop stays (0,0).
  original_size_w?: number;
  original_size_h?: number;
  original_size_scale?: number;
  // U-Net Quantization
  unet_quantization?: string | null;
  // Text Encoder Quantization (Z-Image only)
  text_encoder_quantization?: string | null;
  // Quantized GEMM path for checkpoints whose Linear weights are ALREADY
  // weight-only quantized (ideogram4 = FP8/nf4, krea2 = FP8 or INT8,
  // anima = INT8). A different axis from unet_quantization, which quantizes an
  // unquantized model's weights at load time.
  //   null      = leave the process-level setting alone (the default)
  //   "w8a8"    = force both W8A8 GEMM paths on for this generation
  //   "dequant" = force both off (weights dequantized, normal matmul)
  // Not sent when null, so a raw caller / env opt-in is never overridden.
  quantized_gemm_mode?: QuantizedGemmMode;
  // CPU Text Encoding: run text encoder on CPU to save VRAM (slower)
  cpu_text_encoding?: boolean;
  // torch.compile optimization
  use_torch_compile?: boolean;
  vae_tiling?: boolean;
  vae_tile_threshold?: number;
  // "blend" (diffusers overlap + cross-fade) | "context" (real-context margin,
  // decoded then discarded; tiles abut exactly)
  vae_tile_mode?: string;
  // Two-pass whole-image GroupNorm statistics for a tiled decode (opt-in).
  // Decode runs twice when tiling is actually engaged; no effect on decoders
  // without GroupNorm (Qwen-family VAE used by Anima/Krea2).
  vae_tile_global_norm?: boolean;
  // Color Flatten (chroma-smoothing baked into the saved image at generation time)
  color_flatten_strength?: number;
  // In-loop background hard-flatten (detects flat background region during
  // the final denoise steps and replaces it with its solid dominant color; SD/SDXL only)
  flatten_in_loop?: boolean;
  flatten_in_loop_last_steps?: number;
  flatten_in_loop_min_region?: number;
  // Spectrum (Adaptive Spectral Feature Forecasting) acceleration
  spectrum_enable?: boolean;
  fbcache_enable?: boolean;
  fbcache_threshold?: number;
  fbcache_warmup_steps?: number;
  fbcache_cache_branch?: number;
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
  // TIPO prompt upsampling
  use_tipo?: boolean;
  tipo_config?: any;  // TIPO configuration object
  // Preview mode
  preview_predicted_x0?: boolean;  // Show predicted x0 instead of current latent in preview
  preview_decoder?: string;  // Live-preview decoder for FLUX.2-VAE models: "matrix" | "taef2"
  // Z-Image specific
  max_sequence_length?: number;
  // Block Swap (Z-Image Transformer offloading)
  enable_block_swap?: boolean;
  blocks_to_swap?: number;
  use_pinned_memory?: boolean;
  block_swap_h2d_only?: boolean;
  block_swap_ring_size?: number;
  // FLUX.2 Image Edit (reference images for sequence conditioning)
  ref_images?: File[];
  // Vision source: SigLIP2 for SD/SDXL; request-scoped Qwen3-VL directory for Iris.
  vision_encoder_path?: string | null;
  // VAE override: path to a standalone VAE to swap in for this generation
  // (empty/null = use the loaded model's VAE).
  vae_path?: string | null;
  // Text encoder override: path to a standalone text encoder to swap in
  // (empty/null = use the loaded model's text encoder). SD1.5/SDXL only server-side.
  text_encoder_path?: string | null;
  // PiD (Pixel Diffusion Decoder) options: only take effect when vae_path
  // selects a PiD checkpoint (VaeEntry.kind === "pid_decoder"); ignored otherwise.
  pid_sr_output?: string | null;   // "4x" | "original"
  pid_use_gemma?: boolean;
  pid_low_vram?: boolean;
  // PiD large-output (>4096px) decode controls: default = tiled true
  // super-resolution; pid_fast_large_decode = true switches to a faster
  // cap+bicubic path (lower quality).
  pid_tile_native?: number;
  pid_tile_overlap_ratio?: number;
  pid_fast_large_decode?: boolean;
  // Video generation fields (used when a video model is loaded; the merged
  // txt2img/img2img panels carry these and map them into Txt2VidParams/Img2VidParams).
  num_frames?: number;              // 8k+1 (default 121)
  frame_rate?: number;              // default 24.0
  num_inference_steps?: number;     // video sampler steps (default 8, distilled)
  guidance_scale?: number;          // video/audio guidance (default 1.0)
  num_videos_per_prompt?: number;   // default 1
  audio_enable?: boolean;           // default true
  // Video route's block swap (Txt2VidParams/Img2VidParams/Ref2VidParams'
  // `blocks_to_swap`). Kept under its own key rather than reusing the field
  // above, which is the model-global IMAGE block-swap setting -- a blind
  // spread would clobber one with the other. undefined/0 = disabled, which
  // is this endpoint's own default (opt-in; a machine that already fits the
  // model should not pay a swap cost it does not need).
  video_blocks_to_swap?: number;
  // MiniMax-H3 only, not bit-exact -- see Txt2VidParams.fuse_output_proj. No
  // image-mode equivalent, so unlike video_blocks_to_swap this needs no
  // separate key: it maps straight onto the video request's own field.
  fuse_output_proj?: boolean;
  // Music generation fields (used when an audio model (ACE-Step) is loaded;
  // the panel maps these into Txt2AudParams for txt2aud requests). `prompt`
  // above doubles as the caption text.
  lyrics?: string;
  audio_duration?: number;          // seconds. ACE-Step default 30.0; MiniMax Music 3 default 60.0 (an
                                     // UPPER BOUND -- the model may stop earlier -- ceiling 360s).
  inference_steps?: number;         // ACE-Step ONLY sampler steps (default 8, turbo distilled, per-song).
  shift?: number;                   // ACE-Step ONLY; default 3.0.
  sampler_mode?: string;            // ACE-Step ONLY; accepted for forward-compat, currently a no-op.
  vocal_language?: string;          // ACE-Step ONLY; default "en".
  // MiniMax Music 3 ONLY. Deliberately NOT named `num_inference_steps` --
  // that name is already taken by the video fields above (per-song step count
  // there; per-CHUNK, 200-frame-window step count here). The two are
  // mutually exclusive at runtime (only one modality is loaded at a time),
  // but sharing the name would carry the wrong architecture's default across
  // a model switch. Default 30 (design doc "Generation parameter contract"),
  // resolved per-arch via `audioDefaultsForArch`, not hardcoded here.
  music3_num_inference_steps?: number;
  // MiniMax Music 3 ONLY. Flow-stage CFG, distinct from `guidance_scale`
  // above (which video/ACE-Step already share) for the same reason as
  // `music3_num_inference_steps`: the two archs' defaults (1.0 vs 1.7) must
  // not bleed into each other across a model switch. Default 1.7, resolved
  // per-arch via `audioDefaultsForArch`.
  flow_guidance_scale?: number;
  // Tracks which loaded architecture `audio_duration` /
  // `music3_num_inference_steps` / `flow_guidance_scale` were last resolved
  // for (Txt2ImgPanel's arch-aware audio-defaults effect). Not sent to the
  // backend -- purely a UI bookkeeping field, same pattern as
  // OutpaintParams.outpaint_video_audio_mode_arch.
  audio_defaults_arch?: string;
  yue2_nar_kv_cache?: boolean;
  yue2_cot?: "full" | "melody" | "off";
  yue2_abc?: string;
  yue2_abc_max_tokens?: number;
  temperature?: number;
  top_p?: number;
  top_k?: number;
  repetition_penalty?: number;
  yue2_guidance_scale?: number;
  vae_decode_mode?: "tiled" | "full";
  vae_tile_frames?: number;
  // Tracks which loaded architecture `steps`/`cfg_scale` were last resolved
  // for via `image_arch_overlays` (currently only SenseNova's 50/4.0). Same
  // bookkeeping pattern as `audio_defaults_arch` just above -- not sent to
  // the backend.
  image_defaults_arch?: string;
  // Keep model components GPU-resident between back-to-back generations
  // (queue sets this automatically based on whether a next item is queued)
  keep_models_hot?: boolean;
  // None returns a cached VAE latent (SD) or floating RGB (Iris).
  // Iris full/cheap both publish RGB images; inpaint rejects none.
  loop_decode?: "full" | "cheap" | "none";
  // Save the decoded image to disk (so it can still be chained/downloaded)
  // but skip the gallery DB record/thumbnail. Orthogonal to loop_decode.
  skip_gallery?: boolean;
}

export interface Img2ImgParams extends GenerationParams {
  denoising_strength?: number;
  img2img_fix_steps?: boolean;
  resize_mode?: string;
  resampling_method?: string;
  // VAE encode/decode round-trip color-bias correction (img2img/inpaint only)
  vae_drift_correction?: boolean;
  // Start from a server-cached latent/RGB (loop_decode="none" from a previous
  // step) instead of an uploaded image. Mutually exclusive with the `image`
  // argument passed to generateImg2Img — exactly one must be provided.
  input_latent_id?: string | null;
}

export interface InpaintParams extends GenerationParams {
  inpaint_soft_edge?: number;
  inpaint_soft_edge_max_sigma?: number;
  denoising_strength?: number;
  img2img_fix_steps?: boolean;
  mask_blur?: number;
  inpaint_full_res?: boolean;
  inpaint_full_res_padding?: number;
  inpaint_fill_mode?: string;
  inpaint_fill_strength?: number;
  inpaint_blur_strength?: number;
  resize_mode?: string;
  resampling_method?: string;
  // VAE encode/decode round-trip color-bias correction (img2img/inpaint only)
  vae_drift_correction?: boolean;
  // Regional additional prompt (SD/SDXL only): conditions ONLY the
  // generated/repaint region, leaving the main prompt + preserved region
  // untouched. Active iff region_prompt_strength > 0 AND (region_prompt or
  // region_negative_prompt) is non-empty.
  region_prompt?: string;
  region_negative_prompt?: string;
  region_prompt_strength?: number;
  region_prompt_method?: string;
  region_mask_feather?: number;
  // Seam Structure Continuity (SSC, SD/SDXL/MOSS): continues thin structures
  // that cross the region boundary (a held rod/staff, limb, torso, lines)
  // into the generated/repainted region. x0-space, no extra U-Net forwards.
  // 0 = off.
  seam_structure_strength?: number;
  seam_structure_depth?: number;
  seam_structure_end?: number;
  seam_structure_saliency?: number;
  seam_structure_max_area?: number;
  // Boundary Determinism Relaxation (BDR, SD/SDXL/MOSS): soft-pins a narrow
  // saliency-gated seam band (annealed soft->hard) so the known-side latent
  // can bend to meet the continuation. Most effective with Seam Structure
  // Continuity > 0. 0 = off.
  boundary_relax_strength?: number;
  boundary_relax_width?: number;
  boundary_relax_noise?: number;
  boundary_relax_full_until?: number;
  boundary_relax_end?: number;
  boundary_relax_paste?: string;
}

// Outpaint: place a (optionally trimmed/resized) input image inside a LARGER
// canvas and generate everything outside it; the placed region is preserved
// byte-exact regardless of architecture/denoising_strength (see
// core/inference/outpaint_utils.py + PipelineManager.generate_outpaint).
// Shares the ENTIRE inpaint parameter set (feature parity) plus the
// placement fields below. NOTE: "width"/"height" (inherited from
// GenerationParams) are NOT sent by generateOutpaint() -- canvas_width/
// canvas_height fully determine the output size server-side.
export interface OutpaintParams extends GenerationParams {
  denoising_strength?: number;
  img2img_fix_steps?: boolean;
  mask_blur?: number;
  inpaint_full_res?: boolean;
  inpaint_full_res_padding?: number;
  inpaint_fill_mode?: string;
  inpaint_fill_strength?: number;
  inpaint_blur_strength?: number;
  resize_mode?: string;
  resampling_method?: string;
  vae_drift_correction?: boolean;
  // Regional additional prompt (SD/SDXL only): conditions ONLY the generated
  // region, leaving the main prompt + preserved (placed) region untouched.
  // Active iff region_prompt_strength > 0 AND (region_prompt or
  // region_negative_prompt) is non-empty.
  region_prompt?: string;
  region_negative_prompt?: string;
  region_prompt_strength?: number;
  region_prompt_method?: string;
  region_mask_feather?: number;
  // Seam Structure Continuity (SSC, SD/SDXL/MOSS): continues thin structures
  // that cross the region boundary (a held rod/staff, limb, torso, lines)
  // into the generated region. x0-space, no extra U-Net forwards. 0 = off.
  seam_structure_strength?: number;
  seam_structure_depth?: number;
  seam_structure_end?: number;
  seam_structure_saliency?: number;
  seam_structure_max_area?: number;
  // Boundary Determinism Relaxation (BDR, SD/SDXL/MOSS): soft-pins a narrow
  // saliency-gated seam band (annealed soft->hard) so the known-side latent
  // can bend to meet the continuation. Most effective with Seam Structure
  // Continuity > 0. 0 = off.
  boundary_relax_strength?: number;
  boundary_relax_width?: number;
  boundary_relax_noise?: number;
  boundary_relax_full_until?: number;
  boundary_relax_end?: number;
  boundary_relax_paste?: string;
  // Outpaint ControlNet (structure continuity, SD/SDXL only): synthesizes an
  // edge-extrapolation control image (canny/lineart) from the placed region
  // and conditions the generated surround with it, tapering out with
  // distance/schedule progress. false/0 = off (byte-identical).
  outpaint_controlnet_enable?: boolean;
  outpaint_controlnet_mode?: string;
  outpaint_controlnet_model?: string;
  outpaint_controlnet_detector?: string;
  outpaint_controlnet_scale?: number;
  outpaint_controlnet_guidance_start?: number;
  outpaint_controlnet_guidance_end?: number;
  outpaint_controlnet_depth?: number;
  outpaint_controlnet_taper?: number;
  // crop_mask mode only, opt-in. Corner conditioning rounding (Feature #3a,
  // secondary lever) and per-corner residual gate (Feature #2, primary
  // corner-seam fix). Defaults (0.0/0.0/1.0) = disabled = byte-identical.
  outpaint_controlnet_edge_feather_px?: number;
  outpaint_controlnet_corner_radius_px?: number;
  outpaint_controlnet_corner_gate_radius_px?: number;
  outpaint_controlnet_corner_gate_min?: number;
  // crop_mask mode only, opt-in. L1 four-corner x0-pin softening: softens
  // the per-step x0-pin composite's keep-weight (a different mechanism from
  // the CN residual gate above) in small disks at the 4 rect vertices.
  // Defaults (0.0/1.0) = disabled = byte-identical.
  outpaint_pin_corner_relax_radius_px?: number;
  outpaint_pin_corner_relax_min?: number;
  // Harmonic boundary-offset membrane (post-decode): adjusts generated
  // pixels to meet the preserved boundary exactly; the preserved region
  // remains byte-identical. Distinct from outpaint_seam_fix (a per-edge
  // exposure/tone gain). false = off (byte-identical).
  outpaint_seam_fix?: boolean;
  outpaint_seam_membrane?: boolean;
  outpaint_seam_membrane_band?: number;
  // Cross-seam low-frequency tone membrane ("R2", post-decode): a separate
  // mechanism from outpaint_seam_membrane above. Measures the tone step
  // between the preserved rectangle's own pixels and the decoded generated
  // pixels immediately across the seam, and writes a decaying offset into
  // the generated side only. 0 = off (byte-identical).
  outpaint_seam_tone_strength?: number;
  outpaint_seam_tone_band?: number;
  // Boundary-offset propagation ("G_prop16", post-decode): a third seam
  // mechanism, distinct from both membranes above. Measures the same offset
  // outpaint_seam_membrane measures (preserved pixels vs the decoded
  // reconstruction of that same region, not the cross-seam comparison
  // outpaint_seam_tone_strength uses), and writes it directly into the
  // generated pixels adjacent to the seam. Writes only generated-side
  // pixels; the preserved region is unaffected. 0 = off (byte-identical).
  outpaint_seam_offset_prop?: number;
  // B1 continuity fix (SD/SDXL/MOSS): weak low-frequency color/illumination
  // correction applied to the generate region only, within a narrow collar
  // near the preserved rect's boundary, active mid/late in the schedule.
  // 0 = off.
  outpaint_boundary_color_strength?: number;
  // B2 continuity fix (SD/SDXL/MOSS): RePaint-style band-limited time-travel
  // resampling -- after a denoise step inside a mid-schedule band, jumps
  // back outpaint_jump_length steps by re-noising the whole latent and
  // re-denoising, repeated outpaint_resample_count times per band segment.
  // 1 = off (B1 only). Values > 1 multiply the number of denoise passes
  // actually run (roughly 1.5-2x the requested step count).
  outpaint_resample_count?: number;
  // B2 jump-back length ("u", in step indices) for each resample cycle.
  outpaint_jump_length?: number;
  // Distance-graded low-frequency EMA commitment.
  outpaint_commit_strength?: number;
  outpaint_commit_near?: number;
  outpaint_commit_far?: number;
  outpaint_commit_distance?: number;
  // B3 continuity fix (SD/SDXL/MOSS): masked self-attention KV injection --
  // a noise-matched reference composite built from the preserved rect's own
  // clean latents, restricted to known-region tokens via spatial masking,
  // so generate-region self-attention queries can attend to the input's own
  // clean features. 0 = off.
  outpaint_reference_strength?: number;
  // Paste-band reconciliation feather ("Option E"): at the final preserved-
  // rectangle paste, the last N rows/columns of the preserved rectangle at
  // its generate-adjacent edges are blended (raised cosine) from the exact
  // input toward the decoded canvas already underneath them, instead of
  // pasted byte-exact. Independent of boundary_relax_strength/
  // boundary_relax_paste's own feather and takes precedence over it when
  // both are active. 0 = off (byte-identical).
  outpaint_paste_feather_px?: number;
  // Preserved-region compositing mode. "exact" (default) is the current
  // byte-exact paste, unchanged. "vae_reconstruct" outputs a single uniform
  // VAE decode of the whole canvas with no paste at all -- the preserved
  // region becomes a VAE reconstruction of the input (not byte-identical),
  // removing the hard raw/decoded pixel discontinuity at the boundary.
  // "vae_reconstruct_hf" additionally restores the preserved region's own
  // high-frequency detail on top of that uniform decode, tapering to zero
  // at the boundary; implemented for SD1.5/SDXL, falls back to
  // "vae_reconstruct" on other architectures. Both non-"exact" modes are
  // NOT byte-identical to the input in the preserved region.
  outpaint_preserve_mode?: "exact" | "vae_reconstruct" | "vae_reconstruct_hf";
  // Display-only preview substitution for outpaint generations: sends the
  // unpinned model x0 prediction to the mid-sampling preview decoder instead
  // of the pinned known/generated composite. Does not affect the sampler's
  // own stepping math or the final saved image. false = off (prior preview
  // behavior).
  outpaint_preview_unpinned_x0?: boolean;
  canvas_width?: number;
  canvas_height?: number;
  place_x?: number;
  place_y?: number;
  place_width?: number;
  place_height?: number;
  input_crop_x?: number;
  input_crop_y?: number;
  input_crop_w?: number;
  input_crop_h?: number;
  outpaint_fill_mode?: string;
}

// Video chain provenance (design §13), carried BY a generation request and
// recorded on the gallery row it produces: which chain a segment belongs to,
// which plan compiled it, which segment it is and what it owns on the chain's
// global frame timeline. Absent on an ordinary, unchained generation.
//
// Every video request shape that can be a chain segment includes these
// (Txt2VidParams -- hence Img2VidParams/Ref2VidParams -- for segment 0, and
// OutpaintVideoParams for every continuation), so ONE interface is what both
// ends of a chain send.
//
// The chain's root prompt and canonical timeline are deliberately not here:
// they live once in the manifest, and the two hashes reference them instead of
// being copied onto every segment. `chain_id`, `chain_plan_hash` and
// `chain_segment_index` are sent together or not at all (the backend answers
// 400 for a partial set).
export interface VideoChainProvenance {
  chain_id?: string;
  chain_manifest_version?: number;
  chain_plan_hash?: string;
  chain_segment_index?: number;
  chain_segment_count?: number;
  /** Half-open [start, end) span this segment owns on the chain timeline. */
  chain_global_frame_start?: number;
  chain_global_frame_end?: number;
  chain_context_mode?: VideoChainContextMode;
  chain_root_prompt_hash?: string;
}

const VIDEO_CHAIN_PROVENANCE_KEYS: Array<keyof VideoChainProvenance> = [
  "chain_id",
  "chain_manifest_version",
  "chain_plan_hash",
  "chain_segment_index",
  "chain_segment_count",
  "chain_global_frame_start",
  "chain_global_frame_end",
  "chain_context_mode",
  "chain_root_prompt_hash",
];

// The provenance fields that are actually set, for a JSON request body. An
// unchained generation contributes nothing: the backend's defaults are all
// null, so an omitted field and an explicit null are the same request, and
// omitting keeps an ordinary video request exactly as it was.
const chainProvenanceBody = (params: VideoChainProvenance): Record<string, unknown> => {
  const body: Record<string, unknown> = {};
  for (const key of VIDEO_CHAIN_PROVENANCE_KEYS) {
    const value = params[key];
    if (value != null) body[key] = value;
  }
  return body;
};

// Same set on a multipart request. Every video route except txt2vid takes the
// provenance as Form fields, and a field that is only in the params object is
// a field the backend never sees (CLAUDE.md failure pattern 1).
const appendChainProvenance = (formData: FormData, params: VideoChainProvenance): void => {
  for (const key of VIDEO_CHAIN_PROVENANCE_KEYS) {
    const value = params[key];
    if (value != null) formData.append(key, String(value));
  }
};

// Video temporal outpaint (LTX-2.3): place a (optionally trimmed) input clip
// at a frame offset inside a LONGER output timeline and generate the frames
// before/after, preserving the placed input frames byte-exact. Mirrors the
// backend OUTPAINT_VIDEO_DEFAULTS (param_defaults.py) + the Form parameters
// of POST /generate/outpaint/video (routes.py). Standalone shape (does not
// extend GenerationParams, matching Txt2VidParams/Img2VidParams -- video has
// no width/height/steps/sampler concept beyond the fields below).
export interface OutpaintVideoParams extends VideoChainProvenance {
  prompt: string;
  negative_prompt?: string;
  width?: number;                  // multiple of 32 (default 768)
  height?: number;                 // multiple of 32 (default 512)
  frame_rate?: number;             // default 24.0
  num_inference_steps?: number;    // default 8 (distilled)
  guidance_scale?: number;         // default 1.0
  seed?: number;                   // default -1
  num_videos_per_prompt?: number;  // default 1
  max_sequence_length?: number;    // default 1024
  audio_enable?: boolean;          // default true
  total_frames?: number;           // output timeline length; (n-1)%8==0, default 121
  input_offset_frames?: number;    // where the (trimmed) clip lands, in pixel frames of the OUTPUT timeline
  input_trim_start_frames?: number; // trim applied to the UPLOADED clip before placement
  input_trim_end_frames?: number;
  // Omit to take the LOADED ARCHITECTURE's default, which differs: "regenerate"
  // on LTX-2.3 (its generated track spans the whole timeline) and
  // "preserve_input" on MiniMax-H3 (which generates audio only for the frames
  // it generates, so "regenerate" leaves the preserved span silent). Resolve it
  // client-side with `outpaintVideoDefaultsForArch`.
  outpaint_video_audio_mode?: "regenerate" | "preserve_input";
  video_lossless?: boolean;        // FFV1 bit-exact encode (not browser-playable)
  blocks_to_swap?: number;
  // MiniMax-H3 only, not bit-exact -- see Txt2VidParams.fuse_output_proj.
  fuse_output_proj?: boolean;
  fbcache_enable?: boolean;
  fbcache_threshold?: number;
  fbcache_warmup_steps?: number;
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
  spectrum_max_cache?: number;
  // Component overrides (same plumbing as image/video gen; empty/null = model default)
  vae_path?: string | null;
  text_encoder_path?: string | null;
  // Transformer quantization (see Txt2VidParams.unet_quantization).
  unet_quantization?: string | null;
  // Quantized-GEMM path (see Txt2VidParams.quantized_gemm_mode).
  quantized_gemm_mode?: QuantizedGemmMode;
  // Attention backend (see Txt2VidParams.attention_type). Filled from the
  // global localStorage setting by the sender, like every other route.
  sparse_attention?: string;
  attention_type?: string;
  attention_method?: string;
  h3_attention_temporal_radius?: number;
  h3_attention_spatial_radius?: number;
  h3_sol_attention_tau?: number;
  h3_sol_attention_threshold_type?: "diag" | "exact";
  h3_sol_attention_dense_steps?: number;
  h3_sol_attention_dense_layers?: number;
  h3_sol_attention_kv_splits?: 1 | 2 | 4;
  // MiniMax-H3 ref2va only (extend_forward). Sizing of each reference image
  // file appended separately by generateOutpaintVideo (not a field here --
  // mirrors how `video`/`bridge_video` are function arguments, not params).
  // Same semantics as Ref2VidParams.reference_image_size.
  reference_image_size?: "max" | "match";
  // Generation-time LoRA (see Txt2VidParams.loras).
  loras?: LoRAConfig[];
  // What THIS continuation is conditioned on, and how many of the preserved
  // clip's tail frames `pinned_tail` pins. Both come from the chain manifest
  // (`buildChainContinuationParams`), never from a panel control: a mode the
  // loaded architecture/variant does not advertise in
  // `chain_context[arch].chain_continuation_modes` is a 400, and an overlap
  // that is not a cumulative sum of `latent_chunk_pattern` is a 400 too --
  // neither is snapped or downgraded server-side.
  continuation_mode?: VideoChainContinuationMode;
  continuation_overlap_frames?: number;
  // `motion_preroll` only: how many of the pre-roll's frames are placed as
  // anchors. Sending it with another mode is a 400 -- a pin and an anchor set
  // claim the same conditioning prefix, so neither is dropped silently.
  continuation_anchor_count?: number;
}

// Video TEMPORAL inpaint (POST /generate/inpaint/video, MiniMax-H3 fl2va):
// regenerate one contiguous frame range of an uploaded clip and preserve the
// rest. There is deliberately NO clip-length field — the output is exactly as
// long as the trimmed input, which is also why it is the TRIMMED INPUT that has
// to be a length the architecture can generate.
export interface InpaintVideoParams {
  prompt: string;
  negative_prompt?: string;
  width?: number;
  height?: number;
  frame_rate?: number;
  num_inference_steps?: number;
  guidance_scale?: number;
  seed?: number;
  num_videos_per_prompt?: number;
  max_sequence_length?: number;
  audio_enable?: boolean;
  // --- The range, in PIXEL frames of the TRIMMED clip: start inclusive, end
  // exclusive. Required by the route (there is no defensible default range).
  // The server expands it OUTWARD to latent-group boundaries; a UI that snaps
  // to the same boundaries sends a range that is already effective.
  regenerate_start_frame: number;
  regenerate_end_frame: number;
  input_trim_start_frames?: number;
  input_trim_end_frames?: number;
  // Omit to take the LOADED ARCHITECTURE's default ("preserve_input" on
  // MiniMax-H3); resolve it client-side with `inpaintVideoDefaultsForArch`.
  inpaint_video_audio_mode?: "regenerate" | "preserve_input" | "regenerate_range";
  // Optional spatial mask timeline. Referenced PNG assets are uploaded
  // separately by generateInpaintVideo.
  spatial_mask_manifest?: string;
  video_lossless?: boolean;        // FFV1: carries the preserved frames' exactness into the FILE
  blocks_to_swap?: number;
  // MiniMax-H3 only, not bit-exact -- see Txt2VidParams.fuse_output_proj.
  fuse_output_proj?: boolean;
  fbcache_enable?: boolean;
  fbcache_threshold?: number;
  fbcache_warmup_steps?: number;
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
  spectrum_max_cache?: number;
  vae_path?: string | null;
  text_encoder_path?: string | null;
  unet_quantization?: string | null;
  quantized_gemm_mode?: QuantizedGemmMode;
  sparse_attention?: string;
  attention_type?: string;
  attention_method?: string;
  h3_attention_temporal_radius?: number;
  h3_attention_spatial_radius?: number;
  h3_sol_attention_tau?: number;
  h3_sol_attention_threshold_type?: "diag" | "exact";
  h3_sol_attention_dense_steps?: number;
  h3_sol_attention_dense_layers?: number;
  h3_sol_attention_kv_splits?: 1 | 2 | 4;
  // Generation-time LoRA (see Txt2VidParams.loras).
  loras?: LoRAConfig[];
  // MiniMax-H3 ref2va only: how a reference IMAGE is sized before it is
  // packed onto the sequence. Same two values, same meaning, as
  // Ref2VidParams.reference_image_size. Read only when `generateInpaintVideo`
  // is actually given references; harmless to send on fl2va (unread there).
  reference_image_size?: "max" | "match";
}

export interface UpscaleParams {
  upscaler_backend?: string;
  upscaler_model?: string | null;
  scale_factor?: number;
  pil_resample?: string;
  tile_size?: number;
  tile_overlap?: number;
  rtx_vsr_quality?: string;
  unsharp_enable?: boolean;
  unsharp_radius?: number;
  unsharp_percent?: number;
  unsharp_threshold?: number;
  // Diffusion tile upscale (upscaler_backend === "diffusion")
  prompt?: string;
  negative_prompt?: string;
  diffusion_denoising_strength?: number;
  steps?: number;
  cfg_scale?: number;
  sampler?: string;
  schedule_type?: string;
  sparse_attention?: string;
  attention_type?: string;
  attention_impl?: string;
  seed?: number;
  diffusion_pre_upscale_mode?: string;
}

export interface UpscalerModelInfo {
  name: string;
  path: string;
  size_mb: number;
  source_dir: string;
}

// NOTE: `GET /images` (list) returns a slim per-row summary -- only the
// fields the grid cell/page-local filtering actually read (id, filename,
// prompt, negative_prompt, generation_type, width, height, seed, created_at,
// is_favorite, image_hash, is_video, is_audio). Everything else below is
// detail-only and populated by `GET /images/{id}` (see `getImage()`), fetched
// on demand when a gallery cell is opened -- ImageGrid.tsx's `openImageDetail`
// helper. Do not read detail-only fields off list/array items (`images`,
// `filteredImages`); only off `selectedImage` after it resolves.
export interface MingImageResultGroup {
  group_id: string;
  batch_index: number;
  profile: "generation_edit" | "layer_decompose";
  requested_layers: number;
  roles: string[];
  filenames: string[];
  image_ids: number[];
  seed: number;
}

export interface GenerationWarning {
  code: string | null;
  message: string;
}

export interface GenerationResult {
  success: boolean;
  actual_seed: number;
  warnings: GenerationWarning[];
  image?: GeneratedImage;
  images?: GeneratedImage[];
  filenames?: string[];
  image_paths?: string[];
  groups?: MingImageResultGroup[];
  latent_id?: string | null;
  filename?: string;
  image_path?: string;
}

export interface GeneratedImage {
  id: number;
  filename: string;
  prompt: string;
  negative_prompt: string;
  model_name?: string;
  sampler?: string;
  steps?: number;
  cfg_scale?: number;
  seed: number;
  ancestral_seed?: number;
  width: number;
  height: number;
  generation_type: string;
  parameters?: any;
  created_at: string;
  is_favorite: boolean;
  image_hash?: string;
  source_image_hash?: string;
  mask_data?: string;
  lora_names?: string;
  model_hash?: string;
  // Which MiniMax-H3 checkpoint (fl2va/ref2va) actually ran; absent for every
  // other architecture. The filename alone can't distinguish them once either
  // file is renamed.
  model_variant?: string;
  // Present only when model_variant === "hybrid": which MiniMax-H3 pair and
  // recipe produced the row. Read model_hybrid_digest, not model_hash, to tell
  // two hybrids apart -- the hash is the base file's alone.
  model_hybrid_base?: string;
  model_hybrid_overlay?: string;
  model_hybrid_preset?: string;
  /** Inclusive, formatted "start..end". */
  model_hybrid_block_range?: string;
  model_hybrid_final_adaln_from_overlay?: boolean;
  model_hybrid_digest?: string;
  model_hybrid_quantization?: string;
  unet_quantization?: string;
  // What the request asked for on the quantized-GEMM axis; absent when the
  // generation forced nothing. The path that actually ran is `fp8_gemm`.
  quantized_gemm_mode?: string;
  effective_warnings?: string | { code?: string; message: string }[]; // Feature-degradation notices recorded during generation
  ref_images?: string[]; // FLUX.2 Image Edit: Reference image hashes
  vision_encoder_name?: string;   // SigLIP2 Vision Encoder filename
  vision_encoder_hash?: string;   // SHA256 hash of Vision Encoder model
  // VAE source: dir/repo id, "embedded (checkpoint)", "none (pixel-space)", or
  // "override: <path> (run <name>, step <n>, EMA weights, decoder only)" when a
  // per-generation VAE override decoded the image.
  vae_name?: string;
  vae_hash?: string;              // SHA256 hash of the VAE weight file (when identifiable)
  // FP8 GEMM path used by weight-only FP8 checkpoints (Ideogram 4 / Krea 2).
  // "w8a8_scaled_mm(<mode>)" or "dequant..."; absent for every other checkpoint.
  fp8_gemm?: string;
  // Advanced CFG parameters
  cfg_schedule_type?: string;
  cfg_schedule_min?: string;
  cfg_schedule_max?: string;
  cfg_schedule_power?: string;
  cfg_rescale_snr_alpha?: string;
  cfg_initial_update_enabled?: string;
  cfg_initial_update_max_rms?: string;
  cfg_initial_update_sigma_min?: string;
  cfg_guidance_interval_enabled?: string;
  cfg_guidance_interval_sigma_max?: string;
  negative_attention_routing?: string;
  negative_attention_scale?: string;
  initial_noise_lowfreq_strength?: string;
  initial_noise_lowfreq_grid?: string;
  dynamic_threshold_percentile?: string;
  dynamic_threshold_mimic_scale?: string;
  // NAG parameters
  nag_enable?: string;
  nag_scale?: string;
  nag_tau?: string;
  nag_alpha?: string;
  nag_sigma_end?: string;
  // Color Flatten / VAE drift correction
  color_flatten_strength?: string;
  vae_drift_correction?: string;
  // In-loop background hard-flatten
  flatten_in_loop?: string;
  flatten_in_loop_last_steps?: string;
  flatten_in_loop_min_region?: string;
  // Upscale parameters (generation_type === 'upscale')
  upscaler_backend?: string;
  upscaler_model?: string;
  upscaler_model_hash?: string;
  scale_factor?: string;
  pil_resample?: string;
  tile_size?: string;
  tile_overlap?: string;
  rtx_vsr_quality?: string;
  diffusion_denoising_strength?: string;
  diffusion_pre_upscale_mode?: string;
  // Video parameters (generation_type === 'txt2vid' / 'img2vid'; filename is an
  // .mp4, UNLESS this row was generated with video_lossless=true, in which case
  // filename is an FFV1-in-mkv master (byte-exact, not browser-playable) and
  // preview_filename -- when present -- is a browser-playable H.264 mp4 proxy
  // of it. Playback UI should prefer preview_filename over filename; download
  // and reference-video sends keep filename (the master). Inpaint/outpaint sends
  // use the proxy, since those panels must decode the clip in a <video>.
  is_video?: boolean;
  preview_filename?: string;
  num_frames?: number;
  fps?: number;
  duration?: number;
  audio_enable?: boolean;
  // Video chain provenance (design §13), emitted as a group on a video row
  // that was one segment of a chained long clip and absent on every other row.
  // Stringified by `GeneratedImage.to_dict()` like the other conditional
  // fields. The root prompt and canonical timeline are NOT here: the row's
  // `prompt` is this segment's own compiled prompt, and the two hashes point at
  // the manifest that holds the originals once.
  chain_id?: string;
  chain_manifest_version?: string;
  chain_plan_hash?: string;
  chain_segment_index?: string;
  chain_segment_count?: string;
  chain_global_frame_start?: string;
  chain_global_frame_end?: string;
  chain_context_mode?: string;
  chain_root_prompt_hash?: string;
  // Audio parameters (generation_type === 'txt2aud' / 'aud2aud'; filename is a .flac)
  is_audio?: boolean;
  sample_rate?: number;
  audio_duration?: string;
}


export interface Txt2VidParams extends VideoChainProvenance {
  prompt: string;
  negative_prompt?: string;
  width?: number;             // multiple of 32 (default 768)
  height?: number;            // multiple of 32 (default 512)
  num_frames?: number;        // 8k+1 (default 121)
  frame_rate?: number;        // default 24.0
  num_inference_steps?: number; // default 8 (distilled)
  guidance_scale?: number;    // default 1.0
  seed?: number;              // default -1
  num_videos_per_prompt?: number; // default 1
  max_sequence_length?: number;   // default 1024
  audio_enable?: boolean;     // default true
  // Component overrides (same plumbing as image gen; empty/null = model default)
  vae_path?: string | null;
  text_encoder_path?: string | null;
  // Transformer quantization. Only "int8" is applied on LTX-2.3 (one-time
  // in-place conversion of the video DiT -- NOT the Gemma-3 text encoder);
  // the FP8 values warn and are ignored there.
  unet_quantization?: string | null;
  // Per-generation GEMM path for ALREADY-quantized Linear weights (null =
  // leave the process flags alone). ltx2 is in quantized_linear_archs, so this
  // selects a real path on LTX-2.3 -- its loader swaps in Int8Linear/Fp8Linear
  // for a weight-only quantized transformer component, and unet_quantization
  // "int8" produces the same classes at runtime.
  quantized_gemm_mode?: QuantizedGemmMode;
  sparse_attention?: string;
  attention_type?: string;
  attention_method?: string;
  h3_attention_temporal_radius?: number;
  h3_attention_spatial_radius?: number;
  h3_sol_attention_tau?: number;
  h3_sol_attention_threshold_type?: "diag" | "exact";
  h3_sol_attention_dense_steps?: number;
  h3_sol_attention_dense_layers?: number;
  h3_sol_attention_kv_splits?: 1 | 2 | 4;
  // Generation-time LoRA. Applied by MiniMax-H3 (core.models.minimax_h3.minimax_h3_lora);
  // LTX-2.3 has no LoRA loader on its video path at all -- accepted and
  // ignored, with an unsupported_param warning when non-empty.
  loras?: LoRAConfig[];
  // Number of transformer blocks kept CPU-resident and streamed to GPU during
  // the denoise loop. 0 (the default) disables block swap; the field is
  // opt-in on every video route the same way it is on the image ones.
  blocks_to_swap?: number;
  // MiniMax-H3 only: fuses the output-tail projection heads (proj_out,
  // audio_proj_out) into the sequence-chunked output-norm loop instead of
  // materializing the full (1, S, hidden_size) intermediate first. NOT
  // bit-exact (fusing changes the output-projection GEMM's row count per
  // call, and cuBLAS's tiling/reduction order depends on it) -- see
  // core.models.minimax_h3.adaln_chunking's "Head fusion" note. Off by
  // default for that reason; accepted and ignored on LTX-2.3.
  fuse_output_proj?: boolean;
  // --- Acceleration (same knobs as /generate/outpaint/video and
  // /generate/inpaint/video; see InpaintVideoParams' own comment). Mutually
  // exclusive with Block Swap (each disabled server-side, with a logged
  // reason, whenever blocks_to_swap > 0 -- see
  // core.pipeline_backends.ltx2._ltx2_build_fbcache/_ltx2_build_spectrum and
  // core.models.minimax_h3_block_loop_wrapper.attach_fbcache) and with each
  // other (Spectrum takes precedence over FBCache). ---
  fbcache_enable?: boolean;
  fbcache_threshold?: number;
  fbcache_warmup_steps?: number;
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
  spectrum_max_cache?: number;
}

// One ADDITIONAL MiniMax-H3 keyframe anchor: the image and the pixel frame it
// is pinned to. `frame_index` follows the endpoint's own convention — 0 is the
// first frame, -1 the clip's last frame AFTER the server snaps num_frames to
// the model's 17n+5 grid (which is why -1 exists: the client cannot compute the
// last index), and any other value that exact frame.
export interface MiniMaxH3Keyframe {
  image: File | string;   // data URL or File
  frame_index: number;
}

export interface Img2VidParams extends Txt2VidParams {
  // img2vid additionally uploads a keyframe `image` handled by generateImg2Vid()
  //
  // OPTIONAL second keyframe: the LAST frame, as a data URL (or a File).
  // MiniMax-H3's `fl2va` workflow conditions on the ENDS of the clip, so
  // `image` is the first frame and this is the last one. null/undefined =
  // no end anchor. LTX-2.3 declares it unsupported and answers with an
  // `unsupported_param` warning if it is sent. It is exactly equivalent to a
  // `keyframes` entry at frame_index -1 and stays live as that alias.
  last_frame_image?: File | string | null;
  // Where the uploaded `image` sits on the clip (MiniMax-H3). 0 (the default)
  // is the first frame; -1 is the resolved last frame.
  input_image_frame_index?: number;
  // Additional anchors. Sent as two positional lists (keyframe_images /
  // keyframe_frame_indices); the ORDER is not semantic, since the server packs
  // anchors in ascending frame order.
  keyframes?: MiniMaxH3Keyframe[];
  // An audio track the video is generated AGAINST (MiniMax-H3). Its rows are
  // pinned clean across the WHOLE clip -- there is no offset or duration to
  // send, because partial-timeline placement is not supported -- and the muxed
  // output carries this file's samples rather than a decode. A track shorter
  // than the clip is a 400. LTX-2.3 declares it unsupported and answers with an
  // `unsupported_param` warning if it is sent.
  input_audio?: File | null;
}

// ref2vid (MiniMax-H3 `ref2va`): the txt2vid parameter set plus how an image
// reference is sized. The reference FILES travel separately (see
// MiniMaxH3References) because they are uploads, not parameters.
export interface Ref2VidParams extends Txt2VidParams {
  // "max"  — the released recipe: every image reference on a 2048-pixel short
  //          edge of its own, upscaling included and with no area cap.
  // "match" — scale each image reference DOWN to the generation's pixel area.
  //          Fewer reference rows, so a shorter packed sequence; a reference's
  //          rows ride through every sampling step.
  // Video references are unaffected either way: they always follow the canvas
  // rule the generated video follows.
  reference_image_size?: "max" | "match";
  // OPTIONAL keyframe anchors (C5), laid out AFTER every reference block --
  // same shape as Img2VidParams.keyframes. References stay content
  // conditioning (read by the prompt); anchors stay placement conditioning
  // (pinned to a frame). Always emits a warnings[] entry when combined with a
  // reference, since MiniMax's model card does not describe the combination.
  keyframes?: MiniMaxH3Keyframe[];
}

// The reference uploads of one ref2vid request, IN THE ORDER THE MODEL READS
// THEM. That order is semantic: it fixes the <Picture i> / <Audio j> /
// <Video k> labels the prompt refers to and lays the references out on the
// packed sequence's shared rotary clock.
//
// `videoAudios` is POSITIONAL: entry n is the soundtrack of `videos[n]`, and a
// video with no soundtrack holds its slot with null. The model's limits (9 / 3
// / 3, 12 total, and never audio alone) are enforced server-side.
export interface MiniMaxH3References {
  images: File[];
  videos: File[];
  videoAudios: (File | null)[];
  audios: File[];
}

// ---------------------------------------------------------------------------
// Audio generation (ACE-Step 1.5) — txt2aud (JSON). Standalone request shape
// (does not extend GenerationParams -- audio has no width/height/steps/sampler
// concept beyond the fields below).
// ---------------------------------------------------------------------------

export interface Txt2AudParams extends AceMusicParams {
  yue2_nar_kv_cache?: boolean;
  yue2_cot?: "full" | "melody" | "off";
  yue2_abc?: string;
  yue2_abc_max_tokens?: number;
  temperature?: number;
  top_p?: number;
  top_k?: number;
  repetition_penalty?: number;
  vae_decode_mode?: "tiled" | "full";
  vae_tile_frames?: number;
  prompt: string;             // caption text (also the MUSIC DESCRIPTION for MiniMax Music 3 -- distinct from lyrics)
  lyrics?: string;             // ACE-Step: optional. MiniMax Music 3: REQUIRED non-empty (checkpoint contract).
  audio_duration?: number;    // seconds. ACE-Step default 30.0; MiniMax Music 3 default 60.0 -- an UPPER BOUND
                               // (the autoregressive stage may stop earlier), ceiling 360s.
  seed?: number;               // default -1
  inference_steps?: number;   // ACE-Step ONLY (turbo distilled default 8, per-song). MiniMax Music 3 does not
  guidance_scale?: number;    // ACE-Step ONLY (turbo is CFG-distilled; default 1.0). MiniMax Music 3 does not
  shift?: number;              // ACE-Step ONLY; default 3.0. No MiniMax Music 3 equivalent.
  sampler_mode?: string;       // ACE-Step ONLY; accepted for forward-compat, currently a no-op.
  vocal_language?: string;     // ACE-Step ONLY; default "en". Not a MiniMax Music 3 parameter.
  // MiniMax Music 3 ONLY. Per CHUNK (the flow-matching DiT's 200-frame windows),
  // NOT per song -- distinct from ACE-Step's per-song `inference_steps` above,
  // which is why this is a separate field rather than a shared name. Default 30
  // (design doc "Generation parameter contract"); `undefined` on this field lets
  // the backend resolve MiniMax Music 3's own default from
  // `audio_defaults_for_arch` when omitted.
  num_inference_steps?: number;
  // MiniMax Music 3 ONLY. Flow-stage CFG, distinct from ACE-Step's
  // `guidance_scale` above (autoregressive-stage CFG (1.5) and top-k (50) are
  // fixed by the reference recipe and are not exposed as request parameters at
  // all). Default 1.7.
  flow_guidance_scale?: number;
  loras?: LoRAConfig[];
  // Weight-only quantization of the ACE-Step DiT. Only "int8" is applied on
  // this architecture (a one-time in-place conversion of the audio DiT -- NOT
  // the Oobleck VAE or the Qwen3-Embedding text encoder); the FP8 values warn
  // and are ignored. acestep is in runtime_int8_archs.
  unet_quantization?: string | null;
  // Per-generation GEMM path for ALREADY-quantized Linear weights (null =
  // leave the process flags alone). acestep is in quantized_linear_archs: its
  // loader swaps in Int8Linear/Fp8Linear for a weight-only quantized DiT, and
  // unet_quantization "int8" produces the same classes at runtime.
  quantized_gemm_mode?: QuantizedGemmMode;
  blocks_to_swap?: number;
  use_pinned_memory?: boolean;
  block_swap_ring_size?: number;
}

// aud2aud (cover): multipart -- prompt/lyrics/cover params + an uploaded
// `reference_audio` clip (handled by generateAud2Aud()). No audio_duration
// (derived server-side from the reference clip's length) and no
// sampler_mode (unlike txt2aud); adds cover_strength.
export const ACE_MUSIC_GUIDE_KEYS = ["ace_music_guide_strength", "ace_music_guide_span", "ace_music_guide_start_sec",
  "ace_music_guide_seconds", "ace_music_guide_image_id"] as const;

export interface Aud2AudParams {
  prompt: string;              // caption text (the reference is re-rendered under this)
  lyrics?: string;
  seed?: number;                // default -1
  inference_steps?: number;    // turbo distilled default 8
  guidance_scale?: number;     // turbo is CFG-distilled; default 1.0
  shift?: number;               // default 3.0
  cover_strength?: number;      // 0-1 step-count blend toward the reference; default 1.0
  vocal_language?: string;      // default "en"
  loras?: LoRAConfig[];
  mode?: "cover" | "repaint";    // default "cover"; "repaint" regenerates only [repaint_start, repaint_end)
  repaint_start?: number;        // seconds, repaint mode only; default 0.0
  repaint_end?: number;          // seconds, repaint mode only; default 0.0
  // --- MiniMax Music 3 repaint ONLY (mode MUST be "repaint" for this arch;
  // "cover" is refused server-side -- see routes.py's generate_aud2aud
  // docstring). Two honest sub-mechanisms, selected by `music3_repaint_mode`,
  // with DIFFERENT snapping/refusal rules for `repaint_start`/`repaint_end`
  // each -- see `_minimax_music3_repaint_regenerate`/`_minimax_music3_repaint_
  // rerender` in core/pipeline_backends/minimax_music3.py, the source of
  // truth for both:
  //   "regenerate" -- AR-resume with a NEW tail from `repaint_start` onward:
  //     CONTENT changes from that point on, everything before it is preserved
  //     sample-exact. Only `repaint_start` is snapped server-side, to the
  //     nearest chunk-window start that is NOT the song's very first chunk
  //     (so it can land at 0 even for a 0 request); `repaint_end` is used
  //     RAW as an upper bound on the new tail's TOTAL song length, not a
  //     window end and not itself snapped. A source song with fewer than two
  //     chunk windows is refused outright ("requires a longer source song").
  //   "rerender" -- the codes never change, only the flow-matching stage's
  //     rendering of [repaint_start, repaint_end) is redone with a new seed:
  //     timbre/mix change, lyrics/melody/timing do NOT. BOTH `repaint_start`
  //     and `repaint_end` are snapped server-side to chunk-window boundaries
  //     (independently of each other, via different logic per endpoint), so
  //     the effective range may differ from what was requested.
  // `undefined` lets the backend resolve MiniMax Music 3's own default
  // ("regenerate") from `aud2aud_defaults_for_arch` -- see generateAud2Aud's
  // FormData sender for why this must never be sent as an explicit `null`.
  music3_repaint_mode?: "regenerate" | "rerender";
  // Flow-matching steps PER CHUNK for the mechanism above (distinct from
  // ACE-Step's per-song `inference_steps` above; same field/semantics as
  // Txt2AudParams.num_inference_steps / OutpaintAudioParams.num_inference_steps).
  // `undefined` resolves to 30.
  num_inference_steps?: number;
  // Flow-stage CFG for the mechanism above (distinct from ACE-Step's
  // `guidance_scale` above; same field/semantics as
  // Txt2AudParams.flow_guidance_scale). `undefined` resolves to 1.7.
  flow_guidance_scale?: number;
  // ACE Music V1 Flash repaint (mode "repaint" only). "rerender" redraws
  // [repaint_start, repaint_end); "retake" keeps audio before repaint_start
  // and ignores repaint_end; "rearrange" rewrites only the range and keeps the
  // song on both sides. `undefined` resolves server-side ("rerender").
  ace_music_repaint_mode?: "rerender" | "retake" | "rearrange";
  // ACE Music retake/rearrange: ABC score followed from repaint_start on; empty keeps the song's score.
  ace_music_edit_score?: string;
  ace_music_edit_lyrics?: string;
  // Retake/rearrange only: logit pull toward the song's own tokens (0 = none).
  ace_music_reference_strength?: number;
  // Retake/rearrange: song second the reference passage starts at; null = the frames the edit replaces.
  ace_music_reference_start_sec?: number | null;
  ace_music_reference_seconds?: number | null;
  // Rerender only: flow time the range is redrawn from (1 = from noise).
  ace_music_rerender_strength?: number;
  // Retake/rearrange/rerender DiT guide; start/seconds/image id are refused while the strength is 0.
  ace_music_guide_strength?: number;
  ace_music_render_mode?: "windowed" | "whole";
  ace_music_guide_span?: number;
  ace_music_guide_start_sec?: number | null;
  ace_music_guide_seconds?: number | null;
  ace_music_guide_image_id?: number | null;
  // ACE Music retake ending; `undefined` resolves from the aud2aud overlay.
  ace_music_end_allowance_sec?: number;
  ace_music_end_fade_sec?: number;
  // Weight-only quantization of the ACE-Step DiT. Only "int8" is applied on
  // this architecture (a one-time in-place conversion of the audio DiT -- NOT
  // the Oobleck VAE or the Qwen3-Embedding text encoder); the FP8 values warn
  // and are ignored. acestep is in runtime_int8_archs.
  unet_quantization?: string | null;
  // Per-generation GEMM path for ALREADY-quantized Linear weights (null =
  // leave the process flags alone). acestep is in quantized_linear_archs: its
  // loader swaps in Int8Linear/Fp8Linear for a weight-only quantized DiT, and
  // unet_quantization "int8" produces the same classes at runtime.
  quantized_gemm_mode?: QuantizedGemmMode;
  blocks_to_swap?: number;
  use_pinned_memory?: boolean;
  block_swap_ring_size?: number;
}

// Audio temporal outpaint (ACE-Step 1.5 extend): place a (optionally
// trimmed) input clip at a time offset inside a LONGER total_duration output
// timeline and generate the audio before/and-or after it, preserving the
// placed input sample-exact (see core/pipeline_backends/acestep.py
// AceStepMixin._generate_audoutpaint_acestep + OUTPAINT_AUDIO_DEFAULTS,
// param_defaults.py). Structurally the INVERSE of Aud2AudParams'
// `mode="repaint"`: repaint holds everything OUTSIDE a window and generates
// INSIDE it; outpaint holds the placed input window itself and generates
// OUTSIDE it. No mode/cover_strength/repaint_start/repaint_end -- outpaint
// has no cover/repaint sub-mode, it always holds the placed span.
export interface OutpaintAudioParams {
  prompt: string;              // caption text (also accepted as "caption"). MiniMax Music 3: IGNORED (sidecar's own is always reused)
  lyrics?: string;              // MiniMax Music 3: IGNORED, same reason as prompt
  seed?: number;                // default -1
  inference_steps?: number;    // ACE-Step ONLY; turbo distilled default 8
  guidance_scale?: number;     // ACE-Step ONLY; turbo is CFG-distilled; default 1.0
  shift?: number;               // ACE-Step ONLY; default 3.0
  vocal_language?: string;      // ACE-Step ONLY; default "en"
  loras?: LoRAConfig[];
  total_duration?: number;         // output timeline length; (0, 240], default 60.0
  input_offset_sec?: number;       // where the (trimmed) clip lands, snapped server-side to 1/25s
  input_trim_start_sec?: number;   // trim applied to the UPLOADED clip before placement
  input_trim_end_sec?: number;
  // --- MiniMax Music 3 / ACE Music V1 Flash extend ONLY (the next two) ---
  // Required when either architecture is loaded -- NO default anywhere in this
  // repo (backend/api/param_defaults.py's OUTPAINT_AUDIO_ARCH_OVERLAYS
  // deliberately omits one). The only value the causal autoregressive stage
  // can ever honor is "extend_forward"; omitting this field is a 400, not a
  // silent fallback -- see `audioOutpaintPlacements()`. ACE Music also takes
  // "extend_backward" (an intro chosen by a likelihood search).
  placement?: "extend_forward" | "extend_backward";
  // How much MORE audio to generate, in seconds -- an UPPER BOUND, not a
  // target (same "duration is an upper bound" semantics as txt2aud's
  // audio_duration; on ACE Music the plan duration grows by it). `undefined` lets the
  // backend resolve the arch's own default server-side, from
  // `outpaint_audio_defaults_for_arch`.
  extend_duration_sec?: number;
  // Flow-matching steps PER CHUNK for the new tail (distinct from ACE-Step's
  // per-song `inference_steps` above; same field/semantics as
  // Txt2AudParams.num_inference_steps). `undefined` resolves to 30.
  num_inference_steps?: number;
  // Flow-stage CFG for the new tail (distinct from ACE-Step's
  // `guidance_scale` above; same field/semantics as
  // Txt2AudParams.flow_guidance_scale). `undefined` resolves to 1.7.
  flow_guidance_scale?: number;
  // ACE Music extend: kept-audio end in seconds (omitted/null = automatic) and the ending controls.
  ace_music_extend_from_sec?: number | null;
  ace_music_end_allowance_sec?: number;
  ace_music_end_fade_sec?: number;
  // ACE Music extend_forward: ABC score followed from the join on; empty keeps the song's score.
  ace_music_edit_score?: string;
  ace_music_edit_lyrics?: string;
  // ACE Music extend_forward: reference pull (0 = none) and its passage start (null = the song's frames from the join).
  ace_music_reference_strength?: number;
  ace_music_reference_start_sec?: number | null;
  ace_music_reference_seconds?: number | null;
  // ACE Music extend_forward DiT guide; start/seconds/image id are refused while the strength is 0.
  ace_music_guide_strength?: number;
  ace_music_render_mode?: "windowed" | "whole";
  ace_music_guide_span?: number;
  ace_music_guide_start_sec?: number | null;
  ace_music_guide_seconds?: number | null;
  ace_music_guide_image_id?: number | null;
  // ACE Music extend_backward (intro); `undefined` resolves from the outpaint overlay.
  ace_music_prepend_candidates?: number;
  ace_music_prepend_score_sec?: number;
  ace_music_prepend_transition_sec?: number;
  ace_music_prepend_intro_tag?: boolean;
  blocks_to_swap?: number;
  use_pinned_memory?: boolean;
  block_swap_ring_size?: number;
  // Weight-only quantization of the ACE-Step DiT. Only "int8" is applied on
  // this architecture (a one-time in-place conversion of the audio DiT -- NOT
  // the Oobleck VAE or the Qwen3-Embedding text encoder); the FP8 values warn
  // and are ignored. acestep is in runtime_int8_archs.
  unet_quantization?: string | null;
  // Per-generation GEMM path for ALREADY-quantized Linear weights (null =
  // leave the process flags alone). acestep is in quantized_linear_archs: its
  // loader swaps in Int8Linear/Fp8Linear for a weight-only quantized DiT, and
  // unet_quantization "int8" produces the same classes at runtime.
  quantized_gemm_mode?: QuantizedGemmMode;
}


export interface ControlNetItemDefaults {
  image_base64: string | null;
  strength: number;
  start_step: number;
  end_step: number;
  layer_weights: Record<string, number> | null;
  prompt: string | null;
  is_lllite: boolean;
  is_reference_guide: boolean;
  preprocessor: string | null;
  enable_preprocessor: boolean;
  use_input_image?: boolean;
  preprocessor_params?: ControlNetPreprocessorParams | null;
  is_style_transfer: boolean;
}
type ImageGenerationDefaults<T> = Partial<Omit<T, "moss_image_options">>
  & { moss_image_options?: MossImageOptions } & Record<string, unknown>;

export interface GenerationDefaultsResponse {
  request_identity?: {expected_model: null; client_request_id: null};
  style_transfer?: Pick<ControlNetConfig, "model_path" | "strength" | "start_step" | "end_step" | "is_lllite" | "is_style_transfer" | "enable_preprocessor" | "style_adain_strength" | "style_combine_mode" | "style_late_release" | "style_rope_offset" | "style_guidance_scale">;
  reference_guide?: Pick<ControlNetConfig, "model_path" | "strength" | "start_step" | "end_step" | "is_lllite" | "is_reference_guide" | "enable_preprocessor">;
  img2txt: Partial<Omit<Img2TxtParams, "image">> & Record<string, unknown>;
  txt2img: ImageGenerationDefaults<GenerationParams>;
  img2img: ImageGenerationDefaults<GenerationParams>;
  inpaint: ImageGenerationDefaults<InpaintParams>;
  outpaint: ImageGenerationDefaults<OutpaintParams>;
  outpaint_vid: Partial<OutpaintVideoParams> & Record<string, unknown>;
  inpaint_vid: Partial<InpaintVideoParams> & Record<string, unknown>;
  outpaint_aud: Partial<OutpaintAudioParams> & Record<string, unknown>;
  upscale: Partial<UpscaleParams> & Record<string, unknown>;
  txt2vid: Partial<Txt2VidParams> & Record<string, unknown>;
  img2vid: Partial<Img2VidParams> & Record<string, unknown>;
  txt2aud: Partial<Txt2AudParams> & Record<string, unknown>;
  aud2aud: Partial<Aud2AudParams> & Record<string, unknown>;
  // Per-architecture video overrides (backend VIDEO_GEN_ARCH_OVERLAYS /
  // OUTPAINT_VIDEO_ARCH_OVERLAYS). A video default resolves as
  // `base | video_arch_overlays[arch]`, and an outpaint-video one as that
  // again with `outpaint_video_arch_overlays[arch]` on top -- exactly what the
  // routes do server-side for every field a request omits. Optional so an
  // older backend without the keys still type-checks.
  video_arch_overlays?: Record<string, Record<string, unknown>>;
  outpaint_video_arch_overlays?: Record<string, Record<string, unknown>>;
  // Same thing for the keys that exist only on /generate/inpaint/video
  // (currently `inpaint_video_audio_mode`).
  inpaint_video_arch_overlays?: Record<string, Record<string, unknown>>;
  // Per-architecture audio overrides (backend AUDIO_GEN_ARCH_OVERLAYS /
  // param_defaults.audio_defaults_for_arch), the audio equivalent of
  // `video_arch_overlays`. A txt2aud default resolves as
  // `base | audio_arch_overlays[arch]` -- `txt2aud` above is ACE-Step-shaped
  // (audio_duration 30.0, no num_inference_steps/flow_guidance_scale keys at
  // all), and MiniMax Music 3 overlays its own audio_duration (60.0),
  // num_inference_steps (30) and flow_guidance_scale (1.7) on top of it.
  // Optional so an older backend without the key still type-checks.
  audio_arch_overlays?: Record<string, Record<string, unknown>>;
  // Per-architecture overrides for `aud2aud` (backend AUD2AUD_GEN_ARCH_OVERLAYS,
  // empty until MiniMax Music 3 repaint/cover lands) and for the KEYS UNIQUE
  // to `outpaint_aud` (backend OUTPAINT_AUDIO_ARCH_OVERLAYS -- populated by
  // MiniMax Music 3 extend: extend_duration_sec/num_inference_steps/
  // flow_guidance_scale). An `outpaint_aud` default resolves as
  // `base | aud2aud_arch_overlays[arch] | outpaint_audio_arch_overlays[arch]`,
  // the same two-layer composition `outpaint_audio_defaults_for_arch` does
  // server-side -- see `OutpaintPanel.tsx`'s per-arch overlay effect, which
  // reads these two maps directly rather than through a merged helper (so
  // it can tell "this key has no arch-specific default" apart from "this
  // key's default is the base value"). Optional so an older backend without
  // the keys still type-checks.
  aud2aud_arch_overlays?: Record<string, Record<string, unknown>>;
  outpaint_audio_arch_overlays?: Record<string, Record<string, unknown>>;
  // Per-architecture image overrides (backend IMAGE_GEN_ARCH_OVERLAYS /
  // param_defaults.image_defaults_for_arch), the image equivalent of
  // `video_arch_overlays`. A `txt2img`/`img2img`/`inpaint`/`outpaint` default
  // resolves as `base | image_arch_overlays[arch]` -- currently only
  // SenseNova U1.5 has an entry (steps 50, cfg_scale 4.0, vs. the shared
  // 20/7.0). Optional so an older backend without the key still type-checks.
  image_arch_overlays?: Record<string, Record<string, unknown>>;
  // User-overridable slider/number-input UPPER BOUNDS registry (backend
  // PARAM_BOUNDS). Optional so an older backend without the key still
  // type-checks. See frontend/src/utils/paramBounds.ts's resolveBound().
  param_bounds?: ParamBoundsRegistry;
  // Defaults of ONE `loras[]` entry (backend LORA_ITEM_DEFAULTS): a list
  // default cannot carry its elements'. Today `{ adapter_type: "auto" }`.
  // Optional so an older backend without the key still type-checks.
  lora_item?: Record<string, unknown>;
  controlnet_item?: ControlNetItemDefaults;
  controlnet_preprocessor?: Required<ControlNetPreprocessorParams>;
  controlnet_preprocessor_ui?: Required<ControlNetPreprocessorParams>;
}

// One PARAM_BOUNDS entry (backend/api/param_defaults.py). `builtin` is
// today's literal (what a control falls back to with no user override and no
// architecture clamp); `floor`/`ceiling` bound what a user override may be
// set to (enforced server-side too, in save_generation_settings).
export interface ParamBoundSpec {
  builtin: number;
  floor: number;
  ceiling: number;
  family: string;
  label: string;
}
export type ParamBoundsRegistry = Record<string, ParamBoundSpec>;

// The outpaint-video defaults for one architecture, resolved from the SAME
// three layers the backend resolves them from, in the same order.
export const outpaintVideoDefaultsForArch = (
  defaults: GenerationDefaultsResponse | null | undefined,
  arch: string | null | undefined
): Record<string, unknown> => ({
  ...(defaults?.outpaint_vid || {}),
  ...((arch && defaults?.video_arch_overlays?.[arch]) || {}),
  ...((arch && defaults?.outpaint_video_arch_overlays?.[arch]) || {}),
});

// The txt2aud defaults for one architecture, resolved from the SAME two
// layers `param_defaults.audio_defaults_for_arch` resolves them from: the
// ACE-Step-shaped base (`txt2aud`) with `audio_arch_overlays[arch]` on top.
// An arch with no overlay (ACE-Step, or an unrecognized/unloaded arch)
// resolves to the base unchanged.
export const audioDefaultsForArch = (
  defaults: GenerationDefaultsResponse | null | undefined,
  arch: string | null | undefined
): Record<string, unknown> => ({
  ...(defaults?.txt2aud || {}),
  ...((arch && defaults?.audio_arch_overlays?.[arch]) || {}),
});

// The inpaint-video defaults for one architecture, same three layers in the
// same order (`inpaint_video_defaults_for_arch` server-side).
export const inpaintVideoDefaultsForArch = (
  defaults: GenerationDefaultsResponse | null | undefined,
  arch: string | null | undefined
): Record<string, unknown> => ({
  ...(defaults?.inpaint_vid || {}),
  ...((arch && defaults?.video_arch_overlays?.[arch]) || {}),
  ...((arch && defaults?.inpaint_video_arch_overlays?.[arch]) || {}),
});

export const fetchGenerationDefaults = async (): Promise<GenerationDefaultsResponse> =>
  (await api.get("/schema/generation-defaults")).data;

export interface SchemaBootstrapResponse {
  generation_defaults: GenerationDefaultsResponse;
  training_defaults: Record<string, unknown>;
  tagger_training_defaults: Record<string, unknown>;
  style_training_defaults: StyleTrainingConfig | null;
  vae_training_defaults: Record<string, unknown>;
  lr_retarget_defaults: LrRetargetDefaults | null;
  lr_trigger_defaults: LrTriggerDefaults | null;
  timestep_defaults_by_arch: Record<string, Record<string, unknown>>;
  bundle_vae_defaults_by_arch: Record<string, boolean>;
  arch_capabilities: ArchCapabilities;
  media_analysis_defaults: MediaAnalysisDefaults | null;
  generation_settings: GenerationSettingsResponse;
}

export const fetchSchemaBootstrap = async (): Promise<SchemaBootstrapResponse> =>
  (await api.get("/schema/bootstrap")).data;

// User-configured generation settings (backend UserSettings row, GET/POST
// /settings/generation) -- distinct from the schema *defaults* above:
// per-installation, backend-persisted config rather than a request-shape
// default. `video_frame_slider_max` is the upper bound for the video
// frame-count SLIDER TRACK (VideoFrameCountSlider); `null` means unset.
export interface GenerationSettingsResponse {
  inpaint_use_dedicated_model: boolean;
  video_frame_slider_max: number | null;
  // User overrides for slider/number-input UPPER BOUNDS, keyed by bound name
  // (see param_defaults.py's PARAM_BOUNDS for the eligible keys). A key
  // absent means that bound uses its builtin value. Always an object.
  slider_bounds: Record<string, number>;
}

export const fetchGenerationSettings = async (): Promise<GenerationSettingsResponse> =>
  (await api.get("/settings/generation")).data;

// Persists ONE field of GenerationSettingsResponse. POST /settings/generation
// only updates the keys present in the body (see routes.py's
// save_generation_settings), so this does not disturb
// inpaint_use_dedicated_model, which is saved separately by
// GenerationSettings.tsx's own Save button.
//
// This is a commit-time write (call it from a NumberInput's onCommit /a
// checkbox's onChange, never per keystroke). The caller is responsible for
// also updating the live value the panels read (StartupContext's
// videoFrameSliderMax / setVideoFrameSliderMax) -- this function only
// persists to the backend.
export const saveVideoFrameSliderMax = async (
  value: number | null
): Promise<GenerationSettingsResponse> =>
  (await api.post("/settings/generation", { video_frame_slider_max: value })).data.settings;

// Persists a partial update of the `slider_bounds` override map (see
// PARAM_BOUNDS in param_defaults.py). `null` for a key RESETS that one bound
// to its builtin. Backend validates unknown keys / out-of-[floor,ceiling]
// values with a 400 (see save_generation_settings). Same commit-time-write
// contract as saveVideoFrameSliderMax -- the caller updates StartupContext's
// sliderBounds/setSliderBounds itself on success.
export const saveSliderBounds = async (
  overrides: Record<string, number | null>
): Promise<GenerationSettingsResponse> =>
  (await api.post("/settings/generation", { slider_bounds: overrides })).data.settings;

export const fetchTrainingDefaults = async (): Promise<Record<string, unknown>> =>
  (await api.get("/schema/training-defaults")).data;

export const fetchTaggerTrainingDefaults = async (): Promise<Record<string, unknown>> =>
  (await api.get("/schema/tagger-training-defaults")).data;

// Every key of the style trainer config (STYLE_TRAINING_DEFAULTS in param_defaults.py).
export const fetchStyleTrainingDefaults = async (): Promise<StyleTrainingConfig> =>
  (await api.get("/schema/style-training-defaults")).data;

// Defaults for a decoder-only VAE fine-tune (training_method "vae_decoder").
// Backed by backend/api/param_defaults.py VAE_TRAINING_DEFAULTS.
export const fetchVaeTrainingDefaults = async (): Promise<Record<string, unknown>> =>
  (await api.get("/schema/vae-training-defaults")).data;

// What an omitted field of a runtime LR retarget resolves to, plus the three
// vocabularies a retarget form offers. Backed by param_defaults.py
// LR_RETARGET_DEFAULTS; a null value resolves against the RUN, not to a number.
export interface LrRetargetDefaults {
  op: string;
  anchor: string;
  gain: number;
  length: number | null;
  shape: string;
  at: number | null;
  groups: string[] | null;
  n_points: number;
}

export const fetchLrRetargetDefaults = async (): Promise<LrRetargetDefaults> =>
  (await api.get("/schema/lr-retarget-defaults")).data;

// The one field of a conditional LR trigger that has a default. `interval`,
// `patience`, `min_delta` and `threshold` are absent from this payload on
// purpose (D46): a usable value for any of them is a property of the run's own
// loss scale, so the form asks for them and invents nothing.
export interface LrTriggerDefaults {
  max_fires: number;
}

export const fetchLrTriggerDefaults = async (): Promise<LrTriggerDefaults> =>
  (await api.get("/schema/lr-trigger-defaults")).data;

// Per-architecture default timestep_sampling configs (e.g. { _default: {...}, minit2i: {...} }).
// The training UI applies the selected model's entry when the base model changes.
export const fetchTimestepDefaultsByArch = async (): Promise<Record<string, Record<string, unknown>>> =>
  (await api.get("/schema/timestep-defaults-by-arch")).data;

// Per-architecture default bundle_vae (full-parameter save VAE embedding);
// e.g. { _default: false, sd15: true, sdxl: true }.
export const fetchBundleVaeDefaultsByArch = async (): Promise<Record<string, boolean>> =>
  (await api.get("/schema/bundle-vae-defaults-by-arch")).data;

// One architecture's adapter-family enablement. `unsupported` carries the
// backend's own refusal sentence. `block_swap` is present only where the
// architecture declared its install order: a LoHa/LoKr branch's factors are
// bare parameters require a transfer engine that carries recursive state.
export interface ArchAdapterFamilies {
  supported: AdapterFamily[];
  unsupported: Partial<Record<AdapterFamily, string>>;
  // The TRAINING axis, and it is a different list: an architecture may load a
  // family whose trainer does not exist yet. A training UI must read this one.
  // Optional so an older backend without the keys still type-checks.
  training_block_swap_bare_parameters?: boolean;
  trainable?: AdapterFamily[];
  untrainable?: Partial<Record<AdapterFamily, string>>;
  block_swap?: {
    order: "before_split" | "after_split" | "no_block_swap" | "packed_with_block";
    effect: "refused" | "not_offloaded" | "not_applicable" | "offloaded";
    code: string | null;
  };
}

// Per-architecture capability matrix (GET /schema/arch-capabilities). Mirrors
// backend/api/arch_capabilities.py: `unsupported[arch][feature]` is a factual
// one-line reason the feature has NO effect on that architecture. Panels use it
// to hide a control the loaded architecture would ignore, so the arch list lives
// in exactly one place (the backend table) instead of being duplicated here.
export interface ArchCapabilities {
  unsupported: Record<string, Record<string, string>>;
  // Positive output modes. Only SenseNova advertises img2txt initially.
  text_output_modes?: Record<string, string[]>;
  // Values of a feature's arming parameter that the arch DOES honor even though
  // the feature is listed in `unsupported` (e.g. unet_quantization="int8" on
  // krea2). Optional so an older backend without the key still type-checks.
  supported_values?: Record<string, Record<string, string[]>>;
  feature_params: Record<string, string[]>;
  feature_labels: Record<string, string>;
  // arch -> which adapter families that architecture can APPLY, and the
  // factual reason for each one it cannot (backend ENABLED_ADAPTER_PAIRS, the
  // single place a family is enabled). Paired with the per-file
  // `adapter_type` of GET /loras, this is what lets the selector say whether a
  // chosen checkpoint will be accepted BEFORE generating. Optional so an older
  // backend without the key still type-checks.
  adapter_families?: Record<string, ArchAdapterFamilies>;
  // Architectures whose transformer the in-place weight-only INT8 converter is
  // wired for, i.e. the ones that honor unet_quantization="int8". Served
  // straight from backend RUNTIME_INT8_ARCHS
  // (core/models/common/int8_runtime_quantize.py). Optional so an older backend
  // without the key still type-checks.
  runtime_int8_archs?: string[];
  // Architectures whose LOADERS swap in the weight-only quantized Linear classes
  // (Int8Linear / Fp8Linear), i.e. the ones where quantized_gemm_mode selects
  // anything. Served straight from backend QUANTIZED_LINEAR_ARCHS (same module);
  // a superset of runtime_int8_archs in general, equal to it today. Optional so
  // an older backend without the key still type-checks.
  quantized_linear_archs?: string[];
  // Per-VIDEO-arch TemporalSpec: the same table the video routes validate (and,
  // where the arch says so, snap) against. Present only for video
  // architectures. Optional so an older backend still type-checks.
  video_constraints?: Record<string, VideoConstraints>;
  // Whole-method refusals come from TRAINING_UNSUPPORTED; absent methods stay selectable.
  training_unsupported?: Record<string, Record<string, string>>;
  // arch -> training CONFIG FEATURE -> why the trainer has no such mechanism
  // there (block swap, fused optimizer groups, reference images, text-encoder
  // training, in-training samples, VAE settings).
  //
  // A THIRD axis, next to `unsupported` (generation params ignored) and
  // `training_unsupported` (whole methods refused). ABSENT MEANS SUPPORTED, so
  // an architecture the backend does not know about keeps every control instead
  // of silently losing one. The declaration is the backend's because the fact is
  // a property of the trainer; the form must not re-derive it from arch names.
  training_feature_unsupported?: Record<string, Record<string, TrainingFeatureRefusal>>;
  training_feature_params?: Record<string, string[]>;
  training_feature_labels?: Record<string, string>;
  // arch -> training config parameter -> the value that architecture REQUIRES,
  // with the factual reason and an optional training-method scope.
  //
  // A FOURTH axis: the three above say what is missing, this one says what a
  // parameter must BE. SenseNova implements full fine-tuning under a contract
  // that fixes the optimizer and the batch size, refused before the model
  // loads. ABSENT MEANS UNCONSTRAINED. Optional so an older backend without the
  // key still type-checks.
  training_required_values?: Record<string, Record<string, TrainingRequiredValue>>;
  // arch -> training config FEATURE -> what the backend says about a feature it
  // DOES implement: `{level, reason, methods?}`. A FIFTH axis, and the only one
  // that refuses nothing (see `trainingFeatureAdvisory` below). Optional so an
  // older backend without the key still type-checks.
  training_feature_advisory?: Record<string, Record<string, TrainingFeatureAdvisory>>;
  // Architecture-specific controls inside the training-sample section. Common
  // prompt/size/steps/CFG/seed fields are always handled separately. An empty
  // list means the architecture uses fixed sampling internals.
  training_sample_supported_params?: Record<string, string[]>;
  training_sample_notes?: Record<string, string>;
  training_sample_choices?: Record<string, Partial<Record<"sample_sampler" | "sample_schedule_type", string[]>>>;
  // Architecture id -> its user-facing spelling ("sensenova" -> "SenseNova
  // U1.5"), from the backend's ARCH_DISPLAY_NAMES. An id with no entry falls
  // back to the id, so a new architecture shows up (unprettified) rather than
  // disappearing.
  arch_display_names?: Record<string, string>;
  // arch -> at which stage the TRAINER can build that architecture's inference
  // CFG uncond condition: null (it cannot), "caption", "collated" or "encode". Mirrors
  // ArchHandler.cfg_null_stage. null is why an explicit cfg_uncond_drop_rate --
  // 0.0 included -- is a 400 there; the reason to show lives in
  // training_feature_unsupported[arch].cfg_uncond_drop. Optional so an older
  // backend without the key still type-checks.
  cfg_null_stage?: Record<string, "caption" | "collated" | "encode" | null>;
  // arch -> what an OMITTED cfg_uncond_drop_rate resolves to there. Absent
  // arch = the mechanism is not in play for it. Read this instead of keeping a
  // copy of the number in the form.
  cfg_uncond_drop_defaults?: Record<string, number>;
  // arch -> what a long-form video CHAIN's continuation segments receive from
  // their predecessor there (design §7.1). The backend's loaded variant plus
  // this table is the authority on which continuation modes exist — a client
  // must not branch on a checkpoint name. Optional so an older backend without
  // the key still type-checks. Present only for video architectures.
  chain_context?: Record<string, ChainContextCapability>;
  // Audio equivalent of `video_constraints[arch].outpaint_placements`: which
  // `placement` values POST /generate/outpaint/audio accepts for `arch`.
  // MiniMax Music 3: `["extend_forward"]` (its autoregressive stage is a
  // causal language model). ACE-Step is ABSENT -- its placement is a
  // continuous total_duration/input_offset_sec offset, not an enumerated
  // set. Optional so an older backend without the key still type-checks.
  audio_outpaint_placements?: Record<string, string[]>;
  // Sibling table for POST /generate/aud2aud's `music3_repaint_mode` field
  // (repaint mode only): which sub-mechanisms `arch` offers. MiniMax Music 3:
  // `["regenerate", "rerender"]`. ACE-Step is ABSENT -- its own aud2aud has no
  // such sub-mode concept at all (mode=cover/repaint directly, no further
  // choice). Optional so an older backend without the key still type-checks.
  aud2aud_music3_repaint_modes?: Record<string, string[]>;
}

// One architecture's (or one loaded transformer variant's) chain-context
// capability, straight from `CHAIN_CONTEXT` in
// backend/api/arch_capabilities.py. Served by GET /schema/arch-capabilities and
// used by POST /video-chain/plan|validate to refuse an unadvertised
// `continuation_mode` with a 400 — so a mode offered in the UI must come from
// `chain_continuation_modes`, never from a hardcoded list here.
export interface ChainContextVariantCapability {
  // Only IMPLEMENTED modes appear. `VideoChainContinuationMode` is the wider
  // wire vocabulary (it names the not-yet-built candidates so they can be
  // refused by name).
  chain_continuation_modes: VideoChainContinuationMode[];
  chain_default_continuation_mode: VideoChainContinuationMode;
  // The `continuation_overlap_frames` range a mode that PINS an overlap
  // accepts — NOT a description of `boundary_frame`, whose shared anchor is
  // first-frame conditioning and takes no length. Valid lengths sit on
  // video-VAE group boundaries, i.e. the cumulative sums of
  // `video_constraints[arch].latent_chunk_pattern` (MiniMax-H3: 1, 5, 9, 13,
  // 17, 18, ...), which is why no second enumeration is served here.
  // The floor is measured (MiniMax-H3: 5 — a 1-frame pin is a motionless still
  // the model can continue as a static scene), so it filters the list rather
  // than snapping a request up to it.
  chain_context_min_frames: number;
  // null = unbounded: the architecture takes whatever the preserved prefix is
  // (LTX-2.3 places the whole accumulated clip as one video condition).
  chain_context_max_frames: number | null;
  // Several frames of the predecessor placed at chosen positions inside the
  // generated span (`continuation_mode: motion_preroll`). True for MiniMax-H3
  // `fl2va`; it says the placement exists, not that it is better -- the arm is
  // unmeasured and opt-in.
  chain_supports_sparse_motion_anchors: boolean;
  // The pre-roll bounds of `motion_preroll`, null when it is not advertised.
  // NOT `chain_context_min/max_frames`: a pre-roll needs no VAE-group
  // alignment (an anchor names a pixel frame directly), so any integer in
  // range is valid, and its floor is structural rather than measured.
  chain_motion_preroll_min_frames: number | null;
  chain_motion_preroll_max_frames: number | null;
  chain_motion_preroll_min_anchors: number | null;
  chain_motion_preroll_max_anchors: number | null;
  // Part of the preceding clip carried as a REFERENCE video, a separate channel
  // from the boundary anchor. MiniMax-H3 `ref2va` only.
  chain_supports_reference_video: boolean;
  // Earlier segments' frames survive the continuation pixel-exact.
  chain_supports_exact_prefix: boolean;
}

export interface ChainContextCapability extends ChainContextVariantCapability {
  // Loaded transformer variant -> its own capability, for the variants that
  // differ from the architecture-level entry. An absent variant answers with
  // the architecture-level entry (the conservative one).
  variants?: Record<string, ChainContextVariantCapability>;
}

// Frame-count arithmetic, moved to ./videoChainMath. Re-exported so every
// existing import site is unchanged.
export {
  chainContextCapability,
  chainContinuationOverlapLengths,
  latentGroupSpans,
  snapRangeToLatentGroups,
  largestValidVideoFrameCount,
  nearestValidVideoFrameCount,
  snapUpValidVideoFrameCount,
  nextVideoChainTotalFrames,
  planVideoChain,
  planVideoChainSegments,
  effectiveSegmentFrames,
} from "./videoChainMath";
export {
  trainableAdapterAlgorithmsForRun,
  trainingAdapterBlockSwapSupported,
  trainableAdapterAlgorithms,
  decomposedAdapterFamily,
  weightDecomposeTrainable,
  adapterTrainingRefusalReason,
  trainingFeatureUnsupportedReason,
  trainingSampleParameterSupported,
  trainingSampleNote,
  cfgUncondDropDefault,
  trainingFeatureAdvisory,
  trainingRequiredValues,
  trainingMethodUnsupportedReason,
} from "./trainingCapabilities";

// One video architecture's temporal/spatial contract, straight from the
// backend's TemporalSpec (core/models/components/wiring.py). Every field is
// something a client cannot derive from the others, which is why they are all
// served rather than reconstructed here.
export interface VideoConstraints {
  frame_multiple: number;          // valid lengths are multiple*n + offset
  frame_offset: number;
  min_frames: number;              // production floor
  max_frames: number | null;
  // Advisory-only: the longest length the architecture was actually trained
  // on (MiniMax-H3: 362), served ONLY when `max_frames` is null for the same
  // arch -- i.e. the backend no longer enforces this as a hard single-
  // inference ceiling, but a length past it is documented-untested rather
  // than a fact the backend can vouch for. Optional so an older backend
  // without the key still type-checks (treated as "no advisory range" then).
  trained_max_frames?: number | null;
  min_decodable_frames: number;    // hard VAE floor, below the production one
  fps_fixed: number | null;        // non-null = the arch generates at this fps only
  // ORIENTATION-AGNOSTIC [short_edge, long_edge], NOT [height, width].
  max_pixel_hw: [number, number] | null;
  pixel_align: number;
  // What an off-grid/out-of-range length does: true = snapped up with a
  // warning (MiniMax-H3), false = 400 (LTX-2.3).
  snap_invalid_length: boolean;
  suggested_frames: number[];
  min_inference_steps: number;
  // true = the step count is a sigma GRID POINT count, so N drives N-1 model
  // evaluations (MiniMax-H3); false = N steps run N evaluations (LTX-2.3).
  steps_are_sigma_grid_points: boolean;
  // Where POST /generate/outpaint/video may place the input clip on this arch.
  // ["free"] (LTX-2.3) = any offset. ["extend_forward","extend_backward",
  // "bridge"] (MiniMax-H3) = boundary placements only: it conditions on the
  // first and/or last frame of the span it generates, so the clip must abut a
  // timeline boundary or bridge two clips. Optional so an older backend
  // without the key still type-checks (treated as "free" by the helper below).
  outpaint_placements?: string[];
  // The video VAE's temporal chunking, in pixel frames per latent frame,
  // cycled from the start of the clip (MiniMax-H3: [1,4,4,4,4]). A latent frame
  // is regenerated or preserved as a whole, so it is the addressable unit of
  // POST /generate/inpaint/video. [] / absent = the arch declares none and
  // temporal inpaint is refused on it.
  latent_chunk_pattern?: number[];
  latent_frame_policy?: "independent_frames_v1" | "causal_first_frame_v1" | "minimax_h3_chunks_v1";
  temporal_scale?: number;
}

export interface VideoChainPlan {
  capFrames: number;
  segments: number;    // total requests, INCLUDING segment 1
  finalFrames: number;  // the clip length the chain actually reaches
}

export type VideoChainIssueSeverity = "error" | "warning";

export interface VideoChainIssue {
  code: string;
  severity: VideoChainIssueSeverity;
  message: string;
  segment_index?: number | null;
  event_id?: string | null;
  reference_id?: string | null;
}

export interface VideoChainSourceSpan {
  start_char: number;
  end_char: number;
}

export type VideoChainEventKind =
  | "shot"
  | "visual_action"
  | "camera"
  | "dialogue"
  | "physical_sound"
  | "music_transition"
  | "state_change";

export interface VideoChainEvent {
  id: string;
  kind: VideoChainEventKind;
  start_frame: number;
  end_frame: number;
  description: string;
  subject_ids?: string[];
  one_shot?: boolean;
  must_complete?: boolean;
  resulting_state?: string;
  source_span?: VideoChainSourceSpan | null;
  // The `[Shot N]` number this event was parsed from, in the ROOT prompt's
  // own numbering. Non-null only for `kind: "shot"`; provenance, not what a
  // compiled segment prompt renumbers its own shots to.
  shot_number?: number | null;
  // Quoted spans (dialogue, lyrics, on-screen text) inside `description`.
  // Omit it and the server re-derives it from `description`.
  verbatim?: string[];
}

export interface VideoChainPersistentContext {
  subjects?: string[];
  environment?: string[];
  visual_style?: string[];
  camera_rules?: string[];
  audio_bed?: string[];
  hard_constraints?: string[];
}

export interface VideoChainSegmentState {
  summary?: string;
  subjects?: string[];
  camera?: string;
  lighting?: string;
  ongoing_actions?: string[];
  ongoing_audio?: string[];
}

export type VideoChainReferenceKind = "image" | "video" | "audio";

// A reference and the segments it is bound to. Binding is many-to-many: one
// reference may cover several non-contiguous segments, and one segment may
// carry several references. `VideoChainSegment.reference_ids` is a read-only
// inverse of this, recomputed by the backend on validate.
export type VideoChainReferenceBindingSource = "default_all" | "explicit" | "token_implied";

export interface VideoChainReference {
  id: string;
  kind: VideoChainReferenceKind;
  label: string;
  segment_indices: number[];
  binding_source: VideoChainReferenceBindingSource;
  // The reference token this entry carries in the ROOT prompt, e.g.
  // `<Picture 2>` -- lets the compiler renumber tokens per segment.
  token?: string | null;
}

// Plan-request inventory entry: kind and label only, never file bytes or a path.
export interface VideoChainReferenceInput {
  id: string;
  kind: VideoChainReferenceKind;
  label: string;
  segment_indices?: number[] | null;
  // The token this reference already carries in `root_prompt`. Omit it and
  // the planner derives it from this inventory's order per kind.
  token?: string | null;
}

export type VideoChainContextMode = "timeline" | "manual" | "legacy_repeat";
// Manifest-side seed policy: how `segments[].seed` was actually assigned.
export type VideoChainSeedPolicy = "fixed" | "derived" | "explicit";
// Plan-request-side seed policy: `explicit` cannot be requested here (no field
// on the request carries per-segment seeds); the server answers it with a 400.
// Reach `explicit` by planning with `fixed`/`derived`, then setting
// `segments[].seed` in the editor and re-validating.
export type VideoChainPlanRequestSeedPolicy = "fixed" | "derived";
// How the planner chose the segment boundaries. `fixed` is the shipped
// behaviour: every segment is the cap, the last one is what is left, so a
// client can re-derive a continuation's length from the cap alone.
// `shot_aligned` picks boundaries around the shots, so the lengths differ per
// segment and the manifest is the ONLY source for them (see
// `advanceVideoChain` in videoChain.ts). On a manifest this is the mode that
// was APPLIED, which is `fixed` when there was nothing to align to.
export type VideoChainSegmentLengthMode = "fixed" | "shot_aligned";
// What the planner does with a shot whose frames cross a segment boundary.
// `refuse` is the shipped behaviour and the default: the plan comes back with
// an error naming the shot and the frame it is cut at.
// `assign_to_earlier_segment` gives the whole shot to the earlier segment and
// reports every crossing as a warning.
export type VideoChainBoundaryCrossingPolicy = "refuse" | "assign_to_earlier_segment";
export type VideoChainContinuationMode =
  | "boundary_frame"
  | "pinned_tail"
  | "motion_preroll"
  | "tail_reference_video"
  | "sampler_state";

export interface VideoChainVisualContext {
  mode: "initial" | VideoChainContinuationMode;
  frames?: number | null;
  source_segment_index?: number | null;
  // Frames this segment shares in time with its predecessor: 1 under
  // `boundary_frame`, null for `initial`. `segments[].effective_overlap_frames`
  // stays the authoritative value used in frame arithmetic.
  shared_context_frames?: number | null;
  // `motion_preroll` only: the frames of THIS segment's generated span the
  // anchors sit on (0 = the pre-roll's oldest frame, `shared_context_frames - 1`
  // = the boundary frame), and how many there are. Fixed by the plan so a retry
  // conditions on the same frames.
  anchor_local_frames?: number[] | null;
  anchor_count?: number | null;
}

export interface VideoChainSegment {
  index: number;
  // Global frame this segment's local index 0 reproduces. Null for segment 0.
  anchor_global_frame: number | null;
  owned_start_frame: number;
  owned_end_frame: number;
  // Includes the shared region, so this segment ADDS `generated_span_frames -
  // effective_overlap_frames` new frames (1 under `boundary_frame`).
  generated_span_frames: number;
  // The `total_frames` this segment's generation request asks for. Equals
  // `owned_end_frame` under `boundary_frame`; under a mode that pins a wider
  // overlap the span is rounded up onto the frame grid, so the request asks
  // for one length and `owned_end_frame` states the (longer) one it comes back
  // with. SEND THIS ONE: it is what the plan's arithmetic assumed. Omit it in
  // an edited manifest and the server derives it from `owned_end_frame`.
  requested_total_frames?: number | null;
  prompt: string;
  negative_prompt?: string;
  incoming_state?: VideoChainSegmentState;
  outgoing_state?: VideoChainSegmentState;
  owned_event_ids?: string[];
  reference_ids?: string[];
  seed: number;
  visual_context: VideoChainVisualContext;
  continuation_state_in?: string | null;
  continuation_state_out?: string | null;
  requested_overlap_frames?: number;
  effective_overlap_frames?: number;
  effective_overlap_samples?: number;
  requested_anchor_count?: number;
}

export interface VideoChainManifest {
  manifest_version: number;
  chain_id: string;
  plan_hash: string;
  architecture: string;
  variant?: string | null;
  root_prompt: string;
  root_prompt_hash: string;
  fps: number;
  target_frames: number;
  expected_final_frames: number;
  context_mode: VideoChainContextMode;
  segment_length_mode?: VideoChainSegmentLengthMode;
  continuation_mode: VideoChainContinuationMode;
  seed_policy: VideoChainSeedPolicy;
  root_seed?: number;
  chain_drift_tolerance_frames?: number;
  persistent_context?: VideoChainPersistentContext;
  references?: VideoChainReference[];
  events?: VideoChainEvent[];
  segments: VideoChainSegment[];
  warnings?: VideoChainIssue[];
}

export interface VideoChainPlanRequest {
  architecture: string;
  variant?: string | null;
  root_prompt: string;
  negative_prompt?: string;
  workflow?: string | null;
  target_frames: number;
  fps?: number;
  requested_segment_frames?: number | null;
  // Deliberately has no schema default and is nullable: omitted/null lets the
  // planner resolve it from the canonical timeline (shot-aligned when there is
  // a shot boundary to align to, fixed otherwise). Under `shot_aligned`,
  // `requested_segment_frames` is an upper bound rather than every segment's
  // length. What was applied is `manifest.segment_length_mode`.
  segment_length_mode?: VideoChainSegmentLengthMode | null;
  // Opt-in (default `refuse`). Only ever widens what plans: it decides whether
  // a boundary-crossing shot is an error or a warning, not where the boundaries
  // fall, and it is not part of `plan_hash`.
  boundary_crossing_policy?: VideoChainBoundaryCrossingPolicy;
  // Deliberately has no schema default and is nullable: the server must be
  // able to tell "the caller chose `timeline`" from "the caller chose
  // nothing" -- an omitted/null value is not the same request as `timeline`.
  context_mode?: VideoChainContextMode | null;
  seed_policy?: VideoChainPlanRequestSeedPolicy;
  root_seed?: number;
  continuation_mode?: VideoChainContinuationMode;
  requested_overlap_frames?: number;
  // `motion_preroll` only; a non-zero value with any other mode is a 400.
  requested_anchor_count?: number;
  chain_drift_tolerance_frames?: number;
  references?: VideoChainReferenceInput[];
  canonical_timeline?: {
    persistent_context?: VideoChainPersistentContext;
    events?: VideoChainEvent[];
  } | null;
}

export interface VideoChainSegmentPreview {
  index: number;
  prompt: string;
  negative_prompt?: string;
  global_frame_start: number;
  global_frame_end: number;
  generated_span_frames: number;
  new_output_frames?: number;
  // References bound to this segment. A cost as well as a quality knob:
  // reference rows ride through every denoise step.
  reference_count?: number;
  seed?: number;
}

export interface VideoChainFramePlan {
  target_frames: number;
  expected_final_frames: number;
  overshoot_frames: number;
  segment_frames: number[];
  // The cost side of a shot-aligned plan: how many requests, and how much each
  // one adds to the clip.
  segment_count?: number;
  segment_new_output_frames?: number[];
  segment_length_mode?: VideoChainSegmentLengthMode;
  frame_grid?: string | null;
}

export interface VideoChainPlanResponse {
  success: boolean;
  manifest: VideoChainManifest;
  segments: VideoChainSegmentPreview[];
  frame_plan: VideoChainFramePlan;
  errors: VideoChainIssue[];
  warnings: VideoChainIssue[];
  plan_schema_version: number;
  planner_cache_key?: string | null;
}

export interface VideoChainValidateRequest {
  manifest: VideoChainManifest;
  recompute_plan_hash?: boolean;
}

export interface VideoChainValidateResponse {
  valid: boolean;
  errors: VideoChainIssue[];
  warnings: VideoChainIssue[];
  plan_hash?: string | null;
  manifest?: VideoChainManifest | null;
}

// Build the Chain Manifest. Pure planning: loads no model, generates nothing.
// A 200 with `success: false` is normal — content problems come back as
// `errors` so the plan editor can show them next to the offending segment.
export const planVideoChainRequest = async (
  request: VideoChainPlanRequest
): Promise<VideoChainPlanResponse> =>
  (await api.post("/video-chain/plan", request)).data;

// Re-validate a manifest edited in the plan editor and recompute its
// `plan_hash`. The backend owns that hash; nothing here recomputes it.
export const validateVideoChainManifest = async (
  request: VideoChainValidateRequest
): Promise<VideoChainValidateResponse> =>
  (await api.post("/video-chain/validate", request)).data;

// The temporal-outpaint placements the loaded arch can anchor, from the
// backend's own table. An unknown arch (or a backend that does not serve the
// key) is treated as unconstrained, the same "assume supported" convention as
// archSupportsFeature -- the backend re-validates and answers 400 regardless.
export const videoOutpaintPlacements = (
  caps: ArchCapabilities | null | undefined,
  arch: string | null | undefined
): string[] => {
  const c = arch ? caps?.video_constraints?.[arch] : undefined;
  const placements = c?.outpaint_placements;
  return placements && placements.length ? placements : ["free"];
};

// The audio temporal-outpaint placements the loaded arch can serve
// (POST /generate/outpaint/audio's `placement` field), from the backend's
// own table. UNLIKE `videoOutpaintPlacements`, an unknown/absent arch (e.g.
// ACE-Step, which has no entry at all) returns an EMPTY array rather than a
// fallback placeholder: ACE-Step's placement is a continuous offset, not a
// value from an enumerated set, so there is no "unconstrained enum value" to
// name -- a caller should read an empty array as "no placement selector;
// use the continuous offset/trim controls instead", not as an error.
export const audioOutpaintPlacements = (
  caps: ArchCapabilities | null | undefined,
  arch: string | null | undefined
): string[] => (arch && caps?.audio_outpaint_placements?.[arch]) || [];

// The `music3_repaint_mode` values POST /generate/aud2aud's repaint mode can
// serve for the loaded arch, from the backend's own table. Same "empty, not a
// fallback placeholder" convention as `audioOutpaintPlacements`: ACE-Step has
// no entry at all (its own aud2aud has no such sub-mode), so a caller should
// read an empty array as "no repaint-mode selector for this arch", not as an
// error.
export const aud2audMusic3RepaintModes = (
  caps: ArchCapabilities | null | undefined,
  arch: string | null | undefined
): string[] => (arch && caps?.aud2aud_music3_repaint_modes?.[arch]) || [];

export const fetchArchCapabilities = async (): Promise<ArchCapabilities> =>
  (await api.get("/schema/arch-capabilities")).data;

// Constraint readers, moved to ./archConstraints so this file keeps the
// client. Re-exported so every existing import site is unchanged.
export {
  VIDEO_BLOCK_SWAP_MAX,
  archAcceptsNegativePrompt,
  archDisplayName,
  archSupportsFeature,
  archSupportsRuntimeInt8,
  fitVideoCanvas,
  isOnGridVideoFrameCount,
  isValidVideoFrameCount,
  normalizeUnetQuantization,
  normalizeIrisGenerationSwap,
  normalizeVideoFrames,
  transformerQuantizationLabel,
  unetQuantizationOptions,
  videoCanvasAxisBounds,
  videoCanvasExceedsEnvelope,
  videoCanvasRule,
  videoFrameLabel,
  videoFrameOptions,
  videoMinInferenceSteps,
} from "./archConstraints";
export const isLatentOnlyResult = (result: any): boolean =>
  !!result?.latent_id && !result?.image;

export const getResultFilename = (result: any): string | undefined =>
  result?.image?.filename ?? result?.filename;

export interface ImageResultFile {
  filename: string;
  image?: GeneratedImage;
  groupId?: string;
  role?: string;
}

export const getImageResultFiles = (result: Partial<GenerationResult>): ImageResultFile[] => {
  const images = result.images?.length ? result.images : result.image ? [result.image] : [];
  if (result.groups?.length) {
    const records = new Map(images.map(image => [image.filename, image]));
    const seen = new Set<string>();
    return result.groups.flatMap(group => {
      if (group.filenames.length !== group.roles.length) throw new Error("Incomplete Ming output group.");
      return group.filenames.map((filename, index) => {
        if (!filename || seen.has(filename)) throw new Error("Duplicate or missing Ming output filename.");
        seen.add(filename);
        return { filename, image: records.get(filename), groupId: group.group_id, role: group.roles[index] };
      });
    });
  }
  if (images.length) return images.map(image => ({ filename: image.filename, image }));
  if (result.filenames?.length) return result.filenames.map(filename => ({ filename }));
  return result.filename ? [{ filename: result.filename }] : [];
};

// Playback source for a video result: prefers preview_filename (browser-
// playable H.264 proxy) over filename, which is an FFV1-in-mkv master when
// video_lossless=true. Use for <video src>; getResultFilename stays correct
// for download/"send to" (the master).
export const getResultPlaybackFilename = (result: any): string | undefined =>
  result?.image?.preview_filename ?? getResultFilename(result);

export const getResultSeed = (result: any): number =>
  result?.image?.seed ?? result?.actual_seed ?? -1;

export const getResultAncestralSeed = (result: any): number | null =>
  result?.image?.ancestral_seed ?? result?.actual_ancestral_seed ?? null;

export type Img2TxtTask = "caption" | "caption_tags" | "tags" | "custom";

export interface Img2TxtParams {
  image: File;
  task: Img2TxtTask;
  instruction: string;
  hint_tags: string[];
  max_new_tokens: number;
  do_sample: boolean;
  temperature: number;
  top_p: number;
  top_k: number | null;
  repetition_penalty: number | null;
  seed: number;
  prompt_template_version: number;
  loras: LoRAConfig[];
}

export interface Img2TxtResponse {
  kind: "text";
  task: Img2TxtTask;
  raw_text: string;
  structured: { caption?: string; tags?: string[] } | null;
  parse_warning: string | null;
  effective_instruction: string;
  prompt_template_version: number;
  actual_seed: number;
  model: { type: "sensenova"; source: string | null };
  timing: { preprocess_seconds: number; generation_seconds: number };
  warnings: Array<string | { message?: string }>;
}

export const generateImg2Txt = async (params: Img2TxtParams, requestOptions?: GenerationRequestOptions): Promise<Img2TxtResponse> => {
  const formData = new FormData();
  formData.append("images", params.image, params.image.name || "image");
  formData.append("task", params.task);
  formData.append("instruction", params.instruction);
  formData.append("hint_tags", JSON.stringify(params.hint_tags));
  formData.append("max_new_tokens", String(params.max_new_tokens));
  formData.append("do_sample", String(params.do_sample));
  formData.append("temperature", String(params.temperature));
  formData.append("top_p", String(params.top_p));
  if (params.top_k != null) formData.append("top_k", String(params.top_k));
  if (params.repetition_penalty != null) {
    formData.append("repetition_penalty", String(params.repetition_penalty));
  }
  formData.append("seed", String(params.seed));
  formData.append("prompt_template_version", String(params.prompt_template_version));
  formData.append("loras", JSON.stringify(params.loras || []));
  return (await postGenerationRequest("/generate/img2txt", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  }, requestOptions)).data;
};

export interface StudioRenderUpload {
  assetId: string;
  file: File;
}

/** Queue a server-side render of a Studio timeline. */
export const renderStudioProject = async (
  manifest: Record<string, unknown>,
  uploads: StudioRenderUpload[] = [],
) => {
  const formData = new FormData();
  formData.append("manifest", JSON.stringify(manifest));
  for (const upload of uploads) {
    formData.append("asset_ids", upload.assetId);
    formData.append("asset_files", upload.file, upload.file.name || "studio-media");
  }
  const response = await api.post("/studio/render-jobs", formData, {
    // The request only stages the files and queues the job. The FFmpeg work is
    // polled separately, so this timeout is only a guard for a stalled upload.
    timeout: 600000,
  });
  return response.data;
};

export const getStudioRenderJob = async (jobId: string, signal?: AbortSignal) => {
  const response = await api.get(`/studio/render-jobs/${encodeURIComponent(jobId)}`, { signal });
  return response.data;
};

export const cancelStudioRenderJob = async (jobId: string) => {
  const response = await api.delete(`/studio/render-jobs/${encodeURIComponent(jobId)}`);
  return response.data;
};

export const generateTxt2Img = async (params: GenerationParams, requestOptions?: GenerationRequestOptions) => {
  // Only load ControlNet images if they exist (avoid unnecessary localStorage access)
  const controlnets = (params.controlnets && params.controlnets.length > 0)
    ? await loadControlNetImages(params.controlnets, "txt2img_controlnet_collapsed")
    : params.controlnets;

  assertGenerationRequestCurrent(requestOptions);
  const imageModel = (await getCurrentModel()).model_info as ModelInfo;
  assertGenerationRequestCurrent(requestOptions);
  const paramsWithImages = resolveImageAttention(selectImageParameters({ ...params, controlnets }, imageModel));

  const formData = new FormData();

  appendGenerationScalar(formData, paramsWithImages, "prompt");
  appendGenerationScalar(formData, paramsWithImages, "negative_prompt");
  appendGenerationScalar(formData, paramsWithImages, "steps");
  appendGenerationScalar(formData, paramsWithImages, "cfg_scale");
  // Flow-matching scheduler shift; architecture admission is server-owned.
  appendGenerationScalar(formData, paramsWithImages, "timestep_shift");
  // SenseNova U1.5 second CFG scale; inert without ref_images, ignored elsewhere.
  appendGenerationScalar(formData, paramsWithImages, "img_cfg_scale");
  // SenseNova CFG-overshoot clamp.
  appendGenerationScalar(formData, paramsWithImages, "cfg_norm");
  // SenseNova U1.5 per-phase weight-half CPU eviction; every other architecture ignores it.
  appendGenerationScalar(formData, paramsWithImages, "sensenova_mot_phase_eviction");
  // SenseNova U1.5 per-layer prefix KV cache CPU streaming; every other architecture ignores it.
  appendGenerationScalar(formData, paramsWithImages, "sensenova_kv_cache_streaming");
  appendImageOptimizationFlags(formData, paramsWithImages);
  appendGenerationScalar(formData, paramsWithImages, "qwen_image_21_kv_cache");
  appendMossImageOptions(formData, paramsWithImages.moss_image_options);
  appendImagePartitions(formData, paramsWithImages);
  appendGenerationScalar(formData, paramsWithImages, "sampler");
  appendGenerationScalar(formData, paramsWithImages, "schedule_type");
  appendGenerationScalar(formData, paramsWithImages, "seed");
  appendGenerationScalar(formData, paramsWithImages, "ancestral_seed");
  appendGenerationScalar(formData, paramsWithImages, "width");
  appendGenerationScalar(formData, paramsWithImages, "height");
  appendGenerationScalar(formData, paramsWithImages, "batch_size");
  appendGenerationJson(formData, paramsWithImages, "loras");
  appendGenerationJson(formData, paramsWithImages, "controlnets");
  appendGenerationScalar(formData, paramsWithImages, "prompt_chunking_mode");
  appendGenerationScalar(formData, paramsWithImages, "max_prompt_chunks");
  appendGenerationScalar(formData, paramsWithImages, "developer_mode");
  appendGenerationScalar(formData, paramsWithImages, "cfg_schedule_type");
  appendGenerationScalar(formData, paramsWithImages, "cfg_schedule_min");
  appendGenerationScalar(formData, paramsWithImages, "cfg_schedule_max");
  appendGenerationScalar(formData, paramsWithImages, "cfg_schedule_power");
  appendGenerationScalar(formData, paramsWithImages, "cfg_rescale_snr_alpha");
  appendGenerationScalar(formData, paramsWithImages, "cfg_initial_update_enabled");
  appendGenerationScalar(formData, paramsWithImages, "cfg_initial_update_max_rms");
  appendGenerationScalar(formData, paramsWithImages, "cfg_initial_update_sigma_min");
  appendGenerationScalar(formData, paramsWithImages, "cfg_guidance_interval_enabled");
  appendGenerationScalar(formData, paramsWithImages, "cfg_guidance_interval_sigma_max");
  appendGenerationScalar(formData, paramsWithImages, "negative_attention_routing");
  appendGenerationScalar(formData, paramsWithImages, "negative_attention_scale");
  appendGenerationScalar(formData, paramsWithImages, "initial_noise_lowfreq_strength");
  appendGenerationScalar(formData, paramsWithImages, "initial_noise_lowfreq_grid");
  appendGenerationScalar(formData, paramsWithImages, "dynamic_threshold_percentile");
  appendGenerationScalar(formData, paramsWithImages, "dynamic_threshold_mimic_scale");
  appendGenerationScalar(formData, paramsWithImages, "nag_enable");
  appendGenerationScalar(formData, paramsWithImages, "nag_scale");
  appendGenerationScalar(formData, paramsWithImages, "nag_tau");
  appendGenerationScalar(formData, paramsWithImages, "nag_alpha");
  appendGenerationScalar(formData, paramsWithImages, "nag_sigma_end");
  appendGenerationScalar(formData, paramsWithImages, "nag_negative_prompt");
  formData.append("sparse_attention", resolveSparseAttention(params.sparse_attention));
  formData.append("attention_type", paramsWithImages.attention_type);
  formData.append("attention_impl", paramsWithImages.attention_impl);

  // Quantization
  if (paramsWithImages.unet_quantization && paramsWithImages.unet_quantization !== "none") {
    formData.append("unet_quantization", paramsWithImages.unet_quantization);
  }
  // Quantized GEMM path (already-quantized checkpoints: ideogram4/krea2/anima).
  // Sent ONLY when the user picked an explicit value; omitting it leaves the
  // backend's process-level setting (env var / Settings panel) untouched.
  if (paramsWithImages.quantized_gemm_mode) {
    formData.append("quantized_gemm_mode", paramsWithImages.quantized_gemm_mode);
  }
  // SDXL micro-conditioning original_size override
  appendGenerationScalar(formData, paramsWithImages, "original_size_w");
  appendGenerationScalar(formData, paramsWithImages, "original_size_h");
  if (paramsWithImages.original_size_scale !== undefined && paramsWithImages.original_size_scale !== null) {
    appendGenerationScalar(formData, paramsWithImages, "original_size_scale");
  }
  if (paramsWithImages.text_encoder_quantization && paramsWithImages.text_encoder_quantization !== "none") {
    formData.append("text_encoder_quantization", paramsWithImages.text_encoder_quantization);
  }
  appendGenerationScalar(formData, paramsWithImages, "cpu_text_encoding");

  // torch.compile optimization
  appendImageCompileSelection(formData, paramsWithImages);
  appendGenerationScalar(formData, paramsWithImages, "vae_tiling");
  appendGenerationScalar(formData, paramsWithImages, "vae_tile_threshold");
  appendGenerationScalar(formData, paramsWithImages, "vae_tile_mode");
  appendGenerationScalar(formData, paramsWithImages, "vae_tile_global_norm");
  // Keep model components GPU-resident for the next queued generation (set by the queue dispatcher)
  appendGenerationScalar(formData, paramsWithImages, "keep_models_hot");
  // Color Flatten: chroma-smoothing baked into the saved image at generation time
  appendGenerationScalar(formData, paramsWithImages, "color_flatten_strength");
  // In-loop background hard-flatten (final-step flat-region solid-color replacement)
  appendImageFlattenSelection(formData, paramsWithImages);
  // Spectrum (Adaptive Spectral Feature Forecasting) acceleration (txt2img only in v1;
  // img2img/inpaint backends ignore these until wired)
  appendGenerationScalar(formData, paramsWithImages, "spectrum_enable");
  appendGenerationScalar(formData, paramsWithImages, "fbcache_enable");
  appendGenerationScalar(formData, paramsWithImages, "fbcache_threshold");
  appendGenerationScalar(formData, paramsWithImages, "fbcache_warmup_steps");
  appendGenerationScalar(formData, paramsWithImages, "fbcache_cache_branch");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_w");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_w_decay");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_delta_cap");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_m");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_lam");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_warmup_steps");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_window_size");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_flex_window");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_tail");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_feature_mode");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_cache_branch");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_max_cache");

  // TIPO prompt upsampling
  appendGenerationScalar(formData, paramsWithImages, "use_tipo");
  appendGenerationJson(formData, paramsWithImages, "tipo_config");

  // Preview mode (predicted x0)
  appendGenerationScalar(formData, paramsWithImages, "preview_predicted_x0");
  appendGenerationScalar(formData, paramsWithImages, "preview_decoder");

  // Block Swap (Z-Image Transformer offloading)
  appendGenerationScalar(formData, paramsWithImages, "enable_block_swap");
  appendGenerationScalar(formData, paramsWithImages, "blocks_to_swap");
  appendGenerationScalar(formData, paramsWithImages, "use_pinned_memory");
  appendGenerationScalar(formData, paramsWithImages, "block_swap_h2d_only");
  appendGenerationScalar(formData, paramsWithImages, "block_swap_ring_size");

  appendImageComponentSelection(formData, paramsWithImages);
  // PiD decoder options (only meaningful when vae_path selects a PiD checkpoint;
  // ignored server-side for a normal VAE override / no override)
  appendGenerationScalar(formData, paramsWithImages, "pid_sr_output");
  appendGenerationScalar(formData, paramsWithImages, "pid_use_gemma");
  appendGenerationScalar(formData, paramsWithImages, "pid_low_vram");
  appendGenerationScalar(formData, paramsWithImages, "pid_tile_native");
  appendGenerationScalar(formData, paramsWithImages, "pid_tile_overlap_ratio");
  appendGenerationScalar(formData, paramsWithImages, "pid_fast_large_decode");

  // Loop-generation decode mode (heavy-decoder aware; see loopGenerationInheritance.ts)
  appendGenerationScalar(formData, paramsWithImages, "loop_decode");
  appendGenerationScalar(formData, paramsWithImages, "skip_gallery");

  pruneImageForm(formData, imageModel);
  const response = await postGenerationRequest("/generate/txt2img", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  }, requestOptions);
  return response.data;
};


// ---------------------------------------------------------------------------
// Training-preview generation (in-training LoRA / Full-FT model)
// ---------------------------------------------------------------------------
// Sends a JSON body to the new /generate/txt2img/training-preview endpoint;
// the backend writes a request file in the active training run's output_dir
// and the trainer subprocess picks it up at the next batch boundary.  The
// response is a PNG blob plus a few X-Preview-* headers.

export interface ActiveTrainingInfo {
  run_id: number;
  run_name?: string;
  training_method?: "lora" | "full" | string;
  current_step?: number;
  is_running: boolean;
}

export interface TrainingPreviewParams extends GenerationParams {
  /** Optional explicit run to target.  Backend picks the (sole) active
   *  run if omitted; returns 409 when multiple are active. */
  run_id?: number;
  /** When true, the backend writes the result PNG into outputs/ and
   *  inserts a GeneratedImage row so it appears in the gallery.  The
   *  DB row is tagged with model_name = "training-preview:<run>@step<N>".
   *  Default false (preview blob is transient). */
  save_to_gallery?: boolean;
}

/** Returns { blob, seed, runId } for the rendered image. */
export const generateTxt2ImgTrainingPreview = async (
  params: TrainingPreviewParams,
): Promise<{ blob: Blob; seed?: string; runId?: string; requestId?: string; filename?: string }> => {
  const controlnets = (params.controlnets && params.controlnets.length > 0)
    ? await loadControlNetImages(params.controlnets, "txt2img_controlnet_collapsed")
    : params.controlnets;

  const body = {
    ...params,
    sparse_attention: resolveSparseAttention(params.sparse_attention),
    attention_type: resolveGlobalAttentionType(params.attention_type),
    attention_impl: resolveGlobalAttentionImpl(params.attention_impl),
    controlnets: controlnets || [],
    loras: params.loras || [],
  };

  const response = await api.post("/generate/txt2img/training-preview", body, {
    responseType: "blob",
  });
  return {
    blob: response.data as Blob,
    seed:      response.headers["x-preview-seed"]      as string | undefined,
    runId:     response.headers["x-preview-run-id"]    as string | undefined,
    requestId: response.headers["x-preview-request"]   as string | undefined,
    // Present when save_to_gallery=true and the gallery save succeeded.
    // The URL ``/outputs/<filename>`` is then a stable reference that
    // survives page reload.
    filename:  response.headers["x-preview-filename"]  as string | undefined,
  };
};

/** Lightweight active-training probe.  Returns null when nothing is running.
 *  Used by the generate panel to enable / disable the "Use training model"
 *  toggle. */
export const getActiveTraining = async (): Promise<ActiveTrainingInfo | null> => {
  try {
    const res = await api.get("/training/active");
    // Idle is a 200 whose body carries is_running=false and run_id=null (see
    // routes.py get_active_training), so the idle case is decided on the BODY,
    // not on the status code.
    const data = res.data as Partial<ActiveTrainingInfo> | null;
    if (!data || !data.is_running || data.run_id == null) {
      return null;
    }
    return data as ActiveTrainingInfo;
  } catch (e: unknown) {
    // Backend unreachable, or an older backend still signalling idle with 404.
    return null;
  }
};


// img2img and inpaint variants — same JSON-body pattern as txt2img
// but with base64-encoded init / mask images.

export interface Img2ImgTrainingPreviewParams extends TrainingPreviewParams {
  init_image_base64: string;       // raw base64 or data-URL form, both OK
  denoising_strength?: number;
}

export interface InpaintTrainingPreviewParams extends Img2ImgTrainingPreviewParams {
  mask_image_base64: string;
}

/** Helper: turn a File / Blob / data-URL into a raw base64 string for
 *  the training-preview JSON body. */
export const toBase64 = async (src: File | Blob | string): Promise<string> => {
  if (typeof src === "string") {
    // Already a string — strip data-URL prefix if present, else assume raw base64
    return src.startsWith("data:") ? src.split(",", 2)[1] || "" : src;
  }
  return await new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(reader.error);
    reader.onload = () => {
      const result = String(reader.result);
      resolve(result.startsWith("data:") ? result.split(",", 2)[1] || "" : result);
    };
    reader.readAsDataURL(src);
  });
};

/** Base64-encode an image reference of unknown shape. A queued input image is a
 *  data: URL when the user uploaded it but an /outputs/ or blob: URL once a loop
 *  step patches in the previous result -- toBase64 hands those straight back
 *  unchanged, so they must be fetched to a Blob first. */
export const imageSourceToBase64 = async (src: string): Promise<string> => {
  // fetch("") resolves to the current document, which would be encoded and sent
  // as if it were an image.
  if (!src) throw new Error("imageSourceToBase64: empty image source");
  return src.startsWith("data:") ? toBase64(src) : toBase64(await (await fetch(src)).blob());
};

export const generateImg2ImgTrainingPreview = async (
  params: Img2ImgTrainingPreviewParams,
): Promise<{ blob: Blob; seed?: string; runId?: string; requestId?: string; filename?: string }> => {
  const controlnets = (params.controlnets && params.controlnets.length > 0)
    ? await loadControlNetImages(params.controlnets, "img2img_controlnet_collapsed")
    : params.controlnets;
  const body = {
    ...params,
    sparse_attention: resolveSparseAttention(params.sparse_attention),
    attention_type: resolveGlobalAttentionType(params.attention_type),
    attention_impl: resolveGlobalAttentionImpl(params.attention_impl),
    controlnets: controlnets || [],
    loras: params.loras || [],
  };
  const response = await api.post("/generate/img2img/training-preview", body, {
    responseType: "blob",
  });
  return {
    blob: response.data as Blob,
    seed:      response.headers["x-preview-seed"]      as string | undefined,
    runId:     response.headers["x-preview-run-id"]    as string | undefined,
    requestId: response.headers["x-preview-request"]   as string | undefined,
    // Present when save_to_gallery=true and the gallery save succeeded.
    // The URL ``/outputs/<filename>`` is then a stable reference that
    // survives page reload.
    filename:  response.headers["x-preview-filename"]  as string | undefined,
  };
};

export const generateInpaintTrainingPreview = async (
  params: InpaintTrainingPreviewParams,
): Promise<{ blob: Blob; seed?: string; runId?: string; requestId?: string; filename?: string }> => {
  const controlnets = (params.controlnets && params.controlnets.length > 0)
    ? await loadControlNetImages(params.controlnets, "inpaint_controlnet_collapsed")
    : params.controlnets;
  const body = {
    ...params,
    sparse_attention: resolveSparseAttention(params.sparse_attention),
    attention_type: resolveGlobalAttentionType(params.attention_type),
    attention_impl: resolveGlobalAttentionImpl(params.attention_impl),
    controlnets: controlnets || [],
    loras: params.loras || [],
  };
  const response = await api.post("/generate/inpaint/training-preview", body, {
    responseType: "blob",
  });
  return {
    blob: response.data as Blob,
    seed:      response.headers["x-preview-seed"]      as string | undefined,
    runId:     response.headers["x-preview-run-id"]    as string | undefined,
    requestId: response.headers["x-preview-request"]   as string | undefined,
    // Present when save_to_gallery=true and the gallery save succeeded.
    // The URL ``/outputs/<filename>`` is then a stable reference that
    // survives page reload.
    filename:  response.headers["x-preview-filename"]  as string | undefined,
  };
};


// `image` is optional when `latentId` (or `params.input_latent_id`) is set —
// the backend requires EXACTLY ONE of `image` / `input_latent_id`. Used for
// loop-generation latent passthrough (decodeMode "final-only", see
// loopGenerationInheritance.ts computeLoopDecodeDirective).
export const generateImg2Img = async (
  params: Img2ImgParams,
  image?: File | string | null,
  latentId?: string | null, requestOptions?: GenerationRequestOptions,
) => {
  // Only load ControlNet images if they exist (avoid unnecessary localStorage access)
  const controlnets = (params.controlnets && params.controlnets.length > 0)
    ? await loadControlNetImages(params.controlnets, "img2img_controlnet_collapsed")
    : params.controlnets;

  assertGenerationRequestCurrent(requestOptions);
  const imageModel = (await getCurrentModel()).model_info as ModelInfo;
  assertGenerationRequestCurrent(requestOptions);
  const paramsWithImages = resolveImageAttention(selectImageParameters({ ...params, controlnets }, imageModel));

  const formData = new FormData();

  const effectiveLatentId = latentId ?? paramsWithImages.input_latent_id ?? undefined;

  if (effectiveLatentId) {
    // Latent passthrough: skip the image upload entirely, start denoising
    // from the cached latent instead.
    formData.append("input_latent_id", effectiveLatentId);
  } else {
    if (!image) {
      throw new Error("generateImg2Img requires either an image or a latentId");
    }
    if (typeof image === 'string') {
      const response = await fetch(image);
      const blob = await response.blob();
      formData.append("image", blob, "input.png");
    } else {
      formData.append("image", image);
    }
  }

  appendGenerationScalar(formData, paramsWithImages, "prompt");
  appendGenerationScalar(formData, paramsWithImages, "negative_prompt");
  appendGenerationScalar(formData, paramsWithImages, "steps");
  appendGenerationScalar(formData, paramsWithImages, "cfg_scale");
  // Flow-matching scheduler shift; architecture admission is server-owned.
  appendGenerationScalar(formData, paramsWithImages, "timestep_shift");
  // SenseNova U1.5 second CFG scale; inert without ref_images, ignored elsewhere.
  appendGenerationScalar(formData, paramsWithImages, "img_cfg_scale");
  // SenseNova CFG-overshoot clamp.
  appendGenerationScalar(formData, paramsWithImages, "cfg_norm");
  // SenseNova U1.5 per-phase weight-half CPU eviction; every other architecture ignores it.
  appendGenerationScalar(formData, paramsWithImages, "sensenova_mot_phase_eviction");
  // SenseNova U1.5 per-layer prefix KV cache CPU streaming; every other architecture ignores it.
  appendGenerationScalar(formData, paramsWithImages, "sensenova_kv_cache_streaming");
  appendImageOptimizationFlags(formData, paramsWithImages);
  appendGenerationScalar(formData, paramsWithImages, "qwen_image_21_kv_cache");
  appendMossImageOptions(formData, paramsWithImages.moss_image_options);
  appendImagePartitions(formData, paramsWithImages);
  appendGenerationScalar(formData, paramsWithImages, "denoising_strength");
  appendGenerationScalar(formData, paramsWithImages, "img2img_fix_steps");
  appendGenerationScalar(formData, paramsWithImages, "vae_drift_correction");
  appendGenerationScalar(formData, paramsWithImages, "sampler");
  appendGenerationScalar(formData, paramsWithImages, "schedule_type");
  appendGenerationScalar(formData, paramsWithImages, "seed");
  appendGenerationScalar(formData, paramsWithImages, "ancestral_seed");
  appendGenerationScalar(formData, paramsWithImages, "width");
  appendGenerationScalar(formData, paramsWithImages, "height");
  appendGenerationScalar(formData, paramsWithImages, "resize_mode");
  appendGenerationScalar(formData, paramsWithImages, "resampling_method");
  appendGenerationJson(formData, paramsWithImages, "loras");
  appendGenerationJson(formData, paramsWithImages, "controlnets");
  appendGenerationScalar(formData, paramsWithImages, "prompt_chunking_mode");
  appendGenerationScalar(formData, paramsWithImages, "max_prompt_chunks");
  appendGenerationScalar(formData, paramsWithImages, "developer_mode");
  appendGenerationScalar(formData, paramsWithImages, "cfg_schedule_type");
  appendGenerationScalar(formData, paramsWithImages, "cfg_schedule_min");
  appendGenerationScalar(formData, paramsWithImages, "cfg_schedule_max");
  appendGenerationScalar(formData, paramsWithImages, "cfg_schedule_power");
  appendGenerationScalar(formData, paramsWithImages, "cfg_rescale_snr_alpha");
  appendGenerationScalar(formData, paramsWithImages, "cfg_initial_update_enabled");
  appendGenerationScalar(formData, paramsWithImages, "cfg_initial_update_max_rms");
  appendGenerationScalar(formData, paramsWithImages, "cfg_initial_update_sigma_min");
  appendGenerationScalar(formData, paramsWithImages, "cfg_guidance_interval_enabled");
  appendGenerationScalar(formData, paramsWithImages, "cfg_guidance_interval_sigma_max");
  appendGenerationScalar(formData, paramsWithImages, "negative_attention_routing");
  appendGenerationScalar(formData, paramsWithImages, "negative_attention_scale");
  appendGenerationScalar(formData, paramsWithImages, "dynamic_threshold_percentile");
  appendGenerationScalar(formData, paramsWithImages, "dynamic_threshold_mimic_scale");
  appendGenerationScalar(formData, paramsWithImages, "nag_enable");
  appendGenerationScalar(formData, paramsWithImages, "nag_scale");
  appendGenerationScalar(formData, paramsWithImages, "nag_tau");
  appendGenerationScalar(formData, paramsWithImages, "nag_alpha");
  appendGenerationScalar(formData, paramsWithImages, "nag_sigma_end");
  appendGenerationScalar(formData, paramsWithImages, "nag_negative_prompt");
  formData.append("sparse_attention", resolveSparseAttention(params.sparse_attention));
  formData.append("attention_type", paramsWithImages.attention_type);
  formData.append("attention_impl", paramsWithImages.attention_impl);

  // Block swap (CPU offloading)
  appendGenerationScalar(formData, paramsWithImages, "enable_block_swap");
  appendGenerationScalar(formData, paramsWithImages, "blocks_to_swap");
  appendGenerationScalar(formData, paramsWithImages, "use_pinned_memory");
  appendGenerationScalar(formData, paramsWithImages, "block_swap_h2d_only");
  appendGenerationScalar(formData, paramsWithImages, "block_swap_ring_size");

  // Debug log for quantization
  console.log('[API] img2img unet_quantization:', paramsWithImages.unet_quantization);
  if (paramsWithImages.unet_quantization && paramsWithImages.unet_quantization !== "none") {
    formData.append("unet_quantization", paramsWithImages.unet_quantization);
    console.log('[API] Added unet_quantization to FormData:', paramsWithImages.unet_quantization);
  } else {
    console.log('[API] No quantization or "none" selected');
  }
  // Quantized GEMM path (already-quantized checkpoints: ideogram4/krea2/anima).
  // Sent ONLY when the user picked an explicit value; omitting it leaves the
  // backend's process-level setting (env var / Settings panel) untouched.
  if (paramsWithImages.quantized_gemm_mode) {
    formData.append("quantized_gemm_mode", paramsWithImages.quantized_gemm_mode);
  }

  if (paramsWithImages.text_encoder_quantization && paramsWithImages.text_encoder_quantization !== "none") {
    formData.append("text_encoder_quantization", paramsWithImages.text_encoder_quantization);
  }

  // CPU text encoding
  appendGenerationScalar(formData, paramsWithImages, "cpu_text_encoding");

  // torch.compile optimization
  appendImageCompileSelection(formData, paramsWithImages);
  appendGenerationScalar(formData, paramsWithImages, "vae_tiling");
  appendGenerationScalar(formData, paramsWithImages, "vae_tile_threshold");
  appendGenerationScalar(formData, paramsWithImages, "vae_tile_mode");
  appendGenerationScalar(formData, paramsWithImages, "vae_tile_global_norm");
  // Keep model components GPU-resident for the next queued generation (set by the queue dispatcher)
  appendGenerationScalar(formData, paramsWithImages, "keep_models_hot");
  // Color Flatten: chroma-smoothing baked into the saved image at generation time
  appendGenerationScalar(formData, paramsWithImages, "color_flatten_strength");
  // In-loop background hard-flatten (final-step flat-region solid-color replacement)
  appendImageFlattenSelection(formData, paramsWithImages);
  // Spectrum (Adaptive Spectral Feature Forecasting) acceleration (txt2img only in v1;
  // img2img/inpaint backends ignore these until wired)
  appendGenerationScalar(formData, paramsWithImages, "spectrum_enable");
  appendGenerationScalar(formData, paramsWithImages, "fbcache_enable");
  appendGenerationScalar(formData, paramsWithImages, "fbcache_threshold");
  appendGenerationScalar(formData, paramsWithImages, "fbcache_warmup_steps");
  appendGenerationScalar(formData, paramsWithImages, "fbcache_cache_branch");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_w");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_w_decay");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_delta_cap");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_m");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_lam");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_warmup_steps");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_window_size");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_flex_window");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_tail");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_feature_mode");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_cache_branch");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_max_cache");

  // TIPO prompt upsampling
  appendGenerationScalar(formData, paramsWithImages, "use_tipo");
  appendGenerationJson(formData, paramsWithImages, "tipo_config");

  // Preview mode (predicted x0)
  appendGenerationScalar(formData, paramsWithImages, "preview_predicted_x0");
  appendGenerationScalar(formData, paramsWithImages, "preview_decoder");

  appendImageComponentSelection(formData, paramsWithImages);
  // PiD decoder options (only meaningful when vae_path selects a PiD checkpoint;
  // ignored server-side for a normal VAE override / no override)
  appendGenerationScalar(formData, paramsWithImages, "pid_sr_output");
  appendGenerationScalar(formData, paramsWithImages, "pid_use_gemma");
  appendGenerationScalar(formData, paramsWithImages, "pid_low_vram");
  appendGenerationScalar(formData, paramsWithImages, "pid_tile_native");
  appendGenerationScalar(formData, paramsWithImages, "pid_tile_overlap_ratio");
  appendGenerationScalar(formData, paramsWithImages, "pid_fast_large_decode");

  // Loop-generation decode mode (heavy-decoder aware; see loopGenerationInheritance.ts)
  appendGenerationScalar(formData, paramsWithImages, "loop_decode");
  appendGenerationScalar(formData, paramsWithImages, "skip_gallery");

  appendGenerationScalar(formData, paramsWithImages, "original_size_w");
  appendGenerationScalar(formData, paramsWithImages, "original_size_h");
  appendGenerationScalar(formData, paramsWithImages, "original_size_scale");
  pruneImageForm(formData, imageModel);
  const response = await postGenerationRequest("/generate/img2img", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  }, requestOptions);
  return response.data;
};

export const generateUpscale = async (params: UpscaleParams, image: File | string, requestOptions?: GenerationRequestOptions) => {
  const formData = new FormData();

  if (typeof image === 'string') {
    const response = await fetch(image);
    const blob = await response.blob();
    formData.append("image", blob, "input.png");
  } else {
    formData.append("image", image);
  }

  formData.append("upscaler_backend", params.upscaler_backend || "spandrel");
  if (params.upscaler_model) {
    formData.append("upscaler_model", params.upscaler_model);
  }
  formData.append("scale_factor", String(params.scale_factor ?? 2.0));
  formData.append("pil_resample", params.pil_resample || "lanczos");
  formData.append("tile_size", String(params.tile_size ?? 512));
  formData.append("tile_overlap", String(params.tile_overlap ?? 32));
  formData.append("rtx_vsr_quality", params.rtx_vsr_quality || "high");
  formData.append("unsharp_enable", String(params.unsharp_enable ?? false));
  formData.append("unsharp_radius", String(params.unsharp_radius ?? 2.0));
  formData.append("unsharp_percent", String(params.unsharp_percent ?? 100));
  formData.append("unsharp_threshold", String(params.unsharp_threshold ?? 3));

  // Diffusion tile upscale
  if (params.upscaler_backend === "diffusion") {
    formData.append("prompt", params.prompt || "");
    formData.append("negative_prompt", params.negative_prompt || "");
    formData.append("diffusion_denoising_strength", String(params.diffusion_denoising_strength ?? 0.3));
    formData.append("steps", String(params.steps ?? 20));
    formData.append("cfg_scale", String(params.cfg_scale ?? 7.0));
    formData.append("sampler", params.sampler || "euler");
    formData.append("schedule_type", params.schedule_type || "uniform");
    formData.append("sparse_attention", resolveSparseAttention(params.sparse_attention));
  formData.append("attention_type", resolveGlobalAttentionType(params.attention_type));
    formData.append("attention_impl", resolveGlobalAttentionImpl(params.attention_impl));
    formData.append("seed", String(params.seed ?? -1));
    formData.append("diffusion_pre_upscale_mode", params.diffusion_pre_upscale_mode || "pil");
  }

  const response = await postGenerationRequest("/generate/upscale", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  }, requestOptions);
  return response.data;
};

export const fetchUpscalerModels = async (): Promise<{ models: UpscalerModelInfo[] }> => {
  const response = await api.get("/models/upscalers");
  return response.data;
};


export interface VaeEntry {
  name: string;
  path: string;
  arch?: string | null;
  latent_channels?: number | null;
  vae_class?: string | null;
  scale_spatial?: number | null;
  scale_temporal?: number | null;
  // "autoencoder" (normal VAE) | "pid_decoder" (PiD Pixel Diffusion Decoder checkpoint)
  kind?: string | null;
  // Present only for a VAE exported by a SushiUI VAE fine-tune (read from its
  // sushi_vae_training.json sidecar); absent for every other candidate.
  training?: VaeTrainingProvenance | null;
}

export interface VaeTrainingProvenance {
  produced_by?: string | null;
  run_id?: number | null;
  run_name?: string | null;
  step?: number | null;
  // True when the ENCODER was fine-tuned too: this VAE encodes to a different
  // latent distribution than the base model's VAE, so it is not a drop-in
  // replacement (latent caches / LoRAs built against the base VAE do not match).
  // TRI-STATE: null/undefined means a partial sidecar did not record it —
  // render that as unknown, never as "encoder frozen".
  encoder_trained?: boolean | null;
  // True for the EMA export, false for its "_noema" (live weights) sibling.
  // Tri-state for the same reason as encoder_trained.
  ema_applied?: boolean | null;
  base_vae_path?: string | null;
}

export interface TextEncoderEntry {
  name: string;
  path: string;
  arch?: string | null;
  out_dim?: number | null;
  te_type?: string | null;
}

export const fetchVaes = async (signal?: AbortSignal): Promise<{ vaes: VaeEntry[] }> => {
  const response = await api.get("/models/vaes", { signal });
  return response.data;
};

export const fetchTextEncoders = async (): Promise<{ text_encoders: TextEncoderEntry[] }> => {
  const response = await api.get("/models/text_encoders");
  return response.data;
};

// A recorded measurement of one (text encoder, projection) pairing against a
// released encoder. Absent from the listing (null) means unmeasured, which is
// not the same as measured-and-equal.
export interface MiniMaxH3TeAgreement {
  reference: string;
  cosine: number;
  rel_rms: number;
  rel_rms_floor: number;
  presentations: number;
  /**
   * The projection this was measured WITH. The record is keyed by the
   * (encoder, projection) pair, so a number measured for one projection says
   * nothing about the encoder driven through another -- callers must check
   * this against the projection actually selected before presenting it.
   */
  projection: string;
}

// One `clip_projections/` file that declares a given encoder's width. `usable`
// is the backend's own pairing gates run with this file named, so an entry with
// a matching d_in but a wrong d_out or tap is listed with `reason` rather than
// dropped.
export interface MiniMaxH3ProjectionCandidate {
  path: string;
  name: string;
  d_in: number;
  d_out: number;
  tap: number;
  usable: boolean;
  reason: string | null;
}

export interface MiniMaxH3TextEncoderEntry {
  path: string;
  name: string;
  size_bytes: number;
  compatible: boolean;
  variant: string | null;
  reason: string;
  // Null for the released 32B encoders, which carry no converted-encoder metadata.
  requires_projection: boolean | null;
  hidden_size: number | null;
  num_hidden_layers: number | null;
  // What auto-discovery would adopt (null when none or several match), the
  // refusal when it is null, and the set to choose from.
  projection?: string | null;
  projection_reason?: string | null;
  projection_candidates?: MiniMaxH3ProjectionCandidate[];
  agreement: MiniMaxH3TeAgreement | null;
}

export interface MiniMaxH3ClipProjectionEntry {
  path: string;
  name: string;
  size_bytes: number;
  d_in: number;
  d_out: number;
  tap: number;
}

export interface MiniMaxH3TextEncodersResponse {
  // What the loader would pick if no text_encoder_file is sent, and why.
  selected: string | null;
  selected_reason: string;
  text_encoders: MiniMaxH3TextEncoderEntry[];
  clip_projections: MiniMaxH3ClipProjectionEntry[];
}

// modelPath is either the DiT file or the model tree root.
export const fetchMiniMaxH3TextEncoders = async (
  modelPath: string
): Promise<MiniMaxH3TextEncodersResponse> => {
  const response = await api.get("/models/minimax-h3/text-encoders", {
    params: { model_path: modelPath },
  });
  return response.data;
};

/** What `loadModel`'s 7th argument sends. Omit it entirely for a plain load. */
export interface MiniMaxH3HybridLoadRequest {
  /** Absolute path of the overlay DiT. Without it nothing hybrid is sent. */
  overlay_file: string;
  preset?: "block_range_adaln";
  block_range_start?: number;
  /** Inclusive. */
  block_range_end?: number;
  final_adaln_from_overlay?: boolean;
}

export interface MiniMaxH3HybridOverlayCandidate {
  path: string;
  name: string;
  variant: string | null;
  size_bytes: number;
  // The loader's own preflight, run against this base over every block, so a
  // compatible entry stays compatible for any range the user then picks. It is
  // taken with final_adaln_from_overlay OFF, and that toggle selects a key the
  // check never looked at, so turning it on can still be refused at load.
  compatible: boolean;
  reason: string | null;
  /** Stable code of that refusal, the same set POST /models/load 400s with. */
  refusal_code: string | null;
  quantization_format: string | null;
  num_blocks: number | null;
}

export interface MiniMaxH3HybridOverlaysResponse {
  base: {
    path: string;
    name: string;
    variant: string | null;
    /** block_range_end is inclusive, so the last valid value is this minus one. */
    num_blocks: number;
  };
  checked_block_range: [number, number];
  overlays: MiniMaxH3HybridOverlayCandidate[];
  // The backend's own defaults for the hybrid load fields. Served here rather
  // than from /schema/* because a block range only means something beside
  // base.num_blocks.
  defaults: {
    preset: string;
    presets: string[];
    block_range_start: number;
    block_range_end: number;
    final_adaln_from_overlay: boolean;
  };
}

// modelPath is the BASE: either the DiT file or the model tree root.
export const fetchMiniMaxH3HybridOverlays = async (
  modelPath: string
): Promise<MiniMaxH3HybridOverlaysResponse> => {
  const response = await api.get("/models/minimax-h3/hybrid-overlays", {
    params: { model_path: modelPath },
  });
  return response.data;
};

/**
 * Reference-bank job document. Before the first build of a backend process it
 * is just `{ state: "idle" }`.
 */
export interface MiniMaxH3ReferenceBankJob {
  job_id?: string;
  state: "idle" | "running" | "completed" | "cancelled" | "failed";
  reference?: string | null;
  /** Presentations encoded so far, and the suite corpus size (0 until the first). */
  processed?: number;
  total?: number;
  message?: string;
  error?: string | null;
  result?: Record<string, any> | null;
  started_at?: number;
  finished_at?: number | null;
}

export interface MiniMaxH3ReferenceBankSummary {
  reference: string;
  suite_version: string;
  presentations: number;
  token_total?: number;
  hidden_size?: number;
  built_at?: string | null;
  /** A bank built from another released encoder does not answer for this one. */
  is_loaded_encoder: boolean;
}

export interface MiniMaxH3StoredMeasurement {
  encoder: string | null;
  projection: string | null;
  reference: string | null;
  cosine: number | null;
  cosine_baseline: number | null;
  rel_rms: number | null;
  rel_rms_baseline: number | null;
  presentations: number | null;
  /** `token_refiner` is the view the packed sequence actually contains. */
  stage: "token_refiner" | "raw";
  suite_version?: string;
  measured_at?: string | null;
}

export interface MiniMaxH3TeAgreementStatus {
  supported: boolean;
  can_build: boolean;
  reason: string | null;
  model_path: string | null;
  loaded: {
    text_encoder: string | null;
    text_encoder_path: string | null;
    projection: string | null;
    is_substitute: boolean;
    /** The backend's one wording for a substituted pairing; null for a released encoder. */
    substitution: string | null;
  } | null;
  suite: { version: string | null; prompts: number; digest: string | null };
  /** Measured cost of one build, for the suite version named here. */
  cost: {
    suite_version: string;
    seconds: number;
    host_ram_gib_min: number;
    host_ram_gib_max: number;
    stored_mb: number;
  };
  bank: MiniMaxH3ReferenceBankSummary | null;
  banks: MiniMaxH3ReferenceBankSummary[];
  measurements: MiniMaxH3StoredMeasurement[];
  measurements_reason: string | null;
  job: MiniMaxH3ReferenceBankJob;
}

export const getMiniMaxH3TeAgreement = async (
  modelPath?: string
): Promise<MiniMaxH3TeAgreementStatus> => {
  const response = await api.get("/models/minimax-h3/te-agreement", {
    params: modelPath ? { model_path: modelPath } : undefined,
  });
  return response.data;
};

/**
 * Start the bank build. Throws on 409 while a generation, a training run, a
 * model-state mutation or another build is in flight, and on 400 when the
 * loaded encoder is a substitute or is not the one named here.
 */
export const startMiniMaxH3ReferenceBank = async (
  textEncoderPath: string
): Promise<MiniMaxH3ReferenceBankJob> => {
  const response = await api.post("/models/minimax-h3/te-agreement/reference-bank", {
    text_encoder_path: textEncoderPath,
  });
  return response.data;
};

export const cancelMiniMaxH3ReferenceBank = async (): Promise<MiniMaxH3ReferenceBankJob> => {
  const response = await api.delete("/models/minimax-h3/te-agreement/reference-bank");
  return response.data;
};


// txt2vid: JSON POST /generate/txt2vid. Response is the standard
// GenerationResponse ({ success, image, actual_seed, warnings }); image.filename
// is an .mp4 file under /outputs/.
export const generateTxt2Vid = async (params: Txt2VidParams, requestOptions?: GenerationRequestOptions) => {
  assertGenerationRequestCurrent(requestOptions);
  const generationModel = (await getCurrentModel()).model_info as ModelInfo;
  assertGenerationRequestCurrent(requestOptions);
  params = selectGenerationParameters(params, generationModel, "video");
  const body = {
    prompt: params.prompt,
    negative_prompt: params.negative_prompt,
    width: params.width,
    height: params.height,
    num_frames: params.num_frames,
    frame_rate: params.frame_rate,
    num_inference_steps: params.num_inference_steps,
    guidance_scale: params.guidance_scale,
    seed: params.seed,
    num_videos_per_prompt: params.num_videos_per_prompt,
    max_sequence_length: params.max_sequence_length,
    audio_enable: params.audio_enable,
    vae_path: params.vae_path,
    text_encoder_path: params.text_encoder_path,
    // `=== "none" -> null` mirrors img2vid, video outpaint and all four image
    // senders: "none" is the UI's spelling of "no quantization", and a "none"
    // persisted in localStorage by an older build would otherwise be sent as a
    // value and come back as an `unsupported_param` warning on every txt2vid.
    unet_quantization:
      params.unet_quantization && params.unet_quantization !== "none"
        ? params.unet_quantization
        : null,
    quantized_gemm_mode: params.quantized_gemm_mode ?? null,
    sparse_attention: resolveSparseAttention(params.sparse_attention),
    attention_type: resolveGlobalAttentionType(params.attention_type),
    attention_method: resolveGlobalAttentionMethod(params.attention_method),
    h3_attention_temporal_radius: params.h3_attention_temporal_radius,
    h3_attention_spatial_radius: params.h3_attention_spatial_radius,
    h3_sol_attention_tau: params.h3_sol_attention_tau,
    h3_sol_attention_threshold_type: params.h3_sol_attention_threshold_type,
    h3_sol_attention_dense_steps: params.h3_sol_attention_dense_steps,
    h3_sol_attention_dense_layers: params.h3_sol_attention_dense_layers,
    h3_sol_attention_kv_splits: params.h3_sol_attention_kv_splits,
    loras: params.loras,
    // Acceleration (block swap / FBCache / Spectrum) -- same fields/defaults
    // as /generate/outpaint/video and /generate/inpaint/video.
    blocks_to_swap: params.blocks_to_swap,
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
    // Video chain provenance -- present only when this request is a chain's
    // first segment (design §13).
    ...chainProvenanceBody(params),
  };

  pruneGenerationPayload(body, generationModel, "video");
  const response = await postGenerationRequest("/generate/txt2vid", body, undefined, requestOptions);
  return response.data;
};

// img2vid: multipart POST /generate/img2vid with an uploaded keyframe `image`.
// Every IMG2VID field is appended explicitly (CLAUDE.md param-threading).
// `image` is nullable because the endpoint's `image` part is optional when an
// `input_audio` track is sent: a pinned track conditions the clip on its own
// (MiniMax-H3). Sending neither is a 400 that points at /generate/txt2vid.
export const generateImg2Vid = async (
  params: Img2VidParams,
  image: File | string | null, requestOptions?: GenerationRequestOptions,
) => {
  assertGenerationRequestCurrent(requestOptions);
  const generationModel = (await getCurrentModel()).model_info as ModelInfo;
  assertGenerationRequestCurrent(requestOptions);
  params = selectGenerationParameters(params, generationModel, "video");
  const formData = new FormData();

  if (typeof image === "string") {
    const response = await fetch(image);
    const blob = await response.blob();
    formData.append("image", blob, "keyframe.png");
  } else if (image) {
    formData.append("image", image);
  }

  appendGenerationScalar(formData, params, "prompt");
  appendGenerationScalar(formData, params, "negative_prompt");
  appendGenerationScalar(formData, params, "width");
  appendGenerationScalar(formData, params, "height");
  appendGenerationScalar(formData, params, "num_frames");
  appendGenerationScalar(formData, params, "frame_rate");
  appendGenerationScalar(formData, params, "num_inference_steps");
  appendGenerationScalar(formData, params, "guidance_scale");
  appendGenerationScalar(formData, params, "seed");
  appendGenerationScalar(formData, params, "num_videos_per_prompt");
  appendGenerationScalar(formData, params, "max_sequence_length");
  appendGenerationScalar(formData, params, "audio_enable");
  if (params.vae_path) {
    appendGenerationScalar(formData, params, "vae_path");
  }
  if (params.text_encoder_path) {
    appendGenerationScalar(formData, params, "text_encoder_path");
  }
  // `&& !== "none"` mirrors the image senders: "none" is the UI's spelling of
  // "no quantization" and must not be sent as a value.
  if (params.unet_quantization && params.unet_quantization !== "none") {
    formData.append("unet_quantization", params.unet_quantization);
  }
  if (params.quantized_gemm_mode) {
    formData.append("quantized_gemm_mode", params.quantized_gemm_mode);
  }
  formData.append("sparse_attention", resolveSparseAttention(params.sparse_attention));
  formData.append("attention_type", resolveGlobalAttentionType(params.attention_type));
  formData.append("attention_method", resolveGlobalAttentionMethod(params.attention_method));
  appendGenerationScalar(formData, params, "h3_attention_temporal_radius");
  appendGenerationScalar(formData, params, "h3_attention_spatial_radius");
  appendGenerationScalar(formData, params, "h3_sol_attention_tau");
  appendGenerationScalar(formData, params, "h3_sol_attention_threshold_type");
  appendGenerationScalar(formData, params, "h3_sol_attention_dense_steps");
  appendGenerationScalar(formData, params, "h3_sol_attention_dense_layers");
  appendGenerationScalar(formData, params, "h3_sol_attention_kv_splits");
  // Optional LAST-frame keyframe (MiniMax-H3 fl2va). Same File-or-data-URL
  // handling as `image` above; omitted entirely when null/undefined, which is
  // what makes the backend's `File(None)` sentinel mean "no end anchor".
  if (params.last_frame_image) {
    if (typeof params.last_frame_image === "string") {
      const lastResponse = await fetch(params.last_frame_image);
      const lastBlob = await lastResponse.blob();
      formData.append("last_frame_image", lastBlob, "last_frame.png");
    } else {
      appendGenerationScalar(formData, params, "last_frame_image");
    }
  }
  // Omitted placements use backend defaults; explicit frame zero is preserved.
  appendGenerationScalar(formData, params, "input_image_frame_index");
  // Additional anchors, as two POSITIONAL lists: entry n of
  // keyframe_frame_indices is the placement of entry n of keyframe_images. Both
  // are appended in the same loop so the pairing cannot drift; a mismatch is a
  // 400 server-side.
  for (const keyframe of params.keyframes ?? []) {
    if (!keyframe || !keyframe.image) continue;
    if (typeof keyframe.image === "string") {
      const keyframeResponse = await fetch(keyframe.image);
      const keyframeBlob = await keyframeResponse.blob();
      formData.append("keyframe_images", keyframeBlob, "keyframe.png");
    } else {
      formData.append("keyframe_images", keyframe.image);
    }
    formData.append("keyframe_frame_indices", String(keyframe.frame_index));
  }
  // The ia2v track. Appended only when there is one, so the backend's
  // `File(None)` sentinel keeps meaning "generate the soundtrack jointly".
  // There is no offset or length to send with it: the pin covers the whole
  // clip, and a track shorter than the clip is refused server-side rather than
  // padded.
  if (params.input_audio) {
    appendGenerationScalar(formData, params, "input_audio");
  }
  appendGenerationJson(formData, params, "loras");
  // Acceleration (block swap / FBCache / Spectrum) -- same fields/defaults as
  // /generate/outpaint/video and /generate/inpaint/video.
  appendGenerationScalar(formData, params, "blocks_to_swap");
  appendGenerationScalar(formData, params, "fuse_output_proj");
  appendGenerationScalar(formData, params, "fbcache_enable");
  appendGenerationScalar(formData, params, "fbcache_threshold");
  appendGenerationScalar(formData, params, "fbcache_warmup_steps");
  appendGenerationScalar(formData, params, "spectrum_enable");
  appendGenerationScalar(formData, params, "spectrum_w");
  appendGenerationScalar(formData, params, "spectrum_w_decay");
  appendGenerationScalar(formData, params, "spectrum_delta_cap");
  appendGenerationScalar(formData, params, "spectrum_m");
  appendGenerationScalar(formData, params, "spectrum_lam");
  appendGenerationScalar(formData, params, "spectrum_warmup_steps");
  appendGenerationScalar(formData, params, "spectrum_window_size");
  appendGenerationScalar(formData, params, "spectrum_flex_window");
  appendGenerationScalar(formData, params, "spectrum_tail");
  appendGenerationScalar(formData, params, "spectrum_max_cache");
  // Chain provenance -- present only when this request is a chain's first
  // segment (design §13).
  appendChainProvenance(formData, params);

  pruneGenerationPayload(formData, generationModel, "video");
  const response = await postGenerationRequest("/generate/img2vid", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  }, requestOptions);
  return response.data;
};

// ref2vid: multipart POST /generate/ref2vid — MiniMax-H3's `ref2va` workflow,
// which needs the ref2va transformer variant loaded (the fl2va one serves
// txt2vid/img2vid/outpaint and is refused here by name).
//
// The ORDER of each list is semantic: it labels the references in the prompt
// presentation (<Picture i> / <Audio j> / <Video k>) and lays them out on the
// packed sequence's rotary clock, so the arrays are sent in the order the user
// arranged them and are never sorted or regrouped here.
export const generateRef2Vid = async (
  params: Ref2VidParams,
  references: MiniMaxH3References, requestOptions?: GenerationRequestOptions,
) => {
  assertGenerationRequestCurrent(requestOptions);
  const generationModel = (await getCurrentModel()).model_info as ModelInfo;
  assertGenerationRequestCurrent(requestOptions);
  params = selectGenerationParameters(params, generationModel, "video");
  const formData = new FormData();

  appendGenerationScalar(formData, params, "prompt");
  appendGenerationScalar(formData, params, "negative_prompt");
  appendGenerationScalar(formData, params, "width");
  appendGenerationScalar(formData, params, "height");
  appendGenerationScalar(formData, params, "num_frames");
  appendGenerationScalar(formData, params, "frame_rate");
  appendGenerationScalar(formData, params, "num_inference_steps");
  appendGenerationScalar(formData, params, "guidance_scale");
  appendGenerationScalar(formData, params, "seed");
  appendGenerationScalar(formData, params, "num_videos_per_prompt");
  appendGenerationScalar(formData, params, "max_sequence_length");
  appendGenerationScalar(formData, params, "audio_enable");
  appendGenerationScalar(formData, params, "reference_image_size");
  if (params.vae_path) {
    appendGenerationScalar(formData, params, "vae_path");
  }
  if (params.text_encoder_path) {
    appendGenerationScalar(formData, params, "text_encoder_path");
  }
  if (params.unet_quantization && params.unet_quantization !== "none") {
    formData.append("unet_quantization", params.unet_quantization);
  }
  if (params.quantized_gemm_mode) {
    formData.append("quantized_gemm_mode", params.quantized_gemm_mode);
  }
  formData.append("sparse_attention", resolveSparseAttention(params.sparse_attention));
  formData.append("attention_type", resolveGlobalAttentionType(params.attention_type));
  formData.append("attention_method", resolveGlobalAttentionMethod(params.attention_method));
  appendGenerationScalar(formData, params, "h3_attention_temporal_radius");
  appendGenerationScalar(formData, params, "h3_attention_spatial_radius");
  appendGenerationScalar(formData, params, "h3_sol_attention_tau");
  appendGenerationScalar(formData, params, "h3_sol_attention_threshold_type");
  appendGenerationScalar(formData, params, "h3_sol_attention_dense_steps");
  appendGenerationScalar(formData, params, "h3_sol_attention_dense_layers");
  appendGenerationScalar(formData, params, "h3_sol_attention_kv_splits");

  // The reference files. Each list keeps its order; a video's soundtrack is
  // positional, so a video with no sound sends an EMPTY part to hold its slot
  // (the backend treats a part with no filename as absent).
  (references.images || []).forEach((file) => formData.append("reference_images", file));
  (references.videos || []).forEach((file) => formData.append("reference_videos", file));
  if ((references.videoAudios || []).some((file) => file)) {
    (references.videos || []).forEach((_video, index) => {
      const soundtrack = (references.videoAudios || [])[index];
      formData.append(
        "reference_video_audios",
        soundtrack ?? new File([], ""),
      );
    });
  }
  (references.audios || []).forEach((file) => formData.append("reference_audios", file));

  // C5: optional keyframe anchors, laid out AFTER the reference blocks --
  // same positional-pair sender as generateImg2Vid's.
  for (const keyframe of params.keyframes ?? []) {
    if (!keyframe || !keyframe.image) continue;
    if (typeof keyframe.image === "string") {
      const keyframeResponse = await fetch(keyframe.image);
      const keyframeBlob = await keyframeResponse.blob();
      formData.append("keyframe_images", keyframeBlob, "keyframe.png");
    } else {
      formData.append("keyframe_images", keyframe.image);
    }
    formData.append("keyframe_frame_indices", String(keyframe.frame_index));
  }
  appendGenerationJson(formData, params, "loras");
  // Acceleration (block swap / FBCache / Spectrum) -- same fields/defaults as
  // /generate/outpaint/video and /generate/inpaint/video.
  appendGenerationScalar(formData, params, "blocks_to_swap");
  appendGenerationScalar(formData, params, "fuse_output_proj");
  appendGenerationScalar(formData, params, "fbcache_enable");
  appendGenerationScalar(formData, params, "fbcache_threshold");
  appendGenerationScalar(formData, params, "fbcache_warmup_steps");
  appendGenerationScalar(formData, params, "spectrum_enable");
  appendGenerationScalar(formData, params, "spectrum_w");
  appendGenerationScalar(formData, params, "spectrum_w_decay");
  appendGenerationScalar(formData, params, "spectrum_delta_cap");
  appendGenerationScalar(formData, params, "spectrum_m");
  appendGenerationScalar(formData, params, "spectrum_lam");
  appendGenerationScalar(formData, params, "spectrum_warmup_steps");
  appendGenerationScalar(formData, params, "spectrum_window_size");
  appendGenerationScalar(formData, params, "spectrum_flex_window");
  appendGenerationScalar(formData, params, "spectrum_tail");
  appendGenerationScalar(formData, params, "spectrum_max_cache");
  // Chain provenance -- present only when this request is a chain's first
  // segment (design §13).
  appendChainProvenance(formData, params);

  pruneGenerationPayload(formData, generationModel, "video");
  const response = await postGenerationRequest("/generate/ref2vid", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  }, requestOptions);
  return response.data;
};


// txt2aud: JSON POST /generate/txt2aud. Response is the standard
// GenerationResponse ({ success, image, actual_seed, warnings }); image.filename
// is a .flac file under /outputs/.
export const generateTxt2Aud = async (params: Txt2AudParams, requestOptions?: GenerationRequestOptions) => {
  assertGenerationRequestCurrent(requestOptions);
  const generationModel = (await getCurrentModel()).model_info as ModelInfo;
  assertGenerationRequestCurrent(requestOptions);
  params = selectGenerationParameters(params, generationModel, "audio");
  const body = {
    prompt: params.prompt,
    lyrics: params.lyrics,
    audio_duration: params.audio_duration,
    seed: params.seed,
    inference_steps: params.inference_steps,
    guidance_scale: params.guidance_scale,
    shift: params.shift,
    sampler_mode: params.sampler_mode,
    vocal_language: params.vocal_language,
    // Undefined omits the JSON field, preserving architecture-specific defaults.
    num_inference_steps: params.num_inference_steps,
    flow_guidance_scale: params.flow_guidance_scale,
    yue2_nar_kv_cache: params.yue2_nar_kv_cache,
    yue2_cot: params.yue2_cot,
    yue2_abc: params.yue2_abc,
    yue2_abc_max_tokens: params.yue2_abc_max_tokens,
    temperature: params.temperature,
    top_p: params.top_p,
    top_k: params.top_k,
    repetition_penalty: params.repetition_penalty,
    vae_decode_mode: params.vae_decode_mode,
    vae_tile_frames: params.vae_tile_frames,
    ace_music_auto_duration: params.ace_music_auto_duration,
    ace_music_abc: params.ace_music_abc,
    ace_music_score: params.ace_music_score,
    ace_music_bpm: params.ace_music_bpm,
    ace_music_keyscale: params.ace_music_keyscale,
    ace_music_timesignature: params.ace_music_timesignature,
    ace_music_language: params.ace_music_language,
    ace_music_sampler: params.ace_music_sampler,
    ace_music_steps: params.ace_music_steps,
    ace_music_render_mode: params.ace_music_render_mode,
    ace_music_redo: params.ace_music_redo,
    ace_music_loop_depth: params.ace_music_loop_depth,
    ace_music_decoder_half: params.ace_music_decoder_half,
    ace_music_listening_master: params.ace_music_listening_master,
    keep_models_hot: params.keep_models_hot,
    ace_music_penalty_window: params.ace_music_penalty_window,
    ace_music_end_allowance_sec: params.ace_music_end_allowance_sec,
    ace_music_end_fade_sec: params.ace_music_end_fade_sec,
    ace_music_head_silence_sec: params.ace_music_head_silence_sec,
    ace_music_tail_silence_sec: params.ace_music_tail_silence_sec,
    loras: params.loras,
    // `=== "none" -> null` mirrors every other sender: "none" is the UI's
    // spelling of "no quantization", and sending it as a value would come back
    // as an `unsupported_param` warning on every txt2aud.
    unet_quantization:
      params.unet_quantization && params.unet_quantization !== "none"
        ? params.unet_quantization
        : null,
    quantized_gemm_mode: params.quantized_gemm_mode ?? null,
    blocks_to_swap: params.blocks_to_swap,
    use_pinned_memory: params.use_pinned_memory,
    block_swap_ring_size: params.block_swap_ring_size,
  };

  pruneGenerationPayload(body, generationModel, "audio");
  const response = await postGenerationRequest("/generate/txt2aud", body, undefined, requestOptions);
  return response.data;
};

// aud2aud (cover): multipart POST /generate/aud2aud with an uploaded
// `reference_audio` clip. Every AUD2AUD field is appended explicitly
// (CLAUDE.md param-threading), mirroring generateImg2Vid's FormData construction.
export const generateAud2Aud = async (params: Aud2AudParams, referenceAudio: File | string, requestOptions?: GenerationRequestOptions) => {
  assertGenerationRequestCurrent(requestOptions);
  const generationModel = (await getCurrentModel()).model_info as ModelInfo;
  assertGenerationRequestCurrent(requestOptions);
  params = selectGenerationParameters(params, generationModel, "audio");
  const formData = new FormData();

  if (typeof referenceAudio === "string") {
    const response = await fetch(referenceAudio);
    const blob = await response.blob();
    formData.append("reference_audio", blob, "reference.wav");
  } else {
    formData.append("reference_audio", referenceAudio);
  }

  appendGenerationScalar(formData, params, "prompt");
  appendGenerationScalar(formData, params, "lyrics");
  appendGenerationScalar(formData, params, "seed");
  appendGenerationScalar(formData, params, "inference_steps");
  appendGenerationScalar(formData, params, "guidance_scale");
  appendGenerationScalar(formData, params, "shift");
  appendGenerationScalar(formData, params, "cover_strength");
  appendGenerationScalar(formData, params, "vocal_language");
  appendGenerationJson(formData, params, "loras");
  appendGenerationScalar(formData, params, "mode");
  appendGenerationScalar(formData, params, "repaint_start");
  appendGenerationScalar(formData, params, "repaint_end");
  // MiniMax Music 3 repaint only. Appended ONLY when set (CLAUDE.md
  // "sending null is not omitting it" -- an always-sent `music3_repaint_mode`
  // would land in FastAPI's bound value regardless of what the arch's own
  // overlay would otherwise resolve, and the pipeline backend raises a
  // ValidationError on `num_inference_steps`/`flow_guidance_scale` being
  // `None`, which an unconditional `?? 30`/`?? 1.7` literal here would defeat
  // for a pre-update queued item). Mirrors generateOutpaintAudio's identical
  // convention for its own MiniMax Music 3 -only fields.
  if (params.music3_repaint_mode) {
    appendGenerationScalar(formData, params, "music3_repaint_mode");
  }
  if (params.num_inference_steps !== undefined) {
    appendGenerationScalar(formData, params, "num_inference_steps");
  }
  if (params.flow_guidance_scale !== undefined) {
    appendGenerationScalar(formData, params, "flow_guidance_scale");
  }
  appendGenerationScalar(formData, params, "ace_music_repaint_mode");
  if (params.ace_music_edit_score) {
    appendGenerationScalar(formData, params, "ace_music_edit_score");
  }
  if (params.ace_music_edit_lyrics) {
    appendGenerationScalar(formData, params, "ace_music_edit_lyrics");
  }
  appendGenerationScalar(formData, params, "ace_music_reference_strength");
  appendGenerationScalar(formData, params, "ace_music_reference_start_sec");
  appendGenerationScalar(formData, params, "ace_music_reference_seconds");
  appendGenerationScalar(formData, params, "ace_music_rerender_strength");
  for (const key of ACE_MUSIC_GUIDE_KEYS) appendGenerationScalar(formData, params, key);
  appendGenerationScalar(formData, params, "ace_music_render_mode");
  appendGenerationScalar(formData, params, "ace_music_end_allowance_sec");
  appendGenerationScalar(formData, params, "ace_music_end_fade_sec");
  // Weight-only quantization (both axes). Appended only when set, so an unset
  // field leaves the backend default (and the process GEMM flags) untouched.
  if (params.unet_quantization && params.unet_quantization !== "none") {
    formData.append("unet_quantization", params.unet_quantization);
  }
  if (params.quantized_gemm_mode) {
    formData.append("quantized_gemm_mode", params.quantized_gemm_mode);
  }
  appendGenerationScalar(formData, params, "blocks_to_swap");
  appendGenerationScalar(formData, params, "use_pinned_memory");
  appendGenerationScalar(formData, params, "block_swap_ring_size");

  pruneGenerationPayload(formData, generationModel, "audio");
  const response = await postGenerationRequest("/generate/aud2aud", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  }, requestOptions);
  return response.data;
};

export const generateInpaint = async (params: InpaintParams, image: File | string, mask: File | string, requestOptions?: GenerationRequestOptions) => {
  // Only load ControlNet images if they exist (avoid unnecessary localStorage access)
  const controlnets = (params.controlnets && params.controlnets.length > 0)
    ? await loadControlNetImages(params.controlnets, "inpaint_controlnet_collapsed")
    : params.controlnets;

  assertGenerationRequestCurrent(requestOptions);
  const imageModel = (await getCurrentModel()).model_info as ModelInfo;
  assertGenerationRequestCurrent(requestOptions);
  const paramsWithImages = resolveImageAttention(selectImageParameters({ ...params, controlnets }, imageModel));

  const formData = new FormData();

  if (typeof image === 'string') {
    const response = await fetch(image);
    const blob = await response.blob();
    formData.append("image", blob, "input.png");
  } else {
    formData.append("image", image);
  }

  if (typeof mask === 'string') {
    const response = await fetch(mask);
    const blob = await response.blob();
    formData.append("mask", blob, "mask.png");
  } else {
    formData.append("mask", mask);
  }

  appendGenerationScalar(formData, paramsWithImages, "prompt");
  appendGenerationScalar(formData, paramsWithImages, "negative_prompt");
  appendGenerationScalar(formData, paramsWithImages, "steps");
  appendGenerationScalar(formData, paramsWithImages, "cfg_scale");
  // Flow-matching scheduler shift; architecture admission is server-owned.
  appendGenerationScalar(formData, paramsWithImages, "timestep_shift");
  // SenseNova U1.5 second CFG scale; inert without ref_images, ignored elsewhere.
  appendGenerationScalar(formData, paramsWithImages, "img_cfg_scale");
  // SenseNova CFG-overshoot clamp.
  appendGenerationScalar(formData, paramsWithImages, "cfg_norm");
  // SenseNova U1.5 per-phase weight-half CPU eviction; every other architecture ignores it.
  appendGenerationScalar(formData, paramsWithImages, "sensenova_mot_phase_eviction");
  // SenseNova U1.5 per-layer prefix KV cache CPU streaming; every other architecture ignores it.
  appendGenerationScalar(formData, paramsWithImages, "sensenova_kv_cache_streaming");
  appendImageOptimizationFlags(formData, paramsWithImages);
  appendGenerationScalar(formData, paramsWithImages, "qwen_image_21_kv_cache");
  appendMossImageOptions(formData, paramsWithImages.moss_image_options);
  appendImagePartitions(formData, paramsWithImages);
  appendGenerationScalar(formData, paramsWithImages, "denoising_strength");
  appendGenerationScalar(formData, paramsWithImages, "img2img_fix_steps");
  appendGenerationScalar(formData, paramsWithImages, "vae_drift_correction");
  appendGenerationScalar(formData, paramsWithImages, "mask_blur");
  // Additional conditioning for the repaint mask.
  appendGenerationScalar(formData, paramsWithImages, "region_prompt");
  appendGenerationScalar(formData, paramsWithImages, "region_negative_prompt");
  appendGenerationScalar(formData, paramsWithImages, "region_prompt_strength");
  appendGenerationScalar(formData, paramsWithImages, "region_prompt_method");
  appendGenerationScalar(formData, paramsWithImages, "region_mask_feather");
  // Seam Structure Continuity (SSC, SD/SDXL/MOSS); 0 = off
  appendGenerationScalar(formData, paramsWithImages, "seam_structure_strength");
  appendGenerationScalar(formData, paramsWithImages, "seam_structure_depth");
  appendGenerationScalar(formData, paramsWithImages, "seam_structure_end");
  appendGenerationScalar(formData, paramsWithImages, "seam_structure_saliency");
  appendGenerationScalar(formData, paramsWithImages, "seam_structure_max_area");
  // Boundary Determinism Relaxation (BDR, SD/SDXL/MOSS); 0 = off
  appendGenerationScalar(formData, paramsWithImages, "boundary_relax_strength");
  appendGenerationScalar(formData, paramsWithImages, "boundary_relax_width");
  appendGenerationScalar(formData, paramsWithImages, "boundary_relax_noise");
  appendGenerationScalar(formData, paramsWithImages, "boundary_relax_full_until");
  appendGenerationScalar(formData, paramsWithImages, "boundary_relax_end");
  appendGenerationScalar(formData, paramsWithImages, "boundary_relax_paste");
  appendGenerationScalar(formData, paramsWithImages, "sampler");
  appendGenerationScalar(formData, paramsWithImages, "schedule_type");
  appendGenerationScalar(formData, paramsWithImages, "seed");
  appendGenerationScalar(formData, paramsWithImages, "ancestral_seed");
  appendGenerationScalar(formData, paramsWithImages, "width");
  appendGenerationScalar(formData, paramsWithImages, "height");
  appendGenerationScalar(formData, paramsWithImages, "inpaint_full_res");
  appendGenerationScalar(formData, paramsWithImages, "inpaint_full_res_padding");
  appendGenerationScalar(formData, paramsWithImages, "inpaint_fill_mode");
  appendGenerationScalar(formData, paramsWithImages, "inpaint_fill_strength");
  appendGenerationScalar(formData, paramsWithImages, "inpaint_blur_strength");
  appendGenerationScalar(formData, paramsWithImages, "inpaint_soft_edge");
  appendGenerationScalar(formData, paramsWithImages, "inpaint_soft_edge_max_sigma");
  appendGenerationScalar(formData, paramsWithImages, "resize_mode");
  appendGenerationScalar(formData, paramsWithImages, "resampling_method");
  appendGenerationJson(formData, paramsWithImages, "loras");
  appendGenerationJson(formData, paramsWithImages, "controlnets");
  appendGenerationScalar(formData, paramsWithImages, "prompt_chunking_mode");
  appendGenerationScalar(formData, paramsWithImages, "max_prompt_chunks");
  appendGenerationScalar(formData, paramsWithImages, "developer_mode");
  appendGenerationScalar(formData, paramsWithImages, "cfg_schedule_type");
  appendGenerationScalar(formData, paramsWithImages, "cfg_schedule_min");
  appendGenerationScalar(formData, paramsWithImages, "cfg_schedule_max");
  appendGenerationScalar(formData, paramsWithImages, "cfg_schedule_power");
  appendGenerationScalar(formData, paramsWithImages, "cfg_rescale_snr_alpha");
  appendGenerationScalar(formData, paramsWithImages, "cfg_initial_update_enabled");
  appendGenerationScalar(formData, paramsWithImages, "cfg_initial_update_max_rms");
  appendGenerationScalar(formData, paramsWithImages, "cfg_initial_update_sigma_min");
  appendGenerationScalar(formData, paramsWithImages, "cfg_guidance_interval_enabled");
  appendGenerationScalar(formData, paramsWithImages, "cfg_guidance_interval_sigma_max");
  appendGenerationScalar(formData, paramsWithImages, "negative_attention_routing");
  appendGenerationScalar(formData, paramsWithImages, "negative_attention_scale");
  appendGenerationScalar(formData, paramsWithImages, "dynamic_threshold_percentile");
  appendGenerationScalar(formData, paramsWithImages, "dynamic_threshold_mimic_scale");
  appendGenerationScalar(formData, paramsWithImages, "nag_enable");
  appendGenerationScalar(formData, paramsWithImages, "nag_scale");
  appendGenerationScalar(formData, paramsWithImages, "nag_tau");
  appendGenerationScalar(formData, paramsWithImages, "nag_alpha");
  appendGenerationScalar(formData, paramsWithImages, "nag_sigma_end");
  appendGenerationScalar(formData, paramsWithImages, "nag_negative_prompt");
  formData.append("sparse_attention", resolveSparseAttention(params.sparse_attention));
  formData.append("attention_type", paramsWithImages.attention_type);
  formData.append("attention_impl", paramsWithImages.attention_impl);

  // Block swap (CPU offloading)
  appendGenerationScalar(formData, paramsWithImages, "enable_block_swap");
  appendGenerationScalar(formData, paramsWithImages, "blocks_to_swap");
  appendGenerationScalar(formData, paramsWithImages, "use_pinned_memory");
  appendGenerationScalar(formData, paramsWithImages, "block_swap_h2d_only");
  appendGenerationScalar(formData, paramsWithImages, "block_swap_ring_size");

  // Debug log for quantization
  console.log('[API] inpaint unet_quantization:', paramsWithImages.unet_quantization);
  if (paramsWithImages.unet_quantization && paramsWithImages.unet_quantization !== "none") {
    formData.append("unet_quantization", paramsWithImages.unet_quantization);
    console.log('[API] Added unet_quantization to FormData:', paramsWithImages.unet_quantization);
  } else {
    console.log('[API] No quantization or "none" selected');
  }
  // Quantized GEMM path (already-quantized checkpoints: ideogram4/krea2/anima).
  // Sent ONLY when the user picked an explicit value; omitting it leaves the
  // backend's process-level setting (env var / Settings panel) untouched.
  if (paramsWithImages.quantized_gemm_mode) {
    formData.append("quantized_gemm_mode", paramsWithImages.quantized_gemm_mode);
  }

  if (paramsWithImages.text_encoder_quantization && paramsWithImages.text_encoder_quantization !== "none") {
    formData.append("text_encoder_quantization", paramsWithImages.text_encoder_quantization);
  }

  // CPU text encoding
  appendGenerationScalar(formData, paramsWithImages, "cpu_text_encoding");

  // torch.compile optimization
  appendImageCompileSelection(formData, paramsWithImages);
  appendGenerationScalar(formData, paramsWithImages, "vae_tiling");
  appendGenerationScalar(formData, paramsWithImages, "vae_tile_threshold");
  appendGenerationScalar(formData, paramsWithImages, "vae_tile_mode");
  appendGenerationScalar(formData, paramsWithImages, "vae_tile_global_norm");
  // Keep model components GPU-resident for the next queued generation (set by the queue dispatcher)
  appendGenerationScalar(formData, paramsWithImages, "keep_models_hot");
  // Color Flatten: chroma-smoothing baked into the saved image at generation time
  appendGenerationScalar(formData, paramsWithImages, "color_flatten_strength");
  // In-loop background hard-flatten (final-step flat-region solid-color replacement)
  appendImageFlattenSelection(formData, paramsWithImages);
  // Spectrum (Adaptive Spectral Feature Forecasting) acceleration (txt2img only in v1;
  // img2img/inpaint backends ignore these until wired)
  appendGenerationScalar(formData, paramsWithImages, "spectrum_enable");
  appendGenerationScalar(formData, paramsWithImages, "fbcache_enable");
  appendGenerationScalar(formData, paramsWithImages, "fbcache_threshold");
  appendGenerationScalar(formData, paramsWithImages, "fbcache_warmup_steps");
  appendGenerationScalar(formData, paramsWithImages, "fbcache_cache_branch");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_w");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_w_decay");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_delta_cap");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_m");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_lam");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_warmup_steps");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_window_size");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_flex_window");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_tail");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_feature_mode");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_cache_branch");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_max_cache");

  // TIPO prompt upsampling
  appendGenerationScalar(formData, paramsWithImages, "use_tipo");
  appendGenerationJson(formData, paramsWithImages, "tipo_config");

  // Preview mode (predicted x0)
  appendGenerationScalar(formData, paramsWithImages, "preview_predicted_x0");
  appendGenerationScalar(formData, paramsWithImages, "preview_decoder");

  appendImageComponentSelection(formData, paramsWithImages);
  // PiD decoder options (only meaningful when vae_path selects a PiD checkpoint;
  // ignored server-side for a normal VAE override / no override)
  appendGenerationScalar(formData, paramsWithImages, "pid_sr_output");
  appendGenerationScalar(formData, paramsWithImages, "pid_use_gemma");
  appendGenerationScalar(formData, paramsWithImages, "pid_low_vram");
  appendGenerationScalar(formData, paramsWithImages, "pid_tile_native");
  appendGenerationScalar(formData, paramsWithImages, "pid_tile_overlap_ratio");
  appendGenerationScalar(formData, paramsWithImages, "pid_fast_large_decode");

  // Loop-generation decode mode (heavy-decoder aware; see loopGenerationInheritance.ts).
  // NOTE: inpaint does NOT support loop_decode="none" / input_latent_id (backend
  // rejects it) — loop steps fall back to "cheap"+skip_gallery for intermediates.
  appendGenerationScalar(formData, paramsWithImages, "loop_decode");
  appendGenerationScalar(formData, paramsWithImages, "skip_gallery");

  appendGenerationScalar(formData, paramsWithImages, "original_size_w");
  appendGenerationScalar(formData, paramsWithImages, "original_size_h");
  appendGenerationScalar(formData, paramsWithImages, "original_size_scale");
  pruneImageForm(formData, imageModel);
  const response = await postGenerationRequest("/generate/inpaint", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  }, requestOptions);
  return response.data;
};

// Outpaint: clone of generateInpaint's FormData sender, minus the mask
// upload (the backend builds its own canvas + mask from `image` + the
// placement fields), plus the placement fields themselves. See
// core/inference/outpaint_utils.py + PipelineManager.generate_outpaint.
export const generateOutpaint = async (params: OutpaintParams, image: File | string, requestOptions?: GenerationRequestOptions) => {
  // Only load ControlNet images if they exist (avoid unnecessary localStorage access)
  const controlnets = (params.controlnets && params.controlnets.length > 0)
    ? await loadControlNetImages(params.controlnets, "outpaint_controlnet_collapsed")
    : params.controlnets;

  assertGenerationRequestCurrent(requestOptions);
  const imageModel = (await getCurrentModel()).model_info as ModelInfo;
  assertGenerationRequestCurrent(requestOptions);
  const paramsWithImages = resolveImageAttention(selectImageParameters({ ...params, controlnets }, imageModel));

  const formData = new FormData();

  if (typeof image === 'string') {
    const response = await fetch(image);
    const blob = await response.blob();
    formData.append("image", blob, "input.png");
  } else {
    formData.append("image", image);
  }

  appendGenerationScalar(formData, paramsWithImages, "prompt");
  appendGenerationScalar(formData, paramsWithImages, "negative_prompt");
  appendGenerationScalar(formData, paramsWithImages, "steps");
  appendGenerationScalar(formData, paramsWithImages, "cfg_scale");
  appendGenerationScalar(formData, paramsWithImages, "denoising_strength");
  appendGenerationScalar(formData, paramsWithImages, "img2img_fix_steps");
  appendGenerationScalar(formData, paramsWithImages, "timestep_shift");
  appendGenerationScalar(formData, paramsWithImages, "img_cfg_scale");
  appendGenerationScalar(formData, paramsWithImages, "cfg_norm");
  appendGenerationScalar(formData, paramsWithImages, "sensenova_mot_phase_eviction");
  appendGenerationScalar(formData, paramsWithImages, "sensenova_kv_cache_streaming");
  appendImageOptimizationFlags(formData, paramsWithImages);
  appendGenerationScalar(formData, paramsWithImages, "qwen_image_21_kv_cache");
  appendMossImageOptions(formData, paramsWithImages.moss_image_options);
  appendImagePartitions(formData, paramsWithImages);
  appendGenerationScalar(formData, paramsWithImages, "sampler");
  appendGenerationScalar(formData, paramsWithImages, "schedule_type");
  appendGenerationScalar(formData, paramsWithImages, "seed");
  appendGenerationScalar(formData, paramsWithImages, "ancestral_seed");

  // Placement (outpaint-only). canvas_width/canvas_height supersede
  // width/height -- those are NOT sent for outpaint.
  appendGenerationScalar(formData, paramsWithImages, "canvas_width");
  appendGenerationScalar(formData, paramsWithImages, "canvas_height");
  appendGenerationScalar(formData, paramsWithImages, "place_x");
  appendGenerationScalar(formData, paramsWithImages, "place_y");
  appendGenerationScalar(formData, paramsWithImages, "place_width");
  appendGenerationScalar(formData, paramsWithImages, "place_height");
  appendGenerationScalar(formData, paramsWithImages, "input_crop_x");
  appendGenerationScalar(formData, paramsWithImages, "input_crop_y");
  appendGenerationScalar(formData, paramsWithImages, "input_crop_w");
  appendGenerationScalar(formData, paramsWithImages, "input_crop_h");
  appendGenerationScalar(formData, paramsWithImages, "outpaint_fill_mode");

  appendGenerationScalar(formData, paramsWithImages, "mask_blur");
  appendGenerationScalar(formData, paramsWithImages, "inpaint_full_res");
  appendGenerationScalar(formData, paramsWithImages, "inpaint_full_res_padding");
  appendGenerationScalar(formData, paramsWithImages, "inpaint_fill_mode");
  appendGenerationScalar(formData, paramsWithImages, "inpaint_fill_strength");
  appendGenerationScalar(formData, paramsWithImages, "inpaint_blur_strength");
  // Additional conditioning for the generated region.
  appendGenerationScalar(formData, paramsWithImages, "region_prompt");
  appendGenerationScalar(formData, paramsWithImages, "region_negative_prompt");
  appendGenerationScalar(formData, paramsWithImages, "region_prompt_strength");
  appendGenerationScalar(formData, paramsWithImages, "region_prompt_method");
  appendGenerationScalar(formData, paramsWithImages, "region_mask_feather");
  // Seam Structure Continuity (SSC, SD/SDXL/MOSS); 0 = off
  appendGenerationScalar(formData, paramsWithImages, "seam_structure_strength");
  appendGenerationScalar(formData, paramsWithImages, "seam_structure_depth");
  appendGenerationScalar(formData, paramsWithImages, "seam_structure_end");
  appendGenerationScalar(formData, paramsWithImages, "seam_structure_saliency");
  appendGenerationScalar(formData, paramsWithImages, "seam_structure_max_area");
  // Boundary Determinism Relaxation (BDR, SD/SDXL/MOSS); 0 = off
  appendGenerationScalar(formData, paramsWithImages, "boundary_relax_strength");
  appendGenerationScalar(formData, paramsWithImages, "boundary_relax_width");
  appendGenerationScalar(formData, paramsWithImages, "boundary_relax_noise");
  appendGenerationScalar(formData, paramsWithImages, "boundary_relax_full_until");
  appendGenerationScalar(formData, paramsWithImages, "boundary_relax_end");
  appendGenerationScalar(formData, paramsWithImages, "boundary_relax_paste");
  // Automatic outpaint Control for SD/SDXL or native MOSS.
  appendGenerationScalar(formData, paramsWithImages, "outpaint_controlnet_enable");
  appendGenerationScalar(formData, paramsWithImages, "outpaint_controlnet_mode");
  appendGenerationScalar(formData, paramsWithImages, "outpaint_controlnet_model");
  appendGenerationScalar(formData, paramsWithImages, "outpaint_controlnet_detector");
  appendGenerationScalar(formData, paramsWithImages, "outpaint_controlnet_scale");
  appendGenerationScalar(formData, paramsWithImages, "outpaint_controlnet_guidance_start");
  appendGenerationScalar(formData, paramsWithImages, "outpaint_controlnet_guidance_end");
  appendGenerationScalar(formData, paramsWithImages, "outpaint_controlnet_depth");
  appendGenerationScalar(formData, paramsWithImages, "outpaint_controlnet_taper");
  appendGenerationScalar(formData, paramsWithImages, "outpaint_controlnet_edge_feather_px");
  appendGenerationScalar(formData, paramsWithImages, "outpaint_controlnet_corner_radius_px");
  appendGenerationScalar(formData, paramsWithImages, "outpaint_controlnet_corner_gate_radius_px");
  appendGenerationScalar(formData, paramsWithImages, "outpaint_controlnet_corner_gate_min");
  appendGenerationScalar(formData, paramsWithImages, "outpaint_pin_corner_relax_radius_px");
  appendGenerationScalar(formData, paramsWithImages, "outpaint_pin_corner_relax_min");
  appendGenerationScalar(formData, paramsWithImages, "outpaint_seam_fix");
  // Harmonic boundary-offset membrane (post-decode); false = off
  appendGenerationScalar(formData, paramsWithImages, "outpaint_seam_membrane");
  appendGenerationScalar(formData, paramsWithImages, "outpaint_seam_membrane_band");
  // Cross-seam low-frequency tone membrane ("R2", post-decode); 0 = off
  appendGenerationScalar(formData, paramsWithImages, "outpaint_seam_tone_strength");
  appendGenerationScalar(formData, paramsWithImages, "outpaint_seam_tone_band");
  // Boundary-offset propagation ("G_prop16", post-decode); 0 = off (byte-identical, generated-side-only)
  appendGenerationScalar(formData, paramsWithImages, "outpaint_seam_offset_prop");
  for (const key of ["outpaint_commit_strength","outpaint_commit_near","outpaint_commit_far","outpaint_commit_distance"] as const) {
    if (paramsWithImages[key] !== undefined) formData.append(key,String(paramsWithImages[key]));
  }
  appendGenerationScalar(formData, paramsWithImages, "outpaint_boundary_color_strength");
  appendGenerationScalar(formData, paramsWithImages, "outpaint_resample_count");
  appendGenerationScalar(formData, paramsWithImages, "outpaint_jump_length");
  appendGenerationScalar(formData, paramsWithImages, "outpaint_reference_strength");
  // Paste-band reconciliation feather ("Option E"); 0 = off (byte-identical)
  appendGenerationScalar(formData, paramsWithImages, "outpaint_paste_feather_px");
  // Preserved-region compositing mode; "exact" = off (byte-identical)
  appendGenerationScalar(formData, paramsWithImages, "outpaint_preserve_mode");
  // Honest outpaint preview (display-only); false = off
  appendGenerationScalar(formData, paramsWithImages, "outpaint_preview_unpinned_x0");
  appendGenerationScalar(formData, paramsWithImages, "prompt_chunking_mode");
  appendGenerationScalar(formData, paramsWithImages, "max_prompt_chunks");
  appendGenerationJson(formData, paramsWithImages, "loras");
  appendGenerationJson(formData, paramsWithImages, "controlnets");
  appendGenerationScalar(formData, paramsWithImages, "developer_mode");
  appendGenerationScalar(formData, paramsWithImages, "cfg_schedule_type");
  appendGenerationScalar(formData, paramsWithImages, "cfg_schedule_min");
  appendGenerationScalar(formData, paramsWithImages, "cfg_schedule_max");
  appendGenerationScalar(formData, paramsWithImages, "cfg_schedule_power");
  appendGenerationScalar(formData, paramsWithImages, "cfg_rescale_snr_alpha");
  appendGenerationScalar(formData, paramsWithImages, "cfg_initial_update_enabled");
  appendGenerationScalar(formData, paramsWithImages, "cfg_initial_update_max_rms");
  appendGenerationScalar(formData, paramsWithImages, "cfg_initial_update_sigma_min");
  appendGenerationScalar(formData, paramsWithImages, "cfg_guidance_interval_enabled");
  appendGenerationScalar(formData, paramsWithImages, "cfg_guidance_interval_sigma_max");
  appendGenerationScalar(formData, paramsWithImages, "negative_attention_routing");
  appendGenerationScalar(formData, paramsWithImages, "negative_attention_scale");
  appendGenerationScalar(formData, paramsWithImages, "dynamic_threshold_percentile");
  appendGenerationScalar(formData, paramsWithImages, "dynamic_threshold_mimic_scale");
  appendGenerationScalar(formData, paramsWithImages, "nag_enable");
  appendGenerationScalar(formData, paramsWithImages, "nag_scale");
  appendGenerationScalar(formData, paramsWithImages, "nag_tau");
  appendGenerationScalar(formData, paramsWithImages, "nag_alpha");
  appendGenerationScalar(formData, paramsWithImages, "nag_sigma_end");
  appendGenerationScalar(formData, paramsWithImages, "nag_negative_prompt");
  formData.append("sparse_attention", resolveSparseAttention(params.sparse_attention));
  formData.append("attention_type", paramsWithImages.attention_type);
  formData.append("attention_impl", paramsWithImages.attention_impl);

  // Block swap (CPU offloading)
  appendGenerationScalar(formData, paramsWithImages, "enable_block_swap");
  appendGenerationScalar(formData, paramsWithImages, "blocks_to_swap");
  appendGenerationScalar(formData, paramsWithImages, "use_pinned_memory");
  appendGenerationScalar(formData, paramsWithImages, "block_swap_h2d_only");
  appendGenerationScalar(formData, paramsWithImages, "block_swap_ring_size");

  if (paramsWithImages.unet_quantization && paramsWithImages.unet_quantization !== "none") {
    formData.append("unet_quantization", paramsWithImages.unet_quantization);
  }
  if (paramsWithImages.text_encoder_quantization && paramsWithImages.text_encoder_quantization !== "none") {
    formData.append("text_encoder_quantization", paramsWithImages.text_encoder_quantization);
  }
  // Quantized GEMM path (already-quantized checkpoints: ideogram4/krea2/anima).
  // Sent ONLY when the user picked an explicit value; omitting it leaves the
  // backend's process-level setting (env var / Settings panel) untouched.
  if (paramsWithImages.quantized_gemm_mode) {
    formData.append("quantized_gemm_mode", paramsWithImages.quantized_gemm_mode);
  }

  appendGenerationScalar(formData, paramsWithImages, "cpu_text_encoding");
  appendImageCompileSelection(formData, paramsWithImages);
  appendGenerationScalar(formData, paramsWithImages, "vae_tiling");
  appendGenerationScalar(formData, paramsWithImages, "vae_tile_threshold");
  appendGenerationScalar(formData, paramsWithImages, "vae_tile_mode");
  appendGenerationScalar(formData, paramsWithImages, "vae_tile_global_norm");
  appendGenerationScalar(formData, paramsWithImages, "keep_models_hot");
  appendGenerationScalar(formData, paramsWithImages, "color_flatten_strength");
  appendGenerationScalar(formData, paramsWithImages, "vae_drift_correction");
  appendImageFlattenSelection(formData, paramsWithImages);
  appendGenerationScalar(formData, paramsWithImages, "spectrum_enable");
  appendGenerationScalar(formData, paramsWithImages, "fbcache_enable");
  appendGenerationScalar(formData, paramsWithImages, "fbcache_threshold");
  appendGenerationScalar(formData, paramsWithImages, "fbcache_warmup_steps");
  appendGenerationScalar(formData, paramsWithImages, "fbcache_cache_branch");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_w");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_w_decay");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_delta_cap");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_m");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_lam");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_warmup_steps");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_window_size");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_flex_window");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_tail");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_feature_mode");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_cache_branch");
  appendGenerationScalar(formData, paramsWithImages, "spectrum_max_cache");

  // TIPO prompt upsampling (not exposed in the Outpaint UI in Phase 1; always
  // sent as the disabled default so the Form parameter is satisfied).
  appendGenerationScalar(formData, paramsWithImages, "use_tipo");
  appendGenerationJson(formData, paramsWithImages, "tipo_config");

  appendGenerationScalar(formData, paramsWithImages, "preview_predicted_x0");
  appendGenerationScalar(formData, paramsWithImages, "preview_decoder");

  appendImageComponentSelection(formData, paramsWithImages);
  appendGenerationScalar(formData, paramsWithImages, "pid_sr_output");
  appendGenerationScalar(formData, paramsWithImages, "pid_use_gemma");
  appendGenerationScalar(formData, paramsWithImages, "pid_low_vram");
  appendGenerationScalar(formData, paramsWithImages, "pid_tile_native");
  appendGenerationScalar(formData, paramsWithImages, "pid_tile_overlap_ratio");
  appendGenerationScalar(formData, paramsWithImages, "pid_fast_large_decode");

  // SDXL micro-conditioning original_size override
  appendGenerationScalar(formData, paramsWithImages, "original_size_w");
  appendGenerationScalar(formData, paramsWithImages, "original_size_h");
  if (paramsWithImages.original_size_scale !== undefined && paramsWithImages.original_size_scale !== null) {
    appendGenerationScalar(formData, paramsWithImages, "original_size_scale");
  }

  // Loop-generation decode mode is out of scope for Outpaint (Phase 1) --
  // always send the "full" default. input_latent_id is never sent (the
  // backend rejects any non-null value for outpaint).
  appendGenerationScalar(formData, paramsWithImages, "loop_decode");
  appendGenerationScalar(formData, paramsWithImages, "skip_gallery");

  pruneImageForm(formData, imageModel);
  const response = await postGenerationRequest("/generate/outpaint", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  }, requestOptions);
  return response.data;
};

/** A clip given as a URL, fetched for upload; a failed fetch throws instead of uploading the error page. */
async function fetchUploadClip(url: string): Promise<Blob> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not fetch the input video ${url} (HTTP ${response.status})`);
  return response.blob();
}

// Video temporal outpaint (LTX-2.3): multipart POST /generate/outpaint/video
// with an uploaded `video` clip. Clone of generateImg2Vid's FormData sender
// (CLAUDE.md param-threading) plus the placement fields; every
// OutpaintVideoParams field is appended explicitly, matching the Form
// parameter names of routes.py's generate_outpaint_video 1:1.
export const generateOutpaintVideo = async (
  params: OutpaintVideoParams,
  video: File | string,
  bridgeVideo?: File | string | null,
  referenceImages?: File[], requestOptions?: GenerationRequestOptions
) => {
  assertGenerationRequestCurrent(requestOptions);
  const generationModel = (await getCurrentModel()).model_info as ModelInfo;
  assertGenerationRequestCurrent(requestOptions);
  params = selectGenerationParameters(params, generationModel, "video");
  const formData = new FormData();

  if (typeof video === "string") {
    formData.append("video", await fetchUploadClip(video), "input.mp4");
  } else {
    formData.append("video", video);
  }

  // BRIDGE placement: a second clip preserved at the END of the timeline, with
  // the generated span between the two. Appended only when present -- the
  // field's presence is what selects the placement server-side, and an
  // architecture without a bridge placement answers 400 rather than ignoring
  // it (ignoring it would silently produce a one-clip result).
  if (bridgeVideo) {
    if (typeof bridgeVideo === "string") {
      formData.append("bridge_video", await fetchUploadClip(bridgeVideo), "bridge.mp4");
    } else {
      formData.append("bridge_video", bridgeVideo);
    }
  }

  appendGenerationScalar(formData, params, "prompt");
  appendGenerationScalar(formData, params, "negative_prompt");
  appendGenerationScalar(formData, params, "width");
  appendGenerationScalar(formData, params, "height");
  appendGenerationScalar(formData, params, "total_frames");
  appendGenerationScalar(formData, params, "frame_rate");
  appendGenerationScalar(formData, params, "num_inference_steps");
  appendGenerationScalar(formData, params, "guidance_scale");
  appendGenerationScalar(formData, params, "seed");
  appendGenerationScalar(formData, params, "num_videos_per_prompt");
  appendGenerationScalar(formData, params, "max_sequence_length");
  appendGenerationScalar(formData, params, "audio_enable");

  // Placement (outpaint-only)
  appendGenerationScalar(formData, params, "input_offset_frames");
  appendGenerationScalar(formData, params, "input_trim_start_frames");
  appendGenerationScalar(formData, params, "input_trim_end_frames");
  // Sent ONLY when the caller actually has a value. The backend field is a
  // sentinel whose default is per-architecture ("regenerate" on LTX-2.3,
  // "preserve_input" on MiniMax-H3, which generates audio only for the frames
  // it generates), so appending a hardcoded fallback here would pin the base
  // value and silently defeat the overlay.
  if (params.outpaint_video_audio_mode) {
    appendGenerationScalar(formData, params, "outpaint_video_audio_mode");
  }

  // Attention backend: the global setting, exactly as every other sender reads
  // it. Honored by MiniMax-H3 (its transformer runs on SushiUI's conduit),
  // accepted-and-warned by LTX-2.3.
  formData.append("sparse_attention", resolveSparseAttention(params.sparse_attention));
  formData.append("attention_type", resolveGlobalAttentionType(params.attention_type));
  formData.append("attention_method", resolveGlobalAttentionMethod(params.attention_method));
  appendGenerationScalar(formData, params, "h3_attention_temporal_radius");
  appendGenerationScalar(formData, params, "h3_attention_spatial_radius");
  appendGenerationScalar(formData, params, "h3_sol_attention_tau");
  appendGenerationScalar(formData, params, "h3_sol_attention_threshold_type");
  appendGenerationScalar(formData, params, "h3_sol_attention_dense_steps");
  appendGenerationScalar(formData, params, "h3_sol_attention_dense_layers");
  appendGenerationScalar(formData, params, "h3_sol_attention_kv_splits");

  // Acceleration (block swap / FBCache / Spectrum)
  appendGenerationScalar(formData, params, "blocks_to_swap");
  appendGenerationScalar(formData, params, "fuse_output_proj");
  appendGenerationScalar(formData, params, "fbcache_enable");
  appendGenerationScalar(formData, params, "fbcache_threshold");
  appendGenerationScalar(formData, params, "fbcache_warmup_steps");
  appendGenerationScalar(formData, params, "spectrum_enable");
  appendGenerationScalar(formData, params, "spectrum_w");
  appendGenerationScalar(formData, params, "spectrum_w_decay");
  appendGenerationScalar(formData, params, "spectrum_delta_cap");
  appendGenerationScalar(formData, params, "spectrum_m");
  appendGenerationScalar(formData, params, "spectrum_lam");
  appendGenerationScalar(formData, params, "spectrum_warmup_steps");
  appendGenerationScalar(formData, params, "spectrum_window_size");
  appendGenerationScalar(formData, params, "spectrum_flex_window");
  appendGenerationScalar(formData, params, "spectrum_tail");
  appendGenerationScalar(formData, params, "spectrum_max_cache");

  if (params.vae_path) {
    appendGenerationScalar(formData, params, "vae_path");
  }
  if (params.text_encoder_path) {
    appendGenerationScalar(formData, params, "text_encoder_path");
  }
  // `&& !== "none"` mirrors the image senders: "none" is the UI's spelling of
  // "no quantization" and must not be sent as a value.
  if (params.unet_quantization && params.unet_quantization !== "none") {
    formData.append("unet_quantization", params.unet_quantization);
  }
  if (params.quantized_gemm_mode) {
    formData.append("quantized_gemm_mode", params.quantized_gemm_mode);
  }

  appendGenerationScalar(formData, params, "video_lossless");

  // MiniMax-H3 ref2va only (extend_forward): optional image references, IN
  // UPLOAD ORDER (the order is part of the request). Always send
  // reference_image_size -- cheap, and the backend only reads it when there
  // is something to size.
  appendGenerationScalar(formData, params, "reference_image_size");
  for (const image of referenceImages || []) {
    formData.append("reference_images", image);
  }
  appendGenerationJson(formData, params, "loras");
  // Continuation context. Sent only when the caller actually chose one, so an
  // ordinary (unchained) video outpaint is byte-identical to what it was: the
  // backend's own default is `boundary_frame`, today's behaviour.
  if (params.continuation_mode) {
    appendGenerationScalar(formData, params, "continuation_mode");
    appendGenerationScalar(formData, params, "continuation_overlap_frames");
    // Only for the mode that places anchors: sending a count with any other
    // one is a 400 by design, so it is not appended unconditionally.
    if (params.continuation_mode === "motion_preroll") {
      appendGenerationScalar(formData, params, "continuation_anchor_count");
    }
  }
  // Chain provenance (design §13). This endpoint runs every CONTINUATION
  // segment, so a chained request always carries it here; a plain video
  // outpaint carries nothing.
  appendChainProvenance(formData, params);

  pruneGenerationPayload(formData, generationModel, "video");
  const response = await postGenerationRequest("/generate/outpaint/video", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  }, requestOptions);
  return response.data;
};

// The filename passed to formData.append() below is what actually reaches
// the backend as the multipart part's filename (it overrides whatever name
// the File object itself carries), so this is the one place that needs to
// sanitize `part.id` -- it is presently a crypto.randomUUID() value from
// InpaintPanel, but nothing here should assume that stays true forever.
function sanitizeMaskAssetFilename(id: string): string {
  const safe = id.replace(/[^a-zA-Z0-9_-]/g, "_").replace(/^\.+/, "");
  return `${safe || "mask"}.png`;
}

// Video temporal inpaint (MiniMax-H3 fl2va/ref2va): multipart POST
// /generate/inpaint/video with an uploaded `video` clip. Same explicit-append
// shape as generateOutpaintVideo, matching the Form parameter names of
// routes.py's generate_inpaint_video 1:1. No clip-length field exists: the
// output is as long as the trimmed input.
//
// `references` is optional and carries the SAME field set as
// generateRef2Vid's (reference_images/reference_videos/reference_video_audios
// /reference_audios) -- this endpoint mirrors /generate/ref2vid's reference
// surface, not video outpaint's images-only one. fl2va and an unidentified
// variant refuse a reference-carrying request server-side; the caller is
// expected to have gated the UI on a confirmed ref2va checkpoint before
// populating `references` (see InpaintPanel's isH3Ref2VaInpaint).
export const generateInpaintVideo = async (
  params: InpaintVideoParams,
  video: File | string,
  spatialMaskParts?: Array<{ id: string; file: File }>,
  references?: MiniMaxH3References, requestOptions?: GenerationRequestOptions,
) => {
  assertGenerationRequestCurrent(requestOptions);
  const generationModel = (await getCurrentModel()).model_info as ModelInfo;
  assertGenerationRequestCurrent(requestOptions);
  params = selectGenerationParameters(params, generationModel, "video");
  const formData = new FormData();

  const manifest = params.spatial_mask_manifest?.trim();
  if (manifest) {
    if (!Array.isArray(spatialMaskParts) || spatialMaskParts.length === 0) {
      throw new Error("A spatial mask manifest requires at least one PNG mask asset.");
    }
    try {
      const parsed = JSON.parse(manifest) as unknown;
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        throw new Error("Spatial mask manifest must be a JSON object.");
      }
    } catch (error) {
      throw new Error(`Spatial mask manifest is invalid: ${error instanceof Error ? error.message : "invalid JSON"}`);
    }
    const ids = new Set<string>();
    for (const part of spatialMaskParts) {
      if (!part || typeof part.id !== "string" || part.id.trim() === "") {
        throw new Error("Every spatial mask asset needs a non-empty id.");
      }
      if (ids.has(part.id)) throw new Error(`Duplicate spatial mask asset id: ${part.id}`);
      ids.add(part.id);
      if (typeof File === "undefined" || !(part.file instanceof File) || part.file.size <= 0) {
        throw new Error(`Spatial mask asset ${part.id} is not a valid file.`);
      }
      if (part.file.type && part.file.type !== "image/png") {
        throw new Error(`Spatial mask asset ${part.id} must be a PNG file.`);
      }
    }
    formData.append("spatial_mask_manifest", manifest);
    for (const part of spatialMaskParts) {
      formData.append("spatial_mask_ids", part.id);
      formData.append("spatial_mask_files", part.file, sanitizeMaskAssetFilename(part.id));
    }
  } else if (spatialMaskParts !== undefined && spatialMaskParts.length > 0) {
    throw new Error("Spatial mask assets cannot be uploaded without a manifest.");
  }

  if (typeof video === "string") {
    formData.append("video", await fetchUploadClip(video), "input.mp4");
  } else {
    formData.append("video", video);
  }

  appendGenerationScalar(formData, params, "prompt");
  appendGenerationScalar(formData, params, "negative_prompt");
  appendGenerationScalar(formData, params, "width");
  appendGenerationScalar(formData, params, "height");
  appendGenerationScalar(formData, params, "frame_rate");
  appendGenerationScalar(formData, params, "num_inference_steps");
  appendGenerationScalar(formData, params, "guidance_scale");
  appendGenerationScalar(formData, params, "seed");
  appendGenerationScalar(formData, params, "num_videos_per_prompt");
  appendGenerationScalar(formData, params, "max_sequence_length");
  appendGenerationScalar(formData, params, "audio_enable");

  // The range, required by the route.
  appendGenerationScalar(formData, params, "regenerate_start_frame");
  appendGenerationScalar(formData, params, "regenerate_end_frame");
  appendGenerationScalar(formData, params, "input_trim_start_frames");
  appendGenerationScalar(formData, params, "input_trim_end_frames");
  // Sent ONLY when the caller has a value: the backend field is a sentinel
  // whose default is per-architecture, so a hardcoded fallback here would pin
  // the base value and defeat the overlay (see generateOutpaintVideo).
  if (params.inpaint_video_audio_mode) {
    appendGenerationScalar(formData, params, "inpaint_video_audio_mode");
  }

  formData.append("sparse_attention", resolveSparseAttention(params.sparse_attention));
  formData.append("attention_type", resolveGlobalAttentionType(params.attention_type));
  formData.append("attention_method", resolveGlobalAttentionMethod(params.attention_method));
  appendGenerationScalar(formData, params, "h3_attention_temporal_radius");
  appendGenerationScalar(formData, params, "h3_attention_spatial_radius");
  appendGenerationScalar(formData, params, "h3_sol_attention_tau");
  appendGenerationScalar(formData, params, "h3_sol_attention_threshold_type");
  appendGenerationScalar(formData, params, "h3_sol_attention_dense_steps");
  appendGenerationScalar(formData, params, "h3_sol_attention_dense_layers");
  appendGenerationScalar(formData, params, "h3_sol_attention_kv_splits");

  appendGenerationScalar(formData, params, "blocks_to_swap");
  appendGenerationScalar(formData, params, "fuse_output_proj");
  appendGenerationScalar(formData, params, "fbcache_enable");
  appendGenerationScalar(formData, params, "fbcache_threshold");
  appendGenerationScalar(formData, params, "fbcache_warmup_steps");
  appendGenerationScalar(formData, params, "spectrum_enable");
  appendGenerationScalar(formData, params, "spectrum_w");
  appendGenerationScalar(formData, params, "spectrum_w_decay");
  appendGenerationScalar(formData, params, "spectrum_delta_cap");
  appendGenerationScalar(formData, params, "spectrum_m");
  appendGenerationScalar(formData, params, "spectrum_lam");
  appendGenerationScalar(formData, params, "spectrum_warmup_steps");
  appendGenerationScalar(formData, params, "spectrum_window_size");
  appendGenerationScalar(formData, params, "spectrum_flex_window");
  appendGenerationScalar(formData, params, "spectrum_tail");
  appendGenerationScalar(formData, params, "spectrum_max_cache");

  if (params.vae_path) {
    appendGenerationScalar(formData, params, "vae_path");
  }
  if (params.text_encoder_path) {
    appendGenerationScalar(formData, params, "text_encoder_path");
  }
  if (params.unet_quantization && params.unet_quantization !== "none") {
    formData.append("unet_quantization", params.unet_quantization);
  }
  if (params.quantized_gemm_mode) {
    formData.append("quantized_gemm_mode", params.quantized_gemm_mode);
  }

  appendGenerationScalar(formData, params, "video_lossless");
  appendGenerationJson(formData, params, "loras");

  // The reference files, in upload order -- same convention as
  // generateRef2Vid's own append (order is semantic: it fixes the
  // <Picture i>/<Video k>/<Audio j> labels and the packed sequence's shared
  // rotary clock). Only appended when the caller actually has references, so
  // a plain fl2va temporal-inpaint request is byte-identical to what it was
  // before this field set existed.
  if (references) {
    appendGenerationScalar(formData, params, "reference_image_size");
    (references.images || []).forEach((file) => formData.append("reference_images", file));
    (references.videos || []).forEach((file) => formData.append("reference_videos", file));
    if ((references.videoAudios || []).some((file) => file)) {
      (references.videos || []).forEach((_video, index) => {
        const soundtrack = (references.videoAudios || [])[index];
        formData.append(
          "reference_video_audios",
          soundtrack ?? new File([], ""),
        );
      });
    }
    (references.audios || []).forEach((file) => formData.append("reference_audios", file));
  }

  pruneGenerationPayload(formData, generationModel, "video");
  const response = await postGenerationRequest("/generate/inpaint/video", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  }, requestOptions);
  return response.data;
};

// Audio temporal outpaint (ACE-Step 1.5 extend): multipart POST
// /generate/outpaint/audio with an uploaded `reference_audio` clip. Clone of
// generateAud2Aud's FormData sender (CLAUDE.md param-threading) plus the
// placement fields; every OutpaintAudioParams field is appended explicitly,
// matching the Form parameter names of routes.py's generate_outpaint_audio 1:1.
export const generateOutpaintAudio = async (params: OutpaintAudioParams, referenceAudio: File | string, requestOptions?: GenerationRequestOptions) => {
  assertGenerationRequestCurrent(requestOptions);
  const generationModel = (await getCurrentModel()).model_info as ModelInfo;
  assertGenerationRequestCurrent(requestOptions);
  params = selectGenerationParameters(params, generationModel, "audio");
  const formData = new FormData();

  if (typeof referenceAudio === "string") {
    const response = await fetch(referenceAudio);
    const blob = await response.blob();
    formData.append("reference_audio", blob, "reference.wav");
  } else {
    formData.append("reference_audio", referenceAudio);
  }

  appendGenerationScalar(formData, params, "prompt");
  appendGenerationScalar(formData, params, "lyrics");
  appendGenerationScalar(formData, params, "seed");
  appendGenerationScalar(formData, params, "inference_steps");
  appendGenerationScalar(formData, params, "guidance_scale");
  appendGenerationScalar(formData, params, "shift");
  appendGenerationScalar(formData, params, "vocal_language");
  appendGenerationJson(formData, params, "loras");

  // Placement (ACE-Step only), all in seconds.
  appendGenerationScalar(formData, params, "total_duration");
  appendGenerationScalar(formData, params, "input_offset_sec");
  appendGenerationScalar(formData, params, "input_trim_start_sec");
  appendGenerationScalar(formData, params, "input_trim_end_sec");

  // MiniMax Music 3 extend only. Appended ONLY when set, mirroring the
  // quantization fields' "unset leaves the backend default untouched"
  // convention below -- and deliberately NOT `?? "extend_forward"` for
  // `placement`: a key the client always sends lands in FastAPI's bound
  // value regardless of what the user picked, defeating the backend's own
  // "no default assumed" refusal for an actually-omitted placement (the same
  // `?? null` mistake CLAUDE.md's per-arch-default guidance calls out).
  if (params.placement) {
    appendGenerationScalar(formData, params, "placement");
  }
  if (params.extend_duration_sec !== undefined) {
    appendGenerationScalar(formData, params, "extend_duration_sec");
  }
  if (params.num_inference_steps !== undefined) {
    appendGenerationScalar(formData, params, "num_inference_steps");
  }
  if (params.flow_guidance_scale !== undefined) {
    appendGenerationScalar(formData, params, "flow_guidance_scale");
  }
  appendGenerationScalar(formData, params, "ace_music_extend_from_sec");
  appendGenerationScalar(formData, params, "ace_music_end_allowance_sec");
  appendGenerationScalar(formData, params, "ace_music_end_fade_sec");
  if (params.ace_music_edit_score) {
    appendGenerationScalar(formData, params, "ace_music_edit_score");
  }
  if (params.ace_music_edit_lyrics) {
    appendGenerationScalar(formData, params, "ace_music_edit_lyrics");
  }
  appendGenerationScalar(formData, params, "ace_music_reference_strength");
  appendGenerationScalar(formData, params, "ace_music_reference_start_sec");
  appendGenerationScalar(formData, params, "ace_music_reference_seconds");
  for (const key of ACE_MUSIC_GUIDE_KEYS) appendGenerationScalar(formData, params, key);
  appendGenerationScalar(formData, params, "ace_music_render_mode");
  appendGenerationScalar(formData, params, "ace_music_prepend_candidates");
  appendGenerationScalar(formData, params, "ace_music_prepend_score_sec");
  appendGenerationScalar(formData, params, "ace_music_prepend_transition_sec");
  appendGenerationScalar(formData, params, "ace_music_prepend_intro_tag");

  // Weight-only quantization (both axes). Appended only when set, so an unset
  // field leaves the backend default (and the process GEMM flags) untouched.
  if (params.unet_quantization && params.unet_quantization !== "none") {
    formData.append("unet_quantization", params.unet_quantization);
  }
  if (params.quantized_gemm_mode) {
    formData.append("quantized_gemm_mode", params.quantized_gemm_mode);
  }
  appendGenerationScalar(formData, params, "blocks_to_swap");
  appendGenerationScalar(formData, params, "use_pinned_memory");
  appendGenerationScalar(formData, params, "block_swap_ring_size");

  pruneGenerationPayload(formData, generationModel, "audio");
  const response = await postGenerationRequest("/generate/outpaint/audio", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  }, requestOptions);
  return response.data;
};

export interface ImageFilters {
  skip?: number;
  limit?: number;
  search?: string;
  generation_types?: string;  // Comma-separated: txt2img,img2img,inpaint
  date_from?: string;  // ISO format
  date_to?: string;  // ISO format
  width_min?: number;
  width_max?: number;
  height_min?: number;
  height_max?: number;
}

export const getImages = async (filters: ImageFilters = {}) => {
  const params = new URLSearchParams();
  params.append("skip", String(filters.skip || 0));
  params.append("limit", String(filters.limit || 50));
  if (filters.search) params.append("search", filters.search);
  if (filters.generation_types) params.append("generation_types", filters.generation_types);
  if (filters.date_from) params.append("date_from", filters.date_from);
  if (filters.date_to) params.append("date_to", filters.date_to);
  if (filters.width_min !== undefined) params.append("width_min", String(filters.width_min));
  if (filters.width_max !== undefined) params.append("width_max", String(filters.width_max));
  if (filters.height_min !== undefined) params.append("height_min", String(filters.height_min));
  if (filters.height_max !== undefined) params.append("height_max", String(filters.height_max));

  const response = await api.get(`/images?${params.toString()}`);
  return response.data;
};

export const getImage = async (id: number) => {
  const response = await api.get(`/images/${id}`);
  return response.data;
};

export type AudioPeaksChannelMode = "split" | "merged";

export interface AudioPeaksQuery {
  start?: number;
  end?: number;
  /** At most `limits.max_buckets` from GET /schema/media-analysis-defaults. */
  buckets?: number;
  channels?: AudioPeaksChannelMode;
}

export interface AudioPeaksResponse {
  sample_rate: number;
  channels: number;
  duration: number;
  start: number;
  end: number;
  buckets: number;
  /** [lane][bucket] = [min, max]; one lane per channel ("split") or one lane ("merged"). */
  peaks: Array<Array<[number, number]>>;
}

export interface AudioShortTermLoudness {
  hop_seconds: number;
  window_seconds: number;
  values: Array<number | null>;
}

export interface AudioTempoEstimate {
  bpm: number;
  confidence: number;
  method: string;
}

export interface AudioAnalysisResponse {
  duration: number;
  sample_rate: number;
  channels: number;
  standard: string;
  integrated_lufs: number | null;
  loudness_range_lu: number | null;
  momentary_max_lufs: number | null;
  short_term_max_lufs: number | null;
  sample_peak_dbfs: Array<number | null>;
  true_peak_dbtp: number | null;
  rms_dbfs: number | null;
  clipped_samples: number;
  dc_offset: number[];
  stereo_correlation: number | null;
  short_term_loudness: AudioShortTermLoudness;
  tempo_estimate: AudioTempoEstimate | null;
}

export type AudioSpectrogramScale = "log" | "linear";

export interface AudioSpectrogramQuery {
  start?: number;
  end?: number;
  width?: number;
  height?: number;
  scale?: AudioSpectrogramScale;
  min_freq?: number;
  max_freq?: number;
}

export interface MediaAnalysisRequestDefaults {
  start: number;
  /** null = the item's duration. */
  end: number | null;
  buckets: number;
  channels: AudioPeaksChannelMode;
  spectrogram_width: number;
  spectrogram_height: number;
  spectrogram_scale: AudioSpectrogramScale;
  spectrogram_min_freq: number;
  /** null = the item's Nyquist frequency. */
  spectrogram_max_freq: number | null;
}

export interface MediaAnalysisLimits {
  max_buckets: number;
  max_spectrogram_width: number;
  max_spectrogram_height: number;
}

export interface MediaAnalysisDefaults {
  defaults: MediaAnalysisRequestDefaults;
  limits: MediaAnalysisLimits;
}

export const getMediaAnalysisDefaults = async (): Promise<MediaAnalysisDefaults> =>
  (await api.get("/schema/media-analysis-defaults")).data;

/** "error: detail" from an ErrorResponse body (JSON or, for blob requests, Blob); falls back to the transport message. */
export const mediaRequestErrorMessage = async (error: unknown): Promise<string> => {
  let body: unknown = (error as { response?: { data?: unknown } })?.response?.data;
  if (typeof Blob !== "undefined" && body instanceof Blob) {
    try {
      body = JSON.parse(await body.text());
    } catch {
      body = null;
    }
  }
  if (body && typeof body === "object") {
    const { error: summary, detail } = body as { error?: unknown; detail?: unknown };
    const parts = [summary, detail].filter((part): part is string => typeof part === "string" && part.length > 0);
    if (parts.length) return parts.join(": ");
  }
  return error instanceof Error ? error.message : String(error);
};

const definedParams = <T extends object>(query: T): Partial<T> =>
  Object.fromEntries(Object.entries(query).filter(([, value]) => value !== undefined && value !== null)) as Partial<T>;

export const getAudioPeaks = async (imageId: number, query: AudioPeaksQuery = {}, signal?: AbortSignal): Promise<AudioPeaksResponse> =>
  (await api.get(`/images/${imageId}/audio/peaks`, { params: definedParams(query), signal })).data;

export const getAudioAnalysis = async (imageId: number, signal?: AbortSignal): Promise<AudioAnalysisResponse> =>
  (await api.get(`/images/${imageId}/audio/analysis`, { signal })).data;

export type AudioEditRole = "regenerated" | "rerendered";

export interface AudioEditRegion {
  /** Seconds on the requested item's timeline. */
  start: number;
  /** Exclusive. */
  end: number;
  role: AudioEditRole;
}

/** held = old audio kept fixed; read = read by the language model; scored = ranked intro candidates; blend = old and new mixed. */
export type AudioEditInputKind = "held" | "read" | "scored" | "blend";

export interface AudioEditInput {
  /** Seconds on the requested item's timeline. */
  start: number;
  /** Exclusive. */
  end: number;
  kind: AudioEditInputKind;
  /** `blend` only: to_new = old fades into new along time, to_old = new fades into old. */
  direction: "to_new" | "to_old" | null;
}

export interface AudioEditHistoryEntry {
  image_id: number;
  /** 0 = the requested item, 1 = its parent, and so on. */
  depth: number;
  generation_type: "aud2aud" | "repaint" | "outpaint_aud";
  operation: string;
  created_at: string | null;
  exact: boolean;
  /** The edit's own spans are known, whether or not any survive in this item. */
  recorded: boolean;
  placed: boolean;
  regions: AudioEditRegion[];
  inputs: AudioEditInput[];
}

export interface AudioEditHistoryResponse {
  image_id: number;
  duration: number | null;
  /** Newest first. */
  edits: AudioEditHistoryEntry[];
  origin: { image_id?: number; generation_type?: string } | null;
  complete: boolean;
}

export const getAudioEditHistory = async (imageId: number, signal?: AbortSignal): Promise<AudioEditHistoryResponse> =>
  (await api.get(`/images/${imageId}/audio/edit-history`, { signal })).data;

/** insert = outpaint extend_forward from the bar; replace = aud2aud retake / rearrange over the phrase's bars. */
export type AceMusicReferenceMode = "insert" | "replace";
export type AceMusicReferenceLevel = "full" | "melody" | "skeleton" | "chords";

/** POST /audio/ace-music/reference-score: exactly one of `source_image_id` / `reference_audio`. Omitted fields use the server defaults. */
export interface AceMusicReferenceScoreRequest {
  /** The song file as the gallery holds it (matched by content hash). */
  target_audio: Blob;
  at_sec: number;
  mode?: AceMusicReferenceMode;
  level?: AceMusicReferenceLevel;
  transpose?: boolean;
  source_image_id?: number | null;
  /** Source song seconds, or the trim of `reference_audio`. */
  source_start_sec?: number | null;
  source_end_sec?: number | null;
  /** A recording of one sung or played line. */
  reference_audio?: Blob | null;
  reference_bpm?: number | null;
}

export interface AceMusicReferenceScore {
  image_id: number;
  source_image_id: number | null;
  /** The song's score with the phrase written in; pass as `ace_music_edit_score`. */
  score: string;
  edit_start_sec: number;
  /** Mode replace only. */
  edit_end_sec: number | null;
  /** 0-based. */
  bar: number;
  reference_bars: number;
  bar_seconds: number;
  melody_voice: string;
  target_key: string;
  written_key: string;
  transposition_semitones: number;
  level: string;
  mode: string;
  source: Record<string, unknown>;
  warnings: string[];
}

export const buildAceMusicReferenceScore = async (
  request: AceMusicReferenceScoreRequest, signal?: AbortSignal,
): Promise<AceMusicReferenceScore> => {
  const { target_audio, reference_audio, ...fields } = request;
  const formData = new FormData();
  formData.append("target_audio", target_audio);
  if (reference_audio) formData.append("reference_audio", reference_audio);
  for (const key of Object.keys(fields)) appendGenerationScalar(formData, fields, key);
  return (await api.post("/audio/ace-music/reference-score", formData, {
    headers: { "Content-Type": "multipart/form-data" }, signal,
  })).data;
};

/** PNG of the STFT magnitude; the frequency axis is the caller's `min_freq`..`max_freq` on `scale`. */
export const getAudioSpectrogram = async (imageId: number, query: AudioSpectrogramQuery, signal?: AbortSignal): Promise<Blob> =>
  (await api.get(`/images/${imageId}/audio/spectrogram.png`, { params: definedParams(query), signal, responseType: "blob" })).data;

export interface AudioHarmonyKey {
  start: number;
  end: number;
  /** e.g. "D major", "E Phrygian". */
  key: string;
  tonic: string;
  /** By the third over the tonic: Dorian and Phrygian are "minor", Lydian and Mixolydian "major". */
  mode: "major" | "minor";
  church_mode?: "ionian" | "aeolian" | "dorian" | "phrygian" | "lydian" | "mixolydian";
  /** Spelled, e.g. ["D", "E", "F♯", ...]. */
  scale: string[];
  scale_name: string;
}

export interface AudioHarmonyTension {
  degree: string;
  /** Offered by the chord scale (listed in `available_tensions`). */
  available: boolean;
}

export type AudioHarmonyBassRole = "root" | "2nd" | "3rd" | "4th" | "5th" | "6th" | "7th" | "outside";

/** A span with `label` "N" (no chord) carries only start, end, label and quality null. */
export interface AudioHarmonyChord {
  start: number;
  end: number;
  /** With tensions and a slash bass, e.g. "Cmaj7(9)/E"; "N" = no chord. */
  label: string;
  /** Without the bass; for an inversion, the chord inverted. */
  base_chord?: string;
  root?: string;
  bass?: string;
  bass_role?: AudioHarmonyBassRole | string;
  /** 0 root position, 1-3 the chord tone in the bass; null for an outside bass. */
  inversion?: number | null;
  special?: "blackadder" | "quartal" | null;
  /** The same notes named on the bass, e.g. "D7(9,♯11) no3". */
  reading?: string | null;
  /** The slash form when the chord was named on its bass instead. */
  upper_structure?: string | null;
  quality: string | null;
  group?: string;
  tension_names?: string[];
  tensions?: AudioHarmonyTension[];
  available_tensions?: string[];
  chord_scale?: string;
  /** Roman numeral in the local key. */
  function?: string | null;
  /** Degree name in the local key, e.g. "Ⅱ7", "♭Ⅵ", "Ⅳm"; null for quartal and Blackadder chords. */
  degree?: string | null;
  category?: AudioHarmonyCategory | null;
  /** E.g. "Ⅴ7/Ⅴ", "subⅤ7/Ⅰ", "Ⅱm7/Ⅳ", "N"; the degree name for most other chords. */
  functional_label?: string | null;
  /** For a modal_mixture chord: "parallel minor", "parallel major", "parallel Dorian", "parallel Phrygian",
   *  "parallel Lydian" or "parallel Mixolydian". */
  borrowed_from?: string | null;
  /** The chord borrows only the minor sixth (Moll-Dur). */
  moll_dur?: boolean;
  /** Another reading of the same chord, e.g. "augmented sixth (German)". */
  also?: string | null;
  /** Near a key change: the chord read in the key before and after it. */
  pivot?: { from: AudioHarmonyPivotSide; to: AudioHarmonyPivotSide } | null;
  /** Cosine of the span's treble chroma with the chord tones. */
  confidence?: number;
}

export type AudioHarmonyCategory =
  | "diatonic"
  | "modal_mixture"
  | "secondary_dominant"
  | "secondary_leading_tone"
  | "related_two"
  | "tritone_substitute"
  | "neapolitan"
  | "chromatic";

export interface AudioHarmonyPivotSide {
  /** E.g. "D major". */
  key: string;
  /** The chord as spelled in that key. */
  label: string;
  degree: string;
  functional_label: string;
}

export interface AudioHarmony {
  duration: number;
  tuning_semitones: number;
  tempo_bpm: number | null;
  beats: number[];
  /** The most common bar length in beats (2, 3 or 4); null without beats. */
  beats_per_bar?: number | null;
  /** Estimated bar lines (seconds), a subset of `beats`. */
  downbeats?: number[];
  keys: AudioHarmonyKey[];
  chords: AudioHarmonyChord[];
}

export const getAudioHarmony = async (imageId: number, signal?: AbortSignal): Promise<AudioHarmony> =>
  (await api.get(`/images/${imageId}/audio/harmony`, { signal })).data;

/** The analysis cached under the audio's SHA-256 (lowercase hex), or null when none is (404). */
export const getCachedAudioHarmony = async (digest: string, signal?: AbortSignal): Promise<AudioHarmony | null> => {
  try {
    return (await api.get(`/audio/harmony/${digest}`, { signal })).data;
  } catch (error) {
    if ((error as { response?: { status?: number } })?.response?.status === 404) return null;
    throw error;
  }
};

/** Keys and chords of a clip that is not a gallery row; the server caches the result by the upload's SHA-256. */
export const analyzeAudioHarmony = async (audio: Blob, filename: string, signal?: AbortSignal): Promise<AudioHarmony> => {
  const formData = new FormData();
  formData.append("audio", audio, filename);
  return (await api.post("/audio/harmony", formData, { headers: { "Content-Type": "multipart/form-data" }, signal })).data;
};

/** One running generation in `GET /generation/status` (`active_generations`). */
export interface ActiveGeneration {
  server_id: string;
  generation_id: number;
  generation_type: string;
  client_request_id: string | null;
  started_at: string;
  current_step: number | null;
  total_steps: number | null;
  phase: string | null;
}

export interface GenerationStatusResponse {
  status: "idle" | "running" | "error";
  generation_type: string | null;
  current_step: number | null;
  total_steps: number | null;
  phase: string | null;
  started_at: string | null;
  updated_at: string | null;
  last_error: string | null;
  last_result: Record<string, unknown> | null;
  warnings?: Array<{ code?: string | null; message: string }>;
  generation_id?: number | null;
  client_request_id?: string | null;
  server_id?: string;
  active_generations?: ActiveGeneration[];
}

export const getGenerationStatus = async (): Promise<GenerationStatusResponse> =>
  (await api.get("/generation/status")).data;

// Full gallery row response, plus the total number of rows that shared
// `hash` (the returned row is the oldest of those, not the only one).
export interface GeneratedImageByHash extends GeneratedImage {
  match_count: number;
}

// Resolves a hash (image_hash / source_image_hash / source_audio_hash /
// ControlNet reference hash) to the gallery row that produced it, when that
// row is not present in the currently loaded gallery page. Throws (axios
// 404) when no row matches -- callers should catch this and fall back to
// their own "not found" messaging.
export const getImageByHash = async (hash: string): Promise<GeneratedImageByHash> => {
  const response = await api.get(`/images/by-hash/${encodeURIComponent(hash)}`);
  return response.data;
};

// deleteFiles=true (default) removes the DB row and every file it owns;
// deleteFiles=false removes only the DB row and leaves files on disk.
export const deleteImage = async (id: number, deleteFiles: boolean = true) => {
  const response = await api.delete(`/images/${id}`, {
    params: { delete_files: deleteFiles },
  });
  return response.data;
};

export const getModels = async (forceRescan = false) => {
  const response = await api.get("/models", {
    params: forceRescan ? { force_rescan: true } : undefined,
  });
  return response.data;
};

export const createScratchMiniT2I = async (
  variant: string,
  vaeType: string,
  name: string,
  targetDir?: string,
) => {
  const response = await api.post("/models/minit2i/create-scratch", {
    variant,
    vae_type: vaeType,
    name,
    target_dir: targetDir ?? null,
  });
  return response.data;
};

export const getCurrentModel = async () => {
  const response = await api.get("/models/current");
  return response.data;
};

export const getCurrentModelComponents = async (forceRescan?: boolean): Promise<CurrentComponentsResponse> => {
  const response = await api.get("/models/current/components", { params: { force_rescan: forceRescan } });
  return response.data;
};

export const getCurrentModelComponentCandidates = async (slot: ComponentSlotId, forceRescan?: boolean) => {
  const response = await api.get("/models/current/components/candidates", { params: { slot, force_rescan: forceRescan } });
  return response.data as {
    model_revision: number;
    component_revision: number;
    slot: ComponentSlotId;
    candidates: ComponentCandidate[];
  };
};

// `projectionPath` (MiniMax-H3 text encoders only) names the projection to pair
// with the new encoder; the backend refuses to pick when several declare that
// encoder's width.
export const switchCurrentModelComponent = async (
  slot: ComponentSlotId,
  candidateId: string,
  expectedModelRevision: number,
  expectedComponentRevision: number,
  projectionPath?: string | null,
) => {
  const response = await api.post("/models/current/components/switch", {
    slot,
    candidate_id: candidateId,
    expected_model_revision: expectedModelRevision,
    expected_component_revision: expectedComponentRevision,
    projection_path: projectionPath || null,
  });
  return response.data as {
    success: boolean;
    operation: Record<string, unknown>;
    components: CurrentComponentsResponse;
  };
};

// `force`: reload even when this model is already the loaded one. Without it the
// backend early-returns, so nothing per-session is reset — which is what makes
// "load the model again" the working recovery for the one-way in-place INT8
// conversion (unet_quantization="int8" on anima/krea2/flux2/ideogram4).
//
// `textEncoderFile` also selects Anima's external Qwen3 file/HF directory.
// `clipProjectionFile` pairs MiniMax-H3 only. Omit
// both to get the loader's preference order and its projection auto-discovery.
export const loadModel = async (
  sourceType: string,
  source: string,
  revision?: string,
  force?: boolean,
  textEncoderFile?: string | null,
  clipProjectionFile?: string | null,
  hybrid?: MiniMaxH3HybridLoadRequest | null
) => {
  const formData = new FormData();
  formData.append("source_type", sourceType);
  formData.append("source", source);
  if (revision) {
    formData.append("revision", revision);
  }
  if (force) {
    formData.append("force", "true");
  }
  if (textEncoderFile) {
    formData.append("text_encoder_file", textEncoderFile);
  }
  if (clipProjectionFile) {
    formData.append("clip_projection_file", clipProjectionFile);
  }
  // Nothing is sent without an overlay: the backend then takes the load path it
  // always took. The recipe fields ride along only with one, so a stale range
  // in a caller's state cannot reach a base-only load.
  if (hybrid?.overlay_file) {
    formData.append("overlay_file", hybrid.overlay_file);
    if (hybrid.preset) {
      formData.append("hybrid_preset", hybrid.preset);
    }
    if (hybrid.block_range_start !== undefined) {
      formData.append("hybrid_block_range_start", String(hybrid.block_range_start));
    }
    if (hybrid.block_range_end !== undefined) {
      formData.append("hybrid_block_range_end", String(hybrid.block_range_end));
    }
    if (hybrid.final_adaln_from_overlay !== undefined) {
      formData.append(
        "hybrid_final_adaln_from_overlay",
        hybrid.final_adaln_from_overlay ? "true" : "false"
      );
    }
  }

  const response = await api.post("/models/load", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  });
  return response.data;
};

export const uploadModel = async (file: File) => {
  const formData = new FormData();
  formData.append("file", file);

  const response = await api.post("/models/upload", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  });
  return response.data;
};

export const getSamplers = async () => {
  const response = await api.get("/samplers");
  return response.data;
};

export const getScheduleTypes = async () => {
  const response = await api.get("/schedule-types");
  return response.data;
};

export const getLoras = async (): Promise<{ loras: Array<LoRAListEntry> }> => {
  const response = await api.get("/loras");
  return response.data;
};

export const getLoraInfo = async (loraName: string): Promise<LoRAInfo> => {
  const response = await api.get(`/loras/${loraName}`);
  return response.data;
};

export interface TokenizeResult {
  token_count: number;
  total_count: number;
  chunks: number;
}

export const tokenizePrompt = async (prompt: string): Promise<TokenizeResult> => {
  const formData = new FormData();
  formData.append("prompt", prompt);

  const response = await api.post("/tokenize", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  });
  return response.data;
};

export const restartBackend = async () => {
  const response = await api.post("/system/restart-backend");
  return response.data;
};

export type FrontendRestartState = "idle" | "stopping" | "building" | "starting" | "done" | "failed" | "dev";

export interface FrontendRestartStatus {
  state: FrontendRestartState;
  mode: "prod" | "dev" | null;
  rebuilt: boolean | null;
  message: string | null;
  started_at: string | null;
  finished_at: string | null;
  log_tail: string[];
  /** Where the backend listens, for polling it directly while the frontend proxy (/api) is down. */
  backend_host: string;
  backend_port: number;
}

/** Stops the production frontend, rebuilds it when its files changed (or `forceRebuild`) and restarts it. */
export const restartFrontend = async (forceRebuild = false): Promise<FrontendRestartStatus> =>
  (await api.post("/system/restart-frontend", null, { params: { force_rebuild: forceRebuild } })).data;

export const getFrontendRestartStatus = async (): Promise<FrontendRestartStatus> =>
  (await api.get("/system/restart-frontend/status")).data;

// --- Process-level quantized GEMM paths -------------------------------------
// These are per-process modes, NOT generation parameters: they are not stored
// with an image and not part of GenerationParams. The path a given image
// actually ran is recorded separately in GeneratedImage.fp8_gemm.

export interface Fp8ScaledMmState {
  enabled: boolean;
  /**
   * Where the current process value came from. "generation" means a generation
   * request carried an explicit `quantized_gemm_mode` and forced the flag for
   * itself; it is distinct from "api" so a manual flip in Settings can be told
   * apart from one a queued generation made.
   */
  origin: "default" | "env" | "api" | "generation";
  /**
   * Probe result per "<device>/<activation dtype>" key. null means no
   * torch._scaled_mm variant worked for that key, so those layers run the
   * dequantized matmul even while `enabled` is true. Empty until an FP8 Linear
   * forward has reached the probe in this process.
   */
  resolved_modes: Record<string, "rowwise_bias" | "rowwise" | "tensorwise" | null>;
}

export interface Int8MmState {
  enabled: boolean;
  /** See Fp8ScaledMmState.origin. */
  origin: "default" | "env" | "api" | "generation";
  /**
   * Probe result per device. "int_mm" means torch._int_mm reproduced an int32
   * reference product; null means it was unusable, so those layers run the
   * dequantized matmul even while `enabled` is true. Empty until an INT8 Linear
   * forward has reached the probe in this process.
   */
  resolved_modes: Record<string, "int_mm" | null>;
}

export const getFp8ScaledMm = async (): Promise<Fp8ScaledMmState> => {
  const response = await api.get("/system/fp8-scaled-mm");
  return response.data;
};

/** Throws on 409 while a generation or training run is active. */
export const setFp8ScaledMm = async (enabled: boolean): Promise<Fp8ScaledMmState> => {
  const response = await api.post("/system/fp8-scaled-mm", { enabled });
  return response.data;
};

export const getInt8Mm = async (): Promise<Int8MmState> => {
  const response = await api.get("/system/int8-mm");
  return response.data;
};

/** Throws on 409 while a generation or training run is active. */
export const setInt8Mm = async (enabled: boolean): Promise<Int8MmState> => {
  const response = await api.post("/system/int8-mm", { enabled });
  return response.data;
};

/** Per-format census of the loaded transformer's Linear modules. */
export interface QuantizedExportInventory {
  /** Int8Linear modules (int8 weight + per-row float32 scale). */
  int8: number;
  /** Fp8Linear modules (float8_e4m3fn weight + per-row float32 scale). */
  e4m3: number;
  /** Optional Iris FP8 E5M2 count. */
  e5m2?: number;
  /** Unquantized nn.Linear modules. */
  plain: number;
  total: number;
}

/**
 * Export job document. Before the first export of a backend process this is
 * just `{ state: "idle" }`; every other field appears once a job has started.
 */
export interface QuantizedExportJob {
  output_kind?: "single_file" | "native_package";
  job_id?: string;
  state: "idle" | "running" | "completed" | "failed";
  arch?: string | null;
  output_path?: string;
  /** Weight file, shard index, or native package manifest. */
  written_path?: string | null;
  processed?: number;
  total?: number;
  message?: string;
  error?: string | null;
  result?: Record<string, any> | null;
  started_at?: number;
  finished_at?: number | null;
}

export interface QuantizedExportStatus {
  output_kind: "single_file" | "native_package";
  /** True when the loaded transformer owns quantized Linear modules. */
  exportable: boolean;
  /** Why it is not exportable; null when it is. */
  reason: string | null;
  arch: string | null;
  source: string | null;
  inventory: QuantizedExportInventory;
  /**
   * True when this session converted the model in place, so a per-layer audit
   * document exists and is written next to the export.
   */
  has_runtime_audit: boolean;
  suggested_path: string | null;
  job: QuantizedExportJob;
}

export const getQuantizedExportStatus = async (): Promise<QuantizedExportStatus> => {
  const response = await api.get("/models/export-quantized");
  return response.data;
};

/**
 * Start the export job. Throws on 409 while a generation, a training run or
 * another export is in flight, and on 400 for an unexportable model or an
 * invalid destination.
 */
export const startQuantizedExport = async (params: {
  output_path: string;
  link_siblings?: boolean;
  overwrite?: boolean;
}): Promise<QuantizedExportJob> => {
  const response = await api.post("/models/export-quantized", params);
  return response.data;
};

export const getControlNets = async () => {
  const response = await api.get("/controlnets");
  return response.data;
};

export interface ControlNetInfo {
  name: string;
  path: string;
  layers: string[];
  is_lllite: boolean;
  exists: boolean;
  architecture?: string | null;
  input_channels?: number | null;
  supports_layer_weights?: boolean;
  has_text_encoder?: boolean;
  error?: string;
}

export const getControlNetInfo = async (controlnetPath: string): Promise<ControlNetInfo> => {
  const response = await api.get(`/controlnets/${encodeURIComponent(controlnetPath)}/info`);
  return response.data;
};

// Temp image storage API
export const uploadTempImage = async (imageBase64: string): Promise<string> => {
  const formData = new FormData();
  formData.append("image_base64", imageBase64);

  const response = await api.post("/temp-images/upload", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  });

  return response.data.image_id;
};

export const getTempImage = async (imageId: string): Promise<string> => {
  const response = await api.get(`/temp-images/${imageId}`);
  return response.data.image_base64;
};

export const deleteTempImage = async (imageId: string): Promise<void> => {
  await api.delete(`/temp-images/${imageId}`);
};

export const cleanupTempImages = async (maxAgeHours: number = 24): Promise<number> => {
  const response = await api.post("/temp-images/cleanup", null, {
    params: { max_age_hours: maxAgeHours },
  });
  return response.data.deleted_count;
};

// ControlNet Preprocessor API
export interface PreprocessorInfo {
  id: string;
  name: string;
  category: string;
}

export const detectControlNetPreprocessor = async (modelPath: string): Promise<{
  model_path: string;
  preprocessor: string;
  requires_preprocessing: boolean;
}> => {
  const response = await api.get("/controlnet/detect-preprocessor", {
    params: { model_path: modelPath },
  });
  return response.data;
};

export const preprocessControlNetImage = async (
  imageBlob: Blob,
  preprocessor: string,
  options: ControlNetPreprocessorParams = {},
  nativeIris?: boolean,
): Promise<{ preprocessed_image: string; preprocessor: string }> => {
  const formData = new FormData();
  formData.append("image", imageBlob);
  formData.append("preprocessor", preprocessor);
  for (const [key, value] of Object.entries(options)) {
    if (value !== undefined && value !== null) formData.append(key, value.toString());
  }
  if (nativeIris !== undefined) formData.append("native_iris", String(nativeIris));

  const response = await api.post("/controlnet/preprocess-image", formData, {
    headers: {
      "Content-Type": "multipart/form-data",
    },
  });
  return response.data;
};

export const getAvailablePreprocessors = async (): Promise<{ preprocessors: PreprocessorInfo[] }> => {
  const response = await api.get("/controlnet/preprocessors");
  return response.data;
};

// Video mask timeline preview: rasterizes a spatial mask manifest (the exact
// wire format /generate/inpaint/video's spatial_mask_manifest/_ids/_files use)
// for an explicit list of frames, without loading a model or generating
// anything. See openapi.yaml's /video-mask/preview and
// backend/core/inference/video_mask_preview.py for what this actually does.
export interface VideoMaskPreviewFrame {
  frame: number;
  x_offset: number;
}

export interface VideoMaskPreviewResult {
  canvas_width: number;
  canvas_height: number;
  frame_width: number;
  frame_height: number;
  frames: VideoMaskPreviewFrame[];
  /**
   * Always includes a trailing summary entry (e.g. "3 more warning(s) not
   * shown...") when the backend's `X-Mask-Preview-Meta` header had to drop
   * some warnings to stay under its byte budget -- see
   * `warnings_truncated` in `openapi.yaml`'s `VideoMaskPreviewResponse`.
   * Callers that just render every entry in this array (the common case)
   * therefore never need to read `warnings_truncated` themselves.
   */
  warnings: string[];
  /** Present only when `warnings` above was capped server-side; already folded into the trailing summary entry in `warnings`. */
  warnings_truncated?: number;
  /**
   * A `blob:` object URL for the sprite strip (the route returns raw
   * `image/png` bytes, not base64-in-JSON). The caller is responsible for
   * `URL.revokeObjectURL`-ing the PREVIOUS value once a new result replaces
   * it -- see `useMaskPreview.ts`, which owns that lifecycle.
   */
  strip_png: string;
}

/**
 * Thrown by `previewVideoMask` when the backend answers 409 because one or
 * more `spatial_mask_refs` entries could not be resolved (e.g. the temp file
 * was swept). `unresolvedRefIds` are manifest mask IDs, not the refs
 * themselves -- a caller retries by re-sending the SAME request with just
 * those IDs' assets uploaded as bytes instead of by ref.
 */
export class VideoMaskRefUnresolvedError extends Error {
  code = "SUSHIUI_VIDEO_MASK_REF_UNRESOLVED";
  unresolvedRefIds: string[];
  constructor(unresolvedRefIds: string[]) {
    super(`Video mask ref(s) could not be resolved: ${unresolvedRefIds.join(", ")}`);
    this.name = "VideoMaskRefUnresolvedError";
    this.unresolvedRefIds = unresolvedRefIds;
  }
}

// `responseType: "blob"` means axios hands back an error response's JSON
// body as an unparsed Blob too (it only auto-parses the success path) --
// this reads it back out so the 409 case above can be told apart from any
// other failure.
async function readBlobErrorBody(data: unknown): Promise<{ error?: string; detail?: string } | null> {
  if (typeof Blob === "undefined" || !(data instanceof Blob)) return null;
  try {
    return JSON.parse(await data.text());
  } catch {
    return null;
  }
}

export const previewVideoMask = async (
  manifestJson: string,
  maskParts: Array<{ id: string; file: File }>,
  maskRefParts: Array<{ id: string; ref: string }>,
  frames: number[],
  maxSize = 256,
): Promise<VideoMaskPreviewResult> => {
  const formData = new FormData();
  formData.append("spatial_mask_manifest", manifestJson);
  for (const part of maskParts) {
    formData.append("spatial_mask_ids", part.id);
    formData.append("spatial_mask_files", part.file, sanitizeMaskAssetFilename(part.id));
  }
  for (const part of maskRefParts) {
    formData.append("spatial_mask_ref_ids", part.id);
    formData.append("spatial_mask_refs", part.ref);
  }
  for (const frame of frames) {
    formData.append("frames", String(frame));
  }
  formData.append("max_size", String(maxSize));

  try {
    const response = await api.post("/video-mask/preview", formData, {
      headers: { "Content-Type": "multipart/form-data" },
      responseType: "blob",
    });
    const metaHeader = response.headers["x-mask-preview-meta"] as string | undefined;
    const meta = metaHeader ? JSON.parse(metaHeader) : {};
    const warnings: string[] = Array.isArray(meta.warnings) ? meta.warnings : [];
    if (typeof meta.warnings_truncated === "number" && meta.warnings_truncated > 0) {
      warnings.push(
        `${meta.warnings_truncated} more warning(s) not shown (the server caps how many fit in one response).`,
      );
    }
    return {
      ...meta,
      warnings,
      strip_png: URL.createObjectURL(response.data as Blob),
    } as VideoMaskPreviewResult;
  } catch (err) {
    if (axios.isAxiosError(err) && err.response?.status === 409) {
      const body = await readBlobErrorBody(err.response.data);
      if (body?.error === "Video mask ref unresolved" && typeof body.detail === "string") {
        try {
          const parsedDetail = JSON.parse(body.detail) as { unresolved_ref_ids?: unknown };
          if (Array.isArray(parsedDetail.unresolved_ref_ids)) {
            throw new VideoMaskRefUnresolvedError(parsedDetail.unresolved_ref_ids as string[]);
          }
        } catch (parseErr) {
          if (parseErr instanceof VideoMaskRefUnresolvedError) throw parseErr;
          // Malformed 409 body: fall through and rethrow the original error.
        }
      }
    }
    throw err;
  }
};

// MiniMax-H3 Prompt Assist API
export type H3PromptMode = "t2va" | "i2va" | "fl2va" | "l2va" | "ref2va";
export type PromptAssistProvider = "lm_studio" | "ollama";

export interface PromptAssistDefaults {
  provider: PromptAssistProvider;
  lm_studio_base_url: string;
  ollama_base_url: string;
  temperature: number;
  top_p: number;
  max_output_tokens: number;
  context_length: number;
  timeout_seconds: number;
  auto_on_generate: boolean;
}

export interface PromptAssistReference {
  token: string;
  kind: "picture" | "video" | "audio" | "subject";
  role: string;
  description?: string;
}

export interface PromptAssistSettings {
  provider: PromptAssistProvider;
  base_url: string;
  model: string;
  api_key?: string;
  temperature: number;
  top_p: number;
  max_output_tokens: number;
  context_length: number;
  timeout_seconds: number;
  auto_on_generate: boolean;
}

export interface PromptAssistTransformRequest extends Omit<PromptAssistSettings, "auto_on_generate"> {
  prompt: string;
  mode: H3PromptMode;
  duration_seconds: number;
  references: PromptAssistReference[];
  // What to change THIS TIME (e.g. "make the drop harder"), used only when
  // `revise` is true. Sent as its own field, never appended into `prompt`
  // -- folding an instruction into the prompt text lets the LLM read it as
  // more content to describe instead of a directive to apply.
  instruction?: string;
  // False (default): `prompt` is freeform intent to expand, exactly as
  // this has always behaved. True: `prompt` is the CURRENT, already-
  // structured prompt -- the base text to preserve -- and `instruction`
  // (required when true) is the edit to apply to it.
  revise?: boolean;
  force_refresh?: boolean;
}

export interface PromptAssistResponse {
  prompt: string;
  warnings: string[];
  valid: boolean;
  cached?: boolean;
  cache_key?: string;
  provider?: string;
  model?: string;
  revise?: boolean;
  // A unified line diff between the revise-mode base text and `prompt`,
  // present only when the request had `revise` true. Lets a caller show
  // the user whether a revise made a targeted edit or rewrote the whole
  // piece -- "only the named parts changed" is not machine-checkable, a
  // diff against the base is.
  diff_summary?: string | null;
}

export interface PromptAssistModel {
  id: string;
  name: string;
  loaded: boolean;
  size_bytes?: number | null;
}

export const getPromptAssistDefaults = async (): Promise<PromptAssistDefaults> => {
  const response = await api.get("/schema/prompt-assist-defaults");
  return response.data;
};

export const listPromptAssistModels = async (
  provider: PromptAssistProvider,
  base_url: string,
  api_key = "",
): Promise<PromptAssistModel[]> => {
  const response = await api.post("/prompt-assist/models", { provider, base_url, api_key });
  return response.data.models;
};

export const createH3PromptTemplate = async (
  prompt: string,
  mode: H3PromptMode,
  duration_seconds: number,
): Promise<PromptAssistResponse> => {
  const response = await api.post("/prompt-assist/template", { prompt, mode, duration_seconds });
  return response.data;
};

export const transformH3Prompt = async (
  request: PromptAssistTransformRequest,
): Promise<PromptAssistResponse> => {
  const response = await api.post("/prompt-assist/transform", request, {
    timeout: Math.max(1000, request.timeout_seconds * 1000 + 5000),
  });
  return response.data;
};

export const clearPromptAssistCache = async (): Promise<number> => {
  const response = await api.post("/prompt-assist/cache/clear");
  return response.data.deleted;
};

export type Qwen21PromptUpsampleEngine = "official" | "lm_studio" | "ollama";

export interface Qwen21PromptUpsampleDefaults {
  enabled: boolean;
  engine: Qwen21PromptUpsampleEngine;
  base_url: string;
  model: string;
  temperature: number;
  top_p: number;
  top_k: number;
  max_output_tokens: number;
  context_length: number;
  timeout_seconds: number;
}

export interface Qwen21PromptUpsampleSettings extends Qwen21PromptUpsampleDefaults {
  api_key?: string;
}

export interface Qwen21PromptUpsampleRequest extends Omit<Qwen21PromptUpsampleSettings, "enabled"> {
  prompt: string;
  mode: "t2i" | "i2i";
  images: string[];
  force_refresh?: boolean;
}

export interface Qwen21PromptUpsampleResponse {
  prompt: string;
  rewritten_prompt: string;
  wh_ratio: string;
  ratio_follow: string;
  warnings: string[];
  engine: string;
  model: string;
  cached: boolean;
}

export const getQwen21PromptUpsampleDefaults = async (): Promise<Qwen21PromptUpsampleDefaults> => {
  const response = await api.get("/schema/qwen-image-21-prompt-upsample-defaults");
  return response.data;
};

export const transformQwen21Prompt = async (
  request: Qwen21PromptUpsampleRequest,
): Promise<Qwen21PromptUpsampleResponse> => {
  const response = await api.post("/prompt-assist/qwen-image-21/transform", request, {
    timeout: Math.max(1000, request.timeout_seconds * 1000 + 5000),
  });
  return response.data;
};

// MiniMax Music 3 Caption Rewriter API
//
// Sibling of the MiniMax-H3 prompt assist API above: same provider/model
// listing endpoint and settings shape, different transform contract (no
// mode/duration/references — a music caption has none of those concepts).
//
// Deliberately no lm_studio_base_url/ollama_base_url here: the server's
// `_prompt_assist_base_url()` resolves an empty base_url from H3's
// PROMPT_ASSIST_DEFAULTS regardless of which rewriter is calling it (one
// local LM Studio/Ollama server serves both), so a second, music-only copy
// of those two keys would only be able to drift from what the server
// actually uses. Read them from `getPromptAssistDefaults()` instead.
export interface MusicPromptAssistDefaults {
  provider: PromptAssistProvider;
  temperature: number;
  top_p: number;
  max_output_tokens: number;
  context_length: number;
  timeout_seconds: number;
}

export interface MusicPromptAssistSettings {
  provider: PromptAssistProvider;
  base_url: string;
  model: string;
  api_key?: string;
  temperature: number;
  top_p: number;
  max_output_tokens: number;
  context_length: number;
  timeout_seconds: number;
}

export interface MusicPromptAssistTransformRequest extends MusicPromptAssistSettings {
  // A short caption to expand (default), or -- when `revise` is true --
  // the CURRENT, already-expanded Structured Caption, treated as the base
  // text to preserve.
  caption: string;
  lyrics?: string;
  // Standing rules that hold for the piece regardless of pass. Distinct
  // from `instruction`, which is what to change this time.
  constraints?: string;
  // What to change THIS TIME, used only when `revise` is true. Sent as its
  // own field, never appended into `caption` -- see the same rationale on
  // `PromptAssistTransformRequest.instruction`.
  instruction?: string;
  // False (default): `caption` is a short caption to expand. True:
  // `caption` is the CURRENT Structured Caption -- the base text to
  // preserve -- and `instruction` (required when true) is the edit to
  // apply to it.
  revise?: boolean;
  force_refresh?: boolean;
}

export const getMusicPromptAssistDefaults = async (): Promise<MusicPromptAssistDefaults> => {
  const response = await api.get("/schema/prompt-assist-music-defaults");
  return response.data;
};

export const transformMusic3Caption = async (
  request: MusicPromptAssistTransformRequest,
): Promise<PromptAssistResponse> => {
  const response = await api.post("/prompt-assist/music/transform", request, {
    timeout: Math.max(1000, request.timeout_seconds * 1000 + 5000),
  });
  return response.data;
};

export const clearMusicPromptAssistCache = async (): Promise<number> => {
  const response = await api.post("/prompt-assist/music/cache/clear");
  return response.data.deleted;
};

// MiniMax Music 3 Lyrics Assistant API
//
// Sibling of the caption rewriter above, not an extension of it: its own
// cache, its own defaults endpoint. Three modes (design doc, "Three
// user-selected modes"):
//   - "format" — deterministic, no LLM, no network settings needed.
//   - "structure" / "complete" — LLM-driven, share the caption rewriter's
//     provider/model shape.
export type MusicLyricsAssistMode = "format" | "structure" | "complete";

export interface MusicLyricsAssistDefaults {
  mode: MusicLyricsAssistMode;
  provider: PromptAssistProvider;
  temperature: number;
  top_p: number;
  max_output_tokens: number;
  context_length: number;
  timeout_seconds: number;
}

export interface MusicLyricsAssistSettings {
  provider: PromptAssistProvider;
  base_url: string;
  model: string;
  api_key?: string;
  temperature: number;
  top_p: number;
  max_output_tokens: number;
  context_length: number;
  timeout_seconds: number;
}

export interface MusicLyricsAssistTransformRequest extends MusicLyricsAssistSettings {
  mode: "structure" | "complete";
  // Non-revise "complete" mode: optional creative direction. When `revise`
  // is true (either mode): optional additional direction alongside
  // `instruction`.
  theme?: string;
  // Non-revise "complete" mode: partial lyrics to preserve and complete
  // around. Ignored in non-revise "structure" mode. When `revise` is true
  // (either mode): the CURRENT lyrics or structure/tag map, REQUIRED --
  // the base text to preserve, not a fragment to complete around.
  lyrics?: string;
  // Standing rules that hold for the piece regardless of pass. Distinct
  // from `instruction`, which is what to change this time.
  constraints?: string;
  // What to change THIS TIME, required and used only when `revise` is
  // true. Sent as its own field, never appended into `lyrics` -- see the
  // same rationale on `PromptAssistTransformRequest.instruction`.
  instruction?: string;
  // False (default): behaves exactly as this has always behaved for
  // `mode`. True: `lyrics` is the base text to preserve and `instruction`
  // is the edit to apply -- for "structure", an edit to the tag sequence
  // itself; for "complete", an edit to the written words.
  revise?: boolean;
  force_refresh?: boolean;
}

export interface MusicLyricsAssistResponse {
  lyrics: string;
  warnings: string[];
  valid: boolean;
  cached?: boolean;
  cache_key?: string;
  provider?: string;
  model?: string;
  mode?: string;
  revise?: boolean;
  // A unified line diff between the revise-mode base `lyrics` and the
  // returned `lyrics`, present only when the request had `revise` true.
  diff_summary?: string | null;
}

export interface MusicLyricsFormatResponse {
  lyrics: string;
  warnings: string[];
}

export const getMusicLyricsAssistDefaults = async (): Promise<MusicLyricsAssistDefaults> => {
  const response = await api.get("/schema/prompt-assist-music-lyrics-defaults");
  return response.data;
};

export const formatMusic3Lyrics = async (lyrics: string): Promise<MusicLyricsFormatResponse> => {
  const response = await api.post("/prompt-assist/music/lyrics/format", { lyrics });
  return response.data;
};

export const transformMusic3Lyrics = async (
  request: MusicLyricsAssistTransformRequest,
): Promise<MusicLyricsAssistResponse> => {
  const response = await api.post("/prompt-assist/music/lyrics/transform", request, {
    timeout: Math.max(1000, request.timeout_seconds * 1000 + 5000),
  });
  return response.data;
};

export const clearMusicLyricsAssistCache = async (): Promise<number> => {
  const response = await api.post("/prompt-assist/music/lyrics/cache/clear");
  return response.data.deleted;
};

// TIPO API
export interface TIPOGenerateRequest {
  input_prompt: string;
  model_name?: string;  // Model to use (auto-loads if not loaded)
  tag_length?: string;  // very_short, short, long, very_long
  nl_length?: string;
  temperature?: number;
  top_p?: number;
  top_k?: number;
  max_new_tokens?: number;
  ban_tags?: string;  // Comma-separated tags to exclude from generation
  category_order?: string[];
  enabled_categories?: Record<string, boolean>;
  treat_as_nl?: boolean;  // Treat input as natural language instead of tags
}

export interface TIPOParsedOutput {
  rating: string;
  artist: string;
  copyright: string;
  characters: string;
  target: string;
  short_nl: string;
  long_nl: string;
  tags: string[];
  special_tags: string[];
  quality_tags: string[];
  meta_tags: string[];
  general_tags: string[];
}

export interface TIPOGenerateResponse {
  status: string;
  original_prompt: string;
  raw_output: string;
  parsed: TIPOParsedOutput;
  generated_prompt: string;
}

export interface TIPOStatusResponse {
  loaded: boolean;
  model_name: string | null;
  device: string;
}

export const generateTIPOPrompt = async (request: TIPOGenerateRequest): Promise<TIPOGenerateResponse> => {
  const response = await api.post("/tipo/generate", request);
  return response.data;
};

export const loadTIPOModel = async (model_name: string = "KBlueLeaf/TIPO-500M") => {
  const response = await api.post("/tipo/load-model", { model_name });
  return response.data;
};

export const getTIPOStatus = async (): Promise<TIPOStatusResponse> => {
  const response = await api.get("/tipo/status");
  return response.data;
};

export const unloadTIPOModel = async () => {
  const response = await api.post("/tipo/unload");
  return response.data;
};

export const cancelGeneration = async () => {
  noteGenerationCancellation();
  const response = await api.post("/cancel");
  return response.data;
};

// Image Tagger API
export interface TaggerPredictionsResponse {
  status: string;
  predictions: {
    rating: [string, number][];
    general: [string, number][];
    artist: [string, number][];
    character: [string, number][];
    copyright: [string, number][];
    meta: [string, number][];
    quality: [string, number][];
    model: [string, number][];
  };
}

export interface TaggerStatusResponse {
  loaded: boolean;
  model_path: string | null;
  tag_mapping_path: string | null;
  model_version: string | null;
}

export const loadTaggerModel = async (
  model_path?: string,
  tag_mapping_path?: string,
  use_gpu: boolean = true,
  use_huggingface: boolean = true,
  repo_id: string = "cella110n/cl_tagger",
  model_version: string = "cl_tagger_1_02"
) => {
  const response = await api.post("/tagger/load-model", {
    model_path,
    tag_mapping_path,
    use_gpu,
    use_huggingface,
    repo_id,
    model_version,
  });
  return response.data;
};

export const predictTags = async (
  image_base64: string,
  gen_threshold: number = 0.45,
  char_threshold: number = 0.45,
  model_version: string = "cl_tagger_1_02",
  auto_unload: boolean = true,
  thresholds?: { [key: string]: number }
): Promise<TaggerPredictionsResponse> => {
  const response = await api.post("/tagger/predict", {
    image_base64,
    gen_threshold,
    char_threshold,
    model_version,
    auto_unload,
    thresholds,
  });
  return response.data;
};

export const getTaggerStatus = async (): Promise<TaggerStatusResponse> => {
  const response = await api.get("/tagger/status");
  return response.data;
};

export const unloadTaggerModel = async () => {
  const response = await api.post("/tagger/unload");
  return response.data;
};

// ─── SigLIP2 Tagger ───────────────────────────────────────────────────────────

export interface SigLIP2LoadRequest {
  checkpoint_path: string;
  vision_encoder_path?: string;
  vocab_path: string;
  lora_rank?: number;
  lora_alpha?: number;
}

export interface SigLIP2TagResult {
  tag: string;
  prob: number;          // raw sigmoid probability (always)
  raw_prob?: number;     // alias for prob (backward compat)
  cal_prob?: number;     // Jeffreys-calibrated probability (present when calibration table available)
  category: string;
}

export interface SigLIP2PredictResponse {
  tags: SigLIP2TagResult[];
  quality_top: SigLIP2TagResult | null;
  rating_top: SigLIP2TagResult | null;
  num_predicted: number;
  source?: string;
  run_id?: string;
  calibrated?: boolean;
  has_calibration?: boolean;    // true when cal_prob fields are present in results
  used_best_thr?: boolean;      // true when per-tag best_thr was used
  ood_distance?: number | null; // Mahalanobis distance (null when OOD detection not used)
}

export interface SigLIP2StatusResponse {
  architecture?: "siglip2" | "foveatag";
  loaded: boolean;
  checkpoint_path: string;
  vocab_path: string;
  model_type: string;
  num_tags: number;
  lr_matrix_loaded?: boolean;
  has_tag_metrics?: boolean;
  has_ood_reference?: boolean;
  ood_p50?: number | null;
  ood_p95?: number | null;
  calib_method?: string;
  calib_eps?: number;
  calib_prior_strength?: number;
}

export interface SigLIP2CalibrationSettings {
  method: "jeffreys" | "beta_bb";
  eps: number;
  prior_strength: number;
  has_tag_metrics?: boolean;
}

export const getCalibrationSettings = async (): Promise<SigLIP2CalibrationSettings> => {
  const response = await api.get("/tagger/siglip2/calibration");
  return response.data;
};

export const setCalibrationSettings = async (
  settings: Omit<SigLIP2CalibrationSettings, "has_tag_metrics">
): Promise<SigLIP2CalibrationSettings> => {
  const response = await api.post("/tagger/siglip2/calibration", settings);
  return response.data;
};

export interface TagMetricsData {
  n_tags: number;
  total_images: number;
  hard_lo: number;
  hard_hi: number;
  tag_names: string[];
  categories: string[];
  n_pos: (number | null)[];
  n_neg: (number | null)[];
  global_freq: (number | null)[];
  hard_rate: (number | null)[];
  fp_rate_50: (number | null)[];
  fn_rate_50: (number | null)[];
  best_f1: (number | null)[];
  best_thr: (number | null)[];
}

export const fetchTagMetrics = async (): Promise<TagMetricsData> => {
  const response = await api.get("/tagger/siglip2/tag-metrics");
  return response.data as TagMetricsData;
};

export type SigLIP2ContextMethod = "none" | "head_sim" | "lr_matrix";

export interface SigLIP2PredictOptions {
  known_tags_pos?: string[];
  known_tags_neg?: string[];
  context_method?: SigLIP2ContextMethod;
  context_lambda?: number;
  use_training_model?: boolean;
  use_calibration?: boolean;       // legacy
  use_per_tag_threshold?: boolean; // new: filter by per-tag best_thr
  min_best_thr?: number;           // clamp floor for best_thr (default 0.30)
  min_best_f1?: number;            // skip tags with best_f1 below this (default 0.05)
  use_ood_detection?: boolean;     // raise threshold for OOD images (requires OOD reference)
}

export const loadSigLIP2Model = async (req: SigLIP2LoadRequest) => {
  const response = await api.post("/tagger/siglip2/load", req);
  return response.data as { status: string; model_type: string; num_tags: number; architecture?: "siglip2" | "foveatag" };
};

export const predictSigLIP2Tags = async (
  image_base64: string,
  threshold: number = 0.5,
  options?: SigLIP2PredictOptions,
): Promise<SigLIP2PredictResponse> => {
  const body: Record<string, unknown> = { image_base64, threshold };
  if (options?.known_tags_pos && options.known_tags_pos.length > 0) {
    body.known_tags_pos = options.known_tags_pos;
  }
  if (options?.known_tags_neg && options.known_tags_neg.length > 0) {
    body.known_tags_neg = options.known_tags_neg;
  }
  if (options?.context_method) {
    body.context_method = options.context_method;
  }
  if (typeof options?.context_lambda === "number") {
    body.context_lambda = options.context_lambda;
  }
  if (options?.use_training_model) {
    body.use_training_model = true;
  }
  if (typeof options?.use_calibration === "boolean") {
    body.use_calibration = options.use_calibration;
  }
  if (options?.use_per_tag_threshold) {
    body.use_per_tag_threshold = true;
  }
  if (typeof options?.min_best_thr === "number") {
    body.min_best_thr = options.min_best_thr;
  }
  if (typeof options?.min_best_f1 === "number") {
    body.min_best_f1 = options.min_best_f1;
  }
  if (options?.use_ood_detection) {
    body.use_ood_detection = true;
  }
  const response = await api.post("/tagger/siglip2/predict", body);
  return response.data;
};

export const buildSigLIP2OodReference = async (
  image_dir: string,
  max_images: number = 2000,
): Promise<{ n_images: number; n_errors: number; p50: number; p95: number; save_path: string }> => {
  const response = await api.post("/tagger/siglip2/build-ood-reference", { image_dir, max_images });
  return response.data;
};

export const getSigLIP2Status = async (): Promise<SigLIP2StatusResponse> => {
  const response = await api.get("/tagger/siglip2/status");
  return response.data;
};

export const unloadSigLIP2Model = async () => {
  const response = await api.post("/tagger/siglip2/unload");
  return response.data;
};

export const mergeSigLIP2LoRA = async (output_path: string) => {
  const response = await api.post("/tagger/siglip2/merge-lora", { output_path });
  return response.data as { saved_path: string };
};

export const exportSigLIP2ONNX = async (output_path: string, max_num_patches: number = 256, strip_unknown_tags: boolean = false, also_split: boolean = false, use_model_stem: boolean = false) => {
  const response = await api.post("/tagger/siglip2/export-onnx", { output_path, max_num_patches, strip_unknown_tags, also_split, use_model_stem });
  return response.data as { saved_path: string; vocab_path: string };
};

export interface SigLIP2CheckpointMeta {
  lora_rank?: number;
  lora_alpha?: number;
  num_tags?: number;
  training_method?: string;
  [key: string]: unknown;
}

export const getSigLIP2CheckpointMeta = async (path: string): Promise<SigLIP2CheckpointMeta> => {
  const response = await api.get("/tagger/siglip2/checkpoint-meta", { params: { path } });
  return response.data as SigLIP2CheckpointMeta;
};

export interface SigLIP2ExtractEncoderResponse {
  output_path: string;
  num_params: number;
  hidden_size: number;
  num_layers: number;
}

export const extractSigLIP2Encoder = async (
  repo_id: string,
  output_path: string,
  encoder_type: "vision" | "text" = "vision",
): Promise<SigLIP2ExtractEncoderResponse> => {
  const response = await api.post("/tagger/siglip2/extract-encoder", {
    repo_id,
    output_path,
    encoder_type,
  });
  return response.data;
};

export interface VocabularyData {
  num_tags: number;
  tag_to_idx: Record<string, number>;
  idx_to_tag: Record<string, string>;
  tag_to_category: Record<string, string>;
  categories: Record<string, string[]>;
}

export const getTaggerRunVocabulary = async (runId: string): Promise<VocabularyData> => {
  const response = await api.get(`/tagger-training/runs/${runId}/vocabulary`);
  return response.data as VocabularyData;
};

export const getSigLIP2LoadedVocabulary = async (): Promise<VocabularyData> => {
  const response = await api.get("/tagger/siglip2/vocabulary");
  return response.data as VocabularyData;
};

// ---------------------------------------------------------------------------
// Tagger Browser API
// After opening a folder, file operations use an opaque workspace ID and rel_path.
// ---------------------------------------------------------------------------

/** Image entry returned by /tagger/browser/list — no absolute path field. */
export interface BrowserImageEntry {
  rel_path: string;
  has_tags: boolean;
  mtime: number;
  tags?: string[]; // present when include_tags=true
}

export interface BrowserListResponse {
  images: BrowserImageEntry[];
}

export interface BrowserWorkspaceResponse {
  ok: boolean;
  workspace_id: string | null;
  display_name: string | null;
}

export interface BrowserTagsResponse {
  tags: string[];
  raw: string;
}

export type BrowserTagsBatchItem =
  | { rel_path: string; tags: string[]; error?: never }
  | { rel_path: string; tags?: never; error: string };

export type BrowserBatchEvent =
  | { type: "done"; i: number; total: number; rel_path: string; n_tags: number }
  | { type: "skip"; i: number; total: number; rel_path: string }
  | { type: "error"; i: number; total: number; rel_path: string; error: string }
  | { type: "fatal"; error: string }
  | { type: "complete"; total: number };

/** Set browser root by typed path. Returns display_name (folder basename only). */
export const browserSetDirectory = async (
  dir: string
): Promise<BrowserWorkspaceResponse> => {
  const response = await api.post("/tagger/browser/set-directory", { dir });
  return response.data as BrowserWorkspaceResponse;
};

/** Open native OS folder picker. Returns display_name (folder basename only). */
export const browserPickDirectory = async (): Promise<BrowserWorkspaceResponse> => {
  const response = await api.post("/tagger/browser/pick-directory");
  return response.data as BrowserWorkspaceResponse;
};

export const openDatasetWorkspace = async (
  datasetId: number
): Promise<BrowserWorkspaceResponse> => {
  const response = await api.post(`/datasets/${datasetId}/workspace`);
  return response.data as BrowserWorkspaceResponse;
};

/** List images under the active browser root. */
export const browserListImages = async (
  workspace_id: string,
  recursive = false,
  includeTags = false
): Promise<BrowserListResponse> => {
  const response = await api.get("/tagger/browser/list", {
    params: { workspace_id, recursive, include_tags: includeTags },
  });
  return response.data as BrowserListResponse;
};

export const browserGetTags = async (
  workspace_id: string,
  rel_path: string
): Promise<BrowserTagsResponse> => {
  const response = await api.get("/tagger/browser/tags", {
    params: { workspace_id, rel_path },
  });
  return response.data as BrowserTagsResponse;
};

export const browserGetTagsBatch = async (
  workspace_id: string,
  rel_paths: string[]
): Promise<BrowserTagsBatchItem[]> => {
  const response = await api.post("/tagger/browser/tags/batch", { workspace_id, rel_paths });
  return (response.data as { items: BrowserTagsBatchItem[] }).items;
};

export const browserSaveTags = async (
  workspace_id: string,
  rel_path: string,
  tags: string[]
): Promise<void> => {
  await api.post("/tagger/browser/tags", { workspace_id, rel_path, tags });
};

/** Build URL for an image served by rel_path. */
export const browserImageUrl = (
  workspace_id: string,
  rel_path: string,
  size = 0
): string => {
  const encoded = encodeURIComponent(rel_path);
  const workspace = encodeURIComponent(workspace_id);
  return `/api/v1/tagger/browser/image?workspace_id=${workspace}&rel_path=${encoded}&size=${size}`;
};

export const browserBatchInfer = (
  workspace_id: string,
  rel_paths: string[],
  options: { overwrite?: boolean; use_ood_detection?: boolean },
  onProgress: (ev: BrowserBatchEvent) => void
): AbortController => {
  const ctrl = new AbortController();
  (async () => {
    let terminalEventReceived = false;
    try {
      const res = await fetch("/api/v1/tagger/browser/batch-infer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ workspace_id, rel_paths, ...options }),
        signal: ctrl.signal,
      });
      if (!res.ok) {
        const message = await res.text();
        onProgress({ type: "fatal", error: message || `HTTP ${res.status}` });
        return;
      }
      if (!res.body) {
        onProgress({ type: "fatal", error: "The server returned no progress stream." });
        return;
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const parts = buf.split("\n\n");
        buf = parts.pop() ?? "";
        for (const part of parts) {
          if (part.startsWith("data: ")) {
            try {
              const event = JSON.parse(part.slice(6)) as BrowserBatchEvent;
              if (event.type === "complete") terminalEventReceived = true;
              onProgress(event);
            } catch {
              // ignore malformed SSE
            }
          }
        }
      }
      if (!terminalEventReceived && !ctrl.signal.aborted) {
        onProgress({ type: "fatal", error: "The progress stream ended before completion." });
      }
    } catch (error) {
      if (!ctrl.signal.aborted) {
        onProgress({
          type: "fatal",
          error: error instanceof Error ? error.message : "Batch inference failed.",
        });
      }
    }
  })();
  return ctrl;
};

export const addTagToCategory = async (
  tag: string,
  category: string,
  count: number = 1
): Promise<{
  status: string;
  message: string;
  tag: string;
  category: string;
  count: number;
  json_updated: boolean;
  updated_datasets: number;
}> => {
  const response = await api.post("/tag-category/add", {
    tag,
    category,
    count
  });
  return response.data;
};

export interface GPUStats {
  index: number; // physical index from nvidia-smi; ignores CUDA_VISIBLE_DEVICES
  cuda_index: number | null; // index torch addresses it by = the value to send as gpu_index; null when not visible to torch
  name: string;
  vram_used_gb: number;
  vram_total_gb: number;
  vram_percent: number;
  gpu_utilization: number | null;
  temperature: number | null;
  power_watts: number | null;
}

export interface GPUStatsResponse {
  available: boolean;
  gpus?: GPUStats[];
  error?: string;
}

export const getGPUStats = async (): Promise<GPUStatsResponse> => {
  const response = await api.get("/system/gpu-stats");
  return response.data;
};

export default api;


export interface CaptionProcessingConfig {
  caption_types?: string[];  // Caption types to use for training (e.g., ["tags", "natural_language"]). Empty = auto-select.
  normalize_tags?: boolean;  // Normalize tags to standard format (default: true)
  category_order?: string[];  // Category order (e.g., ["Rating", "Quality", "Character", ...])
  caption_dropout_rate?: number;
  token_dropout_rate?: number;
  keep_tokens?: number;
  shuffle_tokens?: boolean;
  shuffle_per_epoch?: boolean;
  shuffle_keep_first_n?: number;
  shuffle_tag_groups?: string[];  // Tag groups to shuffle (e.g., ["Character", "General"])
  shuffle_groups_together?: boolean;  // Shuffle all groups together vs within each group
  tag_group_dir?: string;  // Directory containing tag group JSON files
  exclude_person_count_from_shuffle?: boolean;  // Exclude person count tags from shuffle
  tag_dropout_rate?: number;
  tag_dropout_per_epoch?: boolean;
  tag_dropout_keep_first_n?: number;
  tag_dropout_category_rates?: Record<string, number>;  // Per-category dropout rates
  tag_dropout_exclude_person_count?: boolean;
  implied_tag_dropout_opt_out?: boolean;  // Keep captions out of the run-level implied-tag dropout
}

export interface Dataset {
  id: number;
  unique_id?: string;
  name: string;
  path: string;
  description?: string;
  recursive: boolean;
  read_exif: boolean;
  exif_caption_fields?: string[] | null;
  caption_processing?: CaptionProcessingConfig;
  reference_suffixes?: string[];
  target_suffixes?: string[];
  caption_suffixes_for_reference?: string[];
  total_items: number;
  total_captions: number;
  total_tags: number;
  has_tags_captions?: boolean;
  tag_statistics?: Record<string, { count: number }>;
  created_at: string;
  updated_at: string;
  last_scanned_at?: string;
  revision?: number;
}

export interface DatasetListResponse {
  datasets: Dataset[];
  total: number;
}

export interface DatasetCreateRequest {
  name: string;
  path: string;
  description?: string;
  recursive?: boolean;
  read_exif?: boolean;
}

export const listDatasets = async (): Promise<DatasetListResponse> => {
  const response = await api.get("/datasets");
  return response.data;
};

export const createDataset = async (data: DatasetCreateRequest): Promise<Dataset> => {
  const response = await api.post("/datasets", data);
  return response.data;
};

export const getDataset = async (
  id: number,
  includeTagStatistics: boolean = true,
  signal?: AbortSignal
): Promise<Dataset> => {
  const response = await api.get(`/datasets/${id}`, {
    params: { include_tag_statistics: includeTagStatistics },
    signal,
  });
  return response.data;
};

export const getDatasetTagStatistics = async (
  id: number,
  signal?: AbortSignal
): Promise<Record<string, { category: string; count: number }>> => {
  const response = await api.get(`/datasets/${id}/tag-statistics`, { signal });
  return response.data.tag_statistics;
};

export interface DatasetHealth {
  dataset_id: number;
  healthy: boolean;
  last_scanned_at: string | null;
  counts: Record<string, number>;
  samples: Record<string, string[]>;
}

export const getDatasetHealth = async (
  id: number,
  signal?: AbortSignal
): Promise<DatasetHealth> => {
  const response = await api.get(`/datasets/${id}/health`, { signal });
  return response.data as DatasetHealth;
};

export const openDatasetFolder = async (id: number): Promise<void> => {
  await api.post(`/datasets/${id}/open-folder`);
};

export const launchDatasetEditor = async (id: number): Promise<void> => {
  await api.post(`/datasets/${id}/launch-editor`);
};

export const deleteDataset = async (id: number): Promise<void> => {
  await api.delete(`/datasets/${id}`);
};

export const updateCaptionProcessing = async (
  id: number,
  captionProcessing: CaptionProcessingConfig
): Promise<Dataset> => {
  const response = await api.patch(`/datasets/${id}/caption-processing`, {
    caption_processing: captionProcessing,
  });
  return response.data;
};

export const updateDatasetSuffixConfig = async (
  id: number,
  config: {
    reference_suffixes?: string[];
    target_suffixes?: string[];
    caption_suffixes_for_reference?: string[];
  }
): Promise<Dataset> => {
  const response = await api.patch(`/datasets/${id}/suffix-config`, config);
  return response.data;
};

export const updateDatasetExifConfig = async (
  id: number,
  config: {
    read_exif?: boolean;
    exif_caption_fields?: string[];
  }
): Promise<Dataset> => {
  const response = await api.patch(`/datasets/${id}/exif-config`, config);
  return response.data;
};

// ============================================================
// Latent cache API — the cache belongs to a (dataset, VAE) pair, not to a run.
// Rebuild is delete: the next run with latent_encoding_mode=pre_encoded_cache
// re-encodes what is missing. See openapi.yaml /datasets/{id}/latent-cache.
// ============================================================

export interface LatentCacheNamespace {
  path: string;
  // Null on the two pre-`vae-` layouts: those directories also hold the text
  // embeddings, so the endpoint lists them and refuses to delete them.
  namespace: string | null;
  vae_namespace: string | null;
  layout?: "vae" | "arch" | "dataset";
  deletable?: boolean;
  entries: number;
  bytes: number;
  vae_latent_hash?: string | null;
  vae_family?: string | null;
  model_path?: string | null;
  created_at?: string | null;
}

export interface LatentCacheStatus {
  dataset_id: number;
  dataset_unique_id: string;
  base_cache_dir: string;
  item_count: number;
  namespaces: LatentCacheNamespace[];
  total_entries: number;
  total_bytes: number;
}

export interface LatentCacheDeleteResponse {
  dataset_id: number;
  dry_run: boolean;
  deleted: boolean;
  targets: LatentCacheNamespace[];
  total_entries: number;
  total_bytes: number;
  active_runs: string[];
}

export const getDatasetLatentCache = async (id: number): Promise<LatentCacheStatus> => {
  const response = await api.get(`/datasets/${id}/latent-cache`);
  return response.data;
};

export const deleteDatasetLatentCache = async (
  id: number,
  options?: { namespace?: string; vae_namespace?: string; dry_run?: boolean }
): Promise<LatentCacheDeleteResponse> => {
  const response = await api.delete(`/datasets/${id}/latent-cache`, {
    params: {
      ...(options?.namespace ? { namespace: options.namespace } : {}),
      ...(options?.vae_namespace ? { vae_namespace: options.vae_namespace } : {}),
      ...(options?.dry_run ? { dry_run: true } : {}),
    },
  });
  return response.data;
};


export interface SaveToTxtResponse {
  success: boolean;
  message: string;
}

export interface BulkSaveToTxtResponse {
  status: string;
  saved_count: number;
  failed_count: number;
  failed_items: Array<{ item_id: number; path: string; error: string }>;
}

export const saveItemCaptionToTxt = async (itemId: number): Promise<SaveToTxtResponse> => {
  const response = await api.post(`/datasets/items/${itemId}/save-to-txt`);
  return response.data;
};

export const saveAllCaptionsToTxt = async (datasetId: number): Promise<BulkSaveToTxtResponse> => {
  const response = await api.post(`/datasets/${datasetId}/save-all-to-txt`);
  return response.data;
};

export const restoreItemCaptionFromTxt = async (itemId: number): Promise<SaveToTxtResponse> => {
  const response = await api.post(`/datasets/items/${itemId}/restore-from-txt`);
  return response.data;
};

export const categorizeDatasetTags = async (
  tags: string[]
): Promise<Record<string, string>> => {
  const response = await api.post("/tags/categorize", { tags });
  return response.data.categories;
};


export interface CaptionProcessingPreset {
  id: number;
  name: string;
  description?: string;
  config: CaptionProcessingConfig;
  created_at?: string;
  updated_at?: string;
}

export const listCaptionProcessingPresets = async (): Promise<CaptionProcessingPreset[]> => {
  const response = await api.get("/caption-processing-presets");
  return response.data;
};

export const createCaptionProcessingPreset = async (
  name: string,
  description: string | null,
  config: CaptionProcessingConfig
): Promise<CaptionProcessingPreset> => {
  const response = await api.post("/caption-processing-presets", {
    name,
    description,
    config,
  });
  return response.data;
};

export const getCaptionProcessingPreset = async (id: number): Promise<CaptionProcessingPreset> => {
  const response = await api.get(`/caption-processing-presets/${id}`);
  return response.data;
};

export const updateCaptionProcessingPreset = async (
  id: number,
  updates: {
    name?: string;
    description?: string;
    config?: CaptionProcessingConfig;
  }
): Promise<CaptionProcessingPreset> => {
  const response = await api.patch(`/caption-processing-presets/${id}`, updates);
  return response.data;
};

export const deleteCaptionProcessingPreset = async (id: number): Promise<void> => {
  await api.delete(`/caption-processing-presets/${id}`);
};

export interface StructureDetectionResult {
  structure_type: "normal" | "paired";
  reference_suffixes: string[];
  target_suffixes: string[];
  caption_suffixes_for_reference: string[];
  confidence: number;
  unknown_suffixes?: string[];
  stats: {
    total_files_sampled: number;
    suffix_counts: Record<string, number>;
    paired_groups: number;
    unpaired_files: number;
  };
}

export interface ScanFieldStat {
  added: number;
  updated: number;
  images_with?: number;
}

export interface ScanFieldSummary {
  total_images: number;
  tags: ScanFieldStat;
  caption: ScanFieldStat;
  other: ScanFieldStat;
}

export interface DatasetScanResponse {
  items_found: number;
  captions_found: number;
  captions_updated?: number;
  items_purged?: number;
  field_summary?: ScanFieldSummary;
  dataset: Dataset;
  structure_detection?: StructureDetectionResult;
}

export const scanDataset = async (
  id: number,
  incremental = false
): Promise<DatasetScanResponse> => {
  const response = await api.post(`/datasets/${id}/scan`, undefined, {
    params: { incremental },
  });
  return response.data;
};

export interface TagDictionaryEntry {
  id: number;
  tag: string;
  category: string;
  count: number;
  display_name?: string;
  aliases?: string[];
  description?: string;
  source: string;
  is_official: boolean;
  is_deprecated: boolean;
  replacement_tag?: string;
  created_at: string;
  updated_at: string;
}

export interface TagDictionarySearchResponse {
  tags: TagDictionaryEntry[];
  total: number;
  page: number;
  page_size: number;
}

export interface TagDictionaryStatsResponse {
  total_tags: number;
}

export const searchTagDictionary = async (
  search?: string,
  category?: string,
  page?: number,
  page_size?: number,
  signal?: AbortSignal
): Promise<TagDictionarySearchResponse> => {
  const response = await api.get("/tag-dictionary", {
    params: { search, category, page, page_size },
    signal,
  });
  return response.data;
};

export const getTagDictionaryStats = async (): Promise<TagDictionaryStatsResponse> => {
  const response = await api.get("/tag-dictionary/stats");
  return response.data;
};

export interface DatasetItem {
  id: number;
  dataset_id: number;
  item_type: string;
  base_name: string;
  image_path: string;
  width: number;
  height: number;
  file_size: number;
  image_hash: string;
  created_at: string;
  updated_at: string;
  // For item_type="video"/"audio": public URL of the first-frame poster /
  // waveform thumbnail generated at scan time (served via the /thumbnails
  // static mount).
  thumbnail_url?: string | null;
  // For item_type="video": per-clip metadata (fps, num_frames, duration,
  // width, height, codec) captured at scan time via ffprobe.
  video_meta?: {
    video_path?: string;
    fps?: number;
    num_frames?: number;
    duration?: number;
    width?: number;
    height?: number;
    codec?: string | null;
  } | null;
  // For item_type="audio": per-clip metadata captured at scan time via
  // soundfile/ffprobe (mirrors video_meta above).
  audio_meta?: {
    audio_path?: string;
    sample_rate?: number;
    duration?: number;
    channels?: number;
  } | null;
  captions?: DatasetCaptionData[];
  related_images?: {
    reference?: string[];  // Reference image paths for training
    [key: string]: string[] | undefined;  // Extensible for future use
  };
}

export interface DatasetCaptionData {
  id: number;
  item_id: number;
  caption_type: string;
  content: string;
  field_category?: 'training' | 'metadata'; // Field category: training or metadata
  is_tags_format?: boolean; // True if tags format (Danbooru), false if natural language
  tag_match_rate?: number; // Tag match rate (0.0-1.0) for tags format detection
  source_field?: string | null; // JSON field path (e.g., "metrics.likes", "author")
  source: string;
  created_at: string;
  updated_at: string;
  tag_data?: Array<{ tag: string; category: string }>; // Pre-categorized tags
}

export interface DatasetItemListResponse {
  items: DatasetItem[];
  total: number;
  page: number;
  page_size: number;
}

export type DatasetGridItem = Pick<
  DatasetItem,
  "id" | "dataset_id" | "item_type" | "base_name" | "width" | "height" | "file_size" | "thumbnail_url"
>;

export interface DatasetGridItemListResponse {
  items: DatasetGridItem[];
  total: number;
  page: number;
  page_size: number;
}

export interface DatasetGridCursorResponse {
  items: DatasetGridItem[];
  total: number | null;
  next_cursor: number | null;
  has_more: boolean;
  page_size: number;
}

export const listDatasetItems = async (
  datasetId: number,
  page: number = 1,
  pageSize: number = 50,
  search?: string,
  tags?: string // Comma-separated tags
): Promise<DatasetItemListResponse> => {
  const params: any = { page, page_size: pageSize };
  if (search) params.search = search;
  if (tags) params.tags = tags;
  const response = await api.get(`/datasets/${datasetId}/items`, { params });
  return response.data;
};

export const listDatasetGridItems = async (
  datasetId: number,
  page: number = 1,
  pageSize: number = 50,
  search?: string,
  tags?: string,
  signal?: AbortSignal
): Promise<DatasetGridItemListResponse> => {
  const params: Record<string, string | number> = { page, page_size: pageSize };
  if (search) params.search = search;
  if (tags) params.tags = tags;
  const response = await api.get(`/datasets/${datasetId}/items/grid`, { params, signal });
  return response.data;
};

export const listDatasetGridItemsCursor = async (
  datasetId: number,
  pageSize: number = 50,
  afterId?: number,
  search?: string,
  tags?: string,
  includeTotal = false,
  signal?: AbortSignal
): Promise<DatasetGridCursorResponse> => {
  const params: Record<string, string | number | boolean> = {
    page_size: pageSize,
    include_total: includeTotal,
  };
  if (afterId !== undefined) params.after_id = afterId;
  if (search) params.search = search;
  if (tags) params.tags = tags;
  const response = await api.get(`/datasets/${datasetId}/items/grid/cursor`, {
    params,
    signal,
  });
  return response.data;
};

export const getDatasetItem = async (
  datasetId: number,
  itemId: number,
  signal?: AbortSignal
): Promise<DatasetItem> => {
  const response = await api.get(`/datasets/${datasetId}/items/${itemId}`, { signal });
  return response.data;
};

export const datasetItemPreviewUrl = (
  datasetId: number,
  itemId: number,
  size: 128 | 256 | 512 = 256
): string => `/api/datasets/${datasetId}/items/${itemId}/preview?size=${size}`;

export const datasetItemMediaUrl = (datasetId: number, itemId: number): string =>
  `/api/datasets/${datasetId}/items/${itemId}/media`;

export const datasetReferenceMediaUrl = (
  datasetId: number,
  itemId: number,
  referenceIndex: number
): string => `/api/datasets/${datasetId}/items/${itemId}/references/${referenceIndex}`;

export const getAllDatasetItemIds = async (
  datasetId: number,
  search?: string,
  tags?: string
): Promise<{ item_ids: number[]; total: number }> => {
  const params: any = {};
  if (search) params.search = search;
  if (tags) params.tags = tags;
  const response = await api.get(`/datasets/${datasetId}/items/ids`, { params });
  return response.data;
};

export const getDatasetTags = async (datasetId: number): Promise<string[]> => {
  const response = await api.get(`/datasets/${datasetId}/tags`);
  return response.data.tags;
};

export interface CaptionSubtype {
  subtype: string;
  count: number;
}

export interface CaptionTypeInfo {
  caption_type: string;
  total_count: number;
  field_category: 'training' | 'metadata';
  is_tags_format: boolean;
  avg_match_rate: number;
  source_field?: string | null;
  subtypes: CaptionSubtype[];
}

export interface CaptionTypesResponse {
  caption_types: CaptionTypeInfo[];
}

export const getDatasetCaptionTypes = async (datasetId: number): Promise<CaptionTypesResponse> => {
  const response = await api.get(`/datasets/${datasetId}/caption-types`);
  return response.data;
};

export interface RandomCaptionResponse {
  caption: string;
  caption_type: string;
  caption_subtype?: string;
  item_id: number;
  reference_images?: string[];
}

export const getRandomCaption = async (
  datasetId: number,
  captionTypes?: string[]
): Promise<RandomCaptionResponse> => {
  const params: any = {};
  if (captionTypes && captionTypes.length > 0) {
    params.caption_types = captionTypes.join(",");
  }
  const response = await api.get(`/datasets/${datasetId}/random-caption`, { params });
  return response.data;
};


/** One structured notice from a training run (a setting overridden or ignored).
 *  Same shape as the `training_log` WebSocket message minus the envelope —
 *  see backend/api/WS_PROTOCOL.md. */
export interface TrainingLogEvent {
  level: "info" | "warning" | "error";
  code?: string | null;
  message: string;
  resources?: TrainingLogResource[];
}

export interface TrainingLogResource {
  kind: "image" | "caption" | "file" | string;
  label: string;
  path: string;
}

export interface TrainingRun {
  id: number;
  dataset_id: number;
  run_id: string;  // UUID
  run_name: string;
  training_method: "lora" | "relora" | "full_finetune" | "controlnet" | "vae_decoder";
  base_model_path: string;
  config_yaml?: string;
  status: "pending" | "running" | "paused" | "stopped" | "completed" | "failed" | "starting";
  progress: number;
  current_step: number;
  total_steps: number;
  phase?: string | null;  // Includes "concept_plan" for batch planning before training updates.
  phase_progress?: number | null;  // 0-100
  phase_detail?: string | null;  // Detailed status message
  loss?: number;
  learning_rate?: number;
  output_dir: string;
  checkpoint_paths: string[];
  log_file?: string;
  error_message?: string | null;
  created_at: string;
  started_at?: string;
  last_resumed_at?: string;  // Last resume time (for accurate ETA calculation)
  resumed_from_step?: number;  // Step at resume (for accurate ETA calculation)
  completed_at?: string;
  updated_at: string;
  /** Detail payload only; absent on the summary rows returned by the run list. */
  warnings?: TrainingLogEvent[];
  /**
   * PUT /training/runs/{id} only: train-section keys carried over because the
   * request model has no field for them (config-channel switches set by
   * hand-editing the YAML).
   */
  preserved_config_keys?: string[];
}

export type SenseNovaTrainingTask = "t2i" | "ti2i" | "i2t_caption" | "i2t_tags" | "i2t_caption_tags";
export type SenseNovaTrainScope = "understanding_vision" | "understanding_decoder" | "understanding_norms" | "shared" | "generation_decoder" | "generation_norms" | "generation_flow";

export interface SenseNovaTaskView {
  task: SenseNovaTrainingTask;
  target_caption_types: string[];
  hint_caption_types: string[];
  weight: number;
  loss_weight: number;
  hint_dropout: number;
  prompt_template_version: 1;
}

export interface DatasetConfigItem {
  dataset_id: number;
  caption_types: string[];  // Empty = use all caption types
  filters: Record<string, any>;  // Filter configuration
  ve_reconstruction_mode?: boolean;  // Use training image as its own VE reference (no text conditioning)
  task_views?: SenseNovaTaskView[];
}

export interface SamplePrompt {
  positive: string;
  negative: string;
  condition_image_path?: string;
  reference_image_path?: string;
  reference_image_paths?: string[] | null;
}

export type MingConditionerGroup = "language" | "vision" | "connector" | "queries" | "projections";

export interface TrainingRunCreateRequest {
  dataset_id?: number;  // Deprecated - use dataset_configs instead
  dataset_configs?: DatasetConfigItem[];  // Multiple datasets with filters
  run_name?: string;  // Optional - will use UUID if not provided
  training_method: "lora" | "relora" | "full_finetune" | "controlnet" | "vae_decoder";
  sensenova_mot_phase_eviction?: boolean;
  // SenseNova full fine-tune only: splits the backward at the prefix KV cache
  // so a TRAINED understanding half can still be evicted. Refused before the
  // model loads unless train_text_encoder and sensenova_mot_phase_eviction are
  // both set; and those two TOGETHER are refused without it.
  sensenova_four_phase_eviction?: boolean;
  // On top of the split, at multi_noise_timesteps > 1: one boundary cut per
  // window instead of per iteration. Changes what the understanding half trains
  // on (one update per window, not N) -- see openapi.yaml.
  sensenova_four_phase_shared_prefix?: boolean;
  sensenova_four_phase_grad_reduction?: "sum" | "mean";
  // SenseNova full fine-tune only: on-disk format of the saved model.
  // "mixed" (default) | "bf16" | "int8". See openapi.yaml for the measured
  // sizes and the int8 requantization loss census.
  sensenova_full_finetune_save_format?: string;  // "mixed" (default) | "bf16" | "int8"
  // SenseNova only, applies to the in-training sample only (not train_step):
  // streams each layer's prefix KV cache from pinned host memory through a
  // 2-slot GPU ring instead of holding the full KV cache resident during the
  // sample's denoise loop. Independent of the phase-eviction flags above.
  sensenova_sample_kv_cache_streaming?: boolean;
  // SenseNova MoT phase eviction only: stage the evicted half to pageable host
  // memory instead of pinned, trading the sticky pinned high-water for host
  // RAM the OS can reclaim, at an unmeasured transfer-time cost. Refused
  // without sensenova_mot_phase_eviction.
  sensenova_mot_pageable_staging?: boolean;
  // SenseNova MoT phase eviction only: run a swap's outgoing and incoming legs
  // concurrently on two CUDA streams instead of back to back. Requires
  // sensenova_mot_phase_eviction; refused together with pageable staging.
  sensenova_mot_overlap_transfer?: boolean;
  // SenseNova full fine-tune only: also train transformer.fm_modules (16
  // tensors / 63,117,504 params -- the generation ViT embeddings, the timestep
  // and noise-scale embedders, fm_head), in the generation group at unet_lr.
  // Needs train_unet; warned and ignored on an understanding-only branch.
  // Resume keeps the compatible leading state when this changes.
  sensenova_train_fm_modules?: boolean;
  // Separate trailing group so a legacy resume re-warms only these fresh params.
  sensenova_train_generation_norms?: boolean;
  sensenova_train_scopes?: SenseNovaTrainScope[];
  base_model_path: string;
  gpu_index?: number | null;  // Physical GPU index to run this training run on; null = backend default device
  // Decoder-only VAE fine-tune options (training_method "vae_decoder" only).
  // Nested so the backend can tell "the caller asked for this" from "a diffusion
  // default happens to have this value": generate_vae_config takes a flat field
  // into account ONLY when the caller explicitly sent it, and a nested
  // vae_config entry always wins. Ignored for every other training_method.
  vae_config?: VaeTrainingConfig | null;
  total_steps?: number;  // Mutually exclusive with epochs
  epochs?: number;  // Mutually exclusive with total_steps
  batch_size?: number;
  gradient_accumulation_steps?: number;
  max_grad_norm?: number;
  fused_grad_clip_factor?: number;
  per_parameter_grad_probe?: boolean;
  fused_grad_clip_warmup_steps?: number;
  grad_spike_log_factor?: number;
  learning_rate?: number;
  // One of LR_SCHEDULER_NAMES; the backend rejects anything else.
  lr_scheduler?: string;
  lr_warmup_steps?: number;
  lr_decay_start_ratio?: number;  // plateau_cosine_floor only: fraction of total steps where decay begins (default 0.85)
  lr_floor_ratio?: number;  // Floor every decaying schedule holds, as a fraction of base LR (default 0.25)
  lr_decay_start_step?: number;  // wsd only: step the plateau ends at (0 = only a start_decay command starts it)
  lr_decay_steps?: number;  // Decay length in training steps (0 = to the end); also a start_decay command's length
  lr_decay_shape?: string;  // "cosine" | "linear" | "rex"
  lr_cycle_steps?: number;  // cosine_with_restarts only: cycle length (0 = one cycle over the whole run)
  lr_cycle_peak_decay?: number;  // cosine_with_restarts only: cycle i peaks at this^i
  // Per-component schedule NAMES ({ "unet": "wsd", ... }); null/absent = every group runs lr_scheduler
  lr_group_schedules?: Record<string, string> | null;
  lr_layer_decay?: number;  // Layer-wise LR decay: depth d of n trains at lr * this^(n-1-d). 1.0 = off
  rewarmup_on_optimizer_reset?: boolean;  // Re-apply lr_warmup_steps when a resume gets a fresh optimizer state (default true)
  use_ema?: boolean;  // Weight EMA (opt-in, default off); saves a separate, loadable "_ema" checkpoint alongside the normal one
  ema_decay?: number;  // EMA decay factor (default 0.9999)
  ema_update_every?: number;  // Apply the EMA update every N optimizer steps (default 1 = every step)
  ema_device?: string;  // Where the EMA shadow lives: "cpu" (default) or "cuda"
  optimizer?: string;
  lora_rank?: number;
  lora_alpha?: number;
  network_type?: string;
  // Which adapter algebra the run trains. Enabled per architecture AND per
  // axis -- `adapter_families[arch].trainable` in GET /schema/arch-capabilities,
  // which is NOT the same list as `supported` (what that architecture can
  // load). A run whose row is closed is refused before the model loads.
  adapter_algorithm?: "lora" | "loha" | "lokr";
  // DoRA/DoHa/DoKr. Accepted as a field and refused as a value (Phase 3).
  weight_decompose?: boolean;
  // Algebra-specific options; LoKr takes `factor` and `decompose_both`.
  adapter_config?: Record<string, unknown> | null;
  save_every?: number;
  save_every_unit?: string;
  max_step_saves_to_keep?: number | null;
  // Optimizer .pt sidecars to keep (0 = keep all). Pruned independently of the
  // weights; only the newest is ever resumed from.
  max_optimizer_saves_to_keep?: number;
  hf_upload_enabled?: boolean;
  hf_upload_account?: string;
  hf_upload_repo_name?: string;
  hf_upload_keep_last?: number;
  hf_upload_private?: boolean;
  hf_upload_gated?: "off" | "auto" | "manual";
  hf_upload_max_retries?: number;
  hf_upload_retry_cooldown_seconds?: number;
  hf_upload_squash_history?: boolean;
  sample_every?: number;
  sample_prompts?: SamplePrompt[];
  resume_from_checkpoint?: string | null;
  resume_dataset_change_policy?: "existing" | "strict" | "rebase_remaining";
  sample_width?: number;
  sample_height?: number;
  ming_image_01_sample_layers?: number;
  sample_steps?: number;
  sample_image_format?: "webp" | "png";
  sample_cfg_scale?: number;
  sample_sampler?: string;
  sample_schedule_type?: string;
  sample_cfg_schedule_type?: string;
  sample_cfg_schedule_min?: number;
  sample_cfg_schedule_max?: number | null;
  sample_cfg_schedule_power?: number;
  sample_cfg_rescale_snr_alpha?: number;
  sample_cfg_initial_update_enabled?: boolean;
  sample_cfg_initial_update_max_rms?: number;
  sample_cfg_initial_update_sigma_min?: number;
  sample_cfg_guidance_interval_enabled?: boolean;
  sample_cfg_guidance_interval_sigma_max?: number;
  sample_dynamic_threshold_percentile?: number;
  sample_dynamic_threshold_mimic_scale?: number;
  sample_nag_enable?: boolean;
  sample_nag_scale?: number;
  sample_nag_tau?: number;
  sample_nag_alpha?: number;
  sample_nag_sigma_end?: number;
  sample_nag_negative_prompt?: string;
  sample_seed?: number;
  anima_sample_timestep_shift?: number;
  sensenova_sample_timestep_shift?: number;
  sensenova_sample_img_cfg_scale?: number;
  sensenova_sample_cfg_norm?: "none" | "global";
  debug_latents?: boolean;
  debug_latents_every?: number;
  debug_latents_keep_recent_steps?: number;
  qwen_debug_latent_view?: "latent" | "pixel";
  convergence_diagnostics_enable?: boolean;
  convergence_diagnostics_interval?: number;
  crop_decode_loss_enable?: boolean;
  crop_decode_loss_weight?: number;
  crop_decode_loss_margin_cells?: number;
  crop_decode_loss_out_cells?: number;
  crop_decode_loss_metric?: "lpips" | "l1" | "mse" | "ycbcr_dc";
  crop_decode_loss_snr_range?: string;
  enable_bucketing?: boolean;
  base_resolutions?: number[];
  bucket_strategy?: string;
  multi_resolution_mode?: string;
  res_curriculum_enable?: boolean;
  res_curriculum_warmup_steps?: number;
  res_curriculum_warmup_scale?: number;
  // Epoch-dynamic crop augmentation (SDXL only)
  crop_augment_enable?: boolean;
  crop_full_image_prob?: number;
  crop_max_bucket_prob?: number;
  crop_min_area_ratio?: number;
  crop_min_short_side_px?: number;
  crop_aspect_mode?: string;
  crop_position_mode?: string;
  crop_smaller_bucket_mode?: string;
  crop_smaller_scale_range?: number[];
  full_crop_position_mode?: string;
  crop_microcond_mode?: string;
  crop_plan_seed?: number;
  train_unet?: boolean;
  train_text_encoder?: boolean;
  unet_lr?: number | null;
  moss_image_max_sequence_length?: number;
  moss_adapter_initialization_path?: string;
  moss_optimizer_warmstart_path?: string;
  ming_conditioner_groups?: MingConditionerGroup[] | null;
  ming_conditioner_lrs?: Partial<Record<MingConditionerGroup, number>> | null;
  train_adapter?: boolean | null;
  adapter_lr?: number | null;
  full_finetune_dequantize_int8_base?: boolean;
  training_export_format?: "none" | "int8_convrot";
  text_encoder_lr?: number | null;
  text_encoder_1_lr?: number | null;
  text_encoder_2_lr?: number | null;
  weight_dtype?: string;
  training_dtype?: string;
  output_dtype?: string;
  vae_dtype?: string;
  mixed_precision?: boolean;
  gradient_checkpointing?: boolean;
  cpu_offload_checkpointing?: boolean;
  async_cpu_offload_checkpointing?: boolean;
  fp8_base_dtype?: string | null;
  torch_compile?: "off" | "default" | "reduce-overhead" | "max-autotune" | "max-autotune-no-cudagraphs";
  torch_compile_dynamic?: boolean | null;
  attention_backend?: string;
  attention_impl?: string | null;  // Iris is conduit-only; null resolves per architecture.
  tq_backward_mode?: "auto" | "triton" | "fa2" | "fa2_deterministic";
  use_flash_attention?: boolean;
  min_snr_gamma?: number;
  text_encoding_mode?: string;
  text_encoding_swap_interval?: number;
  text_encoding_prefetch_depth?: number;
  latent_encoding_mode?: string;
  latent_encoding_swap_interval?: number;
  // Aligned CFG unconditional training (arch-agnostic). TRI-STATE: omit the key
  // for "not supplied" (the backend resolves the per-architecture default), 0
  // for "explicitly disabled". Sending `null` is the same as omitting it.
  // An explicit value -- 0 included -- is a 400 on an architecture whose
  // archCapabilities.cfg_null_stage entry is null, so gate the control on
  // trainingFeatureUnsupportedReason(caps, arch, "cfg_uncond_drop").
  cfg_uncond_drop_rate?: number | null;
  // Redraw the null label independently per MNT transform instead of sharing
  // one draw across the whole multi_noise_timesteps window. Default true.
  cfg_uncond_drop_per_mnt?: boolean;
  // MiniT2I
  // DEPRECATED spelling of cfg_uncond_drop_rate; sending both is a 400.
  minit2i_label_drop_rate?: number | null;
  minit2i_lr_factor?: number;
  minit2i_flan_t5_path?: string;
  minit2i_lora_scope?: string;
  minit2i_te_lora_scope?: string;
  minit2i_scratch_init_from?: string;  // from-scratch: inherit weights from this model
  minit2i_inherit_final_layer?: boolean;  // from-scratch: also inherit the output head (final_layer.linear)
  // Krea 2 (single-stream flow-matching MMDiT)
  krea2_lora_scope?: string;  // "attn,mlp,text_fusion,proj" tokens; TE always frozen
  krea2_lr_factor?: number;
  krea2_discrete_flow_shift?: number;
  // YuE2 Phase-A token-native ABC score-planner LoRA.
  yue2_training_objective?: "abc_ar";
  yue2_lora_scope?: "attention" | "attention,mlp";
  yue2_abc_mode?: "full" | "melody";
  yue2_allow_truncated_targets?: boolean;
  // ACE Music V1 Flash plan-stage language-model LoRA / full finetune.
  ace_music_training_objective?: "plan";
  ace_music_lora_scope?: "attention" | "attention,mlp";
  ace_music_plan_caption_type?: string;
  // full_finetune only: also train the tied token embedding / output head.
  ace_music_train_embeddings?: boolean;
  // VAE swap: train into another VAE's latent space. "registry:<key>" |
  // "file:<path>" | "model:<path>"; "" keeps the base model's own VAE.
  // Candidates come from GET /training/vae-sources; full_finetune only.
  vae_swap_source?: string;
  vae_swap_token_policy?: "preserve_nd" | "target_native";
  vae_swap_channel_policy?: "auto" | "target" | "legacy";
  vae_swap_new_channel_init?: "auto" | "zero" | "paired_spatial" | "paired_temporal";
  vae_swap_calibration_samples?: number;
  vae_swap_calibration_resolution?: 128 | 256 | 512 | 768 | 1024 | 1536;
  // Anima full-passthrough swaps only: LR multipliers for new latent IO / codec bridges.
  vae_swap_io_lr_factor?: number;
  vae_swap_bridge_lr_factor?: number;
  // SenseNova only: the generation patch in LATENT cells. 0 (the default)
  // inherits the base checkpoint's own patch; a positive multiple of 4
  // rebuilds the latent I/O layers, which only a full fine-tune can train.
  // A token covers patch * vae_scale_factor pixels, so a coarser patch is the
  // only thing that reduces the token count.
  sensenova_gen_patch?: number;
  latent_refiner?: "off" | "inherit" | "attach" | "detach";
  latent_refiner_profile?: "" | "image_p2_l4" | "image_p2_k128_l4" | "image_p2_k256_l4";
  latent_refiner_width?: number;
  latent_refiner_resize_policy?: "preserve" | "truncate";
  latent_refiner_training_mode?: "joint" | "refiner_only" | "base_only";
  latent_refiner_lr_factor?: number;
  sensenova_latent_refiner?: "inherit" | "attach" | "detach";
  sensenova_refiner_width?: number;
  sensenova_refiner_depth?: number;
  sensenova_refiner_training_mode?: "joint" | "refiner_only" | "base_only";
  sensenova_refiner_lr_factor?: number;
  sensenova_refiner_detach_mode?: "anneal" | "hard";
  sensenova_refiner_detach_steps?: number;
  sensenova_noise_scale_gain?: number;
  sensenova_noise_scale_auto?: boolean;
  // DEPRECATED spelling of vae_swap_source, SDXL + registry keys only. Kept so
  // an older run still loads; new runs send vae_swap_source.
  sdxl_vae_type?: string;
  // SDXL Text Encoder swap (CLIP -> alt encoder + trainable bridge adapters). "none"=CLIP.
  sdxl_te_type?: string;
  sdxl_te_hidden_layer?: number;   // which TE hidden layer to tap (-2 = penultimate)
  sdxl_te_max_len?: number;        // fixed token length
  sdxl_te_train_encoder?: boolean; // false = adapters only; true = TE body + adapters
  // REPA (Representation Alignment) — architectures advertising a REPA tap
  repa_enable?: boolean;
  repa_encoder_source?: string;        // "tagger" | "siglip2"
  repa_tagger_model_dir?: string;      // exact ONNX/safetensors path, or legacy dir
  repa_siglip2_repo?: string;          // off-the-shelf SigLIP2 repo
  repa_align_depth?: number;           // -1 = auto (depth//3)
  repa_weight?: number;                // alignment loss weight (lambda)
  repa_proj_lr_factor?: number;        // projector LR multiplier (x unet_lr)
  repa_encoder_resolution?: number;    // 0 = follow encoder native image_size
  repa_target_source?: string;          // "pixel" | "latent_stem"
  repa_latent_stem_path?: string;       // identity-checked distilled artifact
  repa_profile_steps?: number;         // first N REPA calls to profile; 0 = off
  // Ideogram4-specific
  ideogram4_lora_scope?: string;
  ideogram4_train_uncond?: boolean;
  ideogram4_uncond_loss_weight?: number;
  ideogram4_lr_factor?: number;
  // Online Danbooru augmentation (image-generation training)
  blockskip_enable?: boolean;
  blockskip_front?: number;
  blockskip_back?: number;
  danbooru_aug_enable?: boolean;
  danbooru_aug_queries?: string;
  danbooru_aug_weight_static?: number;
  danbooru_aug_deficiency_enable?: boolean;
  danbooru_aug_deficiency_min_count?: number;
  danbooru_aug_deficiency_top_k?: number;
  danbooru_aug_deficiency_manual?: string;
  danbooru_aug_weight_deficiency?: number;
  danbooru_aug_injection_interval?: number;
  danbooru_aug_injection_ratio?: number;
  danbooru_aug_min_score?: number;
  danbooru_aug_max_posts_per_query?: number;
  danbooru_aug_api_interval?: number;
  danbooru_aug_dl_speed_kbps?: number;
  danbooru_cache_dir?: string;
  danbooru_speed_check_enable?: boolean;
  danbooru_speed_degraded_kbps?: number;
  danbooru_speed_min_slow_streak?: number;
  danbooru_speed_min_slow_seconds?: number;
  danbooru_speed_cooldown_seconds?: number;
  danbooru_aug_buffer_size?: number | null;
  danbooru_aug_include_rating_tag?: boolean;
  danbooru_aug_max_caption_tags?: number;
  danbooru_quality_tag_enable?: boolean;
  danbooru_quality_tag_thresholds?: string;
  danbooru_quality_tag_attach_negative?: boolean;
  danbooru_aug_shuffle_tags?: boolean;
  danbooru_aug_shuffle_keep_first_n?: number;
  danbooru_aug_tag_dropout_rate?: number;
  danbooru_aug_tag_dropout_keep_first_n?: number;
  danbooru_aug_caption_dropout_rate?: number;
  danbooru_aug_keep_tokens?: number;
  blocks_to_swap?: number;
  use_pinned_memory?: boolean;
  block_swap_h2d_only?: boolean;
  block_swap_ring_size?: number;
  num_optimizer_groups?: number;
  // Full-parameter save: embed the VAE into the single-file checkpoint (default off).
  bundle_vae?: boolean;
  activation_dispatch_enable?: boolean;
  activation_dispatch_allow_batch_reduction?: boolean;
  activation_dispatch_margin_gb?: number;
  activation_dispatch_seed_coef?: number;
  activation_dispatch_residual_frac?: number;
  activation_dispatch_threshold_mb?: number;
  activation_offload_transfer_mode?: "sync" | "async";
  activation_offload_pinned_budget_mb?: number;
  dit_gradient_checkpointing_policy?: "prefix" | "token_grid";
  dit_gradient_checkpointing_blocks?: number | null;
  dit_partition_gradient_checkpointing_blocks?: number | null;
  dit_rewiring_mode?: "inherit" | "configure";
  dit_structure_transition?: boolean;
  dit_rewiring_spec?: DiTRewiringSpec | null;
  dit_partition_training_enabled?: boolean;
  dit_partition_mode?: "fixed" | "token_threshold" | "tile_budget";
  dit_partition_fixed_count?: 2 | 4;
  dit_partition_full_frame_max_tokens?: number;
  dit_partition_halo_tokens?: number;
  dit_partition_split_ratio_min?: number;
  dit_partition_split_ratio_max?: number;
  dit_partition_seed?: number;
  dit_partition_profile?: boolean;
  dit_partition_global_adapter_enabled?: boolean;
  anima_partition_position_enabled?: boolean;
  anima_partition_execution?: "local" | "stagewise" | "global_kv";
  anima_global_kv_rank?: number;
  anima_global_kv_max_tokens?: number;
  anima_global_kv_lr_factor?: number;
  anima_global_kv_lr_decay_steps?: number;
  anima_global_kv_hold_steps?: number;
  anima_partition_tile_budgets?: { max_tokens: number; weight: number }[] | null;
  anima_partition_max_regions?: number;
  anima_partition_full_frame_mix_probability?: number;
  anima_partition_full_frame_mix_max_tokens?: number | null;
  anima_stagewise_position_scale?: number;
  dit_partition_global_rank?: number;
  dit_partition_global_tokens?: number;
  qwen_partition_training_enabled?: boolean;
  qwen_partition_mode?: "fixed" | "token_threshold";
  qwen_partition_fixed_count?: 2 | 4;
  qwen_partition_halo_tokens?: number;
  qwen_partition_split_ratio_min?: number;
  qwen_partition_split_ratio_max?: number;
  qwen_partition_seed?: number;
  qwen_partition_gradient_checkpointing_blocks?: number | null;
  qwen_partition_profile?: boolean;
  iris_reference_max_tokens?: number | null;
  qwen_full_kv_query_chunk_tokens?: number;
  qwen_partition_global_adapter_enabled?: boolean;
  qwen_partition_global_rank?: number;
  qwen_partition_global_tokens?: number;
  qwen_convrot_training_forward?: "auto" | "cached_bf16" | "prefetch_bf16" | "transient_bf16" | "dequant";
  qwen_convrot_backward_cache_blocks?: number;
  qwen_convrot_backward_prefetch_depth?: number;
  // Guidance-target loss; offered where training_feature_unsupported has no guidance_loss entry.
  guidance_loss_weight?: number;
  guidance_loss_mix_mode?: "stochastic" | "blend";
  guidance_loss_scale?: number;
  guidance_loss_extrapolation_max_rms?: number;
  guidance_loss_schedule?: "constant" | "sigma";
  guidance_loss_weight_schedule?: "constant" | "high_noise_smoothstep";
  guidance_loss_high_noise_weight?: number;
  guidance_loss_ramp_start?: number;
  guidance_loss_ramp_end?: number;
  qwen_cfg_null_sigma_schedule?: boolean;
  multi_noise_timesteps?: number;
  multi_noise_mode?: "independent" | "shared" | "trajectory" | "antithetic";
  stratified_timesteps?: boolean;  // One timestep per equal-probability stratum across the MNT window (default true)
  grad_timestep_cosine_probe?: boolean;  // Diagnostic: cosine between the noisy-half and clean-half gradients of each MNT window
  grad_timestep_cosine_sketch_dim?: number;  // Bilinear sketch width, 1..64; default from schema
  trajectory_blend_alpha?: number;
  timestep_sampling?: {
    distribution: string;
    min_timestep: number;
    max_timestep: number;
    // Distribution-specific parameters
    mean?: number;   // For logit_normal/normal
    std?: number;    // For logit_normal/normal
    alpha?: number;  // For beta
    beta?: number;   // For beta
    // Carry the distribution from the law a resumed run was training at to this
    // one, over `steps` SUCCESSFUL OPTIMIZER UPDATES. Inert on a fresh run and
    // when the distribution did not change.
    // docs/guides/TIMESTEP_DISTRIBUTION_MORPH_DESIGN.md
    morph?: {
      enabled: boolean;
      steps: number;
      curve: string;          // "cosine" | "linear"
      interpolation: string;  // "quantile" | "mixture"
      from?: TimestepSamplingConfig | null;  // null => resolved server-side
    };
  };
  // FLUX.2/SenseNova explicit arm; SD/SDXL mirrors a selected SigLIP2 VE.
  use_reference_images?: boolean;
  // Vision source: SigLIP2 for SD/SDXL; compatible Qwen3-VL directory for Iris.
  vision_encoder_path?: string | null;
  train_vision_encoder?: boolean;
  vision_encoder_lr?: number | null;
  gradient_routing_ve?: boolean;
  // Parameter change tracking
  param_tracking?: boolean;
  param_tracking_interval?: number;
  // ReLoRA-specific parameters
  relora_merge_every?: number;
  relora_merge_unit?: "steps" | "epochs";
  restart_warmup_steps?: number;
  optimizer_reset_strategy?: "full_reset" | "magnitude_pruning" | "random_pruning";
  optimizer_pruning_ratio?: number;
  // ControlNet-specific parameters
  controlnet_type?: string;
  controlnet_pretrained_path?: string | null;
  controlnet_init_from_unet?: boolean;
  lllite_conditioning_channels?: number;
  lllite_rank?: number;
  condition_preprocessors?: string[] | null;
  condition_cache_mode?: string;
  // Outpaint-native ControlNet conditioning (PART B): self-supervised
  // crop->full instead of preprocessor-derived condition images.
  conditioning_mode?: "preprocessor" | "outpaint";
  outpaint_crop_min_area?: number;
  outpaint_crop_max_area?: number;
  outpaint_edge_anchor_prob?: number;
  outpaint_corner_anchor_prob?: number;
  outpaint_mask_channel?: boolean;
  outpaint_known_loss_weight?: number;
  outpaint_seam_loss_boost?: number;
  outpaint_seam_ring_width?: number;
  outpaint_seam_grad_lambda?: number;
  outpaint_loss_normalize?: boolean;
  outpaint_edge_feather_min_px?: number;
  outpaint_edge_feather_max_px?: number;
  // Pre-flight dataset drift check + optional rescan + orphan latent
  // cache cleanup.  Modes:
  //   "off"   — skip
  //   "path"  — detect added/missing files only
  //   "smart" — path drift + caption sidecar mtime
  //   "force" — always rescan
  // Legacy boolean also accepted (true→"path", false→"off") for backwards
  // compatibility with older clients.
  rescan_before_training?: "off" | "path" | "smart" | "force" | boolean;
  // Optimizer hyperparameters.
  // Paging is part of the optimizer NAME (paged_adamw / paged_adamw8bit /
  // paged_lion8bit), not a boolean; the removed optimizer_is_paged flag was
  // read by no trainer.
  optimizer_cautious?: boolean;
  optimizer_beta1?: number;
  optimizer_beta2?: number;
  optimizer_epsilon?: number;
  multiscale_optimizer_epsilon?: number | null;
  multiscale_coarse_scale?: number | null;
  optimizer_weight_decay?: number;
  optimizer_schedule_free?: boolean;
  optimizer_schedule_free_r?: number;
  optimizer_schedule_free_weight_lr_power?: number;
  optimizer_use_radam?: boolean;
  // Tri-state: true/false are explicit; null/undefined ("not specified")
  // lets the architecture decide (e.g. some full fine-tune routes force it on).
  optimizer_stochastic_rounding?: boolean | null;
  // Ring-buffer optimizers only: 8-bit state as pinned host memory instead of
  // on the GPU. Required by SenseNova full fine-tuning for those two names.
  optimizer_state_host_resident?: boolean;
  // LoRA
  lora_dtype?: "fp32" | "fp16" | "bf16";
  // Component training (image encoder)
  train_image_encoder?: boolean;
  image_encoder_lr?: number | null;
  // Reconstruction loss
  reconstruction_loss_weight?: number;
  // MiniMax-H3 only: weight of the AUDIO half of its joint objective
  // (loss = video_mean + audio_loss_weight * audio_mean, each modality's
  // velocity MSE averaged over tokens/channels/samples before weighting).
  // 0 trains on the video half only. Ignored by every other architecture.
  audio_loss_weight?: number;
  // Regularization
  regularization_type?: "none" | "snr" | "energy" | "both" | null;
  snr_regularization_weight?: number;
  snr_timestep_adaptive?: boolean;
  snr_penalty_mode?: string;
  energy_regularization_weight?: number;
  energy_timestep_adaptive?: boolean;
  energy_penalty_mode?: string;
  energy_normalize_by_pixels?: boolean;
  // Unified Training Framework
  noise_process?: string;
  prediction_target?: string;
  strict_validation?: boolean;
  // Anima-specific
  anima_lora_scope?: string;
  train_llm_adapter?: boolean;
  anima_experiment_reference_path?: string;
  anima_experiment_seed?: number;
  anima_mlp_constraint_enabled?: boolean;
  anima_fuse_pointwise?: boolean;
  anima_fusion_mode?: "native_norm" | "fused_norm";
  anima_mlp_constraint_scope?: "middle" | "all";
  anima_mlp_constraint_radius?: number;
  anima_cfg_penalty_enabled?: boolean;
  anima_cfg_penalty_weight?: number;
  anima_cfg_pair_probability?: number;
  anima_cfg_reference_scale?: number;
  anima_cfg_reference_step?: number;
  anima_cfg_penalty_max_rms?: number;
  anima_cfg_penalty_mode?: "displacement" | "terminal_lowfreq";
  anima_cfg_penalty_sigma_min?: number;
  anima_cfg_penalty_pool?: number;
  anima_cfg_penalty_gap_cap?: number;
  anima_cfg_penalty_gap_cap_terminal?: number;
  anima_cfg_penalty_hinge?: "squared" | "huber";
  anima_cfg_penalty_huber_delta?: number;
  anima_input_jitter_mode?: "off" | "mismatch" | "aligned";
  anima_input_jitter_strength?: number;
  anima_terminal_mean_enabled?: boolean;
  anima_terminal_mean_sigma_min?: number;
  anima_terminal_mean_horizon?: number;
  anima_terminal_mean_grid?: number;
  anima_null_prior_enabled?: boolean;
  anima_null_prior_sigma_min?: number;
  anima_null_prior_reference_rows?: number;
  anima_null_prior_horizon?: number;
  anima_null_prior_grid?: number;
  anima_attn_mlp_lr_factor?: number;
  anima_mod_lr_factor?: number;
  anima_llm_adapter_lr_factor?: number;
  // Lens-specific
  lens_lora_scope?: string;
  lens_img_lr_factor?: number;
  lens_txt_lr_factor?: number;
  // Priority training
  priority_training?: {
    entries: (string | { tags?: string[]; caption_contains?: string })[];
    multiplier: number;
    timing?: "epoch_start";
  } | null;
  concept_batch_order?: ConceptBatchOrderConfig;
  concept_supplement?: ConceptSupplementConfig;
  implied_tag_dropout?: ImpliedTagDropoutConfig;
  tread_enable?: boolean;
  tread_drop_ratio?: number;
  tread_start_block?: number;
  tread_end_block?: number;
  block_skip_rate?: number;
  block_skip_protect_start?: number;
  block_skip_protect_end?: number;
}

export type ConceptCategory = "character" | "artist" | "copyright" | "general" | "meta" | "model" | "rating" | "quality";
/** Categories Danbooru has, and so the concept supplement can fetch. */
export const SUPPLEMENT_CATEGORIES: ConceptCategory[] = ["character", "artist", "copyright", "general", "meta"];

export interface ConceptBatchOrderConfig {
  enabled: boolean;
  category: ConceptCategory;
  min_items_per_concept: number;
  include: string[];
  exclude: string[];
  focus_batches: number;
  local_swap_window: number;
  background_placement: "front" | "spread";
  background_interval: number;
  replay_interval: number;
  caption_aliases: Record<string, string[]>;
  match_natural_language: boolean;
  caption_match_mode: "word" | "script_aware";
  caption_auto_discover: boolean;
  exposure_priority: "off" | "least_total" | "least_mean";
  exposure_priority_share?: number;
  batch_multiplier: number;
  batch_multiplier_mode: "fixed" | "uniform_int";
  batch_multiplier_min: number;
  batch_multiplier_max: number;
  tail_packing_mode: "off" | "bounded_window";
  tail_packing_window_batches: number;
  tail_packing_max_focus_boundaries: number | null;
  tail_packing_resume_policy: "epoch_boundary" | "remaining";
  exposure_resolution_mode?: "off" | "vary";
  exposure_resolution_scale_min?: number;
  exposure_resolution_scale_max?: number;
  exposure_resolution_bias?: ExposureResolutionBias;
  exposure_resolution_extra_resolutions?: number[];
  refresh_mode?: "off" | "on";
  refresh_gap_batches?: number;
  refresh_samples?: number;
  refresh_window_batches?: number;
  refresh_max_share?: number;
}

export type ExposureResolutionBias = "near_reference" | "uniform" | "prefer_down" | "prefer_up";

export type SupplementRating = "g" | "s" | "q" | "e";

export type ImpliedAnchorCategory = "Character" | "Copyright" | "General";
export type ImpliedTargetCategory = "Character" | "Copyright" | "General" | "Artist" | "Meta" | "Model";

export interface ImpliedTagDropoutConfig {
  enabled: boolean;
  anchor_protection: "off" | "protect" | "cascade";
  min_conditional: number;
  min_lift: number;
  strength: number;
  max_probability: number;
  share_cap: number;
  min_support: number;
  confidence_z: number;
  evidence_unit: "artist" | "image";
  anchor_categories: ImpliedAnchorCategory[];
  general_anchor_max_share: number;
  target_categories: ImpliedTargetCategory[];
  exclude_tags: string[];
}

export interface ConceptSupplementConfig {
  enabled: boolean;
  target_count: number;
  min_dataset_count: number;
  min_source_posts: number;
  manual_concepts: string[];
  exclude_concepts: string[];
  max_concepts: number;
  ratings: SupplementRating[];
  exclude_tags: string[];
  sources: "danbooru"[];
  max_cache_gb: number;
  api_interval: number;
  dl_speed_kbps: number;
  max_pages_per_concept: number;
  build_during_training: boolean;
  refresh_posts_per_concept: number;
  refresh_download_share: number;
  stream_share: number;
  pending_limit: number;
  insert_horizon_batches: number;
  caption_processing: CaptionProcessingConfig;
  quality_tag_mode: "off" | "score";
  quality_tag_thresholds: string;
  quality_tag_attach_negative: boolean;
}

export type ConceptSupplementState = "collecting" | "reached" | "exhausted" | "partial" | "cache_full" | "unresolved" | "rare";
export type ConceptSupplementOrder = "latest" | "remaining" | "collected";

export interface ConceptSupplementStatus {
  enabled: boolean;
  category: string | null;
  target_count: number | null;
  entries: number;
  cache_bytes: number;
  cache_limit_bytes?: number | null;
  pending?: number;
  retired?: number;
  trained?: number;
  evicted?: number;
  refresh_entries?: number;
  total_concepts: number;
  matched_concepts: number;
  order: ConceptSupplementOrder;
  query: string;
  rows: { name: string; dataset_count: number | null; collected: number; active?: number; state: ConceptSupplementState;
    source_posts?: number; target_count?: number; refresh_pool?: number; updated_at?: string | null }[];
  concept_states: Partial<Record<ConceptSupplementState, number>>;
  builder: { owner: string; pid: number; heartbeat: number; concept?: string; index?: number; total?: number;
    cooldown?: boolean; waiting?: "pending_limit" | "cache_full" | "retirements" } | null;
  updated_at: string | null;
}

export interface ImpliedTagDropoutPreviewRow {
  anchor: string;
  anchor_category: string;
  anchor_images: number;
  anchor_artists: number;
  target: string;
  target_category: string;
  anchor_count: number;
  pair_count: number;
  target_count: number;
  conditional: number;
  artist_conditional: number;
  conditional_lower: number;
  lift: number;
  share: number;
  probability: number;
}

export interface ImpliedTagDropoutPreview {
  summary: { samples: number; anchors: number; pairs: number; general_anchors: number };
  counted_at: string;
  cached: boolean;
  total: number;
  rows: ImpliedTagDropoutPreviewRow[];
}

export const previewImpliedTagDropout = async (request: {
  dataset_ids: number[];
  settings: ImpliedTagDropoutConfig;
  concept_batch_order?: ConceptBatchOrderConfig | null;
  query?: string;
  sort?: "anchor" | "probability" | "share";
  offset?: number;
  limit?: number;
  recount?: boolean;
}): Promise<ImpliedTagDropoutPreview> => {
  const response = await api.post("/training/implied-tag-dropout/preview", request);
  return response.data;
};

export const getConceptSupplementStatus = async (
  runId: number, options: { order?: ConceptSupplementOrder; limit?: number; q?: string } = {},
): Promise<ConceptSupplementStatus> => {
  const response = await api.get(`/training/runs/${runId}/concept-supplement`, { params: options });
  return response.data;
};

export const startConceptSupplementBuild = async (runId: number): Promise<{ started: boolean }> => {
  const response = await api.post(`/training/runs/${runId}/concept-supplement/build`);
  return response.data;
};

export const stopConceptSupplementBuild = async (runId: number): Promise<{ stop_requested: boolean }> => {
  const response = await api.post(`/training/runs/${runId}/concept-supplement/stop`);
  return response.data;
};

export interface ConceptInjectionMatch {
  tags?: string[];
  exclude_tags?: string[];
  caption_contains?: string | null;
}

export type ConceptInjectionDanbooruMode = "off" | "fill" | "mix";
export type ConceptInjectionSelection = "least_exposed" | "random";

export interface ConceptInjectionRequest {
  match: ConceptInjectionMatch;
  count?: number;
  repeats?: number | null;
  danbooru?: ConceptInjectionDanbooruMode;
  danbooru_share?: number;
  selection?: ConceptInjectionSelection;
}

export type ConceptInjectionState =
  "queued" | "accepted" | "collecting" | "ready" | "injected" | "done" | "rejected" | "dropped";

export interface ConceptInjectionStatus {
  request_id: string;
  state: ConceptInjectionState;
  reason?: string | null;
  request?: ConceptInjectionRequest;
  dataset_images?: number;
  danbooru_images?: number;
  shortfall?: number;
  vacancy_samples?: number;
  new_batches?: number;
  injected_samples?: number;
  trained_samples?: number;
  updated_at?: number;
  queued_at?: number;
}

export const queueConceptInjection = async (
  runId: number, request: ConceptInjectionRequest,
): Promise<ConceptInjectionStatus> => {
  const response = await api.post(`/training/runs/${runId}/inject`, request);
  return response.data;
};

export const getConceptInjections = async (runId: number): Promise<{ requests: ConceptInjectionStatus[] }> => {
  const response = await api.get(`/training/runs/${runId}/inject`);
  return response.data;
};

export const previewConceptInjection = async (
  runId: number, match: ConceptInjectionMatch,
): Promise<{ per_dataset: Record<string, number>; total: number }> => {
  const response = await api.post(`/training/runs/${runId}/inject/preview`, { match });
  return response.data;
};

export interface DatasetPromptResult {
  prompt: string;
  dataset_id: number;
  dataset_name: string;
  item_id: number;
  matched_tags: string[];
  missing_tags: string[];
  relaxed_tags: string[];
}

export const completeDatasetPrompt = async (runId: number, prompt: string): Promise<DatasetPromptResult> => {
  const response = await api.post(`/training/runs/${runId}/dataset-prompt`, { prompt });
  return response.data;
};

export interface ExposureResolutionPreviewRow {
  reference: number;
  bucket: [number, number];
  source: number;
  candidates: { resolution: number; bucket: [number, number]; scale: number; probability: number; extra: boolean }[];
}

export const previewExposureResolution = async (request: {
  base_resolutions: number[];
  scale_min: number;
  scale_max: number;
  bias: ExposureResolutionBias;
  divisibility?: number;
  extra_resolutions?: number[];
}): Promise<ExposureResolutionPreviewRow[]> =>
  (await api.post("/training/concept-order/exposure-resolution-preview", request)).data.rows;

export interface TrainingRunListResponse {
  runs: TrainingRun[];
  total: number;
}

export interface HubCheckpointUploadStatus {
  state?: string;
  phase?: "checking_repository" | "publishing" | "verifying" | "compacting_history" | "reclaiming_storage";
  step?: number;
  queued_step?: number;
  repo?: string;
  bytes_hashed?: number;
  bytes_total?: number;
  attempt?: number;
  error_code?: string;
  next_retry_at?: number;
  checkpoints?: number;
  history_compacted?: boolean;
}

export const retryTrainingUpload = async (id: number): Promise<{ queued: boolean }> =>
  (await api.post(`/training/runs/${id}/hf-upload/retry`)).data;

export interface TrainingStatus {
  hf_upload?: HubCheckpointUploadStatus;
  status: TrainingRun["status"];
  error_message?: string | null;
  progress: number;
  current_step: number;
  total_steps: number;
  // 1-based for display; null when no metrics logged yet / step-configured run.
  current_epoch?: number | null;
  total_epochs?: number | null;
  loss?: number;
  learning_rate?: number;
  phase?: string | null;
  phase_progress?: number | null;
  phase_detail?: string | null;
  /** Backlog for the `training_log` WebSocket channel, which replays nothing on
   *  connect. Every notice this run has emitted, in order. */
  warnings?: TrainingLogEvent[];
}

// ---------------------------------------------------------------------------
// VAE decoder fine-tune (training_method "vae_decoder")
// ---------------------------------------------------------------------------
// Same key set as backend/api/param_defaults.py VAE_TRAINING_DEFAULTS, served by
// GET /schema/vae-training-defaults (see fetchVaeTrainingDefaults). A VAE run is
// an ordinary TrainingRun row, so listing / status / start / stop / delete /
// checkpoints / metrics all go through the existing training endpoints.

export interface VaeTrainingConfig {
  // Run shape. These live in process.train / process.save in the YAML, but they
  // must still be sent inside vae_config: the backend treats a FLAT field the
  // caller sent as deliberate and lets it override the VAE default.
  batch_size: number;
  total_steps: number;
  gradient_accumulation_steps: number;
  learning_rate: number;
  optimizer: string;
  optimizer_weight_decay: number;
  max_grad_norm: number;
  lr_scheduler: string;
  lr_warmup_steps: number;
  seed: number;
  num_workers: number;
  save_every: number;
  max_step_saves_to_keep: number;
  // Base VAE selection
  vae_source: "model" | "path" | "store";
  vae_path: string;
  // VAE-store key ("" = not stated, the default). Two jobs: it selects the entry
  // to load when vae_source is "store", and for a base VAE that comes from a
  // SINGLE FILE (any source) it is the only statement of which family that file
  // belongs to — such a file has no config.json, so the scaling_factor on the
  // loaded config is a fallback, and save_pretrained bakes it into every export.
  // The backend refuses a single-file base VAE whose vae_arch is unstated or
  // unknown rather than assuming one.
  vae_arch: string;
  // What to train. Encoder training is behind a double gate: the backend
  // refuses train_encoder without acknowledge_latent_space_break, AND refuses
  // acknowledge_latent_space_break without train_encoder.
  train_decoder: boolean;
  decoder_blocks: "all" | "up_blocks" | "mid_block" | "conv_out";
  train_encoder: boolean;
  acknowledge_latent_space_break: boolean;
  encoder_blocks: "all" | "down_blocks" | "mid_block" | "conv_out";
  // Optimisation shape
  resolution: number;
  // How much an image is resampled before the square crop. "downscale" is the
  // historical behaviour (short side -> resolution, which downscales 95.8% of
  // the corpus by a median 2.30x); "native" crops out of the full-size pixels;
  // "mixed" draws the factor per sample. crop_scale_max_downscale bounds the
  // "mixed" draw (0 = unbounded) and is REFUSED by the backend under any other
  // policy, so the panel clears it when leaving "mixed".
  crop_scale_policy: "downscale" | "native" | "mixed";
  crop_scale_max_downscale: number;
  dtype: "bf16" | "fp32";
  ema_enabled: boolean;
  ema_decay: number;
  // Losses
  mse_weight: number;
  l1_weight: number;
  lpips_weight: number;
  lpips_net: "vgg" | "alex" | "squeeze";
  ycbcr_dc_weight: number;
  ycbcr_dc_y_weight: number;
  ycbcr_dc_chroma_weight: number;
  ycbcr_dc_eps: number;
  pattern_weight: number;
  pattern_size: number;
  // Flat-region invented-HF penalty. Penalises high-frequency energy in the
  // decode that a least-squares projection onto the source's own high-frequency
  // content cannot explain, inside plane-fit flat/gradient windows. 0 disables
  // the term; the window geometry and projection constants are fixed inside the
  // backend and are not exposed. NOT a standalone objective: its own minimum
  // inside a flat window is "emit no high frequency at all", so it is meant to
  // run alongside an agreement-with-source term (mse / lpips).
  l_invented_weight: number;
  l_invented_y_weight: number;
  l_invented_chroma_weight: number;
  // Plane-fit residual thresholds (8-bit levels) deciding which windows count
  // as flat. The backend refuses 0 for either WHEN THE TERM IS ON; with
  // l_invented_weight = 0 nothing here is read and nothing is refused.
  l_invented_flat_t_y: number;
  l_invented_flat_t_c: number;
  // Posterior KL. Only constructed when the encoder is trainable; ignored (and
  // reported as ignored by the trainer) under a frozen encoder.
  kl_weight: number;
  // Export. Refused by the backend together with train_encoder.
  export_bare_ldm: boolean;
  // Validation
  validation_every: number;
  validation_num_images: number;
  validation_resolution: number;
}

// What the VAE panel sends. Deliberately narrow: any additional flat field would
// be recorded in the request's model_fields_set and would then override the
// corresponding VAE default. total_steps is the one exception - the create route
// requires total_steps or epochs at the top level for the DB column, so it is
// sent flat AND inside vae_config with the same value.
export interface VaeTrainingRunCreateRequest {
  dataset_configs: DatasetConfigItem[];
  run_name?: string;
  training_method: "vae_decoder";
  base_model_path: string;
  total_steps: number;
  resume_from_checkpoint?: string | null;
  vae_config: VaeTrainingConfig;
}

export const createVaeTrainingRun = async (data: VaeTrainingRunCreateRequest): Promise<TrainingRun> => {
  const response = await api.post("/training/runs", data);
  return response.data;
};

export const updateVaeTrainingRun = async (id: number, data: VaeTrainingRunCreateRequest): Promise<TrainingRun> => {
  const response = await api.put(`/training/runs/${id}`, data);
  return response.data;
};

export const createTrainingRun = async (data: TrainingRunCreateRequest): Promise<TrainingRun> => {
  const response = await api.post("/training/runs", data);
  return response.data;
};

export const listTrainingRuns = async (): Promise<TrainingRunListResponse> => {
  const response = await api.get("/training/runs");
  return response.data;
};

export const getTrainingRun = async (id: number, signal?: AbortSignal): Promise<TrainingRun> => {
  const response = await api.get(`/training/runs/${id}`, { signal });
  return response.data;
};

export const getTrainingCheckpointDownloadUrl = (runId: number, filename: string): string =>
  `${api.defaults.baseURL}/training/runs/${runId}/checkpoints/${encodeURIComponent(filename)}`;

export const getTrainingRunParams = async (id: number, signal?: AbortSignal): Promise<TrainingRunCreateRequest & { run_id: number }> => {
  const response = await api.get(`/training/runs/${id}/params`, { signal });
  return response.data;
};

export const updateTrainingRun = async (id: number, request: TrainingRunCreateRequest): Promise<TrainingRun> => {
  const response = await api.put(`/training/runs/${id}`, request);
  return response.data;
};

/** One VAE a full fine-tune could migrate to (GET /training/vae-sources). */
export interface VaeSwapCandidate {
  domain?: "audio" | "video" | null;
  sample_rate?: number | null;
  waveform_channels?: number | null;
  hop_length?: number | null;
  frame_policy?: "aligned_hop_v1" | "minimax_h3_chunks_v1" | null;
  /** The value `vae_swap_source` takes: "registry:<key>" | "file:<path>" | "model:<path>". */
  source: string;
  name?: string;
  form?: string;
  latent_channels?: number | null;
  scale_factor?: number | null;
  scale_temporal?: number | null;
  pixel_channels?: number | null;
  output_channels?: number | null;
  ndim?: number | null;
  norm?: string | null;
  vae_class?: string | null;
  provenance?: string | null;
  /** Server-side family gate. False means the candidate cannot drive this
   *  architecture; `reason` says why, including the cases a stock third-party
   *  VAE is refused for (no observable or declared scaling factor). */
  compatible?: boolean;
  reason?: string | null;
  /** SenseNova only: pixels one token covers, and the resolution band that
   *  follows from it. A VAE choice must not move the band silently. */
  token_pixel_width?: number | null;
  resolution_band_px?: number[] | null;
}

export interface VaeSwapSourcesResponse {
  arch: string;
  sources: {
    registry: VaeSwapCandidate[];
    standalone: VaeSwapCandidate[];
    extract_from_model: VaeSwapCandidate[];
  };
}

export const listTrainingVaeSources = async (
  arch: string,
  baseModelPath?: string | null,
): Promise<VaeSwapSourcesResponse> => {
  // base_model_path answers for an arch whose latent geometry is a per-checkpoint
  // config value (minit2i); every other arch answers the same either way.
  const params: Record<string, string> = { arch };
  if (baseModelPath) params.base_model_path = baseModelPath;
  const response = await api.get("/training/vae-sources", { params });
  return response.data;
};

export const deleteTrainingRun = async (id: number): Promise<void> => {
  await api.delete(`/training/runs/${id}`);
};

export const startTrainingRun = async (id: number): Promise<{ message: string; run: TrainingRun }> => {
  console.log(`[API] startTrainingRun(${id}): Making POST request to /training/runs/${id}/start`);
  try {
    const response = await api.post(`/training/runs/${id}/start`);
    console.log(`[API] startTrainingRun(${id}): Response received:`, response.data);
    return response.data;
  } catch (error) {
    console.error(`[API] startTrainingRun(${id}): Error:`, error);
    throw error;
  }
};

export const stopTrainingRun = async (id: number): Promise<{ message: string; run: TrainingRun }> => {
  const response = await api.post(`/training/runs/${id}/stop`);
  return response.data;
};

export interface MossNativeIORequest {
  output_prediction: "velocity" | "sample";
  optimizer_state: "fresh" | "shared";
  checkpoint: string | null;
  calibration_manifest: string | null;
  ridge: number | null;
  cpu_threads: number;
}

export interface MossNativeIOStatus {
  optimizer_seed_path?: string;
  state: "idle" | "queued" | "running" | "cancelling" | "completed" | "cancelled" | "failed" | "unknown";
  process_live: boolean | null;
  job_id?: string;
  source?: string;
  path?: string;
  error?: string;
  phase?: string;
  current?: number;
  total?: number;
  cuda_initialized?: false;
}

export const fetchMossNativeIODefaults = async (): Promise<MossNativeIORequest> =>
  (await api.get("/schema/moss-native-io-defaults")).data;
export const getMossNativeIOStatus = async (id: number): Promise<MossNativeIOStatus> =>
  (await api.get(`/training/runs/${id}/native-io`)).data;
export const startMossNativeIO = async (id: number, request: MossNativeIORequest): Promise<MossNativeIOStatus> =>
  (await api.post(`/training/runs/${id}/native-io`, request)).data;
export const cancelMossNativeIO = async (id: number, jobId: string): Promise<MossNativeIOStatus> =>
  (await api.post(`/training/runs/${id}/native-io/cancel`, { job_id: jobId })).data;

export interface TrainingExportStatus {
  state: "idle" | "queued" | "running" | "completed" | "failed" | "unknown";
  source?: string;
  path?: string;
  error?: string;
}

export const getTrainingExportStatus = async (id: number): Promise<TrainingExportStatus> =>
  (await api.get(`/training/runs/${id}/export`)).data;

export const startTrainingExport = async (id: number, overwrite = false): Promise<TrainingExportStatus> =>
  (await api.post(`/training/runs/${id}/export`, { format: "int8_convrot", overwrite })).data;

/** Skip the dataset currently being rescanned during a LoRA/Full-FT run's
 *  pre-flight. Pass the dataset_id of the in-progress rescan so a stale skip
 *  (for a dataset that already finished) is ignored. */
export const skipTrainingRescan = async (
  id: number,
  datasetId?: number,
): Promise<{ skipped: boolean; current_dataset: number | null }> => {
  const response = await api.post(`/training/runs/${id}/skip-rescan`, { dataset_id: datasetId ?? null });
  return response.data;
};

/** Skip the dataset currently being rescanned during a tagger run's pre-flight. */
export const skipTaggerRescan = async (
  runId: string,
  datasetId?: number,
): Promise<{ skipped: boolean; current_dataset: number | null }> => {
  const response = await api.post(`/tagger-training/runs/${runId}/skip-rescan`, { dataset_id: datasetId ?? null });
  return response.data;
};

export const updateTrainingConfig = async (id: number, configYaml: string): Promise<{ message: string; run: TrainingRun }> => {
  const response = await api.patch(`/training/runs/${id}/config`, { config_yaml: configYaml });
  return response.data;
};

export const reloadTrainingConfig = async (id: number): Promise<{ message: string; run: TrainingRun }> => {
  const response = await api.post(`/training/runs/${id}/config/reload`);
  return response.data;
};

export const getTrainingStatus = async (id: number, signal?: AbortSignal): Promise<TrainingStatus> => {
  const response = await api.get(`/training/runs/${id}/status`, { signal });
  return response.data;
};

export interface ConceptExposureRow {
  key: string;
  name: string;
  sample_passes: number;
  target_images: number;
  mean_passes_per_image: number;
  image_exposures?: number;
  distinct_images?: number;
  mean_exposures_per_image?: number;
  last_step: number;
  timestep_counts?: number[];
  timestep_recorded_passes?: number;
  timestep_unknown_passes?: number;
  timestep_loss_counts?: number[];
  timestep_loss_means?: (number | null)[];
  timestep_loss_recorded_passes?: number;
  timestep_loss_unknown_passes?: number;
  timestep_loss_metric?: "qwen_prediction_reconstruction_v1";
  timestep_loss_variance_counts?: number[];
  timestep_loss_variance_means?: (number | null)[];
  timestep_loss_stddevs?: (number | null)[];
}

export interface ConceptExposureResponse {
  enabled: boolean;
  mode?: "concept" | "priority";
  total_groups?: number;
  distinct_start_step?: number | null;
  matched_groups?: number;
  query?: string;
  order?: "latest" | "top";
  timestep_bin_edges?: number[];
  rows: ConceptExposureRow[];
}

export const getTrainingConceptExposure = async (
  runId: number, order: "latest" | "top" = "latest", q?: string, signal?: AbortSignal,
): Promise<ConceptExposureResponse> => {
  const response = await api.get(`/training/runs/${runId}/concept-exposure`, {
    params: { order, q },
    signal,
  });
  return response.data;
};

// TensorBoard API
export interface TensorBoardStatus {
  is_running: boolean;
  url?: string;
  port?: number;
}

export const startTensorBoard = async (runId: number): Promise<{ status: string; port: number; url: string }> => {
  const response = await api.post(`/training/runs/${runId}/tensorboard/start`);
  return response.data;
};

export const stopTensorBoard = async (runId: number): Promise<{ status: string }> => {
  const response = await api.delete(`/training/runs/${runId}/tensorboard/stop`);
  return response.data;
};

export const getTensorBoardStatus = async (runId: number): Promise<TensorBoardStatus> => {
  const response = await api.get(`/training/runs/${runId}/tensorboard/status`);
  return response.data;
};

// Training Metrics API
export interface MetricPoint {
  step: number;
  value: number;
  wall_time: number;
  /** Resume session this point belongs to (0 = initial run). Carried per-point so
   *  the chart can later split curves per resume; markers use resume_markers below. */
  resume_seq?: number;
}

/** Completed transition; repeated local epoch numbers can occur after dataset resets. */
export interface EpochBoundary {
  epoch: number;
  step: number;
  display_epoch?: number;
  next_epoch?: number;
  kind?: "epoch" | "dataset_reset";
  segment?: number;
}

export interface EpochContext {
  display_epoch: number;
  dataset_epoch: number;
  dataset_segment: number;
  step: number;
}

/** First step of a resume session > 0 (for resume boundary markers). */
export interface ResumeMarker {
  resume_seq: number;
  step: number;
}

export type MetricFamily =
  | "loss" | "gradient_norm" | "learning_rate" | "bounded_diagnostic"
  | "signed_correlation" | "binary_indicator" | "count" | "duration"
  | "data_volume" | "validation" | "param_change" | "other";

export type MetricRange =
  | { kind: "auto"; floor?: number }
  | { kind: "fixed"; min: number; max: number };

/** Display + semantic metadata for a bespoke extra metric (from the backend
 *  registry, core/training/metric_registry.py). Every semantic field is
 *  optional; unannotated keys fall back to metricCatalog's key heuristics. */
export interface MetricSeriesDef {
  label?: string;
  color?: string;
  dashed?: boolean;
  /** LEGACY hint. "right" renders the series on a separate, independently-scaled
   *  secondary Y-axis instead of pooling it into the primary Y-range (e.g.
   *  learning rate, which lives orders of magnitude below loss). Superseded by
   *  `scale_group`; still read by the older charts. */
  axis?: "right";
  family?: MetricFamily;
  /** Two series may share a Y-axis iff their scale groups are equal. */
  scale_group?: string;
  range?: MetricRange;
  sampling?: "dense" | "periodic" | "event";
}

export interface TrainingMetrics {
  loss: MetricPoint[];
  recon_loss: MetricPoint[];
  // Bespoke, arch/method-specific metrics (REPA, outpaint gen_loss, …) keyed by
  // metric name. Grows without a code change per metric — see extra_metric_defs
  // for display metadata (label/color/dashed) echoed from the backend registry.
  extra_metrics?: Record<string, MetricPoint[]>;
  extra_metric_defs?: Record<string, MetricSeriesDef>;
  learning_rate: MetricPoint[];
  grad_norm: MetricPoint[];
  grad_norm_text_encoder: MetricPoint[];
  grad_norm_text_encoder_1: MetricPoint[];
  grad_norm_text_encoder_2: MetricPoint[];
  grad_norm_unet: MetricPoint[];
  grad_norm_vision_encoder: MetricPoint[];
  param_update_norm_unet?: MetricPoint[];
  param_update_norm_te1?: MetricPoint[];
  param_update_norm_te2?: MetricPoint[];
  param_update_norm_ve?: MetricPoint[];
  param_cumulative_drift_unet?: MetricPoint[];
  param_cumulative_drift_te1?: MetricPoint[];
  param_cumulative_drift_te2?: MetricPoint[];
  param_cumulative_drift_ve?: MetricPoint[];
  epoch_boundaries?: EpochBoundary[];
  epoch_context?: EpochContext | null;
  resume_markers?: ResumeMarker[];
}

export const getTrainingMetrics = async (
  runId: number,
  maxPoints: number = 1000,
  signal?: AbortSignal,
): Promise<TrainingMetrics> => {
  const params: any = { max_points: maxPoints };
  const response = await api.get(`/training/runs/${runId}/metrics_db`, { params, signal });
  return response.data;
};

export interface TrainingSampleImage {
  sample_index: number;
  path: string;
  preview_path?: string;
  version?: string;
  params?: {
    anima_timestep_shift?: string;
    timestep_shift?: string;
    prompt?: string;
    negative_prompt?: string;
    steps?: string;
    cfg_scale?: string;
    seed?: string;
    width?: string;
    height?: string;
    schedule_type?: string;
    condition_image_path?: string;
    reference_image_path?: string;
    reference_image_paths?: string;
    iris_reference_recipe_sha256?: string;
  };
  // Rendered by a "sample now" request rather than by `sample_every`. Same
  // generation code and same step; a distinct filename so the two do not
  // overwrite each other.
  on_demand?: boolean;
  request_id?: string | null;
}

export interface TrainingSampleStep {
  step: number;
  images: TrainingSampleImage[];
}

export interface TrainingSamplesResponse {
  samples: TrainingSampleStep[];
}

export const getTrainingSamples = async (
  runId: number,
  sinceStep?: number,
  signal?: AbortSignal,
): Promise<TrainingSamplesResponse> => {
  const params = sinceStep === undefined ? {} : { since_step: sinceStep };
  const response = await api.get(`/training/runs/${runId}/samples`, { params, signal });
  return response.data;
};

export interface TrainingSampleRequestAccepted {
  request_id: string;
  run_id: number;
  queued_at: number;
  pending_count: number;
  max_pending: number;
  seed: number;
}

export interface TrainingSampleQueueItem {
  request_id: string;
  queued_at: number;
  seed: number;
}

export interface TrainingSampleResult {
  request_id: string;
  ok: boolean;
  step: number;
  files: string[];
  seeds: number[];
  architecture?: string | null;
  error?: string | null;
  notes?: string[];
  completed_at: number;
}

export interface TrainingSampleQueueResponse {
  run_id: number;
  is_running: boolean;
  architecture: string | null;
  unsupported_reason: string | null;
  max_pending: number;
  pending: TrainingSampleQueueItem[];
  results: TrainingSampleResult[];
}

export interface TrainingLiveSampleConfig {
  anima_timestep_shift?: number;
  sample_every: number;
  prompts: SamplePrompt[];
  width: number;
  height: number;
  sample_steps: number;
  image_format: "webp" | "png";
  guidance_scale: number;
  seed: number;
}

export interface TrainingLiveSampleConfigStatus {
  anima_timestep_shift_supported?: boolean;
  run_id: number;
  reference_images_supported?: boolean;
  is_running: boolean;
  config: TrainingLiveSampleConfig;
  desired_revision: number;
  applied_revision: number | null;
  applied_step: number | null;
  pending: boolean;
}

export const getTrainingLiveSampleConfig = async (
  runId: number
): Promise<TrainingLiveSampleConfigStatus> => {
  const response = await api.get(`/training/runs/${runId}/sample-config`);
  return response.data;
};

export const updateTrainingLiveSampleConfig = async (
  runId: number, config: TrainingLiveSampleConfig, expectedRevision: number
): Promise<TrainingLiveSampleConfigStatus> => {
  const response = await api.put(`/training/runs/${runId}/sample-config`, {
    ...config, expected_revision: expectedRevision,
  });
  return response.data;
};

// Ask a running trainer to render a sample now. Fire and forget: the 202 means
// the request was queued, not that an image exists. The trainer claims it at
// the end of the batch it is in, at the same point scheduled sampling happens.
export const queueTrainingSample = async (
  runId: number
): Promise<TrainingSampleRequestAccepted> => {
  const response = await api.post(`/training/runs/${runId}/sample`);
  return response.data;
};

export const getTrainingSampleQueue = async (
  runId: number
): Promise<TrainingSampleQueueResponse> => {
  const response = await api.get(`/training/runs/${runId}/sample-queue`);
  return response.data;
};


// The vocabulary itself is mirrored once, in TrainingConfig.tsx's
// LR_SCHEDULER_OPTIONS (each name with the note its control shows);
// lr_schedule_vocabulary_test.py pins that list against the backend registry.

export interface LrScheduleGroupState {
  index: number;
  name: string;
  // The name a retarget's `groups` selector matches, case-insensitively.
  component: string | null;
  schedule: string;
  spec: Record<string, any>;
  spec_group: string | null;
  anchor_step: number;
  state: string;
  state_code: number;
  multiplier: number;
  lr: number;
}

export interface LrScheduleState {
  version: number;
  run_id: number | null;
  written_at: number;
  // Scheduler axis (one unit per optimizer update), not global_step.
  step: number;
  global_step: number | null;
  // Global steps per scheduler advance: what puts a retarget's global-step
  // numbers on this file's axis.
  advance_interval: number;
  spec: Record<string, any>;
  ungrouped_reason: string | null;
  scheduler: string;
  anchor_step: number;
  warmup_steps: number;
  warmup_end_step: number;
  blend: { at: number; length: number; ends_at: number; shape: string } | null;
  state: string;
  state_code: number;
  state_at: number;
  decay_disarmed: boolean;
  multiplier: number;
  nominal_total_steps: number;
  effective_total_steps: number;
  // The run's end on the GLOBAL axis. Published because to_scheduler_axis
  // floors, so effective_total_steps * advance_interval does not recover it --
  // and absent rather than approximated when the true value is unknown.
  global_total_steps?: number | null;
  groups: LrScheduleGroupState[];
  // D52: the conditions registered on this run and how close each is to
  // firing. They are NOT in `events` and never will be -- the multiplier is a
  // pure function of the step and the events.
  triggers?: LrScheduleTriggerState[];
  events: Record<string, any>[];
}

export interface LrScheduleCommandResult {
  request_id: string;
  run_id: number | null;
  command: string;
  // Which form of retarget this was; null for start_decay / cancel_decay. All
  // four forms are command "retarget" and land as one event, so this is the
  // only record of which one was pressed.
  op: LrRetargetOp | null;
  result: string;
  trigger_id?: string | null;
  at: number;
  global_step: number;
  error: string | null;
  completed_at: number;
}

export interface LrScheduleStatusResponse {
  run_id: number;
  is_running: boolean;
  max_pending: number;
  // Null until the trainer's first batch of this session wrote one.
  status: LrScheduleState | null;
  pending: {
    request_id: string;
    command: string;
    op: LrRetargetOp | null;
    queued_at: number;
  }[];
  results: LrScheduleCommandResult[];
}

export interface LrScheduleCommandAccepted {
  request_id: string;
  run_id: number;
  command: string;
  queued_at: number;
  pending_count: number;
  max_pending: number;
}

// Fire and forget: the 202 means the command file was written. The trainer
// applies it at the head of its next batch and the outcome shows up in
// getLrScheduleStatus under the same request_id.
export const queueLrScheduleCommand = async (
  runId: number,
  command: "start_decay" | "cancel_decay"
): Promise<LrScheduleCommandAccepted> => {
  const response = await api.post(`/training/runs/${runId}/lr-schedule`, { command });
  return response.data;
};

// What the run is ACTUALLY sampling, published by the trainer. Authoritative in
// a way the run config is not: an in-flight morph's source can be a frozen or
// flattened law that no config expresses.
export interface TimestepSamplingConfig {
  distribution: string;
  min_timestep?: number;
  max_timestep?: number;
  mean?: number;
  std?: number;
  alpha?: number;
  beta?: number;
  custom_weights?: number[];
}

export interface TimestepDistributionStatus {
  active: boolean;
  distribution: string;
  optimizer_update_step: number;
  source?: any;
  target?: any;
  source_label?: string;
  target_label?: string;
  steps?: number;
  start_update?: number;
  curve?: string;
  interpolation?: string;
  effective_interpolation?: string;
  fallback_reason?: string | null;
  lam?: number;
  global_step?: number | null;
}

export interface TimestepDistributionStatusResponse {
  run_id: number;
  is_running: boolean;
  status: TimestepDistributionStatus | null;
}

export const getTimestepDistributionStatus = async (
  runId: number, signal?: AbortSignal
): Promise<TimestepDistributionStatusResponse> => {
  const response = await api.get(`/training/runs/${runId}/timestep-distribution`, { signal });
  return response.data;
};

export const getLrScheduleStatus = async (
  runId: number, signal?: AbortSignal
): Promise<LrScheduleStatusResponse> => {
  const response = await api.get(`/training/runs/${runId}/lr-schedule`, { signal });
  return response.data;
};

export interface LrSchedulePreview {
  lr_scheduler: string;
  scheduler_total_steps: number;
  warmup_steps: number;
  floor_ratio: number;
  floor_defaulted: boolean;
  description: string;
  n_points: number;
  points: [number, number][];
}

// The curve is sampled by the backend with the same code the trainer runs, so
// no schedule is ever re-implemented here.
export const getLrSchedulePreview = async (
  params: Record<string, string | number | undefined>
): Promise<LrSchedulePreview> => {
  const response = await api.get(`/training/lr-schedule/preview`, { params });
  return response.data;
};

// Every result code the trainer's timeline can answer with, in words. The
// codes are the enum of LrScheduleCommandResult.result in openapi.yaml; an
// unknown one falls through as itself rather than being hidden.
const LR_SCHEDULE_RESULT_TEXT: Record<string, string> = {
  applied: "Applied.",
  disarmed_scheduled_decay:
    "The decay this run had configured was called off before it began; nothing was decaying yet.",
  ignored_already_decaying: "Nothing to do: the schedule was already decaying.",
  ignored_already_recovering:
    "Nothing to do: the schedule was already returning to its curve.",
  ignored_no_active_decay: "Nothing to do: there was no decay to cancel.",
  ignored_unchanged: "Nothing to do: the run's total was already that.",
  ignored_duplicate_restart:
    "Nothing to do: a restart was already recorded at that step.",
  rejected_during_warmup:
    "Refused: the LR is still climbing through its warmup, so there is nothing to decay from yet.",
  rejected_zero_length: "Refused: no steps were left for the decay to run in.",
  rejected_backdated:
    "Refused: the step it named had already passed when the trainer claimed it. The schedule is only appended to, never rewritten behind the run.",
  rejected_unknown_scheduler: "Refused: this build has no schedule by that name.",
  rejected_non_positive_gain:
    "Refused: the gain multiplies the new curve, and 0 or less would switch the LR off.",
  rejected_negative_length:
    "Refused: the blend length must be 0 or more, and a positive length shorter than one optimizer step is refused rather than rounded down to an instant switch.",
  rejected_floor_out_of_range: "Refused: the floor must be between 0 and 1.",
  rejected_no_remaining_span:
    "Refused: no steps remain after the step it would start at, so the new curve has nowhere to run.",
  rejected_warmup_exceeds_span:
    "Refused: the new warmup is at least as long as the span left to run it in.",
  rejected_empty_group_selector:
    "Refused: the group selection was empty. Selecting no group at all is what means every group.",
  rejected_unknown_group:
    "Refused: this run has no optimizer parameter group by that component name.",
  rejected_nothing_to_undo:
    "Refused: no retarget is in force on this curve to undo. A “Decay now” is undone with “Cancel decay”.",
  rejected_ambiguous_group_scope:
    "Refused: the groups named are on different schedules, and one request carries one curve. Retarget them one at a time.",
  rejected_missing_gain: "Refused: a scale needs the factor to scale by.",
  rejected_unknown_command: "Refused: the trainer does not know that command.",
  registered: "Armed. It watches from here on.",
  removed: "Cancelled. What it already fired stays on the schedule.",
  rejected_unknown_trigger:
    "Refused: this run has no trigger with that id armed. It may have been cancelled already, or dropped by a resume from a checkpoint written before it was registered.",
  rejected_duplicate_trigger_id:
    "Refused: a trigger with that id is already armed on this run. Cancel it first, or choose another id.",
  rejected_trigger_limit:
    "Refused: this run is already holding as many triggers as it may. Cancel one to make room.",
  rejected_invalid_trigger:
    "Refused: the trainer could not arm that record. The message beside it is the same one the endpoint would have given.",
  error: "Failed while being applied.",
};

export const lrScheduleResultExplanation = (result: string): string =>
  LR_SCHEDULE_RESULT_TEXT[result] ?? result;

export type LrRetargetOp = "retarget" | "scale" | "hold" | "undo";

// D44: an omitted key is NOT a default, it is "keep what the run is on", so
// every field is optional and nothing is filled in on this side.
export interface LrScheduleRetargetRequest {
  op?: LrRetargetOp;
  lr_scheduler?: string;
  lr_warmup_steps?: number;
  lr_floor_ratio?: number;
  lr_decay_start_ratio?: number;
  lr_decay_start_step?: number;
  lr_decay_steps?: number;
  lr_decay_shape?: string;
  lr_cycle_steps?: number;
  lr_cycle_peak_decay?: number;
  anchor?: "restart" | "continue";
  gain?: number;
  // Blend length and effect step are GLOBAL steps; the trainer converts them
  // with the run's own gradient_accumulation_steps when it claims the command.
  length?: number;
  shape?: string;
  at?: number;
  groups?: string[];
}

export interface LrScheduleRetargetAccepted {
  request_id: string;
  run_id: number;
  command: string;
  queued_at: number;
  pending_count: number;
  max_pending: number;
  // The request as queued, carrying only the keys it named.
  payload: LrScheduleRetargetRequest;
}

export interface LrSchedulePreviewConfig {
  lr_scheduler?: string;
  total_steps?: number;
  gradient_accumulation_steps?: number;
  lr_warmup_steps?: number;
  lr_floor_ratio?: number | null;
  lr_decay_start_ratio?: number;
  lr_decay_start_step?: number;
  lr_decay_steps?: number;
  lr_decay_shape?: string;
  lr_cycle_steps?: number;
  lr_cycle_peak_decay?: number;
}

export interface LrSchedulePreviewRequest {
  // Exactly one source: a live run's published timeline, or a schedule with no
  // run behind it.
  run_id?: number | null;
  config?: LrSchedulePreviewConfig | null;
  events?: LrScheduleRetargetRequest[];
  n_points?: number;
}

export interface LrSchedulePreviewEventResult {
  index: number;
  op: LrRetargetOp;
  result: string;
  at: number | null;
  kind: string | null;
  refused_kind: string | null;
  warning: string | null;
  detail: string | null;
}

export interface LrSchedulePreviewCurve {
  group: string | null;
  lr_scheduler: string;
  description: string;
  points: [number, number][];
  baseline_points: [number, number][];
}

export interface LrSchedulePreviewWarning {
  code: string;
  at: number;
  message: string;
}

export interface LrSchedulePreviewResult {
  source: "run" | "config";
  run_id: number | null;
  step: number;
  // Where `step` came from. `status_file` is the published state, rewritten
  // only when the schedule CHANGES and so possibly many steps old; `run_row`
  // is the run's own step. The later of the two is used while it executes.
  position_source: "run_row" | "status_file" | "config";
  advance_interval: number;
  // Null unless every curve agrees: a scoped candidate moves only the groups
  // it names, so a header taken from the representative spec would name a
  // schedule no param group is on. Each curve names itself.
  lr_scheduler: string | null;
  description: string | null;
  scheduler_total_steps: number;
  nominal_total_steps: number;
  warmup_steps: number | null;
  floor_ratio: number | null;
  floor_defaulted: boolean | null;
  results: LrSchedulePreviewEventResult[];
  // Returned rather than emitted: a preview runs in the API process, where the
  // trainer's stdout channel has no reader. This is the only place they appear.
  warnings: LrSchedulePreviewWarning[];
  n_points: number;
  curves: LrSchedulePreviewCurve[];
}

// What a candidate retarget WOULD do, drawn from the timeline the trainer last
// published. Nothing is queued and the run is not told a preview happened.
export const previewLrScheduleEvents = async (
  request: LrSchedulePreviewRequest
): Promise<LrSchedulePreviewResult> => {
  const response = await api.post(`/training/lr-schedule/preview`, request);
  return response.data;
};

// Fire and forget, like the two-button commands: the 202 means the file was
// written. What only the live timeline can refuse comes back as a result code
// in getLrScheduleStatus under the same request_id.
export const queueLrScheduleRetarget = async (
  runId: number,
  request: LrScheduleRetargetRequest
): Promise<LrScheduleRetargetAccepted> => {
  const response = await api.post(
    `/training/runs/${runId}/lr-schedule/retarget`, request);
  return response.data;
};


export type LrTriggerPredicate = "plateau" | "below" | "above";

// What a firing may issue: the two parameterless buttons, or a retarget, whose
// own `op` covers scale / hold / undo.
export type LrTriggerCommand = "start_decay" | "cancel_decay" | "retarget";

// Every numeric field is optional HERE so a missing one comes back refused BY
// NAME (D46) rather than filled in on this side. `interval` is always
// required, `patience`/`min_delta` under plateau, `threshold` under
// below/above, and `cooldown` exactly when max_fires > 1.
export interface LrScheduleTriggerRequest {
  id?: string;
  // "loss", "grad_norm", or "extra:<name>". `learning_rate` and the run's own
  // `extra:lr*` reporting are refused (D45).
  signal?: string;
  predicate?: LrTriggerPredicate;
  // GLOBAL steps per observation; one observation is the MEAN over the window
  // and `patience` counts observations, not steps.
  interval?: number;
  patience?: number;
  min_delta?: number;
  threshold?: number;
  max_fires?: number;
  // In observations.
  cooldown?: number;
  // A retarget body plus an optional `command`; `at` is refused.
  action?: Record<string, any>;
}

export interface LrScheduleTriggerState {
  id: string;
  signal: string;
  predicate: LrTriggerPredicate;
  interval: number;
  patience: number | null;
  min_delta: number | null;
  threshold: number | null;
  max_fires: number;
  cooldown: number | null;
  action: Record<string, any>;
  // False once max_fires is spent. The record stays, so what it did is
  // still readable.
  armed: boolean;
  // GLOBAL step it was armed at: what explains a trigger with no observations
  // on a run at step 40,000.
  created_step: number;
  fires: number;
  fires_left: number;
  cooldown_left: number;
  // Why it is standing off, or null when cooldown_left is 0. The number alone
  // cannot say: a configured cooldown after a firing that took effect and
  // D64's debounce after a REFUSED one look identical.
  cooldown_reason: "firing" | "refusal" | null;
  // Matches the timeline refused. None of them cost a max_fires (D51).
  refusals: number;
  last_refusal: string | null;
  last_refusal_step: number | null;
  observations: number;
  // The most recent observation (the window mean), null before the first one
  // closes.
  observation: number | null;
  observation_step: number | null;
  best: number | null;
  patience_used: number | null;
  // How many more observations without improvement would fire it. Null for
  // below/above, which fire on the first observation past the threshold.
  observations_to_fire: number | null;
}

export interface LrScheduleTriggerAccepted {
  request_id: string;
  run_id: number;
  command: string;
  queued_at: number;
  pending_count: number;
  max_pending: number;
  // The validated record, carrying the generated id if none was named.
  trigger: LrScheduleTriggerRequest;
}

export interface LrScheduleTriggerCancelAccepted {
  request_id: string;
  run_id: number;
  command: string;
  trigger_id: string;
  queued_at: number;
  pending_count: number;
  max_pending: number;
}

export interface LrScheduleTriggersResponse {
  run_id: number;
  is_running: boolean;
  max_pending: number;
  max_triggers: number;
  // The ceiling on one trigger's max_fires, returned so a client can state it
  // rather than copy the spec's `maximum`. Both are resource bounds.
  max_trigger_fires: number;
  triggers: LrScheduleTriggerState[];
  pending: {
    request_id: string;
    command: string;
    trigger_id: string | null;
    queued_at: number;
  }[];
  results: LrScheduleCommandResult[];
}

// Fire and forget, like every other schedule command: the 202 means the file
// was written, and the trainer arms it at the head of its next batch.
export const queueLrScheduleTrigger = async (
  runId: number,
  request: LrScheduleTriggerRequest
): Promise<LrScheduleTriggerAccepted> => {
  const response = await api.post(
    `/training/runs/${runId}/lr-schedule/triggers`, request);
  return response.data;
};

export const getLrScheduleTriggers = async (
  runId: number
): Promise<LrScheduleTriggersResponse> => {
  const response = await api.get(`/training/runs/${runId}/lr-schedule/triggers`);
  return response.data;
};

// Whether the id exists is the trainer's to answer, so an unknown one comes
// back as `rejected_unknown_trigger` in the results, not as a 404 here.
export const cancelLrScheduleTrigger = async (
  runId: number,
  triggerId: string
): Promise<LrScheduleTriggerCancelAccepted> => {
  const response = await api.delete(
    `/training/runs/${runId}/lr-schedule/triggers/${encodeURIComponent(triggerId)}`);
  return response.data;
};

export interface DebugLatent {
  step: number;
  timestep: number;
  filename: string;
  path: string;
}

export interface DebugLatentsResponse {
  debug_latents: DebugLatent[];
}

export interface DebugLatentDatasetProvenance {
  sample_index: number;
  samples: Array<{
    dataset_id: number | null;
    dataset_name: string | null;
    dataset_unique_id: string | null;
    image_path?: string;
    source_kind: "dataset" | "danbooru" | "unknown";
  }>;
}

export interface DebugLatentVisualization {
  dataset_provenance?: DebugLatentDatasetProvenance | null;
  original_resolution?: { width: number; height: number } | null;
  native_frame_count?: number;
  frame_roles?: string[];
  frame_weights?: number[];
  native_model_time?: number;
  timestep_convention?: string;
  velocity_sign?: string;
  step: number;
  timestep: number;
  physical_input_sigma?: number;
  loss: number;
  display_resolution?: { width: number; height: number; space: "image" | "latent" } | null;
  partition_count?: number;
  partition_grid_size?: [number, number]; // latent W, H
  partition_regions?: { top: number; left: number; bottom: number; right: number }[];
  recon_loss?: number;  // Optional: may not exist in older debug data
  caption?: string;  // Processed caption used during training
  reference_image?: string;  // base64 thumbnail of reference image used in this training batch
  // SDXL micro-conditioning (crop-augmentation verification), item 0 of the debug batch
  original_size?: [number, number];   // (W, H) full original image
  crop_top_left?: [number, number];   // (left, top) crop point in original pixels
  target_size?: [number, number];     // (W, H) output bucket
  sdxl_time_ids?: number[];           // [oh, ow, ct, cl, th, tw]
  sdxl_time_ids_all?: number[][];     // per-item time_ids for the whole batch
  latents_image?: string;  // base64
  noisy_latents_image?: string;  // base64
  predicted_noise_image?: string;  // base64
  predicted_velocity_image?: string;
  predicted_latent_image?: string;  // base64
  uncond_predicted_latent_image?: string; // base64; computed guidance-loss null-prompt x0
  uncond_prediction_status?: "computed" | "not_selected";
  // Video archs (LTX-2.3, MiniMax-H3): the images above tile the clip's leading
  // decodable window along width, window_latent_frames frames wide.
  window_latent_frames?: number;
  clip_latent_frames?: number;
  // ACE-Step / MiniMax-H3 audio: latent channels vs time, no vocoder.
  latent_frames?: number;
  audio_sigma?: number;
  audio_present?: number;
  audio_latents_image?: string;  // base64
  audio_noisy_latents_image?: string;  // base64
  audio_predicted_velocity_image?: string;  // base64
  audio_actual_velocity_image?: string;  // base64
  audio_predicted_latent_image?: string;  // base64
  image_urls?: Partial<Record<
    | "latents_image"
    | "noisy_latents_image"
    | "predicted_noise_image"
    | "predicted_velocity_image"
    | "predicted_latent_image"
    | "uncond_predicted_latent_image"
    | "reference_image"
    | "audio_latents_image"
    | "audio_noisy_latents_image"
    | "audio_predicted_velocity_image"
    | "audio_actual_velocity_image"
    | "audio_predicted_latent_image",
    string
  >>;
  // Per-channel mean/std of every saved stream, keyed by tensor name.
  channel_stats?: Record<string, { mean: number[]; std: number[] }>;
}

export const getDebugLatents = async (
  runId: number,
  sinceStep?: number,
  signal?: AbortSignal,
): Promise<DebugLatentsResponse> => {
  const params = sinceStep === undefined ? {} : { since_step: sinceStep };
  const response = await api.get(`/training/runs/${runId}/debug-latents`, { params, signal });
  return response.data;
};

export const visualizeDebugLatent = async (
  runId: number,
  step: number,
  timestep?: number,
  signal?: AbortSignal,
): Promise<DebugLatentVisualization> => {
  const params = timestep !== undefined
    ? { timestep, include_images: false }
    : { include_images: false };
  const response = await api.get(
    `/training/runs/${runId}/debug-latents/${step}/visualize`, { params, signal });
  return response.data;
};


export interface TrainingPreset {
  id: number;
  name: string;
  description?: string;
  training_method: "lora" | "relora" | "full_finetune" | "controlnet";
  config: Record<string, any>;  // Training parameters (excluding dataset and model path)
  created_at: string;
  updated_at: string;
}

export interface TrainingPresetsResponse {
  presets: TrainingPreset[];
}

export interface TrainingPresetCreateRequest {
  name: string;
  description?: string;
  training_method: "lora" | "relora" | "full_finetune" | "controlnet";
  config: Record<string, any>;
}

export interface TrainingPresetUpdateRequest {
  name?: string;
  description?: string;
  config?: Record<string, any>;
}

export const listTrainingPresets = async (): Promise<TrainingPresetsResponse> => {
  const response = await api.get("/training/presets");
  return response.data;
};

export const getTrainingPreset = async (id: number): Promise<TrainingPreset> => {
  const response = await api.get(`/training/presets/${id}`);
  return response.data;
};

export const createTrainingPreset = async (data: TrainingPresetCreateRequest): Promise<TrainingPreset> => {
  const response = await api.post("/training/presets", data);
  return response.data;
};

export const updateTrainingPreset = async (id: number, data: TrainingPresetUpdateRequest): Promise<TrainingPreset> => {
  const response = await api.patch(`/training/presets/${id}`, data);
  return response.data;
};

export const deleteTrainingPreset = async (id: number): Promise<void> => {
  await api.delete(`/training/presets/${id}`);
};


export interface DatasetSourceItem {
  dataset_id: number;
  item_id: number;
  media_path: string;
  json_path: string;
  txt_path: string;
}

export interface DatasetAnnotations extends DatasetSourceItem {
  revision: string;
  tag_field: string;
  tags: string;
  json: { exists: boolean; content: string };
  txt: { exists: boolean; content: string };
}

export const resolveDatasetSourceItem = async (
  datasetId: number, datasetUniqueId: string, imagePath: string, signal?: AbortSignal,
): Promise<DatasetSourceItem> => (await api.get(`/datasets/${datasetId}/source-item`, {
  params: { dataset_unique_id: datasetUniqueId, image_path: imagePath }, signal,
})).data;

export const getDatasetAnnotations = async (
  datasetId: number, itemId: number, signal?: AbortSignal,
): Promise<DatasetAnnotations> => (await api.get(`/datasets/${datasetId}/items/${itemId}/annotations`, { signal })).data;

export const saveDatasetAnnotations = async (
  datasetId: number, itemId: number, data: { revision: string; format: "json" | "txt"; content: string },
): Promise<DatasetAnnotations> => (await api.put(`/datasets/${datasetId}/items/${itemId}/annotations`, data)).data;

export interface CaptionUpdateRequest {
  caption_type: string;
  content: string;
  tag_data?: Array<{ tag: string; category: string }>;
  caption_id?: number;
  source_field?: string | null;
  persist_sidecar?: boolean;
}

export const updateItemCaption = async (
  datasetId: number,
  itemId: number,
  data: CaptionUpdateRequest
): Promise<{ status: string; caption: DatasetCaptionData }> => {
  const response = await api.patch(`/datasets/${datasetId}/items/${itemId}/captions`, data);
  return response.data;
};


export interface ReferenceImagesResponse {
  status: string;
  item_id: number;
  reference_images: string[];
}

export const updateItemReferenceImages = async (
  itemId: number,
  referenceImages: string[]
): Promise<ReferenceImagesResponse> => {
  const response = await api.patch(`/datasets/items/${itemId}/reference-images`, {
    reference_images: referenceImages
  });
  return response.data;
};

export const addItemReferenceImage = async (
  itemId: number,
  imagePath: string
): Promise<ReferenceImagesResponse> => {
  const formData = new FormData();
  formData.append("image_path", imagePath);
  const response = await api.post(`/datasets/items/${itemId}/reference-images/add`, formData);
  return response.data;
};

export const removeItemReferenceImage = async (
  itemId: number,
  imagePath: string
): Promise<ReferenceImagesResponse> => {
  const response = await api.delete(`/datasets/items/${itemId}/reference-images`, {
    params: { image_path: imagePath }
  });
  return response.data;
};


export interface BatchTaggerRequest {
  item_ids: number[];
  selection?: DatasetBatchSelection;
  operation_id?: string;
  gen_threshold?: number;
  char_threshold?: number;
  thresholds?: Record<string, number>;
  model_version?: string;
  remove_below_threshold?: boolean;
  merge_with_existing?: boolean;
}

export interface BatchReorderTagsRequest {
  item_ids: number[];
  selection?: DatasetBatchSelection;
  category_order: string[];
  operation_id?: string;
}

export interface BatchReplaceTagRequest {
  item_ids: number[];
  selection?: DatasetBatchSelection;
  from_tag: string;
  to_tag: string;
  normalize_match?: boolean;
  operation_id?: string;
}

export interface DatasetBatchSelection {
  mode: "query";
  search?: string;
  tags?: string;
  excluded_ids: number[];
}

export interface BatchOperationResponse {
  status: string;
  processed_count: number;
  updated_count: number;
  skipped_count: number;
  failed_count: number;
  message: string;
  operation_id?: string;
}

export const batchTaggerInference = async (
  datasetId: number,
  request: BatchTaggerRequest
): Promise<BatchOperationResponse> => {
  const response = await api.post(`/datasets/${datasetId}/batch-tagger`, request);
  return response.data;
};

export const batchReorderTags = async (
  datasetId: number,
  request: BatchReorderTagsRequest
): Promise<BatchOperationResponse> => {
  const response = await api.post(`/datasets/${datasetId}/batch-reorder-tags`, request);
  return response.data;
};

export const batchReplaceTag = async (
  datasetId: number,
  request: BatchReplaceTagRequest
): Promise<BatchOperationResponse> => {
  const response = await api.post(`/datasets/${datasetId}/batch-replace-tag`, request);
  return response.data;
};

export const cancelBatchOperation = async (
  datasetId: number,
  operationId?: string
): Promise<{ message: string; cancelled_operations: number }> => {
  const response = await api.post(`/datasets/${datasetId}/batch-cancel`, undefined, {
    params: operationId ? { operation_id: operationId } : undefined,
  });
  return response.data;
};

export const backfillTagData = async (
  datasetId: number,
  operationId?: string
): Promise<BatchOperationResponse> => {
  const response = await api.post(`/datasets/${datasetId}/backfill-tag-data`, undefined, {
    params: operationId ? { operation_id: operationId } : undefined,
  });
  return response.data;
};

// Tag Dictionary Search API was removed - use tagSuggestions.ts instead



export interface ScanPreviewGroup {
  group_name: string;
  images: Array<{ path: string; role: string }>;
  captions: Array<{ path: string; suffix: string; detected_type: string; content_preview?: string }>;
}

export interface ScanPreviewResult {
  total_groups: number;
  total_images: number;
  total_captions: number;
  detected_suffixes: Record<string, { count: number; sample_types: string[] }>;
  structure_type: string;
  sample_groups: ScanPreviewGroup[];
  dataset_path?: string;
}

export const scanDatasetPreview = async (datasetId: number): Promise<ScanPreviewResult> => {
  const response = await api.post(`/datasets/${datasetId}/scan/preview`);
  return response.data;
};


export const debugVramInspection = async () => {
  const response = await api.get("/debug/vram");
  return response.data;
};

export const debugVramForceRelease = async () => {
  const response = await api.post("/debug/vram/release");
  return response.data;
};


export interface TaggerTrainingRun {
  run_id: string;
  run_name: string;
  status: "idle" | "pending" | "starting" | "running" | "completed" | "failed" | "stopped";
  progress: number;
  current_epoch: number;
  current_step: number;
  total_steps?: number | null;
  training_method: "full" | "lora";
  vision_encoder_path: string;
  dataset_configs: string[];
  config: Record<string, unknown>;
  num_tags: number;
  tag_vocabulary?: Record<string, unknown> | null;
  best_f1: number | null;
  best_threshold: number | null;
  threshold_f1_curve: Record<string, number> | null;
  latest_loss: number | null;
  head_checkpoint_path: string | null;
  lora_checkpoint_path: string | null;
  latest_checkpoint_path?: string | null;
  best_checkpoint_path?: string | null;
  inference_checkpoint_paths?: Array<{
    name: string;
    mode: "full_unmerged" | "lora" | "merged";
    path: string;
    vocabulary_path: string;
    requires_backbone: boolean;
  }>;
  error_message: string | null;
  status_message: string | null;
  created_at: string;
  updated_at: string;
  started_at?: string | null;        // when the very first run started
  last_resumed_at?: string | null;   // when this session resumed (null if no resume)
  completed_at?: string | null;
}

export interface TaggerDatasetConfig {
  dataset_id: number;
  caption_types?: string[];
}

export interface TaggerTrainingRunCreateRequest {
  architecture?: "siglip2" | "foveatag";
  fovea_overview_size?: number;
  fovea_local_size?: number;
  fovea_local_views?: number;
  fovea_feature_dim?: number;
  fovea_max_source_pixels?: number;
  fovea_seed?: number;
  fovea_learned_routing?: boolean;
  fovea_candidate_count?: number;
  fovea_random_count?: number;
  fovea_oracle_interval?: number;
  fovea_oracle_chunk_size?: number;
  fovea_router_weight?: number;
  run_name: string;
  training_method: "full" | "lora";
  vision_encoder_path: string;
  dataset_configs: TaggerDatasetConfig[];
  gpu_index?: number | null;  // Physical GPU index to run this training run on; null = backend default device
  lora_rank?: number;
  lora_alpha?: number;
  learning_rate?: number;
  head_lr_multiplier?: number;
  optimizer?: string;
  warmup_steps?: number;
  epochs?: number;
  batch_size?: number;
  num_workers?: number;
  num_workers_override?: number | null;
  tag_refresh_enable?: boolean;
  tag_refresh_interval_seconds?: number;
  save_every_n_steps?: number;
  save_every_n_epochs?: number;
  keep_last_n_checkpoints?: number;
  checkpoint_save_mode?: string;
  mixed_precision?: string;
  use_flash_attention?: boolean;
  gradient_checkpointing?: boolean;
  loss_function?: string;
  loss_gamma_neg?: number;
  loss_gamma_pos?: number;
  loss_gamma0?: number;
  loss_m0?: number;
  loss_rho?: number;
  loss_beta?: number;
  loss_label_weight?: string;
  val_split_mode?: string;
  val_split?: number;
  val_fixed_size?: number;
  validate_every?: number;
  save_best_only?: boolean;
  excluded_categories?: string[];
  ban_tags?: string;
  use_tag_aliases?: boolean;
  save_base_model?: boolean;
  // Loss masking strategy for Quality tags when a sample has at least one
  // quality tag. "intra_group" (default) masks group siblings; "cross_group"
  // trains all non-positive quality tags as negatives (legacy).
  quality_masking_mode?: "intra_group" | "cross_group";
  weight_decay?: number;
  loss_clip?: number;
  vocab_min_count?: number;
  // Resolve "Unknown" tag categories against the Gelbooru taglist supplement
  // (taglist_gel/) in addition to Danbooru. Danbooru takes precedence.
  vocab_use_gelbooru_categories?: boolean;
  cls_dim?: number;
  hidden_proj_dim?: number;
  init_head_from?: string;
  // LR matrix (conditional inference) — built once at training start when enabled.
  build_lr_matrix_on_start?: boolean;
  lr_top_anchors?: number;
  lr_top_targets?: number;
  lr_threshold?: number;
  lr_min_anchor_count?: number;
  // Pre-flight dataset drift check + optional rescan.  Modes:
  // "off" | "path" | "smart" | "force".  Legacy bool accepted.
  rescan_before_training?: "off" | "path" | "smart" | "force" | boolean;
  // Training-time F1 metrics
  train_f1_eval_every_n_steps?: number;
  train_f1_threshold_search_every_n_steps?: number;
  train_f1_initial_threshold?: number;
  train_f1_buffer_batches?: number;
  save_tag_metrics?: boolean;
  hard_rate_lo?: number;
  hard_rate_hi?: number;
  // Online Danbooru augmentation
  enable_danbooru_augmentation?: boolean;
  // Query mode (first-class collection mode)
  danbooru_query_enable?: boolean;
  danbooru_query_expand_enable?: boolean;
  danbooru_query_new_tag_min_count?: number;
  danbooru_query_resolve_top_k?: number;
  danbooru_query_max_expanded_tags?: number;
  danbooru_query_expand_categories?: number[];
  danbooru_query_resolve_interval?: number;
  // Per-tag per-epoch collection caps (0 = unlimited)
  danbooru_query_collect_per_epoch?: number;
  danbooru_new_tag_collect_per_epoch?: number;
  danbooru_low_f1_collect_per_epoch?: number;
  danbooru_tags?: string;
  danbooru_injection_interval?: number;
  danbooru_injection_batch_size_ratio?: number;
  danbooru_min_score?: number;
  danbooru_max_posts_per_query?: number;
  danbooru_api_interval?: number;
  danbooru_dl_speed_kbps?: number;
  danbooru_speed_check_enable?: boolean;
  danbooru_speed_degraded_kbps?: number;
  danbooru_speed_min_slow_streak?: number;
  danbooru_speed_min_slow_seconds?: number;
  danbooru_speed_cooldown_seconds?: number;
  danbooru_buffer_size?: number | null;
  danbooru_vocab_expand?: boolean;
  danbooru_new_tag_min_count?: number;
  danbooru_new_tag_min_count_by_cat?: Record<string, number>;
  danbooru_new_tag_lookback_days?: number;
  danbooru_new_tag_categories?: number[];
  danbooru_new_tag_survey_interval?: number;
  danbooru_max_dynamic_tags?: number;
  // Collection-path weights (weighted selection among available paths)
  danbooru_query_weight_static?: number;
  danbooru_query_weight_new_tag?: number;
  danbooru_query_weight_low_f1?: number;
  danbooru_query_weight_train_count?: number;
  // Low-F1 deficiency collection (existing vocab tags with low per-tag F1)
  danbooru_low_f1_enable?: boolean;
  danbooru_low_f1_threshold?: number;
  danbooru_low_f1_top_k?: number;
  danbooru_low_f1_min_posts?: number;
  // Train-count deficiency collection (exposure balancing)
  danbooru_train_count_enable?: boolean;
  danbooru_train_count_top_k?: number;
  danbooru_train_count_min_deficit_ratio?: number;
  danbooru_train_count_min_per_epoch?: number;
  danbooru_train_count_min_posts?: number;
  danbooru_train_count_collect_per_epoch?: number;
  // Score-based quality tag (label derived from post score)
  danbooru_quality_tag_enable?: boolean;
  danbooru_quality_tag_thresholds?: string;
  danbooru_quality_tag_attach_negative?: boolean;
  // Co-occurrence vocab discovery
  danbooru_cooc_expand_enable?: boolean;
  danbooru_cooc_min_count?: number;
  danbooru_cooc_categories?: number[];
  danbooru_query_weight_cooc?: number;
  danbooru_cooc_collect_per_epoch?: number;
  danbooru_cooc_order_random?: boolean;
}

export interface TaggerTrainingMetric {
  step: number;
  // 0 = initial run, 1+ = nth resume of the same run.  Used by the loss
  // chart to render each resume as its own colored curve.  Optional for
  // backward compatibility with old payloads (treat as 0 when missing).
  resume_seq?: number;
  epoch: number | null;
  loss: number | null;
  f1: number | null;
  train_f1?: number | null;
  threshold: number | null;
  learning_rate: number | null;
  // Macro precision/recall at the current threshold (null for old runs that pre-date this field)
  precision?: number | null;
  recall?: number | null;
  timestamp?: string;
}

export interface TaggerVocabularyPreview {
  num_tags: number;
  category_counts: Record<string, number>;
}

export const createTaggerTrainingRun = async (
  data: TaggerTrainingRunCreateRequest
): Promise<TaggerTrainingRun> => {
  const response = await api.post("/tagger-training/runs", data);
  return response.data;
};

export const updateTaggerTrainingRun = async (
  runId: string,
  data: TaggerTrainingRunCreateRequest
): Promise<TaggerTrainingRun> => {
  const response = await api.patch(`/tagger-training/runs/${runId}`, data);
  return response.data;
};

export const listTaggerTrainingRuns = async (): Promise<TaggerTrainingRun[]> => {
  const response = await api.get("/tagger-training/runs");
  return response.data;
};

export const getTaggerTrainingRun = async (runId: string): Promise<TaggerTrainingRun> => {
  const response = await api.get(`/tagger-training/runs/${runId}`);
  return response.data;
};

export const startTaggerTrainingRun = async (
  runId: string, options?: {continuous: boolean}
): Promise<{ message: string; run: TaggerTrainingRun }> => {
  const response = await api.post(`/tagger-training/runs/${runId}/start`, undefined, { params: options });
  return response.data;
};

export const editFoveaJointConfig = async (runId: string, updates: Record<string, number | boolean>): Promise<TaggerTrainingRun> =>
  (await api.patch(`/tagger-training/runs/${runId}/joint-config`, updates)).data;

export const stopTaggerTrainingRun = async (
  runId: string
): Promise<{ message: string; run: TaggerTrainingRun }> => {
  const response = await api.post(`/tagger-training/runs/${runId}/stop`);
  return response.data;
};

export const deleteTaggerTrainingRun = async (runId: string): Promise<void> => {
  await api.delete(`/tagger-training/runs/${runId}`);
};

// ---------------------------------------------------------------------------
// Style encoder training (/style-training/*)
// ---------------------------------------------------------------------------

export interface StyleEmbedResponse {
  embedding: number[];
  dim: number;
}

export const embedStyleImage = async (encoderPath: string, imageBase64: string): Promise<StyleEmbedResponse> =>
  (await api.post("/style/embed", { encoder_path: encoderPath, image_base64: imageBase64 })).data;

export const compareStyleImages = async (
  encoderPath: string, imageABase64: string, imageBBase64: string,
): Promise<{ cosine_similarity: number }> =>
  (await api.post("/style/similarity", {
    encoder_path: encoderPath, image_a_base64: imageABase64, image_b_base64: imageBBase64,
  })).data;

export interface StyleDatasetConfig {
  dataset_id: number;
  caption_types?: string[];  // empty / absent = every tags-format caption
}

// The trainer config minus dataset_configs; defaults from GET /schema/style-training-defaults.
export interface StyleTrainingConfig {
  vision_encoder_path: string;  // .safetensors path or HF repo id; "" = the vision_encoder_repo release
  vision_encoder_repo: string;
  training_method: "full" | "lora";
  lora_rank: number;
  lora_alpha: number;
  lora_dropout: number;
  attn_implementation: string;
  mixed_precision: "bf16" | "fp32";
  gradient_checkpointing: boolean;
  gpu_index: number | null;
  optimizer: "adamw" | "adamw8bit" | "lion8bit";
  learning_rate: number;
  head_lr_multiplier: number;
  weight_decay: number;
  warmup_steps: number;
  min_lr_ratio: number;
  max_grad_norm: number;
  epochs: number;
  num_workers: number;
  save_every_n_steps: number;
  keep_last_n_checkpoints: number;
  validate_every: number;
  log_every_n_steps: number;
  style_seed: number;
  style_split_seed: number;
  style_use_tag_aliases: boolean;
  style_use_gelbooru_categories: boolean;
  style_signature_tags: string[];
  style_non_copyright_tags: string[];
  style_val_artist_ratio: number;
  style_val_image_ratio: number;
  style_min_images_per_artist: number;
  style_danbooru_enable: boolean;
  style_danbooru_min_post_count: number;
  style_danbooru_order: "count_desc" | "random";
  style_danbooru_seed: number;
  style_danbooru_max_artists: number;
  style_danbooru_max_tag_pages: number;
  style_danbooru_max_posts_per_artist: number;
  style_danbooru_max_post_pages_per_artist: number;
  style_danbooru_api_interval: number;
  style_danbooru_dl_speed_kbps: number;
  style_artists_per_batch: number;
  style_images_per_artist: number;
  style_same_copyright_batch_ratio: number;
  style_artist_sampling_power: number;
  style_mask_ratio_min: number;
  style_mask_ratio_max: number;
  style_max_num_patches: number;
  style_temperature: number;
  style_view_positive_weight: number;
  style_positive_weight_min: number;
  style_hsic_tagger_path: string;
  style_hsic_weights: Record<"Character" | "Copyright" | "Rating" | "Quality", number>;
  style_feature_layers: number[];
  style_token_dim: number;
  style_pool_heads: number;
  style_projector_hidden_dim: number;
  style_embed_dim: number;
  style_val_max_items: number;
  style_val_batch_size: number;
  style_eval_chunk_size: number;
}

// Omitted config keys take the backend defaults; unknown keys are refused (422).
export interface StyleTrainingRunCreateRequest extends Partial<StyleTrainingConfig> {
  dataset_configs: StyleDatasetConfig[];
  run_name?: string | null;
  output_dir?: string | null;
}

// Only the given fields change; output_dir is fixed at creation.
export interface StyleTrainingRunUpdateRequest extends Partial<StyleTrainingConfig> {
  dataset_configs?: StyleDatasetConfig[];
  run_name?: string | null;
}

export type StyleTrainingStatus =
  | "pending" | "starting" | "running" | "stopping" | "completed" | "failed" | "stopped";

export interface StyleTrainingRun {
  id: number;
  run_id: string;
  run_name: string;
  status: StyleTrainingStatus;
  active: boolean;  // a trainer thread for this run is alive in the backend
  progress: number;
  current_epoch: number;
  total_epochs: number;
  current_step: number;
  total_steps: number | null;
  training_method: "full" | "lora";
  vision_encoder_path: string;
  vision_encoder_repo: string;
  dataset_configs: StyleDatasetConfig[];
  output_dir: string;
  config: StyleTrainingConfig & { dataset_configs: StyleDatasetConfig[] };
  index_hash: string | null;
  latest_loss: number | null;
  latest_lr: number | null;
  best_map_at_r: number | null;
  best_step: number | null;
  best_checkpoint_path: string | null;
  latest_checkpoint_path: string | null;
  resumed_from_step: number | null;
  last_resume_mode: "exact" | "epoch_boundary" | null;
  last_resumed_at: string | null;
  error_message: string | null;
  status_message: string | null;
  created_at: string | null;
  updated_at: string | null;
  started_at: string | null;
  completed_at: string | null;
}

export interface StyleTrainingWarning {
  message: string;
  timestamp: string;
  ignored?: Record<string, { saved: unknown; requested: unknown }>;
  filled_defaults?: string[];
}

export interface StyleTrainingRunDetail extends StyleTrainingRun {
  dataset_stats: Record<string, unknown> | null;
  warnings: StyleTrainingWarning[];
  detail_error: string | null;  // why the run's detail database could not be read
}

export interface StyleTrainingLifecycleResponse {
  message: "started" | "stop_requested" | "marked_stopped";
  run: StyleTrainingRun;
  filled_defaults?: string[];  // start only: keys the stored config lacked, filled from current defaults
}

export interface StyleTrainingRunUpdated extends StyleTrainingRun {
  filled_defaults: string[];
}

export interface StyleTrainingMetric {
  step: number;
  resume_seq: number;
  epoch: number | null;
  // Points with different index hashes were measured on different evaluation sets.
  index_hash: string | null;
  loss: number | null;
  supcon_loss: number | null;
  hsic_loss: number | null;
  hsic_components: Record<string, number> | null;
  learning_rate: number | null;
  grad_norm: number | null;
  epoch_loss: number | null;
  val_map_at_r: number | null;
  val_recall_at_1: number | null;
  val_recall_at_5: number | null;
  evaluation: Record<string, unknown> | null;
  timestamp: string | null;
}

export const createStyleTrainingRun = async (
  data: StyleTrainingRunCreateRequest
): Promise<StyleTrainingRun> => (await api.post("/style-training/runs", data)).data;

export const listStyleTrainingRuns = async (): Promise<StyleTrainingRun[]> =>
  (await api.get("/style-training/runs")).data;

export const getStyleTrainingRun = async (runId: string): Promise<StyleTrainingRunDetail> =>
  (await api.get(`/style-training/runs/${runId}`)).data;

export const updateStyleTrainingRun = async (
  runId: string,
  data: StyleTrainingRunUpdateRequest
): Promise<StyleTrainingRunUpdated> => (await api.patch(`/style-training/runs/${runId}`, data)).data;

export const deleteStyleTrainingRun = async (runId: string): Promise<{ deleted: string }> =>
  (await api.delete(`/style-training/runs/${runId}`)).data;

export const startStyleTrainingRun = async (runId: string): Promise<StyleTrainingLifecycleResponse> =>
  (await api.post(`/style-training/runs/${runId}/start`)).data;

export const stopStyleTrainingRun = async (runId: string): Promise<StyleTrainingLifecycleResponse> =>
  (await api.post(`/style-training/runs/${runId}/stop`)).data;

export const getStyleTrainingMetrics = async (
  runId: string,
  sinceStep?: number,
  maxPoints?: number,  // omitted = the backend default budget; 0 = no limit
): Promise<StyleTrainingMetric[]> => {
  const params: Record<string, number> = {};
  if (sinceStep !== undefined) params.since_step = sinceStep;
  if (maxPoints !== undefined) params.max_points = maxPoints;
  return (await api.get(`/style-training/runs/${runId}/metrics`, { params })).data;
};

export interface DanbooruRecentPost {
  post_id: number;
  tags: string[];
  tag_count: number;
  timestamp: number;
}

export interface DanbooruTopTag {
  tag: string;
  count: number;
}

export interface DanbooruAugmentationMetrics {
  enabled: boolean;
  total_collected?: number;
  total_injected_batches?: number;
  buffer_starvation_count?: number;
  buffer_capacity?: number;
  buffer_current?: number;
  unique_tags_seen?: number;
  dynamic_tags_count?: number;
  total_dynamic_collected?: number;
  dynamic_unique_tags_collected?: number;
  low_f1_tags_count?: number;
  low_f1_unavailable_count?: number;
  total_low_f1_collected?: number;
  low_f1_unique_tags_collected?: number;
  cooc_pending_count?: number;
  cooc_promoted_count?: number;
  total_cooc_proposed?: number;
  cooc_proposed_tags?: string[];
  cooc_active_count?: number;
  total_cooc_collected?: number;
  cooc_unique_tags_collected?: number;
  top_cooc_tags?: DanbooruTopTag[];
  top_tags?: DanbooruTopTag[];
  top_dynamic_tags?: DanbooruTopTag[];
  top_low_f1_tags?: DanbooruTopTag[];
  // Query mode (per-tag resolved collection + legacy per-string static)
  query_tags_count?: number;
  query_expanded_count?: number;
  total_query_collected?: number;
  query_unique_tags_collected?: number;
  top_query_tags?: DanbooruTopTag[];
  total_static_collected?: number;
  top_static_queries?: DanbooruTopTag[];
  // Train-count deficiency path (exposure balancing)
  train_count_tags_count?: number;
  train_count_unavailable_count?: number;
  total_train_count_collected?: number;
  train_count_unique_tags_collected?: number;
  top_train_count_tags?: DanbooruTopTag[];
  recent_posts?: DanbooruRecentPost[];
  // Download-speed safety (throttle/ban avoidance)
  dl_speed_check_enabled?: boolean;
  dl_speed_current_kbps?: number;
  dl_speed_avg_kbps?: number;
  dl_cooldown_active?: boolean;
  dl_cooldown_remaining_sec?: number;
  dl_slow_streak?: number;
  dl_cooldown_count?: number;
  dl_cooldown_reason?: string;
  error?: string;
}

export const getTaggerDanbooruMetrics = async (
  runId: string,
): Promise<DanbooruAugmentationMetrics> => {
  const response = await api.get(`/tagger-training/runs/${runId}/danbooru-metrics`);
  return response.data;
};

export const resumeTaggerDanbooru = async (runId: string): Promise<{ success: boolean }> => {
  const response = await api.post(`/tagger-training/runs/${runId}/danbooru/resume`);
  return response.data;
};

// Online Danbooru augmentation metrics for IMAGE-GENERATION training.
// No vocabulary expansion (open-vocab) — collection + interrupt-batch only.
export interface DanbooruImageAugRecentPost {
  post_id: number;
  tag_count: number;
  tags: string[];
  path?: string;  // "static" | "deficiency"
}

export interface DanbooruImageAugMetrics {
  enabled: boolean;
  total_collected?: number;
  total_injected_batches?: number;
  buffer_starvation_count?: number;
  buffer_capacity?: number;
  buffer_current?: number;
  unique_tags_seen?: number;
  static_collected?: number;
  deficiency_collected?: number;
  deficiency_query_count?: number;
  bucket_distribution?: Record<string, number>;
  top_tags?: DanbooruTopTag[];
  recent_posts?: DanbooruImageAugRecentPost[];
  // Download-speed safety (throttle/ban avoidance)
  dl_speed_check_enabled?: boolean;
  dl_speed_current_kbps?: number;
  dl_speed_avg_kbps?: number;
  dl_cooldown_active?: boolean;
  dl_cooldown_remaining_sec?: number;
  dl_slow_streak?: number;
  dl_cooldown_count?: number;
  dl_cooldown_reason?: string;
  error?: string;
}

export const getTrainingDanbooruMetrics = async (
  runId: number,
): Promise<DanbooruImageAugMetrics> => {
  const response = await api.get(`/training/runs/${runId}/danbooru-metrics`);
  return response.data;
};

export const resumeTrainingDanbooru = async (runId: number): Promise<{ success: boolean }> => {
  const response = await api.post(`/training/runs/${runId}/danbooru/resume`);
  return response.data;
};

export interface FoveaJointReviewRequest {
  source_run_id: string; output_dir: string; run_name?: string;
  batch_size?: number; workers?: number; epochs?: number; epoch_samples?: number;
  candidate_count?: number; selection_budget?: number; random_count?: number;
  oracle_interval?: number; oracle_chunk_size?: number; learning_rate?: number;
  weight_decay?: number; warmup_steps?: number; router_weight?: number;
  checkpoint_every_steps?: number; log_every?: number; review_steps?: number;
  external_flash?: boolean;
  save_tag_metrics?: boolean; train_f1_eval_every_n_steps?: number;
  train_f1_threshold_search_every_n_steps?: number; train_f1_initial_threshold?: number;
  train_f1_buffer_batches?: number;
}
export const createFoveaJointReview = async (request: FoveaJointReviewRequest): Promise<TaggerTrainingRun> =>
  (await api.post("/tagger-training/foveatag/joint-review", request)).data;

export interface TaggerDiagnosticSettings {
  enabled: boolean;
  interval_steps: number;
  focus_preview: boolean;
  threshold_mode: "training" | "global" | "per_tag";
  threshold: number;
  min_samples_for_per_tag: number;
  min_best_thr: number;
}
export interface TaggerDiagnosticStatus {
  settings: TaggerDiagnosticSettings;
  busy: boolean;
  error: string | null;
  attempts?: Array<{step: number; status: "scheduled" | "skipped"; reason: string | null}>;
  items: Array<{
    filename: string; mode: string; step: number; epoch: number;
    counts: Record<"TP" | "FP" | "FN" | "TN", number>;
    native_focus_used: boolean; focus_preview: boolean;
    prediction_origin?: string;
    tag_labels?: "vocabulary" | "anonymous";
    threshold_mode?: "training" | "global" | "per_tag";
    per_tag_threshold_count?: number;
    threshold_fallback_count?: number;
    snapshot_filename?: string | null;
    training_window?: {
      start_step: number; end_step: number; samples: number; batches: number; threshold: number;
      tp: number; fp: number; fn: number; known_negative: number;
      precision: number | null; recall: number | null; fp_rate: number | null; fp_per_image: number | null;
      scope: "training_annotations_pre_update";
    } | null;
  }>;
}
export const getTaggerDiagnostics = async (runId: string): Promise<TaggerDiagnosticStatus> =>
  (await api.get(`/tagger-training/runs/${runId}/diagnostics`)).data;
export const setTaggerDiagnostics = async (runId: string, settings: TaggerDiagnosticSettings): Promise<TaggerDiagnosticStatus> =>
  (await api.put(`/tagger-training/runs/${runId}/diagnostics`, settings)).data;
export const createTaggerDiagnostic = async (runId: string, filename?: string): Promise<TaggerDiagnosticStatus> =>
  (await api.post(`/tagger-training/runs/${runId}/diagnostics`, filename ? {filename} : undefined)).data;
export const taggerDiagnosticImageUrl = (runId: string, name: string): string =>
  `/api/v1/tagger-training/runs/${encodeURIComponent(runId)}/diagnostics/images/${encodeURIComponent(name)}`;
export const getTaggerDiagnosticImage = async (runId: string, name: string): Promise<Blob> =>
  (await api.get(`/tagger-training/runs/${encodeURIComponent(runId)}/diagnostics/images/${encodeURIComponent(name)}`, { responseType: "blob" })).data;

export const getTaggerTrainingMetrics = async (
  runId: string,
  sinceStep: number = 0,
  maxPoints: number = 2000,
): Promise<TaggerTrainingMetric[]> => {
  const params: Record<string, number> = { max_points: maxPoints };
  if (sinceStep > 0) params.since_step = sinceStep;
  const response = await api.get(`/tagger-training/runs/${runId}/metrics`, { params });
  return response.data;
};

export const getTaggerVocabularyPreview = async (
  datasetIds: number[],
  excludedCategories: string[] = [],
  banTags: string = "",
  useGelbooruCategories: boolean = true,
): Promise<TaggerVocabularyPreview> => {
  const params: Record<string, string> = { dataset_ids: datasetIds.join(",") };
  if (excludedCategories.length > 0) params.excluded_categories = excludedCategories.join(",");
  if (banTags.trim()) params.ban_tags = banTags;
  params.use_gelbooru_categories = String(useGelbooruCategories);
  const response = await api.get("/tagger-training/vocabulary-preview", { params });
  return response.data;
};


export interface DiTRewiringRegion {
  id: string; stream: string; parent: string | null;
  start_block: number; end_block: number; down_factor: [number, number];
  down: "avg_pool" | "rms_pool"; up: "bilinear" | "nearest"; align_corners: false;
  merge: "identity_delta_add"; position_policy: "coarse_integer" | "parent_average";
  grid_policy: "require_divisible"; delta_dtype: "float32";
}
export interface ResidualDiTRewiringSpec {
  schema_version: 1; method: "residual_delta_unet"; architecture: string;
  streams: { name: string; block_count: number }[];
  regions: DiTRewiringRegion[];
  base_config_sha256: string; block_layout_sha256: string;
  token_lift?: "anima_parent_2x2_v1";
  parent_grid?: { version: 1; method: "native_parent_v1"; source_stride: number; target_stride: number; dimensions?: 1 | 2 };
  preserve_output?: "gated_teacher_v1";
  detail_skip?: "identity" | "adaptive_parent_v1";
  phase_regions?: string[];
  multiscale_regions?: { region: string; width: number; coarse_scale?: number }[];
}
export interface HybridDiTRewiringSpec extends Omit<ResidualDiTRewiringSpec, "schema_version" | "method"> {
  schema_version: 2; method: "hybrid_unet_ssdit";
  stream_widths: Record<string, number>; module_layout_sha256: string;
  boundaries: { id: string; region: string; rank: number; kernel: 3 | 5; fusion?: "none" | "full_rank" }[];
  refiners: { id: string; stream: string; after_block: number; rank: number; kernel: 3 | 5 }[];
  skips: { id: string; stream: string; source_after: number; destination_before: number; rank: number; storage?: "gpu" | "cpu" | "recompute" }[];
}
export type DiTRewiringSpec = ResidualDiTRewiringSpec | HybridDiTRewiringSpec;
export interface DiTRewiringPlan {
  detail_skip_parameters?: number;
  preservation_parameters?: number;
  feature_fusion_workspace?: { id: string; region: string; stream: string; elements: number }[];
  hybrid_activation_layout?: {
    basis: "per_image_grid_per_batch_item";
    entries: { id: string; kind: "bypass" | "low_input" | "compressed_skip" | "encoder_replay_input" | "phase_initial_detail" | "phase_live_detail"; stream: string;
      elements: number; capture_block: number; capture_phase: "before" | "after"; release_before_block: number;
      training_storage?: "gpu" | "cpu" | "recompute"; recomputed_elements?: number }[];
    streams: { stream: string; peak_elements: number; peak_block: number; peak_phase: "before" | "after" }[];
  };
  hybrid_parameter_counts?: { scope: "learned_hybrid_modules"; added: number;
    modules: { id: string; kind: "boundary" | "refiner" | "skip"; count: number }[] };
  hybrid_convolution_halo?: Record<string, [number, number]>;
  levels: { id: string; depth: number; height: number; width: number; tokens: number }[];
  skip_edges: { region: string; stream: string; source: number; target: number; merge: string }[];
  blocks: { stream: string; index: number; depth: number; height: number; width: number; tokens: number }[];
}
export interface DiTRewiringTemporalGeometry {
  frame_rate: number; patch_size: number; preview_frames: number;
  grid_policy: "zero_token_tail_v1" | "zero_hidden_tail_v1" | "require_divisible";
}
export function temporalRewiringGrid(spec: DiTRewiringSpec, frames: number,
  geometry: DiTRewiringTemporalGeometry, baseConfigHash?: string): { native: number; padded: number } {
  if (!Number.isInteger(frames) || frames < 1) throw new Error("Preview frames must be a positive integer");
  const native = Math.ceil(frames / geometry.patch_size);
  if (geometry.grid_policy === "require_divisible" || (baseConfigHash && spec.base_config_sha256 !== baseConfigHash))
    return { native, padded: native };
  const factors = new Map<string, number>();
  const visiting = new Set<string>();
  const cumulative = (id: string): number => {
    const known = factors.get(id); if (known !== undefined) return known;
    const region = spec.regions.find(r => r.id === id);
    if (!region || visiting.has(id)) throw new Error("Invalid temporal region parent");
    visiting.add(id);
    const factor = region.down_factor[0] * (region.parent ? cumulative(region.parent) : 1);
    visiting.delete(id); factors.set(id, factor); return factor;
  };
  const gcd = (a: number, b: number): number => b ? gcd(b, a % b) : a;
  let alignment = 1;
  for (const region of spec.regions) {
    if (region.down_factor[1] !== 1) throw new Error("Audio regions shrink the time axis only");
    const factor = cumulative(region.id);
    if (!Number.isInteger(factor) || factor < 1) throw new Error("Invalid temporal downsample factor");
    alignment = alignment / gcd(alignment, factor) * factor;
  }
  if (spec.parent_grid) {
    const { source_stride: source, target_stride: target } = spec.parent_grid;
    const common = gcd(source, target);
    const up = target / common, down = source / common;
    alignment = down * alignment / gcd(up, down * alignment);
  }
  return { native, padded: Math.ceil(native / alignment) * alignment };
}
export interface DiTRewiringVideoGeometry {
  temporal_scale_factor: number | null; height_scale_factor: number; width_scale_factor: number;
  grid_policy: "independent_spatial_frames_v1" | "packed_target_spatial_frames_v1";
}
export interface DiTRewiringParameterCounts {
  scope: "native_dit" | "native_dit_with_topology"; source: "native_config_census" | "meta_module_census";
  total: number; shared: number; added: number;
  topology_parameters?: { hybrid: number; detail_skip: number; preservation?: number; phase_lift?: number; block_operators?: number };
  blocks: { stream: string; index: number; count: number }[];
}
export interface HybridInitializationRecord {
  schema_version: 1; method: "native_teacher_velocity";
  source_sha256: string; calibration_sha256: string; initialized_weights_sha256: string;
  origin_spec: HybridDiTRewiringSpec; sample_count: number; seed: number;
  phases: { kind: "data_noising" | "native_trajectory"; updates: number; learning_rate: number; skip_learning_rate_multiplier?: number }[];
  recipe?: { schema_version: 1; settings: HybridInitializationSettings & {
    resolution_sampling?: "round_robin_v1";
  } };
}
export interface HybridInitializationSettings {
  sample_count: number; holdout_count: number; resolution: number; seed: number;
  additional_resolutions?: number[];
  caption_type: string; teacher_steps: number; teacher_cfg: number;
  conditioning_dropout: number; clip_norm: number; optimizer: "adamw8bit" | "adamw";
  stochastic_rounding: boolean; weight_decay: number; attention_backend: "flash" | "native";
}
export interface HybridInitializationRequest extends HybridInitializationSettings {
  model_path: string; output_name: string; dataset_id: number;
  item_ids?: number[] | null; spec?: HybridDiTRewiringSpec | null;
  phases: HybridInitializationRecord["phases"];
}

export interface DepthInsertion { before: number; donor: number; count: number }
export interface BlockOperatorReplacement {
  block: number; kind: "packed_attention" | "cnn_attention" | "phase_cnn_attention"; factor?: number; rank?: number;
}
export interface MultiscaleRegion { region: string; width?: number; start_block?: number | null; end_block?: number | null }
export interface DepthPreviewRequest { model_path: string; remove: number[]; insert: DepthInsertion[]; replace?: BlockOperatorReplacement[]; phase_regions?: string[]; multiscale_regions?: MultiscaleRegion[] }
export interface DepthSettings {
  output_directory: string | null;
  remove: number[]; insert: DepthInsertion[]; replace: BlockOperatorReplacement[];
  phase_regions: string[];
  multiscale_regions: MultiscaleRegion[];
  keep_best: boolean; selection_interval: number;
  operator_linear: boolean;
  prompts: string[]; holdout_prompts: number;
  negative_prompt: string; seed: number; width: number; height: number; teacher_steps: number;
  cfg_scale: number; examples_per_prompt: number; max_cache_bytes: number;
  local_updates: number; global_updates: number; learning_rate: number; weight_decay: number;
  global_scope: "local" | "all";
  compensation: "neighbor" | "linear_fold" | "none";
  linear_rank: number; linear_ridge: number; linear_max_delta_norm: number; linear_tokens_per_example: number;
  linear_following: boolean;
  clip_norm: number; stochastic_rounding: boolean; precision: "fp32" | "bf16";
  max_relative_rms: number; student_rollouts: boolean; resume_prefix: string;
  resume_optimizer: string | null; resume_ema: string | null; resume_state: string | null; resume_reset_fitted: boolean;
}
export interface DepthConversionRequest extends DepthSettings { model_path: string; output_name: string }
export interface DepthPlan {
  architecture: string; source_count: number; target_count: number;
  removed: number[]; source_to_target: Record<string, number>;
  replaced?: BlockOperatorReplacement[]; target_operators?: BlockOperatorReplacement[];
  source_topology: DiTRewiringSpec | null; target_topology: DiTRewiringSpec | null;
  [key: string]: unknown;
}
export interface DepthConversionJob {
  state: "idle" | "queued" | "running" | "cancelling" | "completed" | "cancelled" | "failed";
  job_id?: string; model_path?: string; output_name?: string; stage?: string;
  completed?: number; total?: number; error?: string | null;
  result?: { model_path: string; artifact_directory: string; record: DepthPlan } | null;
}
export const getDepthConversionSchema = async (): Promise<{ architectures: string[]; operator_architectures: string[]; operator_defaults: { factor: number; rank: number }; phase_region_architectures: string[]; multiscale_architectures: string[]; multiscale_defaults: Omit<MultiscaleRegion, "region">; defaults: DepthSettings }> =>
  (await api.get("/schema/depth-conversion")).data;
export const previewDepthConversion = async (request: DepthPreviewRequest): Promise<DepthPlan> =>
  (await api.post("/models/depth/preview", request)).data;
export const getDepthConversionStatus = async (): Promise<DepthConversionJob> =>
  (await api.get("/models/depth/convert")).data;
export const startDepthConversion = async (request: DepthConversionRequest): Promise<DepthConversionJob> =>
  (await api.post("/models/depth/convert", request)).data;
export const cancelDepthConversion = async (id: string): Promise<DepthConversionJob> =>
  (await api.delete(`/models/depth/convert/${encodeURIComponent(id)}`)).data;
export interface HybridInitializationJob {
  state: "idle" | "queued" | "running" | "cancelling" | "completed" | "cancelled" | "failed";
  job_id?: string; model_path?: string; output_name?: string; stage?: string;
  completed?: number; total?: number; units?: string; loss?: number;
  error?: string | null; started_at?: number; finished_at?: number | null;
  result?: { model_path: string; initialization: HybridInitializationRecord } | null;
}
export const getHybridInitializationStatus = async (): Promise<HybridInitializationJob> =>
  (await api.get("/models/rewiring/initialize")).data;
export const startHybridInitialization = async (request: HybridInitializationRequest): Promise<HybridInitializationJob> =>
  (await api.post("/models/rewiring/initialize", request)).data;
export const cancelHybridInitialization = async (jobId: string): Promise<HybridInitializationJob> =>
  (await api.delete(`/models/rewiring/initialize/${encodeURIComponent(jobId)}`)).data;
export interface IrisGlobalSummaryInfo {
  parameters: number; storage_bytes: number; loaded_in_model: false; packed_output: boolean;
  metadata: {
    schema_version: 1; algorithm: "iris_rgb_partition_global"; channels: 3;
    patch_size: number; hidden_dim: number; rank: number; summary_tokens: number;
    injection: "main_patch_embedding"; coordinate_axes: ["height", "width"];
  };
}
export interface DiTRewiringModelInfo {
  resolved_model_path?: string;
  iris_partition_global?: IrisGlobalSummaryInfo | null;
  initialization?: HybridInitializationRecord | null;
  hybrid_default_spec?: HybridDiTRewiringSpec | null;
  hybrid_candidates?: { id: string; label: string; description: string; spec: HybridDiTRewiringSpec }[];
  ming_partition_global?: MingGlobalSummaryInfo | null;
  parameter_counts?: DiTRewiringParameterCounts | null;
  architecture: string; streams: DiTRewiringSpec["streams"];
  base_config_sha256: string; block_layout_sha256: string;
  topology: DiTRewiringSpec | null; topology_sha256: string | null; default_spec: DiTRewiringSpec | null;
  initial_spec: DiTRewiringSpec | null;
  latent_scale_factor: number; pixel_alignment: number;
  temporal_geometry?: DiTRewiringTemporalGeometry;
  video_geometry?: DiTRewiringVideoGeometry;
}
export const getDiTRewiringSchema = async (): Promise<{
  hybrid_defaults: { rank: number; kernel: 3 | 5; refiner_interval: number; skip_interval: number; skip_storage: "gpu" | "cpu" | "recompute"; boundary_fusion: "none" | "full_rank"; use_default_modules: boolean; multiscale_coarse_scale: number };
  region_defaults: { edge_blocks: number; down_factor: [number, number]; temporal_down_factor: [number, number]; detail_skip: "identity" | "adaptive_parent_v1"; native_preserve_output: "gated_teacher_v1" | null };
  presets: Record<string, unknown>; runtime_architectures: string[];
  initialization_defaults: HybridInitializationSettings & {
    phases: HybridInitializationRecord["phases"]; spec: null; item_ids: null;
  };
  initializer_architectures: string[];
}> => (await api.get("/schema/dit-rewiring")).data;
export interface RewiringTrainingResume { run_id: number; checkpoint: string | null }
export const inspectDiTRewiring = async (modelPath: string, signal?: AbortSignal,
  trainingResume?: RewiringTrainingResume): Promise<DiTRewiringModelInfo> =>
  (await api.post("/models/rewiring/inspect", { model_path: modelPath,
    ...(trainingResume ? { training_resume: trainingResume } : {}) }, { signal })).data;
export const previewDiTRewiring = async (spec: DiTRewiringSpec, tokenHeight: number, tokenWidth: number, signal?: AbortSignal):
  Promise<{ spec: DiTRewiringSpec; spec_sha256: string; plan: DiTRewiringPlan }> =>
  (await api.post("/models/rewiring/validate", { spec, token_height: tokenHeight, token_width: tokenWidth }, { signal })).data;

export const exportDiTRewiring = async (modelPath: string, outputName: string, spec: DiTRewiringSpec):
  Promise<{ model_path: string; spec_sha256: string }> =>
  (await api.post("/models/rewiring/export", { model_path: modelPath, output_name: outputName, spec })).data;

export const buildHybridDiTRewiring = async (spec: HybridDiTRewiringSpec):
  Promise<{ spec: HybridDiTRewiringSpec; spec_sha256: string }> =>
  (await api.post("/models/rewiring/hybrid/build", {
    base_spec: spec, stream_widths: spec.stream_widths,
    boundaries: spec.boundaries, refiners: spec.refiners, skips: spec.skips,
  })).data;

export const addHybridDiTRewiring = async (base: DiTRewiringSpec, streamWidths: Record<string, number>):
  Promise<{ spec: HybridDiTRewiringSpec; spec_sha256: string }> =>
  (await api.post("/models/rewiring/hybrid/build", {
    base_spec: base, stream_widths: streamWidths, boundaries: [], refiners: [], skips: [],
    use_default_modules: true,
  })).data;


export interface MingPromptSettings extends Omit<Qwen21PromptUpsampleSettings, "engine"> {
  engine: "lm_studio" | "ollama";
}
export interface MingPromptRequest extends Omit<MingPromptSettings, "enabled"> {
  prompt: string;
  mode: "t2i" | "i2i" | "layer";
  images: string[];
  width: number;
  height: number;
  layers: number;
  force_refresh?: boolean;
}
export const getMingPromptDefaults = async (): Promise<MingPromptSettings> =>
  (await api.get("/schema/ming-image-01-prompt-upsample-defaults")).data;
export const transformMingPrompt = async (request: MingPromptRequest, signal?: AbortSignal): Promise<Qwen21PromptUpsampleResponse> =>
  (await api.post("/prompt-assist/ming-image-01/transform", request, {
    signal, timeout: request.timeout_seconds * 1000 + 5000,
  })).data;
export const clearMingPromptCache = async (): Promise<number> =>
  (await api.post("/prompt-assist/ming-image-01/cache/clear")).data.deleted;


export interface IrisDownstreamParams {
  model_path: string;
  task: "depth" | "restoration";
  max_side: number;
  scale: number;
  color_fix: boolean;
  attention_type: string;
  input_short_side: number;
  input_long_side: number;
}

export const getIrisDownstreamDefaults = async (): Promise<Omit<IrisDownstreamParams, "model_path">> =>
  (await api.get("/schema/iris-downstream-defaults")).data;

export interface IrisDownstreamResponse {
  success: boolean;
  image: Pick<GeneratedImage, "id" | "filename" | "width" | "height">;
  actual_seed: number;
  depth_image_id: number | null;
  warnings: Array<{ code: string | null; message: string }>;
}

export const generateIrisDownstream = async (params: IrisDownstreamParams, image: File | string, requestOptions?: GenerationRequestOptions) => {
  const form = new FormData();
  if (typeof image === "string") {
    const response = await fetch(image);
    if (!response.ok) throw new Error("Iris input image is unavailable");
    form.append("image", await response.blob(), "input.png");
  } else form.append("image", image);
  for (const key of ["model_path", "task", "max_side", "scale", "color_fix", "attention_type", "input_short_side", "input_long_side"] as const) {
    form.append(key, String(params[key]));
  }
  return (await postGenerationRequest<IrisDownstreamResponse>("/generate/iris-downstream", form, undefined, requestOptions)).data;
};

export const irisDepthDownloadUrl = (imageId: number): string =>
  `${api.defaults.baseURL}/images/${imageId}/iris-depth`;
export interface TrainingCheckpointEntry {
  step: number;
  epoch: number;
  filename: string;
  path: string;
  file_size?: number | null;
  created_at?: string | null;
  evaluation?: { path: string; filename: string; weight_mode: "evaluation_x" } | null;
}

export const listTrainingCheckpoints = async (
  runId: number, signal?: AbortSignal,
): Promise<TrainingCheckpointEntry[]> => {
  const response = await api.get(`/training/runs/${runId}/checkpoints`, { signal });
  return response.data.checkpoints;
};


export interface MossDecoderRebindRequest {
  source_path: string;
  vae_path: string;
  output_directory: string;
}
export interface MossDecoderRebindJob {
  state: "idle" | "queued" | "running" | "cancelling" | "completed" | "cancelled" | "failed" | "unknown";
  job_id?: string;
  recovered?: boolean;
  request?: MossDecoderRebindRequest;
  phase?: string;
  current?: number;
  total?: number;
  path?: string;
  error?: string;
  report?: Record<string, unknown>;
}
export const getMossDecoderRebindStatus = async (signal?: AbortSignal): Promise<MossDecoderRebindJob> =>
  (await api.get("/models/moss-image/vae-decoder/rebind", { signal })).data;
export const startMossDecoderRebind = async (request: MossDecoderRebindRequest): Promise<MossDecoderRebindJob> =>
  (await api.post("/models/moss-image/vae-decoder/rebind", request)).data;
export const cancelMossDecoderRebind = async (id: string): Promise<MossDecoderRebindJob> =>
  (await api.delete(`/models/moss-image/vae-decoder/rebind/${encodeURIComponent(id)}`)).data;


export interface MossDecoderAdapterRebindRequest {
  source_path: string;
  target_path: string;
  adapter_path: string;
  output_directory: string;
}
export type MossDecoderAdapterRebindJob = Omit<MossDecoderRebindJob, "request"> & {
  request?: MossDecoderAdapterRebindRequest;
};
export const getMossDecoderAdapterRebindStatus = async (signal?: AbortSignal): Promise<MossDecoderAdapterRebindJob> =>
  (await api.get("/models/moss-image/vae-decoder/rebind-adapter", { signal })).data;
export const startMossDecoderAdapterRebind = async (request: MossDecoderAdapterRebindRequest): Promise<MossDecoderAdapterRebindJob> =>
  (await api.post("/models/moss-image/vae-decoder/rebind-adapter", request)).data;
export const cancelMossDecoderAdapterRebind = async (id: string): Promise<MossDecoderAdapterRebindJob> =>
  (await api.delete(`/models/moss-image/vae-decoder/rebind-adapter/${encodeURIComponent(id)}`)).data;


export interface MossMaterializationRequest {
  checkpoint: string | null;
  cpu_threads: number;
}
export type MossMaterializationStatus = MossNativeIOStatus;
export const fetchMossMaterializationDefaults = async (): Promise<MossMaterializationRequest> =>
  (await api.get("/schema/moss-materialization-defaults")).data;
export const getMossMaterializationStatus = async (id: number): Promise<MossMaterializationStatus> =>
  (await api.get(`/training/runs/${id}/materialize`)).data;
export const startMossMaterialization = async (id: number, request: MossMaterializationRequest): Promise<MossMaterializationStatus> =>
  (await api.post(`/training/runs/${id}/materialize`, request)).data;
export const cancelMossMaterialization = async (id: number, jobId: string): Promise<MossMaterializationStatus> =>
  (await api.post(`/training/runs/${id}/materialize/cancel`, { job_id: jobId })).data;

export interface GuidancePreviewPoint {sigma: number; dt: number; cfg: number; limit_window: boolean; guidance_off: boolean}
export const previewGuidance = async (params: Partial<GenerationParams>, signal?: AbortSignal): Promise<{points: GuidancePreviewPoint[]; schedule_type?: string; effective_shift?: number}> =>
  (await api.post("/schema/guidance-preview", params, {signal})).data;
