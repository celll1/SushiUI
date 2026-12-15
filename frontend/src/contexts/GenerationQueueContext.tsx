"use client";

import { createContext, useContext, useState, useCallback, ReactNode, useEffect, useRef } from "react";
import { useAuth } from "@/contexts/AuthContext";
import { useStartup } from "@/contexts/StartupContext";
import { captureQueueIdentity, cloneQueueConfig, type GenerationModelIdentity, type GenerationRequestOptions } from "@/utils/generationIdentity";
import { resolveSparseAttention } from "@/utils/attentionSettings";
import { getGenerationStatus, getImage, GenerationParams, IrisDownstreamParams, Img2ImgParams, Img2TxtParams, InpaintParams, InpaintVideoParams, OutpaintParams, OutpaintVideoParams, OutpaintAudioParams, UpscaleParams, Txt2VidParams, Img2VidParams, Ref2VidParams, MiniMaxH3References, Txt2AudParams, Aud2AudParams } from "@/utils/api";
// Type-only (videoChain.ts imports QueueItem from here the same way), so this
// mutual reference is erased at compile time and creates no runtime cycle.
import type { MingImageResultGroup, Img2TxtResponse } from "@/utils/api";
import type { ChainDriftPause } from "@/utils/videoChain";
import { CFGMetrics, wsClient, type GenerationLifecycleEvent, type GenerationOrigin } from "@/utils/websocket";
import {
  applyExternalProgress, attributeGeneration, backendGenerationPanel, externalForServer, externalGenerationsFromStatus,
  externalMediaResult, finishExternalGeneration, generationKey, progressBelongsToItem, serverChanged,
  startExternalGeneration, typeToPanel,
  type ExternalGeneration, type ExternalResultRecord,
} from "@/utils/externalGenerations";

export { typeToPanel };

export type GenerationPanelId = "txt2img" | "img2img" | "img2txt" | "inpaint" | "outpaint" | "upscale" | "iris_downstream";

export function queueItemBelongsToPanel(
  item: QueueItem | null,
  panel: GenerationPanelId,
): item is QueueItem {
  return item !== null && (item.panel ?? typeToPanel(item.type)) === panel;
}

/** A run that ended badly. Only the owning panel can honour
 *  `restore_image_on_cancel` (it holds the image that was on screen), and the
 *  dispatcher is the only place that can tell a user cancel from a failure. */
export interface GenerationFailureSnapshot {
  panel: GenerationPanelId;
  itemId: string;
  cancelled: boolean;
  revision: number;
}

/** One finished media result, for the shared top-right strip (FloatingGallery). */
export interface GenerationResultFeedEntry {
  label?: string;
  groupId?: string;
  id: number;
  url: string;
  kind: "image" | "video" | "audio";
  playbackUrl?: string;
  /** Gallery row of the result, when the server saved one. */
  galleryId?: number | null;
  timestamp: number;
}

const RESULT_FEED_LIMIT = 200;
const OWN_REQUEST_ID_LIMIT = 256;
const ENDED_GENERATION_LIMIT = 64;
const EXTERNAL_FAILURE_LIMIT = 20;
const EXTERNAL_RECONCILE_MS = 10_000;

/** A generation this tab did not start that ended with an error. */
export interface ExternalGenerationFailure {
  key: string;
  generationType: string;
  panel: GenerationPanelId | null;
  error: string;
  at: number;
}

function rememberBounded<T>(set: Set<T>, value: T, limit: number): void {
  set.add(value);
  if (set.size > limit) set.delete(set.values().next().value as T);
}

export interface GenerationProgressSnapshot {
  itemId: string;
  step: number;
  totalSteps: number;
  message: string;
  previewImage?: string;
  cfgMetrics?: CFGMetrics;
  subProgress?: number;
  partitionActual?: unknown;
}

interface GenerationResultBase {
  panel: GenerationPanelId;
  revision: number;
}

export interface MediaGenerationResultSnapshot extends GenerationResultBase {
  imageGroups?: MingImageResultGroup[];
  kind: "image" | "video" | "audio";
  url: string;
  playbackUrl?: string;
  galleryId?: number | null;
  info?: Record<string, number | string | undefined> | null;
  seed?: number | null;
  ancestralSeed?: number | null;
  params?: unknown;
  // Backend warnings for this result; the panel renders them next to it, so
  // they have to survive the panel being unmounted while the run finishes.
  warnings?: string[];
  // The server kept no gallery record for this result (a skip_gallery or
  // latent-only intermediate loop step), so a session gallery must not list it
  // -- it would show now and vanish on refresh.
  ephemeral?: boolean;
  // A main generation's TIPO expansion, for a panel that writes it back into its prompt box.
  tipo?: { source: string; textbox: string; prompt: string };
}

export interface TextGenerationResultSnapshot extends GenerationResultBase {
  kind: "text";
  rawText: string;
  structured: { caption?: string; tags?: string[] } | null;
  parseWarning: string | null;
  effectiveInstruction: string;
  promptTemplateVersion: number;
  task: Img2TxtParams["task"];
  seed: number;
  model: Img2TxtResponse["model"];
  timing: { preprocess_seconds: number; generation_seconds: number };
  params: Img2TxtParams;
  warnings?: string[];
}

export type GenerationResultSnapshot = MediaGenerationResultSnapshot | TextGenerationResultSnapshot;
type GenerationResultDraft =
  | Omit<MediaGenerationResultSnapshot, "revision">
  | Omit<TextGenerationResultSnapshot, "revision">;

/** The subset of a `LoopGenerationStep` that is read when the PREVIOUS step
 *  finishes, frozen onto the step's own queue item at enqueue time. Reading it
 *  live from `loopGenerationConfig` would (a) be unavailable to a dispatcher
 *  that is not the enqueuing panel and (b) let an edit made mid-run retarget a
 *  loop that is already in flight. */
export interface LoopStepFrozenConfig {
  dimensionMultiples?: {width: number; height: number};
  sizeMode: "absolute" | "scale";
  scale?: number;
  useMainControlNets: boolean;
  controlnets: Array<{ useLoopImage: boolean; [key: string]: unknown }>;
}

export interface QueueItem {
  id: string;
  // The panel that enqueued this item, and therefore the one that renders its
  // progress and its result. Set at enqueue because the dispatcher is global
  // and several types (ref2vid, chain_vid) have more than one possible origin.
  panel?: GenerationPanelId;
  type: "iris_downstream" | "txt2img" | "img2img" | "img2txt" | "inpaint" | "inpaint_vid" | "outpaint" | "outpaint_vid" | "outpaint_aud" | "upscale" | "txt2vid" | "img2vid" | "ref2vid" | "txt2aud" | "aud2aud" | "chain_vid";
  params: IrisDownstreamParams | GenerationParams | Img2ImgParams | Img2TxtParams | InpaintParams | InpaintVideoParams | OutpaintParams | OutpaintVideoParams | OutpaintAudioParams | UpscaleParams | Txt2VidParams | Img2VidParams | Ref2VidParams | Txt2AudParams | Aud2AudParams;
  // Identity captured with the request. Img2txt refuses to silently run a
  // queued instruction against a different checkpoint after a model swap.
  modelIdentity?: { type: string; source: string };
  generationIdentity?: GenerationModelIdentity;
  dispatchOptions?: GenerationRequestOptions;
  // Refreshed at dispatch; architecture-specific processors decide whether to keep weights.
  hasNextQueuedItem?: boolean;
  inputImage?: string; // For img2img, inpaint, and outpaint
  // Server-cached latent to chain from instead of an image (loop-generation
  // decodeMode "final-only" latent passthrough; img2img only — set by the
  // previous step's response.latent_id when its loop_decode was "none").
  inputLatentId?: string;
  inputAudio?: File; // For aud2aud / outpaint_aud (reference clip; a File, unlike inputImage's base64 string)
  inputVideo?: File | string; // For outpaint_vid / inpaint_vid: the clip File, or the URL of a sent original fetched at generation time (never base64)
  // For inpaint_vid spatial mask timelines: the manifest stays in params and
  // the referenced PNG files ride on the queued item by stable id.
  spatialMaskFiles?: Array<{ id: string; file: File }>;
  // For outpaint_vid BRIDGE placement only: the second clip, preserved at the
  // END of the timeline, with the generated span between the two. Only an
  // architecture whose video_constraints.outpaint_placements contains "bridge"
  // (MiniMax-H3, which conditions on boundary frames and can anchor both ends
  // of a gap) accepts it; the backend refuses it on any other.
  bridgeVideo?: File;
  // For ref2vid (MiniMax-H3 ref2va) and inpaint_vid (MiniMax-H3 ref2va only)
  // the reference uploads, IN THE ORDER THE MODEL READS THEM. They ride on
  // the item -- like inputAudio/inputVideo, and unlike inputImage's base64
  // string -- so a queued request keeps the references it was built with
  // even after the panel's inputs change. On inpaint_vid this is set only
  // when the loaded transformer was a confirmed ref2va checkpoint at
  // enqueue time (InpaintPanel's isH3Ref2VaInpaint); fl2va and hybrid never
  // populate it.
  references?: MiniMaxH3References;
  // For outpaint_vid (MiniMax-H3 ref2va, extend_forward only): optional
  // image references on top of the automatic source-clip video reference.
  // Images only -- this endpoint has no reference_videos/reference_audios
  // field, so this is a plain File[] rather than MiniMaxH3References.
  referenceImages?: File[];
  maskImage?: string; // For inpaint only
  // Opt-in video-length chaining (Txt2Img/Img2Img "chain_vid" loop steps,
  // videoChain.ts): the overall clip length this chain is working toward, and
  // the accumulated frame count the PREVIOUS segment in the chain actually
  // reported (not the planned value -- this is what a "did this segment make
  // forward progress" check compares the segment's own reported frame count
  // against). Present on every item of a chain (main segment + chain_vid
  // steps) once video-length chaining has claimed the loop group; absent on
  // every other queue item.
  chainTargetFrames?: number;
  chainPreviousFrames?: number;
  // The per-segment length the chain was built with (chain_segment_frames at
  // enqueue time; see api.ts's chainSegmentCap). Persisted on the item, not
  // re-read from panel state, because `advanceVideoChain` (videoChain.ts)
  // computes each continuation's `total_frames` well after enqueue -- a chain
  // already enqueued is frozen at enqueue time and must not be retargeted by
  // a later change to the panel's segment-length control.
  chainSegmentFrames?: number | null;
  // Chain Manifest provenance for a segment planned by POST /video-chain/plan:
  // the chain the segment belongs to, the hash of the plan it was compiled
  // from, and which manifest segment this item is (0 = the main item, so a
  // `chain_vid` step at loopStepIndex n is segment n+1). Absent on a chain run
  // without a manifest (legacy repeat) and on every non-chain item.
  chainManifestId?: string;
  chainPlanHash?: string;
  chainSegmentIndex?: number;
  // Design §4.1 (scratchpad/video_chain_context_design.md): the manifest's
  // planned accumulated frame count at the END of THIS item's own segment
  // (`VideoChainSegment.owned_end_frame` for `chainSegmentIndex`), and the
  // drift tolerance the manifest was planned with
  // (`VideoChainManifest.chain_drift_tolerance_frames`, itself sourced from
  // `backend/api/param_defaults.py`'s `VIDEO_CHAIN_DEFAULTS`). Both frozen at
  // enqueue time, same as every other chain field on this item. Present only
  // when this chain has a manifest (absent in legacy-repeat mode, where §4.1
  // does not apply because there is no per-segment plan to drift from).
  // `advanceVideoChain` (videoChain.ts) compares this against the segment's
  // ACTUAL reported accumulated frame count when it finishes, before feeding
  // the next continuation.
  chainPlannedAccumulatedFrames?: number;
  chainDriftToleranceFrames?: number;
  // Design §7.2c: the frames THIS item's own segment was planned to add
  // (`owned_end_frame - owned_start_frame`). Set only for a `shot_aligned`
  // manifest, whose per-segment lengths vary and therefore cannot be re-derived
  // from `chainSegmentFrames`; `advanceVideoChain` rebases it onto the previous
  // segment's actual length. Absent for every fixed-length and legacy chain,
  // which is how that path keeps its existing arithmetic.
  chainPlannedNewOutputFrames?: number;
  // The |actual - planned| drift measured when THIS item's own segment
  // finished, recorded (never used to gate anything) once the chain
  // continues past it within tolerance -- design §4.1 "許容内: そのまま続行
  // し、drift 値を記録する". Undefined if this item's segment had no manifest
  // to drift from, or has not finished yet.
  chainLastDriftFrames?: number;
  status: "pending" | "generating" | "completed" | "failed";
  // Non-modal failure detail shown in the queue.
  error?: string;
  addedAt: number;
  prompt: string; // For display purposes
  loopGroupId?: string; // ID to group loop steps together
  loopStepIndex?: number; // Index of this step in the loop sequence
  isLoopStep?: boolean; // Whether this is a loop step (vs main generation)
  // Generate with the in-training model (training-preview). Captured per item at enqueue
  // time so loop steps (which may be processed by a different panel whose own
  // "use training model" checkbox is off) keep the base generation's choice.
  useTrainingModel?: boolean;
  trainingRunId?: number;
  // Set when the panel writes TIPO's expansion back: the prompt TIPO expanded and the box
  // text at enqueue time (an edited box is left alone).
  tipoWriteBack?: { source: string; textbox: string };
  // Whether a training preview is persisted to the gallery. Frozen per item for
  // the same reason as useTrainingModel.
  savePreviewToGallery?: boolean;
  // This loop step's own config, read when its PREDECESSOR finishes.
  loopStepConfig?: LoopStepFrozenConfig;
  startTime?: number; // When generation started (for timing)
  endTime?: number; // When generation completed (for timing)
}

interface GenerationQueueContextType {
  queue: QueueItem[];
  currentItem: QueueItem | null;
  addToQueue: (item: Omit<QueueItem, "id" | "status" | "addedAt">) => void;
  removeFromQueue: (id: string) => void;
  updateQueueItem: (id: string, updates: Partial<QueueItem>) => void;
  updateQueueItemByLoop: (loopGroupId: string, loopStepIndex: number, updates: Partial<QueueItem> | ((item: QueueItem) => Partial<QueueItem>)) => void;
  // Synchronous read of a loop group off the queue ref, so a dispatcher can
  // consult the steps still ahead of it without depending on a rendered copy.
  getLoopGroupItems: (loopGroupId: string) => QueueItem[];
  cancelLoopGroup: (loopGroupId: string) => void;
  cancelRelatedItems: (itemId: string) => void;
  startNextInQueue: (allowed?: readonly QueueItem["type"][] | ((item: QueueItem) => boolean)) => QueueItem | null;
  completeCurrentItem: () => void;
  failCurrentItem: (error?: string) => void;
  clearQueue: () => void;
  generateForever: boolean;
  setGenerateForever: (enabled: boolean) => void;
  progressSnapshot: GenerationProgressSnapshot | null;
  completedResults: Partial<Record<GenerationPanelId, GenerationResultSnapshot>>;
  publishCompletedResult: (result: GenerationResultDraft) => void;
  // Every finished media result in order, for the page-level FloatingGallery strip.
  // Bounded; the strip trims further to its own configured maximum.
  resultFeed: GenerationResultFeedEntry[];
  appendResult: (entry: Omit<GenerationResultFeedEntry, "id" | "timestamp">) => void;
  lastFailure: GenerationFailureSnapshot | null;
  publishFailure: (failure: Omit<GenerationFailureSnapshot, "revision">) => void;
  // Video-chain drift pause (videoChain.ts design §4.1). Held HERE, not in the
  // panel that raised it: panels are mounted exclusively per tab, so a
  // panel-local pause would be destroyed (dialog and already-fetched clip with
  // it) by a tab switch while the queue kept the unpatched item pending.
  // `startNextInQueue` refusing to dispatch the paused group is what actually
  // holds the chain; the processor's auto-start effect only mirrors it.
  chainPause: ChainDriftPause | null;
  pauseChain: (pause: ChainDriftPause) => void;
  clearChainPause: () => void;
  // Why a video chain stopped short, for the panels to display. Queue-side for
  // the same reason as chainPause: the chain outlives any one panel's mount.
  chainStoppedMessage: string | null;
  setChainStoppedMessage: (message: string | null) => void;
  // Generations this tab did not start (REST clients, other tabs), told apart
  // by client_request_id; see utils/externalGenerations.ts.
  externalGenerations: ExternalGeneration[];
  externalFailures: ExternalGenerationFailure[];
  dismissExternalFailure: (key: string) => void;
  // A request id this tab sends outside the queue (Studio), so its generation is not shown as external.
  registerOwnRequestId: (id: string) => void;
}

const GenerationQueueContext = createContext<GenerationQueueContextType | undefined>(undefined);

export function GenerationQueueProvider({ children }: { children: ReactNode }) {
  const { isAuthenticated, isAuthEnabled, isLoading: authLoading } = useAuth();
  const canSync = !authLoading && (!isAuthEnabled || isAuthenticated);
  const { modelInfo } = useStartup();
  const modelInfoRef = useRef(modelInfo);
  modelInfoRef.current = modelInfo;
  const [queue, setQueue] = useState<QueueItem[]>([]);
  const [currentItem, setCurrentItem] = useState<QueueItem | null>(null);
  const [generateForever, setGenerateForever] = useState<boolean>(false);
  const [progressSnapshot, setProgressSnapshot] = useState<GenerationProgressSnapshot | null>(null);
  const [completedResults, setCompletedResults] = useState<Partial<Record<GenerationPanelId, GenerationResultSnapshot>>>({});
  const [resultFeed, setResultFeed] = useState<GenerationResultFeedEntry[]>([]);
  const [lastFailure, setLastFailure] = useState<GenerationFailureSnapshot | null>(null);
  const [chainPause, setChainPause] = useState<ChainDriftPause | null>(null);
  const [chainStoppedMessage, setChainStoppedMessage] = useState<string | null>(null);
  const [externalGenerations, setExternalGenerations] = useState<ExternalGeneration[]>([]);
  const [externalFailures, setExternalFailures] = useState<ExternalGenerationFailure[]>([]);
  // Every queue item id this tab dispatched, i.e. every X-SushiUI-Client-Request-Id it sent.
  const ownRequestIdsRef = useRef<Set<string>>(new Set());
  // Ended generations (generationKey), so a status read that raced their end event cannot revive them.
  const endedGenerationKeysRef = useRef<Set<string>>(new Set());
  const serverIdRef = useRef<string | null>(null);

  const queueRef = useRef<QueueItem[]>(queue);
  const currentItemRef = useRef<QueueItem | null>(currentItem);
  // Written synchronously by pauseChain/clearChainPause so a pause raised in
  // the same React batch as completeCurrentItem() is already visible to the
  // startNextInQueue that batch's re-render triggers.
  const chainPauseRef = useRef<ChainDriftPause | null>(chainPause);

  // Synchronously update refs whenever state changes
  queueRef.current = queue;
  currentItemRef.current = currentItem;

  const pauseChain = useCallback((pause: ChainDriftPause) => {
    chainPauseRef.current = pause;
    setChainPause(pause);
  }, []);

  const clearChainPause = useCallback(() => {
    chainPauseRef.current = null;
    setChainPause(null);
  }, []);

  // Generation ids restart with the backend process: forget what was tracked under an earlier one.
  const adoptServer = useCallback((serverId: string | null | undefined) => {
    if (!serverChanged(serverIdRef.current, serverId)) return;
    serverIdRef.current = serverId!;
    endedGenerationKeysRef.current.clear();
    setExternalGenerations((previous) => externalForServer(previous, serverId!));
  }, []);

  useEffect(() => {
    const handleProgress = (
      step: number,
      totalSteps: number,
      message: string,
      previewImage?: string,
      cfgMetrics?: CFGMetrics,
      subProgress?: number,
      partitionActual?: unknown,
      origin?: GenerationOrigin,
    ) => {
      if (origin) adoptServer(origin.serverId);
      if (origin && attributeGeneration(origin, ownRequestIdsRef.current) === "external") {
        if (!endedGenerationKeysRef.current.has(generationKey(origin))) {
          setExternalGenerations((previous) => applyExternalProgress(
            previous, origin, { step, totalSteps, message, previewImage, subProgress }, Date.now()));
        }
        return;
      }
      const item = currentItemRef.current;
      if (!item || !progressBelongsToItem(origin, item.id)) return;
      setProgressSnapshot((previous) => ({
        itemId: item.id,
        step,
        totalSteps,
        message: message || "",
        previewImage: previewImage || (previous?.itemId === item.id ? previous.previewImage : undefined),
        cfgMetrics,
        subProgress,
        partitionActual: partitionActual !== undefined ? partitionActual
          : previous?.itemId === item.id ? previous.partitionActual : undefined,
      }));
    };

    if (!canSync) return;
    wsClient.connect();
    wsClient.subscribe(handleProgress);
    return () => wsClient.unsubscribe(handleProgress);
  }, [adoptServer, canSync]);

  const appendResultRef = useRef<(entry: Omit<GenerationResultFeedEntry, "id" | "timestamp">) => void>();
  const publishCompletedResultRef = useRef<(result: GenerationResultDraft) => void>();
  const resyncRef = useRef<() => void>();

  useEffect(() => {
    let disposed = false;
    // The entry stays until the result is published, so the panel learns both in one render.
    const publishExternalResult = async (
      event: Extract<GenerationLifecycleEvent, { type: "generation_completed" }>,
      origin: GenerationOrigin,
      panel: GenerationPanelId | null,
    ) => {
      let record: ExternalResultRecord | null = null;
      if (typeof event.result.image_id === "number") {
        try {
          record = await getImage(event.result.image_id);
        } catch (error) {
          console.warn("[QueueContext] Could not fetch the external generation's gallery record:", error);
        }
      }
      if (disposed) return;
      setExternalGenerations((previous) => finishExternalGeneration(previous, origin));
      const media = externalMediaResult(event, record);
      if (!media) return;
      appendResultRef.current?.({ url: media.url, kind: media.kind, playbackUrl: media.playbackUrl, galleryId: media.galleryId });
      if (!panel || panel === "img2txt" || queueItemBelongsToPanel(currentItemRef.current, panel)) return;
      const info = event.generation_type === "iris_depth" && typeof event.result.image_id === "number"
        ? { ...media.info, depthImageId: event.result.image_id } : media.info;
      publishCompletedResultRef.current?.({
        panel, kind: media.kind, url: media.url, playbackUrl: media.playbackUrl, galleryId: media.galleryId, info,
        seed: media.seed, ancestralSeed: media.ancestralSeed, params: media.params, ephemeral: media.ephemeral,
        warnings: (event.warnings ?? []).map((warning) => warning.message).filter(Boolean),
      });
    };

    const handleGenerationEvent = (event: GenerationLifecycleEvent) => {
      const origin: GenerationOrigin = {
        serverId: event.server_id,
        generationId: event.generation_id,
        generationType: event.generation_type,
        clientRequestId: event.client_request_id,
      };
      adoptServer(origin.serverId);
      if (event.type !== "generation_started") {
        rememberBounded(endedGenerationKeysRef.current, generationKey(origin), ENDED_GENERATION_LIMIT);
      }
      if (attributeGeneration(origin, ownRequestIdsRef.current) !== "external") return;
      if (event.type === "generation_started") {
        setExternalGenerations((previous) => startExternalGeneration(previous, origin, Date.now()));
        return;
      }
      const panel = backendGenerationPanel(event.generation_type);
      if (event.type === "generation_failed") {
        setExternalGenerations((previous) => finishExternalGeneration(previous, origin));
        setExternalFailures((previous) => [...previous, {
          key: generationKey(origin), generationType: event.generation_type, panel,
          error: event.error, at: Date.now(),
        }].slice(-EXTERNAL_FAILURE_LIMIT));
        return;
      }
      void publishExternalResult(event, origin, panel);
    };

    // Nothing is replayed when the backend WebSocket (re)connects, and an end
    // event can be missed, so the same status read is also the periodic reconcile.
    const resync = () => {
      const requestedAt = Date.now();
      getGenerationStatus().then((status) => {
        if (disposed) return;
        adoptServer(status.server_id);
        const active = (status.active_generations ?? []).filter((item) => !endedGenerationKeysRef.current.has(
          generationKey({ serverId: item.server_id, generationId: item.generation_id })));
        setExternalGenerations((previous) =>
          externalGenerationsFromStatus(active, ownRequestIdsRef.current, previous, requestedAt));
      }).catch((error) => console.warn("[QueueContext] Generation status read failed:", error));
    };
    resyncRef.current = resync;

    if (!canSync) return;
    wsClient.subscribeToGenerationEvents(handleGenerationEvent);
    wsClient.subscribeToConnect(resync);
    resync();
    return () => {
      disposed = true;
      wsClient.unsubscribeFromGenerationEvents(handleGenerationEvent);
      wsClient.unsubscribeFromConnect(resync);
    };
  }, [adoptServer, canSync]);

  const hasExternalGenerations = externalGenerations.length > 0;
  useEffect(() => {
    if (!hasExternalGenerations) return;
    const timer = setInterval(() => resyncRef.current?.(), EXTERNAL_RECONCILE_MS);
    return () => clearInterval(timer);
  }, [hasExternalGenerations]);

  const dismissExternalFailure = useCallback((key: string) => {
    setExternalFailures((previous) => previous.filter((failure) => failure.key !== key));
  }, []);

  const registerOwnRequestId = useCallback((id: string) => {
    rememberBounded(ownRequestIdsRef.current, id, OWN_REQUEST_ID_LIMIT);
  }, []);

  const appendResult = useCallback((entry: Omit<GenerationResultFeedEntry, "id" | "timestamp">) => {
    setResultFeed((previous) => {
      const next = [
        ...previous,
        { ...entry, id: (previous[previous.length - 1]?.id ?? 0) + 1, timestamp: Date.now() },
      ];
      return next.length > RESULT_FEED_LIMIT ? next.slice(next.length - RESULT_FEED_LIMIT) : next;
    });
  }, []);

  const publishFailure = useCallback((failure: Omit<GenerationFailureSnapshot, "revision">) => {
    setLastFailure((previous) => ({ ...failure, revision: (previous?.revision ?? 0) + 1 }));
  }, []);

  const publishCompletedResult = useCallback((result: GenerationResultDraft) => {
    setCompletedResults((previous) => ({
      ...previous,
      [result.panel]: { ...result, revision: (previous[result.panel]?.revision ?? 0) + 1 },
    }));
  }, []);
  appendResultRef.current = appendResult;
  publishCompletedResultRef.current = publishCompletedResult;

  const addToQueue = useCallback((item: Omit<QueueItem, "id" | "status" | "addedAt">) => {
    const frozen = cloneQueueConfig(item);
    const newItem: QueueItem = {
      ...frozen,
      params: { ...frozen.params, sparse_attention: resolveSparseAttention(
        "sparse_attention" in frozen.params ? frozen.params.sparse_attention : undefined) },
      id: `${Date.now()}-${Math.random().toString(36).substr(2, 9)}`,
      status: "pending",
      addedAt: Date.now(),
    };
    try {
      newItem.generationIdentity = captureQueueIdentity(frozen, modelInfoRef.current);
    } catch (error) {
      newItem.status = "failed";
      newItem.error = error instanceof Error ? error.message : "Could not freeze the queued model.";
      publishFailure({panel: newItem.panel ?? typeToPanel(newItem.type), itemId: newItem.id, cancelled: false});
    }
    setQueue((prev) => [...prev, newItem]);
  }, [publishFailure]);

  const removeFromQueue = useCallback((id: string) => {
    setQueue((prev) => prev.filter((item) => item.id !== id));
  }, []);

  const updateQueueItem = useCallback((id: string, updates: Partial<QueueItem>) => {
    setQueue((prev) =>
      prev.map((item) =>
        item.id === id ? { ...item, ...updates } : item
      )
    );
  }, []);

  const updateQueueItemByLoop = useCallback((loopGroupId: string, loopStepIndex: number, updates: Partial<QueueItem> | ((item: QueueItem) => Partial<QueueItem>)) => {
    setQueue((prev) => {
      const item = prev.find((item) =>
        item.loopGroupId === loopGroupId &&
        item.loopStepIndex === loopStepIndex
      );

      if (item) {
        console.log(`[QueueContext] updateQueueItemByLoop: Found item with loopGroupId=${loopGroupId}, loopStepIndex=${loopStepIndex}`);
        const actualUpdates = typeof updates === 'function' ? updates(item) : updates;
        return prev.map((i) =>
          i.id === item.id ? { ...i, ...actualUpdates} : i
        );
      } else {
        console.log(`[QueueContext] updateQueueItemByLoop: Item not found with loopGroupId=${loopGroupId}, loopStepIndex=${loopStepIndex}`);
        return prev;
      }
    });
  }, []);

  const getLoopGroupItems = useCallback(
    (loopGroupId: string) => queueRef.current.filter((item) => item.loopGroupId === loopGroupId),
    [],
  );

  const cancelLoopGroup = useCallback((loopGroupId: string) => {
    console.log(`[QueueContext] Cancelling all pending items in loop group: ${loopGroupId}`);

    // A drift pause is a held decision about THIS group; cancelling the group
    // settles it, whether the cancel came from the pause dialog's "stop" or
    // from the segment-failure cascade.
    if (chainPauseRef.current?.loopGroupId === loopGroupId) {
      chainPauseRef.current = null;
      setChainPause(null);
    }

    setQueue((prev) => prev.filter((item) =>
      !(item.loopGroupId === loopGroupId && item.status === "pending")
    ));

    // If currentItem is part of this loop group, clear its loopGroupId
    // to prevent trying to continue the cancelled loop sequence
    setCurrentItem((prev) => {
      if (prev && prev.loopGroupId === loopGroupId) {
        console.log(`[QueueContext] Clearing loopGroupId from currentItem to break loop sequence`);
        return { ...prev, loopGroupId: undefined, loopStepIndex: undefined };
      }
      return prev;
    });
  }, []);

  // Smart cancel: determine what to cancel based on item type and position
  const cancelRelatedItems = useCallback((itemId: string) => {
    const item = queueRef.current.find((i) => i.id === itemId);
    if (!item || !item.loopGroupId) {
      // No loop group - just remove this item
      console.log(`[QueueContext] Removing single item: ${itemId}`);
      removeFromQueue(itemId);
      return;
    }

    const { loopGroupId, isLoopStep, loopStepIndex } = item;
    const allItemsInGroup = queueRef.current.filter((i) => i.loopGroupId === loopGroupId);

    // Removing the item a drift pause is holding settles that pause: case 1
    // (main) drops the whole group, case 2 drops every step from
    // `loopStepIndex` on, case 3 drops only that (last) step.
    const pause = chainPauseRef.current;
    if (
      pause?.loopGroupId === loopGroupId &&
      (!isLoopStep || (loopStepIndex !== undefined && pause.nextStepIndex >= loopStepIndex))
    ) {
      chainPauseRef.current = null;
      setChainPause(null);
    }

    // Case 1: Cancelling main generation (Base)
    if (!isLoopStep) {
      console.log(`[QueueContext] Cancelling main generation and all related loop steps for group: ${loopGroupId}`);
      setQueue((prev) => prev.filter((i) => i.loopGroupId !== loopGroupId));

      // Clear loopGroupId from currentItem if it belongs to this group
      setCurrentItem((prev) => {
        if (prev && prev.loopGroupId === loopGroupId) {
          return { ...prev, loopGroupId: undefined, loopStepIndex: undefined };
        }
        return prev;
      });
      return;
    }

    // Case 2 & 3: Cancelling loop step
    const maxLoopStepIndex = Math.max(
      ...allItemsInGroup
        .filter((i) => i.isLoopStep && i.loopStepIndex !== undefined)
        .map((i) => i.loopStepIndex!)
    );

    // Case 2: Cancelling first or middle loop step - cancel this and all following steps
    if (loopStepIndex !== undefined && loopStepIndex < maxLoopStepIndex) {
      console.log(`[QueueContext] Cancelling loop step ${loopStepIndex} and all following steps in group: ${loopGroupId}`);
      setQueue((prev) => prev.filter((i) =>
        !(i.loopGroupId === loopGroupId &&
          i.isLoopStep === true &&
          i.loopStepIndex !== undefined &&
          i.loopStepIndex >= loopStepIndex)
      ));

      // Clear loopGroupId from currentItem if it's a later step
      setCurrentItem((prev) => {
        if (prev &&
            prev.loopGroupId === loopGroupId &&
            prev.isLoopStep === true &&
            prev.loopStepIndex !== undefined &&
            prev.loopStepIndex >= loopStepIndex) {
          return { ...prev, loopGroupId: undefined, loopStepIndex: undefined };
        }
        return prev;
      });
      return;
    }

    // Case 3: Cancelling last loop step - only cancel this step
    console.log(`[QueueContext] Cancelling only the last loop step ${loopStepIndex} in group: ${loopGroupId}`);
    removeFromQueue(itemId);
  }, [removeFromQueue]);

  const startNextInQueue = useCallback((allowed?: readonly QueueItem["type"][] | ((item: QueueItem) => boolean)) => {
    // Access latest values from refs (synchronously updated)
    const currentQueue = queueRef.current;
    const currentItemValue = currentItemRef.current;

    console.log("[QueueContext] startNextInQueue - current queue:", currentQueue);
    console.log("[QueueContext] currentItem:", currentItemValue);

    if (currentItemValue?.status === "generating") {
      console.log("[QueueContext] A generation is already active, not starting another item");
      return null;
    }

    // The gate for a video-chain drift pause: the paused group's next segment
    // is deliberately still unpatched (no `inputVideo`), so dispatching it
    // would fail with an unrelated "no input video" error and the failure
    // cascade would then cancel the rest of the group the user is being asked
    // about. Items outside the paused group are unaffected.
    const pausedGroupId = chainPauseRef.current?.loopGroupId;
    const isDispatchable = (item: QueueItem) =>
      item.status === "pending" &&
      (!allowed || (typeof allowed === "function" ? allowed(item) : allowed.includes(item.type))) &&
      !(pausedGroupId !== undefined && item.loopGroupId === pausedGroupId);

    let nextItem: QueueItem | undefined;

    // If current item is part of a loop group, prioritize next step in same group
    if (currentItemValue?.loopGroupId) {
      const currentLoopGroupId = currentItemValue.loopGroupId;
      const currentLoopStepIndex = currentItemValue.loopStepIndex ?? -1;

      // Find next step in the same loop group
      nextItem = currentQueue.find((item) =>
        isDispatchable(item) &&
        item.loopGroupId === currentLoopGroupId &&
        (item.loopStepIndex ?? 0) === currentLoopStepIndex + 1
      );

      console.log("[QueueContext] Looking for next loop step in group:", currentLoopGroupId, "after index:", currentLoopStepIndex);
      console.log("[QueueContext] Found loop step:", nextItem);
    }

    // If no loop step found, get next pending item in queue order
    if (!nextItem) {
      nextItem = currentQueue.find(isDispatchable);
      console.log("[QueueContext] Found next pending item:", nextItem);
    }

    if (nextItem) {
      // Auto-enable keep_models_hot whenever another pending item remains in the
      // queue after this one. The backend safely invalidates/offloads GPU-resident
      // components if the next dispatched item turns out to use a different model,
      // so "is there a next queued item at all" is a sufficient signal here -- the
      // frontend does not need to compare models itself. Only the last item of a
      // back-to-back run is dispatched with keep_models_hot=false, which tells the
      // backend to release VRAM once that generation completes.
      const hasNext = currentQueue.some(
        (item) =>
          item.id !== nextItem!.id &&
          item.status === "pending" &&
          !(pausedGroupId !== undefined && item.loopGroupId === pausedGroupId)
      );
      const supportsKeepModelsHot =
        nextItem.type === "txt2img" || nextItem.type === "img2img" || nextItem.type === "inpaint";

      const updatedItem = {
        ...nextItem,
        status: "generating" as const,
        startTime: Date.now(),
        hasNextQueuedItem: hasNext,
        params: supportsKeepModelsHot
          ? { ...nextItem.params, keep_models_hot: hasNext }
          : nextItem.params,
      };
      currentItemRef.current = updatedItem;
      rememberBounded(ownRequestIdsRef.current, updatedItem.id, OWN_REQUEST_ID_LIMIT);
      setCurrentItem(updatedItem);
      setProgressSnapshot(null);

      setQueue((prev) =>
        prev.map((item) =>
          item.id === nextItem!.id ? updatedItem : item
        )
      );

      console.log("[QueueContext] Returning updated item:", updatedItem);
      return updatedItem;
    }

    console.log("[QueueContext] No pending items found, setting currentItem to null");
    setCurrentItem(null);
    return null;
  }, []); // Empty deps - uses refs for latest values

  const completeCurrentItem = useCallback(() => {
    const currentItemValue = currentItemRef.current;
    if (!currentItemValue) return;

    console.log("[QueueContext] Completing item:", currentItemValue.id);
    // Mark completion time before removing
    const endTime = Date.now();
    const elapsedMs = currentItemValue.startTime ? endTime - currentItemValue.startTime : 0;
    console.log(`[QueueContext] Generation took ${(elapsedMs / 1000).toFixed(2)}s`);

    setQueue((prev) => prev.filter((item) => item.id !== currentItemValue.id));
    currentItemRef.current = null;
    setCurrentItem(null);
    setProgressSnapshot(null);
  }, []); // Empty deps - uses refs

  const failCurrentItem = useCallback((error?: string) => {
    const currentItemValue = currentItemRef.current;
    if (!currentItemValue) return;

    console.log("[QueueContext] Failing item:", currentItemValue.id);
    // Mark as failed but keep in queue for user to see
    setQueue((prev) =>
      prev.map((item) =>
        item.id === currentItemValue.id
          ? { ...item, status: "failed" as const, error }
          : item
      )
    );
    currentItemRef.current = null;
    setCurrentItem(null);
    setProgressSnapshot(null);
  }, []); // Empty deps - uses refs

  const clearQueue = useCallback(() => {
    setQueue([]);
    queueRef.current = [];
    currentItemRef.current = null;
    setCurrentItem(null);
    setProgressSnapshot(null);
    // Nothing is left for a pause to hold.
    chainPauseRef.current = null;
    setChainPause(null);
  }, []);

  return (
    <GenerationQueueContext.Provider
      value={{
        queue,
        currentItem,
        addToQueue,
        removeFromQueue,
        updateQueueItem,
        updateQueueItemByLoop,
        getLoopGroupItems,
        cancelLoopGroup,
        cancelRelatedItems,
        startNextInQueue,
        completeCurrentItem,
        failCurrentItem,
        clearQueue,
        generateForever,
        setGenerateForever,
        progressSnapshot,
        completedResults,
        publishCompletedResult,
        resultFeed,
        appendResult,
        lastFailure,
        publishFailure,
        chainPause,
        pauseChain,
        clearChainPause,
        chainStoppedMessage,
        setChainStoppedMessage,
        externalGenerations,
        externalFailures,
        dismissExternalFailure,
        registerOwnRequestId,
      }}
    >
      {children}
    </GenerationQueueContext.Provider>
  );
}

export function useGenerationQueue() {
  const context = useContext(GenerationQueueContext);
  if (!context) {
    throw new Error("useGenerationQueue must be used within a GenerationQueueProvider");
  }
  return context;
}
