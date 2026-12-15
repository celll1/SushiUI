// Generations this tab did not start (REST scripts, other tabs): attribution,
// per-panel display state and result mapping. Pure, so it is unit-tested
// without React (scripts/frontend-contracts.test.cjs).
import type { GenerationPanelId, QueueItem } from "../contexts/GenerationQueueContext";
import type { ActiveGeneration } from "./api";
import type { GenerationOrigin } from "./websocket";
import { galleryIdOf } from "./galleryLink";

/** Fallback owner for an item that did not record its origin panel. Several
 *  types (ref2vid, chain_vid) can be enqueued from more than one panel, so
 *  `QueueItem.panel` is authoritative and this is only the default. */
export function typeToPanel(type: QueueItem["type"]): GenerationPanelId {
  switch (type) {
    case "txt2img":
    case "txt2vid":
    case "txt2aud":
      return "txt2img";
    case "img2img":
    case "img2vid":
    case "ref2vid":
    case "aud2aud":
    case "chain_vid":
      return "img2img";
    case "img2txt":
      return "img2txt";
    case "inpaint":
    case "inpaint_vid":
      return "inpaint";
    case "outpaint":
    case "outpaint_vid":
    case "outpaint_aud":
      return "outpaint";
    case "upscale":
      return "upscale";
    case "iris_downstream":
      return "iris_downstream";
  }
}

/** Panel for a backend `generation_type` (start_generation's argument). */
export function backendGenerationPanel(generationType: string): GenerationPanelId | null {
  if (generationType.startsWith("iris_")) return "iris_downstream";
  return (typeToPanel(generationType as QueueItem["type"]) as GenerationPanelId | undefined) ?? null;
}

export type GenerationAttribution = "own" | "external" | "unattributed";

/** Own iff the message echoes one of this tab's request ids; a message with no
 *  generation identity is unattributed and never displayed as external. */
export function attributeGeneration(
  origin: Pick<GenerationOrigin, "clientRequestId"> | null | undefined,
  ownRequestIds: ReadonlySet<string>,
): GenerationAttribution {
  if (!origin) return "unattributed";
  return origin.clientRequestId !== null && ownRequestIds.has(origin.clientRequestId) ? "own" : "external";
}

/** Whether a progress message may update the queue item `itemId`. */
export function progressBelongsToItem(origin: GenerationOrigin | null | undefined, itemId: string | undefined): boolean {
  return itemId !== undefined && (!origin || origin.clientRequestId === itemId);
}

/** Generation ids restart with the backend process, so every key includes its server id. */
export function generationKey(origin: Pick<GenerationOrigin, "serverId" | "generationId">): string {
  return `${origin.serverId ?? ""}:${origin.generationId}`;
}

/** True when a message names a backend process other than the one tracked so far. */
export function serverChanged(current: string | null, incoming: string | null | undefined): boolean {
  return !!incoming && incoming !== current;
}

/** Drop what was tracked under another backend process. */
export function externalForServer<T extends { serverId: string | null }>(list: readonly T[], serverId: string): T[] {
  return list.filter((entry) => entry.serverId === serverId);
}

export interface ExternalGeneration {
  serverId: string | null;
  generationId: number;
  generationType: string;
  panel: GenerationPanelId | null;
  startedAt: number;
  step: number | null;
  totalSteps: number | null;
  message: string;
  previewImage?: string;
  subProgress?: number;
}

export interface ExternalProgress {
  step: number;
  totalSteps: number;
  message: string;
  previewImage?: string;
  subProgress?: number;
}

const EXTERNAL_LIMIT = 16;

const sameGeneration = (entry: ExternalGeneration, origin: Pick<GenerationOrigin, "serverId" | "generationId">) =>
  entry.serverId === origin.serverId && entry.generationId === origin.generationId;

function created(origin: GenerationOrigin, at: number): ExternalGeneration {
  return {
    serverId: origin.serverId,
    generationId: origin.generationId,
    generationType: origin.generationType,
    panel: backendGenerationPanel(origin.generationType),
    startedAt: at,
    step: null,
    totalSteps: null,
    message: "",
  };
}

function bounded(list: ExternalGeneration[]): ExternalGeneration[] {
  return list.length > EXTERNAL_LIMIT ? list.slice(list.length - EXTERNAL_LIMIT) : list;
}

export function startExternalGeneration(list: ExternalGeneration[], origin: GenerationOrigin, at: number): ExternalGeneration[] {
  if (list.some((entry) => sameGeneration(entry, origin))) return list;
  return bounded([...list, created(origin, at)]);
}

export function applyExternalProgress(
  list: ExternalGeneration[],
  origin: GenerationOrigin,
  progress: ExternalProgress,
  at: number,
): ExternalGeneration[] {
  const index = list.findIndex((entry) => sameGeneration(entry, origin));
  const previous = index >= 0 ? list[index] : created(origin, at);
  const next: ExternalGeneration = {
    ...previous,
    step: progress.step,
    totalSteps: progress.totalSteps,
    message: progress.message || "",
    previewImage: progress.previewImage || previous.previewImage,
    subProgress: progress.subProgress,
  };
  if (index < 0) return bounded([...list, next]);
  return list.map((entry, position) => (position === index ? next : entry));
}

export function finishExternalGeneration(
  list: ExternalGeneration[],
  origin: Pick<GenerationOrigin, "serverId" | "generationId">,
): ExternalGeneration[] {
  return list.some((entry) => sameGeneration(entry, origin))
    ? list.filter((entry) => !sameGeneration(entry, origin))
    : list;
}

/** Rebuild from `GET /generation/status` (requested at `requestedAt`), keeping
 *  previews already received. An entry the status no longer lists is dropped
 *  unless its start arrived after the request, which the status cannot know. */
export function externalGenerationsFromStatus(
  active: readonly ActiveGeneration[],
  ownRequestIds: ReadonlySet<string>,
  previous: readonly ExternalGeneration[],
  requestedAt: number,
): ExternalGeneration[] {
  const listed = active
    .filter((item) => attributeGeneration({ clientRequestId: item.client_request_id }, ownRequestIds) === "external")
    .map((item) => {
      const origin = {
        serverId: item.server_id, generationId: item.generation_id,
        generationType: item.generation_type, clientRequestId: item.client_request_id,
      };
      const known = previous.find((entry) => sameGeneration(entry, origin));
      // Stamped with the request time: the snapshot says nothing newer than that.
      const base = known ?? created(origin, requestedAt);
      return item.current_step === null || item.total_steps === null ? base : {
        ...base,
        step: item.current_step,
        totalSteps: item.total_steps,
        message: item.phase ?? base.message,
      };
    });
  const newer = previous.filter((entry) => entry.startedAt >= requestedAt
    && !listed.some((item) => sameGeneration(item, entry)));
  return bounded([...listed, ...newer]);
}

/** The generation a panel shows: one that is reporting steps before one still
 *  waiting for the GPU, then the earliest started. */
export function selectExternalGeneration(
  list: readonly ExternalGeneration[],
  panel: GenerationPanelId,
): ExternalGeneration | null {
  let chosen: ExternalGeneration | null = null;
  for (const entry of list) {
    if (entry.panel !== panel) continue;
    if (!chosen || (entry.step !== null && chosen.step === null)
        || ((entry.step !== null) === (chosen.step !== null) && entry.startedAt < chosen.startedAt)) {
      chosen = entry;
    }
  }
  return chosen;
}

export interface ShownExternal {
  key: string;
  // The panel's completed-result revision when display began; a change means a result was published.
  revision: number | undefined;
}

/** What a panel does when the external generation it should show changes.
 *  "start" saves and clears the panel's result, "adopt" shows the generation
 *  over a result published in this same commit (an own run that just ended,
 *  or the previous external one) without saving it, since the panel state seen
 *  here predates that publish; "continue" switches to another external
 *  generation keeping the saved result, "restore" puts it back because the
 *  generation ended without publishing one, "end" drops it.
 *  `previous` is what the panel's previous effect run saw. */
export function externalDisplayAction(
  shown: ShownExternal | null,
  nextKey: string | null,
  revision: number | undefined,
  previous: { wasOwn: boolean; revision: number | undefined } = { wasOwn: false, revision },
): "none" | "start" | "adopt" | "continue" | "restore" | "end" {
  const freshPublish = previous.wasOwn || previous.revision !== revision;
  if (!shown) return nextKey === null ? "none" : freshPublish ? "adopt" : "start";
  if (nextKey === shown.key) return "none";
  const published = revision !== shown.revision;
  if (nextKey === null) return published ? "end" : "restore";
  if (!published) return "continue";
  return freshPublish ? "adopt" : "start";
}

/** Set each field to its cleared value; the returned function restores the saved values. */
export function clearForExternal(
  fields: ReadonlyArray<readonly [unknown, (value: any) => void, unknown]>,
): () => void {
  fields.forEach(([, set, cleared]) => set(cleared));
  return () => fields.forEach(([value, set]) => set(value));
}

/** The subset of `GET /images/{id}` this mapping reads. */
export interface ExternalResultRecord {
  id?: number;
  filename: string;
  prompt?: string | null;
  negative_prompt?: string | null;
  seed?: number | null;
  ancestral_seed?: number | null;
  width?: number | null;
  height?: number | null;
  parameters?: Record<string, unknown> | null;
  is_video?: boolean;
  is_audio?: boolean;
  preview_filename?: string;
  num_frames?: string | number;
  fps?: string | number;
  duration?: string | number;
  sample_rate?: string | number;
}

export interface ExternalMediaResult {
  kind: "image" | "video" | "audio";
  url: string;
  playbackUrl?: string;
  info: Record<string, number | string | undefined>;
  seed: number | null;
  ancestralSeed: number | null;
  params: Record<string, unknown>;
  ephemeral: boolean;
  galleryId: number | null;
}

const numeric = (value: string | number | undefined): number | undefined => {
  const parsed = typeof value === "string" ? Number(value) : value;
  return typeof parsed === "number" && Number.isFinite(parsed) ? parsed : undefined;
};

/** Display form of a completed external generation; null when there is nothing to show (text, latent-only). */
export function externalMediaResult(
  completed: { media_kind: string; result: { filename?: string; seed?: number; image_id?: unknown } },
  record: ExternalResultRecord | null,
): ExternalMediaResult | null {
  if (completed.media_kind === "text") return null;
  const galleryId = galleryIdOf(record?.id) ?? galleryIdOf(completed.result.image_id);
  if (!record) {
    const filename = completed.result.filename;
    if (!filename) return null;
    const kind = completed.media_kind === "video" || completed.media_kind === "audio" ? completed.media_kind : "image";
    const seed = completed.result.seed ?? null;
    return { kind, url: `/outputs/${filename}`, info: {}, seed, ancestralSeed: null, params: { seed }, ephemeral: true, galleryId };
  }
  const kind = record.is_video ? "video" : record.is_audio ? "audio" : "image";
  const url = `/outputs/${record.filename}`;
  const playback = record.preview_filename ? `/outputs/${record.preview_filename}` : url;
  const info = kind === "video"
    ? { num_frames: numeric(record.num_frames), fps: numeric(record.fps), duration: numeric(record.duration) }
    : kind === "audio"
      ? { duration: numeric(record.duration), sample_rate: numeric(record.sample_rate) }
      : { width: record.width ?? undefined, height: record.height ?? undefined };
  const seed = record.seed ?? null;
  const ancestralSeed = record.ancestral_seed ?? null;
  return {
    kind,
    url,
    playbackUrl: playback !== url ? playback : undefined,
    info,
    seed,
    ancestralSeed,
    params: {
      ...(record.parameters ?? {}),
      prompt: record.prompt ?? "",
      negative_prompt: record.negative_prompt ?? "",
      seed,
      ancestral_seed: ancestralSeed ?? -1,
      width: record.width,
      height: record.height,
    },
    ephemeral: false,
    galleryId,
  };
}
