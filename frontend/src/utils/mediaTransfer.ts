// Pending media sends to a generation panel: persisted until the receiving panel takes them,
// so a send to a tab that is not mounted is read when it mounts (design doc §4).
import { useEffect, useRef } from "react";
import { type DBSchema, type IDBPDatabase, openDB } from "idb";
import type { AudioTimeRange } from "./audioWaveform";

export type PendingMediaSlot =
  | "img2img.audio" | "outpaint.audio" | "txt2img.reference_video" | "img2img.reference_video" | "inpaint.video" | "outpaint.video";

/** Window events that announce a record; the video slots keep their pre-existing event names. */
export const PENDING_MEDIA_EVENTS: Record<PendingMediaSlot, string> = {
  "img2img.audio": "img2img_input_audio_updated",
  "outpaint.audio": "outpaint_input_audio_updated",
  "txt2img.reference_video": "h3_reference_video_updated",
  "img2img.reference_video": "h3_reference_video_updated",
  "inpaint.video": "inpaint_input_video_updated",
  "outpaint.video": "outpaint_input_video_updated",
};

/** A video send's source frames; `frames` is half-open, null for the whole clip. */
export interface PendingVideoInfo {
  fps: number | null;
  numFrames: number | null;
  frames: { start: number; end: number } | null;
  /** The original when it differs from the playable `url`; the generation request uploads it. */
  masterUrl?: string | null;
}

export interface PendingMediaRecord {
  slot: PendingMediaSlot;
  kind: "audio" | "video";
  /** Full file (never a trimmed clip); `range` / `point` travel as parameters. */
  url: string;
  galleryId: number | null;
  range: AudioTimeRange | null;
  point: number | null;
  intent: string;
  /** Architecture the receiving request runs on; null for any. */
  arch: string | null;
  params: Record<string, unknown>;
  /** null = leave the receiver's lyrics; "" = an instrumental song. */
  lyrics: string | null;
  video?: PendingVideoInfo | null;
  createdAt: number;
}

/** A record older than this when taken is discarded, so a send to a tab opened much later does not apply. */
export const PENDING_MEDIA_MAX_AGE_MS = 15 * 60 * 1000;

export interface PendingMediaBackend {
  put(record: PendingMediaRecord): Promise<void>;
  /** Returns and deletes the slot's record. */
  take(slot: PendingMediaSlot): Promise<PendingMediaRecord | null>;
  /** Puts `record` back unless a newer record arrived meanwhile. */
  restore(record: PendingMediaRecord): Promise<void>;
}

export function memoryPendingMediaBackend(): PendingMediaBackend {
  const records = new Map<PendingMediaSlot, PendingMediaRecord>();
  return {
    async put(record) {
      records.set(record.slot, record);
    },
    async take(slot) {
      const record = records.get(slot) ?? null;
      records.delete(slot);
      return record;
    },
    async restore(record) {
      if (!records.has(record.slot)) records.set(record.slot, record);
    },
  };
}

interface TransferDB extends DBSchema {
  pending: { key: string; value: PendingMediaRecord };
}

/** IndexedDB, falling back to memory (same-page navigation still works) when it cannot be opened. */
export function indexedDbPendingMediaBackend(): PendingMediaBackend {
  let dbPromise: Promise<IDBPDatabase<TransferDB> | null> | null = null;
  const memory = memoryPendingMediaBackend();
  const db = () => (dbPromise ??= openDB<TransferDB>("sushiui_media_transfers", 1, {
    upgrade(database) {
      if (!database.objectStoreNames.contains("pending")) database.createObjectStore("pending", { keyPath: "slot" });
    },
  }).catch((error) => {
    console.error("[mediaTransfer] IndexedDB unavailable; pending sends last for this page only", error);
    return null;
  }));
  return {
    async put(record) {
      const database = await db();
      if (!database) return memory.put(record);
      await database.put("pending", record);
    },
    async take(slot) {
      const database = await db();
      if (!database) return memory.take(slot);
      const tx = database.transaction("pending", "readwrite");
      const record = (await tx.store.get(slot)) ?? null;
      if (record) await tx.store.delete(slot);
      await tx.done;
      return record;
    },
    async restore(record) {
      const database = await db();
      if (!database) return memory.restore(record);
      const tx = database.transaction("pending", "readwrite");
      if (!(await tx.store.get(record.slot))) await tx.store.put(record);
      await tx.done;
    },
  };
}

export interface PendingMediaStore {
  /** Persists, then announces. The write is queued synchronously, so a take started later sees it. */
  deliver(record: PendingMediaRecord): Promise<void>;
  take(slot: PendingMediaSlot): Promise<PendingMediaRecord | null>;
  restore(record: PendingMediaRecord): Promise<void>;
}

export function createPendingMediaStore(
  backend: PendingMediaBackend,
  announce: (eventName: string) => void = (name) => window.dispatchEvent(new Event(name)),
  now: () => number = Date.now,
): PendingMediaStore {
  const queues = new Map<PendingMediaSlot, Promise<unknown>>();
  function run<T>(slot: PendingMediaSlot, operation: () => Promise<T>): Promise<T> {
    const next = (queues.get(slot) ?? Promise.resolve()).catch(() => undefined).then(operation);
    queues.set(slot, next);
    return next;
  }
  return {
    deliver: (record) => run(record.slot, () => backend.put(record)).then(() => announce(PENDING_MEDIA_EVENTS[record.slot])),
    take: (slot) => run(slot, () => backend.take(slot))
      .then((record) => (record && now() - record.createdAt > PENDING_MEDIA_MAX_AGE_MS ? null : record)),
    restore: (record) => run(record.slot, () => backend.restore(record)),
  };
}

let defaultStore: PendingMediaStore | null = null;
export const pendingMediaStore = (): PendingMediaStore => (defaultStore ??= createPendingMediaStore(indexedDbPendingMediaBackend()));

export const deliverPendingMedia = (record: Omit<PendingMediaRecord, "createdAt">): Promise<void> =>
  pendingMediaStore().deliver({ ...record, createdAt: Date.now() });

/** What a receiver reports back: "restore" puts the record back for the next mount. */
export type PendingMediaOutcome = void | "restore";

export interface PendingMediaReceiver {
  /** False once the receiver has unmounted (not when a later action superseded the record). */
  isMounted(): boolean;
}

/**
 * Takes the slot's record on mount and on its event, once. A record taken after the
 * receiver unmounted, or one its handler returns "restore" for, is put back for the next mount.
 */
export function usePendingMedia(
  slot: PendingMediaSlot,
  onRecord: (record: PendingMediaRecord, receiver: PendingMediaReceiver) => PendingMediaOutcome | Promise<PendingMediaOutcome>,
  store?: PendingMediaStore,
): void {
  const latest = useRef(onRecord);
  latest.current = onRecord;
  const mounted = useRef(false);
  useEffect(() => {
    const active = store ?? pendingMediaStore();
    mounted.current = true;
    const check = () => {
      active.take(slot).then(
        (record) => {
          if (!record) return;
          if (!mounted.current) return active.restore(record);
          return Promise.resolve(latest.current(record, { isMounted: () => mounted.current }))
            .then((outcome) => (outcome === "restore" ? active.restore(record) : undefined));
        },
      ).catch((error) => console.error(`[mediaTransfer] Failed to receive ${slot}:`, error));
    };
    const eventName = PENDING_MEDIA_EVENTS[slot];
    window.addEventListener(eventName, check);
    check();
    return () => {
      mounted.current = false;
      window.removeEventListener(eventName, check);
    };
  }, [slot, store]);
}

/** Param keys each audio receiver accepts from a record; anything else is dropped. */
export const PENDING_AUDIO_PARAM_KEYS: Record<"img2img.audio" | "outpaint.audio", readonly string[]> = {
  "img2img.audio": ["prompt", "mode", "repaint_start", "repaint_end", "music3_repaint_mode", "ace_music_repaint_mode"],
  "outpaint.audio": ["prompt", "input_offset_sec", "input_trim_start_sec", "input_trim_end_sec",
    "ace_music_extend_from", "ace_music_extend_point_sec", "ace_music_placement"],
};

/** The record's params for this receiver, with lyrics as the receiver's `lyrics` param. */
export function pendingAudioPatch(record: PendingMediaRecord, slot: "img2img.audio" | "outpaint.audio"): Record<string, unknown> {
  const patch: Record<string, unknown> = {};
  for (const key of PENDING_AUDIO_PARAM_KEYS[slot]) {
    if (record.params[key] !== undefined) patch[key] = record.params[key];
  }
  if (record.lyrics != null) patch.lyrics = record.lyrics;
  return patch;
}

/**
 * Whether a receiver may apply a record's params: after its own mount-time restore
 * (isInitialLoad), the schema defaults and, for an audio model, its per-architecture
 * overlay have landed, since each of those replaces params.
 */
export function pendingPatchReady(state: {
  isInitialLoad: boolean;
  defaultsLoaded: boolean;
  isAudio: boolean;
  loadedArch: string | null | undefined;
  audioDefaultsArch: string | null | undefined;
}): boolean {
  if (state.isInitialLoad || !state.defaultsLoaded) return false;
  return !state.isAudio || !state.loadedArch || state.audioDefaultsArch === state.loadedArch;
}

/** Keys whose per-architecture overlay can replace a sent value when that model loads after the send. */
export const PENDING_AUDIO_MODE_KEYS: Record<"img2img.audio" | "outpaint.audio", readonly string[]> = {
  "img2img.audio": ["mode", "music3_repaint_mode", "ace_music_repaint_mode"],
  "outpaint.audio": [],
};

export interface HeldAudioMode {
  arch: string;
  keys: Record<string, unknown>;
}

/** The record's mode keys, held until the receiver's overlay for `record.arch` has landed. */
export function holdAudioMode(record: PendingMediaRecord, slot: "img2img.audio" | "outpaint.audio"): HeldAudioMode | null {
  if (!record.arch) return null;
  const keys: Record<string, unknown> = {};
  for (const key of PENDING_AUDIO_MODE_KEYS[slot]) {
    if (record.params[key] !== undefined) keys[key] = record.params[key];
  }
  return Object.keys(keys).length ? { arch: record.arch, keys } : null;
}

/**
 * Whether the held keys can be re-applied now: an audio model of their architecture is loaded and its
 * overlay has run. `audio_defaults_arch` alone is not enough, since it persists the last audio model.
 */
export function heldModeReady(held: HeldAudioMode | null, state: {
  isAudio: boolean;
  loadedArch: string | null | undefined;
  audioDefaultsArch: string | null | undefined;
}): boolean {
  return !!held && state.isAudio && state.loadedArch === held.arch && state.audioDefaultsArch === held.arch;
}

/** `held` without `key` (the user set it by hand); null when nothing is left. */
export function dropHeldModeKey(held: HeldAudioMode | null, key: string): HeldAudioMode | null {
  if (!held || !(key in held.keys)) return held;
  const keys = { ...held.keys };
  delete keys[key];
  return Object.keys(keys).length ? { arch: held.arch, keys } : null;
}

/** Held mode keys survive a tab switch or reload with the panel's params; never sent to the backend. */
export const HELD_AUDIO_MODE_STORAGE_KEY = "img2img_held_audio_mode";

export function readHeldAudioMode(storage: Pick<Storage, "getItem">): HeldAudioMode | null {
  try {
    const parsed = JSON.parse(storage.getItem(HELD_AUDIO_MODE_STORAGE_KEY) ?? "null") as unknown;
    if (!parsed || typeof parsed !== "object") return null;
    const { arch, keys } = parsed as { arch?: unknown; keys?: unknown };
    if (typeof arch !== "string" || !keys || typeof keys !== "object" || Array.isArray(keys)) return null;
    const allowed = Object.fromEntries(Object.entries(keys as Record<string, unknown>)
      .filter(([key, value]) => PENDING_AUDIO_MODE_KEYS["img2img.audio"].includes(key) && typeof value === "string"));
    return Object.keys(allowed).length ? { arch, keys: allowed } : null;
  } catch {
    return null;
  }
}

export function writeHeldAudioMode(storage: Pick<Storage, "setItem" | "removeItem">, held: HeldAudioMode | null): void {
  try {
    if (held) storage.setItem(HELD_AUDIO_MODE_STORAGE_KEY, JSON.stringify(held));
    else storage.removeItem(HELD_AUDIO_MODE_STORAGE_KEY);
  } catch {
    // Storage unavailable: the held keys still apply for this page.
  }
}

/** Re-applies held mode keys once `audio_defaults_arch` is their architecture; `held` is null afterwards. */
export function reapplyHeldAudioMode<P extends { audio_defaults_arch?: string | null }>(
  params: P,
  held: HeldAudioMode | null,
): { params: P; held: HeldAudioMode | null } {
  if (!held || params.audio_defaults_arch !== held.arch) return { params, held };
  return { params: { ...params, ...held.keys }, held: null };
}

/** A held value for `arch`, for dispatch before the overlay has re-run. */
export function heldModeValue(held: HeldAudioMode | null, arch: string, key: string): unknown {
  return held && held.arch === arch ? held.keys[key] : undefined;
}

/** Receiver reset first, then the record's params. */
export function applyPendingPatch<P extends object>(prev: P, reset: Partial<P>, patch: Record<string, unknown>): P {
  return { ...prev, ...reset, ...patch } as P;
}

/** What Outpaint does to a new input clip before a sent trim applies. */
export const OUTPAINT_VIDEO_PLACEMENT_RESET = { input_offset_frames: 0, input_trim_start_frames: 0, input_trim_end_frames: 0 };

/** Outpaint's patch for a video record: the placement keys only, and the source frame count when known. */
export function pendingOutpaintVideoPatch(record: PendingMediaRecord): { params: Record<string, number>; clipFrames: number | null } {
  const params: Record<string, number> = {};
  for (const key of Object.keys(OUTPAINT_VIDEO_PLACEMENT_RESET)) {
    const value = record.params[key];
    if (typeof value === "number" && Number.isInteger(value) && value >= 0) params[key] = value;
  }
  const frames = record.video?.numFrames;
  return { params, clipFrames: typeof frames === "number" && Number.isInteger(frames) && frames >= 1 ? frames : null };
}

/**
 * Inpaint derives the trim and range from the clip's measured length and the
 * loaded model's frame grid, so a sent clip waits for its own metadata, the
 * panel's param restores and a loaded model that serves temporal inpaint
 * (another video model's grid would consume the hold).
 */
export function temporalInpaintSendReady(state: {
  isInitialLoad: boolean;
  defaultsLoaded: boolean;
  clipMatches: boolean;
  durationSec: number | null;
  temporalInpaint: boolean;
}): boolean {
  return !state.isInitialLoad && state.defaultsLoaded && state.clipMatches && state.durationSec != null && state.durationSec > 0
    && state.temporalInpaint;
}

export interface ClipSignature {
  name: string;
  size: number;
  lastModified: number;
}

const isClipSignature = (v: unknown): v is ClipSignature =>
  !!v && typeof v === "object" && typeof (v as ClipSignature).name === "string"
  && typeof (v as ClipSignature).size === "number" && typeof (v as ClipSignature).lastModified === "number";

export const sameClip = (a: ClipSignature | null | undefined, b: ClipSignature | null | undefined) =>
  !!a && !!b && a.name === b.name && a.size === b.size && a.lastModified === b.lastModified;

/**
 * A sent clip not yet applied (no temporal-inpaint model loaded). Kept until it
 * is applied, replaced or dropped (upload, Clear, Reset): the clip signature
 * keeps it off any other clip, so it has no expiry; `createdAt` is informational.
 */
export interface HeldInpaintVideoSend {
  clip: ClipSignature;
  frames: { start: number; end: number } | null;
  range: AudioTimeRange | null;
  numFrames: number | null;
  createdAt: number;
}

/** Mirrored to localStorage so a hold outlives a tab switch or reload; never sent to the backend. */
export const HELD_INPAINT_VIDEO_STORAGE_KEY = "inpaint_held_video_send";

const isFrameSpan = (v: unknown): v is { start: number; end: number } =>
  !!v && typeof v === "object" && Number.isInteger((v as { start: unknown }).start) && Number.isInteger((v as { end: unknown }).end)
  && (v as { start: number }).start >= 0 && (v as { end: number }).end > (v as { start: number }).start;

export function readHeldInpaintVideoSend(storage: Pick<Storage, "getItem">): HeldInpaintVideoSend | null {
  try {
    const parsed = JSON.parse(storage.getItem(HELD_INPAINT_VIDEO_STORAGE_KEY) ?? "null") as Partial<HeldInpaintVideoSend> | null;
    const clip = parsed?.clip;
    if (!isClipSignature(clip) || typeof parsed?.createdAt !== "number") return null;
    const frames = parsed.frames == null ? null : isFrameSpan(parsed.frames) ? parsed.frames : undefined;
    const range = parsed.range == null ? null
      : Number.isFinite(parsed.range.start) && Number.isFinite(parsed.range.end) && parsed.range.end > parsed.range.start ? parsed.range : undefined;
    const numFrames = parsed.numFrames == null ? null : Number.isInteger(parsed.numFrames) && parsed.numFrames >= 1 ? parsed.numFrames : undefined;
    if (frames === undefined || range === undefined || numFrames === undefined) return null;
    return { clip: { name: clip.name, size: clip.size, lastModified: clip.lastModified }, frames, range, numFrames, createdAt: parsed.createdAt };
  } catch {
    return null;
  }
}

function writeJson(storage: Pick<Storage, "setItem" | "removeItem">, key: string, value: unknown): void {
  try {
    if (value) storage.setItem(key, JSON.stringify(value));
    else storage.removeItem(key);
  } catch {
    // Storage unavailable: the value still applies for this page.
  }
}

export function writeHeldInpaintVideoSend(storage: Pick<Storage, "setItem" | "removeItem">, held: HeldInpaintVideoSend | null): void {
  writeJson(storage, HELD_INPAINT_VIDEO_STORAGE_KEY, held);
}

/**
 * What a received clip is, beyond the playable file loaded into the panel: the
 * file the generation request uploads (`uploadUrl`, the original when it differs
 * from the playable one) and its frame rate. Tied to the loaded clip's signature.
 */
export interface SentVideoSource {
  clip: ClipSignature;
  uploadUrl: string | null;
  fps: number | null;
}

export const SENT_VIDEO_SOURCE_STORAGE_KEYS = {
  inpaint: "inpaint_sent_video_source",
  outpaint: "outpaint_sent_video_source",
} as const;

/** The source a record describes once its playable file is loaded as `clip`. */
export function sentVideoSourceFor(record: Pick<PendingMediaRecord, "url" | "video">, clip: ClipSignature): SentVideoSource {
  const master = record.video?.masterUrl;
  const fps = record.video?.fps;
  return {
    clip,
    uploadUrl: typeof master === "string" && master && master !== record.url ? master : null,
    fps: typeof fps === "number" && Number.isFinite(fps) && fps > 0 ? fps : null,
  };
}

/** What a generation request uploads: the sent original for the clip it came with, else the loaded file. */
export function videoUploadFor(source: SentVideoSource | null, file: File | null, clip: ClipSignature | null): File | string | null {
  if (!file) return null;
  return source?.uploadUrl && sameClip(source.clip, clip) ? source.uploadUrl : file;
}

/** The source only while it describes the loaded clip. */
export function sentVideoSourceForClip(source: SentVideoSource | null, clip: ClipSignature | null): SentVideoSource | null {
  return source && sameClip(source.clip, clip) ? source : null;
}

export function readSentVideoSource(storage: Pick<Storage, "getItem">, key: string): SentVideoSource | null {
  try {
    const parsed = JSON.parse(storage.getItem(key) ?? "null") as Partial<SentVideoSource> | null;
    if (!parsed || !isClipSignature(parsed.clip)) return null;
    const uploadUrl = typeof parsed.uploadUrl === "string" && parsed.uploadUrl ? parsed.uploadUrl : null;
    const fps = typeof parsed.fps === "number" && Number.isFinite(parsed.fps) && parsed.fps > 0 ? parsed.fps : null;
    return { clip: parsed.clip, uploadUrl, fps };
  } catch {
    return null;
  }
}

export function writeSentVideoSource(storage: Pick<Storage, "setItem" | "removeItem">, key: string, source: SentVideoSource | null): void {
  writeJson(storage, key, source);
}

/** Factual note when the clip's own rate differs from the rate the panel maps frames to time with. */
export function frameRateMismatchNote(clipFps: number | null, panelFps: number | null | undefined, clipFramesSet = false): string | null {
  if (!clipFps || !panelFps || Math.abs(clipFps - panelFps) < 1e-3) return null;
  const f = (v: number) => String(Number(v.toFixed(3)));
  return `The sent clip runs at ${f(clipFps)} fps; this panel converts frames to time at ${f(panelFps)} fps, `
    + "so times shown here differ from the clip's own." + (clipFramesSet ? " Frame numbers are the clip's frames." : "");
}

/**
 * A sent clip's Outpaint placement, held until that clip is the loaded one. Mirrored
 * to localStorage, written before the clip loads, so an unmount mid-load cannot lose
 * it; the clip signature keeps it off any other clip.
 */
export interface HeldOutpaintVideoPatch {
  clip: ClipSignature;
  params: Record<string, number>;
  clipFrames: number | null;
  createdAt: number;
}

export const HELD_OUTPAINT_VIDEO_STORAGE_KEY = "outpaint_held_video_patch";

export function readHeldOutpaintVideoPatch(storage: Pick<Storage, "getItem">): HeldOutpaintVideoPatch | null {
  try {
    const parsed = JSON.parse(storage.getItem(HELD_OUTPAINT_VIDEO_STORAGE_KEY) ?? "null") as Partial<HeldOutpaintVideoPatch> | null;
    if (!parsed || !isClipSignature(parsed.clip) || typeof parsed.createdAt !== "number" || !parsed.params || typeof parsed.params !== "object") return null;
    const params: Record<string, number> = {};
    for (const key of Object.keys(OUTPAINT_VIDEO_PLACEMENT_RESET)) {
      const value = (parsed.params as Record<string, unknown>)[key];
      if (typeof value === "number" && Number.isInteger(value) && value >= 0) params[key] = value;
    }
    const clipFrames = parsed.clipFrames == null ? null : Number.isInteger(parsed.clipFrames) && parsed.clipFrames >= 1 ? parsed.clipFrames : undefined;
    if (clipFrames === undefined) return null;
    return { clip: parsed.clip, params, clipFrames, createdAt: parsed.createdAt };
  } catch {
    return null;
  }
}

export function writeHeldOutpaintVideoPatch(storage: Pick<Storage, "setItem" | "removeItem">, held: HeldOutpaintVideoPatch | null): void {
  writeJson(storage, HELD_OUTPAINT_VIDEO_STORAGE_KEY, held);
}
