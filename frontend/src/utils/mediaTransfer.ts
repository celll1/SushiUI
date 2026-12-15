// Pending media sends to a generation panel: persisted until the receiving panel takes them,
// so a send to a tab that is not mounted is read when it mounts (design doc §4).
import { useEffect, useRef } from "react";
import { type DBSchema, type IDBPDatabase, openDB } from "idb";
import type { AudioTimeRange } from "./audioWaveform";

export type PendingMediaSlot = "img2img.audio" | "outpaint.audio" | "txt2img.reference_video" | "img2img.reference_video";

/** Window events that announce a record; the reference-video slots share the pre-existing event. */
export const PENDING_MEDIA_EVENTS: Record<PendingMediaSlot, string> = {
  "img2img.audio": "img2img_input_audio_updated",
  "outpaint.audio": "outpaint_input_audio_updated",
  "txt2img.reference_video": "h3_reference_video_updated",
  "img2img.reference_video": "h3_reference_video_updated",
};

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

/**
 * Takes the slot's record on mount and on its event, once. A record taken after the
 * receiver unmounted is put back for the next mount.
 */
export function usePendingMedia(
  slot: PendingMediaSlot,
  onRecord: (record: PendingMediaRecord) => void | Promise<void>,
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
          return latest.current(record);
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
  "outpaint.audio": ["prompt", "input_offset_sec", "input_trim_start_sec", "input_trim_end_sec"],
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
