import type { AudioPeaksQuery } from "../../utils/api";
import { type PeakBlock, type PeaksMeta, type PeaksSource, createLruCache } from "../media/peaksSource";

export const STUDIO_PEAKS_MIN_BUCKETS = 16;
export const STUDIO_WAVE_MAX_CANVAS = 4096;

export interface ClipPeaksPlan {
  /** Fetched source span: the clip's range cut at the media end. */
  start: number;
  end: number;
  /** The clip's whole source range, which the canvas columns cover; columns past the media end stay empty. */
  viewStart: number;
  viewEnd: number;
  buckets: number;
  /** Canvas width in device pixels (one column each). */
  canvasWidth: number;
}

export interface ClipPeaksInput {
  sourceIn: number;
  duration: number;
  /** Drawn width in CSS px. */
  widthCss: number;
  dpr: number;
  maxBuckets: number;
  /** Decoded media length; the range is cut there because the peaks API refuses to read past it. */
  mediaDuration?: number | null;
}

/**
 * The source range a clip shows, with the bucket count rounded up to a power
 * of two of its device width, so zooming refetches only when the width
 * crosses a power of two.
 */
export function planClipPeaks({ sourceIn, duration, widthCss, dpr, maxBuckets, mediaDuration }: ClipPeaksInput): ClipPeaksPlan | null {
  const viewStart = sourceIn;
  const viewEnd = sourceIn + duration;
  const start = Math.max(0, viewStart);
  const end = mediaDuration != null && mediaDuration > 0 ? Math.min(viewEnd, mediaDuration) : viewEnd;
  if (!Number.isFinite(start) || !Number.isFinite(end) || !(end > start) || !(widthCss > 0)) return null;
  const device = Math.max(1, Math.ceil(widthCss * (dpr > 0 ? dpr : 1)));
  const fetchedDevice = Math.max(1, Math.ceil((device * (end - start)) / (viewEnd - viewStart)));
  const cap = Math.max(1, Math.floor(maxBuckets));
  const buckets = Math.min(Math.max(STUDIO_PEAKS_MIN_BUCKETS, 2 ** Math.ceil(Math.log2(fetchedDevice))), cap);
  return { start, end, viewStart, viewEnd, buckets, canvasWidth: Math.min(device, STUDIO_WAVE_MAX_CANVAS) };
}

const abortError = () => new DOMException("Aborted", "AbortError");

export interface ConcurrencyLimiter {
  /** Runs `task` when a slot is free; a queued task whose signal aborts is dropped and rejects with AbortError. */
  schedule<T>(task: () => Promise<T>, signal?: AbortSignal): Promise<T>;
  readonly active: number;
  readonly queued: number;
}

export function createConcurrencyLimiter(maxConcurrent: number): ConcurrencyLimiter {
  const limit = Math.max(1, Math.floor(maxConcurrent));
  const queue: Array<() => void> = [];
  let active = 0;
  const pump = () => {
    while (active < limit && queue.length) queue.shift()!();
  };
  return {
    schedule<T>(task: () => Promise<T>, signal?: AbortSignal): Promise<T> {
      if (signal?.aborted) return Promise.reject(abortError());
      return new Promise<T>((resolve, reject) => {
        const start = () => {
          signal?.removeEventListener("abort", onAbort);
          active++;
          let running: Promise<T>;
          try {
            running = task();
          } catch (error) {
            running = Promise.reject(error);
          }
          running.then(resolve, reject).finally(() => {
            active--;
            pump();
          });
        };
        const onAbort = () => {
          const index = queue.indexOf(start);
          if (index < 0) return;
          queue.splice(index, 1);
          reject(abortError());
        };
        signal?.addEventListener("abort", onAbort, { once: true });
        queue.push(start);
        pump();
      });
    },
    get active() {
      return active;
    },
    get queued() {
      return queue.length;
    },
  };
}

export type PeaksFetcher<R> = (imageId: number, query: AudioPeaksQuery, signal?: AbortSignal) => Promise<R>;

export function peaksQueryKey(imageId: number, query: AudioPeaksQuery): string {
  const num = (v: number | undefined) => (v == null ? "" : v.toFixed(6));
  return `${imageId}|${num(query.start)}|${num(query.end)}|${query.buckets ?? ""}|${query.channels ?? ""}`;
}

/**
 * One fetcher shared by every timeline clip: identical queries share one
 * request and a bounded response cache, and at most `maxConcurrent` requests
 * run. A request is aborted only when every caller waiting on it aborted.
 */
export function createPeaksFetchScheduler<R>(fetcher: PeaksFetcher<R>, options: { maxConcurrent: number; cacheSize: number }): PeaksFetcher<R> {
  const limiter = createConcurrencyLimiter(options.maxConcurrent);
  const cache = createLruCache<R>(options.cacheSize);
  const inflight = new Map<string, { promise: Promise<R>; controller: AbortController; waiters: number }>();

  return (imageId, query, signal) => {
    const key = peaksQueryKey(imageId, query);
    const hit = cache.get(key);
    if (hit !== undefined) return Promise.resolve(hit);
    if (signal?.aborted) return Promise.reject(abortError());
    let entry = inflight.get(key);
    if (!entry) {
      const controller = new AbortController();
      const promise = limiter.schedule(() => fetcher(imageId, query, controller.signal), controller.signal).then((response) => {
        cache.set(key, response);
        return response;
      });
      const created = { promise, controller, waiters: 0 };
      inflight.set(key, created);
      promise.catch(() => {}).finally(() => {
        if (inflight.get(key) === created) inflight.delete(key);
      });
      entry = created;
    }
    const shared = entry;
    shared.waiters++;
    return new Promise<R>((resolve, reject) => {
      let done = false;
      const leave = () => {
        done = true;
        shared.waiters--;
        signal?.removeEventListener("abort", onAbort);
      };
      const onAbort = () => {
        if (done) return;
        leave();
        if (shared.waiters === 0) {
          shared.controller.abort();
          if (inflight.get(key) === shared) inflight.delete(key);
        }
        reject(abortError());
      };
      signal?.addEventListener("abort", onAbort, { once: true });
      shared.promise.then(
        (value) => {
          if (done) return;
          leave();
          resolve(value);
        },
        (error) => {
          if (done) return;
          leave();
          reject(error);
        },
      );
    });
  };
}

export interface KeyedPool<V> {
  acquire(key: string): { value: V; release(): void };
  /** Disposes the unreferenced values now and the referenced ones when their last holder releases them. */
  clear(): void;
  readonly size: number;
}

/** Shared values by key with reference counts; at most `idleCapacity` unreferenced values are kept, oldest disposed first. */
export function createKeyedPool<V>(create: (key: string) => V, dispose: (value: V) => void, idleCapacity: number): KeyedPool<V> {
  const entries = new Map<string, { value: V; refs: number; drain: boolean }>();
  const idle = new Map<string, true>();
  return {
    acquire(key) {
      let entry = entries.get(key);
      if (!entry) {
        entry = { value: create(key), refs: 0, drain: false };
        entries.set(key, entry);
      }
      const held = entry;
      held.refs++;
      held.drain = false;
      idle.delete(key);
      let released = false;
      return {
        value: held.value,
        release() {
          if (released) return;
          released = true;
          held.refs--;
          if (held.refs > 0 || entries.get(key) !== held) return;
          if (held.drain) {
            entries.delete(key);
            dispose(held.value);
            return;
          }
          idle.set(key, true);
          while (idle.size > Math.max(0, idleCapacity)) {
            const oldest = idle.keys().next().value as string;
            idle.delete(oldest);
            const victim = entries.get(oldest);
            entries.delete(oldest);
            if (victim) dispose(victim.value);
          }
        },
      };
    },
    clear() {
      idle.clear();
      entries.forEach((entry, key) => {
        if (entry.refs > 0) {
          entry.drain = true;
          return;
        }
        entries.delete(key);
        dispose(entry.value);
      });
    },
    get size() {
      return entries.size;
    },
  };
}

/** `source` whose first load waits for a limiter slot (browser decodes are memory- and CPU-heavy). */
export function withLoadLimit(source: PeaksSource, limiter: ConcurrencyLimiter): PeaksSource {
  let loading: Promise<PeaksMeta> | null = null;
  return {
    origin: source.origin,
    maxBuckets: source.maxBuckets,
    load: () => (loading ??= limiter.schedule(() => source.load())),
    peek: (request) => source.peek(request),
    request: (request) => source.request(request),
    overview: (channels) => source.overview(channels),
    dispose: () => source.dispose(),
  };
}

/** Min/max per column over [start, end) from the first block covering each column; NaN where none does. */
export function clipPeakColumns(blocks: readonly PeakBlock[], start: number, end: number, columns: number): { min: Float32Array; max: Float32Array } {
  const count = Math.max(0, Math.floor(columns));
  const min = new Float32Array(count).fill(NaN);
  const max = new Float32Array(count).fill(NaN);
  if (!(end > start) || count === 0) return { min, max };
  const span = (end - start) / count;
  for (let c = 0; c < count; c++) {
    const t0 = start + c * span;
    const t1 = t0 + span;
    for (const block of blocks) {
      let lo = Infinity;
      let hi = -Infinity;
      if (block.kind === "peaks") {
        if (t1 <= block.start || t0 >= block.end || block.buckets <= 0) continue;
        const bucketSpan = (block.end - block.start) / block.buckets;
        const b0 = Math.max(0, Math.floor((t0 - block.start) / bucketSpan));
        const b1 = Math.min(block.buckets - 1, Math.max(b0, Math.ceil((t1 - block.start) / bucketSpan) - 1));
        for (let lane = 0; lane < block.min.length; lane++) {
          for (let b = b0; b <= b1; b++) {
            const l = block.min[lane][b];
            const h = block.max[lane][b];
            if (Number.isFinite(l) && l < lo) lo = l;
            if (Number.isFinite(h) && h > hi) hi = h;
          }
        }
      } else {
        const length = block.data[0]?.length ?? 0;
        const i0 = Math.max(0, Math.floor((t0 - block.start) * block.sampleRate));
        const i1 = Math.min(length - 1, Math.ceil((t1 - block.start) * block.sampleRate));
        for (let lane = 0; lane < block.data.length; lane++) {
          for (let i = i0; i <= i1; i++) {
            const v = block.data[lane][i];
            if (v < lo) lo = v;
            if (v > hi) hi = v;
          }
        }
      }
      if (lo <= hi) {
        min[c] = lo;
        max[c] = hi;
        break;
      }
    }
  }
  return { min, max };
}
