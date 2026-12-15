import {
  type PeakLevel,
  type PeakRequest,
  computeBucketPeaks,
  peakForSamples,
  reducePeakLevels,
} from "../../utils/audioWaveform";
import { type AudioPeaksQuery, type AudioPeaksResponse, getAudioPeaks } from "../../utils/api";

export type { PeakRequest } from "../../utils/audioWaveform";

export interface PeaksMeta {
  duration: number;
  sampleRate: number;
  channels: number;
}

/** Per-lane min/max over [start, end) in `buckets` equal columns; NaN marks a column with no samples. */
export interface PeakColumnsBlock {
  kind: "peaks";
  start: number;
  end: number;
  buckets: number;
  min: Float32Array[];
  max: Float32Array[];
}

/** Per-lane raw samples for views finer than one sample per column; `start` is the time of data[0]. */
export interface PeakSamplesBlock {
  kind: "samples";
  start: number;
  sampleRate: number;
  data: Float32Array[];
}

export type PeakBlock = PeakColumnsBlock | PeakSamplesBlock;

/** Waveform data for a view, independent of where it is computed. */
export interface PeaksSource {
  readonly origin: "client" | "server";
  /** Largest `buckets` a request may carry. */
  readonly maxBuckets: number;
  /** Shared across callers; rejects when the audio cannot be read or decoded. */
  load(): Promise<PeaksMeta>;
  /** Block for exactly this request when it is available without waiting. */
  peek(request: PeakRequest): PeakBlock | null;
  /** Resolves null when a newer request or dispose() supersedes it. */
  request(request: PeakRequest): Promise<PeakBlock | null>;
  /** Whole-clip block used while a view request is pending. */
  overview(channels: PeakRequest["channels"]): PeakBlock | null;
  dispose(): void;
}

export interface LruCache<V> {
  get(key: string): V | undefined;
  set(key: string, value: V): void;
  clear(): void;
  keys(): string[];
}

export function createLruCache<V>(capacity: number): LruCache<V> {
  const entries = new Map<string, V>();
  return {
    get(key) {
      if (!entries.has(key)) return undefined;
      const value = entries.get(key) as V;
      entries.delete(key);
      entries.set(key, value);
      return value;
    },
    set(key, value) {
      entries.delete(key);
      entries.set(key, value);
      while (entries.size > capacity) entries.delete(entries.keys().next().value as string);
    },
    clear: () => entries.clear(),
    keys: () => [...entries.keys()],
  };
}

export function peakRequestKey(request: PeakRequest): string {
  return `${request.channels}:${request.start.toFixed(6)}:${request.end.toFixed(6)}:${request.buckets}`;
}

/** Merges lanes into one (min of mins, max of maxes). */
export function mergePeakLanes(block: PeakColumnsBlock): PeakColumnsBlock {
  if (block.min.length <= 1) return block;
  const min = new Float32Array(block.buckets);
  const max = new Float32Array(block.buckets);
  for (let b = 0; b < block.buckets; b++) {
    let lo = Infinity;
    let hi = -Infinity;
    for (let c = 0; c < block.min.length; c++) {
      if (block.min[c][b] < lo) lo = block.min[c][b];
      if (block.max[c][b] > hi) hi = block.max[c][b];
    }
    min[b] = lo === Infinity ? NaN : lo;
    max[b] = hi === -Infinity ? NaN : hi;
  }
  return { ...block, min: [min], max: [max] };
}

export function peaksResponseToBlock(response: AudioPeaksResponse): PeakColumnsBlock {
  const buckets = response.buckets;
  const lanes = response.peaks.map((lane) => {
    const min = new Float32Array(buckets).fill(NaN);
    const max = new Float32Array(buckets).fill(NaN);
    lane.slice(0, buckets).forEach((pair, b) => {
      if (Array.isArray(pair) && Number.isFinite(pair[0]) && Number.isFinite(pair[1])) {
        min[b] = pair[0];
        max[b] = pair[1];
      }
    });
    return { min, max };
  });
  return { kind: "peaks", start: response.start, end: response.end, buckets, min: lanes.map((l) => l.min), max: lanes.map((l) => l.max) };
}

const isAbort = (error: unknown): boolean =>
  !!error && typeof error === "object" && ((error as { name?: string }).name === "AbortError" || (error as { name?: string }).name === "CanceledError");

// Fixed decode rate so the peak tables have one sample clock regardless of the output device.
const DECODE_SAMPLE_RATE = 48000;
const BASE_BUCKET = 32;
const LEVEL_FACTOR = 32;
const PEAK_SLICE_SAMPLES = 1 << 22;
const CLIENT_CACHE_SIZE = 8;

const yieldToBrowser = () => new Promise<void>((resolve) => setTimeout(resolve, 0));

interface DecodedClip {
  /** Empty when only the peak levels are kept. */
  channels: Float32Array[];
  channelCount: number;
  length: number;
  sampleRate: number;
  duration: number;
  levels: PeakLevel[];
}

export interface ClientPeaksOptions {
  decode?: (bytes: ArrayBuffer) => Promise<{ numberOfChannels: number; sampleRate: number; duration: number; getChannelData(channel: number): Float32Array }>;
  /** Drop the decoded PCM once the levels are built (about 1/16 of its size): columns narrower than one base bucket show that bucket, and no raw-sample blocks are served. */
  peaksOnly?: boolean;
}

/** Decodes the whole clip in the browser (48 kHz) and serves views from a min/max pyramid. */
export function clientPeaksSource(input: File | Blob | string, options: ClientPeaksOptions = {}): PeaksSource {
  const controller = new AbortController();
  const cache = createLruCache<PeakBlock>(CLIENT_CACHE_SIZE);
  let clip: DecodedClip | null = null;
  let loading: Promise<PeaksMeta> | null = null;

  const decode = options.decode ?? (async (bytes: ArrayBuffer) => new OfflineAudioContext(1, 1, DECODE_SAMPLE_RATE).decodeAudioData(bytes));

  const load = async (): Promise<PeaksMeta> => {
    const signal = controller.signal;
    let bytes: ArrayBuffer;
    if (typeof input === "string") {
      const response = await fetch(input, { signal });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      bytes = await response.arrayBuffer();
    } else {
      bytes = await input.arrayBuffer();
    }
    if (signal.aborted) throw new DOMException("Aborted", "AbortError");
    const buffer = await decode(bytes);
    if (signal.aborted) throw new DOMException("Aborted", "AbortError");
    const channels = Array.from({ length: buffer.numberOfChannels }, (_, c) => buffer.getChannelData(c));
    const count = Math.ceil((channels[0]?.length ?? 0) / BASE_BUCKET);
    const base: PeakLevel = {
      bucket: BASE_BUCKET,
      min: channels.map(() => new Float32Array(count)),
      max: channels.map(() => new Float32Array(count)),
    };
    const bucketsPerSlice = Math.max(1, Math.floor(PEAK_SLICE_SAMPLES / BASE_BUCKET));
    for (let from = 0; from < count; from += bucketsPerSlice) {
      const to = Math.min(count, from + bucketsPerSlice);
      channels.forEach((data, c) => computeBucketPeaks(data, BASE_BUCKET, from, to, base.min[c], base.max[c]));
      await yieldToBrowser();
      if (signal.aborted) throw new DOMException("Aborted", "AbortError");
    }
    clip = {
      channels: options.peaksOnly ? [] : channels,
      channelCount: channels.length,
      length: channels[0]?.length ?? 0,
      sampleRate: buffer.sampleRate,
      duration: buffer.duration,
      levels: reducePeakLevels(base, LEVEL_FACTOR),
    };
    return { duration: buffer.duration, sampleRate: buffer.sampleRate, channels: channels.length };
  };

  const lanesFor = (channels: PeakRequest["channels"], count: number): number[][] =>
    channels === "merged" || count === 1 ? [Array.from({ length: count }, (_, c) => c)] : Array.from({ length: count }, (_, c) => [c]);

  const compute = (request: PeakRequest): PeakBlock | null => {
    if (!clip || !(request.end > request.start) || !(request.buckets >= 1)) return null;
    const { channels, sampleRate: sr, levels, length } = clip;
    const pcm = channels.length > 0;
    const lanes = lanesFor(request.channels, clip.channelCount);
    const secondsPerBucket = (request.end - request.start) / request.buckets;
    const samplesPerBucket = secondsPerBucket * sr;
    const peakSpan = pcm ? samplesPerBucket : Math.max(samplesPerBucket, levels[0]?.bucket ?? BASE_BUCKET);
    if (samplesPerBucket < 1 && pcm) {
      const i0 = Math.min(Math.max(Math.floor(request.start * sr) - 1, 0), Math.max(0, length - 1));
      const i1 = Math.min(Math.max(Math.ceil(request.end * sr) + 1, 0), Math.max(0, length - 1));
      const data = lanes.map((idx) => {
        const out = new Float32Array(Math.max(0, i1 - i0 + 1));
        for (let i = i0; i <= i1; i++) {
          let v = 0;
          for (const c of idx) v += channels[c][i];
          out[i - i0] = v / idx.length;
        }
        return out;
      });
      return { kind: "samples", start: i0 / sr, sampleRate: sr, data };
    }
    const min = lanes.map(() => new Float32Array(request.buckets).fill(NaN));
    const max = lanes.map(() => new Float32Array(request.buckets).fill(NaN));
    for (let b = 0; b < request.buckets; b++) {
      const s0 = (request.start + b * secondsPerBucket) * sr;
      if (s0 >= length) break;
      lanes.forEach((idx, lane) => {
        const peak = peakForSamples(channels, levels, idx, s0, s0 + peakSpan);
        if (peak) {
          min[lane][b] = peak[0];
          max[lane][b] = peak[1];
        }
      });
    }
    return { kind: "peaks", start: request.start, end: request.end, buckets: request.buckets, min, max };
  };

  const peek = (request: PeakRequest): PeakBlock | null => {
    const key = peakRequestKey(request);
    const cached = cache.get(key);
    if (cached) return cached;
    const block = compute(request);
    if (block) cache.set(key, block);
    return block;
  };

  return {
    origin: "client",
    maxBuckets: Infinity,
    load: () => (loading ??= load()),
    peek,
    request: async (request) => peek(request),
    overview: () => null,
    dispose: () => {
      controller.abort();
      cache.clear();
      clip = null;
    },
  };
}

export interface ServerPeaksOptions {
  /** `limits.max_buckets` from GET /schema/media-analysis-defaults. */
  maxBuckets: number;
  /** Buckets of the whole-clip overview, e.g. `defaults.buckets` from the same endpoint. */
  overviewBuckets: number;
  debounceMs?: number;
  cacheSize?: number;
  fetchPeaks?: (imageId: number, query: AudioPeaksQuery, signal?: AbortSignal) => Promise<AudioPeaksResponse>;
}

interface PendingRequest {
  key: string;
  promise: Promise<PeakBlock | null>;
  resolve: (block: PeakBlock | null) => void;
  controller: AbortController;
  timer: ReturnType<typeof setTimeout> | null;
}

/**
 * Peaks from GET /images/{id}/audio/peaks. View requests are debounced; a new
 * view aborts the previous one, an identical pending view shares its promise.
 */
export function serverPeaksSource(imageId: number, options: ServerPeaksOptions): PeaksSource {
  const debounceMs = options.debounceMs ?? 120;
  const fetchPeaks = options.fetchPeaks ?? getAudioPeaks;
  const maxBuckets = Math.max(1, Math.floor(options.maxBuckets));
  const overviewBuckets = Math.min(Math.max(1, Math.round(options.overviewBuckets)), maxBuckets);
  const cache = createLruCache<PeakBlock>(options.cacheSize ?? 16);
  const loadController = new AbortController();
  let loading: Promise<PeaksMeta> | null = null;
  let overviewBlock: PeakColumnsBlock | null = null;
  let mergedOverview: PeakColumnsBlock | null = null;
  let pending: PendingRequest | null = null;
  let disposed = false;

  const cancelPending = () => {
    if (!pending) return;
    if (pending.timer != null) clearTimeout(pending.timer);
    pending.controller.abort();
    pending.resolve(null);
    pending = null;
  };

  const load = async (): Promise<PeaksMeta> => {
    const response = await fetchPeaks(imageId, { start: 0, buckets: overviewBuckets, channels: "split" }, loadController.signal);
    overviewBlock = peaksResponseToBlock(response);
    mergedOverview = null;
    cache.set(peakRequestKey({ start: response.start, end: response.end, buckets: response.buckets, channels: "split" }), overviewBlock);
    return {
      duration: response.duration,
      sampleRate: response.sample_rate,
      channels: Number.isFinite(response.channels) && response.channels > 0 ? response.channels : response.peaks.length,
    };
  };

  const clampRequest = (request: PeakRequest): PeakRequest => ({ ...request, buckets: Math.min(Math.max(1, Math.round(request.buckets)), maxBuckets) });

  const request = (raw: PeakRequest): Promise<PeakBlock | null> => {
    if (disposed) return Promise.resolve(null);
    const req = clampRequest(raw);
    const key = peakRequestKey(req);
    const cached = cache.get(key);
    if (cached) return Promise.resolve(cached);
    if (pending && pending.key === key) return pending.promise;
    cancelPending();
    let resolve!: (block: PeakBlock | null) => void;
    let reject!: (error: unknown) => void;
    const promise = new Promise<PeakBlock | null>((yes, no) => {
      resolve = yes;
      reject = no;
    });
    const entry: PendingRequest = { key, promise, resolve, controller: new AbortController(), timer: null };
    entry.timer = setTimeout(() => {
      entry.timer = null;
      fetchPeaks(imageId, { start: req.start, end: req.end, buckets: req.buckets, channels: req.channels }, entry.controller.signal)
        .then((response) => {
          if (entry.controller.signal.aborted) return resolve(null);
          const block = peaksResponseToBlock(response);
          cache.set(key, block);
          resolve(block);
        })
        .catch((error) => (entry.controller.signal.aborted || isAbort(error) ? resolve(null) : reject(error)))
        .finally(() => {
          if (pending === entry) pending = null;
        });
    }, debounceMs);
    pending = entry;
    return promise;
  };

  return {
    origin: "server",
    maxBuckets,
    load: () => (loading ??= load()),
    peek: (req) => cache.get(peakRequestKey(clampRequest(req))) ?? null,
    request,
    overview: (channels) => {
      if (!overviewBlock || channels === "split") return overviewBlock;
      return (mergedOverview ??= mergePeakLanes(overviewBlock));
    },
    dispose: () => {
      disposed = true;
      cancelPending();
      loadController.abort();
      cache.clear();
    },
  };
}

export type PeaksSourceKind = "server" | "client" | "duration";

export interface PeaksSourcePlanInput {
  /** Gallery id, or null for media that is not a gallery row. */
  imageId: number | null;
  /** Fetchable media URL for a browser decode, or null. */
  url: string | null;
  /** The server bucket caps; undefined while they load, null when they could not be loaded. */
  serverLimits: { maxBuckets: number; overviewBuckets: number } | null | undefined;
}

/**
 * Waveform sources in fallback order: the analysis API for a gallery row, a
 * browser decode of the file, then a bare timeline. Null while a gallery row
 * waits for the server limits.
 */
export function peaksSourcePlan({ imageId, url, serverLimits }: PeaksSourcePlanInput): PeaksSourceKind[] | null {
  if (imageId != null && serverLimits === undefined) return null;
  const plan: PeaksSourceKind[] = [];
  if (imageId != null && serverLimits) plan.push("server");
  if (url) plan.push("client");
  plan.push("duration");
  return plan;
}

/** A timeline of `duration` seconds with no waveform lanes (a video without an audio track). */
export function durationOnlySource(duration: number): PeaksSource {
  const meta: PeaksMeta = { duration, sampleRate: 0, channels: 0 };
  return {
    origin: "client",
    maxBuckets: 1,
    load: () => Promise.resolve(meta),
    peek: () => null,
    request: () => Promise.resolve(null),
    overview: () => null,
    dispose: () => {},
  };
}

/**
 * `source` on a timeline of `duration` seconds (the video's). Requests are cut
 * at the audio's own end, which the peaks API refuses to read past. Disposing
 * the result leaves `source` to its owner.
 */
export function withTimelineDuration(source: PeaksSource, duration: number): PeaksSource {
  let audioEnd = 0;
  const fit = (request: PeakRequest): PeakRequest | null => {
    if (!(audioEnd > 0) || request.end <= audioEnd) return request;
    if (request.start >= audioEnd) return null;
    const buckets = Math.max(1, Math.round((request.buckets * (audioEnd - request.start)) / (request.end - request.start)));
    return { ...request, end: audioEnd, buckets };
  };
  return {
    origin: source.origin,
    maxBuckets: source.maxBuckets,
    load: async () => {
      const meta = await source.load();
      audioEnd = meta.duration;
      return { ...meta, duration };
    },
    peek: (request) => {
      const fitted = fit(request);
      return fitted ? source.peek(fitted) : null;
    },
    request: (request) => {
      const fitted = fit(request);
      return fitted ? source.request(fitted) : Promise.resolve(null);
    },
    overview: (channels) => source.overview(channels),
    dispose: () => {},
  };
}
