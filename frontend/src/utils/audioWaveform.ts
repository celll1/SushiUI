// Pure time/peak arithmetic for components/media/WaveformTimeline.tsx and its sources.

export interface AudioTimeRange {
  start: number;
  end: number;
}

export interface AudioTimeView {
  start: number;
  span: number;
}

export const SNAP_CHOICES_SECONDS = [0, 0.01, 0.04, 0.1, 1] as const;

// Narrowest visible window; 10 ms spans ~480 samples at 48 kHz.
export const MIN_VIEW_SPAN_SECONDS = 0.01;

const clamp = (v: number, lo: number, hi: number): number => Math.min(Math.max(v, lo), hi);

/** Rounds to whole microseconds so snapped values do not carry float tails into inputs. */
export function roundTime(seconds: number): number {
  return Math.round(seconds * 1e6) / 1e6;
}

export function snapTime(seconds: number, step: number): number {
  if (!(step > 0)) return roundTime(seconds);
  return roundTime(Math.round(seconds / step) * step);
}

/** "mm:ss.mmm"; minutes keep counting past 59. */
export function formatTimeMs(seconds: number): string {
  const totalMs = Math.max(0, Math.round(seconds * 1000));
  const minutes = Math.floor(totalMs / 60000);
  const secs = Math.floor((totalMs % 60000) / 1000);
  const ms = totalMs % 1000;
  return `${String(minutes).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${String(ms).padStart(3, "0")}`;
}

const TICK_STEPS: ReadonlyArray<readonly [number, number]> = [
  [0.001, 0.0002], [0.002, 0.0005], [0.005, 0.001], [0.01, 0.002], [0.02, 0.005],
  [0.05, 0.01], [0.1, 0.02], [0.2, 0.05], [0.5, 0.1], [1, 0.2], [2, 0.5], [5, 1],
  [10, 2], [15, 5], [30, 5], [60, 10], [120, 30], [300, 60], [600, 120], [1800, 300],
];

/** Smallest major tick step whose labels are at least `minLabelPx` apart. */
export function chooseTickSpacing(pxPerSecond: number, minLabelPx: number): { major: number; minor: number } {
  for (const [major, minor] of TICK_STEPS) {
    if (major * pxPerSecond >= minLabelPx) return { major, minor };
  }
  const [major, minor] = TICK_STEPS[TICK_STEPS.length - 1];
  return { major, minor };
}

export function clampView(view: AudioTimeView, duration: number): AudioTimeView {
  if (!(duration > 0)) return { start: 0, span: 0 };
  const span = clamp(view.span, Math.min(MIN_VIEW_SPAN_SECONDS, duration), duration);
  return { start: clamp(view.start, 0, duration - span), span };
}

/** Zooms by `factor` (<1 zooms in) keeping `anchorTime` at the same fraction of the width. */
export function zoomView(view: AudioTimeView, duration: number, factor: number, anchorTime: number, anchorFraction: number): AudioTimeView {
  const span = clampView({ start: 0, span: view.span * factor }, duration).span;
  return clampView({ start: anchorTime - anchorFraction * span, span }, duration);
}

export function isValidRange(range: AudioTimeRange | null | undefined): range is AudioTimeRange {
  return !!range && Number.isFinite(range.start) && Number.isFinite(range.end) && range.end > range.start;
}

/** A newly drawn range, widened to `minLength` inside [0, duration]. */
export function normalizeNewRange(a: number, b: number, duration: number, minLength: number): AudioTimeRange {
  let start = clamp(Math.min(a, b), 0, duration);
  let end = clamp(Math.max(a, b), 0, duration);
  if (end - start < minLength) {
    end = Math.min(duration, start + minLength);
    start = Math.max(0, end - minLength);
  }
  return { start: roundTime(start), end: roundTime(end) };
}

export function resizeRangeEdge(range: AudioTimeRange, edge: "start" | "end", value: number, duration: number, minLength: number): AudioTimeRange {
  if (edge === "start") {
    return { start: roundTime(clamp(value, 0, Math.max(0, range.end - minLength))), end: range.end };
  }
  return { start: range.start, end: roundTime(clamp(value, Math.min(duration, range.start + minLength), duration)) };
}

export function moveRange(range: AudioTimeRange, newStart: number, duration: number): AudioTimeRange {
  const length = range.end - range.start;
  const start = clamp(newStart, 0, Math.max(0, duration - length));
  return { start: roundTime(start), end: roundTime(start + length) };
}

/**
 * Outpaint trim params cut `trimStart` seconds off the head and `trimEnd` off
 * the tail of the raw clip (OutpaintTimeline's model); the kept span is the
 * selection.
 */
export function trimToSelection(trimStart: number, trimEnd: number, rawDuration: number): AudioTimeRange {
  const start = clamp(trimStart, 0, rawDuration);
  return { start, end: clamp(rawDuration - trimEnd, start, rawDuration) };
}

/** Inverse of trimToSelection with OutpaintTimeline's numeric-commit grid and clamps. */
export function selectionToTrim(
  range: AudioTimeRange,
  rawDuration: number,
  grid: number,
  minSegmentLength: number,
): { trimStart: number; trimEnd: number } {
  const trimStart = clamp(snapTime(range.start, grid), 0, Math.max(0, rawDuration - minSegmentLength));
  const trimEnd = clamp(snapTime(rawDuration - range.end, grid), 0, Math.max(0, rawDuration - trimStart - minSegmentLength));
  return { trimStart: roundTime(trimStart), trimEnd: roundTime(trimEnd) };
}

/** Min/max of `data` per `bucket` samples, for buckets [fromBucket, toBucket). */
export function computeBucketPeaks(
  data: Float32Array,
  bucket: number,
  fromBucket: number,
  toBucket: number,
  outMin: Float32Array,
  outMax: Float32Array,
): void {
  for (let b = fromBucket; b < toBucket; b++) {
    const s0 = b * bucket;
    const s1 = Math.min(data.length, s0 + bucket);
    let lo = 0;
    let hi = 0;
    if (s1 > s0) {
      lo = data[s0];
      hi = lo;
      for (let i = s0 + 1; i < s1; i++) {
        const v = data[i];
        if (v < lo) lo = v;
        else if (v > hi) hi = v;
      }
    }
    outMin[b] = lo;
    outMax[b] = hi;
  }
}

/** Groups `factor` adjacent buckets of a peak table into one. */
export function reducePeaks(min: Float32Array, max: Float32Array, factor: number): { min: Float32Array; max: Float32Array } {
  const n = Math.ceil(min.length / factor);
  const outMin = new Float32Array(n);
  const outMax = new Float32Array(n);
  for (let b = 0; b < n; b++) {
    const s0 = b * factor;
    const s1 = Math.min(min.length, s0 + factor);
    let lo = min[s0];
    let hi = max[s0];
    for (let i = s0 + 1; i < s1; i++) {
      if (min[i] < lo) lo = min[i];
      if (max[i] > hi) hi = max[i];
    }
    outMin[b] = lo;
    outMax[b] = hi;
  }
  return { min: outMin, max: outMax };
}

export function timeToX(seconds: number, view: AudioTimeView, width: number): number {
  return view.span > 0 ? ((seconds - view.start) / view.span) * width : -1;
}

export function xToTime(x: number, view: AudioTimeView, width: number, duration: number): number {
  if (!(width > 0) || !(view.span > 0)) return 0;
  return clamp(view.start + clamp(x / width, 0, 1) * view.span, 0, Math.max(0, duration));
}

/** The view to show when the playhead leaves it: same span, playhead 5% from the left edge. */
export function followView(view: AudioTimeView, seconds: number, duration: number): AudioTimeView | null {
  if (!(view.span > 0) || (seconds >= view.start && seconds <= view.start + view.span)) return null;
  return clampView({ start: seconds - view.span * 0.05, span: view.span }, duration);
}

export function zoomToRange(range: AudioTimeRange, duration: number): AudioTimeView {
  const pad = Math.max((range.end - range.start) * 0.05, 0.005);
  return clampView({ start: range.start - pad, span: range.end - range.start + pad * 2 }, duration);
}

export interface PeakRequest {
  start: number;
  end: number;
  buckets: number;
  channels: "split" | "merged";
}

/** One bucket per device pixel of the view, capped at `maxBuckets`. */
export function peakRequestForView(view: AudioTimeView, deviceWidth: number, channels: "split" | "merged", maxBuckets = Infinity): PeakRequest | null {
  const buckets = Math.min(Math.round(deviceWidth), maxBuckets);
  if (!(view.span > 0) || !(buckets >= 1)) return null;
  return { start: roundTime(view.start), end: roundTime(view.start + view.span), buckets, channels };
}

export interface PeakLevel {
  bucket: number;
  min: Float32Array[];
  max: Float32Array[];
}

/** The pyramid above `base`: each level groups `factor` buckets, stopping near 4·factor buckets. */
export function reducePeakLevels(base: PeakLevel, factor: number): PeakLevel[] {
  const levels = [base];
  for (let top = base; top.min[0] && top.min[0].length > factor * 4; top = levels[levels.length - 1]) {
    const reduced = top.min.map((mins, c) => reducePeaks(mins, top.max[c], factor));
    levels.push({ bucket: top.bucket * factor, min: reduced.map((r) => r.min), max: reduced.map((r) => r.max) });
  }
  return levels;
}

/** Min/max over samples [s0, s1) of `channelIdx`, from the coarsest level not wider than the span. */
export function peakForSamples(
  channels: Float32Array[],
  levels: PeakLevel[],
  channelIdx: number[],
  s0: number,
  s1: number,
): [number, number] | null {
  const span = s1 - s0;
  let lo = Infinity;
  let hi = -Infinity;
  if (!levels.length || span < levels[0].bucket) {
    const length = channels[0]?.length ?? 0;
    const a = clamp(Math.floor(s0), 0, length);
    const b = clamp(Math.max(a + 1, Math.ceil(s1)), 0, length);
    for (const c of channelIdx) {
      const data = channels[c];
      for (let i = a; i < b; i++) {
        const v = data[i];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
    }
  } else {
    let level = levels[0];
    for (const candidate of levels) if (candidate.bucket <= span) level = candidate;
    const n = level.min[0].length;
    const b0 = clamp(Math.floor(s0 / level.bucket), 0, n);
    const b1 = clamp(Math.max(b0 + 1, Math.ceil(s1 / level.bucket)), 0, n);
    for (const c of channelIdx) {
      const mins = level.min[c];
      const maxs = level.max[c];
      for (let b = b0; b < b1; b++) {
        if (mins[b] < lo) lo = mins[b];
        if (maxs[b] > hi) hi = maxs[b];
      }
    }
  }
  return lo === Infinity ? null : [lo, hi];
}

export type WaveformDragKind = "create" | "move" | "start" | "end" | "point" | "cursor";

export interface WaveformDrag {
  kind: WaveformDragKind;
  originX: number;
  originTime: number;
  moved: boolean;
  fromHandle: boolean;
  base: AudioTimeRange | null;
}

export function rangeForDrag(drag: WaveformDrag, t: number, duration: number, step: number, minLength: number, final: boolean): AudioTimeRange | null {
  const snapped = clamp(snapTime(t, step), 0, duration);
  switch (drag.kind) {
    case "create":
      return final
        ? normalizeNewRange(drag.originTime, snapped, duration, minLength)
        : { start: Math.min(drag.originTime, snapped), end: Math.max(drag.originTime, snapped) };
    case "move":
      return drag.base ? moveRange(drag.base, snapTime(drag.base.start + (t - drag.originTime), step), duration) : null;
    case "start":
    case "end":
      return drag.base ? resizeRangeEdge(drag.base, drag.kind, snapped, duration, minLength) : null;
    default:
      return null;
  }
}

export type WaveformCommit =
  | { kind: "none" }
  | { kind: "seek"; time: number }
  | { kind: "point"; time: number }
  | { kind: "range"; range: AudioTimeRange; focus: "end" | null };

/** What a released pointer commits: a click seeks (unsnapped); a drag commits one range or point. */
export function resolveDragEnd(drag: WaveformDrag, t: number, duration: number, step: number, minLength: number): WaveformCommit {
  if (drag.kind === "cursor" || (!drag.moved && (drag.kind === "create" || drag.kind === "move"))) {
    return { kind: "seek", time: t };
  }
  if (!drag.moved && (drag.fromHandle || drag.kind !== "point")) return { kind: "none" };
  if (drag.kind === "point") return { kind: "point", time: clamp(snapTime(t, step), 0, duration) };
  const range = rangeForDrag(drag, t, duration, step, minLength, true);
  return range ? { kind: "range", range, focus: drag.kind === "create" ? "end" : null } : { kind: "none" };
}

/** One keyboard nudge: a snap step (10 with `coarse`), or `fallbackStep` when snap is off. */
export function nudgeTime(current: number, direction: number, coarse: boolean, snap: number, fallbackStep: number): number {
  const step = (snap > 0 ? snap : fallbackStep) * (coarse ? 10 : 1);
  return snap > 0 ? snapTime(current + direction * step, snap) : current + direction * step;
}

/** I/O marks: sets one edge at `t`, keeping the other edge if it stays on its side, else using the clip edge. */
export function markRangeEdge(range: AudioTimeRange | null, edge: "start" | "end", t: number, duration: number, minLength: number): AudioTimeRange {
  const at = clamp(t, 0, duration);
  if (edge === "start") return normalizeNewRange(at, isValidRange(range) && range.end > at ? range.end : duration, duration, minLength);
  return normalizeNewRange(isValidRange(range) && range.start < at ? range.start : 0, at, duration, minLength);
}
