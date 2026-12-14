"use client";

import { useCallback, useEffect, useId, useRef, useState } from "react";
import { Play, Repeat, Square, ZoomIn, ZoomOut } from "lucide-react";
import { cn } from "@/lib/utils";
import Button from "./Button";
import NumberInput from "./NumberInput";
import {
  type AudioTimeRange,
  type AudioTimeView,
  SNAP_CHOICES_SECONDS,
  chooseTickSpacing,
  clampView,
  computeBucketPeaks,
  formatTimeMs,
  isValidRange,
  moveRange,
  normalizeNewRange,
  reducePeaks,
  resizeRangeEdge,
  roundTime,
  snapTime,
  zoomView,
} from "@/utils/audioWaveform";

export type AudioWaveformSelectionMode = "range" | "point" | "none";

export interface AudioWaveformRegion {
  start: number;
  end: number;
  kind: "keep" | "regenerate" | "neutral";
  label?: string;
}

export interface AudioWaveformEditorProps {
  /** Object URL or server URL; never revoked here. */
  src: string;
  /** "range": selection is editable; "point": one editable position; "none": cursor/playback only. */
  selectionMode?: AudioWaveformSelectionMode;
  selection?: AudioTimeRange | null;
  /** Called on release / commit only, not on every pointer move. */
  onSelectionChange?: (range: AudioTimeRange) => void;
  point?: number | null;
  onPointChange?: (seconds: number) => void;
  selectionLabel?: string;
  /** Initial snap step in seconds (0 = off); the user can change it in the editor. */
  snapSeconds?: number;
  minLength?: number;
  /** Duration of the decoded audio (or the media element's, if decoding fails). */
  onDurationChange?: (seconds: number) => void;
  /** Height of the waveform lanes in CSS px, excluding the ruler. */
  height?: number;
  disabled?: boolean;
  regions?: AudioWaveformRegion[];
  channelMode?: "split" | "merged";
  className?: string;
}

interface PeakLevel {
  bucket: number;
  min: Float32Array[];
  max: Float32Array[];
}

interface DecodedAudio {
  buffer: AudioBuffer;
  channels: Float32Array[];
  sampleRate: number;
  duration: number;
  levels: PeakLevel[];
}

type DragKind = "create" | "move" | "start" | "end" | "point" | "cursor";

interface DragState {
  kind: DragKind;
  originX: number;
  originTime: number;
  moved: boolean;
  fromHandle: boolean;
  base: AudioTimeRange | null;
}

interface PlaybackState {
  offset: number;
  rangeStart: number;
  rangeEnd: number;
  loop: boolean;
  startedAt: number;
}

const RULER_HEIGHT = 20;
const DRAG_THRESHOLD_PX = 3;
// Fixed decode rate so the peak tables have one sample clock regardless of the output device.
const DECODE_SAMPLE_RATE = 48000;
const BASE_BUCKET = 32;
const LEVEL_FACTOR = 32;
const PEAK_SLICE_SAMPLES = 1 << 22;
const MIN_LABEL_SPACING_PX = 84;
const FALLBACK_NUDGE_SECONDS = 0.01;

const REGION_STYLE: Record<AudioWaveformRegion["kind"], { fill: string; text: string }> = {
  keep: { fill: "rgba(34,197,94,0.12)", text: "#86efac" },
  regenerate: { fill: "rgba(245,158,11,0.14)", text: "#fcd34d" },
  neutral: { fill: "rgba(156,163,175,0.12)", text: "#d1d5db" },
};

const clamp = (v: number, lo: number, hi: number): number => Math.min(Math.max(v, lo), hi);

const yieldToBrowser = () => new Promise<void>((resolve) => setTimeout(resolve, 0));

async function buildPeakLevels(channels: Float32Array[], isCancelled: () => boolean): Promise<PeakLevel[] | null> {
  const length = channels[0]?.length ?? 0;
  const count = Math.ceil(length / BASE_BUCKET);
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
    if (isCancelled()) return null;
  }
  const levels = [base];
  for (let top = base; top.min[0] && top.min[0].length > LEVEL_FACTOR * 4; top = levels[levels.length - 1]) {
    const reduced = top.min.map((mins, c) => reducePeaks(mins, top.max[c], LEVEL_FACTOR));
    levels.push({ bucket: top.bucket * LEVEL_FACTOR, min: reduced.map((r) => r.min), max: reduced.map((r) => r.max) });
  }
  return levels;
}

function peakForSamples(audio: DecodedAudio, channelIdx: number[], s0: number, s1: number): [number, number] | null {
  const span = s1 - s0;
  let lo = Infinity;
  let hi = -Infinity;
  if (span < audio.levels[0].bucket) {
    const length = audio.channels[0].length;
    const a = clamp(Math.floor(s0), 0, length);
    const b = clamp(Math.max(a + 1, Math.ceil(s1)), 0, length);
    for (const c of channelIdx) {
      const data = audio.channels[c];
      for (let i = a; i < b; i++) {
        const v = data[i];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
    }
  } else {
    let level = audio.levels[0];
    for (const candidate of audio.levels) if (candidate.bucket <= span) level = candidate;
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

function rangeForDrag(drag: DragState, t: number, duration: number, step: number, minLength: number, final: boolean): AudioTimeRange | null {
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

function snapLabel(seconds: number): string {
  if (seconds <= 0) return "Off";
  return seconds >= 1 ? `${roundTime(seconds)} s` : `${Math.round(seconds * 1000)} ms`;
}

export default function AudioWaveformEditor({
  src,
  selectionMode = "none",
  selection = null,
  onSelectionChange,
  point = null,
  onPointChange,
  selectionLabel,
  snapSeconds = 0,
  minLength = 0,
  onDurationChange,
  height = 112,
  disabled = false,
  regions,
  channelMode = "split",
  className,
}: AudioWaveformEditorProps) {
  const canvasId = useId();
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const playheadRef = useRef<HTMLDivElement | null>(null);
  const scrollTrackRef = useRef<HTMLDivElement | null>(null);
  const handleRefs = useRef<Record<"start" | "end" | "point", HTMLDivElement | null>>({ start: null, end: null, point: null });

  const [decoded, setDecoded] = useState<DecodedAudio | null>(null);
  const [loading, setLoading] = useState(true);
  const [decodeError, setDecodeError] = useState<string | null>(null);
  const [fallbackDuration, setFallbackDuration] = useState(0);
  const [width, setWidth] = useState(0);
  const [view, setView] = useState<AudioTimeView>({ start: 0, span: 0 });
  const [cursor, setCursor] = useState(0);
  const [hoverTime, setHoverTime] = useState<number | null>(null);
  const [draftRange, setDraftRange] = useState<AudioTimeRange | null>(null);
  const [draftPoint, setDraftPoint] = useState<number | null>(null);
  const [snap, setSnap] = useState(snapSeconds);
  const [loopSelection, setLoopSelection] = useState(false);
  const [playing, setPlaying] = useState<null | "selection" | "cursor">(null);
  const [pendingFocus, setPendingFocus] = useState<"start" | "end" | null>(null);

  useEffect(() => setSnap(snapSeconds), [snapSeconds]);

  const duration = decoded?.duration ?? fallbackDuration;
  const editable = !disabled && selectionMode !== "none";

  const propRange = isValidRange(selection) && duration > 0
    ? { start: clamp(selection.start, 0, duration), end: clamp(selection.end, 0, duration) }
    : null;
  const shownRange = selectionMode === "range" ? (draftRange ?? (isValidRange(propRange) ? propRange : null)) : null;
  const shownPoint = selectionMode === "point"
    ? (draftPoint ?? (point != null && Number.isFinite(point) && duration > 0 ? clamp(point, 0, duration) : null))
    : null;

  const latest = useRef({
    decoded, duration, view, width, snap, minLength, selectionMode, editable, shownRange, shownPoint,
    selection, onSelectionChange, onPointChange, cursor, playing,
  });
  latest.current = {
    decoded, duration, view, width, snap, minLength, selectionMode, editable, shownRange, shownPoint,
    selection, onSelectionChange, onPointChange, cursor, playing,
  };
  const onDurationChangeRef = useRef(onDurationChange);
  onDurationChangeRef.current = onDurationChange;

  // ---- playback -----------------------------------------------------------
  const ctxRef = useRef<AudioContext | null>(null);
  const sourceRef = useRef<AudioBufferSourceNode | null>(null);
  const playbackRef = useRef<PlaybackState | null>(null);
  const rafRef = useRef<number | null>(null);
  const dragRef = useRef<DragState | null>(null);

  const hidePlayhead = () => {
    if (playheadRef.current) playheadRef.current.style.display = "none";
  };

  const stopPlayback = useCallback(() => {
    const node = sourceRef.current;
    sourceRef.current = null;
    playbackRef.current = null;
    if (node) {
      node.onended = null;
      try {
        node.stop();
      } catch {
        // already stopped
      }
      node.disconnect();
    }
    if (rafRef.current != null) cancelAnimationFrame(rafRef.current);
    rafRef.current = null;
    hidePlayhead();
    setPlaying(null);
  }, []);

  const playbackPosition = (): number | null => {
    const ctx = ctxRef.current;
    const pb = playbackRef.current;
    if (!ctx || !pb) return null;
    const elapsed = Math.max(0, ctx.currentTime - pb.startedAt - (ctx.outputLatency || 0));
    const pos = pb.offset + elapsed;
    if (pb.loop && pos >= pb.rangeEnd && pb.rangeEnd > pb.rangeStart) {
      return pb.rangeStart + ((pos - pb.rangeEnd) % (pb.rangeEnd - pb.rangeStart));
    }
    return Math.min(pos, pb.rangeEnd);
  };

  const tick = () => {
    rafRef.current = null;
    const pos = playbackPosition();
    if (pos == null) return;
    const { view: v, width: w } = latest.current;
    const el = playheadRef.current;
    if (el && v.span > 0) {
      const x = ((pos - v.start) / v.span) * w;
      if (x >= 0 && x <= w) {
        el.style.display = "block";
        el.style.transform = `translateX(${x}px)`;
      } else {
        el.style.display = "none";
        if (!dragRef.current) setView(clampView({ start: pos - v.span * 0.05, span: v.span }, latest.current.duration));
      }
    }
    rafRef.current = requestAnimationFrame(tick);
  };

  const startPlayback = (offset: number, rangeStart: number, rangeEnd: number, loop: boolean, kind: "selection" | "cursor") => {
    const audio = latest.current.decoded;
    if (!audio) return;
    stopPlayback();
    const end = Math.min(rangeEnd, audio.duration);
    const from = clamp(offset, 0, end);
    if (end - from <= 0) return;
    let ctx = ctxRef.current;
    if (!ctx || ctx.state === "closed") {
      ctx = new AudioContext();
      ctxRef.current = ctx;
    }
    void ctx.resume();
    const node = ctx.createBufferSource();
    node.buffer = audio.buffer;
    node.connect(ctx.destination);
    if (loop) {
      node.loop = true;
      node.loopStart = rangeStart;
      node.loopEnd = end;
      node.start(0, from);
    } else {
      node.start(0, from, end - from);
    }
    node.onended = () => {
      if (sourceRef.current === node) stopPlayback();
    };
    sourceRef.current = node;
    playbackRef.current = { offset: from, rangeStart, rangeEnd: end, loop, startedAt: ctx.currentTime };
    setPlaying(kind);
    rafRef.current = requestAnimationFrame(tick);
  };

  const playSelection = (loop = loopSelection, from?: number) => {
    const range = latest.current.shownRange;
    if (!range) return;
    startPlayback(from ?? range.start, range.start, range.end, loop, "selection");
  };

  const playFromCursor = (at?: number) => {
    const { duration: d, cursor: c } = latest.current;
    const from = at ?? c;
    startPlayback(from >= d ? 0 : from, 0, d, false, "cursor");
  };

  const toggleLoop = () => {
    const next = !loopSelection;
    setLoopSelection(next);
    if (playing === "selection") {
      const pos = playbackPosition();
      playSelection(next, pos ?? undefined);
    }
  };

  useEffect(() => () => {
    stopPlayback();
    const ctx = ctxRef.current;
    ctxRef.current = null;
    if (ctx && ctx.state !== "closed") void ctx.close();
  }, [stopPlayback]);

  // ---- decode -------------------------------------------------------------
  useEffect(() => {
    let cancelled = false;
    const controller = new AbortController();
    stopPlayback();
    setDecoded(null);
    setDecodeError(null);
    setFallbackDuration(0);
    setLoading(true);
    setCursor(0);
    (async () => {
      try {
        const response = await fetch(src, { signal: controller.signal });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const bytes = await response.arrayBuffer();
        if (cancelled) return;
        const decoder = new OfflineAudioContext(1, 1, DECODE_SAMPLE_RATE);
        const buffer = await decoder.decodeAudioData(bytes);
        if (cancelled) return;
        const channels = Array.from({ length: buffer.numberOfChannels }, (_, c) => buffer.getChannelData(c));
        const levels = await buildPeakLevels(channels, () => cancelled);
        if (cancelled || !levels) return;
        setDecoded({ buffer, channels, sampleRate: buffer.sampleRate, duration: buffer.duration, levels });
      } catch (error) {
        if (cancelled) return;
        setDecodeError(error instanceof Error ? error.message : String(error));
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => {
      cancelled = true;
      controller.abort();
      stopPlayback();
    };
  }, [src, stopPlayback]);

  useEffect(() => {
    if (duration > 0) {
      setView({ start: 0, span: duration });
      onDurationChangeRef.current?.(duration);
    }
  }, [duration]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const observer = new ResizeObserver((entries) => setWidth(entries[0].contentRect.width));
    observer.observe(el);
    setWidth(el.clientWidth);
    return () => observer.disconnect();
  }, []);

  // ---- drawing ------------------------------------------------------------
  // Content key so callers may pass a fresh regions array each render.
  const regionsKey = JSON.stringify(regions ?? []);
  const lanesHeight = height;
  const totalHeight = height + RULER_HEIGHT;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || width <= 0) return;
    const dpr = window.devicePixelRatio || 1;
    const deviceWidth = Math.round(width * dpr);
    const deviceHeight = Math.round(totalHeight * dpr);
    if (canvas.width !== deviceWidth) canvas.width = deviceWidth;
    if (canvas.height !== deviceHeight) canvas.height = deviceHeight;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, totalHeight);
    ctx.fillStyle = "#1f2937";
    ctx.fillRect(0, 0, width, RULER_HEIGHT);
    ctx.fillStyle = "#111827";
    ctx.fillRect(0, RULER_HEIGHT, width, lanesHeight);
    if (!decoded || view.span <= 0) return;

    const pxPerSec = width / view.span;
    const xOf = (t: number) => (t - view.start) * pxPerSec;
    const viewEnd = view.start + view.span;
    ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textBaseline = "alphabetic";

    const visibleRegions = (regions ?? []).filter((r) => r.end > r.start && r.end >= view.start && r.start <= viewEnd);
    for (const region of visibleRegions) {
      const x0 = Math.max(0, xOf(region.start));
      ctx.fillStyle = REGION_STYLE[region.kind].fill;
      ctx.fillRect(x0, RULER_HEIGHT, Math.min(width, xOf(region.end)) - x0, lanesHeight);
    }

    const { major, minor } = chooseTickSpacing(pxPerSec, MIN_LABEL_SPACING_PX);
    const firstTick = Math.ceil(view.start / minor);
    const lastTick = Math.floor(viewEnd / minor);
    for (let k = firstTick; k <= lastTick; k++) {
      const t = k * minor;
      const x = Math.round(xOf(t)) + 0.5;
      const isMajor = Math.abs(t / major - Math.round(t / major)) < 1e-6;
      ctx.fillStyle = isMajor ? "#9ca3af" : "#4b5563";
      ctx.fillRect(x - 0.5, isMajor ? RULER_HEIGHT - 8 : RULER_HEIGHT - 4, 1, isMajor ? 8 : 4);
      if (isMajor) {
        ctx.fillStyle = "rgba(255,255,255,0.05)";
        ctx.fillRect(x - 0.5, RULER_HEIGHT, 1, lanesHeight);
        ctx.fillStyle = "#9ca3af";
        ctx.fillText(formatTimeMs(t), x + 3, 11);
      }
    }

    if (shownRange) {
      const x0 = Math.max(0, xOf(shownRange.start));
      const x1 = Math.min(width, xOf(shownRange.end));
      if (x1 > x0) {
        ctx.fillStyle = "rgba(139,92,246,0.22)";
        ctx.fillRect(x0, RULER_HEIGHT, x1 - x0, lanesHeight);
        ctx.fillStyle = "rgba(139,92,246,0.55)";
        ctx.fillRect(x0, 0, x1 - x0, 3);
      }
    }

    const laneChannels: number[][] = channelMode === "merged" || decoded.channels.length === 1
      ? [decoded.channels.map((_, c) => c)]
      : decoded.channels.map((_, c) => [c]);
    const laneHeight = lanesHeight / laneChannels.length;
    const sr = decoded.sampleRate;
    const length = decoded.channels[0].length;
    const samplesPerDevicePx = sr / (pxPerSec * dpr);
    const inSelection = (t: number) => !!shownRange && t >= shownRange.start && t < shownRange.end;

    laneChannels.forEach((channelIdx, lane) => {
      const top = RULER_HEIGHT + lane * laneHeight;
      const mid = top + laneHeight / 2;
      const amp = (laneHeight / 2) * 0.92;
      ctx.fillStyle = "rgba(255,255,255,0.08)";
      ctx.fillRect(0, Math.round(mid), width, 1 / dpr);
      if (lane > 0) {
        ctx.fillStyle = "#374151";
        ctx.fillRect(0, top, width, 1);
      }
      if (samplesPerDevicePx < 1) {
        // Deep zoom: draw the individual samples.
        const i0 = clamp(Math.floor(view.start * sr) - 1, 0, length - 1);
        const i1 = clamp(Math.ceil(viewEnd * sr) + 1, 0, length - 1);
        ctx.strokeStyle = "#60a5fa";
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (let i = i0; i <= i1; i++) {
          let v = 0;
          for (const c of channelIdx) v += decoded.channels[c][i];
          v /= channelIdx.length;
          const x = xOf(i / sr);
          const y = mid - v * amp;
          if (i === i0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
        return;
      }
      const colWidth = 1 / dpr;
      let lastStyle = "";
      for (let xd = 0; xd < deviceWidth; xd++) {
        const t0 = view.start + xd / dpr / pxPerSec;
        const s0 = t0 * sr;
        if (s0 >= length) break;
        const peak = peakForSamples(decoded, channelIdx, s0, s0 + samplesPerDevicePx);
        if (!peak) continue;
        const style = inSelection(t0) ? "#c4b5fd" : "#60a5fa";
        if (style !== lastStyle) {
          ctx.fillStyle = style;
          lastStyle = style;
        }
        const yTop = mid - peak[1] * amp;
        const yBottom = mid - peak[0] * amp;
        ctx.fillRect(xd / dpr, yTop, colWidth, Math.max(colWidth, yBottom - yTop));
      }
    });

    if (shownRange) {
      ctx.fillStyle = "#a78bfa";
      for (const t of [shownRange.start, shownRange.end]) {
        const x = xOf(t);
        if (x >= -1 && x <= width + 1) ctx.fillRect(x - 0.5, RULER_HEIGHT, 1, lanesHeight);
      }
      if (selectionLabel) {
        ctx.fillStyle = "#ddd6fe";
        ctx.fillText(selectionLabel, Math.max(0, xOf(shownRange.start)) + 6, RULER_HEIGHT + 12);
      }
    }
    for (const region of visibleRegions) {
      if (!region.label) continue;
      ctx.fillStyle = REGION_STYLE[region.kind].text;
      ctx.fillText(region.label, Math.max(0, xOf(region.start)) + 4, totalHeight - 5);
    }
    if (shownPoint != null) {
      const x = xOf(shownPoint);
      if (x >= -1 && x <= width + 1) {
        ctx.fillStyle = "#a78bfa";
        ctx.fillRect(x - 0.5, RULER_HEIGHT, 1, lanesHeight);
      }
    }
    const cursorX = xOf(cursor);
    if (cursorX >= 0 && cursorX <= width) {
      ctx.strokeStyle = "rgba(255,255,255,0.7)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(Math.round(cursorX) + 0.5, 0);
      ctx.lineTo(Math.round(cursorX) + 0.5, totalHeight);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }, [decoded, view, width, lanesHeight, totalHeight, regionsKey, shownRange?.start, shownRange?.end, shownPoint, cursor, channelMode, selectionLabel]); // eslint-disable-line react-hooks/exhaustive-deps

  // ---- pointer interaction -------------------------------------------------

  const timeAtClientX = (clientX: number): number => {
    const { view: v, duration: d } = latest.current;
    const rect = containerRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0 || v.span <= 0) return 0;
    const fraction = clamp((clientX - rect.left) / rect.width, 0, 1);
    return clamp(v.start + fraction * v.span, 0, d);
  };

  const emitRange = (range: AudioTimeRange) => latest.current.onSelectionChange?.(range);
  const emitPoint = (seconds: number) => latest.current.onPointChange?.(roundTime(seconds));

  const onWindowPointerMove = useRef<(e: PointerEvent) => void>(() => {});
  const onWindowPointerUp = useRef<(e: PointerEvent) => void>(() => {});

  // Stable listener identities so add/remove pair up across renders.
  const windowMove = useRef((e: PointerEvent) => onWindowPointerMove.current(e)).current;
  const windowUp = useRef((e: PointerEvent) => onWindowPointerUp.current(e)).current;
  const endDrag = () => {
    window.removeEventListener("pointermove", windowMove);
    window.removeEventListener("pointerup", windowUp);
    window.removeEventListener("pointercancel", windowUp);
    dragRef.current = null;
  };

  onWindowPointerMove.current = (e: PointerEvent) => {
    const drag = dragRef.current;
    if (!drag) return;
    if (!drag.moved && Math.abs(e.clientX - drag.originX) < DRAG_THRESHOLD_PX) return;
    drag.moved = true;
    const { duration: d, snap: step, minLength: minLen, view: v, width: w } = latest.current;
    const rect = containerRef.current?.getBoundingClientRect();
    if (rect && v.span > 0 && w > 0 && drag.kind !== "cursor") {
      const overshoot = e.clientX < rect.left ? e.clientX - rect.left : e.clientX > rect.right ? e.clientX - rect.right : 0;
      if (overshoot !== 0) setView(clampView({ start: v.start + overshoot * (v.span / w) * 0.5, span: v.span }, d));
    }
    const t = timeAtClientX(e.clientX);
    if (drag.kind === "point") setDraftPoint(clamp(snapTime(t, step), 0, d));
    else if (drag.kind !== "cursor") setDraftRange(rangeForDrag(drag, t, d, step, minLen, false));
  };

  onWindowPointerUp.current = (e: PointerEvent) => {
    const drag = dragRef.current;
    endDrag();
    setDraftRange(null);
    setDraftPoint(null);
    if (!drag || e.type === "pointercancel") return;
    const { duration: d, snap: step, minLength: minLen, selectionMode: mode, editable: canEdit, playing: nowPlaying } = latest.current;
    const t = timeAtClientX(e.clientX);
    const snapped = clamp(snapTime(t, step), 0, d);
    if (drag.kind === "cursor" || (!drag.moved && (drag.kind === "create" || drag.kind === "move"))) {
      setCursor(t);
      if (nowPlaying) playFromCursor(t);
      return;
    }
    if (!drag.moved && (drag.fromHandle || drag.kind !== "point")) return;
    if (drag.kind === "point") {
      setCursor(snapped);
      if (mode === "point" && canEdit) emitPoint(snapped);
      return;
    }
    const range = rangeForDrag(drag, t, d, step, minLen, true);
    if (range) emitRange(range);
    if (drag.kind === "create") setPendingFocus("end");
  };

  useEffect(() => endDrag, []); // eslint-disable-line react-hooks/exhaustive-deps

  const beginDrag = (kind: DragKind, e: React.PointerEvent, fromHandle: boolean) => {
    const t = timeAtClientX(e.clientX);
    const { snap: step, duration: d, shownRange: base } = latest.current;
    dragRef.current = { kind, originX: e.clientX, originTime: clamp(snapTime(t, step), 0, d), moved: false, fromHandle, base };
    window.addEventListener("pointermove", windowMove);
    window.addEventListener("pointerup", windowUp);
    window.addEventListener("pointercancel", windowUp);
  };

  const onLanesPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 || !decoded) return;
    e.preventDefault();
    containerRef.current?.focus();
    const rect = containerRef.current?.getBoundingClientRect();
    const inRuler = rect ? e.clientY - rect.top < RULER_HEIGHT : false;
    let kind: DragKind = "cursor";
    if (editable && !inRuler) {
      if (selectionMode === "point") kind = "point";
      else if (selectionMode === "range") {
        const t = timeAtClientX(e.clientX);
        kind = shownRange && t >= shownRange.start && t <= shownRange.end ? "move" : "create";
      }
    }
    beginDrag(kind, e, false);
  };

  const onHandlePointerDown = (kind: "start" | "end" | "point") => (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 || !editable) return;
    e.preventDefault();
    e.stopPropagation();
    handleRefs.current[kind]?.focus();
    beginDrag(kind, e, true);
  };

  const nudge = (kind: "start" | "end" | "point", direction: number, coarse: boolean) => {
    const step = (snap > 0 ? snap : FALLBACK_NUDGE_SECONDS) * (coarse ? 10 : 1);
    if (kind === "point") {
      if (shownPoint == null) return;
      const next = snap > 0 ? snapTime(shownPoint + direction * step, snap) : shownPoint + direction * step;
      emitPoint(clamp(next, 0, duration));
      return;
    }
    if (!shownRange) return;
    const current = shownRange[kind];
    const next = snap > 0 ? snapTime(current + direction * step, snap) : current + direction * step;
    emitRange(resizeRangeEdge(shownRange, kind, next, duration, minLength));
  };

  const onHandleKeyDown = (kind: "start" | "end" | "point") => (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (!editable) return;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      nudge(kind, e.key === "ArrowLeft" ? -1 : 1, e.shiftKey);
    }
  };

  useEffect(() => {
    if (!pendingFocus) return;
    handleRefs.current[pendingFocus]?.focus({ preventScroll: true });
    setPendingFocus(null);
  }, [pendingFocus, shownRange?.start, shownRange?.end]); // eslint-disable-line react-hooks/exhaustive-deps

  // ---- zoom / scroll ------------------------------------------------------
  const zoomBy = (factor: number) => {
    if (!(duration > 0)) return;
    setView((v) => zoomView(v, duration, factor, v.start + v.span / 2, 0.5));
  };
  const fitAll = () => duration > 0 && setView({ start: 0, span: duration });
  const zoomToSelection = () => {
    const target = shownRange;
    if (!target || !(duration > 0)) return;
    const pad = Math.max((target.end - target.start) * 0.05, 0.005);
    setView(clampView({ start: target.start - pad, span: target.end - target.start + pad * 2 }, duration));
  };

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      const { view: v, duration: d, width: w } = latest.current;
      if (!(d > 0) || v.span <= 0 || w <= 0) return;
      const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? w : 1;
      if (e.ctrlKey || e.metaKey) {
        e.preventDefault();
        const rect = el.getBoundingClientRect();
        const fraction = clamp((e.clientX - rect.left) / rect.width, 0, 1);
        const anchor = v.start + fraction * v.span;
        setView(zoomView(v, d, Math.exp(e.deltaY * unit * 0.002), anchor, fraction));
        return;
      }
      const horizontal = e.shiftKey ? (e.deltaX || e.deltaY) : Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : 0;
      if (horizontal === 0 || v.span >= d) return;
      e.preventDefault();
      setView(clampView({ start: v.start + horizontal * unit * (v.span / w), span: v.span }, d));
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, []);

  const scrollable = duration > 0 && view.span < duration;
  const thumbPercent = duration > 0 ? Math.max((view.span / duration) * 100, 3) : 100;
  const thumbLeftPercent = scrollable ? (view.start / (duration - view.span)) * (100 - thumbPercent) : 0;
  const thumbDragRef = useRef<{ x: number; start: number } | null>(null);

  const onThumbPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!scrollable) return;
    e.preventDefault();
    e.stopPropagation();
    e.currentTarget.setPointerCapture(e.pointerId);
    thumbDragRef.current = { x: e.clientX, start: view.start };
  };
  const onThumbPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const drag = thumbDragRef.current;
    const track = scrollTrackRef.current;
    if (!drag || !track) return;
    const usable = track.clientWidth * (1 - thumbPercent / 100);
    if (usable <= 0) return;
    const seconds = ((e.clientX - drag.x) / usable) * (duration - view.span);
    setView(clampView({ start: drag.start + seconds, span: view.span }, duration));
  };
  const onThumbPointerUp = () => {
    thumbDragRef.current = null;
  };
  const onTrackPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!scrollable || e.button !== 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const clickPercent = ((e.clientX - rect.left) / rect.width) * 100;
    const direction = clickPercent < thumbLeftPercent ? -1 : 1;
    setView(clampView({ start: view.start + direction * view.span * 0.9, span: view.span }, duration));
  };

  // ---- numeric inputs -----------------------------------------------------
  const commitTypedEdge = (edge: "start" | "end", value: number) => {
    const base = shownRange ?? { start: selection?.start ?? 0, end: selection?.end ?? 0 };
    const v = duration > 0 ? clamp(value, 0, duration) : Math.max(0, value);
    if (!(base.end > base.start)) {
      emitRange(edge === "start" ? { start: roundTime(v), end: base.end } : { start: base.start, end: roundTime(v) });
      return;
    }
    emitRange(resizeRangeEdge(base, edge, v, duration, minLength));
  };

  const xOf = (t: number) => (view.span > 0 ? ((t - view.start) / view.span) * width : -1);
  const renderHandle = (kind: "start" | "end" | "point", value: number, label: string) => {
    const x = xOf(value);
    const visible = x >= -6 && x <= width + 6;
    return (
      <div
        key={kind}
        ref={(el) => {
          handleRefs.current[kind] = el;
        }}
        role="slider"
        tabIndex={editable && visible ? 0 : -1}
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={roundTime(duration)}
        aria-valuenow={roundTime(value)}
        aria-valuetext={formatTimeMs(value)}
        aria-hidden={!visible}
        onPointerDown={onHandlePointerDown(kind)}
        onKeyDown={onHandleKeyDown(kind)}
        className={cn(
          "group absolute z-10 -ml-1.5 w-3 focus:outline-none",
          editable ? "cursor-ew-resize" : "pointer-events-none",
          !visible && "hidden",
        )}
        style={{ left: x, top: RULER_HEIGHT, bottom: 0 }}
      >
        <div className="mx-auto h-full w-0.5 bg-violet-300/70 group-hover:bg-violet-200 group-focus:bg-white" />
        <div className="absolute left-0 top-0 h-3 w-3 rounded-sm bg-violet-400 group-focus:ring-2 group-focus:ring-white" />
      </div>
    );
  };

  const snapOptions: number[] = Array.from(new Set<number>([...SNAP_CHOICES_SECONDS, snapSeconds])).sort((a, b) => a - b);
  const viewEnd = view.start + view.span;

  return (
    <div className={cn("space-y-2", className)}>
      <div className="flex flex-wrap items-center gap-1.5">
        {selectionMode === "range" && (
          <Button size="xs" variant="secondary" onClick={() => playSelection()} disabled={!decoded || !shownRange} title="Play the selected range">
            <span className="inline-flex items-center gap-1"><Play className="h-3 w-3" />Selection</span>
          </Button>
        )}
        <Button size="xs" variant="secondary" onClick={() => playFromCursor()} disabled={!decoded} title="Play from the cursor to the end">
          <span className="inline-flex items-center gap-1"><Play className="h-3 w-3" />From cursor</span>
        </Button>
        <Button size="xs" variant="secondary" onClick={stopPlayback} disabled={!playing} title="Stop playback">
          <span className="inline-flex items-center gap-1"><Square className="h-3 w-3" />Stop</span>
        </Button>
        {selectionMode === "range" && (
          <Button
            size="xs"
            variant={loopSelection ? "primary" : "secondary"}
            onClick={toggleLoop}
            aria-pressed={loopSelection}
            title="Loop the selected range during selection playback"
          >
            <span className="inline-flex items-center gap-1"><Repeat className="h-3 w-3" />Loop</span>
          </Button>
        )}
        <span className="mx-1 h-4 w-px bg-gray-700" />
        <Button size="xs" variant="secondary" onClick={() => zoomBy(2)} disabled={!decoded} title="Zoom out">
          <ZoomOut className="h-3 w-3" />
        </Button>
        <Button size="xs" variant="secondary" onClick={() => zoomBy(0.5)} disabled={!decoded} title="Zoom in">
          <ZoomIn className="h-3 w-3" />
        </Button>
        <Button size="xs" variant="secondary" onClick={fitAll} disabled={!decoded} title="Show the whole clip">
          Fit
        </Button>
        {selectionMode === "range" && (
          <Button size="xs" variant="secondary" onClick={zoomToSelection} disabled={!decoded || !shownRange} title="Zoom to the selected range">
            Zoom to selection
          </Button>
        )}
        {selectionMode !== "none" && (
          <label className="ml-auto flex items-center gap-1 text-xs text-gray-400">
            Snap
            <select
              value={String(snap)}
              onChange={(e) => setSnap(parseFloat(e.target.value))}
              disabled={disabled}
              className="h-6 rounded border border-gray-700 bg-gray-800 px-1 text-xs text-gray-100 focus:border-violet-500 focus:outline-none"
            >
              {snapOptions.map((s) => (
                <option key={s} value={String(s)}>{snapLabel(s)}</option>
              ))}
            </select>
          </label>
        )}
      </div>

      <div
        ref={containerRef}
        tabIndex={0}
        aria-label="Audio waveform"
        className="relative touch-none select-none overflow-hidden rounded border border-gray-700 focus:outline-none focus-visible:ring-1 focus-visible:ring-violet-500"
        style={{ height: totalHeight }}
        onPointerDown={onLanesPointerDown}
        onPointerMove={(e) => {
          if (!dragRef.current && decoded) setHoverTime(timeAtClientX(e.clientX));
        }}
        onPointerLeave={() => setHoverTime(null)}
      >
        <canvas id={canvasId} ref={canvasRef} className="absolute inset-0 h-full w-full" />
        {selectionMode === "range" && shownRange && (
          <>
            {renderHandle("start", shownRange.start, "Selection start")}
            {renderHandle("end", shownRange.end, "Selection end")}
          </>
        )}
        {selectionMode === "point" && shownPoint != null && renderHandle("point", shownPoint, "Position")}
        <div ref={playheadRef} className="pointer-events-none absolute left-0 top-0 z-20 h-full w-px bg-emerald-400" style={{ display: "none" }} />
        {(loading || decodeError) && (
          <div className="absolute inset-0 flex items-center justify-center bg-gray-900/70 px-4 text-center text-xs text-gray-400">
            {loading ? "Decoding audio…" : `Waveform unavailable: ${decodeError}`}
          </div>
        )}
      </div>

      <div
        ref={scrollTrackRef}
        role="scrollbar"
        aria-controls={canvasId}
        aria-orientation="horizontal"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(scrollable ? (view.start / (duration - view.span)) * 100 : 0)}
        className={cn("relative h-2.5 rounded bg-gray-800", !scrollable && "opacity-50")}
        onPointerDown={onTrackPointerDown}
      >
        <div
          className={cn("absolute top-0 h-full rounded bg-gray-500", scrollable && "cursor-grab hover:bg-gray-400")}
          style={{ left: `${thumbLeftPercent}%`, width: `${thumbPercent}%` }}
          onPointerDown={onThumbPointerDown}
          onPointerMove={onThumbPointerMove}
          onPointerUp={onThumbPointerUp}
          onPointerCancel={onThumbPointerUp}
        />
      </div>

      {decodeError && (
        // Keeps playback and duration reporting when Web Audio cannot decode the file.
        <audio
          src={src}
          controls
          className="w-full"
          onLoadedMetadata={(e) => {
            const d = e.currentTarget.duration;
            if (Number.isFinite(d) && d > 0) setFallbackDuration(d);
          }}
        />
      )}

      <div className="flex flex-wrap gap-x-3 gap-y-1 font-mono text-[11px] tabular-nums text-gray-400">
        <span>Duration {formatTimeMs(duration)}</span>
        <span>Cursor {formatTimeMs(cursor)}</span>
        <span>Pointer {hoverTime != null ? formatTimeMs(hoverTime) : "--:--.---"}</span>
        <span>View {formatTimeMs(view.start)}–{formatTimeMs(viewEnd)}</span>
      </div>

      {selectionMode === "range" && (
        <div className="grid grid-cols-3 items-end gap-2">
          <div>
            <label className="mb-1 block text-xs text-gray-400">Start (s)</label>
            <NumberInput
              label="Selection start (s)"
              value={shownRange?.start ?? selection?.start ?? 0}
              onCommit={(v) => commitTypedEdge("start", v)}
              min={0}
              max={duration > 0 ? roundTime(duration) : undefined}
              step="any"
              parse="float"
              disabled={!editable || !decoded}
              className="w-full"
            />
          </div>
          <div>
            <label className="mb-1 block text-xs text-gray-400">End (s)</label>
            <NumberInput
              label="Selection end (s)"
              value={shownRange?.end ?? selection?.end ?? 0}
              onCommit={(v) => commitTypedEdge("end", v)}
              min={0}
              max={duration > 0 ? roundTime(duration) : undefined}
              step="any"
              parse="float"
              disabled={!editable || !decoded}
              className="w-full"
            />
          </div>
          <p className="pb-1.5 font-mono text-[11px] tabular-nums text-gray-400">
            Length {shownRange ? formatTimeMs(shownRange.end - shownRange.start) : "--:--.---"}
          </p>
        </div>
      )}
      {selectionMode === "point" && (
        <div className="grid grid-cols-3 items-end gap-2">
          <div>
            <label className="mb-1 block text-xs text-gray-400">Position (s)</label>
            <NumberInput
              label="Position (s)"
              value={shownPoint ?? point ?? 0}
              onCommit={(v) => emitPoint(duration > 0 ? clamp(v, 0, duration) : Math.max(0, v))}
              min={0}
              max={duration > 0 ? roundTime(duration) : undefined}
              step="any"
              parse="float"
              disabled={!editable || !decoded}
              className="w-full"
            />
          </div>
        </div>
      )}
      {selectionMode !== "none" && (
        <p className="text-[11px] text-gray-500">
          {selectionMode === "range"
            ? "Drag to select, drag an edge to resize, drag inside to move; click outside sets the cursor. "
            : "Click or drag to set the position. "}
          Ctrl/Cmd+wheel zooms at the pointer; Shift+wheel scrolls. Arrow keys move a focused handle by one snap step (Shift: 10 steps).
        </p>
      )}
    </div>
  );
}
