"use client";

import { type ReactNode, useCallback, useEffect, useId, useRef, useState } from "react";
import { Keyboard, ScanSearch, ZoomIn, ZoomOut } from "lucide-react";
import { cn } from "@/lib/utils";
import Button from "@/components/common/Button";
import NumberInput from "@/components/common/NumberInput";
import {
  type AudioTimeRange,
  type AudioTimeView,
  type WaveformDrag,
  type WaveformDragKind,
  SNAP_CHOICES_SECONDS,
  chooseTickSpacing,
  clampView,
  followView,
  formatTimeMs,
  isValidRange,
  markRangeEdge,
  nudgeTime,
  peakRequestForView,
  rangeForDrag,
  resizeRangeEdge,
  resolveDragEnd,
  roundTime,
  snapTime,
  timeToX,
  xToTime,
  zoomToRange,
  zoomView,
} from "@/utils/audioWaveform";
import {
  MEDIA_PLAYER_ATTRIBUTE,
  type PlayerKeyAction,
  isKeyTargetOwnedByControl,
  playerKeyAction,
  frameBoundaryAt,
  lastFrameIndex,
  stepFramesTime,
  stepSecondsTime,
  videoMarkTime,
} from "@/utils/mediaTransport";
import { formatTimecode } from "@/utils/timecode";
import { visibleBarLines } from "@/utils/audioHarmonyDisplay";
import { TIMELINE_BODY_GAP_PX, TIMELINE_RULER_PX, TIMELINE_SCROLLBAR_PX } from "@/utils/mediaPlayerLayout";
import { type MediaKeyHandler, dispatchMediaPlayerKey, useMediaKeyHandler } from "./MediaPlayerScope";
import type { PeakBlock, PeaksMeta, PeaksSource } from "./peaksSource";
import { TOUCH_FIELD, TOUCH_TARGET } from "./touchTargets";
import type { MediaTransport } from "./useMediaTransport";

export type WaveformSelectionMode = "range" | "point" | "none";

export interface WaveformRegion {
  start: number;
  end: number;
  /** "regenerated" / "rerendered": spans written by a repaint or outpaint edit (EditHistoryLane colours). */
  kind: "keep" | "regenerate" | "neutral" | "regenerated" | "rerendered";
  label?: string;
}

export interface WaveformOverlay {
  start: number;
  end: number;
  /** fill, hatch and gradient are drawn under the peaks; bar (along the top edge) and outline over them. */
  style: "fill" | "hatch" | "gradient" | "bar" | "outline";
  /** "r,g,b" */
  rgb: string;
  alpha: number;
  /** gradient: the side drawn at `alpha`; the other side is transparent. Omitted = flat at half `alpha`. */
  opaqueAt?: "start" | "end";
}

export type PeaksSourceState =
  | { status: "idle" }
  | { status: "loading" }
  | { status: "ready"; meta: PeaksMeta }
  | { status: "error"; error: string };

/** Key binding overrides: a function replaces the transport default, null leaves the key unhandled. */
export interface WaveformKeyHandlers {
  togglePlay: (() => void) | null;
  toggleLoop: (() => void) | null;
}

export interface WaveformLaneContext {
  view: AudioTimeView;
  width: number;
  duration: number;
}

export interface WaveformTimelineProps {
  source: PeaksSource | null;
  /** Drives the playhead and the default seek / play / loop key actions. */
  transport?: MediaTransport | null;
  mediaKind?: "audio" | "video";
  selectionMode?: WaveformSelectionMode;
  selection?: AudioTimeRange | null;
  /** Called on release / commit only, not on every pointer move. */
  onSelectionChange?: (range: AudioTimeRange) => void;
  /** Esc clears the selection only when this is given. */
  onSelectionClear?: () => void;
  point?: number | null;
  onPointChange?: (seconds: number) => void;
  selectionLabel?: string;
  /** Initial snap step in seconds (0 = off); the user can change it. */
  snapSeconds?: number;
  minLength?: number;
  /** Height of the waveform lanes in CSS px, excluding the ruler. */
  height?: number;
  disabled?: boolean;
  regions?: WaveformRegion[];
  overlays?: WaveformOverlay[];
  /**
   * Bar lines in seconds, drawn across the waveform and numbered from 1 while they stay far enough apart; the ruler
   * then labels bar lines with their time and ticks `beatTicks` instead of fixed time steps.
   */
  barLines?: ReadonlyArray<number> | null;
  /** Beat times in seconds for the ruler's ticks while `barLines` are drawn. */
  beatTicks?: ReadonlyArray<number> | null;
  channelMode?: "split" | "merged";
  /** Dashed cursor line; omitted = no cursor line. */
  cursor?: number | null;
  onCursorChange?: (seconds: number) => void;
  /** Click / key seeks; defaults to transport.seek. */
  onSeek?: (seconds: number) => void;
  /** Defaults to whether a transport is bound. */
  playheadVisible?: boolean;
  /** Duration to show while the source failed (e.g. from the media element). */
  fallbackDuration?: number;
  onSourceStateChange?: (state: PeaksSourceState) => void;
  onDurationChange?: (seconds: number) => void;
  /** Time under the pointer over the lanes, null when it leaves or drags. */
  onHoverTimeChange?: (seconds: number | null) => void;
  keyHandlers?: Partial<WaveformKeyHandlers>;
  /** Controls placed before the zoom controls. */
  toolbarStart?: ReactNode;
  /** Extra lanes drawn for the same view (spectrogram, loudness). */
  renderLanes?: (context: WaveformLaneContext) => ReactNode;
  belowScrollbar?: ReactNode;
  /**
   * "full": toolbar, readouts, selection inputs and help as stacked rows;
   * "compact": one toolbar row with inline selection inputs and readouts, help behind a Keys button;
   * "minimal": lanes only (no zoom toolbar, readouts, inputs or help); the scrollbar shows while zoomed in.
   */
  chrome?: "full" | "compact" | "minimal";
  /** The lanes body (lanes and scrollbar) flex-fills the root, which needs a bounded height; reports its height. */
  fill?: boolean;
  onBodyHeightChange?: (height: number) => void;
  /** Wraps the lanes body, e.g. to place panels beside or over it. */
  wrapBody?: (body: ReactNode) => ReactNode;
  /** Drawn under the top `underlayHeight` px of the lanes (the waveform is drawn below it); takes no pointer input. */
  underlay?: (context: WaveformLaneContext) => ReactNode;
  underlayHeight?: number;
  /** Positioned over the lanes without clipping (e.g. a hover preview above them). */
  renderOverlay?: (context: WaveformLaneContext) => ReactNode;
  /** Time ruler height in CSS px; below 12 no tick labels are drawn. */
  rulerHeight?: number;
  /** Touch input only seeks on a tap and leaves drags to the page (thumbnails in a scrolling strip). */
  touchTapOnly?: boolean;
  className?: string;
}

const DEFAULT_RULER = TIMELINE_RULER_PX;
const RULER_LABEL_MIN_HEIGHT = 12;
/** Beat ticks are left out while beats sit closer than this (CSS px). */
const BEAT_TICK_MIN_GAP_PX = 3;
const DRAG_THRESHOLD_PX = 3;
const MIN_LABEL_SPACING_PX = 84;
const FALLBACK_NUDGE_SECONDS = 0.01;

const REGION_STYLE: Record<WaveformRegion["kind"], { fill: string; text: string }> = {
  keep: { fill: "rgba(34,197,94,0.12)", text: "#86efac" },
  regenerate: { fill: "rgba(245,158,11,0.14)", text: "#fcd34d" },
  neutral: { fill: "rgba(156,163,175,0.12)", text: "#d1d5db" },
  regenerated: { fill: "rgba(245,158,11,0.10)", text: "#fcd34d" },
  rerendered: { fill: "rgba(34,211,238,0.10)", text: "#67e8f9" },
};

const clamp = (v: number, lo: number, hi: number): number => Math.min(Math.max(v, lo), hi);

const OVERLAY_BAR_PX = 3;
const HATCH_SPACING_PX = 6;

function drawOverlays(
  ctx: CanvasRenderingContext2D,
  overlays: WaveformOverlay[],
  layer: "under" | "over",
  xOf: (t: number) => number,
  width: number,
  top: number,
  height: number,
): void {
  for (const overlay of overlays) {
    const under = overlay.style === "fill" || overlay.style === "hatch" || overlay.style === "gradient";
    if (under !== (layer === "under")) continue;
    const rawX0 = xOf(overlay.start);
    const rawX1 = xOf(overlay.end);
    const x0 = Math.max(0, rawX0);
    const x1 = Math.min(width, rawX1);
    if (!(x1 > x0) || height <= 0) continue;
    const color = (alpha: number) => `rgba(${overlay.rgb},${alpha})`;
    if (overlay.style === "fill") {
      ctx.fillStyle = color(overlay.alpha);
      ctx.fillRect(x0, top, x1 - x0, height);
    } else if (overlay.style === "gradient") {
      if (overlay.opaqueAt && rawX1 > rawX0) {
        // Unclipped ends, so a partly scrolled-out blend keeps its ramp.
        const gradient = ctx.createLinearGradient(rawX0, 0, rawX1, 0);
        gradient.addColorStop(0, color(overlay.opaqueAt === "start" ? overlay.alpha : 0));
        gradient.addColorStop(1, color(overlay.opaqueAt === "end" ? overlay.alpha : 0));
        ctx.fillStyle = gradient;
      } else {
        ctx.fillStyle = color(overlay.alpha / 2);
      }
      ctx.fillRect(x0, top, x1 - x0, height);
    } else if (overlay.style === "hatch") {
      ctx.save();
      ctx.beginPath();
      ctx.rect(x0, top, x1 - x0, height);
      ctx.clip();
      ctx.strokeStyle = color(overlay.alpha);
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let x = Math.floor((x0 - height) / HATCH_SPACING_PX) * HATCH_SPACING_PX; x < x1; x += HATCH_SPACING_PX) {
        ctx.moveTo(x, top + height);
        ctx.lineTo(x + height, top);
      }
      ctx.stroke();
      ctx.restore();
    } else if (overlay.style === "bar") {
      ctx.fillStyle = color(overlay.alpha);
      ctx.fillRect(x0, top, x1 - x0, Math.min(OVERLAY_BAR_PX, height));
    } else {
      ctx.strokeStyle = color(overlay.alpha);
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 3]);
      ctx.strokeRect(x0 + 0.5, top + 0.5, Math.max(0, x1 - x0 - 1), Math.max(0, height - 1));
      ctx.setLineDash([]);
    }
  }
}

function snapLabel(seconds: number): string {
  if (seconds <= 0) return "Off";
  return seconds >= 1 ? `${roundTime(seconds)} s` : `${Math.round(seconds * 1000)} ms`;
}

const blockLanes = (block: PeakBlock): number => (block.kind === "peaks" ? block.min.length : block.data.length);

interface DrawInput {
  ctx: CanvasRenderingContext2D;
  width: number;
  deviceWidth: number;
  dpr: number;
  ruler: number;
  lanesHeight: number;
  /** Top part of the lanes left transparent for an underlay; the peaks are drawn below it. */
  band: number;
  totalHeight: number;
  view: AudioTimeView;
  blocks: PeakBlock[];
  range: AudioTimeRange | null;
  point: number | null;
  cursor: number | null;
  regions: WaveformRegion[];
  overlays: WaveformOverlay[];
  barLines: ReadonlyArray<number>;
  beatTicks: ReadonlyArray<number>;
  selectionLabel?: string;
  formatLabel: (seconds: number) => string;
}

function drawTimeline(input: DrawInput): void {
  const { ctx, width, deviceWidth, dpr, ruler, lanesHeight, band, totalHeight, view, blocks, range, point, cursor, regions, overlays, barLines, beatTicks, selectionLabel, formatLabel } = input;
  const peaksTop = ruler + band;
  const peaksHeight = lanesHeight - band;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, totalHeight);
  ctx.fillStyle = "#1f2937";
  ctx.fillRect(0, 0, width, ruler);
  ctx.fillStyle = "#111827";
  ctx.fillRect(0, peaksTop, width, peaksHeight);
  if (band > 0 && peaksHeight > 0) {
    ctx.fillStyle = "#374151";
    ctx.fillRect(0, peaksTop, width, 1);
  }
  if (view.span <= 0) return;

  const pxPerSec = width / view.span;
  const xOf = (t: number) => (t - view.start) * pxPerSec;
  const viewEnd = view.start + view.span;
  ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textBaseline = "alphabetic";

  const visibleRegions = regions.filter((r) => r.end > r.start && r.end >= view.start && r.start <= viewEnd);
  for (const region of visibleRegions) {
    const x0 = Math.max(0, xOf(region.start));
    ctx.fillStyle = REGION_STYLE[region.kind].fill;
    ctx.fillRect(x0, ruler, Math.min(width, xOf(region.end)) - x0, lanesHeight);
  }
  drawOverlays(ctx, overlays, "under", xOf, width, ruler, lanesHeight);
  const bars = visibleBarLines(barLines, view, width);
  ctx.fillStyle = "rgba(196,181,253,0.3)";
  for (const { x } of bars.lines) ctx.fillRect(Math.round(x), ruler, 1, lanesHeight);

  const labelled = ruler >= RULER_LABEL_MIN_HEIGHT;
  let labelRight = -Infinity;
  const drawLabel = (x: number, t: number) => {
    // A label that would run off the right edge goes left of its tick; one that would overlap is dropped.
    const label = formatLabel(t);
    const labelWidth = ctx.measureText(label).width;
    const lx = x + 3 + labelWidth <= width ? x + 3 : x - 3 - labelWidth;
    if (lx >= 0 && lx >= labelRight + 6) {
      ctx.fillStyle = "#9ca3af";
      ctx.fillText(label, lx, 11);
      labelRight = lx + labelWidth;
    }
  };
  if (bars.lines.length) {
    // Musical ruler: a short tick per beat, a long one with its time per bar line.
    if (labelled) {
      const beatGap = beatTicks.length > 1
        ? ((beatTicks[beatTicks.length - 1] - beatTicks[0]) / (beatTicks.length - 1)) * pxPerSec : 0;
      if (beatGap >= BEAT_TICK_MIN_GAP_PX) {
        ctx.fillStyle = "#4b5563";
        for (const t of beatTicks) if (t >= view.start && t <= viewEnd) ctx.fillRect(Math.round(xOf(t)), ruler - 4, 1, 4);
      }
      for (const { x, number } of bars.lines) {
        ctx.fillStyle = "#9ca3af";
        ctx.fillRect(Math.round(x), ruler - 8, 1, 8);
        drawLabel(Math.round(x) + 0.5, barLines[number - 1]);
      }
    }
  } else {
    const { major, minor } = chooseTickSpacing(pxPerSec, MIN_LABEL_SPACING_PX);
    const firstTick = Math.ceil(view.start / minor);
    const lastTick = Math.floor(viewEnd / minor);
    for (let k = firstTick; k <= lastTick; k++) {
      const t = k * minor;
      const x = Math.round(xOf(t)) + 0.5;
      const isMajor = Math.abs(t / major - Math.round(t / major)) < 1e-6;
      if (labelled) {
        ctx.fillStyle = isMajor ? "#9ca3af" : "#4b5563";
        ctx.fillRect(x - 0.5, isMajor ? ruler - 8 : ruler - 4, 1, isMajor ? 8 : 4);
      }
      if (isMajor) {
        ctx.fillStyle = "rgba(255,255,255,0.05)";
        ctx.fillRect(x - 0.5, ruler, 1, lanesHeight);
        if (labelled) drawLabel(x, t);
      }
    }
  }

  if (range) {
    const x0 = Math.max(0, xOf(range.start));
    const x1 = Math.min(width, xOf(range.end));
    if (x1 > x0) {
      ctx.fillStyle = "rgba(139,92,246,0.22)";
      ctx.fillRect(x0, ruler, x1 - x0, lanesHeight);
      ctx.fillStyle = "rgba(139,92,246,0.55)";
      ctx.fillRect(x0, 0, x1 - x0, Math.min(3, ruler));
    }
  }

  const primary = blocks[0];
  const laneCount = primary && peaksHeight > 0 ? blockLanes(primary) : 0;
  const laneHeight = peaksHeight / Math.max(1, laneCount);
  const inSelection = (t: number) => !!range && t >= range.start && t < range.end;
  const columnBlocks = blocks.filter((b): b is Extract<PeakBlock, { kind: "peaks" }> => b.kind === "peaks" && blockLanes(b) === laneCount);

  for (let lane = 0; lane < laneCount; lane++) {
    const top = peaksTop + lane * laneHeight;
    const mid = top + laneHeight / 2;
    const amp = (laneHeight / 2) * 0.92;
    ctx.fillStyle = "rgba(255,255,255,0.08)";
    ctx.fillRect(0, Math.round(mid), width, 1 / dpr);
    if (lane > 0) {
      ctx.fillStyle = "#374151";
      ctx.fillRect(0, top, width, 1);
    }
    if (primary.kind === "samples") {
      const data = primary.data[lane];
      ctx.strokeStyle = "#60a5fa";
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let i = 0; i < data.length; i++) {
        const x = xOf(primary.start + i / primary.sampleRate);
        const y = mid - data[i] * amp;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      continue;
    }
    const colWidth = 1 / dpr;
    let lastStyle = "";
    for (let xd = 0; xd < deviceWidth; xd++) {
      const t0 = view.start + xd / dpr / pxPerSec;
      let lo = NaN;
      let hi = NaN;
      for (const block of columnBlocks) {
        if (t0 < block.start || t0 >= block.end) continue;
        const b = Math.floor(((t0 - block.start) / (block.end - block.start)) * block.buckets);
        lo = block.min[lane][b];
        hi = block.max[lane][b];
        if (Number.isFinite(lo) && Number.isFinite(hi)) break;
      }
      if (!Number.isFinite(lo) || !Number.isFinite(hi)) continue;
      const style = inSelection(t0) ? "#c4b5fd" : "#60a5fa";
      if (style !== lastStyle) {
        ctx.fillStyle = style;
        lastStyle = style;
      }
      const yTop = mid - hi * amp;
      const yBottom = mid - lo * amp;
      ctx.fillRect(xd / dpr, yTop, colWidth, Math.max(colWidth, yBottom - yTop));
    }
  }

  if (range) {
    ctx.fillStyle = "#a78bfa";
    for (const t of [range.start, range.end]) {
      const x = xOf(t);
      if (x >= -1 && x <= width + 1) ctx.fillRect(x - 0.5, ruler, 1, lanesHeight);
    }
    if (selectionLabel) {
      ctx.fillStyle = "#ddd6fe";
      ctx.fillText(selectionLabel, Math.max(0, xOf(range.start)) + 6, ruler + 12);
    }
  }
  for (const region of visibleRegions) {
    if (!region.label) continue;
    ctx.fillStyle = REGION_STYLE[region.kind].text;
    ctx.fillText(region.label, Math.max(0, xOf(region.start)) + 4, totalHeight - 5);
  }
  drawOverlays(ctx, overlays, "over", xOf, width, ruler, lanesHeight);
  if (bars.labelEvery > 0) {
    ctx.font = "9px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = "rgba(221,214,254,0.85)";
    for (const { x, number } of bars.lines) {
      if ((number - 1) % bars.labelEvery === 0) ctx.fillText(String(number), Math.round(x) + 2, ruler + band + 9);
    }
    ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
  }
  if (point != null) {
    const x = xOf(point);
    if (x >= -1 && x <= width + 1) {
      ctx.fillStyle = "#a78bfa";
      ctx.fillRect(x - 0.5, ruler, 1, lanesHeight);
    }
  }
  if (cursor != null) {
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
  }
}

/** A "Keys" button opening the timeline's help; Esc closes it without reaching the player. */
function KeysHelp({ children }: { children: ReactNode }) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    if (!open) return;
    const onPointerDown = (event: PointerEvent) => {
      if (rootRef.current && !rootRef.current.contains(event.target as Node)) setOpen(false);
    };
    document.addEventListener("pointerdown", onPointerDown);
    return () => document.removeEventListener("pointerdown", onPointerDown);
  }, [open]);
  return (
    <div
      ref={rootRef}
      className="relative"
      onKeyDown={(e) => {
        if (e.key !== "Escape" || !open) return;
        e.preventDefault();
        e.stopPropagation();
        setOpen(false);
      }}
    >
      <Button size="xs" variant={open ? "primary" : "secondary"} onClick={() => setOpen((v) => !v)} aria-expanded={open} title="Mouse and keyboard controls" className={TOUCH_TARGET}>
        <span className="inline-flex items-center gap-1"><Keyboard className="h-3 w-3" />Keys</span>
      </Button>
      {open && (
        <div role="dialog" aria-label="Mouse and keyboard controls" className="absolute right-0 top-full z-40 mt-1 w-[min(24rem,calc(100vw-2rem))] space-y-1.5 rounded-md border border-gray-700 bg-gray-900 p-2.5 text-[11px] leading-4 text-gray-300 shadow-lg">
          {children}
        </div>
      )}
    </div>
  );
}

export default function WaveformTimeline({
  source,
  transport = null,
  mediaKind = "audio",
  selectionMode = "none",
  selection = null,
  onSelectionChange,
  onSelectionClear,
  point = null,
  onPointChange,
  selectionLabel,
  snapSeconds = 0,
  minLength = 0,
  height = 112,
  disabled = false,
  regions,
  overlays,
  barLines,
  beatTicks,
  channelMode = "split",
  cursor: cursorProp,
  onCursorChange,
  onSeek,
  playheadVisible,
  fallbackDuration = 0,
  onSourceStateChange,
  onDurationChange,
  onHoverTimeChange,
  keyHandlers,
  toolbarStart,
  renderLanes,
  belowScrollbar,
  chrome = "full",
  fill = false,
  onBodyHeightChange,
  wrapBody,
  underlay,
  underlayHeight = 0,
  renderOverlay,
  rulerHeight = DEFAULT_RULER,
  touchTapOnly = false,
  className,
}: WaveformTimelineProps) {
  const minimal = chrome === "minimal";
  const compact = chrome === "compact";
  const ruler = Math.max(0, rulerHeight);
  const canvasId = useId();
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const scrollTrackRef = useRef<HTMLDivElement | null>(null);
  const handleRefs = useRef<Record<"start" | "end" | "point", HTMLDivElement | null>>({ start: null, end: null, point: null });

  const [sourceState, setSourceState] = useState<PeaksSourceState>({ status: "idle" });
  const [peaksError, setPeaksError] = useState<string | null>(null);
  const [blockVersion, setBlockVersion] = useState(0);
  const lastBlockRef = useRef<PeakBlock | null>(null);
  const [width, setWidth] = useState(0);
  const [view, setView] = useState<AudioTimeView>({ start: 0, span: 0 });
  const [hoverTime, setHoverTime] = useState<number | null>(null);
  const onHoverTimeChangeRef = useRef(onHoverTimeChange);
  onHoverTimeChangeRef.current = onHoverTimeChange;
  useEffect(() => onHoverTimeChangeRef.current?.(hoverTime), [hoverTime]);
  const [draftRange, setDraftRange] = useState<AudioTimeRange | null>(null);
  const [draftPoint, setDraftPoint] = useState<number | null>(null);
  const [snap, setSnap] = useState(snapSeconds);
  const [pendingFocus, setPendingFocus] = useState<"start" | "end" | null>(null);

  useEffect(() => setSnap(snapSeconds), [snapSeconds]);

  const onSourceStateChangeRef = useRef(onSourceStateChange);
  onSourceStateChangeRef.current = onSourceStateChange;
  const onDurationChangeRef = useRef(onDurationChange);
  onDurationChangeRef.current = onDurationChange;

  useEffect(() => {
    let active = true;
    lastBlockRef.current = null;
    setPeaksError(null);
    const update = (state: PeaksSourceState) => {
      if (!active) return;
      setSourceState(state);
      onSourceStateChangeRef.current?.(state);
    };
    if (!source) {
      update({ status: "idle" });
      return () => {
        active = false;
      };
    }
    update({ status: "loading" });
    source.load().then(
      (meta) => update({ status: "ready", meta }),
      (error) => update({ status: "error", error: error instanceof Error ? error.message : String(error) }),
    );
    return () => {
      active = false;
    };
  }, [source]);

  const ready = sourceState.status === "ready";
  const duration = sourceState.status === "ready" ? sourceState.meta.duration : fallbackDuration;
  const editable = !disabled && selectionMode !== "none";
  const cursor = cursorProp ?? null;
  const showPlayhead = playheadVisible ?? !!transport;
  // Video with a known rate: frame snapping, frame I/O marks, timecode labels and frame inputs.
  const fps = mediaKind === "video" && transport?.fps ? transport.fps : null;
  const formatTime = useCallback((t: number) => (fps ? formatTimecode(t, fps) : formatTimeMs(t)), [fps]);

  const propRange = isValidRange(selection) && duration > 0
    ? { start: clamp(selection.start, 0, duration), end: clamp(selection.end, 0, duration) }
    : null;
  const shownRange = selectionMode === "range" ? (draftRange ?? (isValidRange(propRange) ? propRange : null)) : null;
  const shownPoint = selectionMode === "point"
    ? (draftPoint ?? (point != null && Number.isFinite(point) && duration > 0 ? clamp(point, 0, duration) : null))
    : null;

  const latest = useRef({ duration, view, width, snap, minLength, selectionMode, editable, shownRange, onSelectionChange, onPointChange });
  latest.current = { duration, view, width, snap, minLength, selectionMode, editable, shownRange, onSelectionChange, onPointChange };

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

  const bodyRef = useRef<HTMLDivElement | null>(null);
  const onBodyHeightChangeRef = useRef(onBodyHeightChange);
  onBodyHeightChangeRef.current = onBodyHeightChange;
  useEffect(() => {
    const el = bodyRef.current;
    if (!fill || !el) return;
    const observer = new ResizeObserver((entries) => onBodyHeightChangeRef.current?.(entries[0].contentRect.height));
    observer.observe(el);
    onBodyHeightChangeRef.current?.(el.clientHeight);
    return () => observer.disconnect();
  }, [fill]);

  // ---- drawing ------------------------------------------------------------
  // Content key so callers may pass a fresh regions array each render.
  const regionsKey = JSON.stringify(regions ?? []);
  const overlaysKey = JSON.stringify(overlays ?? []);
  const barLinesKey = [barLines, beatTicks].map((times) => (times ? `${times.length}:${times[0]}:${times[times.length - 1]}` : "")).join("|");
  const lanesHeight = height;
  const band = underlay ? clamp(underlayHeight, 0, height) : 0;
  const totalHeight = height + ruler;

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

    const blocks: PeakBlock[] = [];
    if (source && ready) {
      const request = peakRequestForView(view, deviceWidth, channelMode, source.maxBuckets);
      const exact = request ? source.peek(request) : null;
      if (exact) {
        lastBlockRef.current = exact;
        blocks.push(exact);
        setPeaksError(null);
      } else {
        if (request) {
          source.request(request).then(
            (block) => {
              if (block) setBlockVersion((v) => v + 1);
            },
            (error) => setPeaksError(error instanceof Error ? error.message : String(error)),
          );
        }
        const overview = source.overview(channelMode);
        const last = lastBlockRef.current;
        if (last && (!overview || blockLanes(last) === blockLanes(overview)) && last.kind === "peaks") blocks.push(last);
        if (overview) blocks.push(overview);
      }
    }

    drawTimeline({
      ctx, width, deviceWidth, dpr, ruler, lanesHeight, band, totalHeight, view, blocks,
      range: shownRange, point: shownPoint, cursor, regions: regions ?? [], overlays: overlays ?? [], barLines: barLines ?? [],
      beatTicks: beatTicks ?? [], selectionLabel, formatLabel: formatTime,
    });
  }, [source, ready, blockVersion, view, width, ruler, lanesHeight, band, totalHeight, regionsKey, overlaysKey, barLinesKey, shownRange?.start, shownRange?.end, shownPoint, cursor, channelMode, selectionLabel, formatTime]); // eslint-disable-line react-hooks/exhaustive-deps

  // ---- playhead -----------------------------------------------------------
  const dragRef = useRef<WaveformDrag | null>(null);
  const playheadTime = transport?.currentTime ?? 0;
  useEffect(() => {
    if (!transport?.playing || dragRef.current) return;
    const next = followView(view, playheadTime, duration);
    if (next) setView(next);
  }, [playheadTime, transport?.playing]); // eslint-disable-line react-hooks/exhaustive-deps

  // ---- pointer interaction -------------------------------------------------
  const timeAtClientX = (clientX: number): number => {
    const { view: v, duration: d } = latest.current;
    const rect = containerRef.current?.getBoundingClientRect();
    if (!rect) return 0;
    return xToTime(clientX - rect.left, v, rect.width, d);
  };

  const emitRange = (range: AudioTimeRange) => latest.current.onSelectionChange?.(range);
  const emitPoint = (seconds: number) => latest.current.onPointChange?.(roundTime(seconds));

  const seekTo = (seconds: number) => {
    onCursorChange?.(seconds);
    if (onSeek) onSeek(seconds);
    else transport?.seek(seconds);
  };
  const seekToRef = useRef(seekTo);
  seekToRef.current = seekTo;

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
    else if (drag.kind === "cursor") seekToRef.current(t);
    else setDraftRange(rangeForDrag(drag, t, d, step, minLen, false));
  };

  onWindowPointerUp.current = (e: PointerEvent) => {
    const drag = dragRef.current;
    endDrag();
    setDraftRange(null);
    setDraftPoint(null);
    if (!drag || e.type === "pointercancel") return;
    const { duration: d, snap: step, minLength: minLen } = latest.current;
    const commit = resolveDragEnd(drag, timeAtClientX(e.clientX), d, step, minLen);
    if (commit.kind === "seek") seekToRef.current(commit.time);
    else if (commit.kind === "point") {
      onCursorChange?.(commit.time);
      if (latest.current.selectionMode === "point" && latest.current.editable) emitPoint(commit.time);
    } else if (commit.kind === "range") {
      emitRange(commit.range);
      if (commit.focus) setPendingFocus(commit.focus);
    }
  };

  useEffect(() => endDrag, []); // eslint-disable-line react-hooks/exhaustive-deps

  const beginDrag = (kind: WaveformDragKind, e: React.PointerEvent, fromHandle: boolean) => {
    const t = timeAtClientX(e.clientX);
    const { snap: step, duration: d, shownRange: base } = latest.current;
    dragRef.current = { kind, originX: e.clientX, originTime: clamp(snapTime(t, step), 0, d), moved: false, fromHandle, base };
    window.addEventListener("pointermove", windowMove);
    window.addEventListener("pointerup", windowUp);
    window.addEventListener("pointercancel", windowUp);
  };

  const tapRef = useRef<{ id: number; x: number } | null>(null);
  const onLanesPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 || !ready) return;
    if (touchTapOnly && e.pointerType !== "mouse") {
      tapRef.current = { id: e.pointerId, x: e.clientX };
      return;
    }
    e.preventDefault();
    containerRef.current?.focus();
    const rect = containerRef.current?.getBoundingClientRect();
    const inRuler = rect ? e.clientY - rect.top < ruler : false;
    let kind: WaveformDragKind = "cursor";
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
    if (kind === "point") {
      if (shownPoint == null) return;
      emitPoint(clamp(nudgeTime(shownPoint, direction, coarse, snap, FALLBACK_NUDGE_SECONDS), 0, duration));
      return;
    }
    if (!shownRange) return;
    emitRange(resizeRangeEdge(shownRange, kind, nudgeTime(shownRange[kind], direction, coarse, snap, FALLBACK_NUDGE_SECONDS), duration, minLength));
  };

  const onHandleKeyDown = (kind: "start" | "end" | "point") => (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (!editable) return;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      e.stopPropagation();
      nudge(kind, e.key === "ArrowLeft" ? -1 : 1, e.shiftKey);
    }
  };

  useEffect(() => {
    if (!pendingFocus) return;
    handleRefs.current[pendingFocus]?.focus({ preventScroll: true });
    setPendingFocus(null);
  }, [pendingFocus, shownRange?.start, shownRange?.end]); // eslint-disable-line react-hooks/exhaustive-deps

  // ---- zoom / scroll ------------------------------------------------------
  const zoomBy = useCallback((factor: number) => {
    if (!(duration > 0)) return;
    setView((v) => zoomView(v, duration, factor, v.start + v.span / 2, 0.5));
  }, [duration]);
  const fitAll = () => duration > 0 && setView({ start: 0, span: duration });
  const zoomToSelection = () => {
    if (!shownRange || !(duration > 0)) return;
    setView(zoomToRange(shownRange, duration));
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

  // ---- keyboard -----------------------------------------------------------
  const positionNow = () => (transport && (showPlayhead || cursor == null) ? transport.getTime() : cursor ?? 0);

  const runKeyAction = (action: PlayerKeyAction): boolean => {
    if (!ready && action.type !== "togglePlay") return false;
    switch (action.type) {
      case "togglePlay": {
        const handler = keyHandlers?.togglePlay === undefined ? transport?.toggle : keyHandlers.togglePlay;
        if (!handler) return false;
        handler();
        return true;
      }
      case "seekStart":
        seekTo(0);
        return true;
      case "seekEnd":
        seekTo(duration);
        return true;
      case "step": {
        const now = positionNow();
        const fps = transport?.fps ?? null;
        seekTo(action.unit === "frames" && fps
          ? stepFramesTime(now, action.amount, fps, duration)
          : stepSecondsTime(now, action.amount, duration));
        return true;
      }
      case "markIn":
      case "markOut": {
        if (selectionMode !== "range" || !editable) return false;
        const edge = action.type === "markIn" ? "start" : "end";
        const at = fps ? videoMarkTime(edge, positionNow(), fps, duration) : clamp(snapTime(positionNow(), snap), 0, duration);
        const range = markRangeEdge(shownRange, edge, at, duration, minLength);
        if (isValidRange(range)) emitRange(range);
        return true;
      }
      case "toggleLoop": {
        const handler = keyHandlers?.toggleLoop === undefined ? (transport ? () => transport.setLoop(!transport.loop) : null) : keyHandlers.toggleLoop;
        if (!handler) return false;
        handler();
        return true;
      }
      case "zoom":
        zoomBy(action.factor);
        return true;
      case "clearSelection":
        if (selectionMode !== "range" || !editable || !onSelectionClear || !shownRange) return false;
        onSelectionClear();
        return true;
      default:
        return false;
    }
  };

  const keyHandler: MediaKeyHandler = (e) => {
    if (isKeyTargetOwnedByControl(e.target as HTMLElement, e.key)) return false;
    const action = playerKeyAction(e, mediaKind, transport?.fps ?? null);
    return !!action && runKeyAction(action);
  };
  const inScope = useMediaKeyHandler(keyHandler);
  const rootKeyProps = inScope
    ? {}
    : { [MEDIA_PLAYER_ATTRIBUTE]: "", onKeyDown: (e: React.KeyboardEvent<HTMLDivElement>) => dispatchMediaPlayerKey(e, [keyHandler]) };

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

  const xOf = (t: number) => timeToX(t, view, width);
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
        style={{ left: x, top: ruler, bottom: 0 }}
      >
        <div className="mx-auto h-full w-0.5 bg-violet-300/70 group-hover:bg-violet-200 group-focus:bg-white" />
        <div className="absolute left-0 top-0 h-3 w-3 rounded-sm bg-violet-400 group-focus:ring-2 group-focus:ring-white" />
      </div>
    );
  };

  const snapOptions: Array<{ value: number; label: string }> = fps
    ? [{ value: 0, label: "Off" }, { value: 1 / fps, label: "1 frame" }, { value: 10 / fps, label: "10 frames" }]
    : Array.from(new Set<number>([...SNAP_CHOICES_SECONDS, snapSeconds])).sort((a, b) => a - b).map((value) => ({ value, label: snapLabel(value) }));
  const viewEnd = view.start + view.span;
  const playheadX = xOf(playheadTime);
  const playheadShown = showPlayhead && view.span > 0 && playheadX >= 0 && playheadX <= width;
  const overlay = sourceState.status === "loading"
    ? "Decoding audio…"
    : sourceState.status === "error"
      ? `Waveform unavailable: ${sourceState.error}`
      : null;

  const lanesContext: WaveformLaneContext = { view, width, duration };
  const laneReady = width > 0 && view.span > 0;
  const wrap = compact && wrapBody ? wrapBody : (node: ReactNode) => node;
  const togglesPlay = keyHandlers?.togglePlay === undefined ? !!transport : keyHandlers.togglePlay != null;
  const togglesLoop = keyHandlers?.toggleLoop === undefined ? !!transport : keyHandlers.toggleLoop != null;
  const editHelp = selectionMode === "range"
    ? "Drag to select, drag an edge to resize, drag inside to move; click outside sets the cursor."
    : selectionMode === "point" ? "Click or drag to set the position." : null;
  const keyRows: Array<[string, string]> = [
    ...(togglesPlay ? [["Space", "Play / pause"] as [string, string]] : []),
    ["Home / End", "Go to the start / end"],
    ["← / →", fps ? "1 frame (Shift: 10 frames)" : "1 s (Shift: 10 s)"],
    ...(selectionMode === "range" && editable
      ? [["I / O", fps ? "First / last frame of the selection at the frame on screen" : "Selection start / end at the playhead"] as [string, string]]
      : []),
    ...(togglesLoop ? [["L", "Loop on / off"] as [string, string]] : []),
    ["+ / −", "Zoom in / out"],
    ...(selectionMode === "range" && editable && onSelectionClear ? [["Esc", "Clear the selection"] as [string, string]] : []),
  ];
  const zoomButtons = (
    <>
      <Button size="xs" variant="secondary" onClick={() => zoomBy(2)} disabled={!ready} title="Zoom out" className={TOUCH_TARGET}>
        <ZoomOut className="h-3 w-3" />
      </Button>
      <Button size="xs" variant="secondary" onClick={() => zoomBy(0.5)} disabled={!ready} title="Zoom in" className={TOUCH_TARGET}>
        <ZoomIn className="h-3 w-3" />
      </Button>
      <Button size="xs" variant="secondary" onClick={fitAll} disabled={!ready} title="Show the whole clip" className={TOUCH_TARGET}>
        Fit
      </Button>
      {selectionMode === "range" && (compact ? (
        <Button size="xs" variant="secondary" onClick={zoomToSelection} disabled={!ready || !shownRange} title="Zoom to the selected range" aria-label="Zoom to the selected range" className={TOUCH_TARGET}>
          <ScanSearch className="h-3 w-3" />
        </Button>
      ) : (
        <Button size="xs" variant="secondary" onClick={zoomToSelection} disabled={!ready || !shownRange} title="Zoom to the selected range" className={TOUCH_TARGET}>
          Zoom to selection
        </Button>
      ))}
    </>
  );
  const snapControl = selectionMode !== "none" && (
    <label className={cn("flex items-center gap-1 text-xs text-gray-400", !compact && "ml-auto")}>
      Snap
      <select
        value={String(snap)}
        onChange={(e) => setSnap(parseFloat(e.target.value))}
        disabled={disabled}
        className={cn("h-6 rounded border border-gray-700 bg-gray-800 px-1 text-xs text-gray-100 focus:border-violet-500 focus:outline-none", TOUCH_FIELD)}
      >
        {snapOptions.map((option) => (
          <option key={option.value} value={String(option.value)}>{option.label}</option>
        ))}
      </select>
    </label>
  );
  const inlineInput = cn("h-6 w-20 px-1.5", TOUCH_FIELD);
  const inlineField = (label: string, input: ReactNode) => (
    <label className="flex items-center gap-1 text-[11px] text-gray-400">{label}{input}</label>
  );

  return (
    <div
      className={cn(compact ? cn("flex flex-col", fill && "min-h-0") : minimal ? "space-y-1" : "space-y-2", className)}
      style={compact ? { gap: TIMELINE_BODY_GAP_PX } : undefined}
      {...rootKeyProps}
    >
      {chrome === "full" && <div className="flex flex-wrap items-center gap-1.5">
        {toolbarStart}
        {toolbarStart && <span className="mx-1 h-4 w-px bg-gray-700" />}
        {zoomButtons}
        {snapControl}
      </div>}

      {compact && <div className="flex shrink-0 flex-wrap items-center gap-x-1.5 gap-y-1">
        {toolbarStart}
        {toolbarStart && <span className="mx-1 h-4 w-px bg-gray-700" />}
        {zoomButtons}
        {snapControl}
        {selectionMode === "range" && fps && <>
          {inlineField("First", <NumberInput
            label="Selection first frame"
            value={shownRange ? frameBoundaryAt(shownRange.start, fps) : 0}
            onCommit={(v) => commitTypedEdge("start", Math.max(0, Math.round(v)) / fps)}
            min={0}
            max={duration > 0 ? lastFrameIndex(duration, fps) : undefined}
            step={1}
            parse="int"
            disabled={!editable || !ready}
            className={inlineInput}
          />)}
          {inlineField("Last", <NumberInput
            label="Selection last frame"
            value={shownRange ? Math.max(0, frameBoundaryAt(shownRange.end, fps) - 1) : 0}
            onCommit={(v) => commitTypedEdge("end", (Math.max(0, Math.round(v)) + 1) / fps)}
            min={0}
            max={duration > 0 ? lastFrameIndex(duration, fps) : undefined}
            step={1}
            parse="int"
            disabled={!editable || !ready}
            className={inlineInput}
          />)}
          <span className="font-mono text-[11px] tabular-nums text-gray-400">
            Length {shownRange ? `${frameBoundaryAt(shownRange.end, fps) - frameBoundaryAt(shownRange.start, fps)} frames` : "--"}
          </span>
        </>}
        {selectionMode === "range" && !fps && <>
          {inlineField("Start", <NumberInput
            label="Selection start (s)"
            value={shownRange?.start ?? selection?.start ?? 0}
            onCommit={(v) => commitTypedEdge("start", v)}
            min={0}
            max={duration > 0 ? roundTime(duration) : undefined}
            step="any"
            parse="float"
            disabled={!editable || !ready}
            className={inlineInput}
          />)}
          {inlineField("End", <NumberInput
            label="Selection end (s)"
            value={shownRange?.end ?? selection?.end ?? 0}
            onCommit={(v) => commitTypedEdge("end", v)}
            min={0}
            max={duration > 0 ? roundTime(duration) : undefined}
            step="any"
            parse="float"
            disabled={!editable || !ready}
            className={inlineInput}
          />)}
          <span className="font-mono text-[11px] tabular-nums text-gray-400">
            Length {shownRange ? formatTimeMs(shownRange.end - shownRange.start) : "--:--.---"}
          </span>
        </>}
        {selectionMode === "point" && inlineField("Position (s)", <NumberInput
          label="Position (s)"
          value={shownPoint ?? point ?? 0}
          onCommit={(v) => emitPoint(duration > 0 ? clamp(v, 0, duration) : Math.max(0, v))}
          min={0}
          max={duration > 0 ? roundTime(duration) : undefined}
          step="any"
          parse="float"
          disabled={!editable || !ready}
          className={inlineInput}
        />)}
        {/* px line height: a rem one shrinks under the mobile UI font scale and the 10px lines overlap. */}
        <div className="ml-auto grid grid-cols-[auto_auto] gap-x-3 whitespace-nowrap font-mono text-[10px] leading-[12px] tabular-nums text-gray-400">
          <span>Duration {formatTime(duration)}</span>
          {transport && showPlayhead && <span>Playhead {formatTime(playheadTime)}</span>}
          {cursor != null && <span>Cursor {formatTime(cursor)}</span>}
          <span>Pointer {hoverTime != null ? formatTime(hoverTime) : "--"}</span>
          <span>View {formatTime(view.start)}–{formatTime(viewEnd)}</span>
        </div>
        <KeysHelp>
          <p className="text-gray-400">Keys act while the focus is in the player (click the waveform or a control first).</p>
          <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5">
            {keyRows.map(([keys, action]) => (
              <div key={keys} className="contents">
                <dt className="font-mono text-gray-200">{keys}</dt>
                <dd>{action}</dd>
              </div>
            ))}
          </dl>
          <p>
            {editHelp ? `${editHelp} ` : ""}
            Ctrl/Cmd+wheel zooms at the pointer; Shift+wheel scrolls.{editable ? " Arrow keys move a focused handle by one snap step (Shift: 10 steps)." : ""}
          </p>
        </KeysHelp>
      </div>}

      {wrap(<div
        ref={bodyRef}
        className={cn(compact ? "flex flex-col" : minimal ? "space-y-1" : "space-y-2", compact && fill && "min-h-0 flex-1 overflow-y-auto")}
        style={compact ? { gap: TIMELINE_BODY_GAP_PX } : undefined}
      >
      <div className="relative">
      <div
        ref={containerRef}
        tabIndex={0}
        aria-label={mediaKind === "video" ? "Video timeline" : "Audio waveform"}
        className={cn(
          "relative select-none overflow-hidden rounded border border-gray-700 focus:outline-none focus-visible:ring-1 focus-visible:ring-violet-500",
          touchTapOnly ? "touch-manipulation" : "touch-none",
        )}
        style={{ height: totalHeight }}
        onPointerDown={onLanesPointerDown}
        onPointerUp={(e) => {
          const tap = tapRef.current;
          tapRef.current = null;
          if (tap && tap.id === e.pointerId && Math.abs(e.clientX - tap.x) < DRAG_THRESHOLD_PX) seekTo(timeAtClientX(e.clientX));
        }}
        onPointerCancel={() => {
          tapRef.current = null;
        }}
        onPointerMove={(e) => {
          if (!dragRef.current && ready) setHoverTime(timeAtClientX(e.clientX));
        }}
        onPointerLeave={() => setHoverTime(null)}
      >
        {underlay && band > 0 && laneReady && (
          <div className="pointer-events-none absolute inset-x-0 overflow-hidden" style={{ top: ruler, height: band }}>
            {underlay(lanesContext)}
          </div>
        )}
        <canvas id={canvasId} ref={canvasRef} className="absolute inset-0 h-full w-full" />
        {selectionMode === "range" && shownRange && (
          <>
            {renderHandle("start", shownRange.start, "Selection start")}
            {renderHandle("end", shownRange.end, "Selection end")}
          </>
        )}
        {selectionMode === "point" && shownPoint != null && renderHandle("point", shownPoint, "Position")}
        <div
          className="pointer-events-none absolute left-0 top-0 z-20 h-full w-px bg-emerald-400"
          style={{ display: playheadShown ? "block" : "none", transform: `translateX(${playheadShown ? playheadX : 0}px)` }}
        />
        {overlay && (
          <div className="absolute inset-0 flex items-center justify-center bg-gray-900/70 px-4 text-center text-xs text-gray-400">
            {overlay}
          </div>
        )}
        {!overlay && peaksError && (
          <div className="absolute bottom-1 right-2 text-[11px] text-red-300">Peaks request failed: {peaksError}</div>
        )}
      </div>
      {renderOverlay && laneReady && renderOverlay(lanesContext)}
      </div>

      {renderLanes && laneReady && renderLanes(lanesContext)}

      {(!minimal || scrollable) && <div
        ref={scrollTrackRef}
        role="scrollbar"
        aria-controls={canvasId}
        aria-orientation="horizontal"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(scrollable ? (view.start / (duration - view.span)) * 100 : 0)}
        className={cn("relative shrink-0 rounded bg-gray-800", !scrollable && "opacity-50")}
        style={{ height: TIMELINE_SCROLLBAR_PX }}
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
      </div>}
      </div>)}

      {belowScrollbar}

      {chrome === "full" && <>
      <div className="flex flex-wrap gap-x-3 gap-y-1 font-mono text-[11px] tabular-nums text-gray-400">
        <span>Duration {formatTime(duration)}</span>
        {cursor != null && <span>Cursor {formatTime(cursor)}</span>}
        {transport && showPlayhead && <span>Playhead {formatTime(playheadTime)}</span>}
        <span>Pointer {hoverTime != null ? formatTime(hoverTime) : "--"}</span>
        <span>View {formatTime(view.start)}–{formatTime(viewEnd)}</span>
      </div>

      {selectionMode === "range" && fps && (
        <div className="grid grid-cols-3 items-end gap-2">
          <div>
            <label className="mb-1 block text-xs text-gray-400">First frame</label>
            <NumberInput
              label="Selection first frame"
              value={shownRange ? frameBoundaryAt(shownRange.start, fps) : 0}
              onCommit={(v) => commitTypedEdge("start", Math.max(0, Math.round(v)) / fps)}
              min={0}
              max={duration > 0 ? lastFrameIndex(duration, fps) : undefined}
              step={1}
              parse="int"
              disabled={!editable || !ready}
              className="w-full"
            />
          </div>
          <div>
            <label className="mb-1 block text-xs text-gray-400">Last frame</label>
            <NumberInput
              label="Selection last frame"
              value={shownRange ? Math.max(0, frameBoundaryAt(shownRange.end, fps) - 1) : 0}
              onCommit={(v) => commitTypedEdge("end", (Math.max(0, Math.round(v)) + 1) / fps)}
              min={0}
              max={duration > 0 ? lastFrameIndex(duration, fps) : undefined}
              step={1}
              parse="int"
              disabled={!editable || !ready}
              className="w-full"
            />
          </div>
          <p className="pb-1.5 font-mono text-[11px] tabular-nums text-gray-400">
            Length {shownRange ? `${frameBoundaryAt(shownRange.end, fps) - frameBoundaryAt(shownRange.start, fps)} frames` : "--"}
          </p>
        </div>
      )}
      {selectionMode === "range" && !fps && (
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
              disabled={!editable || !ready}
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
              disabled={!editable || !ready}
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
              disabled={!editable || !ready}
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
          {fps ? " I and O mark the first and last frame of the selection at the frame on screen." : ""}
        </p>
      )}
      </>}
    </div>
  );
}
