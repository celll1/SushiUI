"use client";

import { memo, useMemo } from "react";
import { cn } from "@/lib/utils";
import type { AudioHarmony } from "@/utils/api";
import { type AudioTimeView, timeToX } from "@/utils/audioWaveform";
import {
  chordTint,
  formatChordTooltip,
  formatKeyTooltip,
  isNoChord,
  keyTint,
  visibleSpanRange,
} from "@/utils/audioHarmonyDisplay";

export const HARMONY_KEY_BAND_PX = 16;
export const HARMONY_CHORD_BAND_PX = 28;
/** Lane height at lg and up (1px borders included), for allocateAudioLaneHeights; below lg the chord band is 40px for touch. */
export const HARMONY_LANE_PX = HARMONY_KEY_BAND_PX + HARMONY_CHORD_BAND_PX + 2;

const LABEL_MIN_PX = 14;
/** Bar lines are drawn only while neighbouring ones stay at least this far apart. */
const BAR_LINE_MIN_GAP_PX = 6;

export interface HarmonyLaneProps {
  harmony: AudioHarmony | null;
  loading: boolean;
  error: string | null;
  view: AudioTimeView;
  /** CSS px; the lane spans the same width as the waveform it accompanies. */
  width: number;
  /** Index into `harmony.chords` whose details are shown. */
  selected: number | null;
  onSelect: (index: number | null) => void;
  className?: string;
}

interface Block {
  index: number;
  left: number;
  width: number;
}

function blocks(spans: ReadonlyArray<{ start: number; end: number }>, view: AudioTimeView, width: number): Block[] {
  if (!(view.span > 0) || width <= 0) return [];
  const [first, last] = visibleSpanRange(spans, view.start, view.span);
  const out: Block[] = [];
  for (let i = first; i <= last; i++) {
    const x0 = Math.max(0, timeToX(spans[i].start, view, width));
    const x1 = Math.min(width, timeToX(spans[i].end, view, width));
    if (x1 > x0) out.push({ index: i, left: x0, width: x1 - x0 });
  }
  return out;
}

/** Local keys (top band) and chords (bottom band) for the waveform's view. */
function HarmonyLane({ harmony, loading, error, view, width, selected, onSelect, className }: HarmonyLaneProps) {
  const keyBlocks = useMemo(() => (harmony ? blocks(harmony.keys, view, width) : []), [harmony, view, width]);
  const chordBlocks = useMemo(() => (harmony ? blocks(harmony.chords, view, width) : []), [harmony, view, width]);
  const barLines = useMemo(() => {
    const downbeats = harmony?.downbeats ?? [];
    if (!(view.span > 0) || width <= 0 || downbeats.length < 2) return [];
    const gap = ((downbeats[downbeats.length - 1] - downbeats[0]) / (downbeats.length - 1) / view.span) * width;
    if (gap < BAR_LINE_MIN_GAP_PX) return [];
    return downbeats
      .filter((t) => t >= view.start && t <= view.start + view.span)
      .map((t) => timeToX(t, view, width));
  }, [harmony, view, width]);
  const status = error
    ? `Keys and chords unavailable: ${error}`
    : loading ? "Analysing keys and chords…" : harmony && !harmony.chords.length ? "No chords found" : null;

  return (
    <div
      role="group"
      aria-label="Keys and chords"
      title="Keys (top) and chords (bottom) with estimated bar lines. Estimated from the audio."
      className={cn("relative flex flex-col overflow-hidden rounded border border-gray-700 bg-gray-900", className)}
    >
      <div className="relative shrink-0 border-b border-gray-800" style={{ height: HARMONY_KEY_BAND_PX }}>
        {harmony && keyBlocks.map(({ index, left, width: w }) => {
          const key = harmony.keys[index];
          return (
            <div
              key={index}
              title={formatKeyTooltip(key)}
              className="absolute inset-y-0 overflow-hidden whitespace-nowrap px-1 text-[10px] leading-[16px] text-gray-100"
              style={{ left, width: Math.max(1, w - 1), background: keyTint(key) }}
            >
              {w >= LABEL_MIN_PX ? key.key : null}
            </div>
          );
        })}
      </div>
      <div className="relative h-[28px] shrink-0 max-lg:h-[40px]">
        {harmony && chordBlocks.map(({ index, left, width: w }) => {
          const chord = harmony.chords[index];
          if (isNoChord(chord)) return null;
          const active = selected === index;
          const tooltip = formatChordTooltip(chord);
          return (
            <button
              key={index}
              type="button"
              title={tooltip}
              aria-label={tooltip}
              aria-pressed={active}
              onClick={() => onSelect(active ? null : index)}
              className={cn(
                "absolute inset-y-0 overflow-hidden text-ellipsis whitespace-nowrap rounded-[2px] px-1 text-left text-[11px] font-medium text-gray-50",
                "focus:outline-none focus-visible:ring-1 focus-visible:ring-white hover:ring-1 hover:ring-white/60",
                active && "ring-1 ring-white",
              )}
              style={{ left, width: Math.max(1, w - 1), background: chordTint(chord, active ? 0.8 : 0.45) }}
            >
              {w >= LABEL_MIN_PX ? chord.label : null}
            </button>
          );
        })}
        {barLines.map((x) => (
          <div
            key={x}
            aria-hidden="true"
            className="pointer-events-none absolute inset-y-0 w-px bg-white/25"
            style={{ left: x }}
          />
        ))}
      </div>
      {status && (
        <div className={cn("absolute inset-0 flex items-center truncate px-2 text-[11px]", error ? "text-red-300" : "text-gray-500")}>
          {status}
        </div>
      )}
    </div>
  );
}

export default memo(HarmonyLane);
