"use client";

import { memo, useLayoutEffect, useRef, useState } from "react";
import { X } from "lucide-react";
import { cn } from "@/lib/utils";
import type { AudioHarmony, AudioHarmonyChord, AudioHarmonyTension } from "@/utils/api";
import {
  chordBassLine,
  chordCategoryBadge,
  chordDetailRows,
  chordFunctionText,
  chordPivotText,
  formatKeyTooltip,
  harmonyIndexAt,
  harmonyNextIndex,
  isNoChord,
  keyTint,
} from "@/utils/audioHarmonyDisplay";
import { TOUCH_TARGET } from "./touchTargets";

/** Below this width (CSS px) the display is one row. */
export const HARMONY_NOW_COMPACT_PX = 520;

export interface HarmonyNowProps {
  harmony: AudioHarmony;
  /** Playback position in seconds. */
  time: number;
  /** Index into `harmony.chords` picked in the lane; its details are shown under the current chord. */
  selected?: number | null;
  onClearSelected?: () => void;
  className?: string;
}

function spanAt<T extends { start: number; end: number }>(spans: T[], t: number): number {
  const index = harmonyIndexAt(spans, t);
  if (index >= 0 || !spans.length) return index;
  return t < spans[0].start ? -1 : t >= spans[spans.length - 1].end ? spans.length - 1 : -1;
}

function TensionChips({ tensions }: { tensions: AudioHarmonyTension[] }) {
  return (
    <span className="inline-flex flex-wrap gap-1">
      {tensions.map((tension) => (
        <span
          key={tension.degree}
          title={tension.available ? "In the chord scale" : "Outside the chord scale"}
          className={cn(
            "rounded px-1 font-mono text-[11px] leading-4",
            tension.available ? "bg-emerald-900/60 text-emerald-200" : "bg-amber-900/60 text-amber-200",
          )}
        >
          {tension.degree}{tension.available ? "" : " (outside)"}
        </span>
      ))}
    </span>
  );
}

function CategoryBadge({ chord }: { chord: AudioHarmonyChord }) {
  const badge = chordCategoryBadge(chord);
  if (!badge) return null;
  return (
    <span className="shrink-0 rounded bg-sky-900/60 px-1 text-[11px] leading-4 text-sky-200">{badge}</span>
  );
}

function ChordDetails({ chord, onClose }: { chord: AudioHarmonyChord; onClose?: () => void }) {
  return (
    <div className="mt-2 border-t border-gray-800 pt-2">
      <div className="mb-1 flex items-center gap-2">
        <span className="text-[11px] font-medium text-gray-300">Selected chord</span>
        {onClose && (
          <button
            type="button"
            onClick={onClose}
            title="Close the chord details"
            aria-label="Close the chord details"
            className={cn("ml-auto inline-flex items-center justify-center rounded p-0.5 text-gray-400 hover:bg-gray-800 hover:text-gray-100 focus:outline-none focus:ring-1 focus:ring-violet-400", TOUCH_TARGET)}
          >
            <X className="h-3.5 w-3.5" />
          </button>
        )}
      </div>
      <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-xs">
        {chordDetailRows(chord).map(([label, value]) => (
          <div key={label} className="contents">
            <dt className="text-gray-400">{label}</dt>
            <dd className="min-w-0 break-words text-gray-100">
              {label === "Tensions" && chord.tensions?.length ? <TensionChips tensions={chord.tensions} /> : value}
            </dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

/** The key and chord at the playback position, large, with the next chord and the time until it. */
function HarmonyNow({ harmony, time, selected = null, onClearSelected, className }: HarmonyNowProps) {
  const rootRef = useRef<HTMLElement | null>(null);
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    const el = rootRef.current;
    if (!el) return;
    setWidth(el.clientWidth);
    const observer = new ResizeObserver((entries) => setWidth(entries[0].contentRect.width));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  const compact = width < HARMONY_NOW_COMPACT_PX;

  const keyIndex = spanAt(harmony.keys, time);
  const key = keyIndex >= 0 ? harmony.keys[keyIndex] : null;
  const chordIndex = spanAt(harmony.chords, time);
  const chord = chordIndex >= 0 ? harmony.chords[chordIndex] : null;
  const nextIndex = harmonyNextIndex(harmony.chords, time);
  const next = nextIndex >= 0 ? harmony.chords[nextIndex] : null;
  const until = next ? Math.max(0, next.start - time) : null;
  const picked = selected != null ? harmony.chords[selected] ?? null : null;

  const noChord = !chord || isNoChord(chord);
  const chordLabel = noChord ? "No chord" : chord.label;
  const nextLabel = next ? (isNoChord(next) ? "No chord" : next.label) : null;
  const bassLine = chord && !noChord ? chordBassLine(chord) : null;
  const tensions = chord && !noChord ? chord.tensions ?? [] : [];
  const functionText = chord ? chordFunctionText(chord) : null;
  const pivotText = chord && !noChord ? chordPivotText(chord) : null;

  return (
    <section
      ref={rootRef}
      aria-label="Key and chord at the playback position"
      className={cn("min-w-0 rounded border border-gray-700 bg-gray-900/70", compact ? "px-2 py-1" : "px-3 py-2", className)}
    >
      {compact ? (
        <div className="flex min-w-0 items-baseline gap-2 whitespace-nowrap">
          {key && (
            <span
              title={formatKeyTooltip(key)}
              className="shrink-0 rounded px-1 text-[11px] text-gray-50"
              style={{ background: keyTint(key) }}
            >
              {key.key}
            </span>
          )}
          <span className={cn("min-w-0 truncate text-lg font-bold leading-7", noChord ? "text-gray-500" : "text-gray-50")}>
            {chordLabel}
          </span>
          {functionText && <span className="shrink-0 font-mono text-xs text-violet-300">{functionText}</span>}
          {chord && !noChord && <CategoryBadge chord={chord} />}
          {nextLabel && (
            <span className="ml-auto min-w-0 shrink truncate text-[11px] text-gray-400">
              → {nextLabel} <span className="tabular-nums">{until != null ? `${until.toFixed(1)} s` : ""}</span>
            </span>
          )}
        </div>
      ) : (
        <div className="flex min-w-0 items-stretch gap-4">
          <div className="w-40 shrink-0" title={key ? formatKeyTooltip(key) : undefined}>
            <div className="text-[10px] uppercase tracking-wide text-gray-500">Key</div>
            {key ? (
              <>
                <div className="flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 shrink-0 rounded-sm" style={{ background: keyTint(key, 0.9) }} />
                  <span className="truncate text-sm font-semibold text-gray-50">{key.key}</span>
                </div>
                <div className="truncate text-[11px] text-gray-400">{key.scale_name}</div>
                <div className="truncate font-mono text-[11px] text-gray-500">{key.scale.join(" ")}</div>
              </>
            ) : (
              <div className="text-sm text-gray-500">—</div>
            )}
          </div>
          <div className="min-w-0 flex-1">
            <div className="text-[10px] uppercase tracking-wide text-gray-500">Chord</div>
            <div className={cn("truncate text-2xl font-bold leading-8", noChord ? "text-gray-500" : "text-gray-50")}>{chordLabel}</div>
            {(functionText || bassLine) && (
              <div className="flex min-w-0 items-center gap-2 text-xs text-gray-300">
                {functionText && <span className="shrink-0 font-mono text-violet-300">{functionText}</span>}
                {chord && !noChord && <CategoryBadge chord={chord} />}
                {bassLine && <span className="min-w-0 truncate">{bassLine}</span>}
              </div>
            )}
            {pivotText && <div className="truncate text-[11px] text-sky-300">Pivot: {pivotText}</div>}
            {tensions.length > 0 && <div className="mt-0.5"><TensionChips tensions={tensions} /></div>}
          </div>
          <div className="w-32 shrink-0 text-right">
            <div className="text-[10px] uppercase tracking-wide text-gray-500">Next</div>
            {nextLabel ? (
              <>
                <div className="truncate text-base font-semibold text-gray-200">{nextLabel}</div>
                <div className="text-[11px] tabular-nums text-gray-400">in {until != null ? until.toFixed(1) : "—"} s</div>
              </>
            ) : (
              <div className="text-sm text-gray-500">—</div>
            )}
          </div>
        </div>
      )}
      {picked && <ChordDetails chord={picked} onClose={onClearSelected} />}
    </section>
  );
}

export default memo(HarmonyNow);
