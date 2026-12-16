"use client";

import { useEffect, useMemo, useRef } from "react";
import { cn } from "@/lib/utils";
import type { AudioEditHistoryResponse, AudioEditRegion } from "@/utils/api";
import { type AudioTimeView, timeToX } from "@/utils/audioWaveform";
import {
  type AudioEditRow,
  type AudioEditScope,
  type AudioEditSpan,
  AUDIO_EDIT_ROLE_RGB,
  AUDIO_EDIT_ROW_PX,
  audioEditLaneHeight,
  audioEditLegend,
  audioEditNotes,
  audioEditRowTop,
  audioEditRows,
  formatAudioEditRow,
  formatAudioEditSpanTooltip,
} from "@/utils/audioEditHistory";

const MIN_SPAN_PX = 2;

function rowAlpha(row: AudioEditRow): number {
  if (row.aggregated > 0) return 0.35;
  return row.depth === 0 ? 0.9 : 0.5;
}

function spanBackground(span: AudioEditSpan, alpha: number): string {
  const rgb = AUDIO_EDIT_ROLE_RGB[span.role];
  if (span.entry.exact) return `rgba(${rgb},${alpha})`;
  return `repeating-linear-gradient(135deg, rgba(${rgb},${alpha}) 0 3px, rgba(${rgb},${alpha * 0.3}) 3px 6px)`;
}

export interface EditHistoryLaneProps {
  history: AudioEditHistoryResponse;
  scope: AudioEditScope;
  view: AudioTimeView;
  /** CSS px; the lane spans the same width as the waveform it accompanies. */
  width: number;
  onSelectSpan: (span: AudioEditRegion) => void;
  /** The span under the pointer or with keyboard focus; null when it leaves. */
  onHoverSpan?: (span: AudioEditSpan | null) => void;
  className?: string;
}

/** Where repaint/outpaint edits wrote on this item's timeline: one row per edit, newest on top. */
export default function EditHistoryLane({ history, scope, view, width, onSelectSpan, onHoverSpan, className }: EditHistoryLaneProps) {
  const rows = useMemo(() => audioEditRows(history.edits, scope), [history, scope]);
  const notes = useMemo(() => audioEditNotes(history.edits, scope), [history, scope]);
  const legend = useMemo(() => audioEditLegend(history, scope), [history, scope]);
  const height = audioEditLaneHeight(rows.length);
  const reported = useRef<AudioEditSpan | null>(null);
  const report = (span: AudioEditSpan | null) => {
    reported.current = span;
    onHoverSpan?.(span);
  };
  const shown = new Set<AudioEditSpan>();

  // A span scrolled out of view, or replaced by a reloaded history, unmounts without a mouseleave.
  useEffect(() => {
    if (reported.current && !shown.has(reported.current)) report(null);
  });

  return (
    <div
      role="group"
      aria-label="Edit history"
      title={legend}
      className={cn("relative overflow-hidden rounded border border-gray-700 bg-gray-900", className)}
      style={{ height }}
    >
      {rows.map((row, index) => {
        const alpha = rowAlpha(row);
        return (
          <div key={row.key} className="absolute inset-x-0 bg-white/[0.04]" style={{ top: audioEditRowTop(index), height: AUDIO_EDIT_ROW_PX }} title={formatAudioEditRow(row)}>
            {view.span > 0 && width > 0 && row.spans.map((span, spanIndex) => {
              const x0 = Math.max(0, timeToX(span.start, view, width));
              const x1 = Math.min(width, timeToX(span.end, view, width));
              if (x1 <= 0 || x0 >= width) return null;
              shown.add(span);
              const label = formatAudioEditSpanTooltip(span);
              return (
                <button
                  key={`${span.entry.image_id}:${spanIndex}`}
                  type="button"
                  title={label}
                  aria-label={label}
                  onClick={() => onSelectSpan(span)}
                  onMouseEnter={() => report(span)}
                  onMouseLeave={() => report(null)}
                  onFocus={() => report(span)}
                  onBlur={() => report(null)}
                  className="absolute inset-y-0 cursor-pointer rounded-[1px] hover:ring-1 hover:ring-white/70 focus:outline-none focus-visible:ring-1 focus-visible:ring-white"
                  style={{ left: Math.min(x0, width - MIN_SPAN_PX), width: Math.max(MIN_SPAN_PX, x1 - x0), background: spanBackground(span, alpha) }}
                />
              );
            })}
          </div>
        );
      })}
      {rows.length === 0 && (
        <div className="absolute inset-0 flex items-center truncate px-2 text-[10px] leading-none text-gray-500">
          {notes.length > 0 ? `${notes[0]}${notes.length > 1 ? ` (+${notes.length - 1})` : ""}` : "No recorded spans"}
        </div>
      )}
    </div>
  );
}
