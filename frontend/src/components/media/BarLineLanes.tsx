"use client";

import { memo, useMemo, type ReactNode } from "react";
import type { AudioTimeView } from "@/utils/audioWaveform";
import { visibleBarLines } from "@/utils/audioHarmonyDisplay";

export interface BarLineLanesProps {
  /** Estimated bar lines in seconds; nothing is drawn without them. */
  downbeats?: ReadonlyArray<number> | null;
  view: AudioTimeView;
  width: number;
  /** Space between the lanes, as the timeline body would leave it. */
  gap?: number;
  children: ReactNode;
}

/** Stacks the timeline's extra lanes and draws the bar lines through all of them; takes no pointer input. */
function BarLineLanes({ downbeats, view, width, gap = 0, children }: BarLineLanesProps) {
  const { lines } = useMemo(() => visibleBarLines(downbeats, view, width), [downbeats, view, width]);
  return (
    <div className="relative flex shrink-0 flex-col" style={{ gap }}>
      {children}
      {lines.map(({ x, number }) => (
        <div
          key={number}
          aria-hidden="true"
          className="pointer-events-none absolute inset-y-0 z-10 w-px bg-violet-300/30"
          style={{ left: x }}
        />
      ))}
    </div>
  );
}

export default memo(BarLineLanes);
