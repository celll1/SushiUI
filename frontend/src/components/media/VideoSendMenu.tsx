"use client";

import { type ReactNode, useMemo } from "react";
import { type AudioTimeRange, formatTimeMs } from "@/utils/audioWaveform";
import { type VideoSendPanel, type VideoSendTarget, selectionToFrames } from "@/utils/mediaSendTargets";
import MediaSendMenu from "./MediaSendMenu";

const GROUPS: Array<{ panel: VideoSendPanel; title: string }> = [
  { panel: "inpaint", title: "Inpaint (temporal)" },
  { panel: "outpaint", title: "Outpaint" },
  { panel: "reference", title: "Reference video (ref2va)" },
  { panel: "frame", title: "Current frame" },
  { panel: "txt2img", title: "Txt2Img" },
  { panel: "studio", title: "Studio" },
];

export interface VideoSendMenuSelection {
  range: AudioTimeRange | null;
  fps: number | null;
  numFrames: number | null;
}

export interface VideoSendMenuProps {
  targets: VideoSendTarget[];
  selection: VideoSendMenuSelection;
  onSend: (target: VideoSendTarget) => void | Promise<void>;
  /** The range the loaded model's Inpaint would regenerate for these source frames, when it can say. */
  previewInpaint?: (frames: { start: number; end: number }) => { start: number; end: number } | null;
  presentation?: "inline" | "popover";
  placement?: "below" | "above";
  note?: ReactNode;
  disabled?: boolean;
  downloadHref?: string;
  downloadName?: string;
  className?: string;
}

const frameText = (f: { start: number; end: number }) => `${f.start}–${f.end - 1}`;

function scopeText(target: VideoSendTarget, selection: VideoSendMenuSelection, previewInpaint: VideoSendMenuProps["previewInpaint"]) {
  if (target.scope === "frame") return { text: "Current frame", missing: null };
  if (target.scope !== "range") return { text: "Whole clip", missing: null };
  const r = selection.range;
  if (!r || !(r.end > r.start)) return { text: "Needs a range", missing: "Select a range on the timeline first" };
  const { fps, numFrames } = selection;
  const frames = fps && numFrames != null ? selectionToFrames(r, fps, numFrames) : null;
  if (!frames) {
    const seconds = `${formatTimeMs(r.start)}–${formatTimeMs(r.end)}`;
    return target.id === "studio_range" ? { text: seconds, missing: null }
      : { text: seconds, missing: fps ? "The selection covers no whole frame" : "The frame rate is not known, so the selection cannot be sent as frames" };
  }
  const count = `${frames.end - frames.start} f`;
  if (target.id === "inpaint_range") {
    const snapped = previewInpaint?.(frames);
    if (snapped && (snapped.start !== frames.start || snapped.end !== frames.end)) {
      return { text: `${frameText(frames)} → ${frameText(snapped)}`, missing: null };
    }
  }
  return { text: `${frameText(frames)} (${count})`, missing: null };
}

/** Gallery video "Send to", routed through utils/mediaSendTargets. */
export default function VideoSendMenu({ targets, selection, onSend, previewInpaint, ...rest }: VideoSendMenuProps) {
  const menuTargets = useMemo(() => targets.map((t) => ({ ...t, sublabel: null, sublabelMismatch: false })), [targets]);
  return (
    <MediaSendMenu
      {...rest}
      targets={menuTargets}
      groups={GROUPS}
      describe={(target) => scopeText(target, selection, previewInpaint)}
      onSend={onSend}
      footer="Frame ranges are inclusive and travel as parameters with the whole clip; Inpaint expands a range to the loaded model's latent groups."
      buttonTitle="Send this video, the selection or the current frame"
    />
  );
}
