"use client";

import { type ReactNode, useMemo } from "react";
import { formatTimeMs } from "@/utils/audioWaveform";
import { archDisplayName } from "@/utils/archConstraints";
import type { AudioSendPanel, AudioSendSelection, AudioSendTarget } from "@/utils/mediaSendTargets";
import MediaSendMenu from "./MediaSendMenu";

const GROUPS: Array<{ panel: AudioSendPanel; title: string }> = [
  { panel: "img2img", title: "Img2Img (aud2aud)" },
  { panel: "outpaint", title: "Outpaint" },
  { panel: "txt2img", title: "Txt2Img" },
  { panel: "studio", title: "Studio" },
];

export interface AudioSendMenuProps {
  targets: AudioSendTarget[];
  selection: AudioSendSelection;
  onSend: (target: AudioSendTarget) => void | Promise<void>;
  /** "popover": a Send button opening the list; "inline": the list itself. */
  presentation?: "inline" | "popover";
  /** Popover side; "above" for a menu anchored at the bottom of the screen. */
  placement?: "below" | "above";
  /** Host-specific line under the list, e.g. how the host's own send options apply. */
  note?: ReactNode;
  disabled?: boolean;
  /** Original file download; omitted = no download entry. */
  downloadHref?: string;
  downloadName?: string;
  className?: string;
}

/** The selection is shown once above the list (`selectionSummary`), so rows carry no time text. */
function scopeText(target: AudioSendTarget, selection: AudioSendSelection): { text: string; missing: string | null } {
  if (target.scope === "range") {
    const r = selection.range;
    return { text: "", missing: r && r.end > r.start ? null : "Select a range on the waveform first" };
  }
  if (target.scope === "point") {
    return { text: "", missing: selection.point != null ? null : "Switch the selection to Point and set it on the waveform" };
  }
  return { text: "", missing: null };
}

function selectionSummary(selection: AudioSendSelection): string {
  const r = selection.range;
  if (r && r.end > r.start) return `Range ${formatTimeMs(r.start)}–${formatTimeMs(r.end)}`;
  if (selection.point != null) return `Point ${formatTimeMs(selection.point)}`;
  return "No range or point selected";
}

type AudioMenuTarget = AudioSendTarget & { panel: string; sublabel: string | null; sublabelMismatch: boolean };

/** Gallery audio "Send to": every target the item offers, routed through utils/mediaSendTargets. */
export default function AudioSendMenu({ targets, selection, onSend, ...rest }: AudioSendMenuProps) {
  const menuTargets = useMemo<AudioMenuTarget[]>(() => targets.map((t) => ({
    ...t,
    sublabel: t.requiredArch ? archDisplayName(t.requiredArch) : null,
    sublabelMismatch: !t.loadedMatches,
  })), [targets]);
  return (
    <MediaSendMenu<AudioMenuTarget>
      {...rest}
      targets={menuTargets}
      groups={GROUPS}
      describe={(target) => scopeText(target, selection)}
      summary={selectionSummary(selection)}
      onSend={onSend}
      footer="The full original file is sent; a range or point travels as parameters."
      buttonTitle="Send this song or the current selection"
    />
  );
}
