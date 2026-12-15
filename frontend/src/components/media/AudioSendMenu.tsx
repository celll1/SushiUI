"use client";

import { type KeyboardEvent, type ReactNode, useEffect, useRef, useState } from "react";
import { ChevronDown, Download, Send } from "lucide-react";
import { cn } from "@/lib/utils";
import Button from "@/components/common/Button";
import { formatTimeMs } from "@/utils/audioWaveform";
import { archDisplayName } from "@/utils/archConstraints";
import type { AudioSendPanel, AudioSendSelection, AudioSendTarget } from "@/utils/mediaSendTargets";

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

function scopeText(target: AudioSendTarget, selection: AudioSendSelection): { text: string; missing: string | null } {
  if (target.scope === "range") {
    const r = selection.range;
    return r && r.end > r.start
      ? { text: `${formatTimeMs(r.start)}–${formatTimeMs(r.end)}`, missing: null }
      : { text: "Needs a range", missing: "Select a range on the waveform first" };
  }
  if (target.scope === "point") {
    return selection.point != null
      ? { text: `From ${formatTimeMs(selection.point)}`, missing: null }
      : { text: "Needs a point", missing: "Switch the selection to Point and set it on the waveform" };
  }
  return { text: "Whole song", missing: null };
}

function TargetList({ targets, selection, onSend, disabled, downloadHref, downloadName, note, busy, setBusy }: AudioSendMenuProps & {
  busy: boolean;
  setBusy: (busy: boolean) => void;
}) {
  const send = async (target: AudioSendTarget) => {
    setBusy(true);
    try {
      await onSend(target);
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="space-y-2">
      {GROUPS.map(({ panel, title }) => {
        const group = targets.filter((t) => t.panel === panel);
        if (!group.length) return null;
        return (
          <div key={panel} className="space-y-1">
            <div className="text-[11px] font-semibold uppercase tracking-[0.08em] text-gray-500">{title}</div>
            {group.map((target) => {
              const scope = scopeText(target, selection);
              const text = scope.text;
              const missing = target.disabledReason ?? scope.missing;
              return (
                <div key={target.id}>
                  <button
                    type="button"
                    onClick={() => void send(target)}
                    disabled={disabled || busy || missing != null}
                    title={missing ?? target.note ?? undefined}
                    className="flex w-full min-w-0 items-center justify-between gap-2 rounded-md border border-gray-700 bg-gray-800 px-2 py-1.5 text-left text-xs text-gray-200 transition-colors hover:bg-gray-700 focus:outline-none focus:ring-1 focus:ring-violet-400 disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    <span className="min-w-0">
                      <span className="block truncate">{target.label}</span>
                      {target.requiredArch && (
                        <span className={cn("block truncate text-[11px]", target.loadedMatches ? "text-gray-500" : "text-amber-300/90")}>
                          {archDisplayName(target.requiredArch)}
                        </span>
                      )}
                    </span>
                    <span className="shrink-0 font-mono text-[11px] tabular-nums text-gray-400">{text}</span>
                  </button>
                  {target.note && <p className="mt-0.5 text-[11px] text-amber-300/90">{target.note}</p>}
                </div>
              );
            })}
          </div>
        );
      })}
      {downloadHref && (
        <a
          href={downloadHref}
          download={downloadName}
          className="flex items-center gap-1.5 rounded-md border border-gray-700 bg-gray-800 px-2 py-1.5 text-xs text-gray-200 hover:bg-gray-700"
        >
          <Download className="h-3.5 w-3.5" />
          Download original file
        </a>
      )}
      <p className="text-[11px] text-gray-500">
        The full original file is sent; a range or point travels as parameters.
      </p>
      {note && <p className="text-[11px] text-gray-500">{note}</p>}
    </div>
  );
}

/** Gallery audio "Send to": every target the item offers, routed through utils/mediaSendTargets. */
export default function AudioSendMenu(props: AudioSendMenuProps) {
  const { presentation = "inline", placement = "below", disabled = false, className } = props;
  const [busy, setBusy] = useState(false);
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

  if (presentation === "inline") {
    return (
      <div className={className}>
        <TargetList {...props} busy={busy} setBusy={setBusy} />
      </div>
    );
  }

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key !== "Escape" || !open) return;
    event.stopPropagation();
    setOpen(false);
  };

  return (
    <div ref={rootRef} className={cn("relative", className)} onKeyDown={onKeyDown}>
      <Button
        size="xs"
        variant={open ? "primary" : "secondary"}
        onClick={() => setOpen((v) => !v)}
        disabled={disabled}
        aria-expanded={open}
        aria-haspopup="menu"
        title="Send this song or the current selection"
      >
        <span className="inline-flex items-center gap-1">
          <Send className="h-3 w-3" />
          Send
          <ChevronDown className="h-3 w-3" />
        </span>
      </Button>
      {open && (
        <div
          role="menu"
          className={cn("absolute right-0 z-40 max-h-[70vh] w-80 max-w-[calc(100vw-1.5rem)] overflow-y-auto rounded-md border border-gray-700 bg-gray-900 p-2 shadow-lg",
            placement === "above" ? "bottom-full mb-1" : "top-full mt-1")}
        >
          <TargetList
            {...props}
            busy={busy}
            setBusy={setBusy}
            onSend={async (target) => {
              await props.onSend(target);
              setOpen(false);
            }}
          />
        </div>
      )}
    </div>
  );
}
