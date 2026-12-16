"use client";

import { type KeyboardEvent, type ReactNode, useCallback, useEffect, useRef, useState } from "react";
import { ChevronDown, Download, Send } from "lucide-react";
import { cn } from "@/lib/utils";
import Button from "@/components/common/Button";
import { TOUCH_TARGET } from "./touchTargets";

export interface MediaSendMenuTarget {
  id: string;
  panel: string;
  label: string;
  /** Badge after the label, e.g. the architecture the target runs on. */
  sublabel?: string | null;
  /** Shows the badge as a mismatch with the loaded model. */
  sublabelMismatch?: boolean;
  note: string | null;
  disabledReason?: string | null;
}

export interface MediaSendMenuProps<T extends MediaSendMenuTarget> {
  targets: T[];
  groups: ReadonlyArray<{ panel: string; title: string }>;
  /** Right-hand text of a row (empty = none), and why the row cannot be sent (null = it can). */
  describe: (target: T) => { text: string; missing: string | null };
  /** Line above the list, e.g. the current selection. */
  summary?: ReactNode;
  onSend: (target: T) => void | Promise<void>;
  /** "popover": a Send button opening the list; "inline": the list itself. */
  presentation?: "inline" | "popover";
  /** Popover side; "above" for a menu anchored at the bottom of the screen. */
  placement?: "below" | "above";
  /** Lines under the list. */
  footer?: ReactNode;
  note?: ReactNode;
  disabled?: boolean;
  /** Original file download; omitted = no download entry. */
  downloadHref?: string;
  downloadName?: string;
  buttonTitle: string;
  className?: string;
}

/** Targets for the loaded model first; the others only behind a disclosure when the loaded model has targets. */
export function partitionSendTargets<T extends MediaSendMenuTarget>(targets: T[]): { primary: T[]; others: T[] } {
  const loadedHasTargets = targets.some((t) => t.sublabel && !t.sublabelMismatch);
  if (!loadedHasTargets) return { primary: targets, others: [] };
  return { primary: targets.filter((t) => !t.sublabelMismatch), others: targets.filter((t) => t.sublabelMismatch) };
}

function TargetList<T extends MediaSendMenuTarget>({ targets, groups, describe, summary, onSend, disabled, downloadHref, downloadName, footer, note, busy, setBusy }:
  MediaSendMenuProps<T> & { busy: boolean; setBusy: (busy: boolean) => void }) {
  const send = async (target: T) => {
    setBusy(true);
    try {
      await onSend(target);
    } finally {
      setBusy(false);
    }
  };
  const { primary, others } = partitionSendTargets(targets);
  const renderGroups = (list: T[], showNotes: boolean) => groups.map(({ panel, title }) => {
    const group = list.filter((t) => t.panel === panel);
    if (!group.length) return null;
    return (
      <div key={panel} className="space-y-0.5">
        <div className="text-[10px] font-semibold uppercase tracking-[0.08em] text-gray-500">{title}</div>
        {group.map((target) => {
          const scope = describe(target);
          const missing = target.disabledReason ?? scope.missing;
          return (
            <div key={target.id}>
              <button
                type="button"
                onClick={() => void send(target)}
                disabled={disabled || busy || missing != null}
                title={missing ?? target.note ?? undefined}
                className="flex w-full min-w-0 items-center gap-1.5 rounded border border-gray-700 bg-gray-800 px-2 py-1 text-left text-xs leading-4 text-gray-200 transition-colors hover:bg-gray-700 focus:outline-none focus:ring-1 focus:ring-violet-400 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <span className="min-w-0 flex-1 break-words">{target.label}</span>
                {target.sublabel && (
                  <span
                    className={cn(
                      "max-w-[8rem] shrink-0 truncate rounded border px-1 text-[10px] leading-4",
                      target.sublabelMismatch ? "border-amber-500/30 text-amber-300/90" : "border-gray-600 text-gray-400",
                    )}
                    title={target.sublabel}
                  >
                    {target.sublabel}
                  </span>
                )}
                {scope.text && <span className="shrink-0 font-mono text-[10px] tabular-nums text-gray-400">{scope.text}</span>}
              </button>
              {showNotes && target.note && <p className="mt-0.5 text-[10px] leading-[12px] text-amber-300/90">{target.note}</p>}
            </div>
          );
        })}
      </div>
    );
  });
  return (
    <div className="space-y-2">
      {summary && <p className="font-mono text-[10px] tabular-nums text-gray-400">{summary}</p>}
      {renderGroups(primary, true)}
      {others.length > 0 && (
        <details className="rounded-md border border-gray-800 px-2 py-1.5">
          <summary className="cursor-pointer text-[11px] text-gray-400">Other models ({others.length})</summary>
          <div className="mt-2 space-y-2">
            <p className="text-[11px] text-gray-500">These run on the model shown in the badge of each entry; load it before generating.</p>
            {renderGroups(others, false)}
          </div>
        </details>
      )}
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
      {footer && <p className="text-[11px] text-gray-500">{footer}</p>}
      {note && <p className="text-[11px] text-gray-500">{note}</p>}
    </div>
  );
}

/** A grouped "Send to" list, inline or behind a Send button. */
export default function MediaSendMenu<T extends MediaSendMenuTarget>(props: MediaSendMenuProps<T>) {
  const { presentation = "inline", placement = "below", disabled = false, className } = props;
  const [busy, setBusy] = useState(false);
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement | null>(null);
  // Horizontal offset keeping the right-anchored list on screen when the button sits near the left edge.
  const [shift, setShift] = useState(0);
  const placeMenu = useCallback((el: HTMLDivElement | null) => {
    if (!el) return;
    const margin = 8;
    const { left, right } = el.getBoundingClientRect();
    const viewport = document.documentElement.clientWidth;
    let dx = 0;
    if (right > viewport - margin) dx = viewport - margin - right;
    if (left + dx < margin) dx = margin - left;
    setShift(dx);
  }, []);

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
        onClick={() => {
          setShift(0);
          setOpen((v) => !v);
        }}
        disabled={disabled}
        aria-expanded={open}
        aria-haspopup="menu"
        title={props.buttonTitle}
        className={TOUCH_TARGET}
      >
        <span className="inline-flex items-center gap-1">
          <Send className="h-3 w-3" />
          Send
          <ChevronDown className="h-3 w-3" />
        </span>
      </Button>
      {open && (
        <div
          ref={placeMenu}
          role="menu"
          style={shift ? { transform: `translateX(${shift}px)` } : undefined}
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
