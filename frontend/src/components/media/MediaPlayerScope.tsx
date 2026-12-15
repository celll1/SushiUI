"use client";

import { type KeyboardEvent, type ReactNode, createContext, useCallback, useContext, useEffect, useMemo, useRef } from "react";
import {
  MEDIA_PLAYER_ATTRIBUTE,
  type PlayerKeyAction,
  isKeyTargetOwnedByControl,
  mediaKeyDisposition,
  playerKeyAction,
  stepFramesTime,
  stepSecondsTime,
} from "@/utils/mediaTransport";
import type { MediaTransport } from "./useMediaTransport";

/** Returns true when it acted on the key. */
export type MediaKeyHandler = (event: KeyboardEvent<HTMLElement>) => boolean;

interface MediaKeyScope {
  register(handler: MediaKeyHandler): () => void;
}

const MediaKeyScopeContext = createContext<MediaKeyScope | null>(null);

/**
 * Applies the player's key policy: acted-on keys are prevented and stopped;
 * unhandled navigation keys are only stopped, so host pages (gallery item
 * navigation) never see them while native controls keep their default.
 */
export function dispatchMediaPlayerKey(event: KeyboardEvent<HTMLElement>, handlers: Iterable<MediaKeyHandler>): void {
  let handled = false;
  if (!event.defaultPrevented) {
    for (const handler of handlers) {
      if (handler(event)) {
        handled = true;
        break;
      }
    }
  }
  const disposition = mediaKeyDisposition(handled, event.key);
  if (disposition === "handled") event.preventDefault();
  if (disposition !== "pass") event.stopPropagation();
}

/** Registers `handler` with the enclosing MediaPlayerScope; returns whether there is one. */
export function useMediaKeyHandler(handler: MediaKeyHandler): boolean {
  const scope = useContext(MediaKeyScopeContext);
  const latest = useRef(handler);
  latest.current = handler;
  useEffect(() => scope?.register((event) => latest.current(event)), [scope]);
  return scope != null;
}

/** Transport-only bindings, used by a scope after its registered handlers (e.g. focus on a TransportBar). */
export function runTransportKeyAction(action: PlayerKeyAction, transport: MediaTransport): boolean {
  const duration = transport.duration;
  if (!(duration > 0)) return false;
  switch (action.type) {
    case "togglePlay":
      transport.toggle();
      return true;
    case "seekStart":
      transport.seek(0);
      return true;
    case "seekEnd":
      transport.seek(duration);
      return true;
    case "step":
      transport.seek(action.unit === "frames" && transport.fps
        ? stepFramesTime(transport.getTime(), action.amount, transport.fps, duration)
        : stepSecondsTime(transport.getTime(), action.amount, duration));
      return true;
    case "toggleLoop":
      transport.setLoop(!transport.loop);
      return true;
    default:
      return false;
  }
}

export interface MediaPlayerScopeProps {
  children: ReactNode;
  /** Fallback bindings when no registered handler (e.g. a WaveformTimeline inside) acts on the key. */
  transport?: MediaTransport | null;
  mediaKind?: "audio" | "video";
  className?: string;
}

/** One key scope for a whole player (timeline, TransportBar, lanes), marked with data-media-player. */
export default function MediaPlayerScope({ children, transport = null, mediaKind = "audio", className }: MediaPlayerScopeProps) {
  const handlers = useRef(new Set<MediaKeyHandler>());
  const scope = useMemo<MediaKeyScope>(() => ({
    register(handler) {
      handlers.current.add(handler);
      return () => {
        handlers.current.delete(handler);
      };
    },
  }), []);
  const transportRef = useRef(transport);
  transportRef.current = transport;

  const onKeyDown = useCallback((event: KeyboardEvent<HTMLDivElement>) => {
    const fallback: MediaKeyHandler = (e) => {
      const t = transportRef.current;
      if (!t || isKeyTargetOwnedByControl(e.target as HTMLElement, e.key)) return false;
      const action = playerKeyAction(e, mediaKind, t.fps);
      return !!action && runTransportKeyAction(action, t);
    };
    dispatchMediaPlayerKey(event, [...handlers.current, fallback]);
  }, [mediaKind]);

  return (
    <MediaKeyScopeContext.Provider value={scope}>
      <div {...{ [MEDIA_PLAYER_ATTRIBUTE]: "" }} className={className} onKeyDown={onKeyDown}>
        {children}
      </div>
    </MediaKeyScopeContext.Provider>
  );
}
