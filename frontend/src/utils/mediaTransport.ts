// Pure transport arithmetic for components/media/useMediaTransport.ts and the player key bindings.

export interface TransportRange {
  start: number;
  end: number;
}

export const PLAYBACK_RATE_MIN = 0.25;
export const PLAYBACK_RATE_MAX = 2;
export const PLAYBACK_RATE_CHOICES = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 2] as const;

// Absorbs float error in t·fps so an exact frame start is not read as the previous frame.
const FRAME_EPSILON = 1e-6;

const clamp = (v: number, lo: number, hi: number): number => Math.min(Math.max(v, lo), hi);

export function clampRate(rate: number): number {
  return Number.isFinite(rate) ? clamp(rate, PLAYBACK_RATE_MIN, PLAYBACK_RATE_MAX) : 1;
}

export function clampVolume(volume: number): number {
  return Number.isFinite(volume) ? clamp(volume, 0, 1) : 1;
}

/** Clamps into [0, duration]; an unknown duration (0, NaN, Infinity) only clamps at 0. */
export function clampSeek(seconds: number, duration: number): number {
  if (!Number.isFinite(seconds)) return 0;
  return Number.isFinite(duration) && duration > 0 ? clamp(seconds, 0, duration) : Math.max(0, seconds);
}

export function stepSecondsTime(current: number, delta: number, duration: number): number {
  return clampSeek(current + delta, duration);
}

/** Index of the frame shown at `seconds`. */
export function frameAt(seconds: number, fps: number): number {
  if (!(fps > 0) || !Number.isFinite(seconds)) return 0;
  return Math.max(0, Math.floor(seconds * fps + FRAME_EPSILON));
}

/** Index of the last frame that starts before `duration`; Infinity when the duration is unknown. */
export function lastFrameIndex(duration: number, fps: number): number {
  if (!(fps > 0) || !Number.isFinite(duration) || !(duration > 0)) return Infinity;
  return Math.max(0, Math.ceil(duration * fps - FRAME_EPSILON) - 1);
}

/** Seek target for a frame: its midpoint, so decoder timestamp rounding cannot land on a neighbour. */
export function frameSeekTime(frame: number, fps: number): number {
  return (frame + 0.5) / fps;
}

export function stepFramesTime(current: number, frames: number, fps: number, duration: number): number {
  if (!(fps > 0)) return clampSeek(current, duration);
  const target = clamp(frameAt(current, fps) + Math.trunc(frames), 0, lastFrameIndex(duration, fps));
  return clampSeek(frameSeekTime(target, fps), duration);
}

export function normalizeLoopRange(range: TransportRange | null | undefined, duration: number): TransportRange | null {
  if (!range || !Number.isFinite(range.start) || !Number.isFinite(range.end)) return null;
  const known = Number.isFinite(duration) && duration > 0;
  const start = Math.max(0, range.start);
  const end = known ? Math.min(range.end, duration) : range.end;
  return end > start ? { start, end } : null;
}

export interface TransportTickState {
  loop: boolean;
  loopRange: TransportRange | null;
  /** One-shot stop position of a non-looping range playback. */
  stopAt: number | null;
  duration: number;
}

export type TransportTickAction =
  | { type: "none" }
  | { type: "wrap"; to: number }
  | { type: "stop"; at: number };

/**
 * Decides, once per animation frame, whether playback that moved from `prev`
 * to `now` crossed the loop end (wrap) or a one-shot stop. Only a forward
 * crossing counts, so a seek past the range plays on.
 */
export function transportTick(prev: number, now: number, state: TransportTickState): TransportTickAction {
  const region = state.loop ? normalizeLoopRange(state.loopRange, state.duration) : null;
  if (region) {
    return prev < region.end && now >= region.end ? { type: "wrap", to: region.start } : { type: "none" };
  }
  const stopAt = state.stopAt;
  if (stopAt != null && prev < stopAt && now >= stopAt) return { type: "stop", at: stopAt };
  return { type: "none" };
}

/**
 * Timer guard for the next loop end / one-shot stop, so they still happen when
 * rAF is suspended (hidden tab). Null when nothing lies ahead of `now`.
 */
export function transportGuardDelay(now: number, state: TransportTickState, rate: number): { target: number; ms: number } | null {
  const region = state.loop ? normalizeLoopRange(state.loopRange, state.duration) : null;
  const target = region ? region.end : state.stopAt;
  if (target == null || !(target > now)) return null;
  return { target, ms: ((target - now) / (rate > 0 ? rate : 1)) * 1000 };
}

/** Keys the player root keeps from host pages (gallery item navigation) even when it does not act on them. */
export const CONTAINED_PLAYER_KEYS: ReadonlySet<string> = new Set(["ArrowLeft", "ArrowRight", "Home", "End", " ", "Spacebar"]);

export const MEDIA_PLAYER_ATTRIBUTE = "data-media-player";

/** "handled": preventDefault + stopPropagation; "contain": stopPropagation only; "pass": leave the event alone. */
export function mediaKeyDisposition(handled: boolean, key: string): "handled" | "contain" | "pass" {
  if (handled) return "handled";
  return CONTAINED_PLAYER_KEYS.has(key) ? "contain" : "pass";
}

export type PlayerKeyAction =
  | { type: "togglePlay" }
  | { type: "seekStart" }
  | { type: "seekEnd" }
  | { type: "step"; unit: "seconds" | "frames"; amount: number }
  | { type: "markIn" }
  | { type: "markOut" }
  | { type: "toggleLoop" }
  | { type: "zoom"; factor: number }
  | { type: "clearSelection" };

export interface PlayerKeyInput {
  key: string;
  shiftKey: boolean;
  ctrlKey: boolean;
  metaKey: boolean;
  altKey: boolean;
}

/** §3 bindings; Ctrl/Cmd/Alt combinations stay with the browser. Arrows step frames only when `fps` is known. */
export function playerKeyAction(input: PlayerKeyInput, mediaKind: "audio" | "video", fps?: number | null): PlayerKeyAction | null {
  if (input.ctrlKey || input.metaKey || input.altKey) return null;
  switch (input.key) {
    case " ":
    case "Spacebar":
      return { type: "togglePlay" };
    case "Home":
      return { type: "seekStart" };
    case "End":
      return { type: "seekEnd" };
    case "ArrowLeft":
    case "ArrowRight": {
      const direction = input.key === "ArrowLeft" ? -1 : 1;
      const amount = direction * (input.shiftKey ? 10 : 1);
      return mediaKind === "video" && fps != null && fps > 0
        ? { type: "step", unit: "frames", amount }
        : { type: "step", unit: "seconds", amount };
    }
    case "i":
    case "I":
      return { type: "markIn" };
    case "o":
    case "O":
      return { type: "markOut" };
    case "l":
    case "L":
      return { type: "toggleLoop" };
    case "+":
    case "=":
      return { type: "zoom", factor: 0.5 };
    case "-":
    case "_":
      return { type: "zoom", factor: 2 };
    case "Escape":
      return { type: "clearSelection" };
    default:
      return null;
  }
}

/** Targets whose own keyboard handling wins over the player bindings. */
export function isKeyTargetOwnedByControl(target: { tagName?: string; isContentEditable?: boolean; controls?: boolean } | null, key: string): boolean {
  if (!target) return false;
  const tag = (target.tagName ?? "").toUpperCase();
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || target.isContentEditable) return true;
  if ((tag === "AUDIO" || tag === "VIDEO") && target.controls) return true;
  return tag === "BUTTON" && (key === " " || key === "Spacebar" || key === "Enter");
}

/** Host navigation (gallery arrows, swipe) skips events a player handled or that started inside one. */
export function hostNavigationYields(event: { defaultPrevented: boolean; target: unknown }): boolean {
  if (event.defaultPrevented) return true;
  const target = event.target as { closest?: (selector: string) => unknown } | null;
  return !!target && typeof target.closest === "function" && target.closest(`[${MEDIA_PLAYER_ATTRIBUTE}]`) != null;
}
