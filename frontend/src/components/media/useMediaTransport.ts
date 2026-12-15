"use client";

import { type RefObject, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  type TransportRange,
  clampRate,
  clampSeek,
  clampVolume,
  normalizeLoopRange,
  stepFramesTime,
  stepSecondsTime,
  transportGuardDelay,
  transportTick,
} from "@/utils/mediaTransport";

export interface MediaTransportOptions {
  /** Frame rate for stepFrames; null for audio. */
  fps?: number | null;
  /** Changes whenever the element is swapped or gets a new src, so listeners re-attach. */
  attachKey?: string | number | null;
  /** Mute and loop state at mount; applied before the element can autoplay. */
  initialMuted?: boolean;
  initialLoop?: boolean;
}

export interface MediaTransport {
  currentTime: number;
  duration: number;
  playing: boolean;
  rate: number;
  volume: number;
  muted: boolean;
  loop: boolean;
  /** Region the loop wraps within; null loops the whole media. */
  loopRange: TransportRange | null;
  fps: number | null;
  /** Increments when playback stops by itself (end of media, or the end of a non-looping playRange). */
  endCount: number;
  getTime(): number;
  play(): void;
  pause(): void;
  toggle(): void;
  /** Pauses and seeks to `returnTo` (default 0). */
  stop(returnTo?: number): void;
  seek(seconds: number): void;
  stepSeconds(delta: number): void;
  stepFrames(frames: number): void;
  /** Plays from `from` (default range.start) and stops at range.end unless looping. */
  playRange(range: TransportRange, from?: number): void;
  setRate(rate: number): void;
  setVolume(volume: number): void;
  setMuted(muted: boolean): void;
  setLoop(loop: boolean): void;
  setLoopRange(range: TransportRange | null): void;
}

type PitchMedia = HTMLMediaElement & { preservesPitch?: boolean; webkitPreservesPitch?: boolean; mozPreservesPitch?: boolean };

// Floor for re-arming a guard that fired before the media clock reached its target.
const GUARD_MIN_MS = 4;

const sameRange = (a: TransportRange | null, b: TransportRange | null) =>
  a === b || (!!a && !!b && a.start === b.start && a.end === b.end);

/** One transport over an HTMLMediaElement: position on rAF while playing, loop range enforced per frame. */
export function useMediaTransport(mediaRef: RefObject<HTMLMediaElement | null>, options: MediaTransportOptions = {}): MediaTransport {
  const fps = options.fps != null && options.fps > 0 ? options.fps : null;
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [rate, setRateState] = useState(1);
  const [volume, setVolumeState] = useState(1);
  const [muted, setMutedState] = useState(options.initialMuted ?? false);
  const [loop, setLoopState] = useState(options.initialLoop ?? false);
  const [loopRange, setLoopRangeState] = useState<TransportRange | null>(null);
  const [endCount, setEndCount] = useState(0);

  const control = useRef({
    loop: options.initialLoop ?? false, loopRange: null as TransportRange | null, stopAt: null as number | null,
    rate: 1, volume: 1, muted: options.initialMuted ?? false,
  });
  const prevTimeRef = useRef(0);
  const rafRef = useRef<number | null>(null);
  const armGuardRef = useRef<() => void>(() => {});

  const applyElementSettings = useCallback((el: HTMLMediaElement) => {
    const c = control.current;
    el.defaultPlaybackRate = c.rate;
    el.playbackRate = c.rate;
    const pitch = el as PitchMedia;
    pitch.preservesPitch = true;
    pitch.webkitPreservesPitch = true;
    pitch.mozPreservesPitch = true;
    el.volume = c.volume;
    el.muted = c.muted;
    el.loop = c.loop && !normalizeLoopRange(c.loopRange, el.duration);
  }, []);

  useEffect(() => {
    const el = mediaRef.current;
    prevTimeRef.current = 0;
    control.current.stopAt = null;
    if (!el) {
      setCurrentTime(0);
      setDuration(0);
      setPlaying(false);
      return;
    }
    applyElementSettings(el);

    const cancelFrame = () => {
      if (rafRef.current != null) cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    };
    const sync = (t: number) => {
      prevTimeRef.current = t;
      setCurrentTime(t);
    };
    const tickState = () => {
      const c = control.current;
      return { loop: c.loop, loopRange: c.loopRange, stopAt: c.stopAt, duration: el.duration };
    };
    // A range stop at the media end can be followed by `ended` in the same task; count one end per play.
    let endCounted = false;
    const countEnd = () => {
      if (endCounted) return;
      endCounted = true;
      setEndCount((n) => n + 1);
    };
    let guard: ReturnType<typeof setTimeout> | null = null;
    const clearGuard = () => {
      if (guard != null) clearTimeout(guard);
      guard = null;
    };
    const armGuard = () => {
      clearGuard();
      if (el.paused || el.ended) return;
      const next = transportGuardDelay(el.currentTime, tickState(), el.playbackRate);
      if (next) guard = setTimeout(onGuard, Math.max(GUARD_MIN_MS, next.ms));
    };
    // Shared by rAF, timeupdate and the timer guard; returns whether it wrapped or stopped.
    const evaluate = (): boolean => {
      let now = el.currentTime;
      const action = transportTick(prevTimeRef.current, now, tickState());
      if (action.type === "wrap") {
        el.currentTime = action.to;
        now = action.to;
        if (el.paused) void el.play().catch(() => {});
      } else if (action.type === "stop") {
        control.current.stopAt = null;
        el.pause();
        el.currentTime = action.at;
        now = action.at;
        countEnd();
      }
      sync(now);
      if (action.type !== "none") armGuard();
      return action.type !== "none";
    };
    function onGuard() {
      guard = null;
      if (!evaluate()) armGuard();
    }
    armGuardRef.current = armGuard;
    const tick = () => {
      rafRef.current = null;
      evaluate();
      if (!el.paused && !el.ended) rafRef.current = requestAnimationFrame(tick);
    };
    const onPlay = () => {
      endCounted = false;
      setPlaying(true);
      prevTimeRef.current = el.currentTime;
      cancelFrame();
      rafRef.current = requestAnimationFrame(tick);
      armGuard();
    };
    const onPause = () => {
      setPlaying(false);
      cancelFrame();
      clearGuard();
      sync(el.currentTime);
    };
    const onEnded = () => {
      const c = control.current;
      const region = c.loop ? normalizeLoopRange(c.loopRange, el.duration) : null;
      if (region) {
        el.currentTime = region.start;
        sync(region.start);
        void el.play().catch(() => {});
        return;
      }
      c.stopAt = null;
      onPause();
      countEnd();
    };
    const onSeeked = () => {
      if (el.paused) sync(el.currentTime);
      else prevTimeRef.current = el.currentTime;
      armGuard();
    };
    // rAF is suspended in hidden tabs; timeupdate keeps evaluating there.
    const onTimeUpdate = () => {
      if (el.paused) sync(el.currentTime);
      else evaluate();
    };
    const onDuration = () => {
      setDuration(Number.isFinite(el.duration) ? el.duration : 0);
      el.loop = control.current.loop && !normalizeLoopRange(control.current.loopRange, el.duration);
    };
    const onEmptied = () => {
      cancelFrame();
      clearGuard();
      control.current.stopAt = null;
      setPlaying(false);
      setDuration(0);
      sync(0);
    };
    const onLoadStart = () => applyElementSettings(el);

    el.addEventListener("play", onPlay);
    el.addEventListener("pause", onPause);
    el.addEventListener("ended", onEnded);
    el.addEventListener("seeked", onSeeked);
    el.addEventListener("timeupdate", onTimeUpdate);
    el.addEventListener("loadedmetadata", onDuration);
    el.addEventListener("durationchange", onDuration);
    el.addEventListener("emptied", onEmptied);
    el.addEventListener("loadstart", onLoadStart);
    el.addEventListener("ratechange", armGuard);
    setDuration(Number.isFinite(el.duration) ? el.duration : 0);
    sync(el.currentTime || 0);
    setPlaying(!el.paused && !el.ended);
    if (!el.paused) {
      rafRef.current = requestAnimationFrame(tick);
      armGuard();
    }

    return () => {
      el.removeEventListener("play", onPlay);
      el.removeEventListener("pause", onPause);
      el.removeEventListener("ended", onEnded);
      el.removeEventListener("seeked", onSeeked);
      el.removeEventListener("timeupdate", onTimeUpdate);
      el.removeEventListener("loadedmetadata", onDuration);
      el.removeEventListener("durationchange", onDuration);
      el.removeEventListener("emptied", onEmptied);
      el.removeEventListener("loadstart", onLoadStart);
      el.removeEventListener("ratechange", armGuard);
      cancelFrame();
      clearGuard();
      armGuardRef.current = () => {};
      el.pause();
    };
  }, [mediaRef, options.attachKey, applyElementSettings]);

  const element = useCallback(() => mediaRef.current, [mediaRef]);

  const seekInternal = useCallback((seconds: number) => {
    const el = element();
    if (!el) return;
    const t = clampSeek(seconds, el.duration);
    el.currentTime = t;
    prevTimeRef.current = t;
    setCurrentTime(t);
  }, [element]);

  const play = useCallback(() => {
    const el = element();
    if (el) void el.play().catch(() => {});
  }, [element]);

  const pause = useCallback(() => element()?.pause(), [element]);

  const seek = useCallback((seconds: number) => {
    control.current.stopAt = null;
    seekInternal(seconds);
  }, [seekInternal]);

  const stop = useCallback((returnTo = 0) => {
    control.current.stopAt = null;
    element()?.pause();
    seekInternal(returnTo);
  }, [element, seekInternal]);

  const toggle = useCallback(() => {
    const el = element();
    if (!el) return;
    if (el.paused || el.ended) play();
    else el.pause();
  }, [element, play]);

  const stepSeconds = useCallback((delta: number) => {
    const el = element();
    if (el) seek(stepSecondsTime(el.currentTime, delta, el.duration));
  }, [element, seek]);

  const stepFrames = useCallback((frames: number) => {
    const el = element();
    if (el && fps) seek(stepFramesTime(el.currentTime, frames, fps, el.duration));
  }, [element, seek, fps]);

  const playRange = useCallback((range: TransportRange, from?: number) => {
    const el = element();
    const region = el ? normalizeLoopRange(range, el.duration) : null;
    if (!el || !region) return;
    const start = from != null && from >= region.start && from < region.end ? from : region.start;
    seekInternal(start);
    control.current.stopAt = region.end;
    play();
    armGuardRef.current();
  }, [element, seekInternal, play]);

  const setRate = useCallback((value: number) => {
    const r = clampRate(value);
    control.current.rate = r;
    setRateState(r);
    const el = element();
    if (el) {
      el.defaultPlaybackRate = r;
      el.playbackRate = r;
    }
  }, [element]);

  const setVolume = useCallback((value: number) => {
    const v = clampVolume(value);
    control.current.volume = v;
    setVolumeState(v);
    const el = element();
    if (el) el.volume = v;
  }, [element]);

  const setMuted = useCallback((value: boolean) => {
    control.current.muted = value;
    setMutedState(value);
    const el = element();
    if (el) el.muted = value;
  }, [element]);

  const syncNativeLoop = useCallback(() => {
    const el = element();
    if (el) el.loop = control.current.loop && !normalizeLoopRange(control.current.loopRange, el.duration);
    armGuardRef.current();
  }, [element]);

  const setLoop = useCallback((value: boolean) => {
    control.current.loop = value;
    setLoopState(value);
    syncNativeLoop();
  }, [syncNativeLoop]);

  const setLoopRange = useCallback((range: TransportRange | null) => {
    const next = range && Number.isFinite(range.start) && Number.isFinite(range.end) && range.end > range.start ? { start: range.start, end: range.end } : null;
    if (sameRange(control.current.loopRange, next)) return;
    control.current.loopRange = next;
    setLoopRangeState(next);
    syncNativeLoop();
  }, [syncNativeLoop]);

  const getTime = useCallback(() => element()?.currentTime ?? 0, [element]);

  return useMemo(() => ({
    currentTime, duration, playing, rate, volume, muted, loop, loopRange, fps, endCount,
    getTime, play, pause, toggle, stop, seek, stepSeconds, stepFrames, playRange,
    setRate, setVolume, setMuted, setLoop, setLoopRange,
  }), [currentTime, duration, playing, rate, volume, muted, loop, loopRange, fps, endCount,
    getTime, play, pause, toggle, stop, seek, stepSeconds, stepFrames, playRange,
    setRate, setVolume, setMuted, setLoop, setLoopRange]);
}
