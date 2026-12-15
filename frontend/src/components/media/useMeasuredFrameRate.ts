"use client";

import { type RefObject, useEffect, useState } from "react";
import { estimateFrameRate, frameRateSampleAllowed } from "@/utils/mediaTransport";

type FrameCallbackVideo = HTMLVideoElement & {
  requestVideoFrameCallback?: (callback: (now: number, metadata: { mediaTime: number; presentedFrames: number }) => void) => number;
  cancelVideoFrameCallback?: (handle: number) => void;
};

const SAMPLE_GAPS = 48;
// Shortest span for the decoded-frame count used to undo display-rate halving.
const DECODED_WINDOW_SECONDS = 1;

export interface MeasuredFrameRate {
  fps: number | null;
  /** False when the browser has no requestVideoFrameCallback. */
  supported: boolean;
}

/**
 * Frame rate measured from presented frames while the video plays at 1x, for
 * items whose metadata has none. Pauses, seeks and other rates break the run
 * of consecutive frames, so their spacing is never sampled.
 */
export function useMeasuredFrameRate(ref: RefObject<HTMLVideoElement | null>, enabled: boolean, attachKey: string): MeasuredFrameRate {
  const [fps, setFps] = useState<number | null>(null);
  const [supported, setSupported] = useState(true);

  useEffect(() => {
    setFps(null);
    const el = ref.current as FrameCallbackVideo | null;
    if (!enabled || !el) return;
    if (typeof el.requestVideoFrameCallback !== "function") {
      setSupported(false);
      return;
    }
    setSupported(true);
    const gaps: number[] = [];
    let last: { mediaTime: number; presentedFrames: number } | null = null;
    let decodedStart: { mediaTime: number; total: number } | null = null;
    let handle = 0;
    let done = false;
    const breakRun = () => {
      last = null;
      decodedStart = null;
    };
    const decodedFrames = () => el.getVideoPlaybackQuality?.().totalVideoFrames ?? null;
    const onFrame = (_now: number, meta: { mediaTime: number; presentedFrames: number }) => {
      if (done) return;
      if (!frameRateSampleAllowed({ paused: el.paused, seeking: el.seeking, ended: el.ended, playbackRate: el.playbackRate })) {
        breakRun();
      } else {
        if (last && meta.presentedFrames === last.presentedFrames + 1 && meta.mediaTime > last.mediaTime) {
          gaps.push(meta.mediaTime - last.mediaTime);
        }
        last = { mediaTime: meta.mediaTime, presentedFrames: meta.presentedFrames };
        const total = decodedFrames();
        if (total != null && !decodedStart) decodedStart = { mediaTime: meta.mediaTime, total };
      }
      const total = decodedFrames();
      const span = decodedStart ? meta.mediaTime - decodedStart.mediaTime : 0;
      // With a decoded-frame count available, wait until it spans the window.
      if (gaps.length >= SAMPLE_GAPS && (total == null || span >= DECODED_WINDOW_SECONDS)) {
        const decodedFps = decodedStart && total != null ? (total - decodedStart.total) / span : null;
        const estimate = estimateFrameRate(gaps, decodedFps);
        if (estimate != null) {
          done = true;
          setFps(estimate);
          return;
        }
        gaps.splice(0, gaps.length - SAMPLE_GAPS);
      }
      handle = el.requestVideoFrameCallback!(onFrame);
    };
    el.addEventListener("seeking", breakRun);
    el.addEventListener("ratechange", breakRun);
    handle = el.requestVideoFrameCallback(onFrame);
    return () => {
      done = true;
      el.removeEventListener("seeking", breakRun);
      el.removeEventListener("ratechange", breakRun);
      el.cancelVideoFrameCallback?.(handle);
    };
  }, [ref, enabled, attachKey]);

  return { fps, supported };
}
