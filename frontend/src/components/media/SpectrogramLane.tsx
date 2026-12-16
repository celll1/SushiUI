"use client";

import { Fragment, useEffect, useRef, useState } from "react";
import { cn } from "@/lib/utils";
import { type MediaAnalysisLimits, type MediaAnalysisRequestDefaults, getAudioSpectrogram, mediaRequestErrorMessage } from "@/utils/api";
import type { AudioTimeView } from "@/utils/audioWaveform";
import { type SpectrogramRequestPlan, frequencyAxisTicks, planSpectrogramRequest } from "@/utils/audioAnalysisDisplay";

export interface SpectrogramLaneProps {
  imageId: number;
  view: AudioTimeView;
  /** Clip duration; the view [0, duration] requests the persisted default rendering. */
  duration: number;
  /** sample_rate / 2; the axis top when `defaults.spectrogram_max_freq` is null. */
  nyquist: number;
  /** CSS px; the lane spans the same width as the waveform it accompanies. */
  width: number;
  height?: number;
  /** `defaults` and `limits` from GET /schema/media-analysis-defaults. */
  defaults: MediaAnalysisRequestDefaults;
  limits: Pick<MediaAnalysisLimits, "max_spectrogram_width" | "max_spectrogram_height">;
  debounceMs?: number;
  className?: string;
}

interface LoadedImage {
  url: string;
  start: number;
  end: number;
  axis: SpectrogramRequestPlan["axis"];
}

/** GET /images/{id}/audio/spectrogram.png for the current view, with the frequency axis of the query sent. */
export default function SpectrogramLane({
  imageId,
  view,
  duration,
  nyquist,
  width,
  height = 96,
  defaults,
  limits,
  debounceMs = 200,
  className,
}: SpectrogramLaneProps) {
  // `image` is the last decoded image; `candidate` loads hidden and replaces it only once it decodes.
  const [image, setImageState] = useState<LoadedImage | null>(null);
  const [candidate, setCandidateState] = useState<LoadedImage | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const imageRef = useRef<LoadedImage | null>(null);
  const candidateRef = useRef<LoadedImage | null>(null);

  const dpr = typeof window !== "undefined" ? window.devicePixelRatio || 1 : 1;
  const plan = planSpectrogramRequest(view, duration, { width, height, dpr }, defaults, limits, nyquist);
  const planKey = plan ? JSON.stringify(plan) : null;

  const setImage = (next: LoadedImage | null) => {
    if (imageRef.current && imageRef.current !== next) URL.revokeObjectURL(imageRef.current.url);
    imageRef.current = next;
    setImageState(next);
  };
  const setCandidate = (next: LoadedImage | null, revoke: boolean) => {
    if (revoke && candidateRef.current && candidateRef.current !== next) URL.revokeObjectURL(candidateRef.current.url);
    candidateRef.current = next;
    setCandidateState(next);
  };
  const onCandidateLoad = () => {
    const loaded = candidateRef.current;
    if (!loaded) return;
    setCandidate(null, false);
    setImage(loaded);
  };
  const onCandidateError = () => {
    setCandidate(null, true);
    setError("the image could not be decoded");
  };

  useEffect(() => {
    if (!planKey) return;
    const { query, start, end, axis } = JSON.parse(planKey) as SpectrogramRequestPlan;
    const controller = new AbortController();
    const timer = setTimeout(() => {
      setLoading(true);
      getAudioSpectrogram(imageId, query, controller.signal).then(
        (blob) => {
          if (controller.signal.aborted) return;
          setCandidate({ url: URL.createObjectURL(blob), start, end, axis }, true);
          setError(null);
          setLoading(false);
        },
        async (err) => {
          const message = await mediaRequestErrorMessage(err);
          if (controller.signal.aborted) return;
          setError(message);
          setLoading(false);
        },
      );
    }, debounceMs);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [imageId, planKey, debounceMs]);

  useEffect(() => {
    setError(null);
    return () => {
      for (const ref of [imageRef, candidateRef]) {
        if (ref.current) URL.revokeObjectURL(ref.current.url);
        ref.current = null;
      }
      setImageState(null);
      setCandidateState(null);
    };
  }, [imageId]);

  const axis = image ? frequencyAxisTicks(image.axis.minFreq, image.axis.maxFreq, image.axis.scale, height) : [];
  // Edge labels are pulled inside the lane (10px label, 1px borders); one that then meets a kept label is dropped.
  const labelTops: number[] = [];
  const axisLabels = axis.map((tick) => {
    const top = Math.max(0, Math.min(tick.y - 5, height - 12));
    const free = labelTops.every((other) => Math.abs(other - top) >= 11);
    if (free) labelTops.push(top);
    return { ...tick, top: free ? top : null };
  });
  const left = image && view.span > 0 ? ((image.start - view.start) / view.span) * width : 0;
  const imageWidth = image && view.span > 0 ? ((image.end - image.start) / view.span) * width : 0;

  return (
    <div className={cn("relative overflow-hidden rounded border border-gray-700 bg-gray-950", className)} style={{ height }}>
      {image && (
        // eslint-disable-next-line @next/next/no-img-element
        <img
          src={image.url}
          alt="Spectrogram"
          draggable={false}
          className="pointer-events-none absolute top-0 h-full max-w-none select-none"
          style={{ left, width: imageWidth }}
        />
      )}
      {candidate && (
        // eslint-disable-next-line @next/next/no-img-element
        <img
          key={candidate.url}
          src={candidate.url}
          alt=""
          aria-hidden
          onLoad={onCandidateLoad}
          onError={onCandidateError}
          className="pointer-events-none invisible absolute left-0 top-0 h-px w-px"
        />
      )}
      {axisLabels.map((tick) => (
        <Fragment key={tick.hz}>
          <span className="pointer-events-none absolute left-0 h-px w-1.5 bg-gray-300/70" style={{ top: tick.y - 0.5 }} />
          {tick.top != null && (
            <span
              className="pointer-events-none absolute left-2 rounded bg-gray-950/60 px-0.5 font-mono text-[10px] leading-none text-gray-300"
              style={{ top: tick.top }}
            >
              {tick.label}
            </span>
          )}
        </Fragment>
      ))}
      {!image && (loading || candidate || error) && (
        <div className="absolute inset-0 flex items-center justify-center px-4 text-center text-[11px] text-gray-500">
          {error && !candidate ? `Spectrogram unavailable: ${error}` : "Loading spectrogram…"}
        </div>
      )}
      {image && error && <div className="absolute bottom-1 right-2 text-[11px] text-red-300">Spectrogram request failed: {error}</div>}
    </div>
  );
}
