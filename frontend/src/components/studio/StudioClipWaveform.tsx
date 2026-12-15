"use client";

import { memo, useEffect, useMemo, useRef, useState } from "react";
import { useStartup } from "@/contexts/StartupContext";
import { getAudioPeaks } from "@/utils/api";
import { type PeakBlock, type PeaksMeta, type PeaksSource, clientPeaksSource, peaksSourcePlan, serverPeaksSource } from "../media/peaksSource";
import { clipPeakColumns, createConcurrencyLimiter, createKeyedPool, createPeaksFetchScheduler, planClipPeaks, withLoadLimit } from "./studioPeaks";
import styles from "./studio.module.css";

// Shared by every clip on the timeline.
const scheduledFetchPeaks = createPeaksFetchScheduler(getAudioPeaks, { maxConcurrent: 3, cacheSize: 256 });
const decodeLimiter = createConcurrencyLimiter(1);
const decodedClips = createKeyedPool<PeaksSource>(
  (url) => withLoadLimit(clientPeaksSource(url, { peaksOnly: true }), decodeLimiter),
  (source) => source.dispose(),
  4,
);

/** Frees the browser decodes once no clip shows them (Studio unmount, project switch). */
export function releaseStudioDecodes(): void {
  decodedClips.clear();
}

const WAVE_HEIGHT_CSS = 16;

export interface StudioClipWaveformProps {
  galleryId?: number;
  url: string;
  sourceIn: number;
  duration: number;
  /** Drawn width in CSS px. */
  widthCss: number;
}

/** Peaks of a clip's source range: the analysis API for gallery-backed clips, a shared browser decode otherwise. */
function StudioClipWaveform({ galleryId, url, sourceIn, duration, widthCss }: StudioClipWaveformProps) {
  const { mediaAnalysisDefaults } = useStartup();
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const maxBuckets = mediaAnalysisDefaults?.limits.max_buckets;
  const overviewBuckets = mediaAnalysisDefaults?.defaults.buckets;
  const plan = useMemo(() => peaksSourcePlan({
    imageId: galleryId ?? null,
    url: url || null,
    serverLimits: mediaAnalysisDefaults === undefined ? undefined
      : maxBuckets != null && overviewBuckets != null ? { maxBuckets, overviewBuckets } : null,
  })?.filter((kind) => kind !== "duration") ?? null, [galleryId, url, mediaAnalysisDefaults, maxBuckets, overviewBuckets]);
  const [failures, setFailures] = useState<{ plan: typeof plan; count: number }>({ plan, count: 0 });
  const kind = plan?.[failures.plan === plan ? failures.count : 0] ?? null;

  const [source, setSource] = useState<PeaksSource | null>(null);
  const [meta, setMeta] = useState<PeaksMeta | null>(null);
  const [block, setBlock] = useState<PeakBlock | null>(null);
  useEffect(() => {
    let next: PeaksSource | null = null;
    let release = () => {};
    if (kind === "server" && galleryId != null && maxBuckets != null && overviewBuckets != null) {
      const server = serverPeaksSource(galleryId, { maxBuckets, overviewBuckets, fetchPeaks: scheduledFetchPeaks });
      next = server;
      release = () => server.dispose();
    } else if (kind === "client") {
      const lease = decodedClips.acquire(url);
      next = lease.value;
      release = lease.release;
    }
    let active = true;
    setSource(next);
    setMeta(null);
    setBlock(null);
    next?.load().then(
      (loaded) => {
        if (active) setMeta(loaded);
      },
      () => {
        if (active) setFailures((prev) => ({ plan, count: (prev.plan === plan ? prev.count : 0) + 1 }));
      },
    );
    return () => {
      active = false;
      release();
    };
  }, [kind, plan, galleryId, url, maxBuckets, overviewBuckets]);

  const dpr = typeof window === "undefined" ? 1 : window.devicePixelRatio || 1;
  const clipPlan = source && meta
    ? planClipPeaks({ sourceIn, duration, widthCss, dpr, maxBuckets: source.maxBuckets, mediaDuration: meta.duration })
    : null;
  useEffect(() => {
    if (!source || !clipPlan) return;
    const request = { start: clipPlan.start, end: clipPlan.end, buckets: clipPlan.buckets, channels: "merged" as const };
    const exact = source.peek(request);
    if (exact) {
      setBlock(exact);
      return;
    }
    let active = true;
    source.request(request).then((next) => {
      if (active && next) setBlock(next);
    }, () => {});
    return () => {
      active = false;
    };
  }, [source, clipPlan?.start, clipPlan?.end, clipPlan?.buckets]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const width = clipPlan?.canvasWidth ?? 1;
    const height = Math.round(WAVE_HEIGHT_CSS * dpr);
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
    ctx.clearRect(0, 0, width, height);
    if (!source || !clipPlan) return;
    const overview = source.overview("merged");
    const blocks = [block, overview].filter((b): b is PeakBlock => b != null);
    const { min, max } = clipPeakColumns(blocks, clipPlan.viewStart, clipPlan.viewEnd, width);
    const style = getComputedStyle(canvas);
    ctx.fillStyle = style.getPropertyValue("--waveform").trim() || style.color;
    const mid = height / 2;
    for (let x = 0; x < width; x++) {
      if (!Number.isFinite(min[x]) || !Number.isFinite(max[x])) continue;
      const top = mid - max[x] * mid;
      ctx.fillRect(x, top, 1, Math.max(1, (max[x] - min[x]) * mid));
    }
  }, [block, source, clipPlan?.viewStart, clipPlan?.viewEnd, clipPlan?.canvasWidth, dpr]); // eslint-disable-line react-hooks/exhaustive-deps

  return <canvas ref={canvasRef} className={styles.clipWaveform} aria-hidden="true" />;
}

export default memo(StudioClipWaveform);
