"use client";

import { type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AudioWaveform, ChevronLeft, ChevronRight, Film, Maximize } from "lucide-react";
import { cn } from "@/lib/utils";
import Button from "@/components/common/Button";
import FramePreviewTooltip from "@/components/common/FramePreviewTooltip";
import { useStartup } from "@/contexts/StartupContext";
import { type AudioTimeRange, type AudioTimeView, formatTimeMs, isValidRange, timeToX, xToTime } from "@/utils/audioWaveform";
import { mediaRequestErrorMessage } from "@/utils/api";
import { videoFrameCount } from "@/utils/mediaSendTargets";
import { captureFrameTarget, frameAt, frameSeekTime, normalizeFrameRate } from "@/utils/mediaTransport";
import { formatFrameLabel } from "@/utils/timecode";
import { grabVideoFrame, releaseVideoFrameGrabber } from "@/utils/videoFrameGrabber";
import MediaPlayerScope from "./MediaPlayerScope";
import TransportBar, { MediaDownloadLink } from "./TransportBar";
import WaveformTimeline from "./WaveformTimeline";
import { type PeaksSource, durationOnlySource, serverPeaksSource, withTimelineDuration } from "./peaksSource";
import { type SendContextStore, createSendContextStore, useSendContext } from "./sendContextStore";
import { useMeasuredFrameRate } from "./useMeasuredFrameRate";
import { useMediaTransport } from "./useMediaTransport";

export interface CapturedVideoFrame {
  dataUrl: string;
  /** Null when the frame rate is unknown. */
  frame: number | null;
  time: number;
  width: number;
  height: number;
}

export interface VideoPlayerSendContext {
  /** Seconds on frame boundaries when the frame rate is known. */
  range: AudioTimeRange | null;
  duration: number;
  fps: number | null;
  fpsSource: "metadata" | "measured" | null;
  numFrames: number | null;
  getCurrentTime(): number;
  /** Pauses, lands on the frame on screen and returns it at the decoded resolution. */
  captureFrame(): Promise<CapturedVideoFrame | null>;
}

export type VideoSendContextStore = SendContextStore<VideoPlayerSendContext>;
export const createVideoSendContextStore = (): VideoSendContextStore => createSendContextStore<VideoPlayerSendContext>();
export const useVideoSendContext = (store: VideoSendContextStore, imageId: number | null | undefined) => useSendContext(store, imageId);

export interface VideoPlayerProps {
  /** Gallery id; the audio peaks are read through it. Null for media that is not a gallery row. */
  imageId: number | null;
  /** A file the browser can decode (the H.264 proxy of a lossless master). */
  src: string;
  poster?: string;
  /**
   * "full": filmstrip, audio lane and notes; "compact": picture, transport and timeline;
   * "tile": picture, play/pause and a seek strip, for thumbnails.
   */
  variant?: "full" | "compact" | "tile";
  autoPlay?: boolean;
  /** Mute and loop state at mount (the transport controls change them afterwards). */
  initialMuted?: boolean;
  initialLoop?: boolean;
  /** Replaces the picture's size classes. */
  videoClassName?: string;
  /** Adds a Download link for this file (e.g. the master of a proxy `src`). */
  downloadUrl?: string;
  /** The element could not load `src`. */
  onPlaybackError?: () => void;
  /** The row's fps, as stored (string or number). */
  metadataFps?: unknown;
  metadataFrames?: number | null;
  /** localStorage scope for the lane toggles, one per viewer. */
  laneStorageKey?: string;
  onSendContextChange?: (context: VideoPlayerSendContext) => void;
  renderActions?: (context: VideoPlayerSendContext) => ReactNode;
  footer?: ReactNode;
  className?: string;
}

interface LaneVisibility {
  filmstrip: boolean;
  waveform: boolean;
}

const DEFAULT_LANES: LaneVisibility = { filmstrip: true, waveform: true };

function readLanes(key: string): LaneVisibility {
  try {
    const parsed = JSON.parse(window.localStorage.getItem(key) ?? "null") as Partial<LaneVisibility> | null;
    return {
      filmstrip: typeof parsed?.filmstrip === "boolean" ? parsed.filmstrip : DEFAULT_LANES.filmstrip,
      waveform: typeof parsed?.waveform === "boolean" ? parsed.waveform : DEFAULT_LANES.waveform,
    };
  } catch {
    return DEFAULT_LANES;
  }
}

function writeLanes(key: string, lanes: LaneVisibility): void {
  try {
    window.localStorage.setItem(key, JSON.stringify(lanes));
  } catch {
    // Storage unavailable (private mode, quota): the toggle still applies to this view.
  }
}

type AudioLaneState =
  | { status: "absent" }
  | { status: "loading" }
  | { status: "ready"; source: PeaksSource }
  | { status: "none"; message: string }
  | { status: "error"; message: string }
  | { status: "unavailable" };

const FILMSTRIP_HEIGHT = 48;
const FILMSTRIP_DEBOUNCE_MS = 150;
const FILMSTRIP_POOL = "filmstrip";
const SEEK_TIMEOUT_MS = 4000;
const PRESENT_TIMEOUT_MS = 250;

type FrameCallbackVideo = HTMLVideoElement & { requestVideoFrameCallback?: (callback: () => void) => number };

function waitForEvent(el: HTMLMediaElement, name: string, timeoutMs: number): Promise<boolean> {
  return new Promise((resolve) => {
    const done = (ok: boolean) => {
      clearTimeout(timer);
      el.removeEventListener(name, onEvent);
      resolve(ok);
    };
    const onEvent = () => done(true);
    const timer = setTimeout(() => done(false), timeoutMs);
    el.addEventListener(name, onEvent);
  });
}

function waitForPresentedFrame(el: FrameCallbackVideo): Promise<void> {
  return new Promise((resolve) => {
    const timer = setTimeout(resolve, PRESENT_TIMEOUT_MS);
    const finish = () => {
      clearTimeout(timer);
      resolve();
    };
    if (typeof el.requestVideoFrameCallback === "function") el.requestVideoFrameCallback(finish);
    else requestAnimationFrame(() => requestAnimationFrame(finish));
  });
}

interface FilmstripLaneProps {
  src: string;
  view: AudioTimeView;
  width: number;
  duration: number;
  fps: number | null;
  aspect: number;
  range: AudioTimeRange | null;
  playhead: number;
  onSeek: (seconds: number) => void;
  onHover: (seconds: number | null) => void;
}

/** Frames across the visible view, grabbed off-DOM after the view settles; the grabber caches per source. */
function FilmstripLane({ src, view, width, duration, fps, aspect, range, playhead, onSeek, onHover }: FilmstripLaneProps) {
  const tileWidth = Math.max(24, FILMSTRIP_HEIGHT * (aspect > 0 ? aspect : 16 / 9));
  const count = Math.max(1, Math.floor(width / tileWidth));
  const times = useMemo(() => Array.from({ length: count }, (_, i) => {
    const t = view.start + ((i + 0.5) * view.span) / count;
    return fps ? Math.min(frameSeekTime(frameAt(t, fps), fps), duration) : t;
  }), [count, view.start, view.span, fps, duration]);
  const timesKey = times.map((t) => t.toFixed(4)).join(",");
  const [thumbs, setThumbs] = useState<Array<string | null>>([]);

  useEffect(() => {
    let cancelled = false;
    const maxWidth = Math.ceil((width / count) * (window.devicePixelRatio || 1));
    const timer = setTimeout(async () => {
      const next: Array<string | null> = times.map(() => null);
      for (let i = 0; i < times.length; i++) {
        const result = await grabVideoFrame(src, times[i], { maxWidth, pool: FILMSTRIP_POOL, fps });
        if (cancelled) return;
        next[i] = result?.dataUrl ?? null;
        setThumbs([...next]);
      }
    }, FILMSTRIP_DEBOUNCE_MS);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [src, timesKey, fps]); // eslint-disable-line react-hooks/exhaustive-deps

  const timeAt = (clientX: number, el: HTMLElement) => xToTime(clientX - el.getBoundingClientRect().left, view, width, duration);
  const rangeX0 = range ? Math.max(0, timeToX(range.start, view, width)) : 0;
  const rangeX1 = range ? Math.min(width, timeToX(range.end, view, width)) : 0;
  const playheadX = timeToX(playhead, view, width);
  const tile = width / count;

  return (
    <div
      className="relative cursor-pointer overflow-hidden rounded border border-gray-700 bg-gray-950"
      style={{ height: FILMSTRIP_HEIGHT }}
      onPointerMove={(e) => onHover(timeAt(e.clientX, e.currentTarget))}
      onPointerLeave={() => onHover(null)}
      onClick={(e) => onSeek(timeAt(e.clientX, e.currentTarget))}
      aria-label="Filmstrip"
      role="img"
    >
      {times.map((t, i) => (
        thumbs[i]
          // eslint-disable-next-line @next/next/no-img-element
          ? <img key={`${i}:${t}`} src={thumbs[i]!} alt="" className="absolute top-0 h-full object-cover" style={{ left: i * tile, width: tile }} />
          : <div key={`${i}:${t}`} className="absolute top-0 h-full border-r border-gray-800 bg-gray-900" style={{ left: i * tile, width: tile }} />
      ))}
      {range && rangeX1 > rangeX0 && (
        <div className="pointer-events-none absolute inset-y-0 border-x border-violet-400 bg-violet-500/20" style={{ left: rangeX0, width: rangeX1 - rangeX0 }} />
      )}
      {playheadX >= 0 && playheadX <= width && (
        <div className="pointer-events-none absolute inset-y-0 w-px bg-emerald-400" style={{ left: playheadX }} />
      )}
    </div>
  );
}

/** Gallery video player: frame transport, timeline with filmstrip and audio lanes, selection, loop and frame capture. */
export default function VideoPlayer({
  imageId,
  src,
  poster,
  variant = "full",
  autoPlay = false,
  initialMuted = false,
  initialLoop = false,
  videoClassName,
  downloadUrl,
  onPlaybackError,
  metadataFps,
  metadataFrames = null,
  laneStorageKey = "gallery",
  onSendContextChange,
  renderActions,
  footer,
  className,
}: VideoPlayerProps) {
  const full = variant === "full";
  const tile = variant === "tile";
  const { mediaAnalysisDefaults } = useStartup();
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const metaFps = normalizeFrameRate(metadataFps);
  const measured = useMeasuredFrameRate(videoRef, metaFps == null, src);
  const fps = metaFps ?? measured.fps;
  const fpsSource: VideoPlayerSendContext["fpsSource"] = metaFps != null ? "metadata" : measured.fps != null ? "measured" : null;
  const transport = useMediaTransport(videoRef, { fps, attachKey: src, initialMuted, initialLoop });
  const [range, setRange] = useState<AudioTimeRange | null>(null);
  const [hoverTime, setHoverTime] = useState<number | null>(null);
  const [aspect, setAspect] = useState(16 / 9);
  const [playbackError, setPlaybackError] = useState<string | null>(null);
  const storageKey = `media_player_video_lanes:${laneStorageKey}`;
  const [lanes, setLanes] = useState<LaneVisibility>(DEFAULT_LANES);
  const [audioLane, setAudioLane] = useState<AudioLaneState>({ status: "loading" });

  useEffect(() => setLanes(readLanes(storageKey)), [storageKey]);

  useEffect(() => {
    setRange(null);
    setHoverTime(null);
    setPlaybackError(null);
  }, [imageId, src]);

  // The off-DOM decoders and thumbnails of the previous item are released on item change.
  useEffect(() => () => releaseVideoFrameGrabber(src), [src]);

  const maxBuckets = mediaAnalysisDefaults?.limits.max_buckets;
  const overviewBuckets = mediaAnalysisDefaults?.defaults.buckets;
  useEffect(() => {
    if (!full) return;
    if (imageId == null) {
      setAudioLane({ status: "absent" });
      return;
    }
    if (maxBuckets == null || overviewBuckets == null) {
      setAudioLane({ status: "unavailable" });
      return;
    }
    let active = true;
    const source = serverPeaksSource(imageId, { maxBuckets, overviewBuckets });
    setAudioLane({ status: "loading" });
    source.load().then(
      () => {
        if (active) setAudioLane({ status: "ready", source });
      },
      async (error: unknown) => {
        const message = await mediaRequestErrorMessage(error);
        if (!active) return;
        const status = (error as { response?: { status?: number } })?.response?.status;
        setAudioLane(status === 400 && /no audio stream/i.test(message) ? { status: "none", message } : { status: "error", message });
      },
    );
    return () => {
      active = false;
      source.dispose();
    };
  }, [full, imageId, maxBuckets, overviewBuckets]);

  const duration = transport.duration;
  const showWaveform = full && lanes.waveform && audioLane.status === "ready";
  const timelineSource = useMemo<PeaksSource | null>(() => {
    if (!(duration > 0)) return null;
    return showWaveform && audioLane.status === "ready" ? withTimelineDuration(audioLane.source, duration) : durationOnlySource(duration);
  }, [duration, showWaveform, audioLane]);

  const numFrames = videoFrameCount(metadataFrames, fps, duration > 0 ? duration : null);
  const validRange = isValidRange(range) ? range : null;

  const { loop, setLoopRange } = transport;
  useEffect(() => {
    if (loop) setLoopRange(validRange);
  }, [loop, validRange?.start, validRange?.end, setLoopRange]); // eslint-disable-line react-hooks/exhaustive-deps

  const toggleLoop = useCallback(() => {
    if (!transport.loop) transport.setLoopRange(validRange);
    transport.setLoop(!transport.loop);
  }, [transport, validRange]);

  const fpsRef = useRef(fps);
  fpsRef.current = fps;
  const seek = transport.seek;
  const captureFrame = useCallback(async (): Promise<CapturedVideoFrame | null> => {
    const el = videoRef.current;
    if (!el || !el.videoWidth || !el.videoHeight) return null;
    el.pause();
    const target = captureFrameTarget(el.currentTime, fpsRef.current, el.duration);
    if (Math.abs(el.currentTime - target.time) > 1e-4) {
      const seeked = waitForEvent(el, "seeked", SEEK_TIMEOUT_MS);
      seek(target.time);
      if (!(await seeked)) return null;
      await waitForPresentedFrame(el);
    }
    const canvas = document.createElement("canvas");
    canvas.width = el.videoWidth;
    canvas.height = el.videoHeight;
    const ctx = canvas.getContext("2d");
    if (!ctx) return null;
    ctx.drawImage(el, 0, 0, canvas.width, canvas.height);
    try {
      return { dataUrl: canvas.toDataURL("image/png"), frame: target.frame, time: target.time, width: canvas.width, height: canvas.height };
    } catch (error) {
      console.error("[VideoPlayer] Frame capture failed:", error);
      return null;
    }
  }, [seek]);

  const getTime = transport.getTime;
  const sendContext = useMemo<VideoPlayerSendContext>(() => ({
    range: validRange, duration, fps, fpsSource, numFrames, getCurrentTime: getTime, captureFrame,
  }), [validRange?.start, validRange?.end, duration, fps, fpsSource, numFrames, getTime, captureFrame]); // eslint-disable-line react-hooks/exhaustive-deps
  const onSendContextChangeRef = useRef(onSendContextChange);
  onSendContextChangeRef.current = onSendContextChange;
  useEffect(() => onSendContextChangeRef.current?.(sendContext), [sendContext]);

  const toggleLane = (lane: keyof LaneVisibility) => {
    setLanes((prev) => {
      const next = { ...prev, [lane]: !prev[lane] };
      writeLanes(storageKey, next);
      return next;
    });
  };

  const toggleFullscreen = () => {
    const el = videoRef.current;
    if (!el) return;
    if (document.fullscreenElement) void document.exitFullscreen().catch(() => {});
    else void el.requestFullscreen?.().catch((error: unknown) => console.error("[VideoPlayer] Fullscreen failed:", error));
  };

  const hoverFrame = hoverTime != null && fps ? frameAt(hoverTime, fps) : null;
  const hoverPreviewTime = hoverFrame != null && fps ? Math.min(frameSeekTime(hoverFrame, fps), duration) : hoverTime;
  const hoverLabel = hoverTime == null ? "" : hoverFrame != null && fps ? formatFrameLabel(hoverFrame, fps) : formatTimeMs(hoverTime);

  const fpsNote = fpsSource === "metadata" ? null
    : fpsSource === "measured" ? `The item metadata has no frame rate; ${Number(fps!.toFixed(3))} fps was measured from playback.`
      : measured.supported
        ? "The item metadata has no frame rate. Play the video to measure it; until then the arrow keys step 1 s and frame ranges cannot be sent."
        : "The item metadata has no frame rate and this browser cannot measure it; the arrow keys step 1 s and frame ranges cannot be sent.";
  const audioNote = !full ? null
    : audioLane.status === "none" ? "This video has no audio stream."
      : audioLane.status === "error" ? `Audio waveform unavailable: ${audioLane.message}`
        : audioLane.status === "unavailable" ? "The media analysis defaults (GET /schema/media-analysis-defaults) could not be loaded, so the audio waveform is not shown."
          : null;

  const laneButton = (lane: keyof LaneVisibility, label: string, icon: ReactNode, hidden = false) => hidden ? null : (
    <Button
      size="xs"
      variant={lanes[lane] ? "primary" : "secondary"}
      onClick={() => toggleLane(lane)}
      aria-pressed={lanes[lane]}
      title={`${lanes[lane] ? "Hide" : "Show"} the ${label.toLowerCase()}`}
    >
      <span className="inline-flex items-center gap-1">{icon}{label}</span>
    </Button>
  );

  return (
    <MediaPlayerScope transport={transport} mediaKind="video" className={cn("w-full min-w-0", tile ? "space-y-1" : full ? "space-y-3" : "space-y-2", className)}>
      {(full || renderActions || (downloadUrl && !tile)) && (
        <div className="flex flex-wrap items-center gap-1.5">
          {full && laneButton("filmstrip", "Filmstrip", <Film className="h-3 w-3" />)}
          {full && laneButton("waveform", "Audio", <AudioWaveform className="h-3 w-3" />, audioLane.status !== "ready")}
          {downloadUrl && <MediaDownloadLink href={downloadUrl} />}
          {renderActions && <div className="ml-auto">{renderActions(sendContext)}</div>}
        </div>
      )}

      <div className={cn("relative flex justify-center overflow-hidden bg-black", tile ? "rounded" : "rounded-lg")}>
        <video
          ref={videoRef}
          src={src}
          poster={poster}
          preload="metadata"
          playsInline
          autoPlay={autoPlay}
          muted={initialMuted}
          controls={playbackError != null}
          tabIndex={0}
          onClick={playbackError ? undefined : (e) => {
            // A tile's double-click opens the viewer; its second click must not toggle back.
            if (tile && e.detail > 1) return;
            transport.toggle();
          }}
          onLoadedMetadata={(e) => {
            const { videoWidth, videoHeight } = e.currentTarget;
            if (videoWidth > 0 && videoHeight > 0) setAspect(videoWidth / videoHeight);
            setPlaybackError(null);
          }}
          onError={(e) => {
            const error = e.currentTarget.error;
            setPlaybackError(error ? `code ${error.code}${error.message ? `: ${error.message}` : ""}` : "unknown error");
            onPlaybackError?.();
          }}
          className={cn(videoClassName ?? "max-h-[60vh] w-auto max-w-full", "focus:outline-none focus-visible:ring-1 focus-visible:ring-violet-500", !playbackError && "cursor-pointer")}
        />
      </div>
      {playbackError && !tile && <p className="text-xs text-red-300">The browser could not play this file ({playbackError}).</p>}

      {tile ? (
        <div className="flex items-center gap-1">
          <TransportBar transport={transport} mediaKind="video" minimal className="min-w-0 flex-1" />
          {downloadUrl && <MediaDownloadLink href={downloadUrl} iconOnly />}
        </div>
      ) :<div className="flex flex-wrap items-center gap-1.5">
        <Button size="xs" variant="secondary" onClick={() => transport.stepFrames(-1)} disabled={!fps || !(duration > 0)} title="Previous frame (←)">
          <ChevronLeft className="h-3 w-3" />
        </Button>
        <Button size="xs" variant="secondary" onClick={() => transport.stepFrames(1)} disabled={!fps || !(duration > 0)} title="Next frame (→)">
          <ChevronRight className="h-3 w-3" />
        </Button>
        <TransportBar transport={transport} mediaKind="video" selection={validRange} className="min-w-0 flex-1" />
        <Button size="xs" variant="secondary" onClick={toggleFullscreen} disabled={!(duration > 0)} title="Fullscreen (Esc exits)">
          <Maximize className="h-3 w-3" />
        </Button>
      </div>}

      {timelineSource ? (
        <WaveformTimeline
          source={timelineSource}
          transport={transport}
          mediaKind="video"
          selectionMode={tile ? "none" : "range"}
          selection={range}
          onSelectionChange={setRange}
          onSelectionClear={() => setRange(null)}
          selectionLabel="Selection"
          snapSeconds={fps ? 1 / fps : 0}
          minLength={fps ? 1 / fps : 0}
          height={showWaveform ? 72 : tile ? 10 : 28}
          chrome={full ? "full" : "minimal"}
          rulerHeight={tile ? 0 : undefined}
          touchTapOnly={tile}
          channelMode="merged"
          onHoverTimeChange={tile ? undefined : setHoverTime}
          keyHandlers={{ toggleLoop }}
          renderLanes={tile ? undefined : ({ view, width, duration: laneDuration }) => (
            <div className="relative">
              <FramePreviewTooltip
                videoSrc={hoverPreviewTime != null ? src : null}
                timeSec={hoverPreviewTime ?? 0}
                leftPercent={hoverTime != null && view.span > 0 ? ((hoverTime - view.start) / view.span) * 100 : 0}
                label={hoverLabel}
                visible={hoverTime != null}
                fps={fps}
              />
              {full && lanes.filmstrip && (
                <FilmstripLane
                  src={src}
                  view={view}
                  width={width}
                  duration={laneDuration}
                  fps={fps}
                  aspect={aspect}
                  range={validRange}
                  playhead={transport.currentTime}
                  onSeek={transport.seek}
                  onHover={setHoverTime}
                />
              )}
            </div>
          )}
        />
      ) : tile ? null : (
        <p className="text-xs text-gray-500">{playbackError ? "The timeline needs a playable file." : "Loading video…"}</p>
      )}

      {full && (fpsNote || audioNote) && (
        <div className="space-y-1 text-[11px] text-gray-500">
          {fpsNote && <p>{fpsNote}</p>}
          {audioNote && <p>{audioNote}</p>}
        </div>
      )}
      {footer}
    </MediaPlayerScope>
  );
}
