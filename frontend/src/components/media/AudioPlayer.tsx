"use client";

import { type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Activity, AudioWaveform, BarChart3 } from "lucide-react";
import { cn } from "@/lib/utils";
import Button from "@/components/common/Button";
import Card from "@/components/common/Card";
import { useStartup } from "@/contexts/StartupContext";
import { type AudioTimeRange, isValidRange } from "@/utils/audioWaveform";
import { declaredAudioFields } from "@/utils/audioAnalysisDisplay";
import AnalysisSummary from "./AnalysisSummary";
import LoudnessLane from "./LoudnessLane";
import MediaPlayerScope from "./MediaPlayerScope";
import SpectrogramLane from "./SpectrogramLane";
import TransportBar, { MediaDownloadLink } from "./TransportBar";
import WaveformTimeline, { type PeaksSourceState } from "./WaveformTimeline";
import { type PeaksSource, clientPeaksSource, durationOnlySource, peaksSourcePlan, serverPeaksSource } from "./peaksSource";
import { type SendContextStore, createSendContextStore, useSendContext } from "./sendContextStore";
import { useAudioAnalysis } from "./useAudioAnalysis";
import { useMediaTransport } from "./useMediaTransport";

export type AudioPlayerSelectionMode = "range" | "point";

export interface AudioPlayerSelection {
  mode: AudioPlayerSelectionMode;
  range: AudioTimeRange | null;
  point: number | null;
}

export interface AudioPlayerSendContext {
  selection: AudioPlayerSelection;
  /** Decoded duration, or 0 while unknown. */
  duration: number;
}

export type AudioSendContextStore = SendContextStore<AudioPlayerSendContext>;
export const createAudioSendContextStore = (): AudioSendContextStore => createSendContextStore<AudioPlayerSendContext>();
export const useAudioSendContext = (store: AudioSendContextStore, imageId: number | null | undefined) => useSendContext(store, imageId);

export interface AudioPlayerProps {
  /** Gallery id; peaks, spectrogram and analysis are read through it. Null for media that is not a gallery row. */
  imageId: number | null;
  /** Playback URL of the unmodified file. */
  src: string;
  /**
   * "full": lanes, analysis and declared values (needs `imageId`);
   * "compact": waveform, range selection and transport;
   * "tile": waveform and play/pause only, for thumbnails.
   */
  variant?: "full" | "compact" | "tile";
  /** The gallery row's parameters, for the declared values. */
  parameters?: Record<string, unknown> | null;
  /** localStorage scope for the lane toggles, one per viewer. */
  laneStorageKey?: string;
  autoPlay?: boolean;
  /** Adds a Download link for this file. */
  downloadUrl?: string;
  /** The element could not load `src`. */
  onPlaybackError?: () => void;
  /** Selection and decoded duration, whenever either changes. */
  onSendContextChange?: (context: AudioPlayerSendContext) => void;
  /** Rendered in the header, e.g. the Send menu. */
  renderActions?: (context: AudioPlayerSendContext) => ReactNode;
  /** Shown under the declared values (e.g. a model attribution). */
  footer?: ReactNode;
  className?: string;
}

interface LaneVisibility {
  spectrogram: boolean;
  loudness: boolean;
  analysis: boolean;
}

const DEFAULT_LANES: LaneVisibility = { spectrogram: true, loudness: true, analysis: true };

function readLanes(key: string): LaneVisibility {
  try {
    const raw = window.localStorage.getItem(key);
    if (!raw) return DEFAULT_LANES;
    const parsed = JSON.parse(raw) as Partial<LaneVisibility>;
    return {
      spectrogram: typeof parsed.spectrogram === "boolean" ? parsed.spectrogram : DEFAULT_LANES.spectrogram,
      loudness: typeof parsed.loudness === "boolean" ? parsed.loudness : DEFAULT_LANES.loudness,
      analysis: typeof parsed.analysis === "boolean" ? parsed.analysis : DEFAULT_LANES.analysis,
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

/** Audio player over the P1 analysis API: waveform, lanes, analysis, declared values, selection and loop. */
export default function AudioPlayer({
  imageId,
  src,
  variant = "full",
  parameters = null,
  laneStorageKey = "gallery",
  autoPlay = false,
  downloadUrl,
  onPlaybackError,
  onSendContextChange,
  renderActions,
  footer,
  className,
}: AudioPlayerProps) {
  const full = variant === "full";
  const tile = variant === "tile";
  const { mediaAnalysisDefaults } = useStartup();
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const transport = useMediaTransport(audioRef, { attachKey: src });
  const [source, setSource] = useState<PeaksSource | null>(null);
  const [sourceState, setSourceState] = useState<PeaksSourceState>({ status: "idle" });
  const [elementDuration, setElementDuration] = useState(0);
  const [selection, setSelection] = useState<AudioPlayerSelection>({ mode: "range", range: null, point: null });
  const storageKey = `media_player_lanes:${laneStorageKey}`;
  const [lanes, setLanes] = useState<LaneVisibility>(DEFAULT_LANES);
  const { analysis, loading: analysisLoading, error: analysisError } = useAudioAnalysis(full ? imageId : null);

  useEffect(() => setLanes(readLanes(storageKey)), [storageKey]);

  const maxBuckets = mediaAnalysisDefaults?.limits.max_buckets;
  const overviewBuckets = mediaAnalysisDefaults?.defaults.buckets;
  const serverLimits = mediaAnalysisDefaults === undefined ? undefined
    : maxBuckets != null && overviewBuckets != null ? { maxBuckets, overviewBuckets } : null;
  // The gallery detail keeps the P3 contract (server peaks or an error). Tiles skip the
  // browser decode, which holds the whole decoded clip in memory per tile.
  const plan = useMemo(() => {
    const kinds = peaksSourcePlan({ imageId, url: tile ? null : src, serverLimits });
    return full ? kinds?.filter((kind) => kind === "server") ?? null : kinds;
  }, [full, tile, imageId, src, serverLimits?.maxBuckets, serverLimits?.overviewBuckets, serverLimits === null]); // eslint-disable-line react-hooks/exhaustive-deps
  // Failed attempts count against the plan they were made for, so a new plan starts at its first source.
  const [failures, setFailures] = useState<{ plan: typeof plan; count: number }>({ plan, count: 0 });
  const attempt = failures.plan === plan ? failures.count : 0;
  const planRef = useRef(plan);
  planRef.current = plan;
  const sourceKind = plan?.[attempt] ?? null;
  const durationSeconds = sourceKind === "duration" ? elementDuration : 0;

  useEffect(() => {
    let next: PeaksSource | null = null;
    if (sourceKind === "server" && imageId != null && maxBuckets != null && overviewBuckets != null) {
      next = serverPeaksSource(imageId, { maxBuckets, overviewBuckets });
    } else if (sourceKind === "client") {
      next = clientPeaksSource(src);
    } else if (sourceKind === "duration" && durationSeconds > 0) {
      next = durationOnlySource(durationSeconds);
    }
    setSource(next);
    return () => {
      next?.dispose();
      setSource(null);
    };
  }, [sourceKind, imageId, src, maxBuckets, overviewBuckets, durationSeconds]);

  const onTimelineState = useCallback((state: PeaksSourceState) => {
    setSourceState(state);
    if (state.status === "error" && !full) {
      const current = planRef.current;
      setFailures((prev) => ({ plan: current, count: (prev.plan === current ? prev.count : 0) + 1 }));
    }
  }, [full]);

  useEffect(() => {
    setSelection({ mode: "range", range: null, point: null });
    setElementDuration(0);
  }, [imageId, src]);

  const duration = sourceState.status === "ready" ? sourceState.meta.duration : elementDuration;
  const onSendContextChangeRef = useRef(onSendContextChange);
  onSendContextChangeRef.current = onSendContextChange;
  useEffect(() => onSendContextChangeRef.current?.({ selection, duration }), [selection, duration]);
  const sampleRate = sourceState.status === "ready" ? sourceState.meta.sampleRate : analysis?.sample_rate ?? 0;
  const range = selection.mode === "range" && isValidRange(selection.range) ? selection.range : null;

  const { loop, setLoopRange } = transport;
  useEffect(() => {
    if (loop) setLoopRange(range);
  }, [loop, range?.start, range?.end, setLoopRange]); // eslint-disable-line react-hooks/exhaustive-deps

  const toggleLane = (lane: keyof LaneVisibility) => {
    setLanes((prev) => {
      const next = { ...prev, [lane]: !prev[lane] };
      writeLanes(storageKey, next);
      return next;
    });
  };

  const setMode = (mode: AudioPlayerSelectionMode) => setSelection((prev) => ({ ...prev, mode }));
  const toggleLoop = useCallback(() => {
    if (!transport.loop) transport.setLoopRange(range);
    transport.setLoop(!transport.loop);
  }, [transport, range]);

  const declared = full ? declaredAudioFields(parameters) : { fields: [], lyrics: null };
  const defaults = mediaAnalysisDefaults?.defaults;
  const limits = mediaAnalysisDefaults?.limits;
  const nativeControls = full ? sourceState.status === "error" || !source : false;

  const laneToggle = (lane: keyof LaneVisibility, label: string, icon: ReactNode) => (
    <Button
      size="xs"
      variant={lanes[lane] ? "primary" : "secondary"}
      onClick={() => toggleLane(lane)}
      aria-pressed={lanes[lane]}
      title={`${lanes[lane] ? "Hide" : "Show"} ${label.toLowerCase()}`}
    >
      <span className="inline-flex items-center gap-1">{icon}{label}</span>
    </Button>
  );

  const waitingText = full
    ? mediaAnalysisDefaults === null
      ? "The media analysis defaults (GET /schema/media-analysis-defaults) could not be loaded, so the waveform and lanes are not shown."
      : mediaAnalysisDefaults === undefined ? "Loading the media analysis defaults…" : "Loading waveform…"
    : "Loading…";

  return (
    <MediaPlayerScope transport={transport} mediaKind="audio" className={cn("w-full min-w-0", tile ? "space-y-1" : full ? "space-y-3" : "space-y-2", className)}>
      {(full || renderActions || (downloadUrl && !tile)) && (
        <div className="flex flex-wrap items-center gap-1.5">
          {full && (
            <>
              <div className="inline-flex overflow-hidden rounded-md border border-gray-700" role="group" aria-label="Selection type">
                {(["range", "point"] as const).map((mode) => (
                  <button
                    key={mode}
                    type="button"
                    onClick={() => setMode(mode)}
                    aria-pressed={selection.mode === mode}
                    className={cn(
                      "px-2 py-1 text-xs transition-colors focus:outline-none focus:ring-1 focus:ring-violet-400",
                      selection.mode === mode ? "bg-violet-600 text-white" : "bg-gray-800 text-gray-300 hover:bg-gray-700",
                    )}
                    title={mode === "range" ? "Select a time range" : "Select a single point"}
                  >
                    {mode === "range" ? "Range" : "Point"}
                  </button>
                ))}
              </div>
              {laneToggle("spectrogram", "Spectrogram", <AudioWaveform className="h-3 w-3" />)}
              {laneToggle("loudness", "Loudness", <Activity className="h-3 w-3" />)}
              {laneToggle("analysis", "Analysis", <BarChart3 className="h-3 w-3" />)}
            </>
          )}
          {downloadUrl && <MediaDownloadLink href={downloadUrl} />}
          {renderActions && <div className="ml-auto">{renderActions({ selection, duration })}</div>}
        </div>
      )}

      {!tile && <TransportBar transport={transport} selection={range} />}

      {source ? (
        <WaveformTimeline
          source={source}
          transport={transport}
          selectionMode={tile ? "none" : selection.mode}
          selection={selection.range}
          onSelectionChange={(next) => setSelection((prev) => ({ ...prev, range: next }))}
          onSelectionClear={() => setSelection((prev) => ({ ...prev, range: null }))}
          point={selection.point}
          onPointChange={(seconds) => setSelection((prev) => ({ ...prev, point: seconds }))}
          selectionLabel={selection.mode === "range" ? "Selection" : undefined}
          height={full ? 128 : tile ? 52 : 64}
          chrome={full ? "full" : "minimal"}
          rulerHeight={tile ? 0 : undefined}
          touchTapOnly={tile}
          channelMode={tile ? "merged" : "split"}
          fallbackDuration={sourceState.status === "error" ? elementDuration : 0}
          onSourceStateChange={onTimelineState}
          keyHandlers={{ toggleLoop }}
          renderLanes={full && imageId != null && defaults && limits ? ({ view, width, duration: laneDuration }) => (
            <>
              {lanes.spectrogram && sampleRate > 0 && (
                <SpectrogramLane
                  imageId={imageId}
                  view={view}
                  duration={laneDuration}
                  nyquist={sampleRate / 2}
                  width={width}
                  defaults={defaults}
                  limits={limits}
                />
              )}
              {lanes.loudness && <LoudnessLane analysis={analysis} view={view} width={width} />}
            </>
          ) : undefined}
        />
      ) : (
        <p className="text-xs text-gray-500">{waitingText}</p>
      )}

      {tile && (
        <div className="flex items-center gap-1">
          <TransportBar transport={transport} minimal className="min-w-0 flex-1" />
          {downloadUrl && <MediaDownloadLink href={downloadUrl} iconOnly />}
        </div>
      )}

      <audio
        ref={audioRef}
        src={src}
        preload={tile ? "none" : "metadata"}
        autoPlay={autoPlay}
        controls={nativeControls}
        className={nativeControls ? "w-full" : "hidden"}
        onLoadedMetadata={(e) => {
          const d = e.currentTarget.duration;
          if (Number.isFinite(d) && d > 0) setElementDuration(d);
        }}
        onError={onPlaybackError}
      />

      {full && (lanes.analysis || declared.fields.length > 0 || declared.lyrics) && (
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          {lanes.analysis && (
            <AnalysisSummary analysis={analysis} loading={analysisLoading} error={analysisError} title="Measured" />
          )}
          {(declared.fields.length > 0 || declared.lyrics) && (
            <Card title="Declared">
              <p className="text-[11px] text-gray-500">From the generation parameters; not measured from the audio.</p>
              {declared.fields.length > 0 && (
                <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs">
                  {declared.fields.map((field) => (
                    <div key={`${field.source}:${field.label}`} className="contents">
                      <dt className="text-gray-400">{field.label}</dt>
                      <dd className="min-w-0 break-words text-gray-100">
                        {field.value} <span className="text-[11px] text-gray-500">({field.source})</span>
                      </dd>
                    </div>
                  ))}
                </dl>
              )}
              {declared.lyrics && (
                <div>
                  <div className="mb-1 text-xs text-gray-400">Lyrics</div>
                  <pre className="max-h-48 overflow-y-auto whitespace-pre-wrap break-words rounded bg-gray-950/60 p-2 font-sans text-xs text-gray-200">
                    {declared.lyrics}
                  </pre>
                </div>
              )}
            </Card>
          )}
        </div>
      )}
      {footer}
    </MediaPlayerScope>
  );
}
