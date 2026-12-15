"use client";

import { type ReactNode, useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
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
import TransportBar from "./TransportBar";
import WaveformTimeline, { type PeaksSourceState } from "./WaveformTimeline";
import { type PeaksSource, serverPeaksSource } from "./peaksSource";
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

/** Holds the player's send context outside the host's state, so a selection change re-renders only subscribers. */
export interface AudioSendContextStore {
  get(): { imageId: number; context: AudioPlayerSendContext } | null;
  set(imageId: number, context: AudioPlayerSendContext): void;
  subscribe(listener: () => void): () => void;
}

export function createAudioSendContextStore(): AudioSendContextStore {
  let value: { imageId: number; context: AudioPlayerSendContext } | null = null;
  const listeners = new Set<() => void>();
  return {
    get: () => value,
    set(imageId, context) {
      value = { imageId, context };
      listeners.forEach((listener) => listener());
    },
    subscribe(listener) {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
  };
}

/** The context of the player showing `imageId`, or null. */
export function useAudioSendContext(store: AudioSendContextStore, imageId: number | null | undefined): AudioPlayerSendContext | null {
  const value = useSyncExternalStore(store.subscribe, store.get, () => null);
  return value && value.imageId === imageId ? value.context : null;
}

export interface AudioPlayerProps {
  /** Gallery id; peaks, spectrogram and analysis are read through it. */
  imageId: number;
  /** Playback URL of the unmodified file. */
  src: string;
  /** "full": lanes, analysis and declared values; "compact": waveform and transport. */
  variant?: "full" | "compact";
  /** The gallery row's parameters, for the declared values. */
  parameters?: Record<string, unknown> | null;
  /** localStorage scope for the lane toggles, one per viewer. */
  laneStorageKey?: string;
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

/** Gallery audio player over the P1 analysis API: waveform, lanes, analysis, declared values, selection and loop. */
export default function AudioPlayer({
  imageId,
  src,
  variant = "full",
  parameters = null,
  laneStorageKey = "gallery",
  onSendContextChange,
  renderActions,
  footer,
  className,
}: AudioPlayerProps) {
  const full = variant === "full";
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
  useEffect(() => {
    if (maxBuckets == null || overviewBuckets == null) return;
    const next = serverPeaksSource(imageId, { maxBuckets, overviewBuckets });
    setSource(next);
    return () => {
      next.dispose();
      setSource(null);
    };
  }, [imageId, maxBuckets, overviewBuckets]);

  useEffect(() => {
    setSelection({ mode: "range", range: null, point: null });
    setElementDuration(0);
  }, [imageId]);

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

  return (
    <MediaPlayerScope transport={transport} mediaKind="audio" className={cn("w-full min-w-0 space-y-3", className)}>
      <div className="flex flex-wrap items-center gap-1.5">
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
        {full && (
          <>
            {laneToggle("spectrogram", "Spectrogram", <AudioWaveform className="h-3 w-3" />)}
            {laneToggle("loudness", "Loudness", <Activity className="h-3 w-3" />)}
            {laneToggle("analysis", "Analysis", <BarChart3 className="h-3 w-3" />)}
          </>
        )}
        {renderActions && <div className="ml-auto">{renderActions({ selection, duration })}</div>}
      </div>

      <TransportBar transport={transport} selection={range} />

      {source ? (
        <WaveformTimeline
          source={source}
          transport={transport}
          selectionMode={selection.mode}
          selection={selection.range}
          onSelectionChange={(next) => setSelection((prev) => ({ ...prev, range: next }))}
          onSelectionClear={() => setSelection((prev) => ({ ...prev, range: null }))}
          point={selection.point}
          onPointChange={(seconds) => setSelection((prev) => ({ ...prev, point: seconds }))}
          selectionLabel={selection.mode === "range" ? "Selection" : undefined}
          height={full ? 128 : 64}
          fallbackDuration={sourceState.status === "error" ? elementDuration : 0}
          onSourceStateChange={setSourceState}
          keyHandlers={{ toggleLoop }}
          renderLanes={full && defaults && limits ? ({ view, width, duration: laneDuration }) => (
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
        <p className="text-xs text-gray-500">
          {mediaAnalysisDefaults === null
            ? "The media analysis defaults (GET /schema/media-analysis-defaults) could not be loaded, so the waveform and lanes are not shown."
            : mediaAnalysisDefaults === undefined ? "Loading the media analysis defaults…" : "Loading waveform…"}
        </p>
      )}

      <audio
        ref={audioRef}
        src={src}
        preload="metadata"
        controls={sourceState.status === "error" || !source}
        className={sourceState.status === "error" || !source ? "w-full" : "hidden"}
        onLoadedMetadata={(e) => {
          const d = e.currentTarget.duration;
          if (Number.isFinite(d) && d > 0) setElementDuration(d);
        }}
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
