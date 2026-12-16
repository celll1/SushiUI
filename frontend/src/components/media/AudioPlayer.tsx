"use client";

import { type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Activity, AudioWaveform, BarChart3, History, Music } from "lucide-react";
import { cn } from "@/lib/utils";
import Button from "@/components/common/Button";
import Card from "@/components/common/Card";
import { useStartup } from "@/contexts/StartupContext";
import { type AudioTimeRange, isValidRange } from "@/utils/audioWaveform";
import { declaredAudioFields } from "@/utils/audioAnalysisDisplay";
import {
  type AudioEditScope,
  type AudioEditSpan,
  audioEditCurrentRegions,
  audioEditHasAncestors,
  audioEditHasSpans,
  audioEditHoverOverlays,
  audioEditLaneHeight,
  audioEditRows,
  audioEditSelection,
} from "@/utils/audioEditHistory";
import type { AudioEditRegion } from "@/utils/api";
import { AUDIO_LANE_DEFAULT_PX, TIMELINE_BODY_GAP_PX, allocateAudioLaneHeights, audioInfoPlacement } from "@/utils/mediaPlayerLayout";
import AnalysisSummary from "./AnalysisSummary";
import BarLineLanes from "./BarLineLanes";
import EditHistoryLane from "./EditHistoryLane";
import HarmonyLane, { HARMONY_LANE_PX } from "./HarmonyLane";
import HarmonyNow from "./HarmonyNow";
import LoudnessLane from "./LoudnessLane";
import MediaPlayerScope from "./MediaPlayerScope";
import SpectrogramLane from "./SpectrogramLane";
import { TOUCH_TARGET } from "./touchTargets";
import TransportBar, { MediaDownloadLink } from "./TransportBar";
import WaveformTimeline, { type PeaksSourceState, type WaveformRegion } from "./WaveformTimeline";
import { type PeaksSource, clientPeaksSource, durationOnlySource, peaksSourcePlan, serverPeaksSource } from "./peaksSource";
import { type SendContextStore, createSendContextStore, useSendContext } from "./sendContextStore";
import { useAudioAnalysis } from "./useAudioAnalysis";
import { useAudioEditHistory } from "./useAudioEditHistory";
import { useAudioHarmony } from "./useAudioHarmony";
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
  /**
   * "full" only: fills a host of bounded height. The lanes take the height left by the two toolbar rows;
   * analysis and declared values sit beside them on a wide player, else behind tabs.
   */
  fill?: boolean;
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
  edits: boolean;
  harmony: boolean;
  editScope: AudioEditScope;
}

type LaneToggle = "spectrogram" | "loudness" | "analysis" | "edits" | "harmony";

const DEFAULT_LANES: LaneVisibility = { spectrogram: true, loudness: true, analysis: true, edits: true, harmony: true, editScope: "all" };

type InfoTab = "lanes" | "analysis" | "declared";

function readLanes(key: string): LaneVisibility {
  try {
    const raw = window.localStorage.getItem(key);
    if (!raw) return DEFAULT_LANES;
    const parsed = JSON.parse(raw) as Partial<LaneVisibility>;
    return {
      spectrogram: typeof parsed.spectrogram === "boolean" ? parsed.spectrogram : DEFAULT_LANES.spectrogram,
      loudness: typeof parsed.loudness === "boolean" ? parsed.loudness : DEFAULT_LANES.loudness,
      analysis: typeof parsed.analysis === "boolean" ? parsed.analysis : DEFAULT_LANES.analysis,
      edits: typeof parsed.edits === "boolean" ? parsed.edits : DEFAULT_LANES.edits,
      harmony: typeof parsed.harmony === "boolean" ? parsed.harmony : DEFAULT_LANES.harmony,
      editScope: parsed.editScope === "current" || parsed.editScope === "all" ? parsed.editScope : DEFAULT_LANES.editScope,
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
  fill: fillProp = false,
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
  const fill = full && fillProp;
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
  const editHistory = useAudioEditHistory(full ? imageId : null);
  const [hoveredEditSpan, setHoveredEditSpan] = useState<AudioEditSpan | null>(null);
  // Waits for the stored toggles so a lane switched off never starts a server analysis.
  const [lanesRead, setLanesRead] = useState(false);
  const harmony = useAudioHarmony(full && imageId != null && lanesRead && lanes.harmony ? { imageId } : null);
  const [harmonyPick, setHarmonyPick] = useState<number | null>(null);
  const clearHarmonyPick = useCallback(() => setHarmonyPick(null), []);

  useEffect(() => {
    setLanes(readLanes(storageKey));
    setLanesRead(true);
  }, [storageKey]);
  useEffect(() => setHarmonyPick(null), [harmony.harmony]);

  const [bodyHeight, setBodyHeight] = useState(0);
  const [playerWidth, setPlayerWidth] = useState(0);
  const [infoTab, setInfoTab] = useState<InfoTab>("lanes");
  const headerRef = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    const el = headerRef.current;
    if (!fill || !el) return;
    const observer = new ResizeObserver((entries) => setPlayerWidth(entries[0].contentRect.width));
    observer.observe(el);
    setPlayerWidth(el.clientWidth);
    return () => observer.disconnect();
  }, [fill]);
  const onBodyHeightChange = useCallback((height: number) => setBodyHeight(Math.floor(height)), []);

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
    setHoveredEditSpan(null);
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

  const updateLanes = (patch: (prev: LaneVisibility) => Partial<LaneVisibility>) => {
    setLanes((prev) => {
      const next = { ...prev, ...patch(prev) };
      writeLanes(storageKey, next);
      return next;
    });
  };
  const toggleLane = (lane: LaneToggle) => updateLanes((prev) => ({ [lane]: !prev[lane] }));

  const setMode = (mode: AudioPlayerSelectionMode) => setSelection((prev) => ({ ...prev, mode }));
  const toggleLoop = useCallback(() => {
    if (!transport.loop) transport.setLoopRange(range);
    transport.setLoop(!transport.loop);
  }, [transport, range]);

  const declared = full ? declaredAudioFields(parameters) : { fields: [], lyrics: null };
  const defaults = mediaAnalysisDefaults?.defaults;
  const limits = mediaAnalysisDefaults?.limits;
  const nativeControls = full ? sourceState.status === "error" || !source : false;

  const laneToggle = (lane: LaneToggle, label: string, icon: ReactNode) => (
    <Button
      size="xs"
      variant={lanes[lane] ? "primary" : "secondary"}
      onClick={() => toggleLane(lane)}
      aria-pressed={lanes[lane]}
      title={`${lanes[lane] ? "Hide" : "Show"} ${label.toLowerCase()}`}
      aria-label={label}
      className={TOUCH_TARGET}
    >
      <span className="inline-flex items-center gap-1">{icon}<span className="hidden 2xl:inline">{label}</span></span>
    </Button>
  );

  const lanesAvailable = full && imageId != null && !!defaults && !!limits;
  const showSpectrogram = lanesAvailable && lanes.spectrogram && sampleRate > 0;
  const showLoudness = lanesAvailable && lanes.loudness;
  const editsAvailable = full && audioEditHasSpans(editHistory);
  const showEdits = lanesAvailable && editsAvailable && lanes.edits;
  const showHarmony = lanesAvailable && lanes.harmony;
  const editRowCount = useMemo(
    () => (editHistory ? audioEditRows(editHistory.edits, lanes.editScope).length : 0),
    [editHistory, lanes.editScope],
  );
  const editsLaneHeight = showEdits ? audioEditLaneHeight(editRowCount) : 0;
  const editTint = useMemo<WaveformRegion[] | undefined>(
    () => (showEdits && editHistory
      ? audioEditCurrentRegions(editHistory.edits).map((region) => ({ start: region.start, end: region.end, kind: region.role }))
      : undefined),
    [showEdits, editHistory],
  );
  useEffect(() => {
    if (!showEdits) setHoveredEditSpan(null);
  }, [showEdits]);
  const editOverlays = useMemo(
    () => (showEdits && hoveredEditSpan ? audioEditHoverOverlays(hoveredEditSpan) : undefined),
    [showEdits, hoveredEditSpan],
  );
  const selectEditSpan = useCallback((span: AudioEditRegion) => {
    const next = audioEditSelection(span, duration);
    if (next) setSelection((prev) => ({ ...prev, mode: "range", range: next }));
  }, [duration]);
  const laneHeights = fill && bodyHeight > 0
    ? allocateAudioLaneHeights(bodyHeight, {
      spectrogram: showSpectrogram, loudness: showLoudness, edits: editsLaneHeight, harmony: showHarmony ? HARMONY_LANE_PX : 0,
    })
    : AUDIO_LANE_DEFAULT_PX;

  const hasDeclared = declared.fields.length > 0 || !!declared.lyrics;
  const analysisCard = full && lanes.analysis
    ? <AnalysisSummary analysis={analysis} loading={analysisLoading} error={analysisError} title="Measured" />
    : null;
  const declaredCard = hasDeclared ? (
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
          <pre className={cn("whitespace-pre-wrap break-words rounded bg-gray-950/60 p-2 font-sans text-xs text-gray-200", !fill && "max-h-48 overflow-y-auto")}>
            {declared.lyrics}
          </pre>
        </div>
      )}
    </Card>
  ) : null;
  const declaredPanel = declaredCard || footer ? <div className="space-y-3">{declaredCard}{footer}</div> : null;

  const placement = fill ? audioInfoPlacement(playerWidth, !!analysisCard || !!declaredPanel) : "none";
  const tabs: Array<{ id: InfoTab; label: string }> = [
    { id: "lanes", label: "Waveform" },
    ...(analysisCard ? [{ id: "analysis" as const, label: "Analysis" }] : []),
    ...(declaredPanel ? [{ id: "declared" as const, label: "Declared" }] : []),
  ];
  const activeTab: InfoTab = placement === "tabs" && tabs.some((tab) => tab.id === infoTab) ? infoTab : "lanes";

  const wrapBody = fill ? (body: ReactNode) => {
    if (placement === "side") {
      return (
        <div className="flex min-h-0 flex-1 gap-3">
          <div className="flex min-w-0 flex-1 flex-col">{body}</div>
          <aside className="w-72 shrink-0 space-y-3 overflow-y-auto" aria-label="Analysis and declared values">
            {analysisCard}
            {declaredPanel}
          </aside>
        </div>
      );
    }
    if (placement === "tabs") {
      return (
        <div className="flex min-h-0 flex-1 flex-col gap-1.5">
          <div role="tablist" aria-label="Player view" className="flex shrink-0 items-center gap-1">
            {tabs.map((tab) => (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={activeTab === tab.id}
                onClick={() => setInfoTab(tab.id)}
                className={cn(
                  "rounded px-2 py-0.5 text-[11px] transition-colors focus:outline-none focus:ring-1 focus:ring-violet-400",
                  activeTab === tab.id ? "bg-violet-600 text-white" : "bg-gray-800 text-gray-300 hover:bg-gray-700",
                )}
              >
                {tab.label}
              </button>
            ))}
          </div>
          <div className="relative flex min-h-0 flex-1 flex-col">
            {body}
            {activeTab !== "lanes" && (
              <div role="tabpanel" className="absolute inset-0 z-30 overflow-y-auto rounded bg-gray-900">
                {activeTab === "analysis" ? analysisCard : declaredPanel}
              </div>
            )}
          </div>
        </div>
      );
    }
    return body;
  } : undefined;

  const waitingText = full
    ? mediaAnalysisDefaults === null
      ? "The media analysis defaults (GET /schema/media-analysis-defaults) could not be loaded, so the waveform and lanes are not shown."
      : mediaAnalysisDefaults === undefined ? "Loading the media analysis defaults…" : "Loading waveform…"
    : "Loading…";

  return (
    <MediaPlayerScope
      transport={transport}
      mediaKind="audio"
      className={cn("w-full min-w-0", fill ? "flex h-full min-h-0 flex-col gap-1.5" : tile ? "space-y-1" : "space-y-2", className)}
    >
      {(full || renderActions || (downloadUrl && !tile)) && (
        <div ref={headerRef} className="flex shrink-0 flex-wrap items-center gap-1.5">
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
                      TOUCH_TARGET,
                      selection.mode === mode ? "bg-violet-600 text-white" : "bg-gray-800 text-gray-300 hover:bg-gray-700",
                    )}
                    title={mode === "range" ? "Select a time range" : "Select a single point"}
                  >
                    {mode === "range" ? "Range" : "Point"}
                  </button>
                ))}
              </div>
              <TransportBar transport={transport} selection={range} compact className="min-w-0 flex-auto max-lg:order-first" />
              {laneToggle("spectrogram", "Spectrogram", <AudioWaveform className="h-3 w-3" />)}
              {laneToggle("loudness", "Loudness", <Activity className="h-3 w-3" />)}
              {laneToggle("harmony", "Harmony", <Music className="h-3 w-3" />)}
              {editsAvailable && laneToggle("edits", "Edits", <History className="h-3 w-3" />)}
              {editsAvailable && lanes.edits && audioEditHasAncestors(editHistory) && (
                <div className="inline-flex overflow-hidden rounded-md border border-gray-700" role="group" aria-label="Edits shown">
                  {(["current", "all"] as const).map((scope) => (
                    <button
                      key={scope}
                      type="button"
                      onClick={() => {
                        setHoveredEditSpan(null);
                        updateLanes(() => ({ editScope: scope }));
                      }}
                      aria-pressed={lanes.editScope === scope}
                      className={cn(
                        "px-2 py-1 text-xs transition-colors focus:outline-none focus:ring-1 focus:ring-violet-400",
                        TOUCH_TARGET,
                        lanes.editScope === scope ? "bg-violet-600 text-white" : "bg-gray-800 text-gray-300 hover:bg-gray-700",
                      )}
                      title={scope === "current" ? "Spans written by this item's edit" : "Spans written by this item and the edits it was made from"}
                    >
                      {scope === "current" ? "This edit" : "All edits"}
                    </button>
                  ))}
                </div>
              )}
              {laneToggle("analysis", "Analysis", <BarChart3 className="h-3 w-3" />)}
            </>
          )}
          {downloadUrl && <MediaDownloadLink href={downloadUrl} />}
          {renderActions && <div className={full ? undefined : "ml-auto"}>{renderActions({ selection, duration })}</div>}
        </div>
      )}

      {!tile && !full && <TransportBar transport={transport} selection={range} />}

      {showHarmony && source && harmony.harmony && (
        <HarmonyNow
          harmony={harmony.harmony}
          time={transport.currentTime}
          selected={harmonyPick}
          onClearSelected={clearHarmonyPick}
          className="shrink-0"
        />
      )}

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
          height={full ? laneHeights.waveform : tile ? 52 : 64}
          chrome={full ? "compact" : "minimal"}
          fill={fill}
          onBodyHeightChange={fill ? onBodyHeightChange : undefined}
          wrapBody={wrapBody}
          className={fill ? "min-h-0 flex-1" : undefined}
          rulerHeight={tile ? 0 : undefined}
          touchTapOnly={tile}
          channelMode={tile ? "merged" : "split"}
          fallbackDuration={sourceState.status === "error" ? elementDuration : 0}
          onSourceStateChange={onTimelineState}
          keyHandlers={{ toggleLoop }}
          regions={editTint}
          overlays={editOverlays}
          barLines={showHarmony ? harmony.harmony?.downbeats : undefined}
          beatTicks={showHarmony ? harmony.harmony?.beats : undefined}
          renderLanes={lanesAvailable && imageId != null && defaults && limits ? ({ view, width, duration: laneDuration }) => (
            <BarLineLanes
              downbeats={showHarmony ? harmony.harmony?.downbeats : undefined}
              view={view}
              width={width}
              gap={TIMELINE_BODY_GAP_PX}
            >
              {showEdits && editHistory && (
                <EditHistoryLane
                  history={editHistory}
                  scope={lanes.editScope}
                  view={view}
                  width={width}
                  onSelectSpan={selectEditSpan}
                  onHoverSpan={setHoveredEditSpan}
                  className="shrink-0"
                />
              )}
              {showSpectrogram && (
                <SpectrogramLane
                  imageId={imageId}
                  view={view}
                  duration={laneDuration}
                  nyquist={sampleRate / 2}
                  width={width}
                  height={laneHeights.spectrogram}
                  defaults={defaults}
                  limits={limits}
                  className="shrink-0"
                />
              )}
              {showLoudness && <LoudnessLane analysis={analysis} view={view} width={width} height={laneHeights.loudness} className="shrink-0" />}
              {showHarmony && (
                <HarmonyLane
                  harmony={harmony.harmony}
                  loading={harmony.loading}
                  error={harmony.error}
                  view={view}
                  width={width}
                  selected={harmonyPick}
                  onSelect={setHarmonyPick}
                  className="shrink-0"
                />
              )}
            </BarLineLanes>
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
        className={nativeControls ? "w-full shrink-0" : "hidden"}
        onLoadedMetadata={(e) => {
          const d = e.currentTarget.duration;
          if (Number.isFinite(d) && d > 0) setElementDuration(d);
        }}
        onError={onPlaybackError}
      />

      {!fill && (analysisCard || declaredCard) && (
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          {analysisCard}
          {declaredCard}
        </div>
      )}
      {!fill && footer}
      {fill && !source && (analysisCard || declaredPanel) && (
        <div className="min-h-0 flex-1 space-y-3 overflow-y-auto">
          {analysisCard}
          {declaredPanel}
        </div>
      )}
    </MediaPlayerScope>
  );
}
