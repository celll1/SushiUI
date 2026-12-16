"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Music, Pause, Play, Repeat, Square } from "lucide-react";
import Button from "./Button";
import { type AudioTimeRange, isValidRange } from "@/utils/audioWaveform";
import WaveformTimeline, { type PeaksSourceState, type WaveformRegion, type WaveformSelectionMode } from "@/components/media/WaveformTimeline";
import BarLineLanes from "@/components/media/BarLineLanes";
import HarmonyLane from "@/components/media/HarmonyLane";
import HarmonyNow from "@/components/media/HarmonyNow";
import { type PeaksSource, clientPeaksSource } from "@/components/media/peaksSource";
import { TOUCH_TARGET } from "@/components/media/touchTargets";
import { useAudioHarmony } from "@/components/media/useAudioHarmony";
import { useMediaTransport } from "@/components/media/useMediaTransport";
import { VolumeControl } from "@/components/media/TransportBar";

const HARMONY_STORAGE_KEY = "audio_input_harmony";

function readHarmonyShown(): boolean {
  try {
    return window.localStorage.getItem(HARMONY_STORAGE_KEY) !== "0";
  } catch {
    return true;
  }
}

function writeHarmonyShown(shown: boolean): void {
  try {
    window.localStorage.setItem(HARMONY_STORAGE_KEY, shown ? "1" : "0");
  } catch {
    // Storage unavailable (private mode, quota): the toggle still applies to this view.
  }
}

export type AudioWaveformSelectionMode = WaveformSelectionMode;

export type AudioWaveformRegion = WaveformRegion;

export interface AudioWaveformEditorProps {
  /** Object URL or server URL; never revoked here. */
  src: string;
  /** "range": selection is editable; "point": one editable position; "none": cursor/playback only. */
  selectionMode?: AudioWaveformSelectionMode;
  selection?: AudioTimeRange | null;
  /** Called on release / commit only, not on every pointer move. */
  onSelectionChange?: (range: AudioTimeRange) => void;
  point?: number | null;
  onPointChange?: (seconds: number) => void;
  selectionLabel?: string;
  /** Initial snap step in seconds (0 = off); the user can change it in the editor. */
  snapSeconds?: number;
  minLength?: number;
  /** Duration of the decoded audio (or the media element's, if decoding fails). */
  onDurationChange?: (seconds: number) => void;
  /** Height of the waveform lanes in CSS px, excluding the ruler. */
  height?: number;
  disabled?: boolean;
  regions?: AudioWaveformRegion[];
  channelMode?: "split" | "merged";
  className?: string;
}

type Session = null | "selection" | "cursor";

/** Panel audio input: WaveformTimeline over a browser-decoded clip, played through an <audio> element. */
export default function AudioWaveformEditor({
  src,
  selectionMode = "none",
  selection = null,
  onSelectionChange,
  point = null,
  onPointChange,
  selectionLabel,
  snapSeconds = 0,
  minLength = 0,
  onDurationChange,
  height = 112,
  disabled = false,
  regions,
  channelMode = "split",
  className,
}: AudioWaveformEditorProps) {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [source, setSource] = useState<PeaksSource | null>(null);
  const [sourceState, setSourceState] = useState<PeaksSourceState>({ status: "idle" });
  const [cursor, setCursor] = useState(0);
  const [session, setSession] = useState<Session>(null);
  const [loopSelection, setLoopSelection] = useState(false);
  const [elementDuration, setElementDuration] = useState(0);
  const transport = useMediaTransport(audioRef, { attachKey: src });
  // Read at mount (the editor only renders client-side, for a chosen clip) so a stored "off" never starts an upload.
  const [showHarmony, setShowHarmony] = useState(readHarmonyShown);
  const harmony = useAudioHarmony(showHarmony ? { src } : null);
  const [harmonyPick, setHarmonyPick] = useState<number | null>(null);
  const clearHarmonyPick = useCallback(() => setHarmonyPick(null), []);
  useEffect(() => setHarmonyPick(null), [harmony.harmony]);
  const toggleHarmony = () => {
    const next = !showHarmony;
    setShowHarmony(next);
    writeHarmonyShown(next);
  };

  useEffect(() => {
    const next = clientPeaksSource(src);
    setSource(next);
    setCursor(0);
    setSession(null);
    setElementDuration(0);
    return () => next.dispose();
  }, [src]);

  const ready = sourceState.status === "ready";
  const decodeError = sourceState.status === "error";
  const duration = sourceState.status === "ready" ? sourceState.meta.duration : decodeError ? elementDuration : 0;
  const range = selectionMode === "range" && isValidRange(selection) && duration > 0
    ? { start: Math.min(Math.max(selection.start, 0), duration), end: Math.min(Math.max(selection.end, 0), duration) }
    : null;
  const validRange = isValidRange(range) ? range : null;

  const { setLoop, setLoopRange, stop: stopTransport, seek, play, pause, playRange, playing } = transport;
  const inSelection = session === "selection";
  useEffect(() => {
    setLoopRange(inSelection ? validRange : null);
    setLoop(inSelection && loopSelection && !!validRange);
  }, [inSelection, loopSelection, validRange?.start, validRange?.end, setLoop, setLoopRange]); // eslint-disable-line react-hooks/exhaustive-deps

  const cursorRef = useRef(cursor);
  cursorRef.current = cursor;
  useEffect(() => {
    if (transport.endCount === 0) return;
    setSession(null);
    stopTransport(cursorRef.current);
  }, [transport.endCount, stopTransport]);

  const playSelection = () => {
    if (!validRange) return;
    setSession("selection");
    playRange(validRange);
  };

  const playFromCursor = (at?: number) => {
    const from = at ?? cursor;
    setSession("cursor");
    seek(from >= duration ? 0 : from);
    play();
  };

  const stop = () => {
    setSession(null);
    stopTransport(cursor);
  };

  const pauseResume = () => {
    if (playing) pause();
    else if (session) play();
  };

  const togglePlay = () => {
    if (playing) pause();
    else if (session) play();
    else playFromCursor();
  };

  const onSeek = (t: number) => {
    if (playing) playFromCursor(t);
    else seek(t);
  };

  const toolbar = (
    <>
      {selectionMode === "range" && (
        <Button size="xs" variant="secondary" onClick={playSelection} disabled={!ready || !validRange} title="Play the selected range">
          <span className="inline-flex items-center gap-1"><Play className="h-3 w-3" />Selection</span>
        </Button>
      )}
      <Button size="xs" variant="secondary" onClick={() => playFromCursor()} disabled={!ready} title="Play from the cursor to the end">
        <span className="inline-flex items-center gap-1"><Play className="h-3 w-3" />From cursor</span>
      </Button>
      <Button
        size="xs"
        variant="secondary"
        onClick={pauseResume}
        disabled={!ready || !session}
        title={playing ? "Pause playback" : "Resume playback"}
      >
        <span className="inline-flex items-center gap-1">
          {playing ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
          {playing ? "Pause" : "Resume"}
        </span>
      </Button>
      <Button size="xs" variant="secondary" onClick={stop} disabled={!session} title="Stop playback">
        <span className="inline-flex items-center gap-1"><Square className="h-3 w-3" />Stop</span>
      </Button>
      {selectionMode === "range" && (
        <Button
          size="xs"
          variant={loopSelection ? "primary" : "secondary"}
          onClick={() => setLoopSelection((v) => !v)}
          aria-pressed={loopSelection}
          title="Loop the selected range during selection playback"
        >
          <span className="inline-flex items-center gap-1"><Repeat className="h-3 w-3" />Loop</span>
        </Button>
      )}
      <VolumeControl transport={transport} />
      <Button
        size="xs"
        variant={showHarmony ? "primary" : "secondary"}
        onClick={toggleHarmony}
        aria-pressed={showHarmony}
        title={`${showHarmony ? "Hide" : "Show"} keys and chords`}
        className={TOUCH_TARGET}
      >
        <span className="inline-flex items-center gap-1"><Music className="h-3 w-3" />Harmony</span>
      </Button>
    </>
  );

  return (
    <WaveformTimeline
      source={source}
      transport={transport}
      selectionMode={selectionMode}
      selection={selection}
      onSelectionChange={onSelectionChange}
      point={point}
      onPointChange={onPointChange}
      selectionLabel={selectionLabel}
      snapSeconds={snapSeconds}
      minLength={minLength}
      height={height}
      disabled={disabled}
      regions={regions}
      channelMode={channelMode}
      cursor={cursor}
      onCursorChange={setCursor}
      onSeek={onSeek}
      playheadVisible={session != null}
      fallbackDuration={decodeError ? elementDuration : 0}
      onSourceStateChange={setSourceState}
      onDurationChange={onDurationChange}
      keyHandlers={{ togglePlay, toggleLoop: selectionMode === "range" ? () => setLoopSelection((v) => !v) : null }}
      toolbarStart={toolbar}
      className={className}
      barLines={showHarmony ? harmony.harmony?.downbeats : undefined}
      beatTicks={showHarmony ? harmony.harmony?.beats : undefined}
      renderLanes={showHarmony ? ({ view, width }) => (
        <BarLineLanes downbeats={harmony.harmony?.downbeats} view={view} width={width}>
          <HarmonyLane
            harmony={harmony.harmony}
            loading={harmony.loading}
            error={harmony.error}
            view={view}
            width={width}
            selected={harmonyPick}
            onSelect={setHarmonyPick}
          />
        </BarLineLanes>
      ) : undefined}
      belowScrollbar={
        <>
          {/* The transport element; native controls keep playback available when Web Audio cannot decode the file. */}
          <audio
            ref={audioRef}
            src={src}
            preload="auto"
            controls={decodeError}
            className={decodeError ? "w-full" : "hidden"}
            onLoadedMetadata={(e) => {
              const d = e.currentTarget.duration;
              if (Number.isFinite(d) && d > 0) setElementDuration(d);
            }}
          />
          {showHarmony && harmony.harmony && (
            <HarmonyNow
              harmony={harmony.harmony}
              time={session ? transport.currentTime : cursor}
              selected={harmonyPick}
              onClearSelected={clearHarmonyPick}
            />
          )}
        </>
      }
    />
  );
}
