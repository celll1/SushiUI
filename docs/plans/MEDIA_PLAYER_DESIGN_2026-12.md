# SushiUI media player (audio / video) — design

Status: design 2026-12-15. Owner request: a SushiUI player for gallery audio and video with waveform display, analysis, positioned playback, range selection, loop, and sending the whole item or a selected range to aud2aud / repaint / outpaint / video inpaint; a modern UI consistent with the generate panels and Studio.

## 1. Current state (survey, 2026-12-15)

- Gallery detail (`components/viewer/ImageGrid.tsx`): audio = the 512x256 waveform PNG thumbnail + a native `<audio controls>`; video = a native `<video controls loop>`. Grid cells show thumbnails only.
- Native players also in: Txt2Img / Img2Img / Outpaint / Inpaint result areas, `FloatingGallery`, `ImageViewer`, Studio preview.
- `components/common/AudioWaveformEditor.tsx` (panel inputs): client-side whole-file decode at 48 kHz, min/max pyramid, zoom/scroll, range/point selection with snap and numeric entry, Web Audio playback (no pause, volume, rate or external seek). `utils/audioWaveform.ts` holds the pure range/zoom/peaks helpers.
- Video helpers: `useVideoPlayhead`, `components/timeline/Timeline.tsx`, `FramePreviewTooltip` + `videoFrameGrabber`, `utils/timecode.ts`, `utils/timelineScale.ts`.
- Send-to (`utils/sendHelpers.ts`): full files only, no time range. Audio and reference-video sends are only delivered when the target panel is already mounted (event listener without a mount-time read), so a gallery send to an inactive tab is lost. Outpaint/Inpaint receivers reset trims/ranges on a new clip.
- ACE Music and MiniMax Music 3 edits need the unmodified gallery file (sidecar found by content hash): a range must travel as parameters with the full file, never as a trimmed clip.
- No spectrogram, FFT, loudness or WAV-encoding code in the frontend. No backend audio peaks / analysis endpoint.
- Gallery conflicts: window ArrowLeft/Right item navigation and touch swipe on the media area would fight player controls; post-edit + bake-download are offered for audio/video; the type filter omits `studio_render`; lyrics are not carried to img2img/outpaint.

## 2. Backend: media analysis API (P1)

Keyed by gallery id, so no path is accepted from the client. Audio is read from the item's file (`filename`; for video rows the audio stream is extracted once with ffmpeg to a cached WAV). Results are cached under `settings.cache_dir/media_analysis/<sha256 of the file>/`, so repeated views and zooms do not recompute.

| Endpoint | Response |
|---|---|
| `GET /images/{image_id}/audio/peaks?start&end&buckets&channels=split\|merged` | `{sample_rate, channels, duration, start, end, buckets, peaks: [[[min,max] x buckets] x channels]}`. A cached base pyramid (min/max per 256 samples) serves coarse views; a span finer than the base level is read from the file segment directly. `buckets` <= 8192. |
| `GET /images/{image_id}/audio/analysis` | `{duration, sample_rate, channels, standard: "ITU-R BS.1770-4", integrated_lufs, loudness_range_lu, momentary_max_lufs, short_term_max_lufs, sample_peak_dbfs: [per channel], true_peak_dbtp, rms_dbfs, clipped_samples, dc_offset: [per channel], stereo_correlation, short_term_loudness: {hop_seconds, window_seconds, values}, tempo_estimate: {bpm, confidence, method} \| null}` |
| `GET /images/{image_id}/audio/spectrogram.png?start&end&width&height&scale=log\|linear&min_freq&max_freq` | PNG (STFT magnitude in dB, fixed perceptual colour map, low frequencies at the bottom). The client draws the frequency axis from the query it sent. |

- Loudness: K-weighting, 400 ms momentary / 3 s short-term blocks, absolute (-70 LUFS) and relative gating for integrated loudness, LRA from short-term values per EBU Tech 3342; true peak by 4x polyphase oversampling. The gated-loudness code in `core/models/ace_music/vendor/audio_output.py` is the reference; the analysis lives in a shared module (`backend/utils/audio_analysis.py`), not in a model package.
- Tempo: onset-strength autocorrelation, reported as an estimate with its method name; null when the confidence is below a threshold. Declared values (ACE Music plan bpm/key, ACE-Step bpm/key) are shown separately from the estimate.
- Errors: 404 unknown id / missing file; 400 for a non-media item or an invalid range; 422 for out-of-range query values.
- OpenAPI first (schemas + examples); tests on synthetic signals (sine at a known level → known LUFS / true peak; silence; clipped square; stereo out-of-phase → correlation -1).

As implemented (P1, `backend/api/media_analysis_routes.py`, `backend/utils/audio_analysis.py`; `openapi.yaml` is authoritative):

- Query defaults and limits: `MEDIA_ANALYSIS_DEFAULTS` / `MEDIA_ANALYSIS_LIMITS` in `param_defaults.py`, served as `{defaults, limits}` by `GET /schema/media-analysis-defaults`.
- Peaks: `channels` in the response is the source channel count; `merged` returns one lane. The cache holds one base level (min/max per 256 samples); coarser requests reduce it with bucket edges snapped to the nearest 256-sample edge, so a bucket may extend up to 128 samples past its span.
- Short-term curve: `values[i]` is the 3 s window centred on `i * hop_seconds`, truncated at the file edges.
- `clipped_samples` counts samples in runs of >= 3 consecutive |x| >= 0.999. Levels of minus infinity are `null`.
- Tempo is also `null` when the onset envelope is too weak; a steady tone otherwise autocorrelates as a false tempo.
- Cache key: the row's `image_hash` (SHA-256 of the saved master) when present, else SHA-256 of the file bytes memoised in-process by (path, size, mtime). `hash_cache.get_cached_file_hash` is not used because it persists to the model hash cache file. A file that vanishes before hashing is 404.
- Disk, per digest directory: `peaks_base.v1.npy`, `peaks_meta.v1.json`, `analysis.v1.json` and `spectrogram_default.v1.png`. A 120 s 48 kHz stereo song writes about 0.6 MB once (measured in the P1 fix report). Nothing is written on reopen, zoom or scroll.
- The spectrogram PNG is persisted only for the full-span view with the schema-default width, height, scale and frequency range. Other views live in an in-process LRU bounded by `MEDIA_ANALYSIS_CACHE["spectrogram_memory_bytes"]` (64 MiB) and are lost on restart.
- Total disk budget `MEDIA_ANALYSIS_CACHE["max_total_bytes"]` (2 GiB). An in-process size index is built by one scan on first use, and least-recently-used digest directories are evicted after each write. Recency is kept in memory only, so reads cause no disk writes. A directory in use by a running request is never evicted.
- Video rows and audio that libsndfile cannot decode are decoded by ffmpeg on demand (`FfmpegAudioSource`: float32 on a pipe, sample rate and channels from ffprobe). No decoded copy is stored, and the ffprobe result is memoised in-process.
- Ranges are counted in decoded samples (`asetpts=N/SR/TB,atrim`), so they match a full decode exactly; ffmpeg decodes from the stream start to reach them (0.39 s to 583 s into a 10-minute AAC track here). `-ss` was rejected because MKV's 1 ms timestamps put it up to 23 samples off.
- ffmpeg's stderr is drained continuously. A decode whose stdout is silent for `MEDIA_ANALYSIS_CACHE["ffmpeg_stall_seconds"]` (30 s) is killed and answered with 500 "Audio decode failed". Without this, a damaged stream filled the 4 KB Windows stderr pipe and blocked the decode, its single-flight and the worker thread forever.
- A cache entry counts as built only when all its files exist, so a partially deleted entry is rebuilt. After a partial delete the size index keeps what is left on disk.
- Spectrogram reads are bounded independently of span and width. Frames further apart than the window are read one by one from a seekable source; otherwise the span is streamed and samples between frames are dropped.
- `DELETE /images/{id}` removes the digest directory when no remaining row has the same `image_hash`. This is best effort; a row without `image_hash` is only handled when its hash is memoised in the running process.

## 3. Frontend player core (P2)

`frontend/src/components/media/` (shared by gallery, panels, floating gallery, viewer and Studio):

- `useMediaTransport(mediaRef)`: one transport over an `HTMLMediaElement` (streams through the range-aware `/outputs` route): `currentTime` on rAF, duration, playing, rate (0.25–2, pitch preserved), volume / mute, loop range (enforced on rAF), `play / pause / toggle / seek / stepSeconds / stepFrames`.
- Peaks sources: `serverPeaksSource(imageId)` (P1 API, zoom requests debounced, LRU cache per view) and `clientPeaksSource(fileOrUrl)` (existing decode + pyramid, for uploads that are not gallery items). Same interface, so the view does not know the origin.
- `WaveformTimeline`: canvas lanes (split/merged), ruler, regions, selection (range / point / none) with handles, snap, numeric entry, zoom/scroll (Ctrl+wheel, Shift+wheel, Fit, Zoom to selection), playhead bound to the transport, click/drag to seek. Built from the `audioWaveform.ts` helpers (kept pure and tested).
- `SpectrogramLane`, `LoudnessLane` (short-term curve with the integrated level and true-peak markers), `AnalysisSummary` (the numbers with units and the standard name).
- `TransportBar`: play/pause, stop, play selection, loop toggle, rate, volume, time readouts (mm:ss.mmm for audio, timecode + frame for video).
- Keyboard (focus within the player; the gallery's item navigation and swipe yield to it): Space play/pause, Home/End, Left/Right seek 1 s (Shift 10 s) for audio and 1 frame (Shift 10) for video, I / O set selection start / end, L loop, Ctrl+wheel / + / - zoom, Esc clear selection — the Studio bindings where they overlap.
- Visual language: Tailwind gray scale, violet selection (#a78bfa edges, rgba(139,92,246,.22) fill), emerald playhead, blue waveform (#60a5fa), lucide icons, `Button` / `Card` / `Select` from `components/common`.

As implemented (P2, `frontend/src/components/media/`, pure helpers in `utils/audioWaveform.ts`, `utils/mediaTransport.ts`, `utils/audioAnalysisDisplay.ts`):

- Playback goes through an `<audio>` / `<video>` element, not Web Audio. `AudioWaveformEditor` renders a hidden `<audio>` with the same src and shows its native controls when decoding fails.
- Loop wrap and the stop at the end of "play selection" are evaluated on every animation frame, on `timeupdate` and by a timer armed for `(target - currentTime) / playbackRate`. The timer is re-armed on play, seek, rate and loop changes and cleared on pause and unmount. The timer and `timeupdate` keep both working in a hidden tab, where rAF is suspended.
- Precision in the foreground: up to one animation frame, plus the output latency. A loop wrap is a seek, so it leaves a short gap. The previous Web Audio path stopped and looped sample-exactly.
- Keys are handled inside a `data-media-player` root (`WaveformTimeline` by itself, or `MediaPlayerScope` around timeline, `TransportBar` and lanes). Keys the player acts on are prevented and stopped. ArrowLeft/Right, Home, End and Space that it does not act on are only stopped, so a select, a range input or the native controls keep their default but window handlers (gallery item navigation) never see them.
- In the panel editor, Space, Home/End, Left/Right, I/O and +/- are now active, and L toggles the selection loop. Esc is not bound there because the panels have no "no selection" state. Dragging in the ruler scrubs the cursor live; a release no longer has to come first.
- Spectrogram size caps and server peak bucket caps come from `GET /schema/media-analysis-defaults` (`getMediaAnalysisDefaults()`), passed in as props and options. For the full-span view, `SpectrogramLane` requests exactly the schema defaults, which is the only rendering the backend keeps on disk, and lets CSS stretch the image to the lane. Zoomed views request the lane's device-pixel size within the limits. The frequency axis is drawn from the defaults that were sent, with a null `spectrogram_max_freq` drawn as the Nyquist frequency.

## 4. Gallery integration and range transfer (P3)

- Audio detail: full `AudioPlayer` (waveform + spectrogram + loudness lanes, analysis summary, declared bpm/key/plan from the parameters), selection and loop.
- Send menu (whole item or the current selection / point), filtered by the loaded model's capabilities:
  - aud2aud cover (whole), repaint range (ACE-Step `repaint_start/end`; MiniMax Music 3 `rerender` range or `regenerate` point; ACE Music `rerender` range or `retake` point) — always the full gallery file plus range parameters;
  - outpaint audio: ACE-Step keeps the selection as `input_trim_start/end_sec`; ACE Music / Music 3 `extend_forward` (whole);
  - txt2img parameters (with lyrics), Studio (with in/out points), download.
- Transfer store: one pending-media record per target (`{kind, url, galleryId, range | point, intent, params}`) in IndexedDB, delivered by event and read again on panel mount, applied after the receiver's own reset. Fixes the lost audio / reference-video sends. Lyrics travel with audio sends.
- Gallery fixes in scope: player keys/touch take precedence over item navigation; post-edit and bake-download only for images; `studio_render` in the type filter; numeric metadata parsed from the string fields.

## 5. Video player (P4)

`VideoPlayer`: transport with frame stepping, timecode + frame readout, playback rate, volume, loop range and I/O points; filmstrip lane (frame grabber, cached), hover frame preview, the audio waveform lane from the P1 peaks of the extracted audio track; capture frame (existing) at the exact frame. Send selection to video inpaint (`regenerate_start/end_frame`, snapped to the model's latent groups by the receiver), video outpaint (`input_trim_*_frames`), reference video, Studio (in/out).

## 6. Consistency (P5)

- Panel result areas, `FloatingGallery` and `ImageViewer` use the compact players (feed entries carry the gallery id so the compact player can open the gallery detail and offer send).
- `AudioWaveformEditor` becomes a thin wrapper over `WaveformTimeline` + `clientPeaksSource` + transport with its props and contract tests unchanged.
- Studio audio clips draw real peaks (server source for gallery-backed clips) instead of the CSS placeholder.

## 7. Verification

Per phase: backend tests on synthetic signals and the endpoint contract; frontend contract tests for the pure helpers (transport loop logic, selection mapping to each target's parameters, transfer store apply-after-reset); `npm run verify`; an API check of the endpoints on a real gallery song; the owner's browser check of the UI.
