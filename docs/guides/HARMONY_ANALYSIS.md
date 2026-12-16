# Harmony analysis (keys and chords over time)

Estimates local keys and chords along an audio file's beats, and shows them as a lane under the media timeline with a
larger "now" display following playback. Numpy/scipy only; no model, no extra dependency. Everything here is an
estimate meant as a working aid, not a transcription.

- Backend: `backend/utils/harmony.py` (analysis), `backend/api/media_analysis_routes.py` (endpoints and cache).
- API contract: `openapi.yaml`, `GET /images/{image_id}/audio/harmony`, `POST /audio/harmony`,
  `GET /audio/harmony/{digest}`, schemas `AudioHarmony*` (field meanings live there).
- Frontend: `frontend/src/components/media/HarmonyLane.tsx`, `HarmonyNow.tsx`, `useAudioHarmony.ts`,
  `frontend/src/utils/audioHarmonyDisplay.ts`; wired into `AudioPlayer.tsx` (gallery) and
  `components/common/AudioWaveformEditor.tsx` (Img2Img / Outpaint audio inputs).
- Tests: `backend/tests/harmony_test.py`. Evaluation: `tools/harmony_eval.py`.

## Pipeline

All of it runs in `harmony.analyze(mono)` on a mono signal resampled to 22.05 kHz.

### 1. Note saliences (the Chordino approach)

1. STFT, 8192-sample Hann window, hop 1024 (46 ms), centred frames, computed in chunks of 128 frames.
2. Each FFT bin is spread onto a tenth-of-a-semitone grid (MIDI 20.5-108.5) with a triangle as wide as the coarser of
   the two grids (`_fine_map`; low FFT bins are wider than a tenth of a semitone).
3. Tuning: the fine spectrum is summed over all frames and folded over the 88 notes; the tenth of a semitone where it
   peaks is the song's offset (`tuning_semitones`, null for silence). Bin `10 n + 5` sits on note `n`.
4. Semitone spectrum: a triangle of +-half a semitone around each tuned note (`_semitone_map`). The first pass only
   accumulates the tuning profile; a second STFT pass maps straight to 88 values per frame, so memory stays at 88
   floats per frame for long files.
5. Whitening over +-1 octave: subtract the running mean, divide by the running deviation (cumulative sums), keep the
   positive part.
6. Non-negative least squares per loud frame against a dictionary of 88 notes, each with 20 partials decaying by
   0.7 per partial, placed on the nearest semitone (`_note_dictionary`). The result is a salience per note per frame.
7. Treble and bass chroma: note saliences folded to pitch classes with raised-cosine register weights, treble MIDI
   40-88, bass MIDI 28-55.

### 2. Beats

Positive log-band (40 bands, 40 Hz-10 kHz) spectral flux every 256 samples, local mean removed; the tempo is the
autocorrelation peak weighted by a log-Gaussian (one octave) around 120 BPM; beats come from Ellis's dynamic
programme (tightness 100). Silence gives no beats; a clip too short to hold two periods gets a 0.5 s grid. The tracker
often picks half the written tempo (a 180 BPM song reads 90.7 BPM); chords are decided per beat, so that halves the
time resolution rather than breaking anything.

**Bar lines** (`bar_positions`, output `downbeats` and `beats_per_bar`): a Viterbi path over states (beats per bar
2, 3 or 4, position in the bar). Evidence of a bar line at a beat: the harmonic change there (1 - cosine of the
2 beats after against the 2 before) in the treble chroma, the same in the bass chroma (weight 1.0), and the
strongest low-register (A0-G♯2) onset within 50 ms (weight 0.5), each standardised over the song. The bar line state
scores the evidence at weight 1, the half bar of 4 at 0.4, other beats at -0.3; changing the beats per bar at a bar
line costs 3, cutting a bar short 4, and 4 beats start with a bias (2: -0.3, 3: -0.1). Measured against the bar
lines of the bench's scores (within a quarter beat): development half recall 84.1 %, precision 76.2 % (generated
songs alone 69.7 % / 62.5 %); held-out half 76.7 % / 68.0 %. A 6/8 song tracked at the dotted quarter reads as 2.
Scaling the chord change penalty by bar position (0.5-0.75 on a bar line, 1.25-2.0 elsewhere) moved root, majmin and
category by under one point either way on both halves, so the chord path does not use the bar lines.

### 3. Local keys

Per beat, the treble chroma summed over a 16-beat window is correlated with the 24 Albrecht & Shanahan key profiles.
A second pass adds the chords: after the chord path (section 4), each beat's chord adds `KEY_CHORD_WEIGHT` (0.5)
times its degree weight to every key that holds it (`chord_key_evidence`; Ⅰ 1.0, Ⅴ 0.9, Ⅳ 0.8, Ⅵ and Ⅱ 0.6, Ⅲ 0.4,
Ⅶ 0.3 in major; ⅰ 1.0, Ⅴ 0.9, ⅳ 0.8, Ⅵ 0.6, Ⅲ and Ⅶ 0.5, ⅱ 0.4, ⅶ 0.3 in minor), averaged over the same window.
A minor key holds a chord when its natural minor scale does, or when it is Ⅴ, Ⅴ7, ⅶ° or ⅶ°7 on the raised seventh
(`_in_key`); counting its natural, harmonic and melodic forms together let it hold more chords than a major key and
pulled C major progressions to A minor. A Viterbi path with a switch penalty of 9.0 (correlation units) gives the key
per beat, merged into segments.

**Modes** (`segment_mode`, `modal_keys`): a whole key segment reads as Dorian or Phrygian (minor third) or Lydian or
Mixolydian (major third) when, in its summed treble chroma, the mode's characteristic tone outweighs the tone it
replaces by more than `MODE_RATIO` (2.0): Dorian ♮6 over ♭6, Phrygian ♭2 over 2, Lydian ♯4 over 4, Mixolydian ♭7 over
7. The key index then becomes 24 + 12 x (Dorian, Phrygian, Lydian, Mixolydian) + tonic; `key_mode`, `is_minor`,
`key_scale` and `key_name` read it, and degrees, functions, chord scales, spelling and the chord bonus use the mode's
scale. A segment keeps its tonic: only the mode is read, never a different tonic. A mode used only in places stays a
major or minor key whose chords are borrowed from that mode (section 6), which is how most songs use one (a Phrygian
riff or Ⅰm ♭Ⅱ ♭Ⅲ ♭Ⅱ in a minor-key song, Dorian Ⅰm Ⅱm ♭Ⅲ Ⅱm).

On the bench, the generated corpus gained 8 modal songs (2 each of Dorian, Phrygian, Lydian, Mixolydian; synthetic and
generated). Mode agreement on the development half went from 0.678 (major / minor only) to 0.784, with no major or
minor answer read as a mode; on the held-out half it was unchanged (0.526) because every modal song there got the
wrong tonic. The tonic is the limit: a modal song mostly reads as its parent major key (E Phrygian as C major,
D Mixolydian as G major). Tried and dropped:

- Section-level modes (a Viterbi path over the key's modes on 16-beat windows, switch penalty 5 / 10 / 20): mode
  agreement 0.714 / 0.733 / 0.757, major or minor answers read as a mode on 8.6 / 6.3 / 4.3 % of beats.
- Re-picking the tonic among the collection's degrees by emphasis (chord duration, bar-line and phrase starts, first
  and last chord), switching when the best degree beats the current tonic by 1.0-1.6 x: at most one more of 8 modal
  development songs right, while major / minor songs right fell from 17 / 20 to 11-14 / 20 (Ⅳ-first and Ⅴ-ending pop
  songs took Ⅳ or Ⅴ as the tonic).

### 4. Chords

**Candidates** (`candidates()`, 1,608 of them): 12 roots x 21 qualities x a bass. The bass is each chord tone
(root position or an inversion) or, for the qualities marked `outside_bass`, each pitch outside the chord (a slash
chord). Qualities and their priors (score units):

| Quality | Intervals | Prior | | Quality | Intervals | Prior |
|---|---|---|---|---|---|---|
| maj | 0 4 7 | 0 | | dim | 0 3 6 | -0.04 |
| min | 0 3 7 | 0 | | hdim7 (m7(♭5)) | 0 3 6 10 | -0.04 |
| dom7 | 0 4 7 10 | -0.02 | | dim7 | 0 3 6 9 | -0.04 |
| maj7 | 0 4 7 11 | -0.02 | | aug | 0 4 8 | -0.04 |
| min7 | 0 3 7 10 | -0.02 | | aug7 | 0 4 8 10 | -0.05 |
| maj6 / min6 | 0 4/3 7 9 | -0.05 | | augmaj7 | 0 4 8 11 | -0.06 |
| minmaj7 | 0 3 7 11 | -0.05 | | quartal | 0 5 10 | -0.08 |
| power (5) | 0 7 | -0.25 | | quartal4 | 0 5 10 3 | -0.09 |
| sus4 / 7sus4 | 0 5 7 (10) | -0.06 | | blackadder | 0 2 6 10 | -0.08 |
| sus2 | 0 2 7 | -0.08 | | | | |

**Score per beat and candidate** (`chord_path`):

```
cos(treble/max(treble) + BASS_IN_CHORD * bass/max(bass), template)   # chord tones 1.0, a perfect fifth 0.8
+ BASS_WEIGHT * bass[candidate bass]/max(bass)
+ prior - INVERSION_PENALTY (bass is not the root) - OUTSIDE_BASS_PENALTY (bass outside the chord)
```

plus a "no chord" column that wins only on silent beats (45 dB under the loudest frame, or no treble energy). A
Viterbi path with a change penalty of 0.6 smooths the per-beat choice; runs of one candidate become chord segments.
The final path runs on half beats (`CHORD_SUBDIVISION` 2; keys and bar lines stay per beat): the beat tracker often
takes half the written tempo, and songs that change chord every written beat then put two chords in one tracked
beat.

| Chord grid / change penalty (development half, time-weighted) | explainer videos root / majmin | all root / majmin |
|---|---|---|
| beats, 0.6 | 0.745 / 0.665 | 0.827 / 0.743 |
| beats, 0.5 / 0.45 / 0.3 | 0.785 / 0.697, 0.794 / 0.697, 0.799 / 0.684 | 0.832 / 0.744, 0.833 / 0.741, 0.828 / 0.716 |
| half beats, 0.6 (kept) | 0.780 / 0.706 | 0.835 / 0.744 |
| half beats, 0.45 / 0.3 / 0.75 / 0.9 | 0.777 / 0.694, 0.767 / 0.655, 0.763 / 0.696, 0.738 / 0.678 | 0.823 / 0.729, 0.804 / 0.693, 0.837 / 0.751, 0.836 / 0.761 |

Held-out half, beats 0.6 -> half beats 0.6: explainer videos 0.660 / 0.586 -> 0.724 / 0.635, all 0.829 / 0.762 ->
0.853 / 0.781 (beats 0.45: 0.704 / 0.603 and 0.825 / 0.757).

The path runs twice. After the second key pass (section 3), each candidate gets `key_chord_bonus` in the beat's key:
`KEY_DIATONIC_BONUS` (0.15) when the key holds it, `KEY_FUNCTIONAL_BONUS` (0.15) when `utils/harmony_function.py`
reads it as borrowed, a secondary dominant or leading-tone chord, or Neapolitan, nothing for other chromatic chords.
The same classifier names the functions on the result, so the bonus and the display agree on what counts as
borrowed or applied.

| Bonus (diatonic / functional), development half | root | majmin | category | outside recall / precision |
|---|---|---|---|---|
| none | 0.825 | 0.754 | 0.863 | 0.481 / 0.460 |
| 0.03 / 0, 0.06 / 0, 0.1 / 0 | 0.829-0.830 | 0.763-0.768 | 0.873-0.879 | 0.315-0.419 / 0.500-0.522 |
| 0.03 / 0.015, 0.06 / 0.03, 0.1 / 0.05 | 0.829-0.833 | 0.767-0.770 | 0.877-0.880 | 0.390-0.434 / 0.515-0.536 |
| 0.03 / 0.03, 0.06 / 0.06, 0.1 / 0.1 | 0.827-0.832 | 0.757-0.759 | 0.865-0.869 | 0.472-0.482 / 0.468-0.492 |
| 0.15 / 0.15 | 0.833 | 0.759 | 0.870 | 0.485 / 0.499 |
| 0.15 / 0.15, applied dominants only as major triads and dominant 7ths (kept) | 0.840 | 0.765 | 0.875 | 0.480 / 0.526 |

A diatonic bonus alone gains the most majmin but loses up to a third of the borrowed and applied chords; equal
bonuses keep them. Counting an augmented 7th as an applied dominant turned the synthetic `Caug` into `Caug7` (the
plain augmented triad gets no bonus), so only major triads and dominant 7ths count. Held-out half, none -> kept:
root 0.812 -> 0.819, majmin 0.742 -> 0.755, sevenths 0.476 -> 0.490, category 0.862 -> 0.891, outside recall /
precision 0.527 / 0.456 -> 0.512 / 0.543.

**Post-processing** (`describe`), in order:

1. A chord without a third that is not in root position is renamed on its bass first (`Dsus4/G` -> `Gsus2`), when
   the notes over the bass form a chord (`tertian` with `open_fifth`: 7sus4 / sus4 / sus2 / power, or a tertian
   chord). Its third is read only after this, on the right root.
2. A chord without a third (power, sus4, sus2, 7sus4) becomes the triad (or seventh) with its stronger third when the
   span holds a third at `OPEN_THIRD_LEVEL` (0.3) of its chord-tone level, or, for a sus chord, when its suspended
   tone sounds (at `PERSIST_LEVEL` 0.5 of the beat's strongest other chord tone) in fewer than `SUS_PERSISTENCE`
   (75 %) of the chord's beats: a melody's passing note, not a suspension.
3. A slash chord (outside bass, not augmented) is renamed on its bass when the notes over the bass form a tertian
   chord (a third and a seventh or sixth, the sixth only with a perfect fifth). The slash form stays in
   `upper_structure`. This is what names rootless voicings (`Esus4(♭9)/G` -> `G7(9,13)`).
4. An inversion is renamed on its bass when that reading needs fewer tensions than the inversion's tension count plus
   `INVERSION_COMPLEXITY` (0.5): `Em(♭9,11)/G` -> `G7(9,13)`, while `Cmaj7/E` stays (not `Em(♭13)`).
5. Tensions: pitch classes outside the chord (and not its bass) whose mean treble level over the span reaches
   `TENSION_LEVEL` (0.5) of the strongest chord tone, at a tension interval (1, 2, 3, 5, 6, 8, 9 semitones).

### 5. Naming, chord scale, spelling

- `tension_name`: ♯9 only over a major third (a minor third over a chord without one is ♭3); without a perfect fifth
  6 semitones is ♭5 on a dominant 7th and ♯11 otherwise, 8 semitones is ♯5 over a major third and ♭13 otherwise; on a
  chord without a seventh, 9 semitones is 6 and 2 is add9 (6 plus 9 on a triad gives `6(9)`).
- `reading`: names any pitch set on a given root (used for slash chords, Blackadder and quartal readings), e.g.
  `D7(9,♯11) no3`, `C6(9,♯11) no3`.
- Blackadder: an augmented triad a whole tone above the bass, also an aug7 with its seventh in the bass; labelled
  `Eaug/D`, read `D7(9,♯11) no3`.
- `chord_scale`: the key's mode on the root when every chord tone is in the key (a minor key also offers its raised
  seventh, giving harmonic-minor modes); a non-diatonic dominant gets Mixolydian, Mixolydian ♭9 ♭13 toward a minor
  target or in a minor key, Lydian dominant on IV or ♭VII; other chords their quality's default scale.
- `available_tensions`: scale tones that are not chord tones and not a minor 9th above one; on a dominant 7th only
  the third guards, so ♭9 and ♭13 stay available.
- Spelling: diatonic roots and basses take the key's letters; non-diatonic ones take the letter of their degree as
  `roman()` numbers it (major ♭II ♭III ♯IV ♭VI ♭VII; minor ♭II ♮III ♯IV ♮VI ♮VII). A dominant 7th resolving down
  a fifth is spelled from its target's letter, a diminished chord resolving up a half step as the target's leading
  tone. Chord tones are spelled by letter steps from the root; past a double accidental the plainest name is used.
- `function`: roman numeral in the local key; a dominant 7th resolving down a fifth to a diatonic non-tonic root is
  `V7/x`, with `x` lower case when the target's diatonic triad is minor or diminished.
- Symmetric chords (`_symmetric_root`): a diminished 7th has four equal roots and an augmented triad three. The root
  is picked by weight: it resolves to the next chord (a leading tone up a half step: 2, a dominant down a fifth: 2),
  it is shared with the previous or next chord (1.5), it is the bass (1), plus 0.25 per tone the key's scale spells
  that way (a minor key counts its leading tone). The inversion rule (step 4 above) is skipped for them, or it
  would put the root back on the bass.

### 6. Functions (`utils/harmony_function.py`)

Every chord except quartal and Blackadder chords gets, in its local key:

- `degree`: the degree name, counted against the tonic's major scale in both modes (♭Ⅲ, ♭Ⅵ, ♭Ⅶ in minor), the
  numeral from the root's letter and the accidental from its spelling (♯Ⅳ for F♯, ♭Ⅴ for G♭ in C), plus the chord
  suffix: `Ⅳm`, `Ⅱ7`, `♭Ⅵ`, `Ⅶm7(♭5)`.
- `category`, first match wins:

  | Category | Rule | Label |
  |---|---|---|
  | diatonic | every tone in the key's scale (a minor key: natural or harmonic, so Ⅴ and ⅶ° on the raised 7th; a mode: its scale) | the degree; a diatonic dominant 7th resolving down a fifth off the tonic is `Ⅴ7/x` (♭Ⅶ7 -> ♭Ⅲ in minor) |
  | secondary_dominant (resolving) | major triad, dominant 7th or aug7 a fifth above a major or minor scale degree other than the tonic (a minor key's Ⅴ counts as major), followed by that degree; the following chord's third names the target | `Ⅴ7/Ⅴ` (Doppeldominante), `Ⅴ7/Ⅵm` |
  | tritone_substitute | dominant 7th followed by a chord a half step down | `subⅤ7/Ⅰ`; ♭Ⅵ7 -> Ⅴ also carries `also: augmented sixth (German)` |
  | neapolitan | major triad on ♭Ⅱ followed by the dominant (Ⅴ, Ⅴ7, Ⅴ7sus4, or ⅶ°(7)/Ⅴ), or by a cadential 6/4 (tonic triad over its fifth) and then the dominant | `N` |
  | modal_mixture | every tone in a parallel scale, the closest first (`PARALLEL`): major key Mixolydian (♭Ⅶ, Ⅴm), Lydian (an unresolved Ⅱ), natural or harmonic minor (Ⅳm, ♭Ⅵ, ♭Ⅲ; `moll_dur` when only the minor sixth is borrowed: Ⅳm, Ⅱm7(♭5), Ⅶdim7), Phrygian; minor key Dorian (♮6: Ⅱm, Ⅳ), Phrygian (♭Ⅱ returning to the tonic, rock's i ♭Ⅱ i), major (Picardy Ⅰ); modes the parallel major and minor first | the degree, `borrowed_from` |
  | secondary_dominant (unresolved) | as above without the resolution | |
  | secondary_leading_tone | diminished, dim7 or m7(♭5) a half step under a major or minor scale degree, followed by it (or last) | `Ⅶ°7/Ⅱm` |
  | chromatic | none of these | the degree |

  So the tonic major in a minor key is `Ⅴ/Ⅳm` when it moves to Ⅳm and a borrowed (Picardy) tonic when it ends a
  phrase. After classifying, a minor or half-diminished chord a fourth under a non-diatonic secondary dominant
  becomes its `related_two` (`Ⅴm7 Ⅰ7` in major: `Ⅱm7/Ⅳ Ⅴ7/Ⅳ`; the parallel-key fields are dropped); a diatonic
  one keeps its category and gains the reading in parentheses (`Ⅲm7 (Ⅱm7/Ⅱm)` before Ⅵ7). Chords marked
  `special` (quartal, Blackadder, including an augmented triad read as Blackadder over its bass) get no function.
- `pivot` (`_pivots`): at each key change, among the chords within `PIVOT_WINDOW_BEATS` (8) beats of it, the last
  chord before the first one only the new key holds, when both keys hold it as a diatonic chord and no chord only
  the old key holds follows it. It gets both readings with its tensions; a symmetric chord is respelled for each
  key (the old key without its resolution into the new one): `Bdim7` in C minor = `G♯dim7/B` in A minor.

## API and cache

- `GET /images/{image_id}/audio/harmony`: the item's audio through `_open_source` (libsndfile, else ffmpeg).
- `POST /audio/harmony`: an upload (multipart `audio`) for panel inputs that are not gallery rows. The bytes go to
  `cache/media_analysis/uploads/` (outside the digest directories, so they never count against the cache budget) and
  are deleted afterwards; files a stopped process left there are swept after an hour. Undecodable uploads are 400.
- `GET /audio/harmony/{digest}`: the cached result by SHA-256; the frontend asks this first so it does not upload a
  file the server already analysed (only where `crypto.subtle` exists, i.e. not on plain-http LAN origins).
- Results are cached as `cache/media_analysis/<sha256>/harmony.<VERSION>.json`, shared by a gallery row and an
  upload of the same bytes, under the media-analysis byte budget and LRU eviction. **Change `harmony.VERSION`
  whenever the output changes**, or old results keep being served.
- First analysis takes about 1-8 s per song on CPU (a 6-minute song about 7 s); cached reads about 20 ms.

## Frontend

- `useAudioHarmony({imageId} | {src} | null)`: gallery items by id; panel inputs by fetching `src` as a blob,
  hashing it, asking `GET /audio/harmony/{digest}`, then uploading. In-memory memo (16 entries) per id/src.
- `HarmonyLane`: receives `{view, width}` from `WaveformTimeline`'s `renderLanes`, like the spectrogram and loudness
  lanes, and maps time with the shared `timeToX`. Key band (16 px, hue by circle-of-fifths position, minor darker)
  over chord blocks (28 px at `lg` and up, 40 px below); "N" is a gap; labels hide under 14 px. A tap selects a chord
  and shows its details in `HarmonyNow`.
- Bar lines (`downbeats`) run through the whole timeline while the harmony lane is on: `WaveformTimeline`'s
  `barLines` draws them on the waveform canvas (under the peaks) with bar numbers at the top of the lanes, every bar
  from 22 px apart and every 4th bar from 5.5 px, and `BarLineLanes` stacks the extra lanes (edit history,
  spectrogram, loudness, harmony) and draws the same lines over all of them. Nothing is drawn while bars sit closer
  than 6 px (`visibleBarLines`). While they are drawn, the ruler ticks every beat (`beatTicks`, left out under 3 px
  apart) and labels each bar line with its time, dropping labels that would overlap; otherwise it keeps fixed time
  steps.
- `HarmonyNow`: current key and scale, current chord, its degree and function (`Ⅱ7 = Ⅴ7/Ⅴ`), a badge for a
  chord outside the key (Borrowed, Secondary dominant, Related Ⅱ, ...), a pivot line at key changes, bass/inversion,
  tensions, next chord and the seconds until it, from `transport.currentTime` (the cursor while stopped in the
  input editor); one row under 520 px width. `chordDetailRows` (details and lane tooltips) adds Category, Also read
  as, Pivot and the Roman numeral.
- Toggles: "Harmony" in the player's lane toggles (default on, stored with the other lanes) and in the input editor
  (`localStorage` key `audio_input_harmony`).

## Measuring changes

1. `backend/tests/harmony_test.py` must pass. Its synthetic progression (16 chords over a 120 BPM click: inversion,
   outside-bass slash, rootless voicings, Blackadder, augmented, diminished 7th, half-diminished, sus4, tensions) must
   stay exactly named; it also pins spelling, available tensions, short clips, silence, tuning and the API.
2. `tools/harmony_eval.py` measures songs written from ABC scores (ACE Music gallery songs with a stored score): every
   0.1 s, the estimated root and quality against the score's chord symbol at that time, after aligning the score to the
   audio (`audio_report.score_alignment`). Measures: `root`, `majmin` (root plus major/minor class, MIREX-style) and
   `sevenths` (maj, min, dom7, maj7, min7 exactly), and the share of beats read as a chord without a third
   (`open_estimated`) against the share the score writes as one (`open_in_score`). `--set NAME=VALUE` /
   `--set prior.<quality>=VALUE` override constants for one run; `--min-fit` leaves out songs whose score barely
   aligns.
3. A score is what a song was written from, not a transcription: songs that leave their score, and failed alignments
   (chord fit under about 0.6), lower the numbers. Compare settings on the same songs, and read the numbers as
   relative.
4. Settings are chosen on a wider bench kept outside the repository (it holds third-party recordings, so it is not
   shipped): 20 songs written as ABC scores in 20 styles (4/4, 3/4 and 6/8; modulations, secondary dominants,
   borrowed chords, diminished and augmented passing chords, sus chords the score really writes), each both rendered
   by an additive synthesizer with exact chord times and generated by ACE Music (aligned to its score), plus 18
   explainer videos whose on-screen chord boxes highlight the sounding chord. Items are split into a development half
   (settings are chosen on it) and a held-out test half (reported only). Most measures are sampled at the estimate's
   beat midpoints; `root_time` and `majmin_time` sample every 0.1 s of the answer instead, which also counts chords
   shorter than a tracked beat. Its extra measures: `open_false` (beats the
   answer gives a chord with a third that read as one without) and `open_recall` (beats of a written sus chord read
   as one on the right root).

Current numbers on all 41 scored gallery songs, sampled every 0.1 s (50,277 samples): root 75.5 %, majmin 63.5 %,
sevenths 46.5 %; chords without a third on 6.6 % of the time against 0.8 % in the scores (whole-beat chords: 73.6 /
62.6 / 44.3 %). Until the half-beat chord grid, `harmony_eval` sampled the estimate's beat midpoints, where half-beat
chords change; numbers from before that are not comparable.

The bench also measures functions: the answer chord's category comes from the same classifier applied to the
score's chord symbol in the score's key. Of beats the answer puts outside the key, `outside_recall` is the share that
get that category; of beats the estimate puts outside the key, `outside_precision` is the share that match the answer.
`modulation_recall` is the share of the answer's key changes with an estimated one within 8 beats, and
`modulation_precision` the reverse.

Keys (development half):

| Setting | key | category | outside recall / precision | modulation recall / precision |
|---|---|---|---|---|
| Chroma profiles only, switch 3 | 0.714 | 0.823 | 0.379 / 0.325 | 0.750 / 0.173 |
| + chords (all three minor forms counted), weight 0.5, switch 3 | 0.793 | 0.850 | 0.355 / 0.397 | |
| same, + dominant -> tonic resolutions 0.5 | 0.755 | 0.844 | 0.308 / 0.360 | |
| chords weight 1.0, resolutions 0.5 / 1.0 (switch 3) | 0.733 / 0.715 | 0.839 / 0.841 | 0.247 / 0.321, 0.250 / 0.330 | |
| chords weight 0.5, switch 4.5 / 6 / 9 / 12 | 0.801 / 0.838 / 0.868 / 0.861 | 0.857-0.867 | 0.399-0.478 / 0.425-0.469 | 0.50 / 0.33 / 0.33 / 0.33 recall, 0.18 / 0.21 / 0.57 / 1.00 precision |
| chords weight 0.5, natural minor plus Ⅴ / ⅶ° (`_in_key`), switch 9 (kept) | 0.902 | 0.863 | 0.481 / 0.460 | 0.333 / 0.571 |

Held-out half, before -> after: key 0.767 -> 0.860, category 0.854 -> 0.862, outside recall / precision 0.537 / 0.442
-> 0.527 / 0.456, modulation recall / precision 0.625 / 0.278 -> 0.375 / 0.750; root and majmin unchanged.

Resolutions were dropped: applied dominants resolving to their targets pulled the key toward those targets. A higher
switch penalty removes spurious key changes; the ones it misses are changes between relative keys (A minor and C
major sections, C minor and E♭ major), which hold the same notes.

### What was tried

Development subset: four songs (a band song, a solo piano song, a jazz song, a fast electronic song).

| Setting | Songs | root | majmin | Note |
|---|---|---|---|---|
| First version (no power chord, change penalty 0.3, bass in chroma 0.5) | 3 (no band song) | 0.712 | 0.635 | the band song alone: 0.482 / 0.214, sus readings with the wrong root |
| + power chord (prior -0.01), sus priors -0.06/-0.08, sus re-rooted on the bass | 4 | 0.712 | 0.457 | power chords displaced triads |
| change penalty 0.3, power -0.08 | 4 | 0.716 | 0.534 | |
| change penalty 0.6, power -0.08 | 4 | 0.750 | 0.577 | |
| treble range 36-76 / 33-70 instead of 40-88 (same) | 4 | 0.729 / 0.713 | 0.534 / 0.494 | less melody, but less accompaniment too |
| change penalty 0.6, power -0.15, BASS_IN_CHORD 1.0 | 4 | 0.763 | 0.640 | broke the synthetic inversion, slash and rootless cases |
| same with BASS_IN_CHORD 0.5 | 4 | 0.756 | 0.631 | |
| BASS_WEIGHT 1.0 instead of 0.5 (penalty 0.6, power -0.15) | 4 | 0.731-0.732 | 0.594-0.609 | |

On all 13 songs, BASS_IN_CHORD 1.0 gave 0.719 / 0.561 and 0.5 gave 0.709 / 0.536; 0.5 was kept for the synthetic
cases, the inversion rule (post-processing step 4) then gave 0.719 / 0.544, and the review fixes (spelling, sixth
chords need a fifth, power chords with a third) 0.712 / 0.538.

Chords without a third (on the bench above; development half: 14 synthetic, 14 generated, 13 video items):

| Setting | root | majmin | open_false | open_recall | Note |
|---|---|---|---|---|---|
| Before (power -0.15, power chord turned into a triad at a third of 0.5) | 0.823 | | | | by kind (synthetic / generated / videos): majmin 0.767 / 0.600 / 0.588, open_false 0.115 / 0.187 / 0.231 |
| Re-root on the bass before reading the third (step 1) | 0.823 | 0.672 | 0.157 | 0.485 | `Dsus4/G` had turned into `D/G` |
| + `OPEN_THIRD_LEVEL` 0.5, `SUS_PERSISTENCE` 0.5 | 0.823 | 0.701 | 0.114 | 0.368 | |
| + `OPEN_THIRD_LEVEL` 0.3, `SUS_PERSISTENCE` 0.75 | 0.823 | 0.731 | 0.074 | 0.324 | remaining misreads were power chords |
| same with `OPEN_THIRD_LEVEL` 0.15 | 0.823 | 0.733 | 0.071 | 0.265 | not taken: written sus chords lost |
| + power prior -0.25 (kept; -0.35 and -0.5 gave the same) | 0.825 | 0.754 | 0.046 | 0.353 | videos alone: majmin 0.727, open_false 0.055 |

Held-out half (6 synthetic, 6 generated, 5 video items), before -> after: root 0.816 -> 0.815, majmin 0.680 -> 0.742,
sevenths 0.433 -> 0.476, open_false 0.125 -> 0.042. A power prior of -0.25 means a third that sounds at all now wins
over the power chord; a guitar power chord over a bass or melody that implies a third reads as that triad.

## Known weaknesses and improvement ideas

Roughly in order of expected gain:

1. **Melody notes read as harmony.** The vocal (or lead) line reaches the treble chroma. Sus chords from passing
   melody notes are now mostly caught by `SUS_PERSISTENCE`, but melody notes still produce false tensions and add
   chords. Options: subtract the predominant melody
   (a YIN track, `utils/pitch_track.py`, works on one line; on a mix it needs a salience-based melody estimate from
   the NNLS note saliences: the strongest note above the accompaniment register per frame), or weight notes by
   duration (melody notes change faster than the chord).
2. **Uniform transitions.** Every chord change costs the same. A bar-level change prior was measured without effect
   (section 2), and the key enters only as a per-beat bonus (section 4). Transition bonuses for resolutions (a
   dominant down a fifth, a tritone substitute down a half step, a diminished chord up a half step) are untested.
3. **Template weights and priors are hand-set.** A labelled set at scale is available inside SushiUI: ACE Music
   writes songs that follow an ABC score with chord symbols (a song follows its score's chords closely when its chord
   fit is high). Generating many scored songs across styles and fitting chord templates, priors and the bass weight
   to them (keeping the synthetic test exact) is the most direct route to better numbers; filter by chord fit.
4. **Tension detection** uses one level threshold over the whole span. Sustained tensions and passing melody notes
   are not told apart; a tension that lasts most of the span (frame-level persistence) would be a better test.
5. **Keys** are major/minor only. Modal music (Dorian, Mixolydian) reads as the relative major/minor, which then
   colours spelling, functions and chord scales. The 16-beat window lags a key change by a few beats. A section in
   the relative key (C major inside A minor) is usually not separated: the two keys hold the same notes, and only the
   tonic's emphasis (cadences, phrase ends, bass) tells them apart, which nothing measures yet.
6. **Beat level.** Half-tempo tracking halves chord-time resolution in fast songs; chords that change mid-beat are
   smeared by the 0.37 s STFT window. A shorter treble window or onset-aligned sub-beat segmentation would help.
7. **Symmetric chords** (dim7, aug) take their root from the bass or the next chord's resolution; elsewhere the
   choice is arbitrary among the enharmonic roots.
8. **"N" (no chord)** is decided by level only; drum-only or noise passages get a chord.
9. **Evaluation set.** All measured songs come from one generator; a set of real recordings with reference chord
   annotations (license permitting) would show how far the numbers carry over.
