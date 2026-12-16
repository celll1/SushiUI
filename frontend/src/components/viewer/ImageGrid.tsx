"use client";

/**
 * ImageGrid - Gallery view with filters and pagination
 *
 * Performance optimizations:
 * - GalleryFilter and ImageList are memoized components
 * - All callbacks are wrapped with useCallback to prevent filter re-renders
 * - Computed values (tagSuggestions, filteredImages) use useMemo
 * - Loading state is handled within ImageList to avoid full re-render
 */

import { colorFlattenWasApplied, vaeDriftCorrectionWasApplied, inpaintFillWasApplied, generationCompileWasApplied, inLoopFlattenWasApplied, regionalPromptWasApplied, regionalEffectiveMethod, seamStructureWasApplied, boundaryRelaxationWasApplied, outpaintReferenceWasApplied, outpaintReferenceCaptureCount, outpaintCommitFrontWasApplied, outpaintResamplingWasApplied, outpaintResamplingVisits, outpaintContinuityWasApplied, outpaintUnpinnedPreviewWasApplied, outpaintReconciliationWasApplied, outpaintEffectivePreserveMode } from "@/utils/postprocessingMetadata";
import { useEffect, useState, useCallback, useMemo, useRef } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { GALLERY_IMAGE_QUERY, galleryIdOf } from "@/utils/galleryLink";
import { SlidersHorizontal, X, Info, ArrowLeft, Download, Maximize, Trash2 } from "lucide-react";
import { irisDepthDownloadUrl, getImages, getImage, getImageByHash, deleteImage, GeneratedImage, ImageFilters } from "@/utils/api";
import Card from "../common/Card";
import Button from "../common/Button";
import GalleryFilter from "./GalleryFilter";
import ImageList from "./ImageList";
import { saveTempImage } from "@/utils/tempImageStorage";
import { sendBase64ImageToImg2Img, sendBase64ImageToImg2Vid, sendImageToImg2Vid, sendVideoToOutpaint, sendVideoToInpaint, sendVideoToReference, sendAudioToOutpaint, sendAudioToImg2Img } from "@/utils/sendHelpers";
import PostEditControls from "../common/PostEditControls";
import { PostEditState, NEUTRAL_POST_EDIT, isNeutral, applyPostEdit, buildFilterString, editedFilename } from "@/utils/postEdit";
import { usePostEditPreview } from "@/hooks/usePostEditPreview";
import { queueStudioTransfer } from "../studio/studioTransfer";
import { useStartup } from "@/contexts/StartupContext";
import { mossImageOptionsFromMetadata } from "@/utils/mossImageOptions";
import ImageViewer from "../common/ImageViewer";
import PartitionImage from "../common/PartitionImage";
import { AceMusicAttribution } from "../generation/AceMusicAudioControls";
import AudioPlayer, { type AudioPlayerSendContext, type AudioSendContextStore, createAudioSendContextStore, useAudioSendContext } from "../media/AudioPlayer";
import AudioSendMenu, { type AudioSendMenuProps } from "../media/AudioSendMenu";
import VideoPlayer, { type VideoPlayerSendContext, type VideoSendContextStore, createVideoSendContextStore, useVideoSendContext } from "../media/VideoPlayer";
import VideoSendMenu, { type VideoSendMenuProps } from "../media/VideoSendMenu";
import { type AudioSendTarget, type VideoSendTarget, applyGallerySendBoxes, audioSendTargets, buildAudioSend, buildVideoSend, galleryMediaKind, galleryMediaNumber, inpaintClipPlan, txt2imgAudioParams, videoFrameCount, videoSendTargets } from "@/utils/mediaSendTargets";
import type { ArchCapabilities } from "@/utils/api";
import { deliverPendingMedia } from "@/utils/mediaTransfer";
import { hostNavigationYields, normalizeFrameRate } from "@/utils/mediaTransport";

// Numeric gallery metadata arrives as strings from GeneratedImage.to_dict.
function formatMetaNumber(image: GeneratedImage, key: string, maxDigits: number, unit = ""): string {
  const value = galleryMediaNumber(image, key);
  return value == null ? "—" : `${Number(value.toFixed(maxDigits))}${unit}`;
}

// Below lg the area scrolls between the top button row and the in-flow bottom bar. lg: the player fills the
// area between 40 px gutters that hold the previous/next buttons.
const MEDIA_AREA_CLASS = "absolute inset-0 touch-pan-y overflow-y-auto overflow-x-hidden p-3 lg:px-10 lg:py-3";
const MEDIA_PLAYER_BOX_CLASS = "mx-auto w-full max-w-5xl lg:h-full lg:max-w-none";

const GALLERY_AUDIO_SEND_NOTE ="Every target sends the song. Prompt and Params follow the boxes, Studio included.";

const sendSelectionOf = (context: AudioPlayerSendContext | null) => ({
  range: context?.selection.mode === "range" ? context.selection.range : null,
  point: context?.selection.mode === "point" ? context.selection.point : null,
});

const GALLERY_VIDEO_SEND_NOTE = "Inpaint, outpaint, reference and Studio receive the video and Current frame a captured PNG; Txt2Img receives no media. Prompt and Params follow the boxes.";
const GALLERY_VIDEO_PROXY_NOTE = "The original is a lossless FFV1 file the browser cannot decode: inpaint and outpaint play its H.264 proxy (same frames, lossy encode) and upload the original when generating; Studio playback and frame capture use the proxy; reference video receives the original.";

/** Long text clamped to a few lines with a Show more / Show less toggle when it overflows. */
function ClampedText({ text, className }: { text: string; className?: string }) {
  const [expanded, setExpanded] = useState(false);
  const [overflows, setOverflows] = useState(false);
  const ref = useRef<HTMLParagraphElement | null>(null);
  useEffect(() => setExpanded(false), [text]);
  useEffect(() => {
    const el = ref.current;
    if (el && !expanded) setOverflows(el.scrollHeight > el.clientHeight + 1);
  }, [text, expanded]);
  return (
    <div>
      <p ref={ref} className={`text-gray-100 break-words ${expanded ? "" : "line-clamp-4"} ${className ?? ""}`}>{text}</p>
      {(overflows || expanded) && (
        <button type="button" onClick={() => setExpanded((v) => !v)} className="text-xs text-blue-400 hover:text-blue-300">
          {expanded ? "Show less" : "Show more"}
        </button>
      )}
    </div>
  );
}

/** The range the loaded model's Inpaint would regenerate for sent frames; null when it has no temporal inpaint. */
function inpaintPreviewFor(targets: VideoSendTarget[], caps: ArchCapabilities | null, arch: string | null | undefined, numFrames: number | null) {
  const target = targets.find((t) => t.id === "inpaint_range");
  if (!target?.loadedMatches || !arch || numFrames == null) return undefined;
  return (frames: { start: number; end: number }) => {
    const { params } = inpaintClipPlan(numFrames, caps, arch, frames);
    return { start: params.regenerate_start_frame, end: params.regenerate_end_frame };
  };
}

/** Video send menu outside the player; subscribes to the player's context like GalleryAudioSendMenu. */
function GalleryVideoSendMenu({ store, imageId, onSend, caps, loadedArch, ...menu }: Omit<VideoSendMenuProps, "selection" | "onSend" | "previewInpaint"> & {
  store: VideoSendContextStore;
  imageId: number;
  caps: ArchCapabilities | null;
  loadedArch: string | null | undefined;
  onSend: (target: VideoSendTarget, context: VideoPlayerSendContext | null) => void | Promise<void>;
}) {
  const context = useVideoSendContext(store, imageId);
  return (
    <VideoSendMenu
      {...menu}
      selection={{ range: context?.range ?? null, fps: context?.fps ?? null, numFrames: context?.numFrames ?? null }}
      previewInpaint={inpaintPreviewFor(menu.targets, caps, loadedArch, context?.numFrames ?? null)}
      onSend={(target) => onSend(target, context)}
    />
  );
}

/** Send menu outside the player; subscribes to the player's context so the grid does not re-render on selection. */
function GalleryAudioSendMenu({ store, imageId, onSend, ...menu }: Omit<AudioSendMenuProps, "selection" | "onSend" | "note"> & {
  store: AudioSendContextStore;
  imageId: number;
  onSend: (target: AudioSendTarget, context: AudioPlayerSendContext | null) => void | Promise<void>;
}) {
  const context = useAudioSendContext(store, imageId);
  return <AudioSendMenu {...menu} selection={sendSelectionOf(context)} onSend={(target) => onSend(target, context)} note={GALLERY_AUDIO_SEND_NOTE} />;
}

export default function ImageGrid() {
  const router = useRouter();
  const { generationDefaults, modelInfo, archCapabilities } = useStartup();
  // SenseNova U1.5 flow-matching time-shift default (schema SSOT); 3.0 fallback
  // only covers the window before /schema/generation-defaults answers.
  const timestepShiftDefault = generationDefaults?.txt2img?.timestep_shift ?? 3.0;
  // SenseNova U1.5 second CFG scale default (schema SSOT); 1.0 fallback only
  // covers the window before /schema/generation-defaults answers.
  const imgCfgScaleDefault = generationDefaults?.txt2img?.img_cfg_scale ?? 1.0;
  // SenseNova U1.5 CFG-overshoot clamp default (schema SSOT); "global"
  // fallback only covers the window before /schema/generation-defaults answers.
  const cfgNormDefault = generationDefaults?.txt2img?.cfg_norm ?? "global";
  const [images, setImages] = useState<GeneratedImage[]>([]);
  const [loading, setLoading] = useState(true);
  const [selectedImage, setSelectedImage] = useState<GeneratedImage | null>(null);
  // True while the full detail record (GET /images/{id}) for the currently
  // selected image is still loading -- the grid `images`/`filteredImages`
  // arrays only carry the slim list summary (no parameters/mask_data), so
  // opening a cell shows the summary immediately, then upgrades to the full
  // record moments later. Small/non-blocking: sidebar fields that depend on
  // `parameters` (sampler, LoRA, ControlNet, outpaint params, etc.) simply
  // render once the full record lands.
  const [detailLoading, setDetailLoading] = useState(false);
  // True when the GET /images/{id} fetch for the currently selected image
  // FAILED. Distinct from detailLoading: `selectedImage` is then still the
  // incomplete list summary (no parameters/mask_data). The "Send to" buttons
  // below read `selectedImage.parameters`/mask -- releasing their disabled
  // gate on a failed fetch would let them fire against `{}`, silently
  // dropping steps/cfg_scale/sampler (and, for inpaint, the mask), so this
  // must keep the gate closed the same way detailLoading does.
  const [detailError, setDetailError] = useState(false);
  // Guards against a stale GET /images/{id} response clobbering a newer
  // selection when the user navigates (prev/next/keyboard/swipe) faster than
  // the in-flight fetch resolves.
  const detailRequestRef = useRef(0);
  // Open (or navigate to) a gallery item: show the already-known summary
  // fields immediately, then fetch and swap in the full record. Every place
  // that sets `selectedImage` to an entry from `images`/`filteredImages`
  // (grid click, keyboard/swipe/prev-next navigation, source-image hash
  // lookup) must go through this instead of `setSelectedImage` directly --
  // those arrays only carry the list summary.
  const detailCacheRef = useRef<Map<number, GeneratedImage>>(new Map());
  const detailPrefetchInFlightRef = useRef<Set<number>>(new Set());
  const cacheDetail = useCallback((full: GeneratedImage) => {
    const cache = detailCacheRef.current;
    if (cache.size >= 40 && !cache.has(full.id)) {
      const oldest = cache.keys().next().value;
      if (oldest !== undefined) cache.delete(oldest);
    }
    cache.set(full.id, full);
  }, []);

  const openImageDetail = useCallback((image: GeneratedImage) => {
    const cached = detailCacheRef.current.get(image.id);
    if (cached) {
      ++detailRequestRef.current;
      setSelectedImage(cached);
      setDetailLoading(false);
      setDetailError(false);
      return;
    }
    setSelectedImage(image);
    setDetailLoading(true);
    setDetailError(false);
    const requestId = ++detailRequestRef.current;
    getImage(image.id)
      .then((full: GeneratedImage) => {
        cacheDetail(full);
        if (detailRequestRef.current !== requestId) return; // superseded
        setSelectedImage(full);
      })
      .catch((error) => {
        console.error("[ImageGrid] Failed to load image detail:", error);
        if (detailRequestRef.current === requestId) setDetailError(true);
      })
      .finally(() => {
        if (detailRequestRef.current === requestId) setDetailLoading(false);
      });
  }, [cacheDetail]);
  // `/gallery?image=<id>` (galleryDetailHref) opens that row's detail.
  const searchParams = useSearchParams();
  const linkedImageId = galleryIdOf(searchParams.get(GALLERY_IMAGE_QUERY));
  useEffect(() => {
    if (linkedImageId == null) return;
    const requestId = ++detailRequestRef.current;
    setDetailLoading(true);
    setDetailError(false);
    getImage(linkedImageId)
      .then((full: GeneratedImage) => {
        if (detailRequestRef.current === requestId) setSelectedImage(full);
      })
      .catch((error: any) => {
        if (detailRequestRef.current !== requestId) return;
        console.error("[ImageGrid] Failed to open linked gallery item:", error);
        alert(error?.response?.status === 404
          ? `Gallery item ${linkedImageId} does not exist.`
          : `Gallery item ${linkedImageId} could not be loaded. Check the connection and try again.`);
      })
      .finally(() => {
        if (detailRequestRef.current === requestId) setDetailLoading(false);
      });
  }, [linkedImageId]);
  // A linked row is usually not on the loaded page, so prev/next stay off for it (currentIndex -1).
  const closeDetail = () => {
    setSelectedImage(null);
    setIsDetailOpen(false);
    if (linkedImageId != null) router.replace("/gallery", { scroll: false });
  };
  // Client-side post-edit (brightness/saturation) for the currently selected
  // gallery image. Never sent to the backend; reset to neutral when the
  // selected image changes. Output-folder files are never modified.
  const [postEdit, setPostEdit] = useState<PostEditState>({ ...NEUTRAL_POST_EDIT });
  useEffect(() => {
    setPostEdit({ ...NEUTRAL_POST_EDIT });
  }, [selectedImage?.filename]);
  // Sidebar "Post-edit" section collapse state, persisted across sessions.
  const [postEditCollapsed, setPostEditCollapsed] = useState(true);
  useEffect(() => {
    setPostEditCollapsed(localStorage.getItem("gallery_postedit_collapsed") !== "false");
  }, []);
  const togglePostEditCollapsed = () => {
    setPostEditCollapsed((prev) => {
      localStorage.setItem("gallery_postedit_collapsed", String(!prev));
      return !prev;
    });
  };
  // Full-resolution original -- used for the full-size popup, Download, and
  // as the flatten (Color Flatten post-edit) pixel-pass input. Post-edit
  // intentionally keeps reading the original (not the sized preview below)
  // to avoid stacking two lossy re-encodes (gallery perf redesign Phase 2).
  const selectedImageSrc = selectedImage ? `/outputs/${selectedImage.filename}` : undefined;
  // Color-flatten preview for the selected image (detail + full-size popup).
  // brightness/saturation remain a CSS filter layered on top (below).
  const effectiveSelectedSrc = usePostEditPreview(selectedImageSrc, postEdit.flatten);
  // Sized WebP preview (~1024px long side) for the detail/lightbox <img> --
  // lazy-generated and disk-cached server-side on first request (see
  // GET /images/{id}/preview, backend/api/media_utils.py). Not used for
  // video/audio (no preview endpoint for those) or for the full-size popup/
  // Download (those keep the original above). Gallery perf redesign Phase 2.
  const selectedPreviewSrc = selectedImage ? `/api/v1/images/${selectedImage.id}/preview?w=1024` : undefined;
  // Playback source for the <video> element: prefer preview_filename (a
  // browser-playable H.264 proxy) when set -- selectedImage.filename is then
  // an FFV1-in-mkv master no browser can decode (video_lossless=true rows).
  // Download and reference-video sends keep the master; see sendVideoTarget.
  const videoPlaybackFilename = selectedImage?.preview_filename || selectedImage?.filename;
  const selectedMediaKind = selectedImage ? galleryMediaKind(selectedImage) : null;
  const isSelectedVideo = selectedMediaKind === "video";
  const isSelectedAudio = selectedMediaKind === "audio";
  const isSelectedStill = selectedMediaKind === "image";
  const isSelectedMedia = isSelectedAudio || isSelectedVideo;
  const [sendImage, setSendImage] = useState(true);
  const [sendPrompt, setSendPrompt] = useState(true);
  const [sendParameters, setSendParameters] = useState(true);
  // The audio player's selection and duration, read by the send menus outside it.
  const audioSendStore = useMemo(() => createAudioSendContextStore(), []);
  const audioTargets = useMemo(
    () => (selectedImage && isSelectedAudio
      ? applyGallerySendBoxes(audioSendTargets(selectedImage, modelInfo), { prompt: sendPrompt, params: sendParameters })
      : []),
    [selectedImage, isSelectedAudio, modelInfo, sendPrompt, sendParameters],
  );
  // The video player's selection, frame rate and frame capture, read by the send menus outside it.
  const videoSendStore = useMemo(() => createVideoSendContextStore(), []);
  const videoTargets = useMemo(
    () => (isSelectedVideo ? applyGallerySendBoxes(videoSendTargets(modelInfo, archCapabilities), { prompt: sendPrompt, params: sendParameters }, "video") : []),
    [isSelectedVideo, modelInfo, archCapabilities, sendPrompt, sendParameters],
  );
  const [isFilterOpen, setIsFilterOpen] = useState(false);
  const [deletingImage, setDeletingImage] = useState(false);

  // Swipe gesture detection
  const [touchStart, setTouchStart] = useState<number | null>(null);
  const [touchEnd, setTouchEnd] = useState<number | null>(null);

  const [filterTxt2Img, setFilterTxt2Img] = useState(true);
  const [filterImg2Img, setFilterImg2Img] = useState(true);
  const [filterInpaint, setFilterInpaint] = useState(true);
  const [filterOutpaint, setFilterOutpaint] = useState(true);
  const [filterTxt2Vid, setFilterTxt2Vid] = useState(true);
  const [filterImg2Vid, setFilterImg2Vid] = useState(true);
  // Audio (ACE-Step) results: txt2aud/aud2aud/repaint. Shown by default,
  // consistent with all the other type checkboxes above.
  const [filterAudio, setFilterAudio] = useState(true);
  const [filterUpscale, setFilterUpscale] = useState(true);
  const [filterStudio, setFilterStudio] = useState(true);
  const [dateFrom, setDateFrom] = useState("");
  const [dateTo, setDateTo] = useState("");
  const [widthRange, setWidthRange] = useState<[number, number]>([0, 2048]);
  const [heightRange, setHeightRange] = useState<[number, number]>([0, 2048]);
  // Committed range values (only updated after drag ends)
  const [committedWidthRange, setCommittedWidthRange] = useState<[number, number]>([0, 2048]);
  const [committedHeightRange, setCommittedHeightRange] = useState<[number, number]>([0, 2048]);
  const [tagSearchInput, setTagSearchInput] = useState("");
  const [tagSearchCommitted, setTagSearchCommitted] = useState<string[]>([]);
  const [searchInNegative, setSearchInNegative] = useState(false);
  const [showSuggestions, setShowSuggestions] = useState(false);
  const [selectedSuggestionIndex, setSelectedSuggestionIndex] = useState(-1);
  const [excludeRareTags, setExcludeRareTags] = useState(true);

  // UI states
  const [gridColumns, setGridColumns] = useState(6);
  const [showFullSizeImage, setShowFullSizeImage] = useState(false);
  const [isDetailOpen, setIsDetailOpen] = useState(false);
  // lg and up: the detail fits the viewport, players fill the media area and the sidebar card is the only send menu.
  const [isDesktop, setIsDesktop] = useState(false);
  useEffect(() => {
    if (typeof window === "undefined" || !window.matchMedia) return;
    const mq = window.matchMedia("(min-width: 1024px)");
    const sync = () => setIsDesktop(mq.matches);
    sync();
    mq.addEventListener("change", sync);
    return () => mq.removeEventListener("change", sync);
  }, []);
  // Starting column count for phones and tablets; the Images per Row slider still covers 2-8.
  useEffect(() => {
    if (typeof window === "undefined") return;
    const width = window.innerWidth;
    if (width < 640) setGridColumns((columns) => Math.min(columns, 3));
    else if (width < 1024) setGridColumns((columns) => Math.min(columns, 4));
  }, []);

  // Pagination states
  const [currentPage, setCurrentPage] = useState(1);
  const [totalImages, setTotalImages] = useState(0);
  // Fewer thumbnails per page on narrow/mobile viewports to cut initial WAN transfer.
  const [imagesPerPage] = useState<number>(() =>
    typeof window !== "undefined" && window.innerWidth < 1024 ? 40 : 100
  );

  const loadImages = useCallback(async () => {
    try {
      setLoading(true);

      const types: string[] = [];
      if (filterTxt2Img) types.push("txt2img");
      if (filterImg2Img) types.push("img2img");
      // The one "inpaint" checkbox covers both modalities, the way the outpaint
      // one below covers its three: video temporal inpaint saves as
      // `inpaint_vid`, so omitting it here would hide those results entirely.
      if (filterInpaint) types.push("inpaint", "inpaint_vid");
      // Single "outpaint" checkbox covers all outpaint modalities: image
      // (outpaint), video (outpaint_vid), and audio (outpaint_aud) results
      // all use distinct generation_type values on the backend, so all three
      // must be pushed together or video/audio outpaint results would be
      // hidden the same way the plain "outpaint" omission was.
      if (filterOutpaint) types.push("outpaint", "outpaint_vid", "outpaint_aud");
      if (filterTxt2Vid) types.push("txt2vid");
      // "ref2vid" (start/end-frame video extension) is a distinct
      // generation_type from "img2vid" but has no UI of its own, so it rides
      // the img2vid checkbox the same way inpaint_vid rides "inpaint" above.
      if (filterImg2Vid) types.push("img2vid", "ref2vid");
      // Audio (ACE-Step) generations: txt2aud/aud2aud/repaint, gated by the
      // "Audio" checkbox like every other type above. If every checkbox is
      // off, `types` stays empty and the query remains unfiltered (all types
      // show) -- same "none selected = show everything" behavior as the
      // pre-existing image/video checkboxes.
      if (filterAudio) types.push("txt2aud", "aud2aud", "repaint");
      if (filterUpscale) types.push("upscale");
      if (filterStudio) types.push("studio_render");

      const filters: ImageFilters = {
        skip: (currentPage - 1) * imagesPerPage,
        limit: imagesPerPage,
        generation_types: types.length > 0 ? types.join(",") : undefined,
        date_from: dateFrom || undefined,
        date_to: dateTo || undefined,
        width_min: committedWidthRange[0] > 0 ? committedWidthRange[0] : undefined,
        width_max: committedWidthRange[1] < 2048 ? committedWidthRange[1] : undefined,
        height_min: committedHeightRange[0] > 0 ? committedHeightRange[0] : undefined,
        height_max: committedHeightRange[1] < 2048 ? committedHeightRange[1] : undefined,
      };

      const result = await getImages(filters);
      setImages(result.images);
      setTotalImages(result.total || 0);
    } catch (error) {
      console.error("Failed to load images:", error);
    } finally {
      setLoading(false);
    }
  }, [currentPage, imagesPerPage, filterTxt2Img, filterImg2Img, filterInpaint, filterOutpaint, filterTxt2Vid, filterImg2Vid, filterAudio, filterUpscale, filterStudio, dateFrom, dateTo, committedWidthRange, committedHeightRange]);

  useEffect(() => {
    setCurrentPage(1);
  }, [filterTxt2Img, filterImg2Img, filterInpaint, filterOutpaint, filterTxt2Vid, filterImg2Vid, filterAudio, filterUpscale, filterStudio, dateFrom, dateTo, committedWidthRange, committedHeightRange]);

  useEffect(() => {
    loadImages();
  }, [loadImages]);

  // GET /images/by-hash/{hash} resolves to the OLDEST row sharing that hash
  // when several do. Mirror that here: among the matches on the currently
  // loaded page, prefer the one with the earliest `created_at` rather than
  // just the first one `images` happens to list, so this fast path agrees
  // with the fallback endpoint whenever all matches are on the loaded page.
  // (If matches are split across pages, only the loaded page's rows are
  // visible to this function -- the "oldest of everything" answer still
  // requires the endpoint, which the caller falls back to below.)
  const findImageByHash = (hash: string): GeneratedImage | undefined => {
    return images
      .filter((img) => img.image_hash === hash)
      .reduce<GeneratedImage | undefined>((oldest, candidate) => (
        !oldest || candidate.created_at < oldest.created_at ? candidate : oldest
      ), undefined);
  };

  // Same handler for a gallery row's `source_image_hash` link, a ControlNet
  // reference-image hash, and a `ref_images` hash -- all are "find the row
  // whose image_hash equals this value". Fast path: the currently loaded
  // gallery page (no request). Fallback: GET /images/by-hash/{hash}, which
  // searches every row, not just the loaded page. Only alerts when THAT also
  // 404s.
  //
  // A miss here is expected, not exceptional: ControlNet/reference hashes
  // usually belong to uploaded inputs that were never a gallery row at all,
  // so this alert must not claim the row "was deleted" -- that is only one
  // of two possible, indistinguishable causes from the frontend's side.
  const handleSourceImageClick = (sourceHash: string) => {
    const sourceImage = findImageByHash(sourceHash);
    if (sourceImage) {
      openImageDetail(sourceImage);
      return;
    }
    getImageByHash(sourceHash)
      .then((match) => {
        openImageDetail(match);
      })
      .catch((error: any) => {
        const isNotFound = error?.response?.status === 404;
        if (!isNotFound) {
          console.error("[ImageGrid] getImageByHash failed:", error);
        }
        alert(
          isNotFound
            ? "No gallery row matches this hash. It may be an uploaded input that was never saved to the gallery, or a gallery row that no longer exists."
            : "Could not look up this hash right now. Check the connection and try again."
        );
      });
  };

  const tagSuggestions = useMemo((): string[] => {
    if (!tagSearchInput || tagSearchInput.length < 2) return [];

    const searchLower = tagSearchInput.toLowerCase();
    const tagCount = new Map<string, number>();

    images.forEach((image) => {
      const promptText = searchInNegative ? image.negative_prompt : image.prompt;
      if (!promptText) return;

      // Split by common delimiters (comma, space, etc.)
      const tags = promptText.split(/[,\n]+/).map(t => t.trim()).filter(t => t.length > 0);

      tags.forEach(tag => {
        if (tag.toLowerCase().includes(searchLower)) {
          tagCount.set(tag, (tagCount.get(tag) || 0) + 1);
        }
      });
    });

    // Filter out tags that appear only once if option is enabled
    const filteredTags = Array.from(tagCount.entries())
      .filter(([_, count]) => !excludeRareTags || count > 1)
      .map(([tag, _]) => tag)
      .slice(0, 10); // Limit to 10 suggestions

    return filteredTags;
  }, [tagSearchInput, images, searchInNegative, excludeRareTags]);

  // Client-side tag filtering (only apply committed search) - AND search with exact match - memoized
  const filteredImages = useMemo(() => {
    return images.filter((image) => {
      if (tagSearchCommitted.length === 0) return true;

      const searchField = searchInNegative ? image.negative_prompt : image.prompt;
      if (!searchField) return false;

      // Split tags by comma and trim
      const imageTags = searchField.split(/[,\n]+/).map(t => t.trim().toLowerCase());

      // AND search: all committed tags must exist as exact matches
      return tagSearchCommitted.every(searchTag =>
        imageTags.includes(searchTag.toLowerCase())
      );
    });
  }, [images, tagSearchCommitted, searchInNegative]);

  // Prefetch adjacent prev/next gallery items (w=1024 preview + detail JSON) so
  // swiping or arrow-keying through the detail view is instantaneous over WAN.
  useEffect(() => {
    if (!selectedImage || filteredImages.length === 0) return;
    const idx = filteredImages.findIndex((img) => img.filename === selectedImage.filename);
    if (idx < 0) return;
    const neighbors: GeneratedImage[] = [];
    if (idx > 0) neighbors.push(filteredImages[idx - 1]);
    if (idx + 1 < filteredImages.length) neighbors.push(filteredImages[idx + 1]);
    const preloaded: HTMLImageElement[] = [];
    for (const adj of neighbors) {
      if (galleryMediaKind(adj) === "image") {
        const img = new window.Image();
        img.decoding = "async";
        img.src = `/api/v1/images/${adj.id}/preview?w=1024`;
        preloaded.push(img);
      }
      if (!detailCacheRef.current.has(adj.id) && !detailPrefetchInFlightRef.current.has(adj.id)) {
        detailPrefetchInFlightRef.current.add(adj.id);
        getImage(adj.id)
          .then((full) => cacheDetail(full))
          .catch(() => {})
          .finally(() => detailPrefetchInFlightRef.current.delete(adj.id));
      }
    }
    return () => {
      preloaded.forEach((img) => img.removeAttribute("src"));
    };
  }, [selectedImage, filteredImages, cacheDetail]);

  // Keyboard navigation for pagination and image navigation
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      // Only handle if not in an input field
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) {
        return;
      }
      if (hostNavigationYields(e)) return;

      // If viewing a single image, handle image navigation
      if (selectedImage) {
        const currentIndex = filteredImages.findIndex(img => img.filename === selectedImage.filename);

        if (e.key === 'ArrowLeft' && currentIndex > 0) {
          e.preventDefault();
          openImageDetail(filteredImages[currentIndex - 1]);
        } else if (e.key === 'ArrowRight' && currentIndex >= 0 && currentIndex < filteredImages.length - 1) {
          e.preventDefault();
          openImageDetail(filteredImages[currentIndex + 1]);
        }
      } else {
        // Gallery pagination
        if (e.key === 'ArrowLeft' && currentPage > 1 && !loading) {
          e.preventDefault();
          setCurrentPage(currentPage - 1);
        } else if (e.key === 'ArrowRight' && currentPage * imagesPerPage < totalImages && !loading) {
          e.preventDefault();
          setCurrentPage(currentPage + 1);
        }
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [currentPage, totalImages, loading, imagesPerPage, selectedImage, filteredImages, openImageDetail]);

  const handleTagSearchSubmit = useCallback(() => {
    if (tagSearchInput.trim() && !tagSearchCommitted.includes(tagSearchInput.trim())) {
      setTagSearchCommitted([...tagSearchCommitted, tagSearchInput.trim()]);
      setTagSearchInput("");
    }
    setShowSuggestions(false);
    setSelectedSuggestionIndex(-1);
  }, [tagSearchInput, tagSearchCommitted]);

  const removeTag = useCallback((tagToRemove: string) => {
    setTagSearchCommitted(tagSearchCommitted.filter(tag => tag !== tagToRemove));
  }, [tagSearchCommitted]);

  const clearAllTags = useCallback(() => {
    setTagSearchCommitted([]);
    setTagSearchInput("");
  }, []);

  const handleSuggestionClick = useCallback((suggestion: string) => {
    if (!tagSearchCommitted.includes(suggestion)) {
      setTagSearchCommitted([...tagSearchCommitted, suggestion]);
    }
    setTagSearchInput("");
    setShowSuggestions(false);
    setSelectedSuggestionIndex(-1);
  }, [tagSearchCommitted]);

  const handleTagSearchKeyDown = useCallback((e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Enter') {
      if (selectedSuggestionIndex >= 0 && selectedSuggestionIndex < tagSuggestions.length) {
        handleSuggestionClick(tagSuggestions[selectedSuggestionIndex]);
      } else {
        handleTagSearchSubmit();
      }
      e.preventDefault();
    } else if (e.key === 'Escape') {
      setShowSuggestions(false);
      setSelectedSuggestionIndex(-1);
    } else if (e.key === 'ArrowDown') {
      e.preventDefault();
      setSelectedSuggestionIndex(prev =>
        prev < tagSuggestions.length - 1 ? prev + 1 : prev
      );
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setSelectedSuggestionIndex(prev => prev > 0 ? prev - 1 : -1);
    }
  }, [selectedSuggestionIndex, tagSuggestions, handleSuggestionClick, handleTagSearchSubmit]);

  const handleDownload = async (image: GeneratedImage) => {
    try {
      // Get metadata setting from localStorage
      const includeMetadata = localStorage.getItem('include_metadata_in_downloads') === 'true';

      // Use API endpoint for metadata-aware download
      const downloadUrl = `/api/download/${image.filename}?include_metadata=${includeMetadata}`;

      const response = await fetch(downloadUrl);
      if (!response.ok) {
        throw new Error(`Download failed: ${response.statusText}`);
      }

      let blob = await response.blob();
      let downloadName = image.filename;

      // Bake post-edit adjustments only when non-neutral. Neutral -> original
      // blob unchanged (metadata preserved). Baking re-encodes the PNG and
      // loses embedded metadata (see postEdit.ts).
      if (galleryMediaKind(image) === "image" && !isNeutral(postEdit)) {
        blob = await applyPostEdit(blob, postEdit);
        downloadName = editedFilename(image.filename);
      }

      const url = window.URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = downloadName;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      window.URL.revokeObjectURL(url);
    } catch (error) {
      console.error('Download failed:', error);
      alert('Download failed. Please try again.');
    }
  };

  // Two distinct destructive actions, each named explicitly in its own
  // confirm() so neither can be triggered by mistake or mistaken for the
  // other: deleteFiles=false removes only the DB row (file stays on disk);
  // deleteFiles=true removes the row AND every file it owns.
  const handleDeleteImage = async (image: GeneratedImage, deleteFiles: boolean) => {
    const message = deleteFiles
      ? `Permanently delete "${image.filename}"?\n\nThis removes the gallery record AND the file, its sidecar JSON, thumbnail, and poster/proxy from disk. This cannot be undone.`
      : `Remove "${image.filename}" from the gallery only?\n\nThe file, its sidecar JSON, thumbnail, and poster/proxy will remain on disk untouched. The gallery entry cannot be restored.`;
    if (!window.confirm(message)) return;

    setDeletingImage(true);
    try {
      await deleteImage(image.id, deleteFiles);
      detailCacheRef.current.delete(image.id);
      setImages((prev) => prev.filter((img) => img.id !== image.id));
      closeDetail();
    } catch (error: any) {
      const detail = error?.response?.data?.detail || error?.message || "Unknown error";
      alert(`Delete failed: ${detail}\n\nThe gallery record was not removed.`);
    } finally {
      setDeletingImage(false);
    }
  };

  const handleFullscreen = () => {
    if (document.fullscreenElement) {
      document.exitFullscreen();
    } else {
      document.documentElement.requestFullscreen().catch((err) => {
        console.error('Failed to enter fullscreen:', err);
        alert('Fullscreen mode is not supported on this device.');
      });
    }
  };

  // Audio targets pass forceMedia: they send the song regardless of the Image box.
  const sendToStudio = async (image: GeneratedImage, options: { sourceRange?: { start: number; end: number }; forceMedia?: boolean } = {}) => {
    const { sourceRange, forceMedia = false } = options;
    const kind = galleryMediaKind(image);
    try {
      await queueStudioTransfer({
        source: "gallery",
        media: sendImage || forceMedia ? {
          galleryId: image.id,
          kind,
          name: image.filename,
          url: `/outputs/${kind === "video" ? image.preview_filename || image.filename : image.filename}`,
          masterUrl: `/outputs/${image.filename}`,
          thumbnailUrl: kind === "image"
            ? `/api/v1/images/${image.id}/preview?w=320`
            : kind === "video"
              ? `/thumbnails/${image.filename.replace(/\.[^/.]+$/, "")}.png`
              : undefined,
          width: image.width,
          height: image.height,
          duration: galleryMediaNumber(image, "duration") ?? undefined,
          createdAt: image.created_at,
          generationType: image.generation_type,
          modelName: image.model_name,
          seed: image.seed,
          ...(sourceRange ? { sourceRange } : {}),
        } : undefined,
        prompt: sendPrompt ? image.prompt : undefined,
        negativePrompt: sendPrompt ? image.negative_prompt : undefined,
        parameters: sendParameters ? {
          ...image.parameters,
          width: image.width,
          height: image.height,
          steps: image.steps ?? image.parameters?.steps,
          cfg_scale: image.cfg_scale ?? image.parameters?.cfg_scale,
          sampler: image.sampler ?? image.parameters?.sampler,
          seed: image.seed,
        } : undefined,
      });
      router.push("/studio");
    } catch (error) {
      console.error("Failed to send Gallery item to Studio", error);
      alert("Failed to send this Gallery item to Studio.");
    }
  };

  // Audio "Send to": routed by utils/mediaSendTargets. Every target sends the song (no Image box
  // is shown for media); Prompt and Params follow the boxes as for images.
  const sendAudioTarget = async (image: GeneratedImage, target: AudioSendTarget, context: AudioPlayerSendContext | null) => {
    if (target.disabledReason) return;
    const selection = context?.selection;
    const result = buildAudioSend(target, selection ? {
      range: selection.mode === "range" ? selection.range : null,
      point: selection.mode === "point" ? selection.point : null,
    } : null, {
      galleryId: image.id,
      url: `/outputs/${image.filename}`,
      duration: context && context.duration > 0 ? context.duration : galleryMediaNumber(image, "duration"),
      prompt: image.prompt,
      parameters: image.parameters ?? null,
    }, { includePrompt: sendPrompt });
    if (!result.ok) {
      alert(result.reason);
      return;
    }
    const { plan } = result;
    if (plan.panel === "txt2img") {
      sendToTxt2Img(image);
      return;
    }
    if (plan.panel === "studio") {
      await sendToStudio(image, { sourceRange: plan.range ?? undefined, forceMedia: true });
      return;
    }
    try {
      await deliverPendingMedia({
        slot: plan.panel === "img2img" ? "img2img.audio" : "outpaint.audio",
        kind: "audio", url: plan.url, galleryId: plan.galleryId, range: plan.range, point: plan.point,
        intent: plan.intent, arch: plan.arch, params: plan.params, lyrics: plan.lyrics,
      });
    } catch (error) {
      console.error("[ImageGrid] Failed to queue the audio send:", error);
      alert("The audio could not be queued for the target panel.");
      return;
    }
    // Only after the send is queued, so a failed send leaves the panel's params alone.
    if (plan.panel === "img2img") writeImg2ImgParams(image, { skipEmptyPrompt: true });
    else writeOutpaintParams(image, { skipEmptyPrompt: true });
    router.push(`/generate?tab=${plan.panel}`);
  };

  // Carry acceleration / determinism-affecting settings from a stored image
  // into a target params object for reproducible re-generation. These all flow
  // through the generation request today, so restoring them reproduces output.
  const applyAccelParams = (target: any, image: GeneratedImage) => {
    const p = image.parameters || {};
    if (p.spectrum_enable) {
      target.spectrum_enable = true;
      const keys = [
        "spectrum_w", "spectrum_w_decay", "spectrum_delta_cap", "spectrum_m", "spectrum_lam", "spectrum_warmup_steps",
        "spectrum_window_size", "spectrum_flex_window", "spectrum_tail",
        "spectrum_feature_mode", "spectrum_cache_branch", "spectrum_max_cache",
      ];
      keys.forEach((k) => { if (p[k] !== undefined) target[k] = p[k]; });
    } else {
      target.spectrum_enable = false;
    }
    if (p.fbcache_enable) {
      target.fbcache_enable = true;
      ["fbcache_threshold", "fbcache_warmup_steps"].forEach((k) => {
        if (p[k] !== undefined) target[k] = p[k];
      });
    } else {
      target.fbcache_enable = false;
    }
    // VAE override. Restored from vae_override_path (the APPLIED value written
    // by apply_overrides), never from vae_path (the REQUESTED value, echoed
    // into every row even when the override was dropped by the arch gate, not
    // consulted, or failed to load) — the same evidence gate the backend's
    // GeneratedImage.to_dict uses for the displayed label. Set explicitly in
    // both directions: leaving a previous panel selection in place would
    // silently decode with a VAE the source image did not use.
    const vaeFailed = ((p.effective_warnings || []) as any[]).some(
      (w) => w && typeof w === "object" && w.code === "vae_override_error"
    );
    target.vae_path = !vaeFailed && p.vae_override_path ? p.vae_override_path : null;

    if (p.prompt_chunking_mode !== undefined) target.prompt_chunking_mode = p.prompt_chunking_mode;
    if (p.max_prompt_chunks !== undefined) target.max_prompt_chunks = p.max_prompt_chunks;
    if (p.text_encoder_quantization !== undefined) target.text_encoder_quantization = p.text_encoder_quantization;
    if (p.nag_negative_prompt !== undefined) target.nag_negative_prompt = p.nag_negative_prompt;
    if (p.original_size_w !== undefined) target.original_size_w = p.original_size_w;
    if (p.original_size_h !== undefined) target.original_size_h = p.original_size_h;
    if (p.original_size_scale !== undefined) target.original_size_scale = p.original_size_scale;
    if (p.use_tipo !== undefined) target.use_tipo = p.use_tipo;
    if (p.sensenova_mot_phase_eviction !== undefined) target.sensenova_mot_phase_eviction = p.sensenova_mot_phase_eviction;
    if (p.sensenova_kv_cache_streaming !== undefined) target.sensenova_kv_cache_streaming = p.sensenova_kv_cache_streaming;
    const mingLayers = Number(p.ming_image_01_layers);
    if (Number.isInteger(mingLayers) && mingLayers >= 1) target.ming_image_01_layers = mingLayers;
    if (p.anima_partition !== undefined) {
      try { target.anima_partition = typeof p.anima_partition === "string"
        ? JSON.parse(p.anima_partition) : p.anima_partition; } catch { /* Ignore malformed external metadata. */ }
    }
    if (p.moss_image_options !== undefined || p.moss_image_actual !== undefined) {
      target.moss_image_options = mossImageOptionsFromMetadata(p);
    }
    if (p.ming_image_01_partition !== undefined) {
      try { target.ming_image_01_partition = typeof p.ming_image_01_partition === "string"
        ? JSON.parse(p.ming_image_01_partition) : p.ming_image_01_partition; } catch { /* Ignore malformed external metadata. */ }
    }
    if (p.qwen_image_21_partition !== undefined) {
      try { target.qwen_image_21_partition = typeof p.qwen_image_21_partition === "string"
        ? JSON.parse(p.qwen_image_21_partition) : p.qwen_image_21_partition; } catch { /* Ignore malformed external metadata. */ }
    }
    if (p.anima_cfg_batch !== undefined) target.anima_cfg_batch = p.anima_cfg_batch;
    if (p.anima_fuse_pointwise !== undefined) target.anima_fuse_pointwise = p.anima_fuse_pointwise;
    if (p.anima_reuse_allocator !== undefined) target.anima_reuse_allocator = p.anima_reuse_allocator;
    if (p.cross_attention_kv_cache !== undefined) target.cross_attention_kv_cache = p.cross_attention_kv_cache;
    if (p.cross_attention_kv_cache_max_mb !== undefined) target.cross_attention_kv_cache_max_mb = p.cross_attention_kv_cache_max_mb;
    if (p.qwen_image_21_kv_cache !== undefined) target.qwen_image_21_kv_cache = p.qwen_image_21_kv_cache;
    if (p.tipo_config !== undefined) target.tipo_config = p.tipo_config;
    if (p.color_flatten_strength !== undefined) target.color_flatten_strength = p.color_flatten_strength;
    if (p.vae_drift_correction !== undefined) target.vae_drift_correction = p.vae_drift_correction;
    if (p.flatten_in_loop !== undefined) target.flatten_in_loop = p.flatten_in_loop;
    if (p.flatten_in_loop_last_steps !== undefined) target.flatten_in_loop_last_steps = p.flatten_in_loop_last_steps;
    if (p.flatten_in_loop_min_region !== undefined) target.flatten_in_loop_min_region = p.flatten_in_loop_min_region;
    // attention_type / attention_impl are read from localStorage by the API layer,
    // not from the params object, so restore them there for reproducibility.
    if (typeof window !== 'undefined') {
      if (p.attention_type !== undefined) localStorage.setItem('attention_type', p.attention_type);
      if (p.attention_impl !== undefined) localStorage.setItem('attention_impl', p.attention_impl);
      if (p.sparse_attention !== undefined) localStorage.setItem('sparse_attention', p.sparse_attention);
    }
  };

  const sendToTxt2Img = (image: GeneratedImage) => {
    // Note: Send image is not applicable for txt2img (no input image)

    const txt2imgParams = JSON.parse(localStorage.getItem("txt2img_params") || "{}");

    if (sendPrompt) {
      txt2imgParams.prompt = image.prompt;
      txt2imgParams.negative_prompt = image.negative_prompt;
      if (image.parameters?.is_audio) txt2imgParams.lyrics = image.parameters.lyrics;
    }

    if (sendParameters) {
      txt2imgParams.steps = image.steps;
      txt2imgParams.cfg_scale = image.cfg_scale;
      // Anima and SenseNova record their effective fixed flow shift.
      txt2imgParams.timestep_shift = image.parameters?.timestep_shift ?? timestepShiftDefault;
      // SenseNova U1.5 second CFG scale; absent for every other architecture.
      txt2imgParams.img_cfg_scale = image.parameters?.img_cfg_scale ?? imgCfgScaleDefault;
      // SenseNova U1.5 CFG-overshoot clamp; absent for every other architecture.
      txt2imgParams.cfg_norm = image.parameters?.cfg_norm ?? cfgNormDefault;
      txt2imgParams.sampler = image.parameters?.sampler || "euler";
      txt2imgParams.schedule_type = image.parameters?.schedule_type || "uniform";
      txt2imgParams.seed = image.seed;
      txt2imgParams.width = image.width;
      txt2imgParams.height = image.height;

      txt2imgParams.cfg_initial_update_enabled = image.cfg_initial_update_enabled === "True";
      if (image.cfg_initial_update_max_rms && Number.isFinite(Number(image.cfg_initial_update_max_rms))) txt2imgParams.cfg_initial_update_max_rms = Number(image.cfg_initial_update_max_rms);
      if (image.cfg_initial_update_sigma_min && Number.isFinite(Number(image.cfg_initial_update_sigma_min))) txt2imgParams.cfg_initial_update_sigma_min = Number(image.cfg_initial_update_sigma_min);
      txt2imgParams.cfg_guidance_interval_enabled = image.cfg_guidance_interval_enabled === "True";
      if (image.cfg_guidance_interval_sigma_max && Number.isFinite(Number(image.cfg_guidance_interval_sigma_max))) txt2imgParams.cfg_guidance_interval_sigma_max = Number(image.cfg_guidance_interval_sigma_max);
      if (image.negative_attention_routing !== undefined) txt2imgParams.negative_attention_routing = image.negative_attention_routing === "True";
      if (image.negative_attention_scale && Number.isFinite(Number(image.negative_attention_scale))) txt2imgParams.negative_attention_scale = Number(image.negative_attention_scale);
      if (image.initial_noise_lowfreq_strength && Number.isFinite(Number(image.initial_noise_lowfreq_strength))) txt2imgParams.initial_noise_lowfreq_strength = Number(image.initial_noise_lowfreq_strength);
      if (image.initial_noise_lowfreq_grid && Number.isFinite(Number(image.initial_noise_lowfreq_grid))) txt2imgParams.initial_noise_lowfreq_grid = Number(image.initial_noise_lowfreq_grid);
      if (image.cfg_schedule_type) {
        txt2imgParams.cfg_schedule_type = image.cfg_schedule_type;
      }
      if (image.cfg_schedule_min) {
        txt2imgParams.cfg_schedule_min = parseFloat(image.cfg_schedule_min);
      }
      if (image.cfg_schedule_max) {
        txt2imgParams.cfg_schedule_max = Number.isFinite(Number(image.cfg_schedule_max)) ? Number(image.cfg_schedule_max) : undefined;
      }
      if (image.cfg_schedule_power) {
        txt2imgParams.cfg_schedule_power = parseFloat(image.cfg_schedule_power);
      }
      if (image.cfg_rescale_snr_alpha) {
        txt2imgParams.cfg_rescale_snr_alpha = parseFloat(image.cfg_rescale_snr_alpha);
      }
      if (image.dynamic_threshold_percentile) {
        txt2imgParams.dynamic_threshold_percentile = parseFloat(image.dynamic_threshold_percentile);
        txt2imgParams.dynamic_threshold_mimic_scale = parseFloat(image.dynamic_threshold_mimic_scale || "7.0");
      }

      if (image.nag_enable === 'True') {
        txt2imgParams.nag_enable = true;
        txt2imgParams.nag_scale = parseFloat(image.nag_scale || "5.0");
        txt2imgParams.nag_tau = parseFloat(image.nag_tau || "3.5");
        txt2imgParams.nag_alpha = parseFloat(image.nag_alpha || "0.25");
        txt2imgParams.nag_sigma_end = parseFloat(image.nag_sigma_end || "3.0");
      } else {
        txt2imgParams.nag_enable = false;
      }

      // Restore acceleration / determinism-affecting settings
      applyAccelParams(txt2imgParams, image);
      if (galleryMediaKind(image) === "audio") Object.assign(txt2imgParams, txt2imgAudioParams(image.parameters));
      if (image.parameters?.yue2_cot) {
        const p = image.parameters;
        for (const key of ["audio_duration", "yue2_nar_kv_cache", "yue2_cot", "yue2_abc", "yue2_abc_max_tokens",
          "temperature", "top_p", "top_k", "repetition_penalty", "vae_decode_mode", "vae_tile_frames"]) {
          if (p[key] !== undefined) txt2imgParams[key] = p[key];
        }
        txt2imgParams.yue2_guidance_scale = p.guidance_scale;
        txt2imgParams.audio_defaults_arch = "yue2";
      }
      if (image.parameters?.ace_music_plan) {
        const p = image.parameters;
        for (const key of ["audio_duration", "ace_music_auto_duration", "ace_music_abc", "ace_music_score",
          "ace_music_bpm", "ace_music_keyscale", "ace_music_timesignature", "ace_music_language", "ace_music_sampler",
          "ace_music_steps", "ace_music_render_mode", "ace_music_redo", "ace_music_loop_depth",
          "ace_music_decoder_half", "ace_music_listening_master", "ace_music_penalty_window", "keep_models_hot",
          "ace_music_end_allowance_sec", "ace_music_end_fade_sec", "ace_music_head_silence_sec",
          "ace_music_tail_silence_sec", "temperature", "top_p", "top_k", "repetition_penalty"]) {
          if (p[key] !== undefined) txt2imgParams[key] = p[key];
        }
        txt2imgParams.audio_defaults_arch = "ace_music";
      }
    }

    // Save merged params once (only if sendPrompt or sendParameters is checked)
    if (sendPrompt || sendParameters) {
      localStorage.setItem("txt2img_params", JSON.stringify(txt2imgParams));
      // Dispatch custom event for same-tab localStorage change detection
      window.dispatchEvent(new Event("txt2img_params_updated"));
    }

    router.push("/generate");
  };

  const sendToImg2Img = async (image: GeneratedImage) => {
    // Send image/audio if checked. Audio routes to the aud2aud reference clip
    // input (too large for base64/localStorage -- the URL itself is sent,
    // Img2ImgPanel's receive listener fetches it into a File). Videos use the
    // video send menu (sendVideoTarget), including frame capture.
    if (sendImage) {
      if (isSelectedAudio) {
        await sendAudioToImg2Img(`/outputs/${image.filename}`, { galleryId: image.id, lyrics: image.parameters?.lyrics ?? null });
      } else {
        try {
          const imageUrl = `/outputs/${image.filename}`;
          const response = await fetch(imageUrl);
          const blob = await response.blob();
          const reader = new FileReader();

          await new Promise((resolve, reject) => {
            reader.onloadend = async () => {
              try {
                const base64data = reader.result as string;
                const tempRef = await saveTempImage(base64data);
                localStorage.setItem("img2img_input_image", tempRef);
                window.dispatchEvent(new Event("img2img_input_updated"));
                resolve(null);
              } catch (error) {
                reject(error);
              }
            };
            reader.onerror = reject;
            reader.readAsDataURL(blob);
          });
        } catch (error) {
          console.error("[ImageGrid] Failed to send image to img2img:", error);
        }
      }
    }

    writeImg2ImgParams(image);
    router.push("/generate?tab=img2img");
  };

  // The item's prompt/params into Img2Img's stored params, per the Prompt/Params boxes.
  // skipEmptyPrompt (audio sends): an empty prompt would blank the receiver's prompt.
  const writeImg2ImgParams = (image: GeneratedImage, options: { skipEmptyPrompt?: boolean } = {}) => {
    const img2imgParams = JSON.parse(localStorage.getItem("img2img_params") || "{}");
    console.log("[ImageGrid] sendToImg2Img - sendPrompt:", sendPrompt, "sendParameters:", sendParameters);
    console.log("[ImageGrid] sendToImg2Img - image.prompt:", image.prompt);

    if (sendPrompt && !(options.skipEmptyPrompt && !image.prompt?.trim())) {
      img2imgParams.prompt = image.prompt;
      img2imgParams.negative_prompt = image.negative_prompt;
      console.log("[ImageGrid] sendToImg2Img - Set prompt to:", img2imgParams.prompt);
    }

    if (sendParameters) {
      img2imgParams.steps = image.steps;
      img2imgParams.cfg_scale = image.cfg_scale;
      img2imgParams.sampler = image.parameters?.sampler || "euler";
      img2imgParams.schedule_type = image.parameters?.schedule_type || "uniform";
      img2imgParams.seed = image.seed;
      img2imgParams.width = image.width;
      img2imgParams.height = image.height;
      img2imgParams.denoising_strength = 0.75;

      img2imgParams.cfg_initial_update_enabled = image.cfg_initial_update_enabled === "True";
      if (image.cfg_initial_update_max_rms && Number.isFinite(Number(image.cfg_initial_update_max_rms))) img2imgParams.cfg_initial_update_max_rms = Number(image.cfg_initial_update_max_rms);
      if (image.cfg_initial_update_sigma_min && Number.isFinite(Number(image.cfg_initial_update_sigma_min))) img2imgParams.cfg_initial_update_sigma_min = Number(image.cfg_initial_update_sigma_min);
      img2imgParams.cfg_guidance_interval_enabled = image.cfg_guidance_interval_enabled === "True";
      if (image.cfg_guidance_interval_sigma_max && Number.isFinite(Number(image.cfg_guidance_interval_sigma_max))) img2imgParams.cfg_guidance_interval_sigma_max = Number(image.cfg_guidance_interval_sigma_max);
      if (image.negative_attention_routing !== undefined) img2imgParams.negative_attention_routing = image.negative_attention_routing === "True";
      if (image.negative_attention_scale && Number.isFinite(Number(image.negative_attention_scale))) img2imgParams.negative_attention_scale = Number(image.negative_attention_scale);
      if (image.cfg_schedule_type) {
        img2imgParams.cfg_schedule_type = image.cfg_schedule_type;
      }
      if (image.cfg_schedule_min) {
        img2imgParams.cfg_schedule_min = parseFloat(image.cfg_schedule_min);
      }
      if (image.cfg_schedule_max) {
        img2imgParams.cfg_schedule_max = Number.isFinite(Number(image.cfg_schedule_max)) ? Number(image.cfg_schedule_max) : undefined;
      }
      if (image.cfg_schedule_power) {
        img2imgParams.cfg_schedule_power = parseFloat(image.cfg_schedule_power);
      }
      if (image.cfg_rescale_snr_alpha) {
        img2imgParams.cfg_rescale_snr_alpha = parseFloat(image.cfg_rescale_snr_alpha);
      }
      if (image.dynamic_threshold_percentile) {
        img2imgParams.dynamic_threshold_percentile = parseFloat(image.dynamic_threshold_percentile);
        img2imgParams.dynamic_threshold_mimic_scale = parseFloat(image.dynamic_threshold_mimic_scale || "7.0");
      }

      if (image.nag_enable === 'True') {
        img2imgParams.nag_enable = true;
        img2imgParams.nag_scale = parseFloat(image.nag_scale || "5.0");
        img2imgParams.nag_tau = parseFloat(image.nag_tau || "3.5");
        img2imgParams.nag_alpha = parseFloat(image.nag_alpha || "0.25");
        img2imgParams.nag_sigma_end = parseFloat(image.nag_sigma_end || "3.0");
      } else {
        img2imgParams.nag_enable = false;
      }

      // Restore acceleration / determinism-affecting settings
      applyAccelParams(img2imgParams, image);
    }

    // Save merged params once (only if sendPrompt or sendParameters is checked)
    if (sendPrompt || sendParameters) {
      console.log("[ImageGrid] sendToImg2Img - Saving merged params:", img2imgParams);
      localStorage.setItem("img2img_params", JSON.stringify(img2imgParams));
      // Dispatch custom event for same-tab localStorage change detection
      window.dispatchEvent(new Event("img2img_params_updated"));
      console.log("[ImageGrid] sendToImg2Img - Dispatched img2img_params_updated event");
    }
  };

  const sendToInpaint = async (image: GeneratedImage) => {
    // Videos go through sendVideoTarget (the temporal-inpaint clip input), never inpaint_input_image.
    if (sendImage) {
      const imageUrl = `/outputs/${image.filename}`;
      try {
        const response = await fetch(imageUrl);
        const blob = await response.blob();
        const reader = new FileReader();

        await new Promise((resolve, reject) => {
          reader.onloadend = async () => {
            try {
              const base64data = reader.result as string;
              const tempRef = await saveTempImage(base64data);
              localStorage.setItem("inpaint_input_image", tempRef);
              localStorage.removeItem("inpaint_mask_image");
              window.dispatchEvent(new Event("inpaint_input_updated"));
              resolve(null);
            } catch (error) {
              reject(error);
            }
          };
          reader.onerror = reject;
          reader.readAsDataURL(blob);
        });
      } catch (error) {
        console.error("[ImageGrid] Failed to send image to inpaint:", error);
      }
    }

    writeInpaintParams(image);
    router.push("/generate?tab=inpaint");
  };

  // The item's prompt/params into Inpaint's stored params, per the Prompt/Params boxes.
  const writeInpaintParams = (image: GeneratedImage, options: { skipEmptyPrompt?: boolean } = {}) => {
    const inpaintParams = JSON.parse(localStorage.getItem("inpaint_params") || "{}");

    if (sendPrompt && !(options.skipEmptyPrompt && !image.prompt?.trim())) {
      inpaintParams.prompt = image.prompt;
      inpaintParams.negative_prompt = image.negative_prompt;
    }

    if (sendParameters) {
      inpaintParams.steps = image.steps;
      inpaintParams.cfg_scale = image.cfg_scale;
      inpaintParams.sampler = image.parameters?.sampler || "euler";
      inpaintParams.schedule_type = image.parameters?.schedule_type || "uniform";
      inpaintParams.seed = image.seed;
      inpaintParams.width = image.width;
      inpaintParams.height = image.height;
      inpaintParams.denoising_strength = 0.75;

      inpaintParams.cfg_initial_update_enabled = image.cfg_initial_update_enabled === "True";
      if (image.cfg_initial_update_max_rms && Number.isFinite(Number(image.cfg_initial_update_max_rms))) inpaintParams.cfg_initial_update_max_rms = Number(image.cfg_initial_update_max_rms);
      if (image.cfg_initial_update_sigma_min && Number.isFinite(Number(image.cfg_initial_update_sigma_min))) inpaintParams.cfg_initial_update_sigma_min = Number(image.cfg_initial_update_sigma_min);
      inpaintParams.cfg_guidance_interval_enabled = image.cfg_guidance_interval_enabled === "True";
      if (image.cfg_guidance_interval_sigma_max && Number.isFinite(Number(image.cfg_guidance_interval_sigma_max))) inpaintParams.cfg_guidance_interval_sigma_max = Number(image.cfg_guidance_interval_sigma_max);
      if (image.negative_attention_routing !== undefined) inpaintParams.negative_attention_routing = image.negative_attention_routing === "True";
      if (image.negative_attention_scale && Number.isFinite(Number(image.negative_attention_scale))) inpaintParams.negative_attention_scale = Number(image.negative_attention_scale);
      if (image.cfg_schedule_type) {
        inpaintParams.cfg_schedule_type = image.cfg_schedule_type;
      }
      if (image.cfg_schedule_min) {
        inpaintParams.cfg_schedule_min = parseFloat(image.cfg_schedule_min);
      }
      if (image.cfg_schedule_max) {
        inpaintParams.cfg_schedule_max = Number.isFinite(Number(image.cfg_schedule_max)) ? Number(image.cfg_schedule_max) : undefined;
      }
      if (image.cfg_schedule_power) {
        inpaintParams.cfg_schedule_power = parseFloat(image.cfg_schedule_power);
      }
      if (image.cfg_rescale_snr_alpha) {
        inpaintParams.cfg_rescale_snr_alpha = parseFloat(image.cfg_rescale_snr_alpha);
      }
      if (image.dynamic_threshold_percentile) {
        inpaintParams.dynamic_threshold_percentile = parseFloat(image.dynamic_threshold_percentile);
        inpaintParams.dynamic_threshold_mimic_scale = parseFloat(image.dynamic_threshold_mimic_scale || "7.0");
      }

      if (image.nag_enable === 'True') {
        inpaintParams.nag_enable = true;
        inpaintParams.nag_scale = parseFloat(image.nag_scale || "5.0");
        inpaintParams.nag_tau = parseFloat(image.nag_tau || "3.5");
        inpaintParams.nag_alpha = parseFloat(image.nag_alpha || "0.25");
        inpaintParams.nag_sigma_end = parseFloat(image.nag_sigma_end || "3.0");
      } else {
        inpaintParams.nag_enable = false;
      }

      // Restore acceleration / determinism-affecting settings
      applyAccelParams(inpaintParams, image);
    }

    // Save merged params once (only if sendPrompt or sendParameters is checked)
    if (sendPrompt || sendParameters) {
      localStorage.setItem("inpaint_params", JSON.stringify(inpaintParams));
      // Dispatch custom event for same-tab localStorage change detection
      window.dispatchEvent(new Event("inpaint_params_updated"));
    }
  };

  const sendToOutpaint = async (image: GeneratedImage) => {
    const imageUrl = `/outputs/${image.filename}`;
    // Send image/audio if checked (videos use sendVideoTarget). Audio is too
    // large for the base64/localStorage transport used by images -- the URL
    // itself is sent, and OutpaintPanel's receive listener fetches it into a
    // File.
    if (sendImage) {
      if (isSelectedAudio) {
        await sendAudioToOutpaint(imageUrl, { galleryId: image.id, lyrics: image.parameters?.lyrics ?? null });
      } else {
        try {
          const response = await fetch(imageUrl);
          const blob = await response.blob();
          const reader = new FileReader();

          await new Promise((resolve, reject) => {
            reader.onloadend = async () => {
              try {
                const base64data = reader.result as string;
                const tempRef = await saveTempImage(base64data);
                localStorage.setItem("outpaint_input_image", tempRef);
                window.dispatchEvent(new Event("outpaint_input_updated"));
                resolve(null);
              } catch (error) {
                reject(error);
              }
            };
            reader.onerror = reject;
            reader.readAsDataURL(blob);
          });
        } catch (error) {
          console.error("[ImageGrid] Failed to send image to outpaint:", error);
        }
      }
    }

    writeOutpaintParams(image);
    router.push("/generate?tab=outpaint");
  };

  // The item's prompt/params into Outpaint's stored params, per the Prompt/Params boxes.
  const writeOutpaintParams = (image: GeneratedImage, options: { skipEmptyPrompt?: boolean } = {}) => {
    const outpaintParams = JSON.parse(localStorage.getItem("outpaint_params") || "{}");

    if (sendPrompt && !(options.skipEmptyPrompt && !image.prompt?.trim())) {
      outpaintParams.prompt = image.prompt;
      outpaintParams.negative_prompt = image.negative_prompt;
    }

    if (sendParameters) {
      outpaintParams.steps = image.steps;
      outpaintParams.cfg_scale = image.cfg_scale;
      outpaintParams.sampler = image.parameters?.sampler || "euler";
      outpaintParams.schedule_type = image.parameters?.schedule_type || "uniform";
      outpaintParams.seed = image.seed;

      outpaintParams.cfg_initial_update_enabled = image.cfg_initial_update_enabled === "True";
      if (image.cfg_initial_update_max_rms && Number.isFinite(Number(image.cfg_initial_update_max_rms))) outpaintParams.cfg_initial_update_max_rms = Number(image.cfg_initial_update_max_rms);
      if (image.cfg_initial_update_sigma_min && Number.isFinite(Number(image.cfg_initial_update_sigma_min))) outpaintParams.cfg_initial_update_sigma_min = Number(image.cfg_initial_update_sigma_min);
      outpaintParams.cfg_guidance_interval_enabled = image.cfg_guidance_interval_enabled === "True";
      if (image.cfg_guidance_interval_sigma_max && Number.isFinite(Number(image.cfg_guidance_interval_sigma_max))) outpaintParams.cfg_guidance_interval_sigma_max = Number(image.cfg_guidance_interval_sigma_max);
      if (image.negative_attention_routing !== undefined) outpaintParams.negative_attention_routing = image.negative_attention_routing === "True";
      if (image.negative_attention_scale && Number.isFinite(Number(image.negative_attention_scale))) outpaintParams.negative_attention_scale = Number(image.negative_attention_scale);
      if (image.cfg_schedule_type) {
        outpaintParams.cfg_schedule_type = image.cfg_schedule_type;
      }
      if (image.cfg_schedule_min) {
        outpaintParams.cfg_schedule_min = parseFloat(image.cfg_schedule_min);
      }
      if (image.cfg_schedule_max) {
        outpaintParams.cfg_schedule_max = Number.isFinite(Number(image.cfg_schedule_max)) ? Number(image.cfg_schedule_max) : undefined;
      }
      if (image.cfg_schedule_power) {
        outpaintParams.cfg_schedule_power = parseFloat(image.cfg_schedule_power);
      }
      if (image.cfg_rescale_snr_alpha) {
        outpaintParams.cfg_rescale_snr_alpha = parseFloat(image.cfg_rescale_snr_alpha);
      }
      if (image.dynamic_threshold_percentile) {
        outpaintParams.dynamic_threshold_percentile = parseFloat(image.dynamic_threshold_percentile);
        outpaintParams.dynamic_threshold_mimic_scale = parseFloat(image.dynamic_threshold_mimic_scale || "7.0");
      }

      if (image.nag_enable === 'True') {
        outpaintParams.nag_enable = true;
        outpaintParams.nag_scale = parseFloat(image.nag_scale || "5.0");
        outpaintParams.nag_tau = parseFloat(image.nag_tau || "3.5");
        outpaintParams.nag_alpha = parseFloat(image.nag_alpha || "0.25");
        outpaintParams.nag_sigma_end = parseFloat(image.nag_sigma_end || "3.0");
      } else {
        outpaintParams.nag_enable = false;
      }

      // Restore acceleration / determinism-affecting settings
      applyAccelParams(outpaintParams, image);
    }

    // Save merged params once (only if sendPrompt or sendParameters is checked)
    if (sendPrompt || sendParameters) {
      localStorage.setItem("outpaint_params", JSON.stringify(outpaintParams));
      // Dispatch custom event for same-tab localStorage change detection
      window.dispatchEvent(new Event("outpaint_params_updated"));
    }
  };

  const sendToUpscale = async (image: GeneratedImage) => {
    try {
      const imageUrl = `/outputs/${image.filename}`;
      const response = await fetch(imageUrl);
      const blob = await response.blob();
      const reader = new FileReader();

      await new Promise((resolve, reject) => {
        reader.onloadend = async () => {
          try {
            const base64data = reader.result as string;
            const tempRef = await saveTempImage(base64data);
            localStorage.setItem("upscale_input_image", tempRef);
            window.dispatchEvent(new Event("upscale_input_updated"));
            resolve(null);
          } catch (error) {
            reject(error);
          }
        };
        reader.onerror = reject;
        reader.readAsDataURL(blob);
      });
    } catch (error) {
      console.error("[ImageGrid] Failed to send image to upscale:", error);
    }

    // Restore upscale-relevant parameters if this image was itself an upscale result
    if (image.generation_type === 'upscale') {
      const upscaleParams = JSON.parse(localStorage.getItem("upscale_params") || "{}");
      if (image.upscaler_backend) upscaleParams.upscaler_backend = image.upscaler_backend;
      if (image.upscaler_model) upscaleParams.upscaler_model = image.upscaler_model;
      if (image.scale_factor) upscaleParams.scale_factor = parseFloat(image.scale_factor);
      if (image.pil_resample) upscaleParams.pil_resample = image.pil_resample;
      if (image.tile_size) upscaleParams.tile_size = parseInt(image.tile_size);
      if (image.tile_overlap) upscaleParams.tile_overlap = parseInt(image.tile_overlap);
      if (image.rtx_vsr_quality) upscaleParams.rtx_vsr_quality = image.rtx_vsr_quality;
      if (image.upscaler_backend === 'diffusion') {
        if (image.prompt !== undefined) upscaleParams.prompt = image.prompt;
        if (image.negative_prompt !== undefined) upscaleParams.negative_prompt = image.negative_prompt;
        if (image.diffusion_denoising_strength) upscaleParams.diffusion_denoising_strength = parseFloat(image.diffusion_denoising_strength);
        if (image.steps !== undefined) upscaleParams.steps = image.steps;
        if (image.cfg_scale !== undefined) upscaleParams.cfg_scale = image.cfg_scale;
        if (image.parameters?.sampler) upscaleParams.sampler = image.parameters.sampler;
        if (image.parameters?.schedule_type) upscaleParams.schedule_type = image.parameters.schedule_type;
        if (image.seed !== undefined) upscaleParams.seed = image.seed;
        if (image.diffusion_pre_upscale_mode) upscaleParams.diffusion_pre_upscale_mode = image.diffusion_pre_upscale_mode;
      }
      localStorage.setItem("upscale_params", JSON.stringify(upscaleParams));
      window.dispatchEvent(new Event("upscale_params_updated"));
    }

    router.push("/generate?tab=upscale");
  };

  const sendToImg2Vid = async (image: GeneratedImage) => {
    try {
      await sendImageToImg2Vid(`/outputs/${image.filename}`);
    } catch (error) {
      console.error("[ImageGrid] Failed to send image to img2vid:", error);
    }
    // img2vid was merged into the img2img panel (dual img->img/vid, driven by the
    // loaded model). The keyframe still rides img2vid_input_image / img2vid_input_updated.
    router.push("/generate?tab=img2img");
  };

  // Video "Send to": routed by utils/mediaSendTargets. No Image box is shown for media; Prompt and
  // Params follow the boxes as for images.
  const sendVideoTarget = async (image: GeneratedImage, target: VideoSendTarget, context: VideoPlayerSendContext | null) => {
    if (target.disabledReason) return;
    const fps = context?.fps ?? normalizeFrameRate(image.fps ?? image.parameters?.fps);
    const duration = context && context.duration > 0 ? context.duration : galleryMediaNumber(image, "duration");
    const result = buildVideoSend(target, { range: context?.range ?? null, currentTime: context ? context.getCurrentTime() : null }, {
      galleryId: image.id,
      playableUrl: `/outputs/${image.preview_filename || image.filename}`,
      masterUrl: `/outputs/${image.filename}`,
      fps,
      numFrames: context?.numFrames ?? videoFrameCount(galleryMediaNumber(image, "num_frames"), fps, duration),
      duration,
    });
    if (!result.ok) {
      alert(result.reason);
      return;
    }
    const { plan } = result;
    switch (plan.panel) {
      case "txt2img":
        sendToTxt2Img(image);
        return;
      case "studio":
        await sendToStudio(image, { sourceRange: plan.range ?? undefined, forceMedia: true });
        return;
      case "reference": {
        // Whole-clip ref2va conditioning, appended to the panel's reference track.
        const panel = plan.intent === "reference_img2img" ? "img2img" : "txt2img";
        await sendVideoToReference(plan.url, panel);
        router.push(`/generate?tab=${panel}`);
        return;
      }
      case "frame": {
        const captured = context ? await context.captureFrame() : null;
        if (!captured) {
          alert("Could not capture the current frame. Wait for the video to load, then try again.");
          return;
        }
        try {
          if (plan.intent === "frame_img2vid") await sendBase64ImageToImg2Vid(captured.dataUrl);
          else await sendBase64ImageToImg2Img(captured.dataUrl);
        } catch (error) {
          console.error("[ImageGrid] Failed to send the captured frame:", error);
          alert("The captured frame could not be sent.");
          return;
        }
        // img2vid is part of the img2img panel; the keyframe rides img2vid_input_image.
        router.push("/generate?tab=img2img");
        return;
      }
      case "inpaint":
      case "outpaint": {
        const send = plan.panel === "inpaint" ? sendVideoToInpaint : sendVideoToOutpaint;
        try {
          await send(plan.url, {
            galleryId: plan.galleryId, intent: plan.intent, range: plan.range, params: plan.params,
            video: { fps: plan.fps, numFrames: plan.numFrames, frames: plan.frames, masterUrl: plan.masterUrl },
          });
        } catch (error) {
          console.error(`[ImageGrid] Failed to queue the video for ${plan.panel}:`, error);
          alert(`The video could not be queued for ${plan.panel}.`);
          return;
        }
        // Only after the send is queued, so a failed send leaves the panel's params alone.
        if (plan.panel === "inpaint") writeInpaintParams(image, { skipEmptyPrompt: true });
        else writeOutpaintParams(image, { skipEmptyPrompt: true });
        router.push(`/generate?tab=${plan.panel}`);
        return;
      }
    }
  };

  // Swipe gesture handlers for gallery pagination
  const minSwipeDistance = 50; // Minimum distance for a swipe

  const onTouchStart = (e: React.TouchEvent) => {
    setTouchEnd(null);
    setTouchStart(e.targetTouches[0].clientX);
  };

  const onTouchMove = (e: React.TouchEvent) => {
    setTouchEnd(e.targetTouches[0].clientX);
  };

  const onTouchEnd = () => {
    if (!touchStart || !touchEnd) return;

    const distance = touchStart - touchEnd;
    const isLeftSwipe = distance > minSwipeDistance;
    const isRightSwipe = distance < -minSwipeDistance;

    // Only handle swipe if not viewing a specific image and not loading
    if (!selectedImage && !loading) {
      if (isLeftSwipe && currentPage * imagesPerPage < totalImages) {
        // Swipe left = next page
        setCurrentPage(currentPage + 1);
      } else if (isRightSwipe && currentPage > 1) {
        // Swipe right = previous page
        setCurrentPage(currentPage - 1);
      }
    }
  };

  // Image detail view swipe handlers
  const handleDetailImageTouchStart = (e: React.TouchEvent) => {
    if (hostNavigationYields(e)) {
      setTouchStart(null);
      setTouchEnd(null);
      return;
    }
    if (e.touches.length === 1) {
      setTouchStart(e.touches[0].clientX);
      setTouchEnd(null);
    }
  };

  const handleDetailImageTouchMove = (e: React.TouchEvent) => {
    if (e.touches.length === 1) {
      setTouchEnd(e.touches[0].clientX);
    }
  };

  const handleDetailImageTouchEnd = () => {
    if (touchStart !== null && touchEnd !== null) {
      const distance = touchStart - touchEnd;
      const isLeftSwipe = distance > minSwipeDistance;
      const isRightSwipe = distance < -minSwipeDistance;

      const currentIndex = filteredImages.findIndex(img => img.filename === selectedImage?.filename);

      if (isLeftSwipe && currentIndex >= 0 && currentIndex < filteredImages.length - 1) {
        openImageDetail(filteredImages[currentIndex + 1]);
      } else if (isRightSwipe && currentIndex > 0) {
        openImageDetail(filteredImages[currentIndex - 1]);
      }
    }
    setTouchStart(null);
    setTouchEnd(null);
  };

  return (
    <div>
      {selectedImage ? (
        <div className="fixed inset-0 flex flex-col lg:relative lg:block bg-gray-950 lg:bg-transparent z-30 lg:z-auto">
          {/* Back button - Desktop */}
          <button
            onClick={closeDetail}
            className="hidden lg:flex items-center gap-2 text-blue-400 hover:text-blue-300 mb-2"
          >
            <ArrowLeft className="h-5 w-5" />
            <span>Back to gallery</span>
          </button>

          {/* Mobile top row beside the app menu button (Sidebar, left-3); the column below clears it with pt-14. */}
          <button
            onClick={closeDetail}
            className="fixed top-2.5 left-14 z-50 grid h-10 w-10 place-items-center rounded-lg bg-gray-800 bg-opacity-90 text-white shadow-lg lg:hidden"
            aria-label="Back to gallery"
          >
            <ArrowLeft className="h-5 w-5" />
          </button>

          {/* Mobile: Detail info toggle button */}
          <button
            onClick={() => setIsDetailOpen(!isDetailOpen)}
            className="fixed top-2.5 right-3 z-50 grid h-10 w-10 place-items-center rounded-lg bg-gray-800 bg-opacity-90 text-white shadow-lg lg:hidden"
            aria-label="Toggle detail info"
          >
            {isDetailOpen ? <X className="h-5 w-5" /> : <Info className="h-5 w-5" />}
          </button>

          {/* Mobile detail overlay */}
          {isDetailOpen && (
            <div
              className="fixed inset-0 bg-black bg-opacity-50 z-40 lg:hidden"
              onClick={() => setIsDetailOpen(false)}
            />
          )}

          {/* 6.5rem = top bar 3rem + content padding 1.5rem + back link 1.25rem + 0.5rem margin, with 0.25rem spare. */}
          <div className="flex min-h-0 flex-1 flex-col gap-2.5 max-lg:pt-14 lg:h-[calc(100vh-6.5rem)] lg:flex-row lg:p-2">
            {/* Left Sidebar - Details (Desktop always visible, Mobile toggleable) */}
            <div className={`
              fixed lg:relative top-0 left-0 h-full w-80 lg:w-72 max-w-[calc(100vw-5rem)] lg:max-w-none z-50 lg:z-auto
              transform transition-transform duration-200 ease-in-out
              ${isDetailOpen ? 'translate-x-0' : '-translate-x-full lg:translate-x-0'}
              bg-gray-900 lg:bg-transparent
              p-4 lg:p-0 pt-20 lg:pt-0
              flex-shrink-0 flex flex-col
            `}>
              {/* Scrollable content area. h-full (was lg:h-auto) so this
                  column actually spans the row's height on desktop -- an
                  auto height meant flex-1 below had nothing to grow into,
                  collapsing "Image Details" to a ~150px scrollbox. */}
              <div className="flex-1 min-h-0 overflow-y-auto overflow-x-hidden mb-3 pb-[env(safe-area-inset-bottom)]">
              <Card title="Image Details">
                <div className="space-y-3 text-sm min-w-0 break-words">
                  {detailLoading && (
                    <div className="text-xs text-gray-500">Loading full details…</div>
                  )}
                  {detailError && (
                    <div className="text-xs text-red-400">
                      詳細の取得に失敗しました（Send toは無効化されています）。
                    </div>
                  )}
                  <div className="space-y-1">
                    <div>
                      <span className="text-gray-400">ID:</span> <span className="font-mono">{selectedImage.id}</span>
                    </div>
                    <div className="break-all">
                      <span className="text-gray-400">File:</span> <span className="font-mono">{selectedImage.filename}</span>
                    </div>
                    <div>
                      <span className="text-gray-400">Type:</span> {selectedImage.generation_type}
                    </div>
                    <div>
                      <span className="text-gray-400">Created:</span> {new Date(selectedImage.created_at).toLocaleString()}
                    </div>
                    <div className="grid grid-cols-2 gap-2">
                      {!isSelectedAudio && (
                        <div>
                          <span className="text-gray-400">Size:</span> {selectedImage.width}x{selectedImage.height}
                        </div>
                      )}
                      <div>
                        <span className="text-gray-400">Seed:</span> {selectedImage.seed}
                      </div>
                    </div>
                    {selectedImage.ancestral_seed != null && selectedImage.ancestral_seed >= 0 && (
                      <div>
                        <span className="text-gray-400">Ancestral Seed:</span> {selectedImage.ancestral_seed}
                      </div>
                    )}
                  </div>
                  <div>
                    <span className="text-gray-400">Prompt:</span>
                    <ClampedText text={selectedImage.prompt ?? ""} />
                  </div>
                {selectedImage.negative_prompt && (
                  <div>
                    <span className="text-gray-400">Negative Prompt:</span>
                    <ClampedText text={selectedImage.negative_prompt} />
                  </div>
                )}
                <div className="space-y-2">
                  {/* Video rows: show video-relevant fields and suppress the
                      image-only steps/cfg/sampler/scheduler (which carry
                      meaningless defaults for video). */}
                  {isSelectedVideo ? (
                    <>
                      <div className="grid grid-cols-2 gap-2">
                        <div>
                          <span className="text-gray-400">Frames:</span>{' '}
                          {formatMetaNumber(selectedImage, "num_frames", 0)}
                        </div>
                        <div>
                          <span className="text-gray-400">FPS:</span>{' '}
                          {formatMetaNumber(selectedImage, "fps", 3)}
                        </div>
                      </div>
                      <div className="grid grid-cols-2 gap-2">
                        <div>
                          <span className="text-gray-400">Duration:</span>{' '}
                          {formatMetaNumber(selectedImage, "duration", 3, " s")}
                        </div>
                        <div>
                          <span className="text-gray-400">Audio:</span>{' '}
                          {(selectedImage.audio_enable ?? selectedImage.parameters?.audio_enable) ? 'on' : 'off'}
                        </div>
                      </div>
                      {/* Video chain provenance (design §13): shown only for a
                          row produced as one segment of a chained long clip.
                          Hashes are truncated for display; the full values are
                          in `parameters`. */}
                      {selectedImage.chain_id && (
                        <div className="space-y-1 rounded border border-gray-700 p-2">
                          <div className="text-gray-400">Video chain</div>
                          <div className="grid grid-cols-2 gap-2">
                            <div>
                              <span className="text-gray-400">Segment:</span>{' '}
                              {/* Stored 0-based (`chain_segment_index`); shown
                                  1-based, the same numbering as the plan editor
                                  and the running-segment readout. */}
                              {Number.isFinite(Number(selectedImage.chain_segment_index))
                                ? Number(selectedImage.chain_segment_index) + 1
                                : '—'}
                              {selectedImage.chain_segment_count
                                ? ` / ${selectedImage.chain_segment_count}`
                                : ''}
                            </div>
                            <div>
                              <span className="text-gray-400">Frames:</span>{' '}
                              {selectedImage.chain_global_frame_start != null
                                ? `${selectedImage.chain_global_frame_start}–${selectedImage.chain_global_frame_end}`
                                : '—'}
                            </div>
                          </div>
                          <div className="grid grid-cols-2 gap-2">
                            <div>
                              <span className="text-gray-400">Plan:</span>{' '}
                              {selectedImage.chain_plan_hash?.slice(0, 12) ?? '—'}
                            </div>
                            <div>
                              <span className="text-gray-400">Prompt mode:</span>{' '}
                              {selectedImage.chain_context_mode ?? '—'}
                            </div>
                          </div>
                          <div className="break-all">
                            <span className="text-gray-400">Chain ID:</span> {selectedImage.chain_id}
                          </div>
                          {selectedImage.chain_root_prompt_hash && (
                            <div>
                              <span className="text-gray-400">Root prompt:</span>{' '}
                              {selectedImage.chain_root_prompt_hash.slice(0, 12)}
                            </div>
                          )}
                        </div>
                      )}
                    </>
                  ) : isSelectedAudio ? (
                    <>
                      <div className="grid grid-cols-2 gap-2">
                        <div>
                          <span className="text-gray-400">Duration:</span>{' '}
                          {formatMetaNumber(selectedImage, "duration", 3, " s")}
                        </div>
                        <div>
                          <span className="text-gray-400">Sample Rate:</span>{' '}
                          {formatMetaNumber(selectedImage, "sample_rate", 0, " Hz")}
                        </div>
                      </div>
                      {selectedImage.parameters?.lyrics && (
                        <div>
                          <span className="text-gray-400">Lyrics:</span>
                          <ClampedText text={String(selectedImage.parameters.lyrics)} className="whitespace-pre-wrap" />
                        </div>
                      )}
                      {selectedImage.parameters?.ace_music_plan && (
                        <>
                          <details className="text-xs text-gray-300">
                            <summary className="cursor-pointer">ACE Music plan</summary>
                            <pre className="mt-2 max-h-64 overflow-y-auto whitespace-pre-wrap break-words">{selectedImage.parameters.ace_music_plan}</pre>
                          </details>
                          {selectedImage.parameters.ace_music_abc_text && (
                            <details className="text-xs text-gray-300">
                              <summary className="cursor-pointer">ABC score</summary>
                              <pre className="mt-2 max-h-64 overflow-y-auto whitespace-pre-wrap break-words">{selectedImage.parameters.ace_music_abc_text}</pre>
                            </details>
                          )}
                          <details className="text-xs text-gray-300">
                            <summary className="cursor-pointer">ACE Music effective settings</summary>
                            <pre className="mt-2 max-h-64 overflow-y-auto whitespace-pre-wrap break-words">{JSON.stringify({
                              condition: selectedImage.parameters.ace_music_condition,
                              settings: selectedImage.parameters.ace_music_effective_config,
                              timings: selectedImage.parameters.ace_music_timings,
                            }, null, 2)}</pre>
                          </details>
                        </>
                      )}
                      {selectedImage.parameters?.yue2_cot && (
                        <details className="text-xs text-gray-300">
                          <summary className="cursor-pointer">YuE2 planning and effective settings</summary>
                          <pre className="mt-2 max-h-64 overflow-y-auto whitespace-pre-wrap break-words">{JSON.stringify({
                            planning: selectedImage.parameters.yue2_cot,
                            abc: selectedImage.parameters.yue2_abc_text,
                            truncated: selectedImage.parameters.yue2_truncated,
                            settings: selectedImage.parameters.yue2_effective_config,
                            timings: selectedImage.parameters.yue2_timings,
                          }, null, 2)}</pre>
                        </details>
                      )}
                    </>
                  ) : (
                    <>
                      <div className="grid grid-cols-2 gap-2">
                        <div>
                          <span className="text-gray-400">Steps:</span> {selectedImage.steps}
                        </div>
                        <div>
                          <span className="text-gray-400">CFG Scale:</span> {selectedImage.cfg_scale}
                        </div>
                      </div>
                      <div className="grid grid-cols-2 gap-2">
                        <div>
                          <span className="text-gray-400">Sampler:</span> {selectedImage.parameters?.sampler || selectedImage.sampler}
                        </div>
                        <div>
                          <span className="text-gray-400">Scheduler:</span> {selectedImage.parameters?.schedule_type || 'uniform'}
                        </div>
                      </div>
                      {/* Anima / SenseNova flow-matching time-shift; absent for every other architecture */}
                      {selectedImage.parameters?.timestep_shift !== undefined
                        && (
                        <div>
                          <span className="text-gray-400">Timestep Shift:</span> {selectedImage.parameters.timestep_shift}
                          {selectedImage.parameters?.anima_effective_shift !== undefined &&
                            selectedImage.parameters.anima_effective_shift !== selectedImage.parameters.timestep_shift && (
                            <span className="text-sky-300/90"> (eff. {selectedImage.parameters.anima_effective_shift})</span>
                          )}
                        </div>
                      )}
                      {/* SenseNova U1.5 second CFG scale; absent for every other architecture */}
                      {selectedImage.parameters?.img_cfg_scale !== undefined
                        && selectedImage.parameters.img_cfg_scale !== imgCfgScaleDefault && (
                        <div>
                          <span className="text-gray-400">Image CFG Scale:</span> {selectedImage.parameters.img_cfg_scale}
                        </div>
                      )}
                      {/* SenseNova U1.5 CFG-overshoot clamp; absent for every other architecture */}
                      {selectedImage.parameters?.cfg_norm !== undefined
                        && selectedImage.parameters.cfg_norm !== cfgNormDefault && (
                        <div>
                          <span className="text-gray-400">CFG Norm:</span> {selectedImage.parameters.cfg_norm}
                        </div>
                      )}
                    </>
                  )}
                  {/* Advanced CFG parameters */}
                  {selectedImage.cfg_schedule_type && selectedImage.cfg_schedule_type !== 'constant' && (
                    <div>
                      <span className="text-gray-400">CFG Schedule:</span> {selectedImage.cfg_schedule_type} (min: {selectedImage.cfg_schedule_min}, max: {selectedImage.cfg_schedule_max ?? selectedImage.cfg_scale})
                      {selectedImage.cfg_schedule_type === 'quadratic' && selectedImage.cfg_schedule_power && ` power: ${selectedImage.cfg_schedule_power}`}
                    </div>
                  )}
                  {selectedImage.cfg_rescale_snr_alpha && parseFloat(selectedImage.cfg_rescale_snr_alpha) > 0 && (
                    <div>
                      <span className="text-gray-400">Branch-ratio alpha (legacy SNR):</span> {selectedImage.cfg_rescale_snr_alpha}
                    </div>
                  )}
                  {selectedImage.dynamic_threshold_percentile && parseFloat(selectedImage.dynamic_threshold_percentile) > 0 && (
                    <div>
                      <span className="text-gray-400">Raw prediction clip:</span> {selectedImage.dynamic_threshold_percentile}% (minimum magnitude: {selectedImage.dynamic_threshold_mimic_scale})
                    </div>
                  )}
                  {/* NAG parameters */}
                  {Number(selectedImage.initial_noise_lowfreq_strength ?? 0) > 0 && <div>
                    <span className="text-gray-400">Initial noise low-frequency field:</span> {selectedImage.initial_noise_lowfreq_strength} (grid {selectedImage.initial_noise_lowfreq_grid})
                  </div>}
                  {selectedImage.cfg_guidance_interval_enabled === 'True' && <div>
                    <span className="text-gray-400">CFG guidance interval:</span> sigma ≤ {selectedImage.cfg_guidance_interval_sigma_max}
                  </div>}
                  {selectedImage.negative_attention_routing === 'True' && <div>
                    <span className="text-gray-400">Negative attention routing:</span> strength {selectedImage.negative_attention_scale || "1.0"}
                  </div>}
                  {selectedImage.cfg_initial_update_enabled === 'True' && <div>
                    <span className="text-gray-400">Initial CFG update limit:</span> RMS {selectedImage.cfg_initial_update_max_rms}, sigma ≥ {selectedImage.cfg_initial_update_sigma_min}
                  </div>}
                  {selectedImage.nag_enable === 'True' && (
                    <div>
                      <span className="text-gray-400">NAG:</span> scale: {selectedImage.nag_scale || 5.0}, tau: {selectedImage.nag_tau || 3.5}, alpha: {selectedImage.nag_alpha || 0.25}, sigma_end: {selectedImage.nag_sigma_end || 3.0}
                    </div>
                  )}
                  {selectedImage.color_flatten_strength && parseFloat(selectedImage.color_flatten_strength) > 0 && (
                    <div>
                      <span className="text-gray-400">Color Flatten:</span> {selectedImage.color_flatten_strength}{colorFlattenWasApplied(selectedImage.parameters) === false ? " (not applied)" : ""}
                    </div>
                  )}
                  {selectedImage.vae_drift_correction === 'True' && (
                    <div>
                      <span className="text-gray-400">VAE Drift Correction:</span> enabled{vaeDriftCorrectionWasApplied(selectedImage.parameters) === false ? " (not applied)" : ""}
                    </div>
                  )}
                  {(selectedImage.parameters?.flatten_in_loop === true || selectedImage.flatten_in_loop?.toLowerCase() === 'true') && (
                    <div>
                      <span className="text-gray-400">In-loop Background Flatten:</span> last {selectedImage.parameters?.flatten_in_loop_last_steps ?? selectedImage.flatten_in_loop_last_steps ?? "?"} steps, min region {selectedImage.parameters?.flatten_in_loop_min_region ?? selectedImage.flatten_in_loop_min_region ?? "?"}{inLoopFlattenWasApplied(selectedImage.parameters) === false ? " (not applied)" : ""}
                    </div>
                  )}
                  {Array.isArray(selectedImage.parameters?.loras) && selectedImage.parameters.loras.length > 0 ? (
                    <div>
                      <span className="text-gray-400">LoRA:</span>{' '}
                      {selectedImage.parameters.loras
                        .map((l: any) => {
                          const name = l?.path ? l.path.split(/[\\/]/).pop() : (l?.name || '');
                          const weight = l?.strength ?? l?.weight;
                          return weight !== undefined && weight !== null ? `${name} (${weight})` : name;
                        })
                        .filter(Boolean)
                        .join(', ')}
                    </div>
                  ) : selectedImage.lora_names && (
                    <div>
                      <span className="text-gray-400">LoRA:</span> {selectedImage.lora_names}
                    </div>
                  )}
                  {selectedImage.model_name && (
                    <div>
                      <span className="text-gray-400">Model:</span> {selectedImage.model_name}
                    </div>
                  )}
                  {selectedImage.model_hash && (
                    <div>
                      <span className="text-gray-400">Model Hash:</span>{' '}
                      <span className="text-xs text-gray-100 font-mono" title={selectedImage.model_hash}>
                        {selectedImage.model_hash.substring(0, 16)}...
                      </span>
                    </div>
                  )}
                  {selectedImage.model_variant && (
                    <div>
                      <span className="text-gray-400">Variant:</span> {selectedImage.model_variant}
                    </div>
                  )}
                  {/* The merged pair behind a "hybrid" variant. Model Hash above
                      is the base file's, so it repeats across every hybrid on
                      one base; the digest is what separates them. */}
                  {selectedImage.model_hybrid_overlay && (
                    <div>
                      <span className="text-gray-400">Merged from:</span>{' '}
                      {selectedImage.model_hybrid_base} + {selectedImage.model_hybrid_overlay}
                    </div>
                  )}
                  {selectedImage.model_hybrid_block_range && (
                    <div>
                      <span className="text-gray-400">Overlay:</span>{' '}
                      {selectedImage.model_hybrid_preset} · blocks{' '}
                      {selectedImage.model_hybrid_block_range}
                      {selectedImage.model_hybrid_final_adaln_from_overlay ? ' + final AdaLN' : ''}
                      {selectedImage.model_hybrid_quantization
                        ? ` · ${selectedImage.model_hybrid_quantization}`
                        : ''}
                    </div>
                  )}
                  {selectedImage.model_hybrid_digest && (
                    <div>
                      <span className="text-gray-400">Merge Digest:</span>{' '}
                      <span
                        className="text-xs text-gray-100 font-mono"
                        title={selectedImage.model_hybrid_digest}
                      >
                        {selectedImage.model_hybrid_digest.substring(0, 16)}...
                      </span>
                    </div>
                  )}
                  {selectedImage.vision_encoder_name && (
                    <div>
                      <span className="text-gray-400">Vision Encoder:</span>{' '}
                      <span className="text-xs text-white">{selectedImage.vision_encoder_name}</span>
                    </div>
                  )}
                  {selectedImage.vision_encoder_hash && (
                    <div>
                      <span className="text-gray-400">VE Hash:</span>{' '}
                      <span className="text-xs text-gray-100 font-mono" title={selectedImage.vision_encoder_hash}>
                        {selectedImage.vision_encoder_hash.substring(0, 16)}...
                      </span>
                    </div>
                  )}
                  {selectedImage.vae_name && (
                    <div>
                      <span className="text-gray-400">VAE:</span>{' '}
                      <span className="text-xs text-white font-mono" title={selectedImage.vae_name}>{selectedImage.vae_name}</span>
                    </div>
                  )}
                  {selectedImage.vae_hash && (
                    <div>
                      <span className="text-gray-400">VAE Hash:</span>{' '}
                      <span className="text-xs text-gray-100 font-mono" title={selectedImage.vae_hash}>
                        {selectedImage.vae_hash.substring(0, 16)}...
                      </span>
                    </div>
                  )}
                  {selectedImage.fp8_gemm && (
                    <div>
                      <span className="text-gray-400">FP8 GEMM:</span>{' '}
                      <span className="text-xs text-white font-mono" title={selectedImage.fp8_gemm}>{selectedImage.fp8_gemm}</span>
                    </div>
                  )}
                  {selectedImage.quantized_gemm_mode && (
                    <div>
                      <span className="text-gray-400">Quantized GEMM (requested):</span>{' '}
                      <span className="text-xs text-white font-mono">{selectedImage.quantized_gemm_mode}</span>
                    </div>
                  )}
                  {selectedImage.unet_quantization && (
                    <div>
                      <span className="text-gray-400">U-Net Quantization:</span> {selectedImage.unet_quantization}
                    </div>
                  )}
                  {selectedImage.effective_warnings && (
                    <div>
                      <span className="text-gray-400">Effective Warnings:</span>{' '}
                      {(() => {
                        let ws: any = selectedImage.effective_warnings;
                        if (typeof ws === 'string') { try { ws = JSON.parse(ws); } catch { ws = []; } }
                        if (!Array.isArray(ws) || ws.length === 0) return null;
                        return (
                          <ul className="mt-1 list-disc list-inside text-xs text-amber-300">
                            {ws.map((w: any, i: number) => (
                              <li key={i}>{typeof w === 'string' ? w : w.message}</li>
                            ))}
                          </ul>
                        );
                      })()}
                    </div>
                  )}
                </div>

                {/* Acceleration / determinism-affecting settings */}
                {(selectedImage.parameters?.spectrum_enable ||
                  selectedImage.parameters?.fbcache_enable ||
                  selectedImage.parameters?.attention_type ||
                  selectedImage.parameters?.attention_impl ||
                  (selectedImage.parameters?.prompt_chunking_mode && selectedImage.parameters.prompt_chunking_mode !== 'a1111') ||
                  (selectedImage.parameters?.max_prompt_chunks !== undefined && selectedImage.parameters.max_prompt_chunks > 0) ||
                  (selectedImage.parameters?.text_encoder_quantization && selectedImage.parameters.text_encoder_quantization !== 'none') ||
                  selectedImage.parameters?.use_tipo ||
                  selectedImage.parameters?.sensenova_mot_phase_eviction ||
                  selectedImage.parameters?.sensenova_kv_cache_streaming ||
                  (selectedImage.parameters?.original_size_w > 0) ||
                  (selectedImage.parameters?.original_size_h > 0) ||
                  (selectedImage.parameters?.original_size_scale !== undefined && selectedImage.parameters.original_size_scale !== 1.0)) && (
                  <div className="border-t border-gray-700 pt-3">
                    <span className="text-gray-400 font-medium">Acceleration:</span>
                    <div className="mt-2 space-y-2 text-xs">
                      {selectedImage.parameters?.spectrum_enable && (
                        <div>
                          <span className="text-gray-500">Spectrum forecasting:</span> enabled (w: {selectedImage.parameters.spectrum_w}, m: {selectedImage.parameters.spectrum_m}, lam: {selectedImage.parameters.spectrum_lam}, warmup: {selectedImage.parameters.spectrum_warmup_steps}, window: {selectedImage.parameters.spectrum_window_size}, flex: {selectedImage.parameters.spectrum_flex_window}, tail: {selectedImage.parameters.spectrum_tail}, mode: {selectedImage.parameters.spectrum_feature_mode}, cache_branch: {selectedImage.parameters.spectrum_cache_branch}, max_cache: {selectedImage.parameters.spectrum_max_cache})
                        </div>
                      )}
                      {selectedImage.parameters?.fbcache_enable && (
                        <div>
                          <span className="text-gray-500">FBCache:</span> enabled (threshold: {selectedImage.parameters.fbcache_threshold}, warmup: {selectedImage.parameters.fbcache_warmup_steps}{selectedImage.parameters.fbcache_cache_branch !== undefined ? `, cache_branch: ${selectedImage.parameters.fbcache_cache_branch}` : ''})
                        </div>
                      )}
                      {selectedImage.parameters?.attention_type && (
                        <div>
                          <span className="text-gray-500">Attention type:</span> {selectedImage.parameters.attention_type}
                          {selectedImage.parameters?.attention_backend &&
                            selectedImage.parameters.attention_backend !== selectedImage.parameters.attention_type && (
                            <span className="text-gray-500"> (ran: {selectedImage.parameters.attention_backend})</span>
                          )}
                        </div>
                      )}
                      {selectedImage.parameters?.attention_impl && (
                        <div>
                          <span className="text-gray-500">Attention impl:</span> {selectedImage.parameters.attention_impl}
                        </div>
                      )}
                      {selectedImage.parameters?.prompt_chunking_mode && selectedImage.parameters.prompt_chunking_mode !== 'a1111' && (
                        <div>
                          <span className="text-gray-500">Prompt chunking:</span> {selectedImage.parameters.prompt_chunking_mode}{selectedImage.parameters.max_prompt_chunks > 0 ? ` (max: ${selectedImage.parameters.max_prompt_chunks})` : ''}
                        </div>
                      )}
                      {(selectedImage.parameters?.prompt_chunking_mode === 'a1111' || selectedImage.parameters?.prompt_chunking_mode === undefined) && selectedImage.parameters?.max_prompt_chunks > 0 && (
                        <div>
                          <span className="text-gray-500">Max prompt chunks:</span> {selectedImage.parameters.max_prompt_chunks}
                        </div>
                      )}
                      {selectedImage.parameters?.text_encoder_quantization && selectedImage.parameters.text_encoder_quantization !== 'none' && (
                        <div>
                          <span className="text-gray-500">TE Quantization:</span> {selectedImage.parameters.text_encoder_quantization}
                        </div>
                      )}
                      {selectedImage.parameters?.use_tipo && (
                        <div>
                          <span className="text-gray-500">TIPO:</span> enabled
                        </div>
                      )}
                      {selectedImage.parameters?.sensenova_mot_phase_eviction && (
                        <div>
                          <span className="text-gray-500">SenseNova phase eviction:</span> enabled
                        </div>
                      )}
                      {selectedImage.parameters?.sensenova_kv_cache_streaming && (
                        <div>
                          <span className="text-gray-500">SenseNova KV cache streaming:</span> enabled
                        </div>
                      )}
                      {(selectedImage.parameters?.original_size_w > 0 || selectedImage.parameters?.original_size_h > 0 || (selectedImage.parameters?.original_size_scale !== undefined && selectedImage.parameters.original_size_scale !== 1.0)) && (
                        <div>
                          <span className="text-gray-500">Original size:</span> {selectedImage.parameters?.original_size_w || 0} x {selectedImage.parameters?.original_size_h || 0}{selectedImage.parameters?.original_size_scale !== undefined && selectedImage.parameters.original_size_scale !== 1.0 ? ` (scale: ${selectedImage.parameters.original_size_scale})` : ''}
                        </div>
                      )}
                    </div>
                  </div>
                )}

                {/* Generation timing (informational) */}
                {selectedImage.parameters?.dit_rewiring_actual && (
                  <details className="mt-3 text-xs text-gray-300">
                    <summary className="cursor-pointer">Residual U-Net used for this image</summary>
                    <pre className="mt-2 whitespace-pre-wrap break-all">{typeof selectedImage.parameters.dit_rewiring_actual === "string"
                      ? selectedImage.parameters.dit_rewiring_actual
                      : JSON.stringify(selectedImage.parameters.dit_rewiring_actual, null, 2)}</pre>
                  </details>
                )}
                {selectedImage.parameters?.sparse_attention_actual && (
                  <details className="border-t border-gray-700 pt-3 text-xs">
                    <summary className="cursor-pointer text-sky-300">Sparse attention execution</summary>
                    <pre className="mt-2 whitespace-pre-wrap break-all">{typeof selectedImage.parameters.sparse_attention_actual === "string"
                      ? selectedImage.parameters.sparse_attention_actual : JSON.stringify(selectedImage.parameters.sparse_attention_actual, null, 2)}</pre>
                  </details>
                )}
                {selectedImage.parameters?.moss_image_actual && (
                  <pre className="mt-2 whitespace-pre-wrap break-all">{typeof selectedImage.parameters.moss_image_actual === "string"
                    ? selectedImage.parameters.moss_image_actual : JSON.stringify(selectedImage.parameters.moss_image_actual, null, 2)}</pre>
                )}
                {selectedImage.parameters?.ming_image_01_actual && (
                  <details className="border-t border-gray-700 pt-3 text-xs">
                    <summary className="cursor-pointer text-sky-300">Ming native profile / layer role and group</summary>
                    <pre className="mt-2 whitespace-pre-wrap break-all">{typeof selectedImage.parameters.ming_image_01_actual === "string"
                      ? selectedImage.parameters.ming_image_01_actual
                      : JSON.stringify(selectedImage.parameters.ming_image_01_actual, null, 2)}</pre>
                  </details>
                )}
                {selectedImage.parameters?.qwen_image_21_partition_actual && (
                  <div className="border-t border-gray-700 pt-3 text-xs">
                    <span className="text-gray-400 font-medium">Qwen partition layout:</span>
                    <pre className="mt-2 whitespace-pre-wrap break-all">{typeof selectedImage.parameters.qwen_image_21_partition_actual === "string"
                      ? selectedImage.parameters.qwen_image_21_partition_actual
                      : JSON.stringify(selectedImage.parameters.qwen_image_21_partition_actual, null, 2)}</pre>
                  </div>
                )}
                {selectedImage.parameters?.anima_partition_actual && (
                  <div className="border-t border-gray-700 pt-3 text-xs">
                    <span className="text-gray-400 font-medium">Anima partition layout:</span>
                    <pre className="mt-2 whitespace-pre-wrap break-all">{typeof selectedImage.parameters.anima_partition_actual === "string"
                      ? selectedImage.parameters.anima_partition_actual
                      : JSON.stringify(selectedImage.parameters.anima_partition_actual, null, 2)}</pre>
                  </div>
                )}
                {selectedImage.parameters?.ming_image_01_partition_actual && (
                  <div className="border-t border-gray-700 pt-3 text-xs">
                    <span className="text-gray-400 font-medium">Ming partition layout:</span>
                    <pre className="mt-2 whitespace-pre-wrap break-all">{typeof selectedImage.parameters.ming_image_01_partition_actual === "string"
                      ? selectedImage.parameters.ming_image_01_partition_actual
                      : JSON.stringify(selectedImage.parameters.ming_image_01_partition_actual, null, 2)}</pre>
                  </div>
                )}
                {(selectedImage.parameters?.generation_time !== undefined ||
                  selectedImage.parameters?.time_text_encode !== undefined ||
                  selectedImage.parameters?.time_denoise !== undefined ||
                  selectedImage.parameters?.time_vae_decode !== undefined) && (
                  <div className="border-t border-gray-700 pt-3">
                    <span className="text-gray-400 font-medium">Timing:</span>
                    <div className="mt-2 space-y-2 text-xs">
                      {selectedImage.parameters?.generation_time !== undefined && (
                        <div>
                          <span className="text-gray-500">Total:</span> {selectedImage.parameters.generation_time}s
                        </div>
                      )}
                      {selectedImage.parameters?.time_text_encode !== undefined && (
                        <div>
                          <span className="text-gray-500">Text encode:</span> {selectedImage.parameters.time_text_encode}s
                        </div>
                      )}
                      {selectedImage.parameters?.time_denoise !== undefined && (
                        <div>
                          <span className="text-gray-500">Denoise:</span> {selectedImage.parameters.time_denoise}s
                        </div>
                      )}
                      {selectedImage.parameters?.time_vae_decode !== undefined && (
                        <div>
                          <span className="text-gray-500">VAE decode:</span> {selectedImage.parameters.time_vae_decode}s
                        </div>
                      )}
                    </div>
                  </div>
                )}

                {/* Upscale Parameters */}
                {selectedImage.generation_type === 'upscale' && (
                  <div className="border-t border-gray-700 pt-3">
                    <span className="text-gray-400 font-medium">Upscale Parameters:</span>
                    <div className="mt-2 space-y-2 text-xs">
                      {selectedImage.upscaler_backend && (
                        <div>
                          <span className="text-gray-500">Backend:</span> {selectedImage.upscaler_backend}
                        </div>
                      )}
                      {selectedImage.upscaler_model && (
                        <div>
                          <span className="text-gray-500">Model:</span> {selectedImage.upscaler_model}
                        </div>
                      )}
                      {selectedImage.upscaler_model_hash && (
                        <div>
                          <span className="text-gray-500">Model Hash:</span> {selectedImage.upscaler_model_hash.substring(0, 12)}...
                        </div>
                      )}
                      {selectedImage.scale_factor && (
                        <div>
                          <span className="text-gray-500">Scale Factor:</span> {selectedImage.scale_factor}
                        </div>
                      )}
                      {selectedImage.pil_resample && (
                        <div>
                          <span className="text-gray-500">Resample:</span> {selectedImage.pil_resample}
                        </div>
                      )}
                      {selectedImage.tile_size && (
                        <div>
                          <span className="text-gray-500">Tile Size:</span> {selectedImage.tile_size}
                        </div>
                      )}
                      {selectedImage.tile_overlap && (
                        <div>
                          <span className="text-gray-500">Tile Overlap:</span> {selectedImage.tile_overlap}
                        </div>
                      )}
                      {selectedImage.rtx_vsr_quality && (
                        <div>
                          <span className="text-gray-500">RTX VSR Quality:</span> {selectedImage.rtx_vsr_quality}
                        </div>
                      )}
                      {selectedImage.diffusion_denoising_strength && (
                        <div>
                          <span className="text-gray-500">Denoising Strength:</span> {selectedImage.diffusion_denoising_strength}
                        </div>
                      )}
                      {selectedImage.diffusion_pre_upscale_mode && (
                        <div>
                          <span className="text-gray-500">Pre-upscale Mode:</span> {selectedImage.diffusion_pre_upscale_mode}
                        </div>
                      )}
                      {selectedImage.source_image_hash && (
                        <div>
                          <span className="text-gray-500">Source Image Hash:</span> {selectedImage.source_image_hash.substring(0, 12)}...
                        </div>
                      )}
                    </div>
                  </div>
                )}

                {selectedImage.parameters?.use_torch_compile !== undefined && (
                  <div className="text-xs">
                    <span className="text-gray-500">torch.compile:</span> {selectedImage.parameters.use_torch_compile ? "Enabled" : "Disabled"}{selectedImage.parameters.use_torch_compile && generationCompileWasApplied(selectedImage.parameters) === false ? " (not applied)" : ""}
                  </div>
                )}

                {/* img2img/Inpaint Parameters */}
                {(selectedImage.generation_type === 'img2img' || selectedImage.generation_type === 'inpaint') && (
                  <div className="border-t border-gray-700 pt-3">
                    <span className="text-gray-400 font-medium">{selectedImage.generation_type === 'inpaint' ? 'Inpaint' : 'img2img'} Parameters:</span>
                    <div className="mt-2 space-y-2 text-xs">
                      {selectedImage.parameters?.denoising_strength !== undefined && (
                        <div>
                          <span className="text-gray-500">Denoising Strength:</span> {selectedImage.parameters.denoising_strength}
                        </div>
                      )}
                      {selectedImage.parameters?.img2img_fix_steps !== undefined && (
                        <div>
                          <span className="text-gray-500">Fix Steps:</span> {selectedImage.parameters.img2img_fix_steps ? 'Yes' : 'No'}
                        </div>
                      )}
                      {selectedImage.generation_type === 'inpaint' && (
                        <>
                          {selectedImage.parameters?.mask_blur !== undefined && (
                            <div>
                              <span className="text-gray-500">Mask Blur:</span> {selectedImage.parameters.mask_blur}
                            </div>
                          )}
                          {/* Note: Inpaint Full Res is not implemented in backend
                          {selectedImage.parameters?.inpaint_full_res !== undefined && (
                            <div>
                              <span className="text-gray-500">Inpaint Full Res:</span> {selectedImage.parameters.inpaint_full_res ? 'Yes' : 'No'}
                            </div>
                          )}
                          {selectedImage.parameters?.inpaint_full_res_padding !== undefined && selectedImage.parameters.inpaint_full_res && (
                            <div>
                              <span className="text-gray-500">Full Res Padding:</span> {selectedImage.parameters.inpaint_full_res_padding}
                            </div>
                          )}
                          */}
                          {Number(selectedImage.parameters?.inpaint_soft_edge ?? 0) > 0 && (
                            <div>
                              <span className="text-gray-500">Soft Edge:</span> {selectedImage.parameters.inpaint_soft_edge}px, sigma ≤ {selectedImage.parameters.inpaint_soft_edge_max_sigma}
                            </div>
                          )}
                          {selectedImage.parameters?.inpaint_fill_mode !== undefined && (
                            <div>
                              <span className="text-gray-500">Fill Mode:</span> {selectedImage.parameters.inpaint_fill_mode}{selectedImage.parameters.inpaint_fill_mode !== "original" && inpaintFillWasApplied(selectedImage.parameters) === false ? " (not applied)" : ""}
                            </div>
                          )}
                          {selectedImage.parameters?.inpaint_fill_strength !== undefined && selectedImage.parameters.inpaint_fill_mode !== 'original' && (
                            <div>
                              <span className="text-gray-500">Fill Strength:</span> {selectedImage.parameters.inpaint_fill_strength}
                            </div>
                          )}
                          {selectedImage.parameters?.inpaint_blur_strength !== undefined && selectedImage.parameters.inpaint_fill_mode === 'blur' && (
                            <div>
                              <span className="text-gray-500">Blur Strength:</span> {selectedImage.parameters.inpaint_blur_strength}
                            </div>
                          )}
                        </>
                      )}
                    </div>
                  </div>
                )}

                {/* Outpaint Parameters */}
                {selectedImage.generation_type === 'outpaint' && (
                  <div className="border-t border-gray-700 pt-3">
                    <span className="text-gray-400 font-medium">Outpaint Parameters:</span>
                    <div className="mt-2 space-y-3 text-xs">
                      {/* Placement */}
                      <div className="space-y-2">
                        <span className="text-gray-500 font-medium">Placement:</span>
                        <div className="mt-1 space-y-2">
                          {(selectedImage.parameters?.canvas_width !== undefined || selectedImage.parameters?.canvas_height !== undefined) && (
                            <div>
                              <span className="text-gray-500">Canvas Size:</span> {selectedImage.parameters?.canvas_width}x{selectedImage.parameters?.canvas_height}
                            </div>
                          )}
                          {(selectedImage.parameters?.place_x !== undefined || selectedImage.parameters?.place_y !== undefined) && (
                            <div>
                              <span className="text-gray-500">Placement Offset:</span> ({selectedImage.parameters?.place_x}, {selectedImage.parameters?.place_y})
                            </div>
                          )}
                          {(selectedImage.parameters?.place_width !== undefined || selectedImage.parameters?.place_height !== undefined) && (
                            <div>
                              <span className="text-gray-500">Placement Size:</span> {selectedImage.parameters?.place_width}x{selectedImage.parameters?.place_height}
                            </div>
                          )}
                          {((selectedImage.parameters?.input_crop_w ?? 0) > 0 || (selectedImage.parameters?.input_crop_h ?? 0) > 0) && (
                            <div>
                              <span className="text-gray-500">Input Crop:</span> ({selectedImage.parameters?.input_crop_x ?? 0}, {selectedImage.parameters?.input_crop_y ?? 0}) {selectedImage.parameters?.input_crop_w}x{selectedImage.parameters?.input_crop_h}
                            </div>
                          )}
                          {selectedImage.parameters?.outpaint_fill_mode !== undefined && (
                            <div>
                              <span className="text-gray-500">Fill Mode:</span> {selectedImage.parameters.outpaint_fill_mode}
                            </div>
                          )}
                          {selectedImage.parameters?.denoising_strength !== undefined && (
                            <div>
                              <span className="text-gray-500">Denoising Strength:</span> {selectedImage.parameters.denoising_strength}
                            </div>
                          )}
                          {selectedImage.parameters?.img2img_fix_steps !== undefined && (
                            <div>
                              <span className="text-gray-500">Fix Steps:</span> {selectedImage.parameters.img2img_fix_steps ? 'Yes' : 'No'}
                            </div>
                          )}
                          {selectedImage.parameters?.mask_blur !== undefined && (
                            <div>
                              <span className="text-gray-500">Mask Blur:</span> {selectedImage.parameters.mask_blur}
                            </div>
                          )}
                        </div>
                      </div>

                      {/* Preserve / Seam */}
                      {(
                        (selectedImage.parameters?.outpaint_preserve_mode !== undefined && selectedImage.parameters.outpaint_preserve_mode !== 'exact') ||
                        selectedImage.parameters?.outpaint_seam_fix !== undefined ||
                        !!selectedImage.parameters?.outpaint_seam_membrane ||
                        (selectedImage.parameters?.outpaint_seam_tone_strength ?? 0) > 0 ||
                        (selectedImage.parameters?.outpaint_seam_offset_prop ?? 0) > 0 ||
                        (selectedImage.parameters?.outpaint_paste_feather_px ?? 0) > 0
                      ) && (
                        <div className="space-y-2 border-t border-gray-800 pt-2">
                          <span className="text-gray-500 font-medium">Preserve / Seam:</span>
                          {outpaintReferenceWasApplied(selectedImage.parameters)!==undefined && <p className="text-gray-500">MOSS B3: {outpaintReferenceWasApplied(selectedImage.parameters) ? "applied" : "not applied"}; batch captures: {outpaintReferenceCaptureCount(selectedImage.parameters) ?? "unknown"}</p>}
                          {outpaintCommitFrontWasApplied(selectedImage.parameters)!==undefined && <p className="text-gray-500">MOSS commitment front: {outpaintCommitFrontWasApplied(selectedImage.parameters) ? "applied" : "not applied"}</p>}
                          {outpaintResamplingWasApplied(selectedImage.parameters)!==undefined && <p className="text-gray-500">MOSS B2: {outpaintResamplingWasApplied(selectedImage.parameters) ? "applied" : "not applied"}; visits: {outpaintResamplingVisits(selectedImage.parameters) ?? "unknown"}</p>}
                          {outpaintContinuityWasApplied(selectedImage.parameters)!==undefined && <p className="text-gray-500">MOSS B1: {outpaintContinuityWasApplied(selectedImage.parameters) ? "applied" : "not applied"}; unpinned preview: {outpaintUnpinnedPreviewWasApplied(selectedImage.parameters) ? "used" : "not used"}</p>}
                          {outpaintReconciliationWasApplied(selectedImage.parameters)!==undefined && <p className="text-gray-500">MOSS effective preserve: {outpaintEffectivePreserveMode(selectedImage.parameters)}{outpaintReconciliationWasApplied(selectedImage.parameters)===false ? " (not applied)" : ""}</p>}
                          <div className="mt-1 space-y-2">
                            {selectedImage.parameters?.outpaint_preserve_mode !== undefined && selectedImage.parameters.outpaint_preserve_mode !== 'exact' && (
                              <div>
                                <span className="text-gray-500">Preserve Mode:</span> {selectedImage.parameters.outpaint_preserve_mode}
                              </div>
                            )}
                            {selectedImage.parameters?.outpaint_seam_fix !== undefined && (
                              <div>
                                <span className="text-gray-500">Seam Fix (exposure harmonizer):</span> {selectedImage.parameters.outpaint_seam_fix ? 'Yes' : 'No'}
                              </div>
                            )}
                            {!!selectedImage.parameters?.outpaint_seam_membrane && (
                              <div>
                                <span className="text-gray-500">Seam Membrane:</span> Yes
                                {(selectedImage.parameters?.outpaint_seam_membrane_band ?? 0) > 0 && ` (band: ${selectedImage.parameters.outpaint_seam_membrane_band}px)`}
                              </div>
                            )}
                            {(selectedImage.parameters?.outpaint_seam_tone_strength ?? 0) > 0 && (
                              <div>
                                <span className="text-gray-500">Seam Tone Strength:</span> {selectedImage.parameters.outpaint_seam_tone_strength}
                                {(selectedImage.parameters?.outpaint_seam_tone_band ?? 0) > 0 && ` (band: ${selectedImage.parameters.outpaint_seam_tone_band}px)`}
                              </div>
                            )}
                            {(selectedImage.parameters?.outpaint_seam_offset_prop ?? 0) > 0 && (
                              <div>
                                <span className="text-gray-500">Seam Offset Propagation:</span> {selectedImage.parameters.outpaint_seam_offset_prop}
                              </div>
                            )}
                            {(selectedImage.parameters?.outpaint_paste_feather_px ?? 0) > 0 && (
                              <div>
                                <span className="text-gray-500">Paste Feather:</span> {selectedImage.parameters.outpaint_paste_feather_px}px
                              </div>
                            )}
                          </div>
                        </div>
                      )}

                      {/* In-loop continuity */}
                      {(
                        (selectedImage.parameters?.outpaint_boundary_color_strength !== undefined && selectedImage.parameters.outpaint_boundary_color_strength !== 0) ||
                        (selectedImage.parameters?.outpaint_resample_count ?? 1) > 1 ||
                        (selectedImage.parameters?.outpaint_reference_strength ?? 0) > 0 ||
                        (selectedImage.parameters?.outpaint_commit_strength ?? 0) > 0
                      ) && (
                        <div className="space-y-2 border-t border-gray-800 pt-2">
                          <span className="text-gray-500 font-medium">In-loop Continuity:</span>
                          <div className="mt-1 space-y-2">
                            {selectedImage.parameters?.outpaint_boundary_color_strength !== undefined && selectedImage.parameters.outpaint_boundary_color_strength !== 0 && (
                              <div>
                                <span className="text-gray-500">Boundary Color Strength:</span> {selectedImage.parameters.outpaint_boundary_color_strength}
                              </div>
                            )}
                            {(selectedImage.parameters?.outpaint_resample_count ?? 1) > 1 && (
                              <div>
                                <span className="text-gray-500">Resample Count:</span> {selectedImage.parameters.outpaint_resample_count} (jump length: {selectedImage.parameters?.outpaint_jump_length ?? 4})
                              </div>
                            )}
                            {(selectedImage.parameters?.outpaint_reference_strength ?? 0) > 0 && (
                              <div>
                                <span className="text-gray-500">Reference Strength:</span> {selectedImage.parameters.outpaint_reference_strength}
                              </div>
                            )}
                            {(selectedImage.parameters?.outpaint_commit_strength ?? 0) > 0 && (
                              <div>
                                <span className="text-gray-500">Commit Strength:</span> {selectedImage.parameters.outpaint_commit_strength} (near: {selectedImage.parameters?.outpaint_commit_near ?? 0.35}, far: {selectedImage.parameters?.outpaint_commit_far ?? 0.80}, distance: {selectedImage.parameters?.outpaint_commit_distance ?? 32.0})
                              </div>
                            )}
                          </div>
                        </div>
                      )}

                      {/* Region / structure */}
                      {(
                        !!selectedImage.parameters?.region_prompt?.trim?.() ||
                        !!selectedImage.parameters?.region_negative_prompt?.trim?.() ||
                        (selectedImage.parameters?.seam_structure_strength ?? 0) > 0 ||
                        (selectedImage.parameters?.boundary_relax_strength ?? 0) > 0
                      ) && (
                        <div className="space-y-2 border-t border-gray-800 pt-2">
                          <span className="text-gray-500 font-medium">Region / Structure:</span>
                          <div className="mt-1 space-y-2">
                            {(!!selectedImage.parameters?.region_prompt?.trim?.() || !!selectedImage.parameters?.region_negative_prompt?.trim?.()) && (
                              <>
                                {!!selectedImage.parameters?.region_prompt?.trim?.() && (
                                  <div className="break-words">
                                    <span className="text-gray-500">Region Prompt:</span> {selectedImage.parameters.region_prompt}
                                  </div>
                                )}
                                {!!selectedImage.parameters?.region_negative_prompt?.trim?.() && (
                                  <div className="break-words">
                                    <span className="text-gray-500">Region Negative Prompt:</span> {selectedImage.parameters.region_negative_prompt}
                                  </div>
                                )}
                                {selectedImage.parameters?.region_prompt_strength !== undefined && (
                                  <div>
                                    <span className="text-gray-500">Region Prompt Strength:</span> {selectedImage.parameters.region_prompt_strength}{regionalPromptWasApplied(selectedImage.parameters) === false ? " (not applied)" : ""}
                                  </div>
                                )}
                                {selectedImage.parameters?.region_prompt_method !== undefined && (
                                  <div>
                                    <span className="text-gray-500">Region Prompt Method:</span> {selectedImage.parameters.region_prompt_method}{regionalEffectiveMethod(selectedImage.parameters) && regionalEffectiveMethod(selectedImage.parameters) !== selectedImage.parameters.region_prompt_method ? ` → ${regionalEffectiveMethod(selectedImage.parameters)}` : ""}
                                  </div>
                                )}
                                {(selectedImage.parameters?.region_mask_feather ?? 0) > 0 && (
                                  <div>
                                    <span className="text-gray-500">Region Mask Feather:</span> {selectedImage.parameters.region_mask_feather}
                                  </div>
                                )}
                              </>
                            )}
                            {(selectedImage.parameters?.seam_structure_strength ?? 0) > 0 && (
                              <div>
                                <span className="text-gray-500">Seam Structure Strength:</span> {selectedImage.parameters.seam_structure_strength}{seamStructureWasApplied(selectedImage.parameters) === false ? " (not applied)" : ""}
                                {' '}(depth: {selectedImage.parameters?.seam_structure_depth ?? 6.0}, end: {selectedImage.parameters?.seam_structure_end ?? 0.70}, saliency: {selectedImage.parameters?.seam_structure_saliency ?? 2.0}, max area: {selectedImage.parameters?.seam_structure_max_area ?? 0.25})
                              </div>
                            )}
                            {(selectedImage.parameters?.boundary_relax_strength ?? 0) > 0 && (
                              <div>
                                <span className="text-gray-500">Boundary Relax Strength:</span> {selectedImage.parameters.boundary_relax_strength}{boundaryRelaxationWasApplied(selectedImage.parameters) === false ? " (not applied)" : ""}
                                {' '}(width: {selectedImage.parameters?.boundary_relax_width ?? 3.0}, noise: {selectedImage.parameters?.boundary_relax_noise ?? 0.35}, full until: {selectedImage.parameters?.boundary_relax_full_until ?? 0.37}, end: {selectedImage.parameters?.boundary_relax_end ?? 0.55}, paste: {selectedImage.parameters?.boundary_relax_paste ?? 'feather'})
                              </div>
                            )}
                          </div>
                        </div>
                      )}

                      {/* Outpaint ControlNet */}
                      {!!selectedImage.parameters?.outpaint_controlnet_enable && (
                        <div className="space-y-2 border-t border-gray-800 pt-2">
                          <span className="text-gray-500 font-medium">Outpaint ControlNet:</span>
                          <div className="mt-1 space-y-2">
                            {selectedImage.parameters?.outpaint_controlnet_mode !== undefined && (
                              <div>
                                <span className="text-gray-500">Mode:</span> {selectedImage.parameters.outpaint_controlnet_mode}
                              </div>
                            )}
                            {selectedImage.parameters?.outpaint_controlnet_model && (
                              <div className="break-words">
                                <span className="text-gray-500">Model:</span>{' '}
                                <span className="text-gray-200 break-all">{selectedImage.parameters.outpaint_controlnet_model}</span>
                              </div>
                            )}
                            {selectedImage.parameters?.outpaint_controlnet_scale !== undefined && (
                              <div>
                                <span className="text-gray-500">Conditioning Scale:</span> {selectedImage.parameters.outpaint_controlnet_scale}
                              </div>
                            )}
                            {(selectedImage.parameters?.outpaint_controlnet_guidance_start !== undefined || selectedImage.parameters?.outpaint_controlnet_guidance_end !== undefined) && (
                              <div>
                                <span className="text-gray-500">Guidance Window:</span> {selectedImage.parameters?.outpaint_controlnet_guidance_start ?? 0.0} - {selectedImage.parameters?.outpaint_controlnet_guidance_end ?? 0.55}
                              </div>
                            )}
                            {selectedImage.parameters?.outpaint_controlnet_detector !== undefined && (
                              <div>
                                <span className="text-gray-500">Detector:</span> {selectedImage.parameters.outpaint_controlnet_detector}
                              </div>
                            )}
                            {selectedImage.parameters?.outpaint_controlnet_depth !== undefined && (
                              <div>
                                <span className="text-gray-500">Extrapolation Depth:</span> {selectedImage.parameters.outpaint_controlnet_depth}px
                              </div>
                            )}
                            {selectedImage.parameters?.outpaint_controlnet_taper !== undefined && (
                              <div>
                                <span className="text-gray-500">Confidence Taper:</span> {selectedImage.parameters.outpaint_controlnet_taper}
                              </div>
                            )}
                          </div>
                        </div>
                      )}
                    </div>
                  </div>
                )}

                {/* ControlNet Information */}
                {selectedImage.parameters?.controlnet_images && selectedImage.parameters.controlnet_images.length > 0 && (
                  <div className="border-t border-gray-700 pt-3">
                    <span className="text-gray-400 font-medium">ControlNet ({selectedImage.parameters.controlnet_images.length}):</span>
                    <div className="mt-2 space-y-3">
                      {selectedImage.parameters.controlnet_images.map((cn: any, index: number) => (
                        <div key={index} className="bg-gray-800 rounded p-2 text-xs space-y-1 break-words">
                          <div className="break-words">
                            <span className="text-gray-500">Model:</span>{' '}
                            <span className="text-gray-200 break-all">{cn.model_path}</span>
                          </div>
                          <div className="grid grid-cols-2 gap-2">
                            <div>
                              <span className="text-gray-500">Strength:</span> {cn.strength}
                            </div>
                            <div>
                              <span className="text-gray-500">LLLite:</span> {cn.is_lllite ? 'Yes' : 'No'}
                            </div>
                          </div>
                          {(cn.start_step !== 0 || cn.end_step !== 1000) && (
                            <div>
                              <span className="text-gray-500">Step Range:</span> {cn.start_step} - {cn.end_step}
                            </div>
                          )}
                          {cn.image && (
                            <div className="break-words">
                              <span className="text-gray-500">Image Hash:</span>{' '}
                              <button
                                onClick={() => handleSourceImageClick(cn.image)}
                                className="text-blue-400 hover:text-blue-300 font-mono underline break-all"
                                title={`Click to view image\n${cn.image}`}
                              >
                                {typeof cn.image === 'string' ? cn.image.substring(0, 16) : 'N/A'}...
                              </button>
                            </div>
                          )}
                          {cn.prompt && (
                            <div className="break-words">
                              <span className="text-gray-500">Prompt:</span>{' '}
                              <span className="text-gray-300">{cn.prompt}</span>
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {selectedImage.generation_type === "iris_depth" && (
                  <a className="text-blue-400 underline" href={irisDepthDownloadUrl(selectedImage.id)} download>
                    Download relative log depth (.npy)
                  </a>
                )}

                {selectedImage.image_hash && (
                  <div>
                    <span className="text-gray-400">Image Hash: </span>
                    <span className="text-xs text-gray-100 font-mono" title={selectedImage.image_hash}>
                      {selectedImage.image_hash.substring(0, 16)}...
                    </span>
                  </div>
                )}
                {selectedImage.source_image_hash && (
                  <div>
                    <span className="text-gray-400">Source Image Hash: </span>
                    <button
                      onClick={() => handleSourceImageClick(selectedImage.source_image_hash!)}
                      className="text-xs text-blue-400 hover:text-blue-300 font-mono underline"
                      title={`Click to view source image\n${selectedImage.source_image_hash}`}
                    >
                      {selectedImage.source_image_hash.substring(0, 16)}...
                    </button>
                  </div>
                )}
                {selectedImage.ref_images && selectedImage.ref_images.length > 0 && (
                  <div>
                    <span className="text-gray-400">Reference Images ({selectedImage.ref_images.length}): </span>
                    <div className="flex flex-wrap gap-2 mt-1">
                      {selectedImage.ref_images.map((hash: string, index: number) => (
                        <button
                          key={index}
                          onClick={() => handleSourceImageClick(hash)}
                          className="text-xs text-blue-400 hover:text-blue-300 font-mono underline break-all"
                          title={`Click to view reference image ${index + 1}\n${hash}`}
                        >
                          ref{index + 1}: {hash.substring(0, 12)}...
                        </button>
                      ))}
                    </div>
                  </div>
                )}

              </div>
              </Card>
              </div>

              {/* Fixed action panel - Desktop only. Two groups: "Send to"
                  (checkboxes select what to carry over, then the destination
                  buttons) and "Post-edit" (brightness/saturation/color-flatten
                  sliders + Download, which bakes the active edits into the
                  saved file). */}
              <div className="hidden lg:block lg:flex-shrink-0 lg:max-h-[50%] lg:overflow-y-auto">
                <Card>
                  <div className="space-y-2">
                    {/* Send to section */}
                    <div className="space-y-1.5">
                      <span className="text-xs font-medium text-gray-300">Send to</span>
                      <div className="flex items-center gap-2 text-xs">
                        {!isSelectedAudio && !isSelectedVideo && (
                          <label className="flex items-center gap-1 cursor-pointer">
                            <input
                              type="checkbox"
                              checked={sendImage}
                              onChange={(e) => setSendImage(e.target.checked)}
                              className="rounded"
                            />
                            <span className="text-gray-300">Image</span>
                          </label>
                        )}
                        <label className="flex items-center gap-1 cursor-pointer">
                          <input
                            type="checkbox"
                            checked={sendPrompt}
                            onChange={(e) => setSendPrompt(e.target.checked)}
                            className="rounded"
                          />
                          <span className="text-gray-300">Prompt</span>
                        </label>
                        <label className="flex items-center gap-1 cursor-pointer">
                          <input
                            type="checkbox"
                            checked={sendParameters}
                            onChange={(e) => setSendParameters(e.target.checked)}
                            className="rounded"
                          />
                          <span className="text-gray-300">Params</span>
                        </label>
                      </div>
                      {isSelectedAudio ? (
                        <GalleryAudioSendMenu
                          store={audioSendStore}
                          imageId={selectedImage.id}
                          targets={audioTargets}
                          onSend={(target, context) => sendAudioTarget(selectedImage, target, context)}
                          disabled={detailLoading || detailError}
                        />
                      ) : isSelectedVideo ? (
                        <GalleryVideoSendMenu
                          store={videoSendStore}
                          imageId={selectedImage.id}
                          targets={videoTargets}
                          caps={archCapabilities}
                          loadedArch={modelInfo?.type}
                          onSend={(target, context) => sendVideoTarget(selectedImage, target, context)}
                          note={selectedImage.preview_filename ? `${GALLERY_VIDEO_SEND_NOTE} ${GALLERY_VIDEO_PROXY_NOTE}` : GALLERY_VIDEO_SEND_NOTE}
                          disabled={detailLoading || detailError}
                        />
                      ) : (
                      <div className="grid grid-cols-3 gap-1.5">
                        <Button
                          onClick={() => sendToTxt2Img(selectedImage)}
                          variant="secondary"
                          size="xs"
                          disabled={(!sendPrompt && !sendParameters) || detailLoading || detailError}
                          title={detailLoading ? "Loading full image details..." : detailError ? "Failed to load full image details" : "Send image not applicable for txt2img"}
                        >
                          txt2img
                        </Button>
                        <Button
                          onClick={() => sendToImg2Img(selectedImage)}
                          variant="secondary"
                          size="xs"
                          disabled={(!sendImage && !sendPrompt && !sendParameters) || detailLoading || detailError}
                        >
                          img2img
                        </Button>
                        <Button
                          onClick={() => sendToInpaint(selectedImage)}
                          variant="secondary"
                          size="xs"
                          disabled={(!sendImage && !sendPrompt && !sendParameters) || isSelectedAudio || detailLoading || detailError}
                          title={isSelectedAudio ? "Audio inpainting is repaint mode in img2img, not this panel" : undefined}
                        >
                          inpaint
                        </Button>
                        <Button
                          onClick={() => sendToOutpaint(selectedImage)}
                          variant="secondary"
                          size="xs"
                          disabled={(!sendImage && !sendPrompt && !sendParameters) || detailLoading || detailError}
                        >
                          outpaint
                        </Button>
                        <Button
                          onClick={() => sendToUpscale(selectedImage)}
                          variant="secondary"
                          size="xs"
                          disabled={isSelectedAudio || detailLoading || detailError}
                        >
                          Upscale
                        </Button>
                        <Button
                          onClick={() => sendToImg2Vid(selectedImage)}
                          variant="secondary"
                          size="xs"
                          disabled={isSelectedAudio || detailLoading || detailError}
                          title="Send image to img2vid as a keyframe"
                        >
                          img2vid
                        </Button>
                        <Button
                          onClick={() => sendToStudio(selectedImage)}
                          variant="secondary"
                          size="xs"
                          className="col-span-3"
                          disabled={(!sendImage && !sendPrompt && !sendParameters) || detailLoading || detailError}
                        >
                          Studio
                        </Button>
                      </div>
                      )}
                    </div>

                    {/* Post-edit (images only; Download bakes these edits into the file) */}
                    <div className="border-t border-gray-700 pt-2 space-y-2">
                      {isSelectedStill && (
                        <PostEditControls
                          value={postEdit}
                          onChange={setPostEdit}
                          variant="stacked"
                          collapsed={postEditCollapsed}
                          onToggleCollapsed={togglePostEditCollapsed}
                        />
                      )}
                      <Button
                        onClick={() => handleDownload(selectedImage)}
                        variant="primary"
                        size="sm"
                        className="w-full flex items-center justify-center"
                        title={isSelectedStill ? "Download the image with the post-edit adjustments baked in" : "Download the original file"}
                      >
                        <Download className="h-4 w-4 mr-2" />
                        Download
                      </Button>
                    </div>

                    {/* Danger zone: two distinct, separately-confirmed
                        destructive actions -- record-only vs record+files.
                        Never merged into one button; a mis-click on either
                        must not silently do the other's job. */}
                    <div className="border-t border-gray-700 pt-2 space-y-1.5">
                      <span className="text-xs font-medium text-gray-400">Delete</span>
                      <div className="grid grid-cols-1 gap-1.5">
                        <Button
                          onClick={() => handleDeleteImage(selectedImage, false)}
                          variant="danger"
                          size="xs"
                          className="w-full flex items-center justify-center"
                          disabled={deletingImage}
                          title="Removes only the gallery database record; the file, sidecar JSON, thumbnail, and poster stay on disk"
                        >
                          <Trash2 className="h-4 w-4 mr-2" />
                          Remove from gallery (keep file)
                        </Button>
                        <Button
                          onClick={() => handleDeleteImage(selectedImage, true)}
                          variant="danger"
                          size="xs"
                          className="w-full flex items-center justify-center"
                          disabled={deletingImage}
                          title="Deletes the database record AND the file, sidecar JSON, thumbnail, poster, and proxy on disk"
                        >
                          <Trash2 className="h-4 w-4 mr-2" />
                          Delete permanently (file + record)
                        </Button>
                      </div>
                    </div>
                  </div>
                </Card>
              </div>
            </div>

            {/* Right Area - Image Display with Navigation */}
            <div className="flex-1 flex items-center justify-center bg-gray-900 rounded-lg overflow-hidden relative touch-none">
              {/* Fullscreen Button - Mobile only */}
              <button
                onClick={handleFullscreen}
                className="lg:hidden fixed top-2.5 right-[3.75rem] z-40 grid h-10 w-10 place-items-center rounded-lg bg-gray-800 bg-opacity-90 text-white shadow-lg"
                title="Toggle fullscreen mode"
              >
                <Maximize className="h-5 w-5" />
              </button>

              {/* Previous Image Button - Desktop only */}
              {(() => {
                const currentIndex = filteredImages.findIndex(img => img.filename === selectedImage.filename);
                return currentIndex > 0 && (
                  <button
                    onClick={() => openImageDetail(filteredImages[currentIndex - 1])}
                    className={`hidden lg:flex absolute z-10 bg-black bg-opacity-50 hover:bg-opacity-75 text-white rounded-full items-center justify-center transition-all ${isSelectedMedia ? "left-1 h-8 w-8 text-xl" : "left-4 h-12 w-12 text-3xl"}`}
                    title="Previous image (← key)"
                  >
                    ‹
                  </button>
                );
              })()}

              <div
                className="relative w-full h-full flex items-center justify-center overflow-hidden"
                onTouchStart={handleDetailImageTouchStart}
                onTouchMove={handleDetailImageTouchMove}
                onTouchEnd={handleDetailImageTouchEnd}
              >
                {isSelectedVideo ? (
                  // Same-origin /outputs source, so frame capture is not tainted. The poster is the
                  // native-resolution frame saved next to the video, not the 256px thumbnail.
                  <div className={MEDIA_AREA_CLASS}>
                    <div className={MEDIA_PLAYER_BOX_CLASS}>
                      <VideoPlayer
                        key={selectedImage.id}
                        imageId={selectedImage.id}
                        src={`/outputs/${videoPlaybackFilename}`}
                        poster={`/outputs/${selectedImage.filename.replace(/\.[^/.]+$/, "")}.png`}
                        metadataFps={selectedImage.fps ?? selectedImage.parameters?.fps}
                        metadataFrames={galleryMediaNumber(selectedImage, "num_frames")}
                        laneStorageKey="gallery"
                        fill={isDesktop}
                        onSendContextChange={(context) => videoSendStore.set(selectedImage.id, context)}
                        renderActions={isDesktop ? undefined : (context) => (
                          <VideoSendMenu
                            presentation="popover"
                            targets={videoTargets}
                            selection={{ range: context.range, fps: context.fps, numFrames: context.numFrames }}
                            previewInpaint={inpaintPreviewFor(videoTargets, archCapabilities, modelInfo?.type, context.numFrames)}
                            note={selectedImage.preview_filename ? `${GALLERY_VIDEO_SEND_NOTE} ${GALLERY_VIDEO_PROXY_NOTE}` : GALLERY_VIDEO_SEND_NOTE}
                            onSend={(target) => sendVideoTarget(selectedImage, target, context)}
                            disabled={detailLoading || detailError}
                            downloadHref={`/outputs/${selectedImage.filename}`}
                            downloadName={selectedImage.filename.split("/").pop()}
                          />
                        )}
                      />
                    </div>
                  </div>
                ) : isSelectedAudio ? (
                  <div className={MEDIA_AREA_CLASS}>
                    <div className={MEDIA_PLAYER_BOX_CLASS}>
                      <AudioPlayer
                        key={selectedImage.id}
                        imageId={selectedImage.id}
                        src={`/outputs/${selectedImage.filename}`}
                        parameters={selectedImage.parameters ?? null}
                        laneStorageKey="gallery"
                        fill={isDesktop}
                        onSendContextChange={(context) => audioSendStore.set(selectedImage.id, context)}
                        renderActions={isDesktop ? undefined : (context) => (
                          <AudioSendMenu
                            presentation="popover"
                            targets={audioTargets}
                            selection={sendSelectionOf(context)}
                            note={GALLERY_AUDIO_SEND_NOTE}
                            onSend={(target) => sendAudioTarget(selectedImage, target, context)}
                            disabled={detailLoading || detailError}
                            downloadHref={`/outputs/${selectedImage.filename}`}
                            downloadName={selectedImage.filename.split("/").pop()}
                          />
                        )}
                        footer={selectedImage.parameters?.ace_music_plan ? <AceMusicAttribution /> : null}
                      />
                    </div>
                  </div>
                ) : (
                  // Sized WebP preview when there's no post-edit flatten in progress;
                  // once flatten > 0, usePostEditPreview's own (original-sourced,
                  // 1024px-capped) result takes over so the pixel pass keeps reading
                  // full quality (see selectedImageSrc/selectedPreviewSrc above).
                  <PartitionImage
                    partition={selectedImage.parameters}
                    src={postEdit.flatten > 0 ? (effectiveSelectedSrc ?? selectedImageSrc) : (selectedPreviewSrc ?? selectedImageSrc)}
                    alt="Generated"
                    className="max-w-full max-h-full object-contain cursor-pointer"
                    style={{ filter: buildFilterString(postEdit) }}
                    onDoubleClick={() => setShowFullSizeImage(true)}
                    title="Double-click to view full size"
                  />
                )}
              </div>

              {/* Next Image Button - Desktop only */}
              {(() => {
                const currentIndex = filteredImages.findIndex(img => img.filename === selectedImage.filename);
                return currentIndex >= 0 && currentIndex < filteredImages.length - 1 && (
                  <button
                    onClick={() => openImageDetail(filteredImages[currentIndex + 1])}
                    className={`hidden lg:flex absolute z-10 bg-black bg-opacity-50 hover:bg-opacity-75 text-white rounded-full items-center justify-center transition-all ${isSelectedMedia ? "right-1 h-8 w-8 text-xl" : "right-4 h-12 w-12 text-3xl"}`}
                    title="Next image (→ key)"
                  >
                    ›
                  </button>
                );
              })()}
            </div>
          </div>

          {/* Use the same body-portal viewer as every generation panel. */}
          {showFullSizeImage && (() => {
            const viewerIdx = filteredImages.findIndex(img => img.filename === selectedImage.filename);
            return (
              <ImageViewer
                imageUrl={selectedImageSrc ?? `/outputs/${selectedImage.filename}`}
                previewUrl={isSelectedStill ? `/api/v1/images/${selectedImage.id}/preview?w=1600` : undefined}
                deferFullRes={isSelectedStill}
                partition={selectedImage.parameters}
                onClose={() => setShowFullSizeImage(false)}
                onNavigate={viewerIdx >= 0 ? (dir) => {
                  const nextIdx = dir === "prev" ? viewerIdx - 1 : viewerIdx + 1;
                  if (nextIdx >= 0 && nextIdx < filteredImages.length) {
                    openImageDetail(filteredImages[nextIdx]);
                  }
                } : undefined}
                hasPrev={viewerIdx > 0}
                hasNext={viewerIdx >= 0 && viewerIdx + 1 < filteredImages.length}
                postEdit={postEdit}
                onPostEditChange={setPostEdit}
              />
            );
          })()}

          {/* Mobile: bottom Send Options and Buttons, in flow below the media so it never covers it */}
          <div className="lg:hidden mt-2.5 mb-[max(0.5rem,env(safe-area-inset-bottom))] flex max-w-[calc(100%-1rem)] shrink-0 flex-col gap-2 self-center rounded-lg bg-gray-900 p-3 shadow-lg landscape:mr-2 landscape:flex-row landscape:flex-wrap landscape:items-center landscape:self-end">
            {/* Send options checkboxes */}
            <div className="flex items-center gap-3 text-xs text-white">
              {!isSelectedAudio && !isSelectedVideo && (
                <label className="flex items-center gap-1 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={sendImage}
                    onChange={(e) => setSendImage(e.target.checked)}
                    className="rounded"
                  />
                  <span>Image</span>
                </label>
              )}
              <label className="flex items-center gap-1 cursor-pointer">
                <input
                  type="checkbox"
                  checked={sendPrompt}
                  onChange={(e) => setSendPrompt(e.target.checked)}
                  className="rounded"
                />
                <span>Prompt</span>
              </label>
              <label className="flex items-center gap-1 cursor-pointer">
                <input
                  type="checkbox"
                  checked={sendParameters}
                  onChange={(e) => setSendParameters(e.target.checked)}
                  className="rounded"
                />
                <span>Params</span>
              </label>
            </div>

            {/* Buttons */}
            <div className="flex flex-wrap gap-2">
              <button
                onClick={() => handleDownload(selectedImage)}
                className="px-3 py-2 text-sm bg-blue-600 hover:bg-blue-700 text-white rounded"
                title="Download"
              >
                <Download className="h-4 w-4" />
              </button>
              {isSelectedAudio ? (
                <GalleryAudioSendMenu
                  store={audioSendStore}
                  imageId={selectedImage.id}
                  targets={audioTargets}
                  onSend={(target, context) => sendAudioTarget(selectedImage, target, context)}
                  disabled={detailLoading || detailError}
                  presentation="popover"
                  placement="above"
                />
              ) : isSelectedVideo ? (
                <GalleryVideoSendMenu
                  store={videoSendStore}
                  imageId={selectedImage.id}
                  targets={videoTargets}
                  caps={archCapabilities}
                  loadedArch={modelInfo?.type}
                  onSend={(target, context) => sendVideoTarget(selectedImage, target, context)}
                  note={selectedImage.preview_filename ? `${GALLERY_VIDEO_SEND_NOTE} ${GALLERY_VIDEO_PROXY_NOTE}` : GALLERY_VIDEO_SEND_NOTE}
                  disabled={detailLoading || detailError}
                  presentation="popover"
                  placement="above"
                />
              ) : (
              <>
              <button
                onClick={() => sendToTxt2Img(selectedImage)}
                disabled={!sendPrompt && !sendParameters}
                className="px-3 py-2 text-sm bg-gray-800 hover:bg-gray-700 text-white rounded disabled:opacity-50 disabled:cursor-not-allowed"
                title="Send to txt2img"
              >
                txt2img
              </button>
              <button
                onClick={() => sendToImg2Img(selectedImage)}
                disabled={!sendImage && !sendPrompt && !sendParameters}
                className="px-3 py-2 text-sm bg-gray-800 hover:bg-gray-700 text-white rounded disabled:opacity-50 disabled:cursor-not-allowed"
                title="Send to img2img"
              >
                img2img
              </button>
              <button
                onClick={() => sendToInpaint(selectedImage)}
                disabled={(!sendImage && !sendPrompt && !sendParameters) || isSelectedAudio}
                className="px-3 py-2 text-sm bg-gray-800 hover:bg-gray-700 text-white rounded disabled:opacity-50 disabled:cursor-not-allowed"
                title={isSelectedAudio ? "Audio inpainting is repaint mode in img2img, not this panel" : "Send to inpaint"}
              >
                inpaint
              </button>
              <button
                onClick={() => sendToOutpaint(selectedImage)}
                disabled={!sendImage && !sendPrompt && !sendParameters}
                className="px-3 py-2 text-sm bg-gray-800 hover:bg-gray-700 text-white rounded disabled:opacity-50 disabled:cursor-not-allowed"
                title="Send to outpaint"
              >
                outpaint
              </button>
              <button
                onClick={() => sendToUpscale(selectedImage)}
                disabled={isSelectedAudio}
                className="px-3 py-2 text-sm bg-gray-800 hover:bg-gray-700 text-white rounded disabled:opacity-50 disabled:cursor-not-allowed"
                title="Send to upscale"
              >
                Upscale
              </button>
              <button
                onClick={() => sendToStudio(selectedImage)}
                disabled={(!sendImage && !sendPrompt && !sendParameters) || detailLoading || detailError}
                className="px-3 py-2 text-sm bg-violet-700 hover:bg-violet-600 text-white rounded disabled:opacity-50 disabled:cursor-not-allowed"
                title="Send to Studio"
              >
                Studio
              </button>
              <button
                onClick={() => sendToImg2Vid(selectedImage)}
                disabled={isSelectedAudio}
                className="px-3 py-2 text-sm bg-gray-800 hover:bg-gray-700 text-white rounded disabled:opacity-50 disabled:cursor-not-allowed"
                title="Send image to img2vid as a keyframe"
              >
                img2vid
              </button>
              </>
              )}
            </div>
          </div>
        </div>
      ) : (
        <div className="relative">
          {/* Mobile filter toggle button */}
          <button
            onClick={() => setIsFilterOpen(!isFilterOpen)}
            className="fixed bottom-4 right-4 z-40 p-3 rounded-lg bg-gray-800 bg-opacity-90 text-white shadow-lg lg:hidden"
            aria-label="Toggle filters"
          >
            {isFilterOpen ? <X className="h-5 w-5" /> : <SlidersHorizontal className="h-5 w-5" />}
          </button>

          {/* Overlay for mobile filter panel */}
          {isFilterOpen && (
            <div
              className="fixed inset-0 bg-black bg-opacity-50 z-30 lg:hidden"
              onClick={() => setIsFilterOpen(false)}
            />
          )}

          <div className="flex gap-2.5">
          {/* Left Sidebar - Filters */}
          <div className={`
            fixed lg:relative top-0 left-0 h-full lg:h-auto w-80 lg:w-64 max-w-[calc(100vw-5rem)] lg:max-w-none z-40 lg:z-auto
            transform transition-transform duration-200 ease-in-out
            ${isFilterOpen ? 'translate-x-0' : '-translate-x-full lg:translate-x-0'}
            bg-gray-900 lg:bg-transparent
            overflow-y-auto lg:overflow-visible
            p-4 lg:p-0 pt-20 lg:pt-0
          `}>
          <GalleryFilter
            filterTxt2Img={filterTxt2Img}
            setFilterTxt2Img={setFilterTxt2Img}
            filterImg2Img={filterImg2Img}
            setFilterImg2Img={setFilterImg2Img}
            filterInpaint={filterInpaint}
            setFilterInpaint={setFilterInpaint}
            filterOutpaint={filterOutpaint}
            setFilterOutpaint={setFilterOutpaint}
            filterTxt2Vid={filterTxt2Vid}
            setFilterTxt2Vid={setFilterTxt2Vid}
            filterImg2Vid={filterImg2Vid}
            setFilterImg2Vid={setFilterImg2Vid}
            filterAudio={filterAudio}
            setFilterAudio={setFilterAudio}
            filterUpscale={filterUpscale}
            setFilterUpscale={setFilterUpscale}
            filterStudio={filterStudio}
            setFilterStudio={setFilterStudio}
            dateFrom={dateFrom}
            setDateFrom={setDateFrom}
            dateTo={dateTo}
            setDateTo={setDateTo}
            widthRange={widthRange}
            setWidthRange={setWidthRange}
            heightRange={heightRange}
            setHeightRange={setHeightRange}
            setCommittedWidthRange={setCommittedWidthRange}
            setCommittedHeightRange={setCommittedHeightRange}
            tagSearchInput={tagSearchInput}
            setTagSearchInput={setTagSearchInput}
            tagSearchCommitted={tagSearchCommitted}
            setTagSearchCommitted={setTagSearchCommitted}
            searchInNegative={searchInNegative}
            setSearchInNegative={setSearchInNegative}
            showSuggestions={showSuggestions}
            setShowSuggestions={setShowSuggestions}
            selectedSuggestionIndex={selectedSuggestionIndex}
            setSelectedSuggestionIndex={setSelectedSuggestionIndex}
            excludeRareTags={excludeRareTags}
            setExcludeRareTags={setExcludeRareTags}
            tagSuggestions={tagSuggestions}
            handleTagSearchSubmit={handleTagSearchSubmit}
            handleTagSearchKeyDown={handleTagSearchKeyDown}
            handleSuggestionClick={handleSuggestionClick}
            removeTag={removeTag}
            clearAllTags={clearAllTags}
            gridColumns={gridColumns}
            setGridColumns={setGridColumns}
            currentPage={currentPage}
            setCurrentPage={setCurrentPage}
            totalImages={totalImages}
            imagesPerPage={imagesPerPage}
            loading={loading}
          />
          </div>

          {/* Right Area - Image Grid */}
          {/* pb-20 keeps the last row clear of the fixed filter button below lg. */}
          <div
            className="flex-1 w-full pb-20 lg:w-auto lg:pb-0"
            onTouchStart={onTouchStart}
            onTouchMove={onTouchMove}
            onTouchEnd={onTouchEnd}
          >
          <ImageList
            images={filteredImages}
            gridColumns={gridColumns}
            onImageClick={openImageDetail}
            loading={loading}
          />
          </div>
        </div>
        </div>
      )}
    </div>
  );
}
