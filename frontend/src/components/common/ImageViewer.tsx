"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { Copy, Download, Minus, Plus, RotateCcw, SlidersHorizontal, Sparkles } from "lucide-react";
import { PostEditState, isNeutral, applyPostEdit, buildFilterString, editedFilename } from "@/utils/postEdit";
import PostEditControls from "./PostEditControls";
import PartitionImage from "./PartitionImage";
import { usePostEditPreview } from "@/hooks/usePostEditPreview";
import { hostNavigationYields } from "@/utils/mediaTransport";
import AudioPlayer from "@/components/media/AudioPlayer";
import VideoPlayer from "@/components/media/VideoPlayer";

const VIEWER_OPEN_EVENT = "sushiui:image-viewer-open";
let bodyLockCount = 0;
let bodyOverflowBeforeLock = "";

function acquireBodyScrollLock() {
  if (bodyLockCount === 0) {
    bodyOverflowBeforeLock = document.body.style.overflow;
    document.body.style.overflow = "hidden";
  }
  bodyLockCount += 1;
  let released = false;
  return () => {
    if (released) return;
    released = true;
    bodyLockCount = Math.max(0, bodyLockCount - 1);
    if (bodyLockCount === 0) {
      document.body.style.overflow = bodyOverflowBeforeLock;
    }
  };
}

interface ImageViewerProps {
  // For kind="video"/"audio" this is the browser-playable URL to render (the
  // caller resolves playbackUrl vs. url before passing it in).
  imageUrl: string;
  // A small already-cached image keeps the overlay responsive while the
  // original decodes. Training samples supply this; other callers may omit it.
  previewUrl?: string;
  // When true (and previewUrl is supplied), keep displaying the lightweight
  // preview until the user zooms past 1.25x, enables flatten post-edit, or
  // explicitly taps "Original". Saves multi-MB PNG downloads over mobile/WAN.
  deferFullRes?: boolean;
  partition?: unknown;
  // Defaults to "image" so every existing caller (which omits this prop) keeps
  // today's <img>-only behavior unchanged.
  kind?: "image" | "video" | "audio";
  // Video-only poster frame; ignored for "image"/"audio".
  posterUrl?: string;
  // Gallery row of a video/audio item; the audio waveform is read through it
  // (otherwise the file is decoded in the browser).
  galleryId?: number | null;
  onClose: () => void;
  onNavigate?: (direction: 'prev' | 'next') => void;
  hasPrev?: boolean;
  hasNext?: boolean;
  // Optional client-side post-edit (brightness/saturation). When both are
  // provided, controls render in the toolbar, the CSS filter is applied to the
  // preview, and downloads bake the adjustments. When absent, ImageViewer
  // behaves exactly as before (e.g. FloatingGallery consumer).
  // Image-only: post-edit is a pixel operation on decoded image data and the
  // download button re-encodes a PNG, so neither applies to video/audio and
  // both are hidden whenever kind !== "image" (see render below), regardless
  // of whether these props are supplied.
  postEdit?: PostEditState;
  onPostEditChange?: (value: PostEditState) => void;
  // The download button resolves the filename against the outputs directory
  // (`/api/download/{filename}`), so callers showing images served from
  // elsewhere (e.g. training samples) turn it off.
  showDownload?: boolean;
}

// Arrow keys belong to a focused text field, not to the viewer. A range input
// is not text entry: the viewer takes the key and preventDefault below stops
// the slider behind the overlay moving a second time.
const isTextEntry = (target: EventTarget | null) =>
  target instanceof HTMLTextAreaElement ||
  (target instanceof HTMLInputElement && target.type !== "range");

const MIN_ZOOM = 1;
const MAX_ZOOM = 5;
const FULL_RES_ZOOM_THRESHOLD = 1.25;

const clampZoom = (value: number) => Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, Math.round(value * 100) / 100));

export default function ImageViewer({ imageUrl, previewUrl, deferFullRes = false, partition, kind = "image", posterUrl, galleryId = null, onClose, onNavigate, hasPrev, hasNext, postEdit, onPostEditChange, showDownload = true }: ImageViewerProps) {
  // Post-edit strip is collapsed by default so it never obscures the image;
  // this is purely internal UI state (not one of the optional postEdit props).
  const [postEditExpanded, setPostEditExpanded] = useState(false);
  const [mediaFailed, setMediaFailed] = useState(false);
  const [decodedFullUrl, setDecodedFullUrl] = useState<string | null>(null);
  const [fullDecodeFailed, setFullDecodeFailed] = useState(false);
  const [fullResRequested, setFullResRequested] = useState(!deferFullRes);
  const [loadingOriginal, setLoadingOriginal] = useState(false);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [isPanning, setIsPanning] = useState(false);
  const [copyStatus, setCopyStatus] = useState<string | null>(null);
  const closeButtonRef = useRef<HTMLButtonElement>(null);
  const pointerTypeRef = useRef("mouse");
  const instanceIdRef = useRef(Symbol("image-viewer"));
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;
  const dragRef = useRef<{ active: boolean; startX: number; startY: number; origX: number; origY: number }>({
    active: false, startX: 0, startY: 0, origX: 0, origY: 0,
  });
  const pinchRef = useRef<{ active: boolean; startDist: number; startZoom: number }>({
    active: false, startDist: 0, startZoom: 1,
  });
  const touchSwipeRef = useRef<{ x: number; y: number; moved: boolean } | null>(null);
  const lastTapRef = useRef<number>(0);
  const postEditNonNeutral = postEdit ? !isNeutral(postEdit) : false;

  const resetView = useCallback(() => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }, []);

  const updateZoom = useCallback((next: number) => {
    const clamped = clampZoom(next);
    setZoom(clamped);
    if (clamped <= 1) {
      setPan({ x: 0, y: 0 });
    }
    if (clamped > FULL_RES_ZOOM_THRESHOLD) {
      setFullResRequested(true);
    }
  }, []);

  useEffect(() => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
    setFullResRequested(!deferFullRes);
    setFullDecodeFailed(false);
    setDecodedFullUrl((prev) => (prev === imageUrl ? prev : null));
  }, [imageUrl, deferFullRes]);

  const shouldLoadFullRes =
    !deferFullRes || fullResRequested || zoom > FULL_RES_ZOOM_THRESHOLD || (postEdit?.flatten ?? 0) > 0;

  // Color-flatten preview: swaps in a processed object URL when flatten>0.
  // brightness/saturation stay as a CSS filter layered on top (below).
  // Only meaningful for images; passing null for video/audio skips the fetch
  // path in usePostEditPreview entirely (flatten<=0 there is already a no-op,
  // this just avoids treating a video/audio URL as decodable image data).
  const isShowingFullRes = !previewUrl || decodedFullUrl === imageUrl;
  const displayedImageUrl = previewUrl && decodedFullUrl !== imageUrl ? previewUrl : imageUrl;
  const effectiveImageUrl = usePostEditPreview(kind === "image" ? displayedImageUrl : null, postEdit?.flatten ?? 0);

  useEffect(() => {
    if (kind !== "image" || !previewUrl || !shouldLoadFullRes) {
      setLoadingOriginal(false);
      return;
    }
    if (decodedFullUrl === imageUrl) {
      setLoadingOriginal(false);
      return;
    }
    let cancelled = false;
    setLoadingOriginal(true);
    const original = new window.Image();
    original.decoding = "async";
    original.src = imageUrl;
    original.decode().then(() => {
      if (!cancelled) {
        setDecodedFullUrl(imageUrl);
        setFullDecodeFailed(false);
        setLoadingOriginal(false);
      }
    }).catch(() => {
      if (!cancelled) {
        setFullDecodeFailed(true);
        setLoadingOriginal(false);
      }
    });
    return () => {
      cancelled = true;
      original.removeAttribute("src");
    };
  }, [imageUrl, kind, previewUrl, shouldLoadFullRes, decodedFullUrl]);

  useEffect(() => {
    setMediaFailed(false);
  }, [effectiveImageUrl, imageUrl, kind]);

  useEffect(() => {
    const releaseBodyScrollLock = acquireBodyScrollLock();
    closeButtonRef.current?.focus();
    return releaseBodyScrollLock;
  }, []);

  useEffect(() => {
    const instanceId = instanceIdRef.current;
    const closeSupersededViewer = (event: Event) => {
      if ((event as CustomEvent<symbol>).detail !== instanceId) onCloseRef.current();
    };
    window.addEventListener(VIEWER_OPEN_EVENT, closeSupersededViewer);
    window.dispatchEvent(new CustomEvent(VIEWER_OPEN_EVENT, { detail: instanceId }));
    return () => window.removeEventListener(VIEWER_OPEN_EVENT, closeSupersededViewer);
  }, []);

  const handleDownload = async (e: React.MouseEvent) => {
    e.stopPropagation();

    try {
      // Get metadata setting from localStorage
      const includeMetadata = localStorage.getItem('include_metadata_in_downloads') === 'true';

      const filename = imageUrl.split('/').pop() || 'image.png';

      // Use API endpoint for metadata-aware download
      const downloadUrl = `/api/download/${filename}?include_metadata=${includeMetadata}`;

      const response = await fetch(downloadUrl);
      if (!response.ok) {
        throw new Error(`Download failed: ${response.statusText}`);
      }

      let blob = await response.blob();
      let downloadName = filename;

      // Bake post-edit adjustments only when non-neutral. Neutral -> original
      // blob unchanged (metadata preserved). Baking re-encodes the PNG and
      // loses embedded metadata (see postEdit.ts).
      if (postEdit && !isNeutral(postEdit)) {
        blob = await applyPostEdit(blob, postEdit);
        downloadName = editedFilename(filename);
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
  // Copies the same image the download button saves: the full-size original, or the
  // baked edit when an adjustment is active. Clipboard images must be PNG.
  const handleCopy = async (e: React.MouseEvent) => {
    e.stopPropagation();
    const show = (message: string) => {
      setCopyStatus(message);
      window.setTimeout(() => setCopyStatus(null), 2000);
    };
    if (!window.isSecureContext || !navigator.clipboard?.write || typeof ClipboardItem === "undefined") {
      show("Copy needs localhost or HTTPS; use right-click instead");
      return;
    }
    try {
      const response = await fetch(imageUrl);
      if (!response.ok) throw new Error(response.statusText);
      let blob = await response.blob();
      if (postEdit && !isNeutral(postEdit)) blob = await applyPostEdit(blob, postEdit);
      if (blob.type !== "image/png") {
        const bitmap = await createImageBitmap(blob);
        const canvas = document.createElement("canvas");
        canvas.width = bitmap.width;
        canvas.height = bitmap.height;
        canvas.getContext("2d")!.drawImage(bitmap, 0, 0);
        bitmap.close();
        blob = await new Promise<Blob>((resolve, reject) =>
          canvas.toBlob((png) => (png ? resolve(png) : reject(new Error("PNG encode failed"))), "image/png"));
      }
      await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
      show("Copied");
    } catch (error) {
      console.error("Copy failed:", error);
      show("Copy failed");
    }
  };

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onClose();
      } else if (isTextEntry(e.target) || hostNavigationYields(e)) {
        return;
      } else if (e.key === "ArrowLeft" && hasPrev && onNavigate) {
        e.preventDefault();
        onNavigate('prev');
      } else if (e.key === "ArrowRight" && hasNext && onNavigate) {
        e.preventDefault();
        onNavigate('next');
      }
    };

    document.addEventListener("keydown", handleKeyDown);
    return () => document.removeEventListener("keydown", handleKeyDown);
  }, [onClose, onNavigate, hasPrev, hasNext]);

  if (typeof document === "undefined") return null;

  const isInteractive = (target: EventTarget | null) =>
    target instanceof Element && Boolean(target.closest('[data-image-viewer-interactive="true"]'));

  const handleViewerPointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    pointerTypeRef.current = event.pointerType;
    // Right and middle buttons keep the viewer so the browser menu (copy, open,
    // save) works; touch closes on tap below so a long press reaches its menu.
    if (isInteractive(event.target) || event.pointerType !== "mouse" || event.button !== 0) {
      return;
    }
    // Dismiss in capture phase.  A decoded image can cover almost the entire
    // viewport; if its paint fails, it must not become an invisible click trap.
    event.preventDefault();
    event.stopPropagation();
    onClose();
  };

  return createPortal(
    <div
      className="fixed inset-0 isolate overflow-hidden bg-black bg-opacity-90 pointer-events-auto"
      style={{ zIndex: 2147483647, overscrollBehavior: "contain" }}
      onPointerDownCapture={handleViewerPointerDown}
      onClick={(event) => {
        if (pointerTypeRef.current !== "mouse" && !isInteractive(event.target)) onClose();
      }}
      role="dialog"
      aria-modal="true"
      aria-label="Full size media preview"
    >
      {/* Phones: a player keeps clear of the close button and has prev/next below it instead of over its controls. */}
      <div className={`relative flex h-full w-full min-h-0 min-w-0 items-center justify-center p-4 ${kind === "image" ? "" : "max-sm:pb-20 max-sm:pt-20"}`}>
        {/* Previous button */}
        {hasPrev && onNavigate && (
          <button
            data-image-viewer-interactive="true"
            onClick={(e) => {
              e.stopPropagation();
              onNavigate('prev');
            }}
            className={`absolute left-4 z-20 text-white text-4xl font-bold bg-black bg-opacity-50 hover:bg-opacity-70 rounded-full w-14 h-14 flex items-center justify-center ${kind === "image" ? "" : "max-sm:bottom-3"}`}
            title="Previous (Left Arrow)"
          >
            ‹
          </button>
        )}

        {kind === "video" || kind === "audio" ? (
          !mediaFailed && (
            <div
              data-image-viewer-interactive="true"
              className={`max-h-full overflow-y-auto rounded-lg bg-gray-900/90 p-3 ${kind === "video" ? "w-full max-w-5xl" : "w-[min(92vw,48rem)]"}`}
              onClick={(e) => e.stopPropagation()}
            >
              {kind === "video" ? (
                <VideoPlayer
                  key={imageUrl}
                  variant="compact"
                  imageId={galleryId}
                  src={imageUrl}
                  poster={posterUrl}
                  autoPlay
                  videoClassName="max-h-[70vh] w-auto max-w-full"
                  downloadUrl={imageUrl}
                  onPlaybackError={() => setMediaFailed(true)}
                />
              ) : (
                <AudioPlayer
                  key={imageUrl}
                  variant="compact"
                  imageId={galleryId}
                  src={imageUrl}
                  autoPlay
                  downloadUrl={imageUrl}
                  onPlaybackError={() => setMediaFailed(true)}
                />
              )}
            </div>
          )
        ) : (
          <div
            data-image-viewer-interactive="true"
            className={`relative flex max-h-full max-w-full items-center justify-center touch-none select-none ${
              zoom > 1 ? (isPanning ? "cursor-grabbing" : "cursor-grab") : "cursor-zoom-in"
            }`}
            onWheel={(e) => {
              e.preventDefault();
              e.stopPropagation();
              const factor = e.deltaY < 0 ? 1.2 : 1 / 1.2;
              updateZoom(zoom * factor);
            }}
            onDoubleClick={(e) => {
              e.stopPropagation();
              if (zoom > 1) resetView();
              else updateZoom(2.5);
            }}
            onMouseDown={(e) => {
              if (e.button !== 0 || zoom <= 1) return;
              e.preventDefault();
              e.stopPropagation();
              dragRef.current = { active: true, startX: e.clientX, startY: e.clientY, origX: pan.x, origY: pan.y };
              setIsPanning(true);
            }}
            onMouseMove={(e) => {
              if (!dragRef.current.active) return;
              e.preventDefault();
              setPan({
                x: dragRef.current.origX + (e.clientX - dragRef.current.startX),
                y: dragRef.current.origY + (e.clientY - dragRef.current.startY),
              });
            }}
            onMouseUp={() => {
              if (dragRef.current.active) {
                dragRef.current.active = false;
                setIsPanning(false);
              }
            }}
            onMouseLeave={() => {
              if (dragRef.current.active) {
                dragRef.current.active = false;
                setIsPanning(false);
              }
            }}
            onTouchStart={(e) => {
              if (e.touches.length === 2) {
                const dx = e.touches[0].clientX - e.touches[1].clientX;
                const dy = e.touches[0].clientY - e.touches[1].clientY;
                pinchRef.current = { active: true, startDist: Math.hypot(dx, dy) || 1, startZoom: zoom };
                dragRef.current.active = false;
                touchSwipeRef.current = null;
              } else if (e.touches.length === 1) {
                const t = e.touches[0];
                if (zoom > 1) {
                  dragRef.current = { active: true, startX: t.clientX, startY: t.clientY, origX: pan.x, origY: pan.y };
                  setIsPanning(true);
                } else {
                  touchSwipeRef.current = { x: t.clientX, y: t.clientY, moved: false };
                }
              }
            }}
            onTouchMove={(e) => {
              if (pinchRef.current.active && e.touches.length === 2) {
                const dx = e.touches[0].clientX - e.touches[1].clientX;
                const dy = e.touches[0].clientY - e.touches[1].clientY;
                const dist = Math.hypot(dx, dy);
                updateZoom(pinchRef.current.startZoom * (dist / pinchRef.current.startDist));
              } else if (dragRef.current.active && e.touches.length === 1) {
                const t = e.touches[0];
                setPan({
                  x: dragRef.current.origX + (t.clientX - dragRef.current.startX),
                  y: dragRef.current.origY + (t.clientY - dragRef.current.startY),
                });
              } else if (touchSwipeRef.current && e.touches.length === 1) {
                const dx = e.touches[0].clientX - touchSwipeRef.current.x;
                const dy = e.touches[0].clientY - touchSwipeRef.current.y;
                if (Math.hypot(dx, dy) > 12) touchSwipeRef.current.moved = true;
              }
            }}
            onTouchEnd={(e) => {
              if (e.touches.length < 2) {
                pinchRef.current.active = false;
              }
              if (dragRef.current.active && e.touches.length === 0) {
                dragRef.current.active = false;
                setIsPanning(false);
              }
              if (touchSwipeRef.current && e.touches.length === 0) {
                const start = touchSwipeRef.current;
                touchSwipeRef.current = null;
                const changed = e.changedTouches[0];
                if (changed && start.moved && onNavigate && zoom <= 1) {
                  const dx = changed.clientX - start.x;
                  const dy = changed.clientY - start.y;
                  if (Math.abs(dx) > 50 && Math.abs(dx) > Math.abs(dy) * 1.2) {
                    if (dx < 0 && hasNext) onNavigate("next");
                    else if (dx > 0 && hasPrev) onNavigate("prev");
                    return;
                  }
                }
                if (!start.moved) {
                  const now = Date.now();
                  if (now - lastTapRef.current < 300) {
                    lastTapRef.current = 0;
                    if (zoom > 1) resetView();
                    else updateZoom(2.5);
                  } else {
                    lastTapRef.current = now;
                  }
                }
              }
            }}
          >
            <PartitionImage
              partition={partition}
              src={effectiveImageUrl ?? imageUrl}
              alt="Full size preview"
              decoding="async"
              draggable={false}
              className={`max-w-[96vw] max-h-[92vh] object-contain ${mediaFailed ? "hidden" : ""}`}
              style={{
                ...(postEdit ? { filter: buildFilterString(postEdit) } : {}),
                transform: zoom > 1 ? `translate3d(${pan.x}px, ${pan.y}px, 0) scale(${zoom})` : undefined,
                transformOrigin: "center center",
                transition: isPanning || pinchRef.current.active ? "none" : "transform 120ms ease-out",
              }}
              onLoad={() => setMediaFailed(false)}
              onError={() => setMediaFailed(true)}
            />
          </div>
        )}

        {mediaFailed && (
          <div
            data-image-viewer-interactive="true"
            className="rounded-lg bg-gray-900 px-6 py-5 text-center text-sm text-gray-200 shadow-xl"
            onClick={(e) => e.stopPropagation()}
          >
            <p>The full-size media could not be loaded.</p>
            <p className="mt-1 text-xs text-gray-400">Close this viewer and refresh the preview.</p>
          </div>
        )}

        {fullDecodeFailed && previewUrl && !mediaFailed && (
          <div className="absolute bottom-16 left-4 rounded bg-black/75 px-3 py-1 text-xs text-white">
            Full-size image unavailable; showing preview.
          </div>
        )}

        {/* Zoom + on-demand original quality pill (image-only) */}
        {kind === "image" && !mediaFailed && (
          <div
            data-image-viewer-interactive="true"
            className="absolute bottom-4 left-4 z-30 flex items-center gap-1 rounded-full bg-black/70 px-2 py-1 text-xs text-white backdrop-blur"
            onClick={(e) => e.stopPropagation()}
          >
            <button
              type="button"
              onClick={() => updateZoom(zoom / 1.35)}
              disabled={zoom <= MIN_ZOOM}
              className="rounded-full p-1 hover:bg-white/15 disabled:opacity-40"
              title="Zoom out"
              aria-label="Zoom out"
            >
              <Minus className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={resetView}
              className="min-w-[3rem] rounded px-1.5 py-0.5 text-center font-mono hover:bg-white/15"
              title="Reset zoom"
            >
              {Math.round(zoom * 100)}%
            </button>
            <button
              type="button"
              onClick={() => updateZoom(zoom * 1.35)}
              disabled={zoom >= MAX_ZOOM}
              className="rounded-full p-1 hover:bg-white/15 disabled:opacity-40"
              title="Zoom in"
              aria-label="Zoom in"
            >
              <Plus className="h-3.5 w-3.5" />
            </button>
            {zoom > 1 && (
              <button
                type="button"
                onClick={resetView}
                className="rounded-full p-1 hover:bg-white/15"
                title="Reset view"
                aria-label="Reset view"
              >
                <RotateCcw className="h-3.5 w-3.5" />
              </button>
            )}
            {previewUrl && (
              <>
                <span className="mx-0.5 h-3.5 w-px bg-white/25" />
                {isShowingFullRes ? (
                  <span className="flex items-center gap-1 px-1.5 text-[11px] text-emerald-300">
                    <Sparkles className="h-3 w-3" />
                    Original
                  </span>
                ) : (
                  <button
                    type="button"
                    onClick={() => setFullResRequested(true)}
                    disabled={loadingOriginal}
                    className="flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] text-sky-200 hover:bg-white/15 disabled:opacity-60"
                    title="Load full-resolution original PNG"
                  >
                    <Sparkles className="h-3 w-3" />
                    {loadingOriginal ? "Loading..." : "HD"}
                  </button>
                )}
              </>
            )}
          </div>
        )}

        {/* Post-edit strip: collapsed by default (just the toggle button below)
            so the image is never obscured. Expanding shows one compact row
            flush to the bottom edge, which the user can collapse again.
            Image-only (see ImageViewerProps.postEdit doc). */}
        {kind === "image" && postEdit && onPostEditChange && postEditExpanded && (
          <div
            data-image-viewer-interactive="true"
            className="absolute bottom-0 left-0 right-0 bg-black bg-opacity-70 px-3 py-2"
            onClick={(e) => e.stopPropagation()}
          >
            <PostEditControls value={postEdit} onChange={onPostEditChange} />
          </div>
        )}

        {/* Next button */}
        {hasNext && onNavigate && (
          <button
            data-image-viewer-interactive="true"
            onClick={(e) => {
              e.stopPropagation();
              onNavigate('next');
            }}
            className={`absolute right-4 z-20 text-white text-4xl font-bold bg-black bg-opacity-50 hover:bg-opacity-70 rounded-full w-14 h-14 flex items-center justify-center ${kind === "image" ? "" : "max-sm:bottom-3"}`}
            title="Next (Right Arrow)"
          >
            ›
          </button>
        )}

        {/* Post-edit toggle: small, unobtrusive, docked in the toolbar with
            download/close. A dot indicates a non-neutral edit while collapsed.
            Image-only. */}
        {kind === "image" && postEdit && onPostEditChange && (
          <button
            data-image-viewer-interactive="true"
            onClick={(e) => {
              e.stopPropagation();
              setPostEditExpanded((prev) => !prev);
            }}
            className={`absolute top-4 right-52 text-white bg-black bg-opacity-50 hover:bg-opacity-70 rounded-full w-12 h-12 flex items-center justify-center ${
              postEditExpanded ? "ring-2 ring-blue-500" : ""
            }`}
            title="Adjust brightness/saturation"
          >
            <SlidersHorizontal className="h-5 w-5" />
            {!postEditExpanded && postEditNonNeutral && (
              <span className="absolute top-2 right-2 w-2 h-2 rounded-full bg-blue-500" />
            )}
          </button>
        )}

        {/* Download button: image-only (re-encodes a PNG via the metadata-aware
            download endpoint, which is not meaningful for video/audio). */}
        {kind === "image" && showDownload && (
          <button
            data-image-viewer-interactive="true"
            onClick={handleDownload}
            className="absolute top-4 right-20 text-white bg-black bg-opacity-50 hover:bg-opacity-70 rounded-full w-12 h-12 flex items-center justify-center"
            title="Download"
          >
            <Download className="h-6 w-6" />
          </button>
        )}

        {kind === "image" && (
          <button
            data-image-viewer-interactive="true"
            onClick={handleCopy}
            className="absolute top-4 right-36 text-white bg-black bg-opacity-50 hover:bg-opacity-70 rounded-full w-12 h-12 flex items-center justify-center"
            title="Copy full-size image"
          >
            <Copy className="h-5 w-5" />
          </button>
        )}
        {copyStatus && (
          <div className="absolute top-20 right-4 rounded bg-black/80 px-3 py-1 text-xs text-white">{copyStatus}</div>
        )}

        {/* Close button */}
        <button
          data-image-viewer-interactive="true"
          onClick={onClose}
          ref={closeButtonRef}
          type="button"
          className="fixed top-4 right-4 z-50 text-white text-3xl font-bold bg-black bg-opacity-70 hover:bg-opacity-90 rounded-full w-12 h-12 flex items-center justify-center focus:outline-none focus:ring-2 focus:ring-white"
          title="Close (Escape)"
          aria-label="Close full-size preview"
        >
          ×
        </button>
      </div>
    </div>,
    document.body,
  );
}
