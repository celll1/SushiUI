"use client";

import { useState, useEffect } from "react";
import Link from "next/link";
import { ExternalLink, Image as ImageIcon } from "lucide-react";
import ImageViewer from "./ImageViewer";
import AudioPlayer from "@/components/media/AudioPlayer";
import VideoPlayer from "@/components/media/VideoPlayer";
import { galleryDetailHref } from "@/utils/galleryLink";
import { isVideoUrl, isAudioUrl, posterUrlForVideo } from "@/utils/previewStorage";

/** One entry in the shared top-right recent-results strip. */
export interface GalleryEntry {
  label?: string;
  groupId?: string;
  url: string;
  timestamp: number;
  // When the producing panel knows the kind up front it is passed through
  // directly; when absent (e.g. an older caller) it is inferred from `url`'s
  // extension, same as before.
  kind?: "image" | "video" | "audio";
  // Browser-playable URL, when it differs from `url` (e.g. `url` is a
  // video_lossless FFV1-in-mkv master no browser can decode, and this is its
  // H.264 mp4 proxy). Falls back to `url` when absent.
  playbackUrl?: string;
  // Gallery row of the result, when the server saved one.
  galleryId?: number | null;
}

interface FloatingGalleryProps {
  images: GalleryEntry[];
  maxImages: number;
}

export default function FloatingGallery({ images, maxImages }: FloatingGalleryProps) {
  const [viewerImageIndex, setViewerImageIndex] = useState<number | null>(null);
  const [isGalleryOpen, setIsGalleryOpen] = useState(false);
  const [isDesktop, setIsDesktop] = useState(false);
  const [isEditorOpen, setIsEditorOpen] = useState(false);

  // Limit to most recent results
  const displayImages = images.slice(-maxImages);

  // Only mount strip tiles when visible (always on desktop >=1024px, or when mobile drawer is open).
  useEffect(() => {
    if (typeof window === "undefined" || !window.matchMedia) return;
    const mq = window.matchMedia("(min-width: 1024px)");
    const sync = () => setIsDesktop(mq.matches);
    sync();
    mq.addEventListener("change", sync);
    return () => mq.removeEventListener("change", sync);
  }, []);

  // Monitor editor state changes
  useEffect(() => {
    const checkEditorState = () => {
      const editorOpen =
        document.body.dataset.promptEditorOpen === 'true' ||
        document.body.dataset.imageEditorOpen === 'true';
      setIsEditorOpen(editorOpen);
    };

    checkEditorState();

    const observer = new MutationObserver(checkEditorState);
    observer.observe(document.body, {
      attributes: true,
      attributeFilter: ['data-prompt-editor-open', 'data-image-editor-open']
    });

    return () => observer.disconnect();
  }, []);

  if (displayImages.length === 0) {
    return null;
  }

  const kindOf = (entry: GalleryEntry): "image" | "video" | "audio" =>
    entry.kind ?? (isVideoUrl(entry.url) ? "video" : isAudioUrl(entry.url) ? "audio" : "image");

  const playbackUrlOf = (entry: GalleryEntry): string => entry.playbackUrl || entry.url;
  const thumbUrlOf = (entry: GalleryEntry): string => {
    if (entry.galleryId != null) return `/api/v1/images/${entry.galleryId}/preview?w=320`;
    if (entry.url.startsWith("/outputs/")) {
      const base = entry.url.slice("/outputs/".length).replace(/\.[^/.]+$/, "");
      return `/thumbnails/${base}.webp`;
    }
    return entry.url;
  };
  const viewerPreviewUrlOf = (entry: GalleryEntry): string | undefined =>
    entry.galleryId != null ? `/api/v1/images/${entry.galleryId}/preview?w=1600` : undefined;
  const shouldRenderStrip = isDesktop || isGalleryOpen;

  const handleNavigate = (direction: 'prev' | 'next') => {
    if (viewerImageIndex === null) return;

    if (direction === 'prev' && viewerImageIndex > 0) {
      setViewerImageIndex(viewerImageIndex - 1);
    } else if (direction === 'next' && viewerImageIndex < displayImages.length - 1) {
      setViewerImageIndex(viewerImageIndex + 1);
    }
  };

  return (
    <>
      {/* Mobile gallery toggle button */}
      {!isEditorOpen && (
        <button
          onClick={() => setIsGalleryOpen(!isGalleryOpen)}
          className="fixed top-4 right-4 z-50 p-3 rounded-lg bg-gray-800 bg-opacity-90 text-white shadow-lg lg:hidden"
          aria-label="Toggle gallery"
        >
          <ImageIcon className="h-5 w-5" />
          {displayImages.length > 0 && (
            <span className="absolute -top-1 -right-1 bg-blue-500 text-white text-xs rounded-full h-5 w-5 flex items-center justify-center">
              {displayImages.length}
            </span>
          )}
        </button>
      )}

      {/* Gallery panel - collapsible on mobile, always visible on desktop */}
      {shouldRenderStrip && (
      <div className={`
        fixed top-4 right-4 z-40 bg-gray-800 rounded-lg shadow-lg p-2
        transition-all duration-200 ease-in-out
        ${isGalleryOpen ? 'translate-x-0' : 'translate-x-[calc(100%+1rem)]'}
        lg:translate-x-0
        max-w-[80vw] lg:max-w-[60vw]
        ${isEditorOpen ? 'lg:hidden' : ''}
      `}>
        <div className="flex items-center gap-2 overflow-x-auto scrollbar-thin scrollbar-thumb-gray-600 scrollbar-track-gray-800">
          {displayImages.map((image, index) => {
            const kind = kindOf(image);
            const playbackUrl = playbackUrlOf(image);
            const galleryId = image.galleryId ?? null;
            return (
              <div
                title={image.label ? `${image.label} · ${image.groupId?.slice(0, 8) || ""}` : undefined}
                key={`${image.galleryId ?? ""}|${image.timestamp}|${image.url}`}
                className="group relative flex-shrink-0 cursor-pointer"
                onDoubleClick={(e) => {
                  e.currentTarget.querySelectorAll("video, audio").forEach((media) => (media as HTMLMediaElement).pause());
                  setViewerImageIndex(index);
                }}
              >
                {kind === "video" ? (
                  // `poster` is the PNG the backend writes next to every clip
                  // (keyed off the master `url`); `src` is the playable proxy.
                  // No autoplay: this strip can hold dozens of results.
                  <div className="w-44 rounded border border-gray-700 bg-gray-900 p-1">
                    <VideoPlayer
                      variant="tile"
                      imageId={galleryId}
                      src={playbackUrl}
                      poster={posterUrlForVideo(image.url)}
                      videoClassName="h-11 w-full object-contain"
                    />
                  </div>
                ) : kind === "audio" ? (
                  <div className="w-56 rounded border border-gray-700 bg-gray-900 p-1">
                    <AudioPlayer variant="tile" imageId={galleryId} src={playbackUrl} downloadUrl={image.url} />
                  </div>
                ) : (
                  <img
                    src={thumbUrlOf(image)}
                    alt={`Generated ${index + 1}`}
                    loading="lazy"
                    decoding="async"
                    onError={(e) => {
                      const el = e.currentTarget;
                      if (el.dataset.fallbackApplied) return;
                      el.dataset.fallbackApplied = "1";
                      el.src = image.url;
                    }}
                    className="h-24 w-auto object-contain rounded border border-gray-700 transition-opacity hover:opacity-80"
                  />
                )}
                {galleryId != null && (
                  <Link
                    href={galleryDetailHref(galleryId)}
                    onDoubleClick={(e) => e.stopPropagation()}
                    className="absolute right-1 top-1 z-30 rounded bg-black/70 p-1 text-gray-200 opacity-80 hover:bg-black/90 hover:text-white focus:opacity-100 group-hover:opacity-100"
                    title="Open in gallery"
                    aria-label="Open in gallery"
                  >
                    <ExternalLink className="h-3 w-3" />
                  </Link>
                )}
                {image.label && <p className="mt-1 max-w-32 truncate text-center text-xs text-sky-200">{image.label}</p>}
              </div>
            );
          })}
        </div>
      </div>
      )}

      {viewerImageIndex !== null && displayImages[viewerImageIndex] && (
        <ImageViewer
          imageUrl={playbackUrlOf(displayImages[viewerImageIndex])}
          previewUrl={
            kindOf(displayImages[viewerImageIndex]) === "image"
              ? viewerPreviewUrlOf(displayImages[viewerImageIndex])
              : undefined
          }
          deferFullRes={kindOf(displayImages[viewerImageIndex]) === "image"}
          kind={kindOf(displayImages[viewerImageIndex])}
          posterUrl={
            kindOf(displayImages[viewerImageIndex]) === "video"
              ? posterUrlForVideo(displayImages[viewerImageIndex].url)
              : undefined
          }
          galleryId={displayImages[viewerImageIndex].galleryId ?? null}
          onClose={() => setViewerImageIndex(null)}
          onNavigate={handleNavigate}
          hasPrev={viewerImageIndex > 0}
          hasNext={viewerImageIndex < displayImages.length - 1}
        />
      )}
    </>
  );
}
