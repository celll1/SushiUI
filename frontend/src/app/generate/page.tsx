"use client";

import { useState, useEffect, useRef } from "react";
import dynamic from "next/dynamic";
import { useSearchParams } from "next/navigation";
import Sidebar from "@/components/common/Sidebar";
import FloatingGallery, { GalleryEntry } from "@/components/common/FloatingGallery";
import GenerationQueue from "@/components/common/GenerationQueue";
import GPUMonitor from "@/components/common/GPUMonitor";
import ProtectedRoute from "@/components/common/ProtectedRoute";
import { useGenerationQueue } from "@/contexts/GenerationQueueContext";
import { useStartup } from "@/contexts/StartupContext";

const panelLoading = () => (
  <div className="flex h-64 items-center justify-center text-sm text-gray-400">
    Loading panel...
  </div>
);

const Txt2ImgPanel = dynamic(() => import("@/components/generation/Txt2ImgPanel"), { ssr: false, loading: panelLoading });
const Img2ImgPanel = dynamic(() => import("@/components/generation/Img2ImgPanel"), { ssr: false, loading: panelLoading });
const Img2TxtPanel = dynamic(() => import("@/components/generation/Img2TxtPanel"), { ssr: false, loading: panelLoading });
const InpaintPanel = dynamic(() => import("@/components/generation/InpaintPanel"), { ssr: false, loading: panelLoading });
const OutpaintPanel = dynamic(() => import("@/components/generation/OutpaintPanel"), { ssr: false, loading: panelLoading });
const IrisDownstreamPanel = dynamic(() => import("@/components/generation/IrisDownstreamPanel"), { ssr: false, loading: panelLoading });
const UpscalePanel = dynamic(() => import("@/components/generation/UpscalePanel"), { ssr: false, loading: panelLoading });

export default function GeneratePage() {
  return (
    <ProtectedRoute>
      <GeneratePageContent />
    </ProtectedRoute>
  );
}

type GenerateTab = "txt2img" | "img2img" | "img2txt" | "inpaint" | "outpaint" | "upscale" | "iris_downstream";

function tabFromParam(value: string | null): GenerateTab {
  return value === "img2img" || value === "img2txt" || value === "inpaint" || value === "outpaint" || value === "upscale" || value === "iris_downstream"
    ? value
    : "txt2img";
}

function GeneratePageContent() {
  const searchParams = useSearchParams();
  const tabParam = searchParams.get("tab");
  // Honour a deep-linked tab on the first render. Initialising to txt2img and
  // correcting it in an effect mounted the wrong generation panel for one
  // commit, starting its model/candidate requests before immediately unmounting it.
  const [activeTab, setActiveTab] = useState<GenerateTab>(() => tabFromParam(tabParam));
  const [galleryImages, setGalleryImages] = useState<GalleryEntry[]>([]);
  const [maxGalleryImages, setMaxGalleryImages] = useState(30);
  const { setGenerateForever, resultFeed } = useGenerationQueue();
  const { modelInfo, archCapabilities } = useStartup();
  const lastFeedIdRef = useRef(0);
  const canImg2Txt = Boolean(
    modelInfo?.type
    && archCapabilities?.text_output_modes?.[modelInfo.type]?.includes("img2txt"),
  );

  useEffect(() => {
    if (tabParam !== null) setActiveTab(tabFromParam(tabParam));
  }, [tabParam]);

  useEffect(() => {
    if (archCapabilities !== null && activeTab === "img2txt" && !canImg2Txt) {
      setActiveTab("txt2img");
    }
  }, [activeTab, archCapabilities, canImg2Txt]);

  useEffect(() => {
    const savedMaxImages = localStorage.getItem('floating_gallery_max_images');
    if (savedMaxImages) {
      setMaxGalleryImages(parseInt(savedMaxImages));
    }
  }, []);

  useEffect(() => {
    setGenerateForever(false);
  }, [activeTab, setGenerateForever]);

  // Every generation result, from the global queue processor -- the panels no
  // longer dispatch, so this is the only source.
  useEffect(() => {
    const fresh = resultFeed.filter((entry) => entry.id > lastFeedIdRef.current);
    if (fresh.length === 0) return;
    lastFeedIdRef.current = fresh[fresh.length - 1].id;
    setGalleryImages((prev) => [
      ...prev,
      ...fresh.map((entry) => ({
        url: entry.url,
        timestamp: entry.timestamp,
        kind: entry.kind,
        playbackUrl: entry.playbackUrl,
        galleryId: entry.galleryId,
        label: entry.label,
        groupId: entry.groupId,
      })),
    ]);
  }, [resultFeed]);

  return (
    <div className="app-shell">
      <Sidebar />
      <main className="app-main compact-workspace relative flex flex-col overflow-hidden">
        <header className="app-topbar flex-wrap gap-x-5 gap-y-1 py-1 lg:flex-nowrap lg:py-0">
          <div className="hidden shrink-0 lg:block">
            <p className="app-kicker">Create</p>
            <h1 className="app-title">Generate</h1>
          </div>

          {/* Tabs */}
          <div className="app-tabs min-w-0 flex-1 border-b-0">
          <button
            onClick={() => setActiveTab("txt2img")}
            className={`app-tab ${
              activeTab === "txt2img"
                ? "app-tab-active"
                : ""
            }`}
          >
            txt2img
          </button>
          <button
            onClick={() => setActiveTab("img2img")}
            className={`app-tab ${
              activeTab === "img2img"
                ? "app-tab-active"
                : ""
            }`}
          >
            img2img
          </button>
          {canImg2Txt && (
            <button
              onClick={() => setActiveTab("img2txt")}
              className={`app-tab ${activeTab === "img2txt" ? "app-tab-active" : ""}`}
            >
              img2txt
            </button>
          )}
          <button
            onClick={() => setActiveTab("inpaint")}
            className={`app-tab ${
              activeTab === "inpaint"
                ? "app-tab-active"
                : ""
            }`}
          >
            inpaint
          </button>
          <button
            onClick={() => setActiveTab("outpaint")}
            className={`app-tab ${
              activeTab === "outpaint"
                ? "app-tab-active"
                : ""
            }`}
          >
            outpaint
          </button>
          <button
            onClick={() => setActiveTab("upscale")}
            className={`app-tab ${
              activeTab === "upscale"
                ? "app-tab-active"
                : ""
            }`}
          >
            Upscale
          </button>
          <button onClick={() => setActiveTab("iris_downstream")} className={`app-tab ${activeTab === "iris_downstream" ? "app-tab-active" : ""}`}>Iris depth / restore</button>
          </div>
        </header>

        {/* Tab Content */}
        <div className="app-content flex-1 overflow-auto">
          {activeTab === "txt2img" && <Txt2ImgPanel onTabChange={(tab) => setActiveTab(tab)} />}
          {activeTab === "img2img" && <Img2ImgPanel onTabChange={(tab) => setActiveTab(tab)} />}
          {activeTab === "img2txt" && canImg2Txt && <Img2TxtPanel />}
          {activeTab === "inpaint" && <InpaintPanel onTabChange={(tab) => setActiveTab(tab)} />}
          {activeTab === "outpaint" && <OutpaintPanel onTabChange={(tab) => setActiveTab(tab)} />}
          {activeTab === "iris_downstream" && <IrisDownstreamPanel />}
          {activeTab === "upscale" && <UpscalePanel onTabChange={(tab) => setActiveTab(tab)} />}
        </div>
      </main>

      {/* Floating Gallery - shared across all tabs */}
      <FloatingGallery images={galleryImages} maxImages={maxGalleryImages} />

      {/* GPU Monitor */}
      <GPUMonitor />
    </div>
  );
}
