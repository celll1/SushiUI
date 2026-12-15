"use client";

import React, { createContext, useContext, useState, useEffect, useCallback, useRef, useMemo, ReactNode } from "react";
import {
  fetchSchemaBootstrap,
  fetchGenerationDefaults,
  fetchTrainingDefaults,
  fetchTaggerTrainingDefaults,
  fetchStyleTrainingDefaults,
  fetchVaeTrainingDefaults,
  fetchLrRetargetDefaults,
  fetchLrTriggerDefaults,
  fetchTimestepDefaultsByArch,
  fetchBundleVaeDefaultsByArch,
  fetchArchCapabilities,
  fetchGenerationSettings,
  getCurrentModel,
  getMediaAnalysisDefaults,
  GenerationDefaultsResponse,
  MediaAnalysisDefaults,
  ArchCapabilities,
  VideoConstraints,
  LrRetargetDefaults,
  LrTriggerDefaults,
  StyleTrainingConfig,
  ModelInfo as LoadedModelInfo,
} from "@/utils/api";
import { useAuth } from "@/contexts/AuthContext";
import { overlayLoadedVideoConstraints } from "@/utils/videoCodecGeometry";

// Loaded-model info object returned by GET /models/current -> model_info.
// Single source of truth for the currently loaded model across generation panels.
export interface ModelInfo extends Partial<LoadedModelInfo> {
  is_video?: boolean;
  is_audio?: boolean;
  // MiniMax-H3 only: which of the two released transformer partitions is
  // loaded ("fl2va" | "ref2va"). They share every other component and are
  // otherwise indistinguishable, and which one is loaded decides which
  // workflows the model can serve -- ref2va is the only one that reads
  // reference rows (/generate/ref2vid).
  variant?: string;
  // Qwen-Image 2.1 component formats reported by the loaded model.
  transformer_variant?: string;
  text_encoder_variant?: string;
  source?: string;
  is_v_prediction?: boolean;
  generation_identity?: import("@/utils/generationIdentity").GenerationModelIdentity | null;
  model_revision?: number;
  component_revision?: number;
  // Latent channels of the LOADED model: the architecture's own count unless the
  // checkpoint declares a swapped VAE. Never re-derive this from `type`.
  latent_channels?: number | null;
  // Present only when the checkpoint declares a VAE that is not the
  // architecture's own. struct_native answers "same latent shape",
  // identity_native "same VAE weights": a fine-tuned copy of the native VAE is
  // struct_native=true, identity_native=false.
  vae_struct_native?: boolean;
  vae_identity_native?: boolean;
  [key: string]: unknown;
}

interface StartupContextType {
  isBackendReady: boolean;
  modelLoaded: boolean;
  // Currently loaded model info (model_info from GET /models/current), or null.
  modelInfo: ModelInfo | null;
  // Derived convenience flag: modelInfo?.is_video === true.
  isVideo: boolean;
  // Derived convenience flag: modelInfo?.is_audio === true.
  isAudio: boolean;
  // Re-fetch modelInfo (call after a (re)load so the shared source updates).
  // Resolves to the freshly fetched info, or the last known info if the
  // request failed.
  refreshModelInfo: () => Promise<ModelInfo | null>;
  // Authoritative modality check for dispatch time. Re-fetches
  // GET /models/current and returns the modality of what is ACTUALLY loaded,
  // so a panel never routes an image request to a video model (or vice versa)
  // on the strength of a cached flag. `fresh` is false when the request failed
  // and the cached flags were used instead.
  resolveModality: () => Promise<{ isVideo: boolean; isAudio: boolean; fresh: boolean; modelInfo: ModelInfo | null }>;
  // Increments whenever the loaded model's identity changes (arch/source/
  // variant/modality). Components holding their own copy of GET /models/current
  // can use it as an effect dependency to re-fetch.
  modelInfoVersion: number;
  generationDefaults: GenerationDefaultsResponse | null;
  trainingDefaults: Record<string, unknown> | null;
  trainingSampleDefaultsByArch: Record<string, Record<string, unknown>> | null;
  trainingGuidanceLossDefaultsByArch: Record<string, number> | null;
  taggerTrainingDefaults: Record<string, unknown> | null;
  // null also when the backend predates GET /schema/style-training-defaults.
  styleTrainingDefaults: StyleTrainingConfig | null;
  vaeTrainingDefaults: Record<string, unknown> | null;
  // What an omitted field of a runtime LR retarget resolves to, and the three
  // vocabularies its form offers.
  lrRetargetDefaults: LrRetargetDefaults | null;
  // The one trigger field with a default (max_fires). Everything a predicate
  // reads is required and deliberately absent (D46).
  lrTriggerDefaults: LrTriggerDefaults | null;
  timestepDefaultsByArch: Record<string, Record<string, unknown>> | null;
  bundleVaeDefaultsByArch: Record<string, boolean> | null;
  // Per-architecture capability matrix (GET /schema/arch-capabilities).
  // null until fetched; archSupportsFeature() treats null as "supported" so a
  // control is never hidden just because the matrix has not arrived.
  archCapabilities: ArchCapabilities | null;
  // GET /schema/media-analysis-defaults ({defaults, limits}); undefined until fetched,
  // null when the request failed. Players read query defaults and caps only here.
  mediaAnalysisDefaults: MediaAnalysisDefaults | null | undefined;
  // Upper bound for the video frame-count SLIDER TRACK (backend UserSettings.
  // video_frame_slider_max, GET /settings/generation). null = unset = the
  // slider's own built-in track reach (VideoFrameCountSlider's constants).
  // Never bounds the paired number box.
  videoFrameSliderMax: number | null;
  // Updates the live value above without a re-fetch or a page reload. The
  // Settings page's video-frame-slider-max control calls this immediately
  // after a successful POST /settings/generation write, so panels reading
  // videoFrameSliderMax see the new bound at once -- otherwise it would only
  // ever change on the next full page load, since fetchStartupPayloads runs
  // once from a mount effect.
  setVideoFrameSliderMax: (value: number | null) => void;
  // User overrides for slider/number-input UPPER BOUNDS (backend
  // UserSettings.slider_bounds, GET /settings/generation), keyed by
  // PARAM_BOUNDS bound name. A key absent means that bound uses its
  // registry `builtin` (generationDefaults?.param_bounds). Resolved together
  // with the registry by frontend/src/utils/paramBounds.ts's resolveBound().
  sliderBounds: Record<string, number>;
  // Updates the live map without a re-fetch, same pattern as
  // setVideoFrameSliderMax -- called by the Settings page's "Slider Bounds"
  // card right after a successful POST /settings/generation write, so every
  // mounted panel's resolveBound() call sees the new override at once.
  setSliderBounds: (value: Record<string, number>) => void;
}

const StartupContext = createContext<StartupContextType>({
  isBackendReady: false,
  modelLoaded: false,
  modelInfo: null,
  isVideo: false,
  isAudio: false,
  refreshModelInfo: async () => null,
  resolveModality: async () => ({ isVideo: false, isAudio: false, fresh: false, modelInfo: null }),
  modelInfoVersion: 0,
  generationDefaults: null,
  trainingDefaults: null,
  trainingSampleDefaultsByArch: null,
  trainingGuidanceLossDefaultsByArch: null,
  taggerTrainingDefaults: null,
  styleTrainingDefaults: null,
  vaeTrainingDefaults: null,
  lrRetargetDefaults: null,
  lrTriggerDefaults: null,
  timestepDefaultsByArch: null,
  bundleVaeDefaultsByArch: null,
  archCapabilities: null,
  mediaAnalysisDefaults: undefined,
  videoFrameSliderMax: null,
  setVideoFrameSliderMax: () => {},
  sliderBounds: {},
  setSliderBounds: () => {},
});

export const useStartup = () => useContext(StartupContext);

interface StartupProviderProps {
  children: ReactNode;
}

// Startup readiness poll: fast, but only until the backend answers with a
// loaded model (or the cap below is reached). This is a busy-wait for the
// backend process to come up, not a steady-state mechanism.
const READY_POLL_MS = 1000;
const READY_POLL_TIMEOUT_MS = 60000;
// Steady-state refresh of GET /models/current. Deliberately slow: the model can
// change without this page doing anything (API call, backend restart, another
// tab, an agent), and a page that never re-checks routes generation requests at
// a model that is no longer loaded. Skipped entirely while the tab is hidden;
// a tab returning to the foreground refreshes immediately instead.
const MODEL_SYNC_MS = 20000;

// Identity of a loaded model, for change detection. Deliberately narrow: these
// are the fields that change what the UI must render or where it must dispatch.
function modelIdentity(info: ModelInfo | null): string {
  if (!info) return "";
  return JSON.stringify([info.type ?? null, info.source ?? null, info.variant ?? null,
                         info.is_video === true, info.is_audio === true,
                         info.model_revision ?? null, info.component_revision ?? null,
                         info.generation_identity?.server_id ?? null]);
}

export function StartupProvider({ children }: StartupProviderProps) {
  const { isAuthenticated, isAuthEnabled, isLoading: authLoading } = useAuth();
  const canBootstrap = !authLoading && (!isAuthEnabled || isAuthenticated);
  const [isBackendReady, setIsBackendReady] = useState(false);
  const [modelLoaded, setModelLoaded] = useState(false);
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [hasShownAlert, setHasShownAlert] = useState(false);
  const [generationDefaults, setGenerationDefaults] = useState<GenerationDefaultsResponse | null>(null);
  const [trainingDefaults, setTrainingDefaults] = useState<Record<string, unknown> | null>(null);
  const [trainingSampleDefaultsByArch, setTrainingSampleDefaultsByArch] = useState<Record<string, Record<string, unknown>> | null>(null);
  const [trainingGuidanceLossDefaultsByArch, setTrainingGuidanceLossDefaultsByArch] = useState<Record<string, number> | null>(null);
  const [taggerTrainingDefaults, setTaggerTrainingDefaults] = useState<Record<string, unknown> | null>(null);
  const [styleTrainingDefaults, setStyleTrainingDefaults] = useState<StyleTrainingConfig | null>(null);
  const [vaeTrainingDefaults, setVaeTrainingDefaults] = useState<Record<string, unknown> | null>(null);
  const [lrRetargetDefaults, setLrRetargetDefaults] = useState<LrRetargetDefaults | null>(null);
  const [lrTriggerDefaults, setLrTriggerDefaults] = useState<LrTriggerDefaults | null>(null);
  const [timestepDefaultsByArch, setTimestepDefaultsByArch] = useState<Record<string, Record<string, unknown>> | null>(null);
  const [bundleVaeDefaultsByArch, setBundleVaeDefaultsByArch] = useState<Record<string, boolean> | null>(null);
  const [archCapabilities, setArchCapabilities] = useState<ArchCapabilities | null>(null);
  const [mediaAnalysisDefaults, setMediaAnalysisDefaults] = useState<MediaAnalysisDefaults | null | undefined>(undefined);
  const [videoFrameSliderMax, setVideoFrameSliderMax] = useState<number | null>(null);
  const [sliderBounds, setSliderBounds] = useState<Record<string, number>>({});

  const [modelInfoVersion, setModelInfoVersion] = useState(0);
  // Last known info, kept in a ref so a failed refresh can fall back to it
  // without making every caller depend on render timing.
  const modelInfoRef = useRef<ModelInfo | null>(null);
  const modelIdentityRef = useRef<string>("");
  const modelSyncInFlightRef = useRef<Promise<{ ok: boolean; modelInfo: ModelInfo | null }> | null>(null);
  // Startup payload fetch state. A ref, not component state, because it guards
  // an in-flight request: two callers in the same tick must share one fetch.
  const payloadsLoadedRef = useRef(false);
  const payloadsInFlightRef = useRef<Promise<void> | null>(null);

  // Fetch the backend-owned startup payloads (param defaults + capability
  // matrix). Idempotent and re-runnable: a call after success is a no-op, and
  // concurrent calls share one in-flight request, so it is safe to invoke from
  // every place that learns the backend is up.
  const fetchStartupPayloads = useCallback(async (): Promise<void> => {
    if (payloadsLoadedRef.current) return;
    if (payloadsInFlightRef.current) return payloadsInFlightRef.current;

    const inFlight = (async () => {
      try {
        let genDef: GenerationDefaultsResponse;
        let trainDef: Record<string, unknown>;
        let taggerDef: Record<string, unknown>;
        let styleDef: StyleTrainingConfig | null;
        let vaeDef: Record<string, unknown>;
        let lrRetargetDef: LrRetargetDefaults | null;
        let lrTriggerDef: LrTriggerDefaults | null;
        let tsByArch: Record<string, Record<string, unknown>>;
        let bvByArch: Record<string, boolean>;
        let archCaps: ArchCapabilities;
        let genSettings: { video_frame_slider_max?: number | null; slider_bounds?: Record<string, number> };
        let mediaDef: MediaAnalysisDefaults | null;

        // Prefer single-RTT /schema/bootstrap (with HTTP ETag/304); fall back to individual calls if absent.
        let bootstrap = null;
        try {
          bootstrap = await fetchSchemaBootstrap();
        } catch (err: any) {
          const status = err?.response?.status;
          if (status !== 404 && status !== 405) throw err;
        }

        if (bootstrap) {
          genDef = bootstrap.generation_defaults;
          trainDef = bootstrap.training_defaults;
          taggerDef = bootstrap.tagger_training_defaults;
          styleDef = bootstrap.style_training_defaults ?? null;
          vaeDef = bootstrap.vae_training_defaults;
          lrRetargetDef = bootstrap.lr_retarget_defaults ?? null;
          lrTriggerDef = bootstrap.lr_trigger_defaults ?? null;
          tsByArch = bootstrap.timestep_defaults_by_arch;
          bvByArch = bootstrap.bundle_vae_defaults_by_arch;
          archCaps = bootstrap.arch_capabilities;
          genSettings = bootstrap.generation_settings ?? {};
          mediaDef = bootstrap.media_analysis_defaults ?? null;
        } else {
          [genDef, trainDef, taggerDef, styleDef, vaeDef, lrRetargetDef, lrTriggerDef, tsByArch, bvByArch, archCaps, genSettings, mediaDef] = await Promise.all([
            fetchGenerationDefaults(),
            fetchTrainingDefaults(),
            fetchTaggerTrainingDefaults(),
            fetchStyleTrainingDefaults().catch(() => null),
            fetchVaeTrainingDefaults(),
            fetchLrRetargetDefaults().catch(() => null),
            fetchLrTriggerDefaults().catch(() => null),
            fetchTimestepDefaultsByArch(),
            fetchBundleVaeDefaultsByArch(),
            fetchArchCapabilities(),
            fetchGenerationSettings(),
            getMediaAnalysisDefaults().catch(() => null),
          ]);
        }
        setGenerationDefaults(genDef);
        const { _sample_defaults_by_arch: sampleByArch,
                _guidance_loss_defaults_by_arch: guidanceByArch,
                ...flatTrainDef } = trainDef;
        setTrainingDefaults(flatTrainDef);
        setTrainingSampleDefaultsByArch(
          (sampleByArch as Record<string, Record<string, unknown>> | undefined) ?? null
        );
        setTrainingGuidanceLossDefaultsByArch(
          (guidanceByArch as Record<string, number> | undefined) ?? null
        );
        setTaggerTrainingDefaults(taggerDef);
        setStyleTrainingDefaults(styleDef);
        setVaeTrainingDefaults(vaeDef);
        setLrRetargetDefaults(lrRetargetDef);
        setLrTriggerDefaults(lrTriggerDef);
        setTimestepDefaultsByArch(tsByArch);
        setBundleVaeDefaultsByArch(bvByArch);
        setArchCapabilities(archCaps);
        setMediaAnalysisDefaults(mediaDef);
        setVideoFrameSliderMax(genSettings.video_frame_slider_max ?? null);
        setSliderBounds(genSettings.slider_bounds ?? {});
        payloadsLoadedRef.current = true;
        console.log("[StartupContext] Param defaults + arch capabilities loaded from backend");
      } catch (e) {
        // Left unset so a later attempt retries; consumers fall back meanwhile.
        console.warn("[StartupContext] Failed to fetch param defaults, using hardcoded fallbacks", e);
      } finally {
        payloadsInFlightRef.current = null;
      }
    })();

    payloadsInFlightRef.current = inFlight;
    return inFlight;
  }, []);

  // Single fetch path for GET /models/current. Every caller (startup poll,
  // background sync, ModelLoadSection, dispatch-time modality check) goes
  // through this so the shared state can never disagree with itself.
  const syncModelInfo = useCallback(async (): Promise<{ ok: boolean; modelInfo: ModelInfo | null }> => {
    if (modelSyncInFlightRef.current) return modelSyncInFlightRef.current;

    const inFlight = (async () => {
      try {
        // Via the shared client (baseURL "/api/v1"): the unversioned
        // "/api/models/current" answers with a 308 to the versioned path, so a
        // raw fetch of it costs two round trips per sync.
        const data = await getCurrentModel();
        const info: ModelInfo | null = data.loaded ? ((data.model_info as ModelInfo) ?? null) : null;

        setIsBackendReady(true);
        setModelLoaded(data.loaded === true);
        setModelInfo(info);
        modelInfoRef.current = info;

        const identity = modelIdentity(info);
        if (identity !== modelIdentityRef.current) {
          modelIdentityRef.current = identity;
          // Bump only on a real change, so consumers keyed on this do not
          // re-fetch every background tick.
          setModelInfoVersion((v) => v + 1);
        }

        void fetchStartupPayloads();
        return { ok: true, modelInfo: info };
      } catch (error) {
        // Backend down / restarting: keep the last known info rather than
        // claiming nothing is loaded.
        console.warn("[StartupContext] /models/current failed; keeping last known model info", error);
        return { ok: false, modelInfo: modelInfoRef.current };
      } finally {
        modelSyncInFlightRef.current = null;
      }
    })();

    modelSyncInFlightRef.current = inFlight;
    return inFlight;
  }, [fetchStartupPayloads]);

  // Re-fetch the currently loaded model info. Panels call this after a
  // (re)load so modelInfo/isVideo stay the single source of truth.
  const refreshModelInfo = useCallback(async (): Promise<ModelInfo | null> => {
    const { modelInfo: info } = await syncModelInfo();
    return info;
  }, [syncModelInfo]);

  // Dispatch-time modality check. Panels call this immediately before choosing
  // between the image / video / audio endpoint: a cached flag can be wrong for
  // as long as the sync interval, and a wrong route is a 400 with a confusing
  // message, whereas this check is one cheap request.
  const resolveModality = useCallback(async () => {
    const { ok, modelInfo: info } = await syncModelInfo();
    return {
      isVideo: info?.is_video === true,
      isAudio: info?.is_audio === true,
      fresh: ok,
      // The whole record, so a caller that needs more than the modality (e.g.
      // MiniMax-H3's fl2va/ref2va `variant`) reads it from the same fresh
      // fetch rather than from its own possibly-lagging copy.
      modelInfo: info,
    };
  }, [syncModelInfo]);

  // Startup readiness poll. StrictMode-safe: the only guard is per-effect-run
  // (`cancelled`), so the dev-mode mount/unmount/mount cycle re-arms the poll
  // instead of latching a module-level flag that outlives the interval it was
  // guarding -- which is what previously left modelInfo/archCapabilities/all
  // the *Defaults null for the entire life of the page.
  useEffect(() => {
    if (!canBootstrap) return;
    let cancelled = false;
    let pollInterval: ReturnType<typeof setInterval> | null = null;

    const stopPolling = () => {
      if (pollInterval !== null) {
        clearInterval(pollInterval);
        pollInterval = null;
      }
    };

    const tick = async () => {
      if (cancelled) return;
      const { ok, modelInfo: info } = await syncModelInfo();
      if (cancelled) return;
      if (ok && info) stopPolling();
    };

    void tick(); // first attempt immediately, not after READY_POLL_MS
    pollInterval = setInterval(() => { void tick(); }, READY_POLL_MS);
    const timeout = setTimeout(stopPolling, READY_POLL_TIMEOUT_MS);

    return () => {
      cancelled = true;
      stopPolling();
      clearTimeout(timeout);
    };
  }, [canBootstrap, syncModelInfo]);

  // Steady-state sync: the loaded model can change without this page acting
  // (API call, backend restart, second tab, agent). Slow, and suspended while
  // the tab is hidden; a tab regaining focus refreshes at once.
  useEffect(() => {
    if (!canBootstrap) return;
    const syncIfVisible = () => {
      if (typeof document !== "undefined" && document.visibilityState === "hidden") return;
      void syncModelInfo();
    };

    const interval = setInterval(syncIfVisible, MODEL_SYNC_MS);
    const onVisibilityChange = () => {
      if (document.visibilityState === "visible") void syncModelInfo();
    };
    window.addEventListener("focus", syncIfVisible);
    document.addEventListener("visibilitychange", onVisibilityChange);

    return () => {
      clearInterval(interval);
      window.removeEventListener("focus", syncIfVisible);
      document.removeEventListener("visibilitychange", onVisibilityChange);
    };
  }, [canBootstrap, syncModelInfo]);

  // Polls return fresh objects; only geometry changes should renormalize panels.
  const loadedGeometryKey = JSON.stringify(modelInfo?.loaded_video_constraints ?? null);
  const loadedArch = modelInfo?.type;
  const effectiveArchCapabilities = useMemo(() => {
    const geometry: VideoConstraints | undefined = loadedGeometryKey === "null"
      ? undefined : JSON.parse(loadedGeometryKey);
    return overlayLoadedVideoConstraints(archCapabilities, { type: loadedArch, loaded_video_constraints: geometry });
  }, [archCapabilities, loadedArch, loadedGeometryKey]);

  return (
    <StartupContext.Provider value={{
      isBackendReady,
      modelLoaded,
      modelInfo,
      isVideo: modelInfo?.is_video === true,
      isAudio: modelInfo?.is_audio === true,
      refreshModelInfo,
      resolveModality,
      modelInfoVersion,
      generationDefaults,
      trainingDefaults,
      trainingSampleDefaultsByArch,
      trainingGuidanceLossDefaultsByArch,
      taggerTrainingDefaults,
      styleTrainingDefaults,
      vaeTrainingDefaults,
      lrRetargetDefaults,
      lrTriggerDefaults,
      timestepDefaultsByArch,
      bundleVaeDefaultsByArch,
      archCapabilities: effectiveArchCapabilities,
      mediaAnalysisDefaults,
      videoFrameSliderMax,
      setVideoFrameSliderMax,
      sliderBounds,
      setSliderBounds,
    }}>
      {children}
    </StartupContext.Provider>
  );
}
