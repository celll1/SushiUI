"use client";

import { useState, useEffect, useId } from "react";
import Card from "./Card";
import Button from "./Button";
import Select from "./Select";
import MiniMaxH3ReferenceBankPanel from "./MiniMaxH3ReferenceBankPanel";
import DiTRewiringSummary from "./DiTRewiringSummary";
import ModelParameterStructure from "./ModelParameterStructure";
import DiTAcousticExportPanel from "./DiTAcousticExportPanel";
import { ChevronDown, ChevronUp, Folder } from "lucide-react";
import { useStartup } from "@/contexts/StartupContext";
import { getModels, loadModel, fetchTextEncoders } from "@/utils/api";
import type { TextEncoderEntry } from "@/utils/api";
import { archDisplayName } from "@/utils/archConstraints";
import type { MiniMaxH3LoadOptions } from "./MiniMaxH3LoadOptions";

interface Model {
  name: string;
  path: string;
  type: string;
  source_type: string;
  size_gb?: number;
  source_dir?: string;
  // Detected model architecture (sd15/sdxl/zimage/flux2/...). Falls back to
  // `type` (diffusers/safetensors, a file-format label, not an arch) when
  // the registry couldn't classify the arch for some reason.
  architecture?: string;
  variant?: string;
}

const variantDisplayName = (
  architecture: string | undefined,
  variant: string | undefined
): string | null => {
  if (architecture !== "qwen_image_21") return variant || null;
  if (variant === "original" || variant === "bf16") return "Original";
  if (variant === "int8_convrot") return "INT8 ConvRot";
  return variant || null;
};

interface ModelSelectorProps {
  onModelLoad?: (modelInfo: any) => void;
  embedded?: boolean;
  // MiniMax-H3 load-time choices. Owned by the host because their controls
  // render in the Components tab while the Load button below sends them.
  h3LoadOptions: MiniMaxH3LoadOptions;
  // Which checkpoint the Load button would load; path is "" when none is picked.
  onSelectionChange: (path: string, isMiniMaxH3: boolean) => void;
  // True while a load is in flight.
  onLoadingChange?: (loading: boolean) => void;
}

// The merged pair a LOADED MiniMax-H3 DiT was built from, read from
// current_model_info rather than from the selection above it: the two disagree
// the moment the user edits the recipe without pressing Load.
const hybridSummary = (modelInfo: any): string | null => {
  const hybrid = modelInfo?.hybrid;
  if (!hybrid || modelInfo?.variant !== "hybrid") return null;
  const recipe = hybrid.hybrid_recipe || {};
  const base = hybrid.base_variant || hybrid.base_file || "base";
  const overlay = hybrid.overlay_variant || hybrid.overlay_file || "overlay";
  const range = `blocks ${recipe.block_range_start}..${recipe.block_range_end}`;
  const final = recipe.final_adaln_from_overlay ? " + final AdaLN" : "";
  return `${base} + ${overlay} / ${range}${final}`;
};

export default function ModelSelector({
  onModelLoad,
  embedded = false,
  h3LoadOptions,
  onSelectionChange,
  onLoadingChange,
}: ModelSelectorProps) {
  const { isBackendReady, modelInfo, modelInfoVersion, refreshModelInfo } = useStartup();
  const [models, setModels] = useState<Model[]>([]);
  const [modelsLoading, setModelsLoading] = useState(true);
  const [loading, setLoading] = useState(false);
  const [selectedModelPath, setSelectedModelPath] = useState<string>("");
  const [selectedArchitecture, setSelectedArchitecture] = useState<string>("all");
  const [selectedSourceDir, setSelectedSourceDir] = useState<string>("all");
  const [showDirectoryFilter, setShowDirectoryFilter] = useState(false);
  const [loadError, setLoadError] = useState("");
  const [animaTextEncoderChoices, setAnimaTextEncoderChoices] = useState<Record<string, string>>({});
  const animaEncoderId = useId();
  const animaTextEncoder = animaTextEncoderChoices[selectedModelPath] ??
    (modelInfo?.source === selectedModelPath ? modelInfo?.text_encoder_file || "" : "");
  const [textEncoders, setTextEncoders] = useState<TextEncoderEntry[]>([]);

  useEffect(() => {
    if (!isBackendReady) return;
    let cancelled = false;
    // Directory discovery is not part of current-model confirmation. Give the
    // shared /models/current request and panel restoration the first turn.
    const timer = window.setTimeout(() => {
      getModels()
        .then((data) => {
          if (!cancelled) setModels(data.models || []);
        })
        .catch((error) => console.error("Failed to load models:", error))
        .finally(() => {
          if (!cancelled) setModelsLoading(false);
        });
    }, 250);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [isBackendReady]);

  // StartupContext is the single current-model fetch path. Mirror only the
  // selected dropdown value here; a panel mount must not start another copy of
  // GET /models/current.
  useEffect(() => {
    if (modelInfo?.source) setSelectedModelPath(String(modelInfo.source));
  }, [modelInfo?.source]);

  const currentModel = modelInfo;
  const activeVariant = currentModel
    ? variantDisplayName(currentModel.type, currentModel.transformer_variant)
    : null;

  // Loading the model that is ALREADY loaded sends force=true: without it the
  // backend early-returns and the click does nothing at all. That reload is the
  // documented (and only) way to undo per-session mutations of the loaded
  // components — above all the one-way in-place INT8 conversion
  // (unet_quantization="int8" on anima/krea2/flux2/ideogram4), whose warnings tell the user to
  // load the model again.
  const handleLoadModel = async (sourceType: string, source: string) => {
    setLoading(true);
    setLoadError("");
    // Same path => force, which is also what makes a changed text encoder or
    // projection take effect: the backend early-returns on an identical
    // model_id, and the encoder choice is not part of that id.
    const isReload = currentModel?.source === source;
    const model = models.find(m => m.path === source);
    const isMiniMaxH3 = (model?.architecture || model?.type) === "minimax_h3";
    const isAnima = (model?.architecture || model?.type) === "anima";
    try {
      const data = await loadModel(
        sourceType,
        source,
        undefined,
        isReload,
        isAnima ? animaTextEncoder.trim() || null : isMiniMaxH3 ? h3LoadOptions.textEncoderFile : null,
        isMiniMaxH3 ? h3LoadOptions.clipProjectionFile : null,
        isMiniMaxH3 ? h3LoadOptions.hybrid : null
      );
      if (!data.success) {
        throw new Error(data.detail || data.message || "The model could not be loaded.");
      }
      const refreshed = await refreshModelInfo();
      if (onModelLoad) {
        await onModelLoad(data.model_info ?? refreshed);
      }
      const merged = hybridSummary(data.model_info);
      alert(
        (isReload ? "Model reloaded successfully!" : "Model loaded successfully!") +
          (merged
            ? `\n\nMerged checkpoint: ${merged}\nText-to-video is the only workflow released ` +
              "for a merged checkpoint. Keyframe conditioning, temporal inpaint, reference " +
              "rows, reference outpaint and chained continuation are refused."
            : "")
      );
    } catch (error: any) {
      console.error("Failed to load model:", error);
      await refreshModelInfo();
      const detail = error?.response?.data?.detail;
      setLoadError(
        (typeof detail === "string" && detail) ||
        error?.message ||
        "The model could not be loaded."
      );
    } finally {
      setLoading(false);
    }
  };

  // Architecture is the PRIMARY filter (which model family). Directory is
  // SECONDARY (where it's stored) and only narrows within the arch-filtered
  // set, so its options stay relevant to the current architecture selection.
  const archOf = (m: Model) => m.architecture || m.type || "Unknown";
  const uniqueArchitectures = Array.from(new Set(models.map(archOf))).sort();
  const archFilteredModels = models.filter(
    m => selectedArchitecture === "all" || archOf(m) === selectedArchitecture
  );
  const uniqueDirs = Array.from(new Set(archFilteredModels.map(m => m.source_dir || "Unknown")));
  const filteredModels = archFilteredModels.filter(
    m => selectedSourceDir === "all" || m.source_dir === selectedSourceDir
  );
  const selectedModel = models.find(m => m.path === selectedModelPath);
  const selectedVariant = selectedModel
    ? variantDisplayName(archOf(selectedModel), selectedModel.variant)
    : null;
  const selectedIsMiniMaxH3 = !!selectedModel && archOf(selectedModel) === "minimax_h3";
  const selectedIsAnima = !!selectedModel && archOf(selectedModel) === "anima";

  useEffect(() => {
    setLoadError("");
  }, [selectedModelPath]);

  useEffect(() => {
    if (!isBackendReady || !selectedIsAnima) return;
    let cancelled = false;
    fetchTextEncoders().then(data => {
      if (!cancelled) setTextEncoders(data.text_encoders || []);
    }).catch(() => { if (!cancelled) setTextEncoders([]); });
    return () => { cancelled = true; };
  }, [isBackendReady, selectedIsAnima]);
  // Both terms of the gate are computed in the render that draws the button.
  // The load-time state reaches its host through an effect, so it can still be
  // keyed to the previously selected base; an overlay checked against THAT base
  // says nothing about this one, and on a two-base tree it is plausibly this one.
  const hybridLoadBlocked = !selectedIsMiniMaxH3
    ? null
    : h3LoadOptions.keyedPath !== selectedModelPath
      ? "The load-time options are still catching up with this checkpoint."
      : h3LoadOptions.loadBlockedReason;
  const loadedHybridSummary = hybridSummary(currentModel);

  // The load-time selectors render in the host's Components tab, so the host
  // needs both the base path they list against and the load-in-flight state.
  useEffect(() => {
    onSelectionChange(selectedModelPath, selectedIsMiniMaxH3);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedModelPath, selectedIsMiniMaxH3]);
  useEffect(() => {
    onLoadingChange?.(loading);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [loading]);

  const content = (
    <div
      className="grid gap-2"
      style={{ gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 17rem), 1fr))" }}
    >
        {/* Current Model Display */}
        {currentModel && (
          <div className="h-full rounded-md border border-gray-700 bg-gray-800/70 p-2.5">
            <p className="app-kicker">Active model</p>
            <p className="mt-1 truncate text-xs font-medium text-white" title={currentModel.source}>
              {currentModel.source}
            </p>
            <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
              <p className="rounded bg-gray-900 px-2 py-0.5 text-[10px] text-gray-400">
                {archDisplayName(currentModel.type) || "Unknown"}
              </p>
              {activeVariant && (
                <p className="rounded bg-gray-900 px-2 py-0.5 text-[10px] text-gray-400">
                  {activeVariant}
                </p>
              )}
              {currentModel.is_v_prediction && (
                <span className="rounded bg-violet-600/80 px-2 py-0.5 text-[10px] text-white">
                  v-prediction
                </span>
              )}
              <ModelParameterStructure info={currentModel} />
              {currentModel.dit_rewiring_spec && <DiTRewiringSummary spec={currentModel.dit_rewiring_spec} tokenStride={currentModel.dit_rewiring_token_stride} temporalGeometry={currentModel.dit_rewiring_temporal_geometry} videoGeometry={currentModel.dit_rewiring_video_geometry} parameterCounts={currentModel.dit_rewiring_parameter_counts} />}
              {currentModel.type && ["yue2", "minimax_music3"].includes(currentModel.type) && currentModel.source?.toLowerCase().endsWith(".safetensors") &&
                <DiTAcousticExportPanel key={currentModel.source} modelPath={currentModel.source} onExported={path => {
                  setModels(previous => previous.some(model => model.path === path) ? previous : [...previous, {
                    ...previous.find(model => model.path === currentModel.source),
                    name: path.split(/[\\/]/).pop() || path, path,
                    type: "safetensors", source_type: "safetensors", architecture: currentModel.type,
                  }]);
                  setSelectedModelPath(path);
                }} />}

            {loadedHybridSummary && (
                <span className="rounded bg-amber-600/80 px-2 py-0.5 text-[10px] text-white">
                  merged
                </span>
              )}
            </div>
            {loadedHybridSummary && (
              <div className="mt-1.5 space-y-1 text-[11px] leading-relaxed">
                <p className="text-gray-300">{loadedHybridSummary}</p>
                <p className="text-amber-300">
                  Text-to-video is the only workflow released for a merged checkpoint, and every
                  such generation carries a warning naming the recipe and what the comparison
                  covered. Keyframe conditioning, temporal inpaint, reference rows, reference
                  outpaint and chained continuation return an error until each is measured.
                </p>
              </div>
            )}
          </div>
        )}
        {!currentModel && !isBackendReady && (
          <div className="h-full rounded-md border border-gray-700 bg-gray-800/70 p-2.5">
            <p className="app-kicker">Active model</p>
            <p className="mt-1 text-xs text-gray-400">Checking the backend for a loaded model...</p>
          </div>
        )}

        <div className={`grid gap-2 sm:grid-cols-2 ${currentModel || !isBackendReady ? "" : "lg:col-span-2"}`}>
          {models.length === 0 ? (
            <p className="text-gray-500 text-sm">
              {modelsLoading ? "Scanning model directories..." : "No local models found. Place models in the models/ directory."}
            </p>
          ) : (
            <>
              {/* Architecture Filter — PRIMARY (only shown when >1 architecture present) */}
              {uniqueArchitectures.length > 1 && (
                <Select
                  label="Architecture"
                  value={selectedArchitecture}
                  onChange={(e) => {
                    setSelectedArchitecture(e.target.value);
                    // Reset the secondary filter: its options are scoped to
                    // the arch selection, so a stale dir choice may no longer
                    // exist in the new set.
                    setSelectedSourceDir("all");
                  }}
                  options={[
                    { value: "all", label: "All architectures" },
                    ...uniqueArchitectures.map(arch => ({ value: arch, label: archDisplayName(arch) }))
                  ]}
                />
              )}

              {/* Model Dropdown */}
              <Select
                label="Model"
                className={uniqueArchitectures.length > 1 ? "" : "sm:col-span-2"}
                value={selectedModelPath}
                onChange={(e) => {
                  setSelectedModelPath(e.target.value);
                  setLoadError("");
                }}
                options={[
                  { value: "", label: "-- Select a model --" },
                  ...filteredModels.map(model => ({
                    value: model.path,
                    label: `${model.name} (${archDisplayName(archOf(model))}${variantDisplayName(archOf(model), model.variant) ? ` • ${variantDisplayName(archOf(model), model.variant)}` : ''}${model.size_gb ? ` • ${model.size_gb} GB` : ''})`
                  }))
                ]}
              />

              {/* Directory Filter — secondary to architecture and model. */}
              {uniqueDirs.length > 1 && (
                <div className="sm:col-span-2">
                  <button
                    type="button"
                    onClick={() => setShowDirectoryFilter(!showDirectoryFilter)}
                    className="flex items-center gap-1 text-xs text-gray-400 hover:text-gray-300"
                    aria-expanded={showDirectoryFilter}
                  >
                    <Folder className="h-3 w-3" />
                    More filters (directory)
                    {showDirectoryFilter ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
                  </button>
                  {showDirectoryFilter && (
                    <Select
                      className="mt-2"
                      label="Directory"
                      value={selectedSourceDir}
                      onChange={(e) => setSelectedSourceDir(e.target.value)}
                      options={[
                        { value: "all", label: "All Directories" },
                        ...uniqueDirs.map(dir => ({ value: dir, label: dir }))
                      ]}
                    />
                  )}
                </div>
              )}

              {/* The load-time text encoder, projection and overlay selectors
                  for a selected MiniMax-H3 checkpoint live in the host's
                  Components tab (MiniMaxH3LoadOptionsGroup); this component
                  only sends their values with the load request. */}
              {selectedModel && selectedIsMiniMaxH3 && (
                <p className="text-[11px] leading-relaxed text-gray-500 sm:col-span-2">
                  MiniMax-H3 text encoder, hidden-state projection and overlay checkpoint are on the
                  Components tab, under Load-time components. Their current values are sent with
                  this load.
                </p>
              )}

              {/* The reference bank is about the encoder that is LOADED, not the
                  one selected above, so it follows currentModel. */}
              {currentModel?.type === "minimax_h3" && (
                <MiniMaxH3ReferenceBankPanel className="sm:col-span-2" modelVersion={modelInfoVersion} />
              )}

              {selectedIsAnima && (
                <div className="sm:col-span-2 space-y-1">
                  <label className="block text-xs text-gray-300" htmlFor={animaEncoderId}>
                    Anima text encoder (optional explicit selection)
                  </label>
                  <input id={animaEncoderId} list={`${animaEncoderId}-candidates`}
                    value={animaTextEncoder} onChange={event => setAnimaTextEncoderChoices({
                      ...animaTextEncoderChoices, [selectedModelPath]: event.target.value })}
                    disabled={loading} placeholder="Automatic: match checkpoint identity"
                    className="w-full rounded border border-gray-700 bg-gray-900 px-2 py-1 text-xs" />
                  <datalist id={`${animaEncoderId}-candidates`}>
                    {textEncoders.map(entry => <option key={entry.path} value={entry.path}>{entry.name}</option>)}
                  </datalist>
                  <p className="text-[11px] text-gray-400">
                    Leave empty to resolve the recorded encoder. If unavailable, select a local Qwen3-0.6B
                    safetensors file or HF directory. Explicit selection permits a compatible replacement.
                  </p>
                </div>
              )}

              {/* Model Details */}
              {selectedModelPath && (() => {
                if (!selectedModel) return null;
                return (
                  <div className="rounded-md border border-gray-700 bg-gray-800/70 p-2 text-xs sm:col-span-2">
                    <div className="grid gap-2 sm:grid-cols-[auto_auto_minmax(0,1fr)_auto] sm:items-center">
                      <div>
                        <span className="text-gray-500">Architecture</span>
                        <span className="ml-1.5 text-white">{archDisplayName(archOf(selectedModel))}</span>
                        {selectedVariant && (
                          <div className="mt-0.5">
                            <span className="text-gray-500">Variant</span>
                            <span className="ml-1.5 text-white">{selectedVariant}</span>
                          </div>
                        )}
                      </div>
                      <div>
                        <span className="text-gray-500">Size</span>
                        <span className="ml-1.5 text-white">{selectedModel.size_gb ? `${selectedModel.size_gb} GB` : "N/A"}</span>
                      </div>
                      <p className="min-w-0 truncate font-mono text-[10px] text-gray-400" title={selectedModel.path}>{selectedModel.path}</p>
                      <Button
                        onClick={() => handleLoadModel(selectedModel.source_type, selectedModel.path)}
                        disabled={loading || !!hybridLoadBlocked}
                        title={hybridLoadBlocked || undefined}
                        className="w-full sm:w-auto"
                      >
                        {loading
                          ? "Loading..."
                          : currentModel?.source === selectedModelPath
                            ? "Reload Model"
                            : "Load Model"}
                      </Button>
                    </div>
                    {hybridLoadBlocked && (
                      <p className="mt-1.5 text-[11px] leading-relaxed text-amber-300">
                        {hybridLoadBlocked}
                        {h3LoadOptions.keyedPath === selectedModelPath
                          ? " The overlay selector is on the Components tab, under Load-time components."
                          : ""}
                      </p>
                    )}
                  </div>
                );
              })()}
              {loadError && (
                <div
                  role="alert"
                  aria-live="assertive"
                  className="max-h-28 overflow-auto rounded border border-red-500/40 bg-red-950/40 px-2.5 py-2 text-[11px] leading-relaxed text-red-200 sm:col-span-2"
                >
                  <span className="font-semibold">Model load failed: </span>
                  <span className="break-words">{loadError}</span>
                </div>
              )}
            </>
          )}
        </div>
    </div>
  );

  if (embedded) return content;

  return (
    <Card
      title="Model Selection"
      collapsible={true}
      defaultCollapsed={false}
      storageKey="model_selection_collapsed"
      collapsedPreview={
        currentModel && (
          <div className="py-1 text-sm">
            <div className="flex items-center justify-between">
              <span className="text-gray-400">Currently Loaded:</span>
              <span className="text-white font-medium truncate ml-2">{currentModel.source}</span>
            </div>
            {loadedHybridSummary && (
              <p className="mt-1 text-right text-[11px] text-amber-300">
                merged: {loadedHybridSummary} — text-to-video only
              </p>
            )}
          </div>
        )
      }
    >
      {content}
    </Card>
  );
}
