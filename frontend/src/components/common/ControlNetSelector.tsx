"use client";

import type { ControlNetConfig } from "@/utils/api";

import { useState, useEffect, useRef } from "react";
import { createPortal } from "react-dom";
import Card from "./Card";
import Select from "./Select";
import Slider from "./Slider";
import NumberInput from "./NumberInput";
import Button from "./Button";
import ImageEditor from "./ImageEditor";
import LayerWeightGraph from "./LayerWeightGraph";
import {
  getControlNets,
  getControlNetInfo,
  ControlNetInfo,
  ControlNetPreprocessorParams,
  detectControlNetPreprocessor,
  preprocessControlNetImage,
  getAvailablePreprocessors,
  PreprocessorInfo
} from "@/utils/api";
import RangeSlider from "./RangeSlider";
import { saveTempImage, loadTempImage, deleteTempImageRef } from "@/utils/tempImageStorage";
import { useStartup } from "@/contexts/StartupContext";
import { createControlNetItem } from "@/utils/controlNetDefaults";
import { imagePartitionMode, unavailablePartitionConditions } from "@/utils/partitionOverlay";

export type { ControlNetConfig } from "@/utils/api";

interface ControlNetSelectorProps {
  value: ControlNetConfig[];
  onChange: (controlnets: ControlNetConfig[]) => void;
  disabled?: boolean;
  partitionParams?: unknown;
  inputImagePreview?: string | null;  // For img2img/inpaint: input image to copy
  hideImageInput?: boolean;  // Hide image input UI (for loop generation)
  imageInputOverride?: React.ReactNode;  // Custom content to show above image input
}

interface ControlNetSelectorPropsWithStorage extends ControlNetSelectorProps {
  storageKey?: string;
}

interface ControlNetLayerWeightsProps {
  controlnetPath: string;
  weights: { [layerName: string]: number };
  onChange: (weights: { [layerName: string]: number }) => void;
  disabled?: boolean;
  loadControlNetInfo: (path: string, forceReload?: boolean) => Promise<ControlNetInfo | null>;
  modelLoaded?: boolean;
}

function ControlNetLayerWeights({ controlnetPath, weights, onChange, disabled, loadControlNetInfo, modelLoaded }: ControlNetLayerWeightsProps) {
  const [layers, setLayers] = useState<string[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [isLllite, setIsLllite] = useState(false);
  const [nativeChannels, setNativeChannels] = useState<number | null>(null);
  const [hasTextEncoder, setHasTextEncoder] = useState(false);
  const [infoError, setInfoError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    setLayers([]);
    setIsLllite(false);
    setNativeChannels(null);
    setHasTextEncoder(false);
    setInfoError(null);
    if (!controlnetPath) {
      setIsLoading(false);
      return;
    }
    setIsLoading(true);
    loadControlNetInfo(controlnetPath, true).then((info) => {
      if (!active) return;
      if (!info || !info.exists) {
        setInfoError(info?.error || "Model information unavailable");
        return;
      }
      const native = info.architecture === "iris_3b";
      const weighted = info.supports_layer_weights ?? !info.is_lllite;
      setIsLllite(info.is_lllite && !weighted);
      setNativeChannels(native ? info.input_channels ?? null : null);
      setHasTextEncoder(native && info.has_text_encoder === true);
      setLayers(weighted ? info.layers : []);
    }).catch((error) => {
      if (active) setInfoError(String(error));
    }).finally(() => {
      if (active) setIsLoading(false);
    });
    return () => { active = false; };
  }, [controlnetPath, modelLoaded]);

  if (infoError) return <div className="p-4 text-sm text-red-400">{infoError}</div>;

  if (isLoading) {
    return (
      <div className="p-4 bg-gray-800 rounded text-gray-400 text-center text-sm">
        Loading model information...
      </div>
    );
  }

  if (isLllite && !layers.some((layer) => layer.startsWith("MMB"))) {
    return (
      <div className="p-4 bg-gray-800 rounded border border-blue-500">
        <div className="text-sm text-blue-400 font-medium mb-1">
          ✓ ControlNet-LLLite Detected
        </div>
        <div className="text-xs text-gray-400">
          This is a lightweight ControlNet model. Layer weights are not applicable.
        </div>
      </div>
    );
  }

  if (nativeChannels !== null) {
    return (
      <div className="space-y-2">
        <p className="text-xs text-gray-400">
          {nativeChannels === 4 ? "Iris condition: RGBA image; alpha marks the known region." : "Iris condition: RGB image."}
        </p>
        {hasTextEncoder && <p className="text-xs text-amber-300">
          Includes a trained text encoder, applied for this request at full weight. Controls with different text encoders cannot be combined. Use the tokenizer and text-conditioning settings from its training run.
        </p>}
        <button type="button" className="text-xs text-blue-400" disabled={disabled}
          onClick={() => onChange({})}>Use default weights</button>
        <div className="max-h-64 overflow-y-auto space-y-1">
          {layers.map((layer) => (
            <label key={layer} className="flex items-center gap-2 text-xs">
              <span className="flex-1 min-w-0 truncate" title={layer}>{layer}</span>
              <input type="number" step="any" value={weights[layer] ?? ""} placeholder="Default"
                aria-label={`${layer} weight`} disabled={disabled}
                className="w-24 rounded bg-gray-800 px-2 py-1"
                onChange={(event) => {
                  const next = { ...weights };
                  if (event.currentTarget.value === "") delete next[layer];
                  else {
                    const weight = event.currentTarget.valueAsNumber;
                    if (!Number.isFinite(weight)) return;
                    next[layer] = weight;
                  }
                  onChange(next);
                }} />
            </label>
          ))}
        </div>
      </div>
    );
  }

  if (layers.length === 0) {
    return (
      <div className="p-4 bg-gray-800 rounded text-gray-400 text-center text-sm">
        No layer information available
      </div>
    );
  }

  return (
    <>
      <LayerWeightGraph layers={layers} weights={weights} onChange={onChange} disabled={disabled} />
      {layers.includes("GLOBAL") && <p className="mt-2 text-xs text-gray-400">GLOBAL adjusts the MOSS summary difference; Control strength, step range and spatial mask also apply.</p>}
    </>
  );
}

export default function ControlNetSelector({ value, onChange, disabled, partitionParams, storageKey, inputImagePreview, hideImageInput, imageInputOverride }: ControlNetSelectorPropsWithStorage) {
  const { isBackendReady, modelLoaded, modelInfo, generationDefaults } = useStartup();
  const qwenImage21NativeConditioning = modelInfo?.type === "qwen_image_21";
  const irisNativeConditioning = modelInfo?.type === "iris_3b";
  const mossNativeConditioning = modelInfo?.type === "moss_image";
  const mingNativeConditioning = modelInfo?.type === "ming_image_01";
  const animaNativeConditioning = modelInfo?.type === "anima";
  const partition = imagePartitionMode(partitionParams, modelInfo?.type, generationDefaults?.txt2img) !== "off";
  const partitionCapabilities = modelInfo?.partition_conditioning;
  const unavailable = partition && partitionCapabilities ? unavailablePartitionConditions(value, partitionCapabilities) : [];
  const featureUnavailable = (feature: "controlnet" | "reference_guide" | "style_transfer") =>
    partition && partitionCapabilities !== undefined && !partitionCapabilities[feature];
  const conditionalStyleOnly = mingNativeConditioning || irisNativeConditioning;
  const [availableControlNets, setAvailableControlNets] = useState<Array<{ path: string; name: string }>>([]);
  const [editingImageIndex, setEditingImageIndex] = useState<number | null>(null);
  const [draggingIndex, setDraggingIndex] = useState<number | null>(null);
  const [controlnetInfoCache, setControlnetInfoCache] = useState<Map<string, ControlNetInfo>>(new Map());
  const [modelTypes, setModelTypes] = useState<Map<number, string>>(new Map());
  const mountedRef = useRef(true);
  const lastConfigSnapshotRef = useRef(JSON.stringify(value));
  const latestValueRef = useRef(value);
  latestValueRef.current = value;

  // Use panel-specific storage key for images, fallback to generic key
  const IMAGE_STORAGE_KEY = storageKey ? `${storageKey}_images` : "controlnet_images";

  const [imagesLoaded, setImagesLoaded] = useState(false);

  // Local state to hold image previews (base64) for display purposes
  // Images are stored separately from parent state to avoid localStorage overflow
  const [imagePreviews, setImagePreviews] = useState<Map<number, string>>(new Map());

  // Preprocessor-related state
  const [availablePreprocessors, setAvailablePreprocessors] = useState<PreprocessorInfo[]>([]);
  const [preprocessedPreviews, setPreprocessedPreviews] = useState<Map<number, string>>(new Map());
  const [showPreprocessed, setShowPreprocessed] = useState<Map<number, boolean>>(new Map());
  const [isPreprocessing, setIsPreprocessing] = useState<Map<number, boolean>>(new Map());
  const [preprocessorErrors, setPreprocessorErrors] = useState<Map<number, string>>(new Map());
  const previewRevisionRef = useRef(new Map<number, number>());
  const sourcePreviewRef = useRef(inputImagePreview);
  sourcePreviewRef.current = inputImagePreview;
  const imagePreviewsRef = useRef(imagePreviews);
  imagePreviewsRef.current = imagePreviews;
  const processorOptions = (cn: ControlNetConfig) => ({
    ...(cn.preprocessor_params != null
      ? generationDefaults?.controlnet_preprocessor
      : generationDefaults?.controlnet_preprocessor_ui),
    ...cn.preprocessor_params,
  });
  const invalidatePreview = (index: number) => {
    previewRevisionRef.current.set(index, (previewRevisionRef.current.get(index) ?? 0) + 1);
    setPreprocessedPreviews(prev => { const next = new Map(prev); next.delete(index); return next; });
    setIsPreprocessing(prev => new Map(prev).set(index, false));
    setPreprocessorErrors(prev => { const next = new Map(prev); next.delete(index); return next; });
  };

  // Helper function to call onChange without image_base64 to prevent localStorage overflow
  const notifyChange = (configs: ControlNetConfig[]) => {
    // Remove image_base64 from configs before passing to parent
    const cleanConfigs = configs.map(({ image_base64, ...rest }) => rest as ControlNetConfig);
    lastConfigSnapshotRef.current = JSON.stringify(cleanConfigs);
    latestValueRef.current = cleanConfigs;
    onChange(cleanConfigs);
  };

  useEffect(() => {
    for (const key of previewRevisionRef.current.keys()) invalidatePreview(key);
  }, [inputImagePreview, irisNativeConditioning]);

  useEffect(() => {
    const snapshot = JSON.stringify(value);
    if (snapshot !== lastConfigSnapshotRef.current) {
      for (const key of previewRevisionRef.current.keys()) invalidatePreview(key);
      lastConfigSnapshotRef.current = snapshot;
    }
  }, [value]);

  useEffect(() => {
    mountedRef.current = true;
    if (!imagesLoaded) {
      void loadPersistedImages().finally(() => {
        if (mountedRef.current) setImagesLoaded(true);
      });
    }
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    if (!isBackendReady) return;
    // Candidate and preprocessor scans are non-critical. Start them after the
    // shared current-model check and panel restoration have had the first turn.
    const timer = window.setTimeout(() => {
      void loadControlNets();
      void loadPreprocessors();
    }, 1000);
    return () => {
      window.clearTimeout(timer);
    };
  }, [isBackendReady]);

  const loadPreprocessors = async () => {
    try {
      const result = await getAvailablePreprocessors();
      if (!mountedRef.current) return;
      setAvailablePreprocessors(result.preprocessors);
      console.log("[ControlNetSelector] Loaded preprocessors:", result.preprocessors);
    } catch (error) {
      console.error("Failed to load preprocessors:", error);
    }
  };

  useEffect(() => {
    value.forEach((v, idx) => {
      console.log(`[ControlNetSelector] value[${idx}] from parent:`, v.model_path);
    });
    value.forEach((cn, index) => {
      if (cn.model_path && !modelTypes.has(index)) {
        detectModelType(cn.model_path, index);
      }
    });
  }, [value]);

  // Auto-preprocess when both image and preprocessor config are available
  useEffect(() => {
    if (!imagesLoaded) return;

    value.forEach((cn, index) => {
      if (
        imagePreviews.has(index) &&
        cn.enable_preprocessor &&
        cn.preprocessor &&
        cn.preprocessor !== "none" &&
        !preprocessedPreviews.has(index) &&
        !isPreprocessing.get(index)
      ) {
        console.log(`[ControlNetSelector] Auto-preprocessing for index ${index} with preprocessor: ${cn.preprocessor}`);
        preprocessImage(index);
      }
    });
  }, [value, imagesLoaded, imagePreviews.size]);

  const loadControlNets = async () => {
    try {
      const data = await getControlNets();
      if (mountedRef.current) setAvailableControlNets(data.controlnets);
    } catch (error) {
      console.error("Failed to load ControlNets:", error);
    }
  };

  const loadPersistedImages = async () => {
    try {
      const stored = localStorage.getItem(IMAGE_STORAGE_KEY);
      if (!stored) return;

      const imageRefs: { [index: number]: string } = JSON.parse(stored);
      const newPreviews = new Map<number, string>();

      await Promise.all(
        Object.entries(imageRefs).map(async ([index, ref]) => {
          try {
            const imageData = await loadTempImage(ref);
            if (imageData) {
              newPreviews.set(parseInt(index), imageData);
            }
          } catch (error) {
            console.error(`Failed to load ControlNet image at index ${index}:`, error);
          }
        })
      );

      if (newPreviews.size > 0) {
        if (!mountedRef.current) return;
        setImagePreviews(newPreviews);
        console.log(`[ControlNetSelector] Restored ${newPreviews.size} images from storage`);
      }
    } catch (error) {
      console.error("Failed to load persisted ControlNet images:", error);
    }
  };

  const saveImageReference = async (index: number, imageBase64: string) => {
    try {
      // Add data URL prefix if not present
      const fullImageData = imageBase64.startsWith("data:")
        ? imageBase64
        : `data:image/png;base64,${imageBase64}`;

      const imageRef = await saveTempImage(fullImageData);

      const stored = localStorage.getItem(IMAGE_STORAGE_KEY);
      const imageRefs: { [index: number]: string } = stored ? JSON.parse(stored) : {};

      if (imageRefs[index]) {
        await deleteTempImageRef(imageRefs[index]);
      }

      imageRefs[index] = imageRef;
      localStorage.setItem(IMAGE_STORAGE_KEY, JSON.stringify(imageRefs));
    } catch (error) {
      console.error("Failed to save ControlNet image reference:", error);
    }
  };

  const deleteImageReference = async (index: number) => {
    try {
      const stored = localStorage.getItem(IMAGE_STORAGE_KEY);
      if (!stored) return;

      const imageRefs: { [index: number]: string } = JSON.parse(stored);

      if (imageRefs[index]) {
        await deleteTempImageRef(imageRefs[index]);
        delete imageRefs[index];

        // Re-index remaining images
        const reindexed: { [index: number]: string } = {};
        Object.entries(imageRefs).forEach(([idx, ref]) => {
          const numIdx = parseInt(idx);
          if (numIdx > index) {
            reindexed[numIdx - 1] = ref;
          } else {
            reindexed[numIdx] = ref;
          }
        });

        localStorage.setItem(IMAGE_STORAGE_KEY, JSON.stringify(reindexed));
      }
    } catch (error) {
      console.error("Failed to delete ControlNet image reference:", error);
    }
  };

  const loadControlNetInfo = async (controlnetPath: string, forceReload?: boolean): Promise<ControlNetInfo | null> => {
    // Check cache first
    if (!forceReload && controlnetInfoCache.has(controlnetPath)) {
      return controlnetInfoCache.get(controlnetPath)!;
    }

    try {
      const info = await getControlNetInfo(controlnetPath);
      if (info.exists && mountedRef.current) setControlnetInfoCache((prev) => new Map(prev).set(controlnetPath, info));
      return info;
    } catch (error) {
      console.error("Failed to load ControlNet info:", error);
      return null;
    }
  };

  const detectModelType = async (controlnetPath: string, index: number) => {
    try {
      const info = await loadControlNetInfo(controlnetPath, true);
      if (info?.exists && mountedRef.current && latestValueRef.current[index]?.model_path === controlnetPath) {
        const modelType = info.layers?.some(layer => layer.startsWith("MMB")) ? "MOSS native" : info.architecture === "iris_3b" ? (info.is_lllite ? "Iris LLLite" : "Iris Standard") : info.is_lllite ? "LLLite" : "Standard";
        setModelTypes((prev) => new Map(prev).set(index, modelType));
      }
    } catch (error) {
      console.error("Failed to detect model type:", error);
    }
  };

  const addControlNet = () => {
    const defaults = generationDefaults?.controlnet_item;
    if (availableControlNets.length === 0 || !defaults) return;

    const newControlNet = createControlNetItem(generationDefaults?.controlnet_item, availableControlNets[0]?.path || "", generationDefaults?.controlnet_preprocessor_ui);
    if (!newControlNet) return;

    notifyChange([...value, newControlNet]);
  };

  const addReferenceGuide = () => {
    const defaults = generationDefaults?.reference_guide;
    if (!defaults) return;
    const newRefGuide: ControlNetConfig = { ...defaults };
    notifyChange([...value, newRefGuide]);
  };

  const addStyleTransfer = () => {
    const defaults = generationDefaults?.style_transfer;
    if (!defaults) return;
    const existingStyleEntry = value.find((cn) => cn.is_style_transfer);
    const combineMode = existingStyleEntry?.style_combine_mode ?? defaults.style_combine_mode;
    const newStyleTransfer: ControlNetConfig = { ...defaults, style_combine_mode: combineMode };

    // Keep style_combine_mode consistent across all style-transfer entries.
    // The backend only reads it from the first style entry, but writing it
    // to all entries keeps the data consistent and future-proof.
    const updatedValue = value.map((cn) =>
      cn.is_style_transfer ? { ...cn, style_combine_mode: combineMode } : cn
    );
    notifyChange([...updatedValue, newStyleTransfer]);
  };

  const setStyleCombineMode = (combineMode: string) => {
    const updatedValue = value.map((cn) =>
      cn.is_style_transfer ? { ...cn, style_combine_mode: combineMode } : cn
    );
    notifyChange(updatedValue);
  };

  const removeControlNet = async (index: number) => {
    for (const key of previewRevisionRef.current.keys()) invalidatePreview(key);
    setPreprocessedPreviews(new Map());
    setPreprocessorErrors(new Map());
    // Delete the image reference before removing the ControlNet
    await deleteImageReference(index);

    setImagePreviews(prev => {
      const newMap = new Map(prev);
      newMap.delete(index);
      // Re-index remaining images
      const reindexed = new Map<number, string>();
      Array.from(newMap.entries()).forEach(([idx, img]) => {
        if (idx > index) {
          reindexed.set(idx - 1, img);
        } else {
          reindexed.set(idx, img);
        }
      });
      return reindexed;
    });

    const newValue = [...value];
    newValue.splice(index, 1);
    notifyChange(newValue);
  };

  const updateControlNet = async (index: number, updates: Partial<ControlNetConfig>) => {
    console.log('[ControlNetSelector] updateControlNet called:', { index, updates });
    invalidatePreview(index);
    const newValue = [...latestValueRef.current];
    newValue[index] = { ...newValue[index], ...updates };
    if (updates.model_path && updates.model_path !== value[index].model_path && updates.layer_weights === undefined) {
      newValue[index].layer_weights = {};
    }
    console.log('[ControlNetSelector] New value:', newValue[index]);
    notifyChange(newValue);

    // Re-detect model type and preprocessor if model_path changed
    if (updates.model_path) {
      console.log('[ControlNetSelector] Clearing cache and detecting model type for:', updates.model_path);
      // Clear cache for this model path to force fresh fetch
      setControlnetInfoCache((prev) => {
        const newCache = new Map(prev);
        newCache.delete(updates.model_path!);
        return newCache;
      });

      detectModelType(updates.model_path, index);
      // Pass the updated value array to avoid stale closure
      await detectPreprocessor(updates.model_path, index, newValue);
    }
  };

  const detectPreprocessor = async (modelPath: string, index: number, currentValue: ControlNetConfig[]) => {
    try {
      const result = await detectControlNetPreprocessor(modelPath);
      console.log(`[ControlNetSelector] Detected preprocessor for ${modelPath}:`, result);

      if (!mountedRef.current || latestValueRef.current[index]?.model_path !== modelPath) return;
      invalidatePreview(index);
      const newValue = [...latestValueRef.current];
      newValue[index] = {
        ...newValue[index],
        preprocessor: result.preprocessor,
        enable_preprocessor: result.requires_preprocessing
      };
      notifyChange(newValue);

      // If image exists and preprocessing is enabled, preprocess it
      if (result.requires_preprocessing && imagePreviews.has(index)) {
        await preprocessImage(index);
      }
    } catch (error) {
      console.error("Failed to detect preprocessor:", error);
    }
  };

  const preprocessImage = async (index: number, forcePreprocessor?: string) => {
    let cn = latestValueRef.current[index];
    if (!cn) return;
    const imageData = cn.use_input_image ? sourcePreviewRef.current : imagePreviewsRef.current.get(index);
    const preprocessor = forcePreprocessor || cn.preprocessor;
    invalidatePreview(index);
    if (!imageData || !cn.enable_preprocessor || !preprocessor || preprocessor === "none") return;
    const options = processorOptions(cn);
    if (!cn.preprocessor_params) {
      cn = { ...cn, preprocessor_params: options };
      const updated = [...latestValueRef.current]; updated[index] = cn; notifyChange(updated);
    }
    const revision = previewRevisionRef.current.get(index);
    const fingerprint = JSON.stringify(cn);
    const isCurrent = () => mountedRef.current && previewRevisionRef.current.get(index) === revision
      && JSON.stringify(latestValueRef.current[index]) === fingerprint
      && (cn.use_input_image ? sourcePreviewRef.current : imagePreviewsRef.current.get(index)) === imageData;
    setIsPreprocessing(prev => new Map(prev).set(index, true));
    try {
      const response = await fetch(imageData);
      if (!response.ok) throw new Error("Control image could not be loaded");
      const blob = await response.blob();
      if (!isCurrent()) return;
      const result = await preprocessControlNetImage(blob, preprocessor, options, irisNativeConditioning);
      if (isCurrent()) setPreprocessedPreviews(prev => new Map(prev).set(index, result.preprocessed_image));
    } catch (error) {
      if (isCurrent()) setPreprocessorErrors(prev => new Map(prev).set(index, error instanceof Error ? error.message : String(error)));
    } finally {
      if (isCurrent()) setIsPreprocessing(prev => new Map(prev).set(index, false));
    }
  };

  const handleImageUpload = (index: number, file: File) => {
    invalidatePreview(index);
    const reader = new FileReader();
    reader.onload = async (e) => {
      const fullDataUrl = e.target?.result as string;
      const base64Data = fullDataUrl.split(",")[1];

      imagePreviewsRef.current = new Map(imagePreviewsRef.current).set(index, fullDataUrl);
      setImagePreviews(imagePreviewsRef.current);

      await saveImageReference(index, base64Data);

      // Notify parent without image_base64 to prevent localStorage overflow
      // Parent doesn't need the image data, it's managed separately
      const updatedValue = [...value];
      updatedValue[index] = { ...updatedValue[index] };
      notifyChange(updatedValue);

      // Preprocess the image if preprocessing is enabled
      const cn = value[index];
      if (cn.enable_preprocessor && cn.preprocessor && cn.preprocessor !== "none") {
        await preprocessImage(index);
      }
    };
    reader.readAsDataURL(file);
  };

  const handleDragOver = (e: React.DragEvent, index: number) => {
    e.preventDefault();
    e.stopPropagation();
    setDraggingIndex(index);
  };

  const handleDragLeave = (e: React.DragEvent, index: number) => {
    e.preventDefault();
    e.stopPropagation();
    setDraggingIndex(null);
  };

  const handleDrop = (e: React.DragEvent, index: number) => {
    e.preventDefault();
    e.stopPropagation();
    setDraggingIndex(null);

    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith("image/")) {
      handleImageUpload(index, file);
    }
  };

  const handleEditImage = (index: number) => {
    if (imagePreviews.has(index)) {
      setEditingImageIndex(index);
    }
  };

  const handleSaveEditedImage = async (editedImageUrl: string) => {
    if (editingImageIndex !== null) {
      const base64Data = editedImageUrl.split(",")[1];

      setImagePreviews(prev => new Map(prev).set(editingImageIndex, editedImageUrl));

      await saveImageReference(editingImageIndex, base64Data);

      // Notify parent without image_base64
      const updatedValue = [...value];
      updatedValue[editingImageIndex] = { ...updatedValue[editingImageIndex] };
      notifyChange(updatedValue);

      // Preprocess the edited image if preprocessing is enabled
      const cn = value[editingImageIndex];
      if (cn.enable_preprocessor && cn.preprocessor && cn.preprocessor !== "none") {
        await preprocessImage(editingImageIndex);
      }

      setEditingImageIndex(null);
    }
  };

  const togglePreprocessedPreview = (index: number) => {
    setShowPreprocessed(prev => {
      const newMap = new Map(prev);
      newMap.set(index, !newMap.get(index));
      return newMap;
    });
  };

  const styleTransferEntries = value.filter((cn) => cn.is_style_transfer);
  const styleCombineMode = styleTransferEntries[0]?.style_combine_mode ?? generationDefaults?.style_transfer?.style_combine_mode ?? "";

  return (
    <>
      <Card
        title={`${mingNativeConditioning ? "Reference Guide / Style Transfer" : "ControlNet"} (${value.length})`}
        collapsible={true}
        defaultCollapsed={false}
        storageKey={storageKey}
        collapsedPreview={
          value.length > 0 ? (
            <div className="text-xs text-gray-400 truncate">
              {value.map((cn) => cn.model_path.split("/").pop()).join(", ")}
            </div>
          ) : undefined
        }
      >
      <div className="space-y-4">
        {availableControlNets.length === 0 && !mingNativeConditioning && !animaNativeConditioning && !qwenImage21NativeConditioning && (
          <div className="text-sm text-gray-400 p-2">
            No ControlNet models found in the controlnet directory.
          </div>
        )}
        {value.map((cn, index) => (
          <div key={index} className="p-3 bg-gray-800 rounded-lg">
            {/* Model Selection */}
            <div className="flex gap-2 mb-3 items-start">
              <div className="flex-1">
                {cn.is_reference_guide ? (
                  <div className="mt-1">
                    <span className="inline-block text-xs px-2 py-0.5 rounded bg-green-700 text-green-100">
                      Reference Guide
                    </span>
                  </div>
                ) : cn.is_style_transfer ? (
                  <div className="mt-1">
                    <span className="inline-block text-xs px-2 py-0.5 rounded bg-purple-700 text-purple-100">
                      Style Transfer
                    </span>
                  </div>
                ) : (
                <>
                <select
                  value={cn.model_path}
                  onChange={(e) => {
                    const newModelPath = e.target.value;
                    updateControlNet(index, { model_path: newModelPath });

                    setShowPreprocessed(prev => {
                      const newMap = new Map(prev);
                      newMap.set(index, false);
                      return newMap;
                    });
                  }}
                  disabled={disabled}
                  className="w-full bg-gray-700 text-white px-3 py-2 rounded text-sm"
                >
                  {availableControlNets.map((availCn) => (
                    <option key={availCn.path} value={availCn.path}>
                      {availCn.name}
                    </option>
                  ))}
                </select>
                {/* Model Type Badge */}
                {modelTypes.has(index) && (
                  <div className="mt-1">
                    <span
                      className={`inline-block text-xs px-2 py-0.5 rounded ${
                        modelTypes.get(index)?.endsWith("LLLite")
                          ? "bg-blue-600 text-blue-100"
                          : "bg-gray-600 text-gray-100"
                      }`}
                    >
                      {modelTypes.get(index) === "Iris LLLite" ? "Iris ControlNet-LLLite" : modelTypes.get(index) === "Iris Standard" ? "Iris Standard DiT Control" : modelTypes.get(index) === "LLLite" ? "⚡ ControlNet-LLLite" : "🎯 Standard ControlNet"}
                    </span>
                  </div>
                )}
                </>
                )}
              </div>
              <Button
                onClick={() => removeControlNet(index)}
                disabled={disabled}
                variant="secondary"
                size="sm"
              >
                Remove
              </Button>
            </div>

            {/* 2-column layout: Image on left, settings on right */}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              {/* Left column: Control Image */}
              <div>
                {irisNativeConditioning && cn.is_reference_guide && (
                  <label className="block text-xs text-gray-300 mb-2">
                    <input type="checkbox" checked={!!cn.use_input_image}
                      disabled={disabled || (!inputImagePreview && !cn.use_input_image)}
                      onChange={e => void updateControlNet(index, { use_input_image: e.target.checked })} />
                    Use generation input image (known pixels are restored after blending)
                  </label>
                )}
                {/* Custom override content (e.g., for loop generation checkbox) */}
                {imageInputOverride}

                {irisNativeConditioning && cn.use_input_image && inputImagePreview && (
                  <img src={inputImagePreview} alt="Generation input reference" className="w-full aspect-square object-contain" />
                )}
                {!hideImageInput && !(irisNativeConditioning && cn.use_input_image) && (
                  <>
                    <label className="block text-sm font-medium text-gray-300 mb-2">
                      Control Image
                    </label>
                <input
                  type="file"
                  accept="image/png,image/jpeg,image/jpg,image/webp"
                  onChange={(e) => {
                    if (e.target.files && e.target.files[0]) {
                      handleImageUpload(index, e.target.files[0]);
                    }
                  }}
                  className="block w-full text-sm text-gray-400
                           file:mr-4 file:py-2 file:px-4
                           file:rounded-lg file:border-0
                           file:text-sm file:font-medium
                           file:bg-blue-600 file:text-white
                           hover:file:bg-blue-700
                           file:cursor-pointer cursor-pointer
                           disabled:opacity-50"
                  disabled={disabled}
                />
                <div
                  onDragOver={(e) => handleDragOver(e, index)}
                  onDragLeave={(e) => handleDragLeave(e, index)}
                  onDrop={(e) => handleDrop(e, index)}
                  onDoubleClick={() => handleEditImage(index)}
                  className={`mt-2 aspect-square bg-gray-800 rounded-lg overflow-hidden border-2 border-dashed transition-colors relative ${
                    draggingIndex === index
                      ? 'border-blue-500 bg-gray-700'
                      : 'border-gray-600'
                  } ${imagePreviews.has(index) ? 'cursor-pointer' : ''}`}
                  title={imagePreviews.has(index) ? "Double-click to edit image" : ""}
                >
                  {imagePreviews.has(index) ? (
                    <>
                      <img
                        src={
                          showPreprocessed.get(index) && preprocessedPreviews.has(index)
                            ? preprocessedPreviews.get(index)
                            : imagePreviews.get(index)
                        }
                        alt="Control"
                        className="w-full h-full object-contain"
                      />
                      {isPreprocessing.get(index) && (
                        <div className="absolute inset-0 bg-black bg-opacity-50 flex items-center justify-center">
                          <div className="text-white text-sm">Processing...</div>
                        </div>
                      )}
                    </>
                  ) : (
                    <div className="w-full h-full flex items-center justify-center">
                      <p className="text-gray-500 text-center px-4 text-sm">
                        {draggingIndex === index
                          ? 'Drop image here'
                          : 'Drag and drop an image here or use the file picker above'}
                      </p>
                    </div>
                  )}
                  {/* Copy Input Image Button (img2img/inpaint only) */}
                  {inputImagePreview && (
                    <button
                      onClick={async (e) => {
                        e.stopPropagation();
                        try {
                          console.log("[ControlNetSelector] Copy input image - original:", inputImagePreview.substring(0, 100));

                          let imageDataUrl = inputImagePreview;

                          // If it's an old-style URL reference, convert to data URL first
                          if (!inputImagePreview.startsWith('data:')) {
                            console.log("[ControlNetSelector] Converting old-style URL to data URL:", inputImagePreview);
                            try {
                              const response = await fetch(inputImagePreview);
                              const blob = await response.blob();
                              imageDataUrl = await new Promise<string>((resolve, reject) => {
                                const reader = new FileReader();
                                reader.onloadend = () => resolve(reader.result as string);
                                reader.onerror = reject;
                                reader.readAsDataURL(blob);
                              });
                              console.log("[ControlNetSelector] Converted to data URL successfully");
                            } catch (fetchError) {
                              console.error("[ControlNetSelector] Failed to fetch and convert image:", fetchError);
                              alert("Failed to load input image. Please try again.");
                              return;
                            }
                          }

                          const imageRef = await saveTempImage(imageDataUrl);
                          console.log("[ControlNetSelector] Saved to tempStorage:", imageRef);

                          setImagePreviews(prev => {
                            const newMap = new Map(prev);
                            newMap.set(index, imageDataUrl);
                            return newMap;
                          });

                          const stored = localStorage.getItem(IMAGE_STORAGE_KEY);
                          const imageRefs: { [index: number]: string } = stored ? JSON.parse(stored) : {};
                          if (imageRefs[index]) {
                            await deleteTempImageRef(imageRefs[index]);
                          }
                          imageRefs[index] = imageRef;
                          localStorage.setItem(IMAGE_STORAGE_KEY, JSON.stringify(imageRefs));
                          console.log("[ControlNetSelector] Saved reference to localStorage");

                          // Update parent (without image_base64, as it's stored separately)
                          updateControlNet(index, {});

                          // Trigger preprocessing if enabled
                          if (cn.enable_preprocessor && cn.preprocessor && cn.preprocessor !== "none") {
                            await preprocessImage(index, imageDataUrl);
                          }
                        } catch (error) {
                          console.error("[ControlNetSelector] Failed to copy input image:", error);
                        }
                      }}
                      disabled={disabled}
                      className="absolute top-2 right-2 w-8 h-8 bg-blue-600 hover:bg-blue-700 text-white rounded-lg flex items-center justify-center text-lg transition-colors disabled:opacity-50 disabled:cursor-not-allowed shadow-lg"
                      title="Copy input image to reference"
                    >
                      ↙
                    </button>
                  )}
                </div>
                {imagePreviews.has(index) && (
                  <div className="mt-1 space-y-1">
                    <p className="text-xs text-gray-500 text-center">
                      💡 Double-click to edit
                    </p>
                    {/* Preview toggle button */}
                    {preprocessedPreviews.has(index) && cn.enable_preprocessor && (
                      <button
                        onClick={() => togglePreprocessedPreview(index)}
                        className="w-full text-xs py-1 px-2 bg-gray-700 hover:bg-gray-600 rounded text-gray-300 transition-colors"
                        disabled={disabled}
                      >
                        {showPreprocessed.get(index) ? '👁️ Show Original' : '🔍 Show Preprocessed'}
                      </button>
                    )}
                  </div>
                )}
                  </>
                )}
              </div>

              {/* Right column: Settings */}
              <div className="space-y-3">

                <Slider
                  label={cn.is_style_transfer ? "Style Strength" : "Strength"}
                  min={cn.is_reference_guide && !mingNativeConditioning && !mossNativeConditioning && !animaNativeConditioning && !qwenImage21NativeConditioning && !irisNativeConditioning ? -2 : 0}
                  max={2}
                  step={0.05}
                  value={cn.strength}
                  onChange={(e) => updateControlNet(index, { strength: parseFloat(e.target.value) })}
                  disabled={disabled}
                />

                <RangeSlider
                  label="Step Range"
                  min={0}
                  max={1000}
                  step={1}
                  value={[cn.start_step, cn.end_step]}
                  onChange={(values) => updateControlNet(index, {
                    start_step: values[0],
                    end_step: values[1]
                  })}
                  disabled={disabled}
                />

                {/* U-Net Block Weights - hidden for Reference Guide / Style Transfer */}
                {!cn.is_reference_guide && !cn.is_style_transfer && (
                <div>
                  <label className="block text-sm font-medium text-gray-300 mb-2">
                    {modelTypes.get(index) === "Iris LLLite" ? "Control Projection Weights" : modelTypes.get(index) === "Iris Standard" ? "DiT Block Weights" : "U-Net Block Weights"}
                  </label>
                  <ControlNetLayerWeights
                    controlnetPath={cn.model_path}
                    weights={cn.layer_weights || {}}
                    onChange={(layer_weights) => updateControlNet(index, { layer_weights })}
                    disabled={disabled}
                    loadControlNetInfo={loadControlNetInfo}
                    modelLoaded={modelLoaded}
                  />
                </div>
                )}

                {/* Style Transfer specific controls */}
                {cn.is_style_transfer && (
                  <>
                    <Slider
                      label="AdaIN Strength"
                      min={0}
                      max={1}
                      step={0.05}
                      value={cn.style_adain_strength ?? generationDefaults?.style_transfer?.style_adain_strength ?? 0}
                      onChange={(e) => updateControlNet(index, { style_adain_strength: parseFloat(e.target.value) })}
                      disabled={disabled}
                    />
                    <div>
                      <label className="block text-sm font-medium text-gray-300 mb-1">
                        Style Blocks
                      </label>
                      <input
                        type="text"
                        value={cn.style_blocks ?? ""}
                        onChange={(e) => updateControlNet(index, { style_blocks: e.target.value })}
                        disabled={disabled}
                        placeholder={irisNativeConditioning && modelInfo?.generation_style_block_max != null ? `Automatic mid-late blocks (valid 0-${modelInfo.generation_style_block_max})` : "Automatic mid-late blocks (or e.g. 7-27)"}
                        className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded-lg text-gray-100 text-sm focus:border-blue-500 focus:ring-1 focus:ring-blue-500"
                      />
                    </div>
                    {mossNativeConditioning && generationDefaults?.style_transfer && (
                      <div className="grid grid-cols-2 gap-2">
                        <label className="text-xs text-gray-400">Reference Spatial Offset
                          <NumberInput label="Reference Spatial Offset" parse="int" step={1}
                            min={-2147483648} max={2147483647}
                            value={cn.style_rope_offset ?? generationDefaults.style_transfer.style_rope_offset}
                            defaultValue={generationDefaults.style_transfer.style_rope_offset}
                            onCommit={(value) => updateControlNet(index, { style_rope_offset: value })}
                            disabled={disabled} />
                        </label>
                        <label className="text-xs text-gray-400">Late Release Start
                          <NumberInput label="Late Release Start" parse="float" step="any" min={0} max={1}
                            value={cn.style_late_release ?? generationDefaults.style_transfer.style_late_release}
                            defaultValue={generationDefaults.style_transfer.style_late_release}
                            onCommit={(value) => updateControlNet(index, { style_late_release: value })}
                            disabled={disabled} />
                        </label>
                        <p className="col-span-2 text-xs text-gray-400">Offset shifts both spatial axes of the reference. Release 0 stays active; a positive start fades toward removal at the final step.</p>
                      </div>
                    )}
                    <div>
                      {irisNativeConditioning && cn.style_rope_offset != null && cn.style_rope_offset !== 0 && (
                        <button type="button" disabled={disabled} className="text-sm text-amber-300"
                          onClick={() => updateControlNet(index, { style_rope_offset: 0 })}>
                          Clear unsupported reference RoPE offset from this entry
                        </button>
                      )}
                      {conditionalStyleOnly && (cn.style_guidance_scale ?? 0) !== 0 && (
                        <button type="button" disabled={disabled} className="text-sm text-amber-300"
                          onClick={() => updateControlNet(index, { style_guidance_scale: 0 })}>
                          Clear unsupported Style Guidance from this entry
                        </button>
                      )}
                      {mossNativeConditioning ? (
                        <label className="text-xs text-gray-400">Style Guidance
                          <NumberInput label="Style Guidance" parse="float" step="any" min={0}
                            value={cn.style_guidance_scale ?? generationDefaults?.style_transfer?.style_guidance_scale}
                            defaultValue={generationDefaults?.style_transfer?.style_guidance_scale}
                            onCommit={(value) => updateControlNet(index, { style_guidance_scale: value })}
                            disabled={disabled || !generationDefaults?.style_transfer} />
                        </label>
                      ) : (
                      <Slider
                        label="Style Guidance"
                        min={0}
                        max={15}
                        step={0.5}
                        value={cn.style_guidance_scale ?? generationDefaults?.style_transfer?.style_guidance_scale}
                        onChange={(e) => updateControlNet(index, { style_guidance_scale: parseFloat(e.target.value) })}
                        disabled={disabled || conditionalStyleOnly || !generationDefaults?.style_transfer}
                      />
                      )}
                      <p className="text-xs text-gray-400 mt-1">
                        {conditionalStyleOnly ? `${irisNativeConditioning ? "Iris" : "Ming"} uses conditional-branch style injection; independent Style Guidance is unavailable.` : "Adds an extra guidance pass that strengthens style independently of the CFG scale (0 = off, classic behavior)."}
                        {!conditionalStyleOnly && " Useful when CFG is low or the style looks weak. Higher values increase style strength; very high values may erode content."}
                      </p>
                    </div>
                  </>
                )}
              </div>
            </div>

            {/* Preprocessor Settings - hidden for Reference Guide / Style Transfer */}
            {(cn.is_reference_guide || cn.is_style_transfer) ? null :
            <div className="mt-3 p-3 bg-gray-700 rounded-lg">
              <label className="block text-sm font-medium text-gray-300 mb-2">
                Preprocessor
              </label>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                {/* Left column: Enable checkbox and dropdown */}
                <div className="space-y-2">
                  {/* Enable/Disable Preprocessor Checkbox */}
                  <label className="flex items-center gap-2 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={cn.enable_preprocessor}
                      onChange={async (e) => {
                        await updateControlNet(index, { enable_preprocessor: e.target.checked });
                        // Re-preprocess if enabled
                        if (e.target.checked && imagePreviews.has(index) && cn.preprocessor && cn.preprocessor !== "none") {
                          await preprocessImage(index);
                        }
                      }}
                      disabled={disabled}
                      className="rounded"
                    />
                    <span className="text-sm text-gray-300">Enable Preprocessing</span>
                  </label>

                  {/* Preprocessor Dropdown */}
                  {cn.enable_preprocessor && (
                    <div>
                      <select
                        value={cn.preprocessor || "none"}
                        onChange={async (e) => {
                          const newPreprocessor = e.target.value;

                          // Clear existing preprocessed preview immediately
                          setPreprocessedPreviews(prev => {
                            const newMap = new Map(prev);
                            newMap.delete(index);
                            return newMap;
                          });

                          setShowPreprocessed(prev => {
                            const newMap = new Map(prev);
                            newMap.set(index, false);
                            return newMap;
                          });

                          await updateControlNet(index, { preprocessor: newPreprocessor });

                          // Re-preprocess with new preprocessor if not "none"
                          if (imagePreviews.has(index) && newPreprocessor !== "none") {
                            // Use forcePreprocessor parameter to ensure we use the new one
                            await preprocessImage(index, newPreprocessor);
                          }
                        }}
                        disabled={disabled}
                        className="w-full bg-gray-600 text-white px-3 py-2 rounded text-sm"
                      >
                        {availablePreprocessors.map((prep) => (
                          <option key={prep.id} value={prep.id}>
                            {prep.name}
                          </option>
                        ))}
                      </select>
                    </div>
                  )}
                </div>

                {irisNativeConditioning && (
                  <label className="text-xs text-gray-300">
                    <input type="checkbox" checked={!!cn.use_input_image}
                      disabled={disabled || (!inputImagePreview && !cn.use_input_image)}
                      onChange={e => void updateControlNet(index, { use_input_image: e.target.checked })} />
                    Use generation input image (inpaint uses its known-region mask)
                  </label>
                )}
                {preprocessorErrors.has(index) && <p role="alert" className="text-xs text-red-400">{preprocessorErrors.get(index)}</p>}
                {/* Right column: Parameter sliders */}
                {cn.enable_preprocessor && cn.preprocessor && (
                  <div className="space-y-2">
                    {/* Tile preprocessor sliders */}
                    {cn.preprocessor.startsWith("tile") && (
                      <>
                        {/* Down Sampling Rate slider for tile preprocessors */}
                        <div>
                          <label className="block text-xs text-gray-400 mb-1">
                            Down Sampling Rate: {processorOptions(cn).down_sampling_rate?.toFixed(1)}
                          </label>
                          <input
                            type="range"
                            min="1.0"
                            max="8.0"
                            step="0.1"
                            value={processorOptions(cn).down_sampling_rate}
                            onChange={(e) => {
                              const newRate = parseFloat(e.target.value);
                              void updateControlNet(index, { preprocessor_params: { ...processorOptions(cn), down_sampling_rate: newRate } });
                            }}
                            onMouseUp={() => preprocessImage(index)}
                            disabled={disabled}
                            className="w-full"
                          />
                        </div>

                        {/* Sharpness slider for tile_colorfix+sharp */}
                        {cn.preprocessor === "tile_colorfix+sharp" && (
                          <div>
                            <label className="block text-xs text-gray-400 mb-1">
                              Sharpness: {processorOptions(cn).sharpness?.toFixed(1)}
                            </label>
                            <input
                              type="range"
                              min="0.0"
                              max="3.0"
                              step="0.1"
                              value={processorOptions(cn).sharpness}
                              onChange={(e) => {
                                const newSharpness = parseFloat(e.target.value);
                                void updateControlNet(index, { preprocessor_params: { ...processorOptions(cn), sharpness: newSharpness } });
                              }}
                              onMouseUp={() => preprocessImage(index)}
                              disabled={disabled}
                              className="w-full"
                            />
                          </div>
                        )}
                      </>
                    )}

                    {/* Blur strength slider (percentage of image size) */}
                    {cn.preprocessor === "blur" && (
                      <div>
                        <label className="block text-xs text-gray-400 mb-1">
                          Blur Strength: {processorOptions(cn).blur_strength == null
                            ? `kernel ${processorOptions(cn).kernel_size ?? "(API default)"}`
                            : `${processorOptions(cn).blur_strength?.toFixed(1)}% of image size`}
                        </label>
                        <input
                          type="range"
                          min="0.1"
                          max="10.0"
                          step="0.1"
                          value={processorOptions(cn).blur_strength ?? ""}
                          onChange={(e) => {
                            const newStrength = parseFloat(e.target.value);
                            void updateControlNet(index, { preprocessor_params: { ...processorOptions(cn), blur_strength: newStrength } });
                          }}
                          onMouseUp={() => preprocessImage(index)}
                          disabled={disabled || processorOptions(cn).blur_strength == null}
                          className="w-full"
                        />
                        {processorOptions(cn).blur_strength == null && generationDefaults?.controlnet_preprocessor_ui?.blur_strength != null && (
                          <button type="button" disabled={disabled} className="text-xs text-blue-400"
                            onClick={() => void updateControlNet(index, { preprocessor_params: {
                              ...processorOptions(cn), blur_strength: generationDefaults?.controlnet_preprocessor_ui?.blur_strength,
                            } })}>Use percentage blur</button>
                        )}
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
            }

            {/* Optional Prompt for this ControlNet - hidden for Reference Guide / Style Transfer */}
            {!cn.is_reference_guide && !cn.is_style_transfer &&
            <div className="mt-3">
              <label className="block text-sm font-medium text-gray-300 mb-1">
                {modelTypes.get(index) === "MOSS native" ? 'MOSS Control uses the main prompt; leave this empty' : 'Optional Prompt (for this ControlNet only)'}
              </label>
              <input
                type="text"
                value={cn.prompt || ""}
                onChange={(e) => updateControlNet(index, { prompt: e.target.value })}
                disabled={disabled}
                placeholder="Leave empty to use main prompt"
                className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded-lg text-gray-100 text-sm focus:border-blue-500 focus:ring-1 focus:ring-blue-500"
              />
            </div>
            }
          </div>
        ))}

        {/* Multi-reference Style Transfer combine mode - only shown with 2+ style-transfer entries */}
        {styleTransferEntries.length >= 2 && (
          <div className="p-3 bg-gray-800 rounded-lg border border-purple-700">
            <label className="block text-sm font-medium text-gray-300 mb-2">
              Multi-Reference Combine Mode
            </label>
            <select
              value={styleCombineMode}
              onChange={(e) => setStyleCombineMode(e.target.value)}
              disabled={disabled}
              className="w-full bg-gray-700 text-white px-3 py-2 rounded text-sm"
            >
              <option value="stack">Stack (layer all references)</option>
              <option value="common_concept">Common concept (average references)</option>
            </select>
            <p className="mt-2 text-xs text-gray-400">
              Stack layers all references sequentially, applying each reference&apos;s style with the
              configured per-entry strength. Common concept averages the references&apos; style
              statistics before applying them, transferring only the appearance shared across
              all references.
            </p>
          </div>
        )}

        {qwenImage21NativeConditioning && (
          <p className="text-xs text-amber-300">
            Qwen-Image 2.1 has no compatible ControlNet module. Reference Guide and
            Style Transfer use its 64-channel flow and block-causal attention paths.
          </p>
        )}

        {mossNativeConditioning && <p className="text-xs text-amber-300">
          MOSS Reference Guide blends RGB reference latents after each step. The
          range applies to the remaining trajectory; protected pixels stay fixed.
          Style Transfer uses normal attention and bypasses active positive caches.
          Learned reference-image tokens are unavailable.
        </p>}
        {mingNativeConditioning && <p className="text-xs text-amber-300">
          Ming Reference Guide blends native RGBA target latents. Style Transfer
          captures target K/V with normal attention; Layer frame zero is excluded
          from direct style statistics. Reference Guide applies once to the assembled target after each step.
        </p>}
        {animaNativeConditioning && <p className="text-xs text-amber-300">
          Anima supports sd-scripts ControlNet-LLLite v2 weights. Conditions use the full canvas and follow each partition and U-Net grid. RGBA inpaint controls use alpha as the known mask. Reference Guide applies once after each assembled step.
        </p>}
        {irisNativeConditioning && <p className="text-xs text-amber-300">
          Iris transfers style from RGB references in its main attention blocks.
          Active style disables Spectrum/FBCache and adds one reference pass per active image per evaluation.
          Reference Guide blends ordered RGB trajectories after each step without extra model passes and disables Spectrum/FBCache. Independent Style Guidance and nonzero reference RoPE offsets are unavailable.
        </p>}
        {/* Add ControlNet / Reference Guide Buttons */}
        {unavailable.length > 0 && <p role="alert" className="text-xs text-red-400">
          Unavailable with current partitions: {unavailable.map(key => ({controlnet: "ControlNet", reference_guide: "Reference Guide", style_transfer: "Style Transfer", lllite: "ControlNet-LLLite"}[key])).join(", ")}.
          Remove these entries or turn partitions off.
        </p>}
        <div className="flex gap-2">
          {!qwenImage21NativeConditioning && !mingNativeConditioning && (
            <Button
              onClick={addControlNet}
              disabled={disabled || featureUnavailable("controlnet") || availableControlNets.length === 0 || !generationDefaults?.controlnet_item}
              variant="secondary"
              className="flex-1"
            >
              + Add ControlNet
            </Button>
          )}
          <Button
            onClick={addReferenceGuide}
            disabled={disabled || featureUnavailable("reference_guide") || !generationDefaults?.reference_guide}
            variant="secondary"
            className="flex-1"
          >
            + Reference Guide
          </Button>
          <Button
            onClick={addStyleTransfer}
            disabled={disabled || featureUnavailable("style_transfer") || !generationDefaults?.style_transfer}
            variant="secondary"
            className="flex-1"
          >
            + Style Transfer
          </Button>
        </div>
      </div>
    </Card>

    {/* Image Editor Overlay - Use portal to render at document body level */}
    {editingImageIndex !== null && imagePreviews.has(editingImageIndex) && typeof document !== 'undefined' &&
      createPortal(
        <ImageEditor
          imageUrl={imagePreviews.get(editingImageIndex)!}
          onSave={handleSaveEditedImage}
          onClose={() => setEditingImageIndex(null)}
        />,
        document.body
      )
    }
    </>
  );
}
