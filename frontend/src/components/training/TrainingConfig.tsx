"use client";

import { GuidanceIntervalControls, InitialCfgControls } from "../generation/AdvancedCfgControls";

import { showsTrainingRewiring, supportsHybridTraining } from '@/utils/trainingRewiring';

import { useState, useEffect, useCallback, useMemo, useRef } from "react";
import { X, Save, FolderOpen, Trash2 } from "lucide-react";
import { inspectDiTRewiring, getDiTRewiringSchema, createTrainingRun, updateTrainingRun, listDatasets, Dataset, TrainingRun, getModels, DatasetConfigItem, SenseNovaTaskView, getRandomCaption, getSamplers, getScheduleTypes, listTrainingPresets, createTrainingPreset, deleteTrainingPreset, TrainingPreset, getTrainingRunParams, updateTrainingConfig, getControlNets, getAvailablePreprocessors, SamplePrompt, TrainingRunCreateRequest, listTrainingRuns, trainingMethodUnsupportedReason, trainingFeatureUnsupportedReason, trainingRequiredValues, TrainingRequiredValue, trainingFeatureAdvisory, TrainingFeatureAdvisory, archDisplayName, cfgUncondDropDefault, trainingSampleParameterSupported, trainingSampleNote, trainableAdapterAlgorithms, adapterTrainingRefusalReason, weightDecomposeTrainable, decomposedAdapterFamily, getLrSchedulePreview, LrSchedulePreview, getDatasetLatentCache, LatentCacheStatus, trainableAdapterAlgorithmsForRun, trainingAdapterBlockSwapSupported } from "@/utils/api";
import { useStartup } from "@/contexts/StartupContext";
import { fetchTrainingDefaults } from "@/utils/api";
import { saveTempImage, loadTempImage, deleteTempImageRef } from "@/utils/tempImageStorage";
import TextareaWithTagSuggestions from "../common/TextareaWithTagSuggestions";
import NumberInput from "../common/NumberInput";
import MultiscaleEpsilonInput from "./MultiscaleEpsilonInput";
import MultiscaleCoarseScaleInput from "./MultiscaleCoarseScaleInput";
import ExposureResolutionControls from "./ExposureResolutionControls";
import { ANIMA_FUSION_KEYS, resolveAnimaFusionSettings } from "./animaFusionSettings";
import VisionEncoderSelector from "../common/VisionEncoderSelector";
import OrderedSampleReferences from "./OrderedSampleReferences";
import TimestepDistributionGraph from "./TimestepDistributionGraph";
import TrainingObjective from "./TrainingObjective";
import AnimaExperiments from "./AnimaExperiments";
import MingConditionerTraining from "./MingConditionerTraining";
import AdapterOptionsEditor from "./AdapterOptionsEditor";
import DiTRewiringEditor from "./DiTRewiringEditor";
import { irisBlockSwapLayerCount, irisHybridBlockSwapActive } from "./irisBlockSwap";
import type { ConceptBatchOrderConfig, DiTRewiringSpec, DiTRewiringModelInfo } from "@/utils/api";
import { resolveLearningRateSettings, preserveLearningRateOverrides, learningRateText, parseLearningRate, parseComponentLearningRate, learningRateInputError,
  usesLearningRateSchedule, hasLearningRateDecay, learningRatePreviewQueries, LearningRatePreviewCurve, LearningRatePreviewQuery } from "./learningRateSettings";
import { resolveCropAugmentationSettings, preserveCropAugmentationOverrides, resolveResolutionCurriculumSettings, preserveResolutionCurriculumOverrides } from "./cropAugmentationSettings";
import GpuSelect from "./GpuSelect";
import HubUploadOptions from "./HubUploadOptions";
import { ConceptHistoryOptions, ConceptCaptionOptions } from "./ConceptOrderEnhancements";
import { ConceptRefreshSettings, ConceptSupplementSettings } from "./ConceptSupplementControls";
import { ImpliedTagDropoutSettings } from "./ImpliedTagDropoutControls";
import type { ConceptCategory } from "@/utils/api";

const CONCEPT_CATEGORY_OPTIONS: [ConceptCategory, string][] = [
  ["character", "Character"], ["artist", "Artist"], ["copyright", "Copyright"], ["general", "General"],
  ["meta", "Meta"], ["model", "Model"], ["rating", "Rating"], ["quality", "Quality"],
];
import { unsupportedOptimizerFlags, disabledOptimizerFlags } from "./optimizerModeOptions";
import { trainingRequestError } from "./trainingRequestError";
import VaeSwapSourceSelector from "./VaeSwapSourceSelector";
import VaeSwapTokenPolicySelector from "./VaeSwapTokenPolicySelector";
import DanbooruAugmentationSection from "./DanbooruAugmentationSection";
import { formatCacheBytes } from "../dataset/LatentCacheRow";
import {
  trainingSampleOptions,
  toggleMossRegularization,
  PARAM_KEYS,
  PRESET_EXCLUDED_KEYS,
  PRESET_CLEARABLE_NUMERIC_KEYS,
  passThroughParams,
  presetConfigToParams,
} from "./trainingParams";
import {
  ADAPTER_ALGORITHM_LABELS,
  ADAPTER_ALGORITHM_NOTES,
  captionTypeList,
  DEFAULT_PARAMS,
  describeRequirementLift,
  FORCED_BF16_ARCHITECTURES,
  LR_SCHEDULER_OPTIONS,
  newSenseNovaTaskView,
  OPTIMIZER_CONFIGS,
  RequiredValueNote,
  SENSENOVA_SCOPE_OPTIONS,
} from "./trainingConfigDefinitions";

export { LR_SCHEDULER_OPTIONS } from "./trainingConfigDefinitions";

interface TrainingConfigProps {
  onClose: () => void;
  onRunCreated: (run: TrainingRun) => void;
  editRunId?: number | null;
  onRunUpdated?: (run: TrainingRun) => void;
}

interface DatasetConfig {
  dataset_id: number;
  caption_types: string[];
  filters: Record<string, any>;
  ve_reconstruction_mode?: boolean;
  task_views?: SenseNovaTaskView[];
}

interface ModelInfo {
  name: string;
  path: string;
  type: string;
  architecture: string;
  profile?: "generation_edit" | "layer_decompose";
  vae_type?: string;
  size_gb?: number;
  source_dir: string;
}

const modelPathKey = (path: string) => {
  const normalized = path.replace(/\\/g, "/");
  return /^[a-z]:\//i.test(normalized) || normalized.startsWith("//")
    ? normalized.toLowerCase() : normalized;
};
const sameModelPath = (left: string, right: string) => modelPathKey(left) === modelPathKey(right);

export default function TrainingConfig({ onClose, onRunCreated, editRunId, onRunUpdated }: TrainingConfigProps) {
  // All request fields share one object so loading, editing, and submission use
  // the same values. Fallbacks and fixed option tables live in
  // trainingConfigDefinitions.tsx.
  const [params, setParams] = useState<TrainingRunCreateRequest>(DEFAULT_PARAMS);
  const animaTileBudgets = params.anima_partition_tile_budgets ?? [];
  const animaFusionExplicitRef = useRef<Set<string>>(new Set());
  const [restoredEditRunId, setRestoredEditRunId] = useState<number | null>(null);
  const restoredRecipeRef = useRef<Partial<TrainingRunCreateRequest> | null>(null);
  const { trainingDefaults, trainingSampleDefaultsByArch, trainingGuidanceLossDefaultsByArch, timestepDefaultsByArch, bundleVaeDefaultsByArch, archCapabilities } = useStartup();
  const schemaTrainingDefaults = trainingDefaults as Partial<TrainingRunCreateRequest> | null;
  const rescanBeforeTraining = params.rescan_before_training ?? schemaTrainingDefaults?.rescan_before_training;
  const [rewiringArchitectures, setRewiringArchitectures] = useState<string[]>([]);
  const [coarseScaleDefault, setCoarseScaleDefault] = useState<number | null>(null);
  const [validatedRewiring, setValidatedRewiring] = useState<{ sourceKey: string; method: string; input: DiTRewiringSpec | null | undefined } | null>(null);
  const [rewiringInspection, setRewiringInspection] = useState<{ modelPath: string; method: string; info: DiTRewiringModelInfo } | null>(null);
  const [irisBlockCountRequest, setIrisBlockCountRequest] = useState<{ modelPath: string; method: string; pending: boolean; error?: string } | null>(null);
  const [irisBlockCountRevision, setIrisBlockCountRevision] = useState(0);
  const [controlSummaryInspection, setControlSummaryInspection] = useState<{ modelPath: string; status: "loading" | "ready" | "error"; error?: string } | null>(null);
  useEffect(() => {
    let cancelled = false;
    getDiTRewiringSchema().then(value => {
      if (!cancelled) {
        setRewiringArchitectures(value.runtime_architectures);
        setCoarseScaleDefault(value.hybrid_defaults.multiscale_coarse_scale);
      }
    }).catch(error => console.warn("Could not load residual U-Net capabilities", error));
    return () => { cancelled = true; };
  }, []);


  // Apply backend-fetched defaults when they arrive (only for new runs, not edit mode)
  useEffect(() => {
    if (!trainingDefaults || editRunId) return;
    lastGuidanceLossModelRef.current = null;
    setParams(prev => preserveResolutionCurriculumOverrides(preserveCropAugmentationOverrides(preserveLearningRateOverrides({ ...DEFAULT_PARAMS, ...(trainingDefaults as Partial<TrainingRunCreateRequest>),
      ...Object.fromEntries(ANIMA_FUSION_KEYS.filter(key => animaFusionExplicitRef.current.has(key)).map(key => [key, prev[key]])),
      ...Object.fromEntries(Object.entries(prev).filter(([key]) => key.startsWith("latent_refiner"))) }, prev), prev), prev));
  }, [trainingDefaults, editRunId]);

  // Back-fill absent preview/topology keys from API defaults; saved values win.
  // Other keys can distinguish omission from an explicit value.
  useEffect(() => {
    if (!editRunId || !trainingDefaults) return;
    setParams(prev => {
      const next = { ...prev };
      const existing = new Map(Object.entries(prev));
      let changed = false;
      for (const [key, value] of Object.entries(trainingDefaults as Record<string, unknown>)) {
        if (key === "sample_prompts") continue;
        if (!key.startsWith("sample_") && !key.startsWith("anima_sample_") && !key.startsWith("sensenova_sample_") && !key.startsWith("hf_upload_")
          && key !== "dit_rewiring_mode" && key !== "dit_rewiring_spec" && key !== "dit_structure_transition") continue;
        if (existing.get(key) === undefined && value !== undefined) {
          Object.assign(next, { [key]: value });
          changed = true;
        }
      }
      return changed ? next : prev;
    });
  }, [trainingDefaults, editRunId]);

  const updateParam = useCallback(
    <K extends keyof TrainingRunCreateRequest>(
      key: K,
      value: TrainingRunCreateRequest[K]
    ) => {
      if (key === "optimizer" && restoredRecipeRef.current?.optimizer !== value && restoredRecipeRef.current) {
        restoredRecipeRef.current = { ...restoredRecipeRef.current, optimizer: undefined };
      }
      setParams((prev) => ({ ...prev, [key]: value }));
    },
    []
  );
  const updateSelectParam = useCallback(
    <K extends keyof TrainingRunCreateRequest>(key: K, raw: string, choices: readonly TrainingRunCreateRequest[K][]) => {
      const value = choices.find(choice => choice === raw);
      if (value !== undefined) updateParam(key, value);
    }, [updateParam]);
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [availableModels, setAvailableModels] = useState<ModelInfo[]>([]);
  const [runName, setRunName] = useState("");
  // "Copy settings from existing run" (new-run mode only).
  const [copySourceRuns, setCopySourceRuns] = useState<TrainingRun[]>([]);
  const [copyingFromRun, setCopyingFromRun] = useState(false);

  // Model architecture filter: the architectures the user has UNCHECKED. Kept
  // as an exclusion set (not one boolean per arch) so the offered checkboxes can
  // be derived from the model list itself — an architecture nobody added a flag
  // for is shown, instead of disappearing from the dropdown.
  const [hiddenArchs, setHiddenArchs] = useState<string[]>([]);

  // Flag to track if dtype settings have been explicitly set (from YAML or user)
  // When true, baseModelPath changes will NOT override dtype settings
  const dtypeExplicitlySetRef = useRef(false);

  // Flag to track if we are in the middle of restoring from YAML
  // When true, optimizer useEffect will NOT reset hyperparameters to defaults
  const restoringFromYAMLRef = useRef(false);

  // A preset writes the optimizer and its hyperparameters together, and the
  // optimizer effect would replace the restored betas with the new optimizer's
  // defaults. Only that half is skipped: the option clearing below it must run,
  // or the preset parks a ticked box the optimizer ignores.
  const skipOptimizerHyperparamResetRef = useRef(false);

  // Tracks the baseModelPath for which the per-arch default timestep_sampling has
  // already been applied, so model changes apply the model's default exactly once
  // while user edits (which don't change baseModelPath) are never clobbered.
  const lastTimestepModelRef = useRef<string | null>(null);
  // Apply the server's bundle default once per selected model.
  const lastBundleVaeModelRef = useRef<string | null>(null);
  const lastSampleDefaultsModelRef = useRef<string | null>(null);
  const lastGuidanceLossModelRef = useRef<string | null>(null);
  const sampleDefaultsExplicitlySetRef = useRef(false);

  // Tracks which editRunId has already been restored from YAML.
  // Prevents React StrictMode's double-invoked mount effect from calling
  // loadTrainingRunParams twice — the second async fetch would otherwise
  // overwrite user edits made between the two restorations.
  const loadedEditRunIdRef = useRef<number | null>(null);

  // Multiple datasets support
  const [datasetConfigs, setDatasetConfigs] = useState<DatasetConfig[]>([
    { dataset_id: 0, caption_types: [], filters: {} }
  ]);

  // Available caption types for each dataset
  // Caption types selection moved to Dataset Management > Caption Processing page

  const [trainingMethod, setTrainingMethod] = useState<"lora" | "relora" | "full_finetune" | "controlnet">("lora");
  const [baseModelPath, setBaseModelPath] = useState("");

  // From-scratch MiniT2I (in-memory; no init model written to disk). When enabled,
  // baseModelPath is set to the sentinel "scratch:minit2i:<variant>:<vae_type>" and
  // the trainer builds a random-initialized model for Full Fine-tune.
  const [fromScratchMiniT2I, setFromScratchMiniT2I] = useState(false);
  const [scratchVariant, setScratchVariant] = useState("b16");
  const [scratchVaeType, setScratchVaeType] = useState("sdxl");

  // ControlNet parameters
  const controlnetType = (params.controlnet_type ?? schemaTrainingDefaults?.controlnet_type) as "standard" | "lllite";
  const controlnetPretrainedPath = params.controlnet_pretrained_path ?? "";
  const controlnetInitFromUnet = params.controlnet_init_from_unet ?? schemaTrainingDefaults?.controlnet_init_from_unet;
  const [availableControlNets, setAvailableControlNets] = useState<{path: string; name: string}[]>([]);
  const llliteConditioningChannels = params.lllite_conditioning_channels ?? schemaTrainingDefaults?.lllite_conditioning_channels;
  const llliteRank = params.lllite_rank ?? schemaTrainingDefaults?.lllite_rank;
  const conditionPreprocessors = params.condition_preprocessors ?? [];
  const conditionCacheMode = (params.condition_cache_mode ?? "on_the_fly") as "on_the_fly" | "pre_generate";
  const conditioningMode = (params.conditioning_mode ?? DEFAULT_PARAMS.conditioning_mode) as "preprocessor" | "outpaint";
  const outpaintCropMinArea = params.outpaint_crop_min_area ?? DEFAULT_PARAMS.outpaint_crop_min_area;
  const outpaintCropMaxArea = params.outpaint_crop_max_area ?? DEFAULT_PARAMS.outpaint_crop_max_area;
  const outpaintEdgeAnchorProb = params.outpaint_edge_anchor_prob ?? DEFAULT_PARAMS.outpaint_edge_anchor_prob;
  const outpaintCornerAnchorProb = params.outpaint_corner_anchor_prob ?? DEFAULT_PARAMS.outpaint_corner_anchor_prob;
  const outpaintMaskChannel = params.outpaint_mask_channel ?? DEFAULT_PARAMS.outpaint_mask_channel;
  const outpaintKnownLossWeight = params.outpaint_known_loss_weight ?? DEFAULT_PARAMS.outpaint_known_loss_weight;
  const outpaintSeamLossBoost = params.outpaint_seam_loss_boost ?? DEFAULT_PARAMS.outpaint_seam_loss_boost;
  const outpaintSeamRingWidth = params.outpaint_seam_ring_width ?? DEFAULT_PARAMS.outpaint_seam_ring_width;
  const outpaintSeamGradLambda = params.outpaint_seam_grad_lambda ?? DEFAULT_PARAMS.outpaint_seam_grad_lambda;
  const outpaintLossNormalize = params.outpaint_loss_normalize ?? DEFAULT_PARAMS.outpaint_loss_normalize;

  // ReLoRA parameters
  const reloraMergeEvery = params.relora_merge_every ?? schemaTrainingDefaults?.relora_merge_every;
  const reloraMergeUnit = params.relora_merge_unit ?? schemaTrainingDefaults?.relora_merge_unit;
  const restartWarmupSteps = params.restart_warmup_steps ?? schemaTrainingDefaults?.restart_warmup_steps;
  const optimizerResetStrategy = params.optimizer_reset_strategy ?? schemaTrainingDefaults?.optimizer_reset_strategy;
  const optimizerPruningRatio = params.optimizer_pruning_ratio ?? schemaTrainingDefaults?.optimizer_pruning_ratio;

  // Training parameters (Phase 3b: migrated to params)
  const [useEpochs, setUseEpochs] = useState(false);
  // Local text state for learning rate (preserves in-progress scientific notation input)
  const [lrDraft, setLocalLrText] = useState<string | null>(null);
  const localLrText = learningRateText(lrDraft, params, trainingDefaults as Partial<TrainingRunCreateRequest> | null);
  // Convenience read-only aliases into params (used by existing UI code)
  const totalSteps = params.total_steps ?? 1000;
  const epochs = params.epochs ?? 10;
  const batchSize = params.batch_size ?? 1;
  const learningRate = localLrText;
  const lrSettings = resolveLearningRateSettings(params, trainingDefaults as Partial<TrainingRunCreateRequest> | null);
  const cropSettings = resolveCropAugmentationSettings(params, trainingDefaults as Partial<TrainingRunCreateRequest> | null);
  const curriculumSettings = resolveResolutionCurriculumSettings(params, trainingDefaults as Partial<TrainingRunCreateRequest> | null);
  const lrScheduler = params.lr_scheduler ?? schemaTrainingDefaults?.lr_scheduler;
  const lrWarmupSteps = params.lr_warmup_steps ?? schemaTrainingDefaults?.lr_warmup_steps;
  const lrDecayStartRatio = params.lr_decay_start_ratio ?? schemaTrainingDefaults?.lr_decay_start_ratio;
  const lrFloorRatio = params.lr_floor_ratio ?? schemaTrainingDefaults?.lr_floor_ratio;
  const lrDecayStartStep = params.lr_decay_start_step ?? schemaTrainingDefaults?.lr_decay_start_step;
  const lrDecaySteps = params.lr_decay_steps ?? schemaTrainingDefaults?.lr_decay_steps;
  const lrDecayShape = params.lr_decay_shape ?? schemaTrainingDefaults?.lr_decay_shape;
  const lrCycleSteps = params.lr_cycle_steps ?? schemaTrainingDefaults?.lr_cycle_steps;
  const lrCyclePeakDecay = params.lr_cycle_peak_decay ?? schemaTrainingDefaults?.lr_cycle_peak_decay;
  const lrLayerDecayDefault = schemaTrainingDefaults?.lr_layer_decay;
  const lrLayerDecay = params.lr_layer_decay ?? (trainingDefaults?.lr_layer_decay as number | undefined);
  const lrGroupSchedules = params.lr_group_schedules ?? null;
  const lrSettingsReady = typeof lrScheduler === "string"
    && typeof lrWarmupSteps === "number"
    && typeof lrDecayStartRatio === "number"
    && typeof lrFloorRatio === "number"
    && typeof lrDecayStartStep === "number"
    && typeof lrDecaySteps === "number"
    && typeof lrDecayShape === "string"
    && typeof lrCycleSteps === "number"
    && typeof lrCyclePeakDecay === "number";
  // The curve is sampled by the backend with the trainer's own code (there is
  // deliberately no schedule maths in this file).
  const [lrPreview, setLrPreview] = useState<LrSchedulePreview | null>(null);
  const [lrPreviewCurves, setLrPreviewCurves] = useState<LearningRatePreviewCurve[]>([]);
  const [lrPreviewError, setLrPreviewError] = useState<string | null>(null);

  const lrPreviewKey = JSON.stringify(learningRatePreviewQueries(lrSettings, params,
    trainingDefaults as Partial<TrainingRunCreateRequest> | null, trainingMethod));
  useEffect(() => {
    let cancelled = false;
    setLrPreview(null);
    setLrPreviewCurves([]);
    setLrPreviewError(null);
    const lrPreviewRequests: LearningRatePreviewQuery[] = JSON.parse(lrPreviewKey);
    if (!lrPreviewRequests.length || (editRunId && restoredEditRunId !== editRunId)) return;
    const timer = setTimeout(() => {
      Promise.all(lrPreviewRequests.map(async entry => ({ label: entry.label,
        preview: await getLrSchedulePreview(entry.query),
      })))
        .then(curves => {
          if (cancelled) return;
          setLrPreviewCurves(curves);
          setLrPreview(curves[0]?.preview ?? null);
        })
        .catch((err: any) => {
          if (cancelled) return;
          setLrPreviewError(err?.response?.data?.detail || err?.message || "Could not sample the schedule");
        });
    }, 300);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [lrPreviewKey, editRunId, restoredEditRunId]);

  const lrPreviewPaths = lrPreviewCurves.map(curve => {
    const points = curve.preview.points;
    if (points.length < 2) return "";
    const last = points[points.length - 1][0];
    return points.map(([step, multiplier], index) =>
      `${index === 0 ? "M" : "L"}${last > 0 ? step / last * 100 : 0},${100 - multiplier * 100}`
    ).join(" ");
  });
  const lrPreviewColors = ["#60a5fa", "#f59e0b", "#34d399", "#f472b6", "#a78bfa", "#22d3ee", "#fb7185", "#a3e635", "#facc15"];
  const useEma = params.use_ema ?? schemaTrainingDefaults?.use_ema;
  const emaDecay = params.ema_decay ?? schemaTrainingDefaults?.ema_decay;
  const emaUpdateEvery = params.ema_update_every ?? schemaTrainingDefaults?.ema_update_every;
  const emaDevice = params.ema_device ?? schemaTrainingDefaults?.ema_device;
  const optimizer = params.optimizer ?? "adamw8bit";

  // Optimizer-specific options (Phase 3c: migrated to params)
  // Local text states preserve in-progress numeric input (e.g. "1e-")
  const [localBeta1Text, setLocalBeta1Text] = useState<string>("0.9");
  const [localBeta2Text, setLocalBeta2Text] = useState<string>("0.999");
  const [localEpsilonText, setLocalEpsilonText] = useState<string>("1e-8");
  const [localWeightDecayText, setLocalWeightDecayText] = useState<string>("0.01");
  const [localScheduleFreeRText, setLocalScheduleFreeRText] = useState<string>("0.0");
  const [localScheduleFreeWeightLrPowerText, setLocalScheduleFreeWeightLrPowerText] = useState<string>("2.0");
  // Convenience read-only aliases into params
  const optimizerCautious = params.optimizer_cautious ?? false;
  const optimizerBeta1 = localBeta1Text;
  const optimizerBeta2 = localBeta2Text;
  const optimizerEpsilon = localEpsilonText;
  const optimizerWeightDecay = localWeightDecayText;
  const optimizerScheduleFree = params.optimizer_schedule_free ?? false;
  const optimizerScheduleFreeR = localScheduleFreeRText;
  const optimizerScheduleFreeWeightLrPower = localScheduleFreeWeightLrPowerText;
  const optimizerUseRadam = params.optimizer_use_radam ?? false;
  // Tri-state: "auto" (null/undefined, resolves to on), "on", "off".
  const optimizerStochasticRounding: "auto" | "on" | "off" =
    params.optimizer_stochastic_rounding === true ? "on"
    : params.optimizer_stochastic_rounding === false ? "off"
    : "auto";

  // LoRA parameters (Phase 3d: migrated to params)
  const loraRank = params.lora_rank ?? schemaTrainingDefaults?.lora_rank!;
  const loraAlpha = params.lora_alpha ?? schemaTrainingDefaults?.lora_alpha!;
  const loraDtype = params.lora_dtype ?? schemaTrainingDefaults?.lora_dtype!;
  const adapterAlgorithm = params.adapter_algorithm ?? schemaTrainingDefaults?.adapter_algorithm!;
  const weightDecompose = params.weight_decompose ?? schemaTrainingDefaults?.weight_decompose!;

  // Advanced (Phase 3e: migrated to params)
  const [availableCheckpoints, setAvailableCheckpoints] = useState<Array<{step: number, filename: string}>>([]);
  const saveEvery = params.save_every ?? schemaTrainingDefaults?.save_every;
  const saveEveryUnit = (params.save_every_unit ?? schemaTrainingDefaults?.save_every_unit) as "steps" | "epochs";
  const maxStepSavesToKeep = params.max_step_saves_to_keep ?? null;
  const maxOptimizerSavesToKeep = params.max_optimizer_saves_to_keep ?? DEFAULT_PARAMS.max_optimizer_saves_to_keep;
  const sampleEvery = params.sample_every ?? DEFAULT_PARAMS.sample_every!;
  const resumeFromCheckpoint = params.resume_from_checkpoint ?? null;

  // Sample generation (Phase 3e: migrated to params)
  const samplePrompts = params.sample_prompts ?? DEFAULT_PARAMS.sample_prompts ?? [];
  const setSamplePrompts = useCallback((next: SamplePrompt[] | ((prev: SamplePrompt[]) => SamplePrompt[])) => {
    setParams(prev => ({
      ...prev,
      sample_prompts: typeof next === "function"
        ? (next as (p: SamplePrompt[]) => SamplePrompt[])(prev.sample_prompts ?? [])
        : next,
    }));
  }, []);
  const sampleWidth = params.sample_width ?? DEFAULT_PARAMS.sample_width!;
  const sampleHeight = params.sample_height ?? DEFAULT_PARAMS.sample_height!;
  const sampleDefaultArch = availableModels.find(model => sameModelPath(model.path, baseModelPath))?.profile === "layer_decompose"
    ? "ming_image_01_layer" : getModelArchitecture(baseModelPath);
  const selectedSampleDefaults = trainingSampleDefaultsByArch
    ? ((sampleDefaultArch && trainingSampleDefaultsByArch[sampleDefaultArch])
      || trainingSampleDefaultsByArch["_default"])
    : undefined;
  const sampleStepsDefault = (selectedSampleDefaults?.sample_steps as number | undefined)
    ?? DEFAULT_PARAMS.sample_steps!;
  const sampleCfgScaleDefault = (selectedSampleDefaults?.sample_cfg_scale as number | undefined)
    ?? DEFAULT_PARAMS.sample_cfg_scale!;
  const sampleSteps = params.sample_steps ?? sampleStepsDefault;
  const sampleCfgScale = params.sample_cfg_scale ?? sampleCfgScaleDefault;
  const sampleSampler = params.sample_sampler ?? DEFAULT_PARAMS.sample_sampler!;
  const sampleScheduleType = params.sample_schedule_type ?? DEFAULT_PARAMS.sample_schedule_type!;
  const sampleCfgScheduleType = params.sample_cfg_schedule_type ?? "";
  const sampleSeed = params.sample_seed ?? DEFAULT_PARAMS.sample_seed!;
  const [conditionImagePreviews, setConditionImagePreviews] = useState<Record<number, string>>({});
  const conditionImageInputRefs = useRef<Record<number, HTMLInputElement | null>>({});
  const [referenceImagePreviews, setReferenceImagePreviews] = useState<Record<number, string>>({});
  const referenceImageInputRefs = useRef<Record<number, HTMLInputElement | null>>({});
  const currentSamplePromptsRef = useRef(samplePrompts);
  currentSamplePromptsRef.current = samplePrompts;
  const referenceUploadsRef = useRef(new Map<number, symbol>());
  const orderedReferenceUploadsRef = useRef(new Set<symbol>());
  const referenceUploadMountedRef = useRef(true);
  useEffect(() => {
    referenceUploadMountedRef.current = true;
    return () => {
      referenceUploadMountedRef.current = false;
      referenceUploadsRef.current.clear();
    };
  }, []);

  // Debug options (Phase 3f: migrated to params)
  const convergenceDiagnostics = params.convergence_diagnostics_enable ?? schemaTrainingDefaults?.convergence_diagnostics_enable;
  const convergenceDiagnosticsInterval = params.convergence_diagnostics_interval ?? schemaTrainingDefaults?.convergence_diagnostics_interval;
  const debugLatents = params.debug_latents ?? schemaTrainingDefaults?.debug_latents;
  const debugLatentsEvery = params.debug_latents_every ?? schemaTrainingDefaults?.debug_latents_every;
  const debugLatentsKeepRecent = params.debug_latents_keep_recent_steps ?? schemaTrainingDefaults?.debug_latents_keep_recent_steps ?? 0;

  // Reference image conditioning — Phase 3k: migrated to params
  const useReferenceImages = params.use_reference_images ?? false;

  // SigLIP2 Vision Encoder — Phase 3k: migrated to params
  const visionEncoderPath = params.vision_encoder_path ?? "";
  const trainVisionEncoder = params.train_vision_encoder ?? false;
  const gradientRoutingVE = params.gradient_routing_ve ?? schemaTrainingDefaults?.gradient_routing_ve;
  const [localVisionEncoderLrText, setLocalVisionEncoderLrText] = useState<string>("");
  const visionEncoderLr = localVisionEncoderLrText;

  // Parameter change tracking — Phase 3k: migrated to params
  const gradCosineProbe = params.grad_timestep_cosine_probe ?? (trainingDefaults?.grad_timestep_cosine_probe as boolean | undefined);
  const gradCosineSketchDim = params.grad_timestep_cosine_sketch_dim ?? (trainingDefaults?.grad_timestep_cosine_sketch_dim as number | undefined);
  const gradClipFactor = params.fused_grad_clip_factor ?? (trainingDefaults?.fused_grad_clip_factor as number | undefined);
  const gradClipWarmup = params.fused_grad_clip_warmup_steps ?? (trainingDefaults?.fused_grad_clip_warmup_steps as number | undefined);
  const gradProbe = params.per_parameter_grad_probe ?? (trainingDefaults?.per_parameter_grad_probe as boolean | undefined);
  const gradSpikeFactor = params.grad_spike_log_factor ?? (trainingDefaults?.grad_spike_log_factor as number | undefined);
  const paramTracking = params.param_tracking ?? (trainingDefaults?.param_tracking as boolean | undefined);
  const paramTrackingInterval = params.param_tracking_interval ?? (trainingDefaults?.param_tracking_interval as number | undefined);

  // Priority training (one entry per line in textarea)
  const [priorityEnabled, setPriorityEnabled] = useState(false);
  const [priorityText, setPriorityText] = useState("");  // newline-separated entries
  const [priorityMultiplier, setPriorityMultiplier] = useState(1);
  const [priorityExpanded, setPriorityExpanded] = useState(false);  // expand textarea modal
  const [freshConceptDefaults, setFreshConceptDefaults] = useState<TrainingRunCreateRequest["concept_batch_order"]>();
  useEffect(() => {
    let cancelled = false;
    // Startup defaults can predate a backend update in a long-lived tab.
    fetchTrainingDefaults().then(defaults => {
      if (!cancelled) setFreshConceptDefaults(
        (defaults as Partial<TrainingRunCreateRequest>).concept_batch_order);
    }).catch(error => console.warn("Could not refresh concept defaults", error));
    return () => { cancelled = true; };
  }, []);
  const conceptDefaults = freshConceptDefaults
    ?? schemaTrainingDefaults?.concept_batch_order;
  const conceptOrder = conceptDefaults
    ? { ...conceptDefaults, ...params.concept_batch_order }
    : params.concept_batch_order;
  const [conceptAliasText, setConceptAliasText] = useState("{}");
  const [conceptIncludeText, setConceptIncludeText] = useState("");
  const [conceptExcludeText, setConceptExcludeText] = useState("");
  useEffect(() => {
    const defaults = schemaTrainingDefaults?.concept_batch_order;
    if (defaults && !editRunId) {
      setConceptAliasText(JSON.stringify(defaults.caption_aliases || {}, null, 2));
      setConceptIncludeText((defaults.include || []).join(", "));
      setConceptExcludeText((defaults.exclude || []).join(", "));
    }
  }, [trainingDefaults, editRunId]);
  const updateConceptOrder = (patch: Partial<NonNullable<TrainingRunCreateRequest["concept_batch_order"]>>) => {
    if (conceptOrder) updateParam("concept_batch_order", { ...conceptOrder, ...patch });
  };

  // Bucketing options (Phase 3f: migrated to params)
  const enableBucketing = params.enable_bucketing ?? schemaTrainingDefaults?.enable_bucketing;
  const baseResolutions = params.base_resolutions ?? schemaTrainingDefaults?.base_resolutions ?? [];
  const bucketStrategy = (params.bucket_strategy ?? schemaTrainingDefaults?.bucket_strategy) as "resize" | "crop" | "random_crop";
  const multiResolutionMode = (params.multi_resolution_mode ?? schemaTrainingDefaults?.multi_resolution_mode) as "max" | "random";

  // Outside bucketing the trainer uses only max(base_resolutions) as an area
  // ceiling, so retain one value rather than presenting inert extra choices.
  useEffect(() => {
    if (!enableBucketing && baseResolutions.length > 1) {
      updateParam("base_resolutions", [Math.max(...baseResolutions)]);
    }
  }, [enableBucketing, baseResolutions, updateParam]);

  // Component-specific training (Phase 3g: migrated to params)
  const trainUnet = params.train_unet ?? schemaTrainingDefaults?.train_unet;
  const trainTextEncoder = params.train_text_encoder ?? schemaTrainingDefaults?.train_text_encoder;
  const trainImageEncoder = params.train_image_encoder ?? schemaTrainingDefaults?.train_image_encoder;
  // Local text states preserve in-progress numeric input (scientific notation)
  const [localUnetLrText, setLocalUnetLrText] = useState<string>("");
  const [localTextEncoderLrText, setLocalTextEncoderLrText] = useState<string>("");
  const [localTextEncoder1LrText, setLocalTextEncoder1LrText] = useState<string>("");
  const [localTextEncoder2LrText, setLocalTextEncoder2LrText] = useState<string>("");
  const [localImageEncoderLrText, setLocalImageEncoderLrText] = useState<string>("");
  const lrInputError = learningRateInputError(localLrText, [
    ["U-Net LR", localUnetLrText], ["Text Encoder LR", localTextEncoderLrText],
    ["TE1 LR", localTextEncoder1LrText], ["TE2 LR", localTextEncoder2LrText],
    ["Image Encoder LR", localImageEncoderLrText], ["Vision Encoder LR", localVisionEncoderLrText],
  ]);
  const unetLr = localUnetLrText;
  const textEncoderLr = localTextEncoderLrText;
  const textEncoder1Lr = localTextEncoder1LrText;
  const textEncoder2Lr = localTextEncoder2LrText;
  const imageEncoderLr = localImageEncoderLrText;

  // Precision and dtype settings (Phase 3h: migrated to params)
  const weightDtype = params.weight_dtype ?? schemaTrainingDefaults?.weight_dtype;
  const trainingDtype = params.training_dtype ?? schemaTrainingDefaults?.training_dtype;
  const outputDtype = params.output_dtype ?? schemaTrainingDefaults?.output_dtype;
  const vaeDtype = params.vae_dtype ?? schemaTrainingDefaults?.vae_dtype;
  const mixedPrecision = params.mixed_precision ?? schemaTrainingDefaults?.mixed_precision;
  // attention_backend is authoritative; use_flash_attention is a derived compat mirror.
  const attentionBackend = params.attention_backend ?? "native";
  // Attention implementation registry (conduit|diffusers). See DEFAULT_CONFIG note.
  const attentionImpl = params.attention_impl ?? schemaTrainingDefaults?.attention_impl;
  const tqBackwardMode = params.tq_backward_mode ?? schemaTrainingDefaults?.tq_backward_mode;
  const minSnrGamma = params.min_snr_gamma ?? 5.0;
  const reconstructionLossWeight = params.reconstruction_loss_weight ?? 0.0;
  const audioLossWeight = params.audio_loss_weight ?? 1.0;

  // Text encoding mode (Phase 3i: migrated to params)
  const textEncodingMode = params.text_encoding_mode ?? "swap_onthefly";
  const textEncodingSwapInterval = params.text_encoding_swap_interval ?? 256;

  // Latent encoding mode
  const latentEncodingMode = params.latent_encoding_mode ?? "swap_onthefly";
  const latentEncodingSwapInterval = params.latent_encoding_swap_interval ?? 256;
  const usesLatentDiskCache = latentEncodingMode === "pre_encoded_cache";

  // What is already on disk for the selected datasets. Read-only here: the
  // cache belongs to a (dataset, VAE) pair and is managed from the dataset
  // screen; a run only fills what is missing when it starts.
  const [latentCacheStatuses, setLatentCacheStatuses] =
    useState<Record<number, LatentCacheStatus | null>>({});
  const selectedDatasetIdsKey = datasetConfigs
    .map(c => c.dataset_id).filter(id => id !== 0).join(",");
  useEffect(() => {
    if (!usesLatentDiskCache || !selectedDatasetIdsKey) {
      setLatentCacheStatuses({});
      return;
    }
    let cancelled = false;
    const ids = selectedDatasetIdsKey.split(",").map(Number);
    Promise.all(ids.map(async (id) => {
      try {
        return [id, await getDatasetLatentCache(id)] as const;
      } catch {
        return [id, null] as const;
      }
    })).then((entries) => {
      if (!cancelled) setLatentCacheStatuses(Object.fromEntries(entries));
    });
    return () => { cancelled = true; };
  }, [usesLatentDiskCache, selectedDatasetIdsKey]);

  // Block Swap settings (training VRAM optimization)
  const blocksToSwap = params.blocks_to_swap ?? 0;
  const usePinnedMemory = params.use_pinned_memory ?? false;
  const senseNovaBlockSwap = isSenseNovaModel(baseModelPath);
  const isIris3BModel = getModelArchitecture(baseModelPath) === "iris_3b";
  const isMossImageModel = getModelArchitecture(baseModelPath) === "moss_image";
  const mossRefinerChoice = params.latent_refiner ?? trainingDefaults?.latent_refiner;
  const mossFrozenRefiner = trainingMethod === "full_finetune" && trainUnet
    && (mossRefinerChoice === "attach" || mossRefinerChoice === "inherit")
    && (params.latent_refiner_training_mode ?? trainingDefaults?.latent_refiner_training_mode) === "refiner_only";
  const mossFrozenBlockSwapAllowed = isMossImageModel
    && (trainingMethod === "lora" || trainingMethod === "controlnet" || mossFrozenRefiner);
  const mossOrdinaryCropFit = isMossImageModel && (bucketStrategy === "crop" || bucketStrategy === "random_crop")
    && cropSettings?.crop_augment_enable === false;
  const outpaintGeometryAligned = isIris3BModel || mossOrdinaryCropFit
    || (bucketStrategy === "resize" && (isMossImageModel || !params.crop_augment_enable));
  const controlTextRecipe = trainingMethod === "controlnet" && (trainTextEncoder || (isMossImageModel && (trainImageEncoder || params.train_adapter === true)));
  const mossControlText = isMossImageModel && controlTextRecipe;
  const adapterTraining = trainingMethod === "lora" || mossControlText;
  const lowRankTraining = adapterTraining || trainingMethod === "relora";
  const lowRankRequest = lowRankTraining || controlTextRecipe;
  const numOptimizerGroups = params.num_optimizer_groups ?? schemaTrainingDefaults?.num_optimizer_groups;

  // Per-bucket activation offload dispatcher
  const activationDispatchEnable = params.activation_dispatch_enable
    ?? (trainingDefaults?.activation_dispatch_enable as boolean | undefined);
  const activationDispatchAllowBatchReduction = params.activation_dispatch_allow_batch_reduction
    ?? (trainingDefaults?.activation_dispatch_allow_batch_reduction as boolean | undefined);
  const activationDispatchMarginGb = params.activation_dispatch_margin_gb
    ?? (trainingDefaults?.activation_dispatch_margin_gb as number | undefined);
  const activationTransferMode = params.activation_offload_transfer_mode
    ?? (trainingDefaults?.activation_offload_transfer_mode as "sync" | "async" | undefined);

  // Multi Noise-Timestep (MNT) settings
  const multiNoiseTimesteps = params.multi_noise_timesteps ?? schemaTrainingDefaults?.multi_noise_timesteps;
  const multiNoiseMode = params.multi_noise_mode ?? schemaTrainingDefaults?.multi_noise_mode;
  const trajectoryBlendAlpha = params.trajectory_blend_alpha ?? schemaTrainingDefaults?.trajectory_blend_alpha;
  const stratifiedTimesteps = params.stratified_timesteps ?? schemaTrainingDefaults?.stratified_timesteps;
  const [timestepDistribution, setTimestepDistribution] = useState<string>("uniform");
  const [timestepMin, setTimestepMin] = useState<number>(0.0);
  const [timestepMax, setTimestepMax] = useState<number>(1.0);
  // Distribution-specific parameters
  const [timestepMean, setTimestepMean] = useState<number>(0.0);  // For logit_normal/normal
  const [timestepStd, setTimestepStd] = useState<number>(1.0);    // For logit_normal/normal
  const [timestepAlpha, setTimestepAlpha] = useState<number>(2.0); // For beta
  const [timestepBeta, setTimestepBeta] = useState<number>(2.0);   // For beta
  // Resume-time distribution morph (docs/guides/TIMESTEP_DISTRIBUTION_MORPH_DESIGN.md)
  const [morphEnabled, setMorphEnabled] = useState<boolean>(false);
  const [morphSteps, setMorphSteps] = useState<number>(2000);
  const [morphCurve, setMorphCurve] = useState<string>("cosine");
  const [morphInterpolation, setMorphInterpolation] = useState<string>("quantile");
  const [adaptiveMode, setAdaptiveMode] = useState<"off" | "observe" | "auto" | "bounded">("off");
  const [adaptiveWarmup, setAdaptiveWarmup] = useState<number>(2000);
  const [adaptiveInterval, setAdaptiveInterval] = useState<number>(500);
  const [adaptiveBins, setAdaptiveBins] = useState<number>(8);
  const [adaptiveLogSnrMin, setAdaptiveLogSnrMin] = useState<number>(-10);
  const [adaptiveLogSnrMax, setAdaptiveLogSnrMax] = useState<number>(10);
  const [adaptiveCoverageFloor, setAdaptiveCoverageFloor] = useState<number>(0.2);
  const [adaptiveMaxRatio, setAdaptiveMaxRatio] = useState<number>(2.0);
  const [adaptiveGain, setAdaptiveGain] = useState<number>(0.15);
  const [adaptiveMorphUpdates, setAdaptiveMorphUpdates] = useState<number>(1000);
  const [adaptiveCooldown, setAdaptiveCooldown] = useState<number>(500);
  const [adaptiveMinObservations, setAdaptiveMinObservations] = useState<number>(128);
  const [adaptiveAutoControls, setAdaptiveAutoControls] = useState<number>(3);
  const [adaptiveAutoMinBinObservations, setAdaptiveAutoMinBinObservations] = useState<number>(8);
  const [adaptiveAutoMinBinProbability, setAdaptiveAutoMinBinProbability] = useState<number>(0.01);

  const regularizationType = params.regularization_type !== undefined ? params.regularization_type : schemaTrainingDefaults?.regularization_type;
  const snrRegularizationEnabled = regularizationType === "snr" || regularizationType === "both";
  const energyRegularizationEnabled = regularizationType === "energy" || regularizationType === "both";
  const snrRegularizationWeight = params.snr_regularization_weight ?? schemaTrainingDefaults?.snr_regularization_weight;
  const snrTimestepAdaptive = params.snr_timestep_adaptive ?? schemaTrainingDefaults?.snr_timestep_adaptive;
  const snrPenaltyMode = params.snr_penalty_mode ?? schemaTrainingDefaults?.snr_penalty_mode;
  const energyRegularizationWeight = params.energy_regularization_weight ?? schemaTrainingDefaults?.energy_regularization_weight;
  const energyTimestepAdaptive = params.energy_timestep_adaptive ?? schemaTrainingDefaults?.energy_timestep_adaptive;
  const energyPenaltyMode = params.energy_penalty_mode ?? schemaTrainingDefaults?.energy_penalty_mode;
  const energyNormalizeByPixels = params.energy_normalize_by_pixels ?? schemaTrainingDefaults?.energy_normalize_by_pixels;
  const setRegularizationEnabled = (kind: "snr" | "energy", enabled: boolean) => {
    const snr = kind === "snr" ? enabled : snrRegularizationEnabled;
    const energy = kind === "energy" ? enabled : energyRegularizationEnabled;
    updateParam("regularization_type", snr ? (energy ? "both" : "snr") : (energy ? "energy" : null));
  };

  // Unified Training Framework settings
  // Unified Training Framework (Phase 3j: migrated to params)
  const noiseProcess = params.noise_process ?? schemaTrainingDefaults?.noise_process;
  const predictionTarget = params.prediction_target ?? schemaTrainingDefaults?.prediction_target;
  const strictValidation = params.strict_validation ?? schemaTrainingDefaults?.strict_validation;

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [adapterConfigError, setAdapterConfigError] = useState<string | null>(null);

  // State for samplers and schedule types from API
  const [samplers, setSamplers] = useState<Array<{ id: string; name: string }>>([]);
  const [scheduleTypes, setScheduleTypes] = useState<Array<{ id: string; name: string }>>([]);

  // Presets
  const [presets, setPresets] = useState<TrainingPreset[]>([]);
  const [showPresetDialog, setShowPresetDialog] = useState(false);
  const [presetName, setPresetName] = useState("");
  const [presetDescription, setPresetDescription] = useState("");
  const [showLoadPresetDialog, setShowLoadPresetDialog] = useState(false);

  // Helper: Detect model architecture. These exist for arch-SPECIFIC config
  // blocks (an option only that architecture has). A capability gate must not
  // be written with them — use unsupportedTrainingFeature/Method below.
  const isFlux2Model = (modelPath: string): boolean => {
    const model = availableModels.find(m => sameModelPath(m.path, modelPath));
    return model?.architecture === "flux2";
  };

  const isAnimaModel = (modelPath: string): boolean => {
    const model = availableModels.find(m => sameModelPath(m.path, modelPath));
    return model?.architecture === "anima";
  };

  const isLensModel = (modelPath: string): boolean => {
    const model = availableModels.find(m => sameModelPath(m.path, modelPath));
    return model?.architecture === "lens";
  };

  const isIdeogram4Model = (modelPath: string): boolean => {
    const model = availableModels.find(m => sameModelPath(m.path, modelPath));
    return model?.architecture === "ideogram4";
  };

  const isMiniT2IModel = (modelPath: string): boolean => {
    if (modelPath.startsWith("scratch:minit2i:")) return true;
    const model = availableModels.find(m => sameModelPath(m.path, modelPath));
    return model?.architecture === "minit2i";
  };


  const isKrea2Model = (modelPath: string): boolean => {
    const model = availableModels.find(m => sameModelPath(m.path, modelPath));
    return model?.architecture === "krea2";
  };

  const isLtx2Model = (modelPath: string): boolean => {
    const model = availableModels.find(m => sameModelPath(m.path, modelPath));
    return model?.architecture === "ltx2";
  };

  function isSenseNovaModel(modelPath: string): boolean {
    const model = availableModels.find(m => sameModelPath(m.path, modelPath));
    return model?.architecture === "sensenova";
  }

  function isChimeraModel(modelPath: string): boolean {
    const model = availableModels.find(m => sameModelPath(m.path, modelPath));
    return model?.architecture === "sensenova_sdxl_chimera";
  }

  function getModelArchitecture(modelPath: string): string | undefined {
    if (modelPath.startsWith("scratch:minit2i:")) return "minit2i";
    const model = availableModels.find(m => sameModelPath(m.path, modelPath));
    return model?.architecture;
  }

  // Which end of the timestep_sampling [0,1] range is the CLEAN (noise-free)
  // latent for the selected architecture. Mirrors the backend's single source
  // of truth: backend/core/training/arch/*.py ArchHandler.timestep_convention
  // / resolve_timestep_convention(). SD15/SDXL flip between the two
  // conventions depending on noise_process (ops/sd_sdxl_ops.py ddpm/flow
  // branches), so "auto" cannot be resolved client-side.
  const getTimestepConvention = (modelPath: string, noiseProcessValue: string | undefined): "t0" | "t1" | "auto" => {
    const arch = getModelArchitecture(modelPath);
    if (arch === "sensenova" || arch === "sensenova_sdxl_chimera" || arch === "minit2i") return "t1";
    if (arch === "sd15" || arch === "sdxl") {
      if (noiseProcessValue === "flow") return "t0";
      if (noiseProcessValue === "ddpm") return "t1";
      return "auto";
    }
    return "t0";
  };

  // The backend's own reason a training method is REFUSED for this base model,
  // or undefined when it is offered. Read from GET /schema/arch-capabilities
  // (`training_unsupported`), so the disabled control, its tooltip and the
  // trainer's exception all come from ONE table instead of the UI carrying a
  // second copy of the policy.
  const unsupportedTrainingMethod = (method: string): string | undefined =>
    trainingMethodUnsupportedReason(
      archCapabilities, getModelArchitecture(baseModelPath), method
    );

  // Same contract for a training-config FEATURE (block swap, reference images,
  // ...): the backend declares which mechanisms it does not have for this base
  // model, and the sections below hide/disable themselves from that. Nothing in
  // this file may re-derive it from an architecture name — that is how the
  // architecture filter above went stale for eight architectures.
  const unsupportedTrainingFeature = (feature: string): string | undefined =>
    trainingFeatureUnsupportedReason(
      archCapabilities, getModelArchitecture(baseModelPath), feature, trainingMethod
    );
  const blockSwapUnsupported = unsupportedTrainingFeature("block_swap");
  const conceptOrderUnsupported = unsupportedTrainingFeature("concept_batch_order");
  const stochasticDepthUnsupported = unsupportedTrainingFeature("stochastic_depth");
  const tokenRoutingUnsupported = unsupportedTrainingFeature("token_routing");
  const foldedBlockskipUnsupported = unsupportedTrainingFeature("folded_blockskip");
  const conceptOrderAdvisory = trainingFeatureAdvisory(
    archCapabilities, getModelArchitecture(baseModelPath), "concept_batch_order", trainingMethod);
  const fusedGroupsUnsupported = unsupportedTrainingFeature("fused_optimizer_groups");
  const referenceImagesUnsupported = unsupportedTrainingFeature("reference_images");
  const referenceConditioningEnabled = (
    (isSDOrSDXLModel(baseModelPath) && !!visionEncoderPath) ||
    ((isFlux2Model(baseModelPath) || isSenseNovaModel(baseModelPath) || isMossImageModel) && useReferenceImages)
  );
  const textEncoderTrainingUnsupported = unsupportedTrainingFeature("text_encoder_training");
  const guidanceLossUnsupported = unsupportedTrainingFeature("guidance_loss");
  const repaUnsupported = unsupportedTrainingFeature("repa");
  const trainingSamplesUnsupported = unsupportedTrainingFeature("training_samples");
  const trainingSampleArch = getModelArchitecture(baseModelPath);
  const sampleChoices = archCapabilities?.training_sample_choices?.[trainingSampleArch ?? ""];
  const samplerOptions = trainingSampleOptions(sampleChoices?.sample_sampler, samplers, sampleSampler);
  const scheduleOptions = trainingSampleOptions(sampleChoices?.sample_schedule_type, scheduleTypes, sampleScheduleType);
  const sampleSamplerSupported = trainingSampleParameterSupported(
    archCapabilities, trainingSampleArch, "sample_sampler");
  const sampleScheduleSupported = trainingSampleParameterSupported(
    archCapabilities, trainingSampleArch, "sample_schedule_type");
  const sampleAdvancedCfgSupported = trainingSampleParameterSupported(
    archCapabilities, trainingSampleArch, "sample_cfg_schedule_type");
  const sampleNagSupported = trainingSampleParameterSupported(
    archCapabilities, trainingSampleArch, "sample_nag_enable");
  const animaTimestepShiftSupported = trainingSampleParameterSupported(
    archCapabilities, trainingSampleArch, "anima_sample_timestep_shift");
  const sensenovaTimestepShiftSupported = trainingSampleParameterSupported(
    archCapabilities, trainingSampleArch, "sensenova_sample_timestep_shift");
  const sensenovaImgCfgSupported = trainingSampleParameterSupported(
    archCapabilities, trainingSampleArch, "sensenova_sample_img_cfg_scale");
  const sensenovaCfgNormSupported = trainingSampleParameterSupported(
    archCapabilities, trainingSampleArch, "sensenova_sample_cfg_norm");
  const selectedTrainingSampleNote = trainingSampleNote(archCapabilities, trainingSampleArch);
  const layerDecayUnsupported = unsupportedTrainingFeature("lr_layer_decay");
  const vaeUnsupported = unsupportedTrainingFeature("vae");
  const vaeSwapUnsupported = unsupportedTrainingFeature("vae_swap");
  // Aligned CFG null-condition training. A string here means the backend cannot
  // build this architecture's inference uncond condition, and answers 400 for
  // any explicit rate -- 0 included -- so the control must not be offered.
  const cfgUncondDropUnsupported = unsupportedTrainingFeature("cfg_uncond_drop");
  const cfgUncondDropDefaultRate = cfgUncondDropDefault(
    archCapabilities, getModelArchitecture(baseModelPath));
  const minit2iLabelDropDefault = cfgUncondDropDefault(archCapabilities, "minit2i");
  const selectedModel = availableModels.find((model) => sameModelPath(model.path, baseModelPath));
  const pixelSpaceMiniT2I = (
    (selectedModel?.architecture === "minit2i" && selectedModel.vae_type === "none")
    || (fromScratchMiniT2I && scratchVaeType === "none")
  );
  const latentEncodingAvailable = !vaeUnsupported && (!pixelSpaceMiniT2I
    || (trainingMethod === "full_finetune" && !!params.vae_swap_source));

  // FIFTH capability axis, and the opposite claim from the one above: a feature
  // the backend DOES implement and DOES accept, with what it costs. Shown next
  // to the control, never used to hide or disable it — a control that is
  // disabled here while the API runs the parameter is the three-way
  // contradiction this axis replaced.
  const featureAdvisory = (feature: string): TrainingFeatureAdvisory | undefined =>
    trainingFeatureAdvisory(
      archCapabilities, getModelArchitecture(baseModelPath), feature, trainingMethod
    );
  const textEncoderTrainingAdvisory = featureAdvisory("text_encoder_training");
  const vaeSwapAdvisory = featureAdvisory("vae_swap");
  const motEvictionAdvisory = featureAdvisory("sensenova_mot_eviction");
  const motEvictionUnsupported = unsupportedTrainingFeature("sensenova_mot_eviction");
  // fm_modules is generation-side, so the flag does nothing on an
  // understanding-only branch; the backend warns and proceeds rather than
  // refusing, so this is a note next to the control, not a disable.
  const fmModulesUnsupported = unsupportedTrainingFeature("sensenova_train_fm_modules");
  const latentRefinerUnsupported = unsupportedTrainingFeature("sensenova_latent_refiner");
  const commonRefinerAdvisory = featureAdvisory("latent_refiner");
  const commonRefinerUnsupported = unsupportedTrainingFeature("latent_refiner");
  const commonRefinerDefaults = trainingDefaults as Partial<TrainingRunCreateRequest> | null;
  const commonRefinerResizeAvailable = typeof commonRefinerDefaults?.latent_refiner_width === "number"
    && commonRefinerDefaults?.latent_refiner_resize_policy !== undefined;
  const commonRefinerEnabled = ["inherit", "attach"].includes(params.latent_refiner ?? commonRefinerDefaults?.latent_refiner ?? "");
  const inheritFrozenRefiner = useCallback(() => {
    updateParam("latent_refiner", "inherit");
    updateParam("latent_refiner_training_mode", "base_only");
    updateParam("latent_refiner_profile", "");
    updateParam("latent_refiner_width", 0);
  }, [updateParam]);
  const fmModulesInertReason: string | undefined =
    !trainUnet
      ? "Train U-Net is off, so this run trains the understanding half only. fm_modules is generation-side: the backend warns and trains the decoder Linears alone."
      : undefined;
  // The preconditions train_runner checks before the checkpoint loads: three on
  // the split itself, plus the both-halves branch that its own required flag
  // (MoT Phase Eviction under a full fine-tune) demands. undefined = the split
  // is selectable; a string = why it is not, in the backend's own terms.
  const fourPhaseBlockedReason: string | undefined =
    trainingMethod !== "full_finetune"
      ? "The backward split is implemented for full fine-tuning only: it leaves the generation half on CPU at the step boundary, which is safe only on the fused backward route."
      : !trainTextEncoder
      ? "Needs Train Text Encoder: the split exists so a TRAINED understanding half can still be evicted. With that half frozen, MoT Phase Eviction alone already does this."
      : !params.sensenova_mot_phase_eviction
      ? "Needs MoT Phase Eviction: on its own the split only adds a second backward and a recomputed understanding forward, with both halves resident."
      : !trainUnet
      ? "Needs Train U-Net as well: MoT Phase Eviction under a full fine-tune requires both halves (the evictor moves whole halves and needs them to hold the same kind of weight, and a single-branch full fine-tune leaves the other one INT8), so an understanding-only run is refused before the model loads."
      : undefined;
  // The same refusal where it is actually raised. Shown, not disabling: the
  // eviction checkbox is legitimate on every other branch and method.
  const motEvictionBranchRefusal: string | undefined =
    trainingMethod === "full_finetune" && params.sensenova_mot_phase_eviction
      && !(trainUnet && trainTextEncoder)
      ? "MoT Phase Eviction under a full fine-tune is refused before the model loads unless BOTH Train U-Net and Train Text Encoder are on: a single-branch full fine-tune materializes only the half it trains and leaves the other INT8, and the evictor requires the two halves to hold the same kind of weight."
      : undefined;
  // The refusal in the OTHER direction (train_runner: train_text_encoder cannot
  // be combined with MoT Phase Eviction). Under full fine-tuning the split lifts
  // it; under LoRA nothing does — the split is full-fine-tune only — so the
  // remedy this names differs by method.
  const evictionPairRefusal: string | undefined =
    trainTextEncoder && params.sensenova_mot_phase_eviction
      && !params.sensenova_four_phase_eviction
      ? trainingMethod === "full_finetune"
        ? "Train Text Encoder with MoT Phase Eviction is refused before the model loads unless the Four-Phase Backward Split is on: the three-phase evictor moves the understanding half to CPU before its own backward. Turn the split on, or turn one of the other two off."
        : "Train Text Encoder with MoT Phase Eviction is refused before the model loads. The Four-Phase Backward Split that would lift it is implemented for full fine-tuning only, so here the remedy is to turn one of the two off."
      : undefined;

  // Global-norm clipping cannot happen on the fused route: every parameter is
  // updated from its own post-accumulate-grad hook, so no global norm ever
  // exists. Mirrors the three conditions in base_trainer.setup_optimizer, and
  // says the same thing base_trainer._warn_grad_clipping_ignored_under_fused
  // says as a trainer notice once the run has started.
  const maxGradNorm = params.max_grad_norm ?? schemaTrainingDefaults?.max_grad_norm;
  const perParameterClipFactor = params.fused_grad_clip_factor ?? schemaTrainingDefaults?.fused_grad_clip_factor;
  const perParameterClipWarmup = params.fused_grad_clip_warmup_steps ?? schemaTrainingDefaults?.fused_grad_clip_warmup_steps;
  const gradientSpikeFactor = params.grad_spike_log_factor ?? schemaTrainingDefaults?.grad_spike_log_factor;
  const trainingCompileMode = params.torch_compile ?? schemaTrainingDefaults?.torch_compile;
  const trainingCompileDynamic = params.torch_compile_dynamic === undefined
    ? schemaTrainingDefaults?.torch_compile_dynamic : params.torch_compile_dynamic;
  const gradientCosineProbe = params.grad_timestep_cosine_probe ?? schemaTrainingDefaults?.grad_timestep_cosine_probe;
  const gradientCosineSketchDim = params.grad_timestep_cosine_sketch_dim ?? schemaTrainingDefaults?.grad_timestep_cosine_sketch_dim;
  const irisRegionTraining = isIris3BModel && Boolean(
    (params.dit_partition_training_enabled ?? schemaTrainingDefaults?.dit_partition_training_enabled)
      || params.qwen_partition_training_enabled);
  const irisHybridSwap = isIris3BModel && irisHybridBlockSwapActive(rewiringInspection,
    baseModelPath, trainingMethod, params.dit_rewiring_mode, params.dit_rewiring_spec, blocksToSwap);
  const irisConventionalBackward = irisRegionTraining || irisHybridSwap;
  const irisConventionalAdafactor = irisConventionalBackward && blocksToSwap > 0
    && numOptimizerGroups === 0 && optimizer === "adafactor";
  const gradClippingIgnoredReason: string | undefined = (() => {
    if (maxGradNorm == null || maxGradNorm <= 0) return undefined;
    const mossRefiner = params.latent_refiner ?? trainingDefaults?.latent_refiner;
    const mossGas = params.gradient_accumulation_steps ?? trainingDefaults?.gradient_accumulation_steps;
    const mossConventional = isMossImageModel && (
      ((params.block_swap_h2d_only ?? trainingDefaults?.block_swap_h2d_only)
        && ["lora", "controlnet"].includes(trainingMethod))
      || (["full_finetune", "relora"].includes(trainingMethod) && (
        (params.dit_partition_training_enabled ?? params.qwen_partition_training_enabled
          ?? trainingDefaults?.dit_partition_training_enabled)
        || optimizer === "adamw" || (typeof mossGas === "number" && mossGas !== 1)
        || (params.use_ema ?? trainingDefaults?.use_ema)
        || (typeof mossRefiner === "string" && !["off", "detach"].includes(mossRefiner))
        || (params.tread_enable ?? trainingDefaults?.tread_enable)
        || (params.blockskip_enable ?? trainingDefaults?.blockskip_enable)
        || (params.block_skip_rate ?? trainingDefaults?.block_skip_rate))));
    if (mossConventional && numOptimizerGroups === 0) return undefined;
    const fusedOptimizer = ["adafactor", "adamw8bit", "adamw8bit_ringbuffer",
      "lion8bit_ringbuffer"].includes(optimizer) && !irisConventionalAdafactor;
    const route =
      blocksToSwap > 0 && numOptimizerGroups !== undefined && numOptimizerGroups > 0
        ? "Block Swap with fused optimizer groups"
        : blocksToSwap > 0 && fusedOptimizer
        ? `Block Swap with ${optimizer}`
        : isSenseNovaModel(baseModelPath) && trainingMethod === "full_finetune"
          && numOptimizerGroups === 0 && fusedOptimizer
        ? "a SenseNova full fine-tune"
        : undefined;
    if (!route) return undefined;
    // The remedy is route-dependent. A SenseNova full fine-tune ALREADY has
    // Block Swap off and 0 optimizer groups (its contract pins both), and the
    // trainer refuses the unfused shape, so "take the non-fused route" would be
    // advice the user has already followed and that cannot be followed further.
    const remedy =
      route === "a SenseNova full fine-tune"
        ? "There is no non-fused route to take here: this architecture's full-fine-tune contract already pins Block Swap off and 0 optimizer groups, and it accepts only the fused per-parameter optimizer, so nothing in this form can turn global-norm clipping back on. Use LoRA if you need it."
        : "Set it to 0 to silence the notice, or clip by taking the non-fused route (Block Swap off and 0 optimizer groups).";
    return `NOT APPLIED on this route: ${route} applies each parameter's update as soon as that parameter's gradient exists, so the global norm this threshold needs never exists. No clipping of any kind happens, and the run reports this once as a trainer notice. ${remedy}${
      optimizer === "adafactor"
        ? " Adafactor still applies its own clip_threshold, which bounds the RMS of each parameter's update independently — a different mechanism, unaffected by this field."
        : ""}`;
  })();

  // FOURTH capability axis: config values this base model REQUIRES under the
  // selected method (SenseNova's full-fine-tune contract fixes the optimizer
  // and accumulation). The backend refuses a run that violates
  // one, before the model loads, so the controls below are pinned to the value
  // rather than offering a default the run would be rejected for. Derived from
  // arch + method, so switching either unpins whatever is no longer required,
  // and from the run's own lift params, so a CONDITIONAL entry (`unless`) is
  // resolved rather than presented as an absolute pin.
  const baseModelArch = getModelArchitecture(baseModelPath) ?? "";
  const capabilitiesReady = !!archCapabilities && !!baseModelArch;
  const rewiringModelPath = params.resume_from_checkpoint && /^(?:[A-Za-z]:[\\/]|[\\/])/.test(params.resume_from_checkpoint)
    ? params.resume_from_checkpoint : baseModelPath;
  const rewiringResume = useMemo(() => editRunId && trainingMethod === "full_finetune"
    ? { run_id: editRunId, checkpoint: params.resume_from_checkpoint ?? null } : undefined,
    [editRunId, trainingMethod, params.resume_from_checkpoint]);
  const rewiringSourceKey = JSON.stringify([rewiringModelPath, rewiringResume]);
  useEffect(() => {
    if (params.dit_structure_transition && (trainingMethod !== 'full_finetune'
      || (baseModelArch && rewiringArchitectures.length > 0 && !rewiringArchitectures.includes(baseModelArch)))) {
      setParams(prev => ({ ...prev, dit_structure_transition: undefined }));
    }
  }, [trainingMethod, baseModelArch, rewiringArchitectures, params.dit_structure_transition]);
  const blockSwapLayerCount = baseModelArch === "iris_3b"
    ? irisBlockSwapLayerCount(rewiringInspection, baseModelPath, trainingMethod)
    : (senseNovaBlockSwap || isMossImageModel) ? 42 : 30;
  const onRewiringInspected = useCallback((info: DiTRewiringModelInfo | null) => {
    setRewiringInspection(info ? { modelPath: baseModelPath, method: trainingMethod, info } : null);
  }, [baseModelPath, trainingMethod]);
  const onRewiringInspectionStatus = useCallback((status: "loading" | "ready" | "error", error?: string) => {
    if (baseModelArch === "iris_3b" && trainingMethod === "controlnet") {
      setControlSummaryInspection({ modelPath: baseModelPath, status, error });
    }
  }, [baseModelArch, baseModelPath, trainingMethod]);
  const savedIrisSummary = baseModelArch === "iris_3b" && rewiringInspection?.modelPath === baseModelPath
    && rewiringInspection.method === trainingMethod && rewiringInspection.info.architecture === "iris_3b"
    && ["lora", "full_finetune", "controlnet"].includes(trainingMethod)
    ? rewiringInspection.info.iris_partition_global : null;
  const onRewiringValidated = useCallback((value: DiTRewiringSpec | null) => {
    setValidatedRewiring(value ? { sourceKey: rewiringSourceKey, method: trainingMethod, input: params.dit_rewiring_spec } : null);
  }, [rewiringSourceKey, trainingMethod, params.dit_rewiring_spec]);
  const rewiringMethodSupported = supportsHybridTraining(baseModelArch, trainingMethod)
    || (baseModelArch === "iris_3b" && trainingMethod === "controlnet");
  useEffect(() => {
    if (baseModelArch !== "iris_3b" || rewiringMethodSupported || blockSwapUnsupported || !baseModelPath) return;
    let cancelled = false;
    onRewiringInspected(null);
    setIrisBlockCountRequest({ modelPath: baseModelPath, method: trainingMethod, pending: true });
    inspectDiTRewiring(baseModelPath).then(info => {
      if (!cancelled) {
        if (irisBlockSwapLayerCount({ modelPath: baseModelPath, method: trainingMethod, info }, baseModelPath, trainingMethod) === null) {
          throw new Error("Model inspection did not return a valid Iris block layout");
        }
        onRewiringInspected(info);
        setIrisBlockCountRequest({ modelPath: baseModelPath, method: trainingMethod, pending: false });
      }
    }).catch(error => {
      if (!cancelled) {
        const detail = error?.response?.data?.detail;
        setIrisBlockCountRequest({ modelPath: baseModelPath, method: trainingMethod, pending: false,
          error: typeof detail === "string" ? detail : typeof error?.message === "string" ? error.message : "Model block inspection failed" });
      }
    });
    return () => { cancelled = true; };
  }, [baseModelArch, rewiringMethodSupported, blockSwapUnsupported, baseModelPath,
      trainingMethod, onRewiringInspected, irisBlockCountRevision]);
  const hybridValidationNeeded = params.dit_rewiring_spec?.method === "hybrid_unet_ssdit";
  const rewiringValidationStale = validatedRewiring?.sourceKey !== rewiringSourceKey
    || validatedRewiring?.method !== trainingMethod || validatedRewiring?.input !== params.dit_rewiring_spec;
  const hybridSaveBlocked = hybridValidationNeeded && (!(rewiringMethodSupported || supportsHybridTraining(baseModelArch, trainingMethod)) || rewiringValidationStale);
  const controlTopologySaveBlocked = baseModelArch === "iris_3b" && trainingMethod === "controlnet"
    && (params.dit_rewiring_mode === "configure" || (!!params.dit_rewiring_spec && rewiringValidationStale));
  const rewiringSaveBlocked = hybridSaveBlocked || controlTopologySaveBlocked;
  const rewiringSaveError = controlTopologySaveBlocked
    ? "Validate the inherited Control topology, or use the checkpoint topology before saving."
    : "Validate and apply the hybrid U-Net draft with a supported training method before saving.";
  // Which params can LIFT a conditional requirement here, read off the served
  // table: the backend owns that list (SenseNova's batch_size names
  // enable_bucketing), and a copy kept here would go stale silently.
  const liftParams = useMemo(() => {
    const entries: Record<string, TrainingRequiredValue> =
      archCapabilities?.training_required_values?.[baseModelArch] ?? {};
    return Array.from(new Set(
      Object.values(entries).flatMap((entry) => Object.keys(entry.unless ?? {}))
    )).sort();
  }, [archCapabilities, baseModelArch]);
  // Keyed on the lift name=value pairs, never on `params`: the effect below
  // compares by identity, so a fresh object per keystroke would wipe the
  // "(changed from X)" record -- while a lift actually moving is a new
  // contract and should.
  const liftSignature = liftParams
    .map((param) => `${param}=${JSON.stringify((params as any)[param])}`)
    .join("&");
  const requiredValueConfig = useMemo<Record<string, any>>(
    () => Object.fromEntries(
      liftParams.map((param) => [param, (params as any)[param]])),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [liftSignature]
  );
  const requiredValues = useMemo(
    () => trainingRequiredValues(archCapabilities, baseModelArch, trainingMethod,
                                 requiredValueConfig),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [archCapabilities, baseModelPath, trainingMethod, availableModels,
     requiredValueConfig]
  );
  const requiredValue = (param: string): TrainingRequiredValue | undefined =>
    requiredValues[param];

  const extendedAdapterBlockSwap = trainingAdapterBlockSwapSupported(archCapabilities, baseModelArch);
  const adapterAlgorithmChoices = useMemo<Array<"lora" | "loha" | "lokr">>(
    () => trainableAdapterAlgorithmsForRun(archCapabilities, baseModelArch, mossControlText ? "lora" : trainingMethod, blocksToSwap),
    [archCapabilities, baseModelArch, trainingMethod, blocksToSwap, mossControlText]
  );
  // Explain method and transfer constraints when only one family is offered.
  const adapterAlgorithmCollapsedNote: string | undefined = (
    adapterAlgorithmChoices.length > 1 ? undefined
    : !adapterTraining
      ? "ReLoRA trains the ordinary low-rank branch only: its merge, reinitialize and optimizer reset are not defined for LoHa or LoKr."
    : blocksToSwap > 0 && !extendedAdapterBlockSwap
      ? "This architecture’s block swap cannot transfer bare LoHa/LoKr factors, so only ordinary LoRA is offered."
    : adapterTrainingRefusalReason(archCapabilities, baseModelArch, "loha")
  );
  // Decomposition also needs compatible swap and base-weight geometry.
  const weightDecomposeAvailable = (
    adapterTraining
    && (blocksToSwap === 0 || extendedAdapterBlockSwap)
    && (!params.fp8_base_dtype || mossControlText)
    && weightDecomposeTrainable(archCapabilities, baseModelArch, adapterAlgorithm)
  );
  const weightDecomposeUnavailableNote: string | undefined = (
    weightDecomposeAvailable ? undefined
    : !adapterTraining
      ? "ReLoRA trains the ordinary low-rank branch only."
    : blocksToSwap > 0 && !extendedAdapterBlockSwap
      ? "This architecture’s block swap cannot transfer a bare dora_scale."
    : params.fp8_base_dtype && !mossControlText
      ? "An FP8 base is selected: the magnitude epilogue reads the base weight's direction and norm every forward."
    // Silent where the architecture simply has no LyCORIS row: the algorithm
    // select is hidden there too, and a decomposition refusal under a plain
    // LoRA panel names a feature the user was never offered.
    : adapterAlgorithmChoices.length > 1
      ? adapterTrainingRefusalReason(archCapabilities, baseModelArch,
                                     decomposedAdapterFamily(adapterAlgorithm))
    : undefined
  );

  // param -> the value it held before this component pinned it, so the banner
  // names what was replaced instead of just saying something was.
  const [contractAdjusted, setContractAdjusted] = useState<Record<string, string>>({});
  // Identity of the requirement set the record above belongs to; a new arch or
  // method starts a new record rather than accumulating across contracts.
  const pinnedForRef = useRef<Record<string, TrainingRequiredValue> | null>(null);

  // MiniMax-H3 is the only architecture that reads audio_loss_weight (the only
  // one whose packed training sequence carries audio rows), so its control is
  // shown only for it rather than as a knob that silently does nothing.
  const isMiniMaxH3Model = getModelArchitecture(baseModelPath) === "minimax_h3";
  const isQwenImage21Model = getModelArchitecture(baseModelPath) === "qwen_image_21";
  const isMingImageModel = getModelArchitecture(baseModelPath) === "ming_image_01";
  const irisGradientCheckpointing = params.gradient_checkpointing ?? schemaTrainingDefaults?.gradient_checkpointing;
  const [nativeConditionProcessors, setNativeConditionProcessors] = useState<string[]>([]);
  const [nativeConditionProcessorError, setNativeConditionProcessorError] = useState<string | null>(null);
  useEffect(() => {
    let active = true;
    if (!isIris3BModel || !capabilitiesReady) return;
    setNativeConditionProcessorError(null);
    getAvailablePreprocessors().then(result => {
      if (active) setNativeConditionProcessors(result.preprocessors.map(value => value.id));
    }).catch(error => {
      if (active) setNativeConditionProcessorError(error instanceof Error ? error.message : String(error));
    });
    return () => { active = false; };
  }, [isIris3BModel, capabilitiesReady]);
  const preservingRestoredRecipe = restoredRecipeRef.current?.base_model_path === baseModelPath
    && restoredRecipeRef.current?.training_method === trainingMethod;
  useEffect(() => {
    if (!restoringFromYAMLRef.current && !preservingRestoredRecipe) restoredRecipeRef.current = null;
  }, [baseModelPath, trainingMethod, preservingRestoredRecipe]);
  const effectiveTrainTextEncoder = isMingImageModel && trainingMethod === "full_finetune"
    ? (params.ming_conditioner_groups == null ? trainTextEncoder : params.ming_conditioner_groups.length > 0)
    : trainTextEncoder;
  const activationPinnedBudgetMb = params.activation_offload_pinned_budget_mb
    ?? (trainingDefaults?.activation_offload_pinned_budget_mb as number | undefined);
  const torchCompileMode = params.torch_compile ?? (trainingDefaults?.torch_compile as string | undefined);
  const animaFusion = resolveAnimaFusionSettings(params, trainingDefaults,
    getModelArchitecture(baseModelPath ?? ""), trainingMethod, animaFusionExplicitRef.current);
  const torchCompileDynamic = params.torch_compile_dynamic === undefined
    ? trainingDefaults?.torch_compile_dynamic : params.torch_compile_dynamic;
  const convrotTrainingForward = params.qwen_convrot_training_forward ??
    (trainingDefaults?.qwen_convrot_training_forward as string | undefined);
  const showConvRotTrainingControls = (trainingMethod === "lora" && (isMossImageModel || isMingImageModel
    || (isQwenImage21Model && /int8[_-]convrot/i.test(baseModelPath))))
    || (isMossImageModel && (trainingMethod === "controlnet" || mossFrozenRefiner))
    || (isMossImageModel && convrotTrainingForward !== undefined && convrotTrainingForward !== "auto");

  function isSDOrSDXLModel(modelPath: string): boolean {
    const arch = getModelArchitecture(modelPath);
    return arch === "sd15" || arch === "sdxl";
  }
  const isSDXLModel = (modelPath: string): boolean =>
    getModelArchitecture(modelPath) === "sdxl";

  // The architectures actually present in the model list, labelled from the
  // backend's ARCH_DISPLAY_NAMES (GET /schema/arch-capabilities). Both the list
  // and the labels therefore come from the backend; adding an architecture needs
  // no edit here.
  const archFilterOptions = Array.from(
    new Set(availableModels.map((m) => m.architecture).filter(Boolean))
  )
    .map((arch) => ({ arch, label: archDisplayName(archCapabilities, arch) }))
    .sort((a, b) => a.label.localeCompare(b.label));

  const filteredModels = availableModels.filter(
    (model) => sameModelPath(model.path, baseModelPath) || !hiddenArchs.includes(model.architecture)
  );

  // ============================================================
  // Centralized state <-> params dict conversion
  // ============================================================
  // These two functions are the SINGLE SOURCE OF TRUTH for which
  // training parameters flow through the form. handleSubmit() and
  // loadTrainingRunParams() both delegate to them, so adding a new
  // field requires updating only:
  //   1. The useState declaration above
  //   2. getRequestData() (build outgoing dict)
  //   3. applyParamsToState() (restore from incoming dict)
  // and the UI <input> element. Preset save/load derives from the same two,
  // so it needs no edit.
  // ============================================================

  /**
   * Build the outgoing requestData dict from current useState values.
   * Used by handleSubmit() and Loop generation stepParams.
   */
  const showAnimaFullFrameMix = isAnimaModel(baseModelPath) && trainingMethod === "full_finetune"
    && params.dit_partition_training_enabled
    && (params.anima_partition_execution === "stagewise" || params.anima_partition_execution === "global_kv")
    && (params.dit_partition_mode ?? DEFAULT_PARAMS.dit_partition_mode) !== "fixed";

  const getRequestData = useCallback((): any => {
    return {
      ...passThroughParams(params),
      anima_partition_tile_budgets: params.dit_partition_mode === "tile_budget" ? params.anima_partition_tile_budgets : undefined,
      anima_partition_max_regions: params.dit_partition_mode === "tile_budget" ? params.anima_partition_max_regions : undefined,
      anima_partition_full_frame_mix_probability: showAnimaFullFrameMix ? params.anima_partition_full_frame_mix_probability : undefined,
      anima_partition_full_frame_mix_max_tokens: showAnimaFullFrameMix ? params.anima_partition_full_frame_mix_max_tokens : undefined,
      ...resolveAnimaFusionSettings(params, trainingDefaults,
        getModelArchitecture(baseModelPath ?? ""), trainingMethod, animaFusionExplicitRef.current),
      moss_image_max_sequence_length: params.moss_image_max_sequence_length,
      moss_adapter_initialization_path: isMossImageModel && (trainingMethod === "lora" || trainingMethod === "relora") ? params.moss_adapter_initialization_path : trainingDefaults?.moss_adapter_initialization_path,
      moss_optimizer_warmstart_path: isMossImageModel && trainingMethod === "full_finetune" ? params.moss_optimizer_warmstart_path : trainingDefaults?.moss_optimizer_warmstart_path,
      ming_conditioner_groups: isMingImageModel && trainingMethod === "full_finetune" ? params.ming_conditioner_groups : null,
      ming_conditioner_lrs: isMingImageModel && trainingMethod === "full_finetune" ? params.ming_conditioner_lrs : null,
      train_adapter: (trainingMethod === "lora" || trainingMethod === "full_finetune" || (isMossImageModel && (trainingMethod === "relora" || trainingMethod === "controlnet"))) &&
        (isQwenImage21Model || isAnimaModel(baseModelPath) || isMingImageModel || isMossImageModel || isIris3BModel) ? params.train_adapter : null,
      adapter_lr: (trainingMethod === "lora" || trainingMethod === "full_finetune" || (isMossImageModel && (trainingMethod === "relora" || trainingMethod === "controlnet"))) &&
        (isQwenImage21Model || isAnimaModel(baseModelPath) || isMingImageModel || isMossImageModel || isIris3BModel) ? params.adapter_lr : null,
      qwen_convrot_training_forward: params.qwen_convrot_training_forward,
      full_finetune_dequantize_int8_base: ((isQwenImage21Model || isMingImageModel || isMossImageModel || isIris3BModel) && trainingMethod === "full_finetune" || isMossImageModel && (trainingMethod === "relora" || trainingMethod === "lora"))
        ? params.full_finetune_dequantize_int8_base : undefined,
      training_export_format: (isQwenImage21Model || isMingImageModel || isMossImageModel || isIris3BModel) && trainingMethod === "full_finetune"
        ? params.training_export_format : undefined,
      train_text_encoder: textEncoderTrainingUnsupported ? false : params.train_text_encoder,
      guidance_loss_weight: guidanceLossUnsupported ? 0 : params.guidance_loss_weight,
      guidance_loss_weight_schedule: guidanceLossUnsupported ? "constant" : params.guidance_loss_weight_schedule,
      qwen_cfg_null_sigma_schedule: isIris3BModel ? params.qwen_cfg_null_sigma_schedule : (isQwenImage21Model || isMingImageModel || isMossImageModel) &&
        (params.cfg_uncond_drop_rate ?? cfgUncondDropDefaultRate ?? 0) > 0
        ? params.qwen_cfg_null_sigma_schedule : false,
      dataset_configs: datasetConfigs.filter(c => c.dataset_id !== 0),
      run_name: runName.trim() || undefined,
      training_method: trainingMethod,
      base_model_path: baseModelPath.trim(),
      // MiniT2I config (sent so UI values reach the backend, not just defaults).
      // The two CFG null-drop keys are OMITTED when unset rather than sent as
      // null: the backend distinguishes "not supplied" (resolve the
      // per-architecture default) from an explicit value, and a key sent as
      // null on every submit would make every run look explicit.
      // Sending both is a 400 (they set the same rate), and an edit form loads
      // the deprecated key back from an older run's config, so the new key wins
      // here rather than colliding with it.
      ...(params.cfg_uncond_drop_rate != null
        ? { cfg_uncond_drop_rate: params.cfg_uncond_drop_rate }
        : params.minit2i_label_drop_rate != null
        ? { minit2i_label_drop_rate: params.minit2i_label_drop_rate }
        : {}),
      total_steps: useEpochs ? undefined : params.total_steps,
      epochs: useEpochs ? params.epochs : undefined,
      learning_rate: parseLearningRate(localLrText),
      optimizer_beta1: localBeta1Text ? parseFloat(localBeta1Text) : undefined,
      optimizer_beta2: localBeta2Text ? parseFloat(localBeta2Text) : undefined,
      optimizer_epsilon: localEpsilonText ? parseFloat(localEpsilonText) : undefined,
      optimizer_weight_decay: localWeightDecayText ? parseFloat(localWeightDecayText) : undefined,
      optimizer_schedule_free_r: localScheduleFreeRText ? parseFloat(localScheduleFreeRText) : 0.0,
      optimizer_schedule_free_weight_lr_power: localScheduleFreeWeightLrPowerText ? parseFloat(localScheduleFreeWeightLrPowerText) : 2.0,
      lora_rank: lowRankRequest ? params.lora_rank : undefined,
      lora_alpha: lowRankRequest ? params.lora_alpha : undefined,
      lora_dtype: lowRankRequest ? params.lora_dtype : undefined,
      // ReLoRA merges only ordinary LoRA branches.
      adapter_algorithm: (adapterTraining || controlTextRecipe) ? params.adapter_algorithm : undefined,
      // Preserve the saved branch recipe on edit and resume.
      weight_decompose: lowRankRequest
        ? params.weight_decompose : undefined,
      adapter_config: lowRankRequest
        ? params.adapter_config : undefined,
      ...(trainingMethod === "relora" ? {
        relora_merge_every: params.relora_merge_every,
        relora_merge_unit: params.relora_merge_unit,
        restart_warmup_steps: params.restart_warmup_steps,
        optimizer_reset_strategy: params.optimizer_reset_strategy,
        optimizer_pruning_ratio: params.optimizer_pruning_ratio,
      } : {}),
      resume_from_checkpoint: params.resume_from_checkpoint || undefined,
      // Without bucketing only one area ceiling is meaningful. Normalize old
      // presets here too, even before the UI normalization effect has rendered.
      base_resolutions: !params.enable_bucketing && (params.base_resolutions?.length ?? 0) > 1
        ? [Math.max(...params.base_resolutions!)]
        : params.base_resolutions,
      bucket_strategy: params.enable_bucketing ? params.bucket_strategy : undefined,
      multi_resolution_mode: params.enable_bucketing ? params.multi_resolution_mode : undefined,
      // Epoch-dynamic crop augmentation (SDXL only; requires bucketing)
      crop_augment_enable: params.enable_bucketing && (isSDXLModel(baseModelPath) || isIris3BModel || isMossImageModel) ? params.crop_augment_enable : false,
      crop_smaller_scale_range: cropSettings?.crop_smaller_scale_range ?? params.crop_smaller_scale_range,
      unet_lr: parseComponentLearningRate(localUnetLrText),
      text_encoder_lr: parseComponentLearningRate(localTextEncoderLrText),
      text_encoder_1_lr: parseComponentLearningRate(localTextEncoder1LrText),
      text_encoder_2_lr: parseComponentLearningRate(localTextEncoder2LrText),
      image_encoder_lr: parseComponentLearningRate(localImageEncoderLrText),
      use_reference_images: isSDOrSDXLModel(baseModelPath)
        ? !!params.vision_encoder_path
        : params.use_reference_images,
      vision_encoder_path: (isSDOrSDXLModel(baseModelPath) || isMossImageModel)
        ? params.vision_encoder_path || null
        : null,
      train_vision_encoder: (isSDOrSDXLModel(baseModelPath) || isMossImageModel)
        ? params.train_vision_encoder
        : false,
      vision_encoder_lr: parseComponentLearningRate(localVisionEncoderLrText),
      gradient_routing_ve: (isSDOrSDXLModel(baseModelPath) || isMossImageModel)
        ? params.gradient_routing_ve
        : false,
      timestep_sampling: {
        distribution: timestepDistribution,
        min_timestep: timestepMin,
        max_timestep: timestepMax,
        ...(timestepDistribution === "logit_normal" || timestepDistribution === "lognormal" || timestepDistribution === "normal" ? {
          mean: timestepMean,
          std: timestepStd,
        } : {}),
        ...(timestepDistribution === "beta" ? {
          alpha: timestepAlpha,
          beta: timestepBeta,
        } : {}),
        morph: {
          enabled: morphEnabled,
          steps: morphSteps,
          curve: morphCurve,
          interpolation: morphInterpolation,
          // Resolved server-side from the config this update replaces; an
          // in-flight morph in the resumed checkpoint outranks both.
          from: null,
        },
        adaptive: {
          mode: adaptiveMode,
          warmup_updates: adaptiveWarmup,
          control_interval: adaptiveInterval,
          bins: adaptiveBins,
          log_snr_min: adaptiveLogSnrMin,
          log_snr_max: adaptiveLogSnrMax,
          coverage_floor: adaptiveCoverageFloor,
          max_density_ratio: adaptiveMaxRatio,
          controller_gain: adaptiveGain,
          morph_updates: adaptiveMorphUpdates,
          cooldown_updates: adaptiveCooldown,
          min_observations: adaptiveMinObservations,
          auto_observe_controls: adaptiveAutoControls,
          auto_min_bin_observations: adaptiveAutoMinBinObservations,
          auto_min_bin_probability: adaptiveAutoMinBinProbability,
        },
      },
      regularization_type: regularizationType === "none" ? null : regularizationType,
      controlnet_type: trainingMethod === "controlnet" ? params.controlnet_type : undefined,
      controlnet_pretrained_path: trainingMethod === "controlnet" && params.controlnet_pretrained_path ? params.controlnet_pretrained_path : undefined,
      controlnet_init_from_unet: trainingMethod === "controlnet" ? params.controlnet_init_from_unet : undefined,
      lllite_conditioning_channels: trainingMethod === "controlnet" && params.controlnet_type === "lllite" ? params.lllite_conditioning_channels : undefined,
      lllite_rank: trainingMethod === "controlnet" && params.controlnet_type === "lllite" ? params.lllite_rank : undefined,
      condition_preprocessors: trainingMethod === "controlnet" && (params.condition_preprocessors?.length ?? 0) > 0 ? params.condition_preprocessors : undefined,
      condition_cache_mode: trainingMethod === "controlnet" && (params.condition_preprocessors?.length ?? 0) > 0 ? params.condition_cache_mode : undefined,
      conditioning_mode: trainingMethod === "controlnet" ? params.conditioning_mode : undefined,
      outpaint_crop_min_area: trainingMethod === "controlnet" && params.conditioning_mode === "outpaint" ? params.outpaint_crop_min_area : undefined,
      outpaint_crop_max_area: trainingMethod === "controlnet" && params.conditioning_mode === "outpaint" ? params.outpaint_crop_max_area : undefined,
      outpaint_edge_anchor_prob: trainingMethod === "controlnet" && params.conditioning_mode === "outpaint" ? params.outpaint_edge_anchor_prob : undefined,
      outpaint_corner_anchor_prob: trainingMethod === "controlnet" && params.conditioning_mode === "outpaint" ? params.outpaint_corner_anchor_prob : undefined,
      outpaint_mask_channel: trainingMethod === "controlnet" && params.conditioning_mode === "outpaint" ? params.outpaint_mask_channel : undefined,
      outpaint_known_loss_weight: trainingMethod === "controlnet" && params.conditioning_mode === "outpaint" ? params.outpaint_known_loss_weight : undefined,
      outpaint_seam_loss_boost: trainingMethod === "controlnet" && params.conditioning_mode === "outpaint" ? params.outpaint_seam_loss_boost : undefined,
      outpaint_seam_ring_width: trainingMethod === "controlnet" && params.conditioning_mode === "outpaint" ? params.outpaint_seam_ring_width : undefined,
      outpaint_seam_grad_lambda: trainingMethod === "controlnet" && params.conditioning_mode === "outpaint" ? params.outpaint_seam_grad_lambda : undefined,
      outpaint_edge_feather_min_px: trainingMethod === "controlnet" && params.conditioning_mode === "outpaint" ? params.outpaint_edge_feather_min_px : undefined,
      outpaint_edge_feather_max_px: trainingMethod === "controlnet" && params.conditioning_mode === "outpaint" ? params.outpaint_edge_feather_max_px : undefined,
      outpaint_loss_normalize: trainingMethod === "controlnet" && params.conditioning_mode === "outpaint" ? params.outpaint_loss_normalize : undefined,
      rescan_before_training: rescanBeforeTraining,
      priority_training: priorityEnabled && priorityText.trim() ? {
        entries: priorityText.trim().split("\n").map(line => line.trim()).filter(Boolean),
        multiplier: priorityMultiplier,
      } : undefined,
    };
  }, [
    // Core: entire params object (single source of truth for ~90 fields)
    params, trainingDefaults, showAnimaFullFrameMix,
    // Non-params form state
    datasetConfigs, runName, trainingMethod, baseModelPath, availableModels,
    lowRankRequest, adapterTraining, controlTextRecipe,
    textEncoderTrainingUnsupported, guidanceLossUnsupported, cfgUncondDropDefaultRate, useEpochs,
    // Local text states (numeric-input helpers; written on blur but read here)
    localLrText,
    localBeta1Text, localBeta2Text, localEpsilonText, localWeightDecayText,
    localScheduleFreeRText, localScheduleFreeWeightLrPowerText,
    localUnetLrText, localTextEncoderLrText, localTextEncoder1LrText,
    localTextEncoder2LrText, localImageEncoderLrText, localVisionEncoderLrText,
    // Derived-UI states that feed back into timestep_sampling / priority_training
    timestepDistribution, timestepMin, timestepMax, timestepMean,
    timestepStd, timestepAlpha, timestepBeta,
    morphEnabled, morphSteps, morphCurve, morphInterpolation,
    adaptiveMode, adaptiveWarmup, adaptiveInterval, adaptiveBins,
    adaptiveLogSnrMin, adaptiveLogSnrMax, adaptiveCoverageFloor,
    adaptiveMaxRatio, adaptiveGain, adaptiveMorphUpdates, adaptiveCooldown,
    adaptiveMinObservations, adaptiveAutoControls,
    adaptiveAutoMinBinObservations, adaptiveAutoMinBinProbability,
    priorityEnabled, priorityText, priorityMultiplier,
  ]);

  /**
   * Apply an incoming params dict (from get_training_run_params API) to all state.
   * Used by loadTrainingRunParams() for Edit Config restoration.
   *
   * Strategy:
   *   1. Merge known top-level TrainingRunCreateRequest fields into `params`
   *      via a single setParams call (one render).
   *   2. Sync local text states for numeric inputs (scientific notation).
   *   3. Restore UI-only states (runName, baseModelPath, trainingMethod,
   *      datasetConfigs, useEpochs, timestep_sampling breakdown,
   *      priority_training breakdown).
   */
  const applyParamsToState = useCallback((incoming: any) => {
    for (const key of ANIMA_FUSION_KEYS) {
      if (incoming[key] !== undefined) animaFusionExplicitRef.current.add(key);
    }
    if (incoming.base_model_path !== undefined && incoming.training_method !== undefined) {
      restoredRecipeRef.current = incoming;
    }
    if (incoming.sample_steps !== undefined || incoming.sample_cfg_scale !== undefined) {
      sampleDefaultsExplicitlySetRef.current = true;
    }
    if (incoming.run_name) setRunName(incoming.run_name);
    if (incoming.base_model_path !== undefined) {
      const bmp = incoming.base_model_path || "";
      lastGuidanceLossModelRef.current = bmp;
      lastBundleVaeModelRef.current = bmp;
      lastTimestepModelRef.current = bmp;
      setBaseModelPath(bmp);
      // Reflect a from-scratch MiniT2I sentinel back into the checkbox/selectors.
      if (bmp.startsWith("scratch:minit2i:")) {
        const parts = bmp.slice("scratch:minit2i:".length).split(":");
        if (parts[0]) setScratchVariant(parts[0]);
        setScratchVaeType(parts[1] || "none");
        setFromScratchMiniT2I(true);
      } else {
        setFromScratchMiniT2I(false);
      }
    }
    // "vae_decoder" runs are edited by VaeTrainingConfig, not by this form, so
    // never adopt that method here (it would be submitted as a diffusion run).
    if (incoming.training_method && incoming.training_method !== "vae_decoder") {
      setTrainingMethod(incoming.training_method);
    }
    if (incoming.dataset_configs) setDatasetConfigs(incoming.dataset_configs);

    // Exclusive steps/epochs radio state
    if (incoming.total_steps !== undefined && incoming.total_steps !== null) setUseEpochs(false);
    if (incoming.epochs !== undefined && incoming.epochs !== null) setUseEpochs(true);

    // --- Fields that require local text sync (numeric-input helpers) ---
    // null means the box was empty and must be CLEARED: submit reads the text
    // state, so leaving the previous value there would silently train with it.
    if (incoming.learning_rate !== undefined && incoming.learning_rate !== null) {
      setLocalLrText(incoming.learning_rate.toString());
    }
    if (incoming.optimizer_beta1 !== undefined) {
      setLocalBeta1Text(incoming.optimizer_beta1 != null ? String(incoming.optimizer_beta1) : "");
    }
    if (incoming.optimizer_beta2 !== undefined) {
      setLocalBeta2Text(incoming.optimizer_beta2 != null ? String(incoming.optimizer_beta2) : "");
    }
    if (incoming.optimizer_epsilon !== undefined) {
      setLocalEpsilonText(incoming.optimizer_epsilon != null ? String(incoming.optimizer_epsilon) : "");
    }
    if (incoming.optimizer_weight_decay !== undefined) {
      setLocalWeightDecayText(incoming.optimizer_weight_decay != null ? String(incoming.optimizer_weight_decay) : "");
    }
    if (incoming.optimizer_schedule_free_r !== undefined) {
      setLocalScheduleFreeRText(incoming.optimizer_schedule_free_r.toString());
    }
    if (incoming.optimizer_schedule_free_weight_lr_power !== undefined) {
      setLocalScheduleFreeWeightLrPowerText(incoming.optimizer_schedule_free_weight_lr_power.toString());
    }
    if (incoming.unet_lr !== undefined) {
      setLocalUnetLrText(incoming.unet_lr != null ? String(incoming.unet_lr) : "");
    }
    if (incoming.text_encoder_lr !== undefined) {
      setLocalTextEncoderLrText(incoming.text_encoder_lr != null ? String(incoming.text_encoder_lr) : "");
    }
    if (incoming.text_encoder_1_lr !== undefined) {
      setLocalTextEncoder1LrText(incoming.text_encoder_1_lr != null ? String(incoming.text_encoder_1_lr) : "");
    }
    if (incoming.text_encoder_2_lr !== undefined) {
      setLocalTextEncoder2LrText(incoming.text_encoder_2_lr != null ? String(incoming.text_encoder_2_lr) : "");
    }
    if (incoming.image_encoder_lr !== undefined) {
      setLocalImageEncoderLrText(incoming.image_encoder_lr != null ? String(incoming.image_encoder_lr) : "");
    }
    if (incoming.vision_encoder_lr !== undefined) {
      setLocalVisionEncoderLrText(incoming.vision_encoder_lr != null ? String(incoming.vision_encoder_lr) : "");
    }

    if (incoming.timestep_sampling) {
      // Mark this synchronously: the model-default effect can run after the
      // restore timer clears restoringFromYAMLRef.
      if (incoming.base_model_path) {
        lastTimestepModelRef.current = incoming.base_model_path;
      }
      const ts = incoming.timestep_sampling;
      if (ts.distribution !== undefined) setTimestepDistribution(ts.distribution);
      if (ts.min_timestep !== undefined) setTimestepMin(ts.min_timestep);
      if (ts.max_timestep !== undefined) setTimestepMax(ts.max_timestep);
      if (ts.mean !== undefined) setTimestepMean(ts.mean);
      if (ts.std !== undefined) setTimestepStd(ts.std);
      if (ts.alpha !== undefined) setTimestepAlpha(ts.alpha);
      if (ts.beta !== undefined) setTimestepBeta(ts.beta);
      const morph = ts.morph;
      if (morph) {
        if (morph.enabled !== undefined) setMorphEnabled(!!morph.enabled);
        if (morph.steps !== undefined) setMorphSteps(morph.steps);
        if (morph.curve !== undefined) setMorphCurve(morph.curve);
        if (morph.interpolation !== undefined) setMorphInterpolation(morph.interpolation);
      }
      const adaptive = ts.adaptive;
      if (adaptive) {
        if (adaptive.mode !== undefined) setAdaptiveMode(adaptive.mode);
        if (adaptive.warmup_updates !== undefined) setAdaptiveWarmup(adaptive.warmup_updates);
        if (adaptive.control_interval !== undefined) setAdaptiveInterval(adaptive.control_interval);
        if (adaptive.bins !== undefined) setAdaptiveBins(adaptive.bins);
        if (adaptive.log_snr_min !== undefined) setAdaptiveLogSnrMin(adaptive.log_snr_min);
        if (adaptive.log_snr_max !== undefined) setAdaptiveLogSnrMax(adaptive.log_snr_max);
        if (adaptive.coverage_floor !== undefined) setAdaptiveCoverageFloor(adaptive.coverage_floor);
        if (adaptive.max_density_ratio !== undefined) setAdaptiveMaxRatio(adaptive.max_density_ratio);
        if (adaptive.controller_gain !== undefined) setAdaptiveGain(adaptive.controller_gain);
        if (adaptive.morph_updates !== undefined) setAdaptiveMorphUpdates(adaptive.morph_updates);
        if (adaptive.cooldown_updates !== undefined) setAdaptiveCooldown(adaptive.cooldown_updates);
        if (adaptive.min_observations !== undefined) setAdaptiveMinObservations(adaptive.min_observations);
        if (adaptive.auto_observe_controls !== undefined) setAdaptiveAutoControls(adaptive.auto_observe_controls);
        if (adaptive.auto_min_bin_observations !== undefined) setAdaptiveAutoMinBinObservations(adaptive.auto_min_bin_observations);
        if (adaptive.auto_min_bin_probability !== undefined) setAdaptiveAutoMinBinProbability(adaptive.auto_min_bin_probability);
      }
    }

    if (incoming.priority_training) {
      setPriorityEnabled(true);
      const entries = incoming.priority_training.entries || [];
      setPriorityText(entries.map((e: any) => {
        if (typeof e === "string") return e;
        if (e && typeof e.caption_contains === "string") return `caption:${e.caption_contains}`;
        if (e && Array.isArray(e.tags)) return e.tags.join(", ");
        return JSON.stringify(e);
      }).join("\n"));
      setPriorityMultiplier(incoming.priority_training.multiplier || 1);
    }
    if (incoming.concept_batch_order) {
      setConceptAliasText(JSON.stringify(incoming.concept_batch_order.caption_aliases || {}, null, 2));
      setConceptIncludeText((incoming.concept_batch_order.include || []).join(", "));
      setConceptExcludeText((incoming.concept_batch_order.exclude || []).join(", "));
    }

    const patch: Partial<TrainingRunCreateRequest> = {};
    for (const key of PARAM_KEYS) {
      if (incoming[key] !== undefined) {
        (patch as any)[key] = incoming[key];
      }
    }
    // Fields with custom coercion rules
    if (incoming.vae_swap_source !== undefined || incoming.sdxl_vae_type !== undefined) {
      const legacy = String(incoming.sdxl_vae_type || "").trim().toLowerCase();
      patch.vae_swap_source = incoming.vae_swap_source?.trim()
        || (!["", "none", "sdxl"].includes(legacy) ? `registry:${legacy}` : "");
      patch.sdxl_vae_type = "none";
    }
    if (incoming.regularization_type !== undefined) {
      patch.regularization_type = incoming.regularization_type || "none";
    }
    if (incoming.vision_encoder_path !== undefined) {
      patch.vision_encoder_path = incoming.vision_encoder_path || "";
    }
    if (incoming.controlnet_pretrained_path !== undefined && incoming.controlnet_pretrained_path !== null) {
      patch.controlnet_pretrained_path = incoming.controlnet_pretrained_path;
    }
    if (incoming.condition_preprocessors !== undefined && incoming.condition_preprocessors !== null) {
      patch.condition_preprocessors = incoming.condition_preprocessors;
    }
    if (incoming.base_resolutions !== undefined) {
      patch.base_resolutions = incoming.base_resolutions === null ? [1024] : incoming.base_resolutions;
    }
    // Migrate configs written before latent_encoding_mode became authoritative.
    // cache_latents_to_disk is no longer a request field, so it is read off the
    // untyped payload — an old preset can still carry it.
    if (incoming.latent_encoding_mode === undefined &&
        (incoming as Record<string, unknown>).cache_latents_to_disk === true) {
      patch.latent_encoding_mode = "pre_encoded_cache";
    }
    if (Array.isArray(incoming.sample_prompts)) {
      patch.sample_prompts = incoming.sample_prompts;
    } else {
      delete patch.sample_prompts;
    }

    setParams(prev => ({ ...prev, ...patch }));
  }, []);

  // Load training run parameters for edit mode
  // Copy settings from an existing run into THIS new run (does not set editRunId,
  // so submit still creates a new run). Reuses the edit-mode restore path; the run
  // name is cleared so the user names the new run (avoids a duplicate-name error).
  const handleCopyFromRun = useCallback(async (runId: number) => {
    if (!runId) return;
    setCopyingFromRun(true);
    try {
      const params = await getTrainingRunParams(runId);
      dtypeExplicitlySetRef.current = true;
      restoringFromYAMLRef.current = true;
      applyParamsToState(params);
      setRunName("");  // new run needs its own name
      setTimeout(() => { restoringFromYAMLRef.current = false; }, 0);
    } catch (err: any) {
      restoringFromYAMLRef.current = false;
      console.error("[TrainingConfig] Failed to copy settings from run:", err);
      setError(err?.response?.data?.detail || "Failed to copy settings from run");
    } finally {
      setCopyingFromRun(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [applyParamsToState]);

  const loadTrainingRunParams = useCallback(async (runId: number) => {
    const startTime = performance.now();
    console.log(`[TrainingConfig] Loading parameters for training run ${runId}...`);

    // Mark dtype as explicitly set before loading params
    // This prevents baseModelPath useEffect from overriding YAML values
    dtypeExplicitlySetRef.current = true;
    // Mark as restoring from YAML to prevent optimizer useEffect from overwriting
    // restored optimizer hyperparameters with optimizer defaults
    restoringFromYAMLRef.current = true;

    try {
      const apiStartTime = performance.now();
      const params = await getTrainingRunParams(runId);
      console.log(`[TrainingConfig] API call took ${performance.now() - apiStartTime}ms`);
      console.log(`[TrainingConfig] Received parameters:`, params);

      // Populate all form fields from loaded parameters
      setRunName(params.run_name || "");
      applyParamsToState(params);
      setRestoredEditRunId(runId);

      console.log(`[TrainingConfig] Successfully loaded all parameters for training run ${runId}`);
      console.log(`[TrainingConfig] Sample prompts restored:`, params.sample_prompts);
      console.log(`[TrainingConfig] MNT mode restored:`, params.multi_noise_mode);
      console.log(`[TrainingConfig] sample_every restored:`, params.sample_every);
      console.log(`[TrainingConfig] Total loadTrainingRunParams time: ${performance.now() - startTime}ms`);

      // Reset restoringFromYAMLRef after effects have fired
      // (setTimeout defers to after React's useEffect flush)
      setTimeout(() => { restoringFromYAMLRef.current = false; }, 0);
    } catch (err: any) {
      console.error("[TrainingConfig] Failed to load training run parameters:", err);
      console.error("[TrainingConfig] Error details:", err.response?.data);
      console.error("[TrainingConfig] Error message:", err.message);
      setError(`Failed to load training run parameters: ${err.response?.data?.detail || err.message}`);
      restoringFromYAMLRef.current = false;
    } finally {
      // dtypeExplicitlySetRef stays true - we don't reset it
      // This ensures dtype settings are never overwritten by baseModelPath changes
    }
  }, [applyParamsToState]);

  useEffect(() => {
    // If in edit mode, load YAML parameters first (fast)
    // Guard: only restore once per editRunId (prevents StrictMode double-invoke
    // from triggering a second async fetch that would overwrite user edits).
    if (editRunId && loadedEditRunIdRef.current !== editRunId) {
      loadedEditRunIdRef.current = editRunId;
      loadTrainingRunParams(editRunId);
    }

    // Then load datasets/models/etc (slow)
    loadDatasets();
    loadModels();
    loadSamplers();
    loadScheduleTypes();
    loadPresets();
    loadControlNets();
    // New-run mode: load the run list for the "copy settings from" selector.
    if (!editRunId) {
      listTrainingRuns()
        // VAE decoder runs have a different config shape (process.vae) that this
        // form cannot represent, so they are not offered as copy sources.
        .then((res) => setCopySourceRuns((res.runs || []).filter((r) => r.training_method !== "vae_decoder")))
        .catch((err) => console.error("[TrainingConfig] Failed to list runs for copy:", err));
    }
  }, [editRunId, loadTrainingRunParams]);

  useEffect(() => {
    if (getModelArchitecture(baseModelPath) !== "iris_3b" || !schemaTrainingDefaults
      || dtypeExplicitlySetRef.current) return;
    setParams(prev => ({
      ...prev,
      weight_dtype: schemaTrainingDefaults.weight_dtype,
      training_dtype: schemaTrainingDefaults.training_dtype,
      output_dtype: schemaTrainingDefaults.output_dtype,
      vae_dtype: schemaTrainingDefaults.vae_dtype,
      mixed_precision: schemaTrainingDefaults.mixed_precision,
    }));
  }, [baseModelPath, schemaTrainingDefaults]);

  // Auto-configure precision settings when model changes (only if not explicitly set)
  useEffect(() => {
    if (!baseModelPath) return;

    // Skip if dtype was explicitly set (from YAML load or user change)
    if (dtypeExplicitlySetRef.current) return;

    const arch = getModelArchitecture(baseModelPath);
    if (arch === "iris_3b") return;

    // SenseNova: the flag selects the second 294-Linear MoT half, so a `true`
    // carried over from another architecture turns the run into the both-half
    // configuration (32.66 GiB VRAM, up to 61.67 GiB host) without anyone
    // choosing it. Starting value only — checking the box is offered, and the
    // advisory next to it says what it costs. Same one line as Z-Image below,
    // and the same value as TRAINING_DEFAULTS["train_text_encoder"].
    if (arch === "sensenova") {
      updateParam("train_text_encoder", false);
    }

    // Dtype presets based on architecture:
    // - SD1.5/SDXL: VAE=fp16, weight=fp32, training=fp16, save=fp16
    // - Z-Image/FLUX.2: VAE=fp32, weight=bf16, training=bf16, save=bf16
    if (arch === "zimage" || arch === "flux2") {
      // Z-Image/FLUX.2: bf16 for weights/training/output, fp32 for VAE
      updateParam("weight_dtype", "bf16");
      updateParam("training_dtype", "bf16");
      updateParam("output_dtype", "bf16");
      updateParam("vae_dtype", "fp32");
      // Z-Image LoRA injects no TE layers, so default it off there. FLUX.2 and
      // Z-Image Full FT both implement TE training; the capability table gates
      // the control, this only picks a starting value.
      if (arch === "zimage") {
        updateParam("train_text_encoder", false);
      }
    } else if (
      arch === "anima" || arch === "lens" || arch === "ideogram4" ||
      arch === "minit2i" || arch === "krea2" || arch === "ltx2" || arch === "acestep" ||
      arch === "minimax_h3" || arch === "yue2"
    ) {
      // Other bf16-native DiT archs: same bf16 dtype preset as Z-Image/FLUX.2.
      // These models' weights are bfloat16, so bf16 training is the correct default
      // AND is REQUIRED for Full fine-tune -- fp16 Full-FT trains the fp16 base and
      // torch's GradScaler.unscale_ then rejects it (needs fp32 master params);
      // bf16 needs no GradScaler. (Only the dtype preset is set here; each arch keeps
      // its own text-encoder / vision-encoder trainability defaults untouched.)
      updateParam("weight_dtype", "bf16");
      updateParam("training_dtype", "bf16");
      updateParam("output_dtype", "bf16");
      updateParam("vae_dtype", "fp32");
    } else {
      // SD1.5/SDXL: fp32 for weights, fp16 for training/output/VAE
      updateParam("weight_dtype", "fp32");
      updateParam("training_dtype", "fp16");
      updateParam("output_dtype", "fp16");
      updateParam("vae_dtype", "fp16");
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [baseModelPath]);

  // Apply the per-architecture default timestep_sampling when the base model changes
  // (e.g. MiniT2I -> logit_normal(-0.8,0.8), most others -> uniform). The per-arch map
  // is fetched once from the backend (param_defaults SSOT). Applied exactly once per
  // model so user edits afterward persist; skipped during YAML/edit restore so a loaded
  // run's own timestep config is preserved (the restored model is recorded so a later
  // defaults-map load does not overwrite it).
  useEffect(() => {
    if (!baseModelPath) return;
    if (restoringFromYAMLRef.current) { lastTimestepModelRef.current = baseModelPath; return; }
    if (!timestepDefaultsByArch) return;
    if (lastTimestepModelRef.current === baseModelPath) return;  // already applied for this model
    const arch = getModelArchitecture(baseModelPath);
    const ts = (arch && timestepDefaultsByArch[arch]) || timestepDefaultsByArch["_default"];
    lastTimestepModelRef.current = baseModelPath;
    if (!ts) return;
    setTimestepDistribution((ts.distribution as string) ?? "uniform");
    setTimestepMin((ts.min_timestep as number) ?? 0.0);
    setTimestepMax((ts.max_timestep as number) ?? 1.0);
    setTimestepMean((ts.mean as number) ?? 0.0);
    setTimestepStd((ts.std as number) ?? 1.0);
    setTimestepAlpha((ts.alpha as number) ?? 2.0);
    setTimestepBeta((ts.beta as number) ?? 2.0);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [baseModelPath, timestepDefaultsByArch]);

  // Skip YAML/edit restoration so the server default does not replace explicit values.
  useEffect(() => {
    if (!baseModelPath) return;
    if (restoringFromYAMLRef.current) { lastBundleVaeModelRef.current = baseModelPath; return; }
    if (!bundleVaeDefaultsByArch) return;
    if (lastBundleVaeModelRef.current === baseModelPath) return;  // already applied for this model
    const arch = getModelArchitecture(baseModelPath);
    const def = (arch && bundleVaeDefaultsByArch[arch] !== undefined)
      ? bundleVaeDefaultsByArch[arch]
      : bundleVaeDefaultsByArch["_default"];
    lastBundleVaeModelRef.current = baseModelPath;
    if (def === undefined) return;
    updateParam("bundle_vae", !!def);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [baseModelPath, bundleVaeDefaultsByArch]);

  useEffect(() => {
    if (!baseModelPath) return;
    const modelKey = `${baseModelPath}:${sampleDefaultArch ?? ""}`;
    if (restoringFromYAMLRef.current) {
      lastSampleDefaultsModelRef.current = modelKey;
      return;
    }
    if (!trainingSampleDefaultsByArch) return;
    if (lastSampleDefaultsModelRef.current === modelKey) return;
    lastSampleDefaultsModelRef.current = modelKey;
    if (sampleDefaultsExplicitlySetRef.current) return;
    const overlay = (sampleDefaultArch && trainingSampleDefaultsByArch[sampleDefaultArch])
      || trainingSampleDefaultsByArch["_default"];
    if (!overlay) return;
    setParams(prev => ({
      ...prev,
      sample_steps: overlay.sample_steps as number,
      sample_cfg_scale: overlay.sample_cfg_scale as number,
      sample_sampler: (overlay.sample_sampler ?? trainingDefaults?.sample_sampler ?? prev.sample_sampler) as typeof prev.sample_sampler,
    }));
  }, [baseModelPath, sampleDefaultArch, trainingSampleDefaultsByArch, trainingDefaults]);

  useEffect(() => {
    if (!baseModelPath || !trainingGuidanceLossDefaultsByArch) return;
    if (restoringFromYAMLRef.current) {
      lastGuidanceLossModelRef.current = baseModelPath;
      return;
    }
    if (lastGuidanceLossModelRef.current === baseModelPath) return;
    const arch = getModelArchitecture(baseModelPath);
    if (!arch) return;
    const weight = trainingGuidanceLossDefaultsByArch[arch]
      ?? trainingGuidanceLossDefaultsByArch["_default"];
    lastGuidanceLossModelRef.current = baseModelPath;
    if (weight !== undefined) {
      setParams(prev => ({ ...prev, guidance_loss_weight: weight }));
    }
  }, [baseModelPath, trainingGuidanceLossDefaultsByArch, trainingDefaults, availableModels]);

  // Fall back to LoRA when the backend's TRAINING_UNSUPPORTED table says the
  // selected method is not offered for the selected base model (the run would
  // otherwise be rejected at submit time). `archCapabilities` is in the deps
  // because it arrives asynchronously — a model chosen before it loads must
  // still be re-checked once it does.
  useEffect(() => {
    if (preservingRestoredRecipe) return;
    if (unsupportedTrainingMethod(trainingMethod)) {
      setTrainingMethod("lora");
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [baseModelPath, trainingMethod, archCapabilities, availableModels]);

  // Same fallback for the algebra: a "loha" carried over from another base
  // model, or left behind by switching to ReLoRA or turning block swap on,
  // would be refused before the model loads.
  //
  // Both guards are load-bearing, not defensive. `adapterAlgorithmChoices`
  // narrows to ["lora"] while `availableModels` is still empty, because
  // `trainableAdapterAlgorithms` fails closed on an unresolved architecture --
  // and edit mode restores the run's YAML BEFORE that list arrives (see the
  // load order below), so without them this effect silently rewrote a restored
  // LoKr run to ordinary LoRA and the next resume died on a missing
  // `lora_down.weight`.
  useEffect(() => {
    if (restoringFromYAMLRef.current || preservingRestoredRecipe || !capabilitiesReady) return;
    if (!adapterAlgorithmChoices.includes(adapterAlgorithm)) {
      updateParam("adapter_algorithm", "lora");
    }
    if (weightDecompose && !weightDecomposeAvailable) {
      updateParam("weight_decompose", false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [adapterAlgorithmChoices, adapterAlgorithm, capabilitiesReady,
      weightDecompose, weightDecomposeAvailable]);

  // Clear the arming values of a feature this base model has no mechanism for,
  // so a value carried over from a previous model is not submitted and refused.
  // Skipped while restoring a run from YAML (that run's own config wins).
  useEffect(() => {
    if (restoringFromYAMLRef.current || preservingRestoredRecipe || !capabilitiesReady) return;
    for (const [feature,key] of [["token_routing","tread_enable"], ["stochastic_depth","block_skip_rate"], ["dit_blockskip","blockskip_enable"]] as const) {
      const inactive = trainingDefaults?.[key];
      if (params[key] && (typeof inactive === "boolean" || typeof inactive === "number")
          && trainingFeatureUnsupportedReason(archCapabilities,baseModelArch,feature,trainingMethod)) {
        updateParam(key,inactive);
      }
    }
    if (blockSwapUnsupported) {
      if (params.blocks_to_swap) updateParam("blocks_to_swap", 0);
      if (params.use_pinned_memory) updateParam("use_pinned_memory", false);
      if (params.block_swap_h2d_only) updateParam("block_swap_h2d_only", false);
    }
    if ((senseNovaBlockSwap || (isMossImageModel && !mossFrozenBlockSwapAllowed)) && params.block_swap_h2d_only) {
      updateParam("block_swap_h2d_only", false);
    }
    if ((fusedGroupsUnsupported || (baseModelArch === "iris_3b" && blocksToSwap === 0)) && params.num_optimizer_groups) {
      updateParam("num_optimizer_groups", 0);
    }
    if (referenceImagesUnsupported && params.use_reference_images) {
      updateParam("use_reference_images", false);
    }
    if (textEncoderTrainingUnsupported && params.train_text_encoder) {
      updateParam("train_text_encoder", false);
    }
    if (trainingSamplesUnsupported && params.sample_every) {
      updateParam("sample_every", 0);
    }
    if (vaeSwapUnsupported && params.vae_swap_source) {
      updateParam("vae_swap_source", "");
    }
    if (repaUnsupported && params.repa_enable) {
      updateParam("repa_enable", false);
    }
    if (motEvictionUnsupported) {
      if (params.sensenova_mot_phase_eviction) updateParam("sensenova_mot_phase_eviction", false);
      if (params.sensenova_four_phase_eviction) updateParam("sensenova_four_phase_eviction", false);
      if (params.sensenova_mot_pageable_staging) updateParam("sensenova_mot_pageable_staging", false);
      if (params.sensenova_mot_overlap_transfer) updateParam("sensenova_mot_overlap_transfer", false);
    }
    // Refused before the model loads without MoT Phase Eviction, same reason
    // as the shared window below.
    if (params.sensenova_mot_pageable_staging && !params.sensenova_mot_phase_eviction) {
      updateParam("sensenova_mot_pageable_staging", false);
    }
    if (params.sensenova_mot_overlap_transfer && !params.sensenova_mot_phase_eviction) {
      updateParam("sensenova_mot_overlap_transfer", false);
    }
    // Also refused as a PAIR: an async copy against pageable host memory is
    // bounce-buffered and effectively host-synchronous. Pageable wins here
    // because it is the one that answers a hard host-RAM limit.
    if (params.sensenova_mot_overlap_transfer && params.sensenova_mot_pageable_staging) {
      updateParam("sensenova_mot_overlap_transfer", false);
    }
    // Not a preference: the split is refused before the model loads once any of
    // its three preconditions stops holding, so leaving it set submits a run the
    // backend rejects.
    if (fourPhaseBlockedReason && params.sensenova_four_phase_eviction) {
      updateParam("sensenova_four_phase_eviction", false);
    }
    // The shared window is refused without the split it shares, same reason.
    if (params.sensenova_four_phase_shared_prefix
        && (motEvictionUnsupported || fourPhaseBlockedReason
            || !params.sensenova_four_phase_eviction)) {
      updateParam("sensenova_four_phase_shared_prefix", false);
    }
    // The two eviction params and the two branch flags are dependencies as
    // well as reads: a preset or a
    // copy-from-run writes them without touching arch or method, and
    // `fourPhaseBlockedReason` does not move when only the split itself is
    // written — so an identity-keyed list would park it true inside a control
    // that is not even rendered. Same trap the value-keyed effect below names.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [baseModelPath, trainingMethod, archCapabilities, availableModels,
      blockSwapUnsupported, fusedGroupsUnsupported, referenceImagesUnsupported,
      textEncoderTrainingUnsupported, trainingSamplesUnsupported,
      vaeSwapUnsupported, motEvictionUnsupported, fourPhaseBlockedReason,
      params.sensenova_four_phase_eviction, params.sensenova_mot_phase_eviction,
      params.sensenova_four_phase_shared_prefix, params.sensenova_mot_pageable_staging,
      params.sensenova_mot_overlap_transfer,
      params.train_unet, params.train_text_encoder, senseNovaBlockSwap, isMossImageModel, mossFrozenBlockSwapAllowed, trainingDefaults, params.tread_enable, params.block_skip_rate, params.blockskip_enable,
      params.block_swap_h2d_only, baseModelArch, blocksToSwap, params.num_optimizer_groups]);

  // SD/SDXL and Iris use architecture-specific Vision sources.
  useEffect(() => {
    if (restoringFromYAMLRef.current || preservingRestoredRecipe || !baseModelPath) return;
    if (isMossImageModel) {
      if (visionEncoderPath && !useReferenceImages) updateParam("use_reference_images", true);
      return;
    }
    if (isIris3BModel && trainingMethod !== "full_finetune" && params.train_vision_encoder) {
      updateParam("train_vision_encoder", false);
    }
    if (isSDOrSDXLModel(baseModelPath)) {
      if (!!visionEncoderPath !== useReferenceImages) {
        updateParam("use_reference_images", !!visionEncoderPath);
      }
      return;
    }
    if (visionEncoderPath && !isIris3BModel) {
      updateParam("vision_encoder_path", "");
      updateParam("train_vision_encoder", false);
      updateParam("gradient_routing_ve", false);
      updateParam("use_reference_images", false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [baseModelPath, visionEncoderPath, useReferenceImages, trainingMethod, isIris3BModel, isMossImageModel, params.train_vision_encoder]);

  // Keep the pinned parameters at their required values, and record what was
  // replaced. Recorded rather than applied silently: the backend refuses (or
  // overwrites) either way, so the choice is between an explained adjustment
  // here and a rejection after submit — not between adjusting and honouring the
  // user's value.
  //
  // Converges on VALUE drift, not on arch/method identity. A preset, a
  // copy-from-run, or the startup `trainingDefaults` replacement writes these
  // params without touching arch or method, and an identity-keyed effect would
  // leave the violating value parked inside a control this form has disabled —
  // unreachable except by toggling the method radio. No loop: `contractAdjusted`
  // is not a dependency, and once the values match the body changes nothing.
  //
  // Skipped while restoring a run from YAML: that run's own config wins, and a
  // config that violates the contract must be seen as-is.
  useEffect(() => {
    if (restoringFromYAMLRef.current || preservingRestoredRecipe || !capabilitiesReady) return;
    const startsNewContract = pinnedForRef.current !== requiredValues;
    pinnedForRef.current = requiredValues;
    const changed = Object.entries(requiredValues)
      // `entry.values` (the full admitted set) means the current value is only
      // drift if it is outside that set; `entry.value` is then just the member
      // to fall back to.
      .filter(([param, entry]) => !((params as any)[param] == null && entry.value === ""))
      .filter(([param, entry]) => (entry.values
        ? !entry.values.includes((params as any)[param])
        : (params as any)[param] !== entry.value));
    for (const [param, entry] of changed) {
      updateParam(param as keyof TrainingRunCreateRequest, entry.value as any);
    }
    setContractAdjusted((prev) => {
      const next = startsNewContract ? {} : { ...prev };
      for (const [param] of changed) {
        next[param] = String((params as any)[param]);
      }
      const keys = Object.keys(next);
      const unchanged = keys.length === Object.keys(prev).length
        && keys.every((key) => prev[key] === next[key]);
      return unchanged ? prev : next;
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [requiredValues, params]);


  useEffect(() => {
    // Skip during YAML restoration — params are already being restored correctly
    if (restoringFromYAMLRef.current || restoredRecipeRef.current?.optimizer === optimizer) return;

    const config = OPTIMIZER_CONFIGS[optimizer];
    if (!config) return;

    if (!skipOptimizerHyperparamResetRef.current) {
      const { beta1, beta2, epsilon, weight_decay } = config.defaults;
      if (beta1 !== undefined) {
        setLocalBeta1Text(beta1);
        updateParam("optimizer_beta1", parseFloat(beta1));
      }
      if (beta2 !== undefined) {
        setLocalBeta2Text(beta2);
        updateParam("optimizer_beta2", parseFloat(beta2));
      }
      if (epsilon !== undefined) {
        setLocalEpsilonText(epsilon);
        updateParam("optimizer_epsilon", parseFloat(epsilon));
      }
      if (weight_decay !== undefined) {
        setLocalWeightDecayText(weight_decay);
        updateParam("optimizer_weight_decay", parseFloat(weight_decay));
      }
    }

    for (const key of unsupportedOptimizerFlags(optimizer)) updateParam(key, false);
  }, [params.optimizer, updateParam]);

  useEffect(() => {
    if (!schemaTrainingDefaults || restoringFromYAMLRef.current
      || restoredRecipeRef.current?.optimizer === optimizer
      || OPTIMIZER_CONFIGS[optimizer]?.supportsScheduleFree) return;
    updateParam("optimizer_schedule_free", schemaTrainingDefaults.optimizer_schedule_free);
    updateParam("optimizer_use_radam", schemaTrainingDefaults.optimizer_use_radam);
    updateParam("optimizer_schedule_free_r", schemaTrainingDefaults.optimizer_schedule_free_r);
    updateParam("optimizer_schedule_free_weight_lr_power", schemaTrainingDefaults.optimizer_schedule_free_weight_lr_power);
    setLocalScheduleFreeRText(String(schemaTrainingDefaults.optimizer_schedule_free_r ?? ""));
    setLocalScheduleFreeWeightLrPowerText(String(schemaTrainingDefaults.optimizer_schedule_free_weight_lr_power ?? ""));
  }, [optimizer, schemaTrainingDefaults, updateParam]);

  const loadDatasets = async () => {
    const startTime = performance.now();
    console.log("[TrainingConfig] loadDatasets starting...");
    try {
      const response = await listDatasets();
      console.log(`[TrainingConfig] loadDatasets API took ${performance.now() - startTime}ms`);
      setDatasets(response.datasets);

      // Only auto-select first dataset if NOT in edit mode
      // (edit mode will have already loaded datasetConfigs from YAML)
      if (!editRunId && response.datasets.length > 0) {
        const firstDatasetId = response.datasets[0].id;
        console.log(`[TrainingConfig] New run mode: auto-selecting first dataset ${firstDatasetId}`);
        setDatasetConfigs([{ dataset_id: firstDatasetId, caption_types: [], filters: {} }]);
      } else if (editRunId) {
        console.log(`[TrainingConfig] Edit mode: keeping existing datasetConfigs from YAML`);
      }
    } catch (err) {
      console.error("Failed to load datasets:", err);
    }
  };

  // Keep the base-model sentinel in sync with the from-scratch selectors. The
  // trainer parses "scratch:minit2i:<variant>:<vae_type>" and builds a random model
  // in memory (no init model on disk). From-scratch is Full Fine-tune only.
  useEffect(() => {
    if (fromScratchMiniT2I) {
      setBaseModelPath(`scratch:minit2i:${scratchVariant}:${scratchVaeType}`);
      setTrainingMethod("full_finetune");
    } else if (baseModelPath.startsWith("scratch:minit2i:")) {
      setBaseModelPath("");
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [fromScratchMiniT2I, scratchVariant, scratchVaeType]);

  const loadModels = async () => {
    const startTime = performance.now();
    console.log("[TrainingConfig] loadModels starting...");
    try {
      const response = await getModels(!!editRunId);
      console.log(`[TrainingConfig] loadModels API took ${performance.now() - startTime}ms`);
      const models = response.models || [];
      setAvailableModels(models);

      // Only auto-select first model if NOT in edit mode
      // (edit mode will have already loaded baseModelPath from YAML)
      if (!editRunId && models.length > 0) {
        console.log(`[TrainingConfig] New run mode: auto-selecting first model ${models[0].path}`);
        setBaseModelPath(models[0].path);
      } else if (editRunId) {
        console.log(`[TrainingConfig] Edit mode: keeping existing baseModelPath from YAML`);
      }
    } catch (err) {
      console.error("Failed to load models:", err);
    }
  };

  // Helper function: Load samplers from API
  const loadSamplers = async () => {
    try {
      const data = await getSamplers();
      setSamplers(data.samplers);
    } catch (error) {
      console.error("Failed to load samplers:", error);
    }
  };

  // Helper function: Load schedule types from API
  const loadScheduleTypes = async () => {
    try {
      const data = await getScheduleTypes();
      setScheduleTypes(data.schedule_types);
    } catch (error) {
      console.error("Failed to load schedule types:", error);
    }
  };

  // Helper function: Load presets from API
  const loadPresets = async () => {
    try {
      const response = await listTrainingPresets();
      setPresets(response.presets);
    } catch (error) {
      console.error("Failed to load presets:", error);
    }
  };

  // Helper function: Load available ControlNet models from API
  const loadControlNets = async () => {
    try {
      const response = await getControlNets();
      setAvailableControlNets(response.controlnets || []);
    } catch (error) {
      console.error("Failed to load ControlNet models:", error);
    }
  };

  // Helper function: Get random caption from selected datasets
  const handleRandomPrompt = async (promptIndex: number) => {
    const selectedDatasets = datasetConfigs.filter(c => c.dataset_id !== 0);
    if (selectedDatasets.length === 0) {
      setError("Please select at least one dataset first");
      return;
    }

    try {
      // Pick a random dataset from selected ones
      const randomDataset = selectedDatasets[Math.floor(Math.random() * selectedDatasets.length)];
      const response = await getRandomCaption(randomDataset.dataset_id, randomDataset.caption_types);

      const updated = [...samplePrompts];
      updated[promptIndex] = { ...updated[promptIndex], positive: response.caption };

      // Auto-populate reference/condition image if the item has reference images
      if (response.reference_images && response.reference_images.length > 0) {
        const refPath = response.reference_images[0];
        const showRefUI = (trainingMethod !== "controlnet" || isMossImageModel) && referenceConditioningEnabled;
        if (trainingMethod === "controlnet") {
          updated[promptIndex].condition_image_path = refPath;
          setConditionImagePreviews(prev => ({
            ...prev,
            [promptIndex]: `/api/serve-image?path=${encodeURIComponent(refPath)}`
          }));
        }
        if (showRefUI) {
          updated[promptIndex].reference_image_path = refPath;
          setReferenceImagePreviews(prev => ({
            ...prev,
            [promptIndex]: `/api/serve-image?path=${encodeURIComponent(refPath)}`
          }));
        }
      }

      setSamplePrompts(updated);
    } catch (err) {
      console.error("Failed to get random caption:", err);
      setError("Failed to get random caption from dataset");
    }
  };

  // Condition image handlers for per-prompt ControlNet sample generation
  const handleConditionImageUpload = async (promptIndex: number, file: File) => {
    const reader = new FileReader();
    reader.onload = async (e) => {
      const base64 = e.target?.result as string;
      if (!base64) return;
      try {
        const reference = await saveTempImage(base64);
        const updated = [...samplePrompts];
        updated[promptIndex] = { ...updated[promptIndex], condition_image_path: reference };
        setSamplePrompts(updated);
        setConditionImagePreviews(prev => ({ ...prev, [promptIndex]: base64 }));
      } catch (err) {
        console.error("Failed to save condition image:", err);
      }
    };
    reader.readAsDataURL(file);
  };

  const handleConditionImageRemove = async (promptIndex: number) => {
    const currentPath = samplePrompts[promptIndex]?.condition_image_path;
    if (currentPath) {
      await deleteTempImageRef(currentPath);
    }
    const updated = [...samplePrompts];
    updated[promptIndex] = { ...updated[promptIndex], condition_image_path: "" };
    setSamplePrompts(updated);
    setConditionImagePreviews(prev => {
      const next = { ...prev };
      delete next[promptIndex];
      return next;
    });
  };

  const handleConditionImageDrop = (promptIndex: number, e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    const files = e.dataTransfer.files;
    if (files && files.length > 0 && files[0].type.startsWith("image/")) {
      handleConditionImageUpload(promptIndex, files[0]);
    }
  };

  // Prompt edits invalidate pending uploads so an index cannot attach to another prompt.
  const handleReferenceImageUpload = async (promptIndex: number, file: File) => {
    const promptsAtStart = currentSamplePromptsRef.current;
    const token = Symbol();
    referenceUploadsRef.current.set(promptIndex, token);
    const finish = () => {
      if (referenceUploadsRef.current.get(promptIndex) === token) {
        referenceUploadsRef.current.delete(promptIndex);
      }
    };
    const active = () => referenceUploadMountedRef.current &&
      referenceUploadsRef.current.get(promptIndex) === token;
    const reader = new FileReader();
    reader.onload = async (e) => {
      const base64 = e.target?.result as string;
      try {
        if (!active()) return;
        const reference = await saveTempImage(base64);
        if (!reference.startsWith("temp_img://")) {
          throw new Error("Reference image upload did not reach server storage. Please retry.");
        }
        if (!active() || currentSamplePromptsRef.current !== promptsAtStart) {
          await deleteTempImageRef(reference);
          if (active()) setError("Sample prompts changed during upload. Please select the reference image again.");
          return;
        }
        setSamplePrompts(prev => prev === promptsAtStart
          ? prev.map((prompt, index) => index === promptIndex
            ? { ...prompt, reference_image_path: reference } : prompt)
          : prev);
        setReferenceImagePreviews(prev => ({ ...prev, [promptIndex]: base64 }));
      } catch (err) {
        if (active()) setError(err instanceof Error ? err.message : "Failed to upload reference image");
      } finally {
        finish();
      }
    };
    reader.onerror = () => {
      if (active()) setError("Failed to read reference image");
      finish();
    };
    reader.onabort = finish;
    try {
      reader.readAsDataURL(file);
    } catch (err) {
      finish();
      setError(err instanceof Error ? err.message : "Failed to read reference image");
    }
  };

  const handleReferenceImageRemove = async (promptIndex: number) => {
    referenceUploadsRef.current.delete(promptIndex);
    const currentPath = samplePrompts[promptIndex]?.reference_image_path;
    setSamplePrompts(prev => prev.map((prompt, index) => index === promptIndex
      ? { ...prompt, reference_image_path: "" } : prompt));
    setReferenceImagePreviews(prev => {
      const next = { ...prev };
      delete next[promptIndex];
      return next;
    });
    if (currentPath) await deleteTempImageRef(currentPath);
  };

  // Apply reference image dimensions (floor to multiple of 8) to sample width/height
  const applyRefImageSize = () => {
    const firstIndex = samplePrompts.findIndex((_, i) => referenceImagePreviews[i]);
    if (firstIndex === -1) return;
    const url = referenceImagePreviews[firstIndex];
    const img = new Image();
    img.onload = () => {
      updateParam("sample_width", Math.floor(img.naturalWidth / 8) * 8);
      updateParam("sample_height", Math.floor(img.naturalHeight / 8) * 8);
    };
    img.src = url;
  };

  const handleReferenceImageDrop = (promptIndex: number, e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    const files = e.dataTransfer.files;
    if (files && files.length > 0 && files[0].type.startsWith("image/")) {
      handleReferenceImageUpload(promptIndex, files[0]);
    }
  };

  useEffect(() => {
    samplePrompts.forEach(async (prompt, index) => {
      if (prompt.condition_image_path && !conditionImagePreviews[index]) {
        try {
          if (prompt.condition_image_path.startsWith("temp_img://")) {
            const dataUrl = await loadTempImage(prompt.condition_image_path);
            if (dataUrl) {
              setConditionImagePreviews(prev => ({ ...prev, [index]: dataUrl }));
            }
          } else {
            setConditionImagePreviews(prev => ({
              ...prev,
              [index]: `/api/serve-image?path=${encodeURIComponent(prompt.condition_image_path!)}`
            }));
          }
        } catch {
          // Ignore load errors for previews
        }
      }
      if (prompt.reference_image_path && !referenceImagePreviews[index]) {
        try {
          if (prompt.reference_image_path.startsWith("temp_img://")) {
            const dataUrl = await loadTempImage(prompt.reference_image_path);
            if (dataUrl) {
              setReferenceImagePreviews(prev => ({ ...prev, [index]: dataUrl }));
            }
          } else {
            setReferenceImagePreviews(prev => ({
              ...prev,
              [index]: `/api/serve-image?path=${encodeURIComponent(prompt.reference_image_path!)}`
            }));
          }
        } catch {
          // Ignore load errors for previews
        }
      }
    });
  }, [samplePrompts]);

  // Helper function: Import params from txt2img panel
  const handleImportFromGeneration = () => {
    // Try to read from localStorage where generation panels store their params
    try {
      const txt2imgParams = localStorage.getItem("txt2img_params");
      if (txt2imgParams) {
        const params = JSON.parse(txt2imgParams);
        if (params.prompt) {
          const updated = [...samplePrompts];
          updated[0].positive = params.prompt;
          updated[0].negative = params.negative_prompt || "";
          setSamplePrompts(updated);
        }
        if (params.width) updateParam("sample_width", params.width);
        if (params.height) updateParam("sample_height", params.height);
        if (params.steps) {
          sampleDefaultsExplicitlySetRef.current = true;
          updateParam("sample_steps", params.steps);
        }
        if (params.cfg_scale !== undefined && params.cfg_scale !== null) {
          sampleDefaultsExplicitlySetRef.current = true;
          updateParam("sample_cfg_scale", params.cfg_scale);
        }
        if (params.sampler) updateParam("sample_sampler", params.sampler);
        if (params.schedule_type) updateParam("sample_schedule_type", params.schedule_type);
        if (params.cfg_schedule_type !== undefined) updateParam("sample_cfg_schedule_type", params.cfg_schedule_type);
        if (params.cfg_schedule_min !== undefined) updateParam("sample_cfg_schedule_min", params.cfg_schedule_min);
        if (params.cfg_schedule_max !== undefined) updateParam("sample_cfg_schedule_max", params.cfg_schedule_max);
        if (params.cfg_schedule_power !== undefined) updateParam("sample_cfg_schedule_power", params.cfg_schedule_power);
        if (params.cfg_rescale_snr_alpha !== undefined) updateParam("sample_cfg_rescale_snr_alpha", params.cfg_rescale_snr_alpha);
        if (params.cfg_initial_update_enabled !== undefined) updateParam("sample_cfg_initial_update_enabled", params.cfg_initial_update_enabled);
        if (params.cfg_initial_update_max_rms !== undefined) updateParam("sample_cfg_initial_update_max_rms", params.cfg_initial_update_max_rms);
        if (params.cfg_initial_update_sigma_min !== undefined) updateParam("sample_cfg_initial_update_sigma_min", params.cfg_initial_update_sigma_min);
        if (params.cfg_guidance_interval_enabled !== undefined) updateParam("sample_cfg_guidance_interval_enabled", params.cfg_guidance_interval_enabled);
        if (params.cfg_guidance_interval_sigma_max !== undefined) updateParam("sample_cfg_guidance_interval_sigma_max", params.cfg_guidance_interval_sigma_max);
        if (params.dynamic_threshold_percentile !== undefined) updateParam("sample_dynamic_threshold_percentile", params.dynamic_threshold_percentile);
        if (params.dynamic_threshold_mimic_scale !== undefined) updateParam("sample_dynamic_threshold_mimic_scale", params.dynamic_threshold_mimic_scale);
        if (params.nag_enable !== undefined) updateParam("sample_nag_enable", params.nag_enable);
        if (params.nag_scale !== undefined) updateParam("sample_nag_scale", params.nag_scale);
        if (params.nag_tau !== undefined) updateParam("sample_nag_tau", params.nag_tau);
        if (params.nag_alpha !== undefined) updateParam("sample_nag_alpha", params.nag_alpha);
        if (params.nag_sigma_end !== undefined) updateParam("sample_nag_sigma_end", params.nag_sigma_end);
        if (params.nag_negative_prompt !== undefined) updateParam("sample_nag_negative_prompt", params.nag_negative_prompt);
        if (params.seed !== undefined) updateParam("sample_seed", params.seed);
      }
    } catch (err) {
      console.error("Failed to import from generation panel:", err);
    }
  };

  // Derived rather than listed: the hand-written mapping this replaced drifted
  // every time a parameter was added, and 132 of them had silently stopped
  // round-tripping. See the module header for the rule.
  //
  // Inherits getRequestData()'s method gates, so a preset saved under one
  // training_method carries none of another method's fields (no lora_*/
  // adapter_* under full_finetune, no controlnet_*/outpaint_* under lora).
  // Inert, because a preset restores its own training_method.
  const getCurrentConfig = (): Record<string, any> => {
    const config: Record<string, any> = {};
    const excluded = new Set(PRESET_EXCLUDED_KEYS);
    for (const [key, value] of Object.entries(getRequestData())) {
      if (excluded.has(key) || value === undefined) continue;
      // An empty learning-rate box parses to NaN, which JSON stores as null.
      if (typeof value === "number" && Number.isNaN(value)) continue;
      config[key] = value;
    }
    // A missing key means "leave it alone" on restore, so an empty optional
    // box has to be saved as an explicit null or it cannot be cleared.
    for (const key of PRESET_CLEARABLE_NUMERIC_KEYS) {
      if (config[key] === undefined) config[key] = null;
    }
    // getRequestData() drops the inactive one of the steps/epochs pair; a preset
    // keeps both plus the radio state, so flipping it after load shows what was
    // saved (applyParamsToState otherwise infers the radio from presence).
    config.useEpochs = useEpochs;
    if (params.total_steps !== undefined) config.total_steps = params.total_steps;
    if (params.epochs !== undefined) config.epochs = params.epochs;
    return config;
  };

  // Save current config as preset
  const handleSavePreset = async () => {
    if (isMossImageModel && useReferenceImages && (effectiveTrainTextEncoder || trainImageEncoder || trainVisionEncoder) && textEncodingMode !== "onthefly_gpu") {
      setError("MOSS references with Qwen updates require On-the-Fly GPU Encoding. Disable and re-enable reference conditioning to select it.");
      return;
    }

    if (lrInputError) {
      alert(lrInputError);
      return;
    }
    if ((trainingMethod === "lora" || trainingMethod === "relora") && adapterConfigError) {
      setError(adapterConfigError);
      return;
    }

    if (rewiringSaveBlocked) {
      alert(rewiringSaveError);
      return;
    }
    if (!presetName.trim()) {
      alert("Please enter a preset name");
      return;
    }

    try {
      await createTrainingPreset({
        name: presetName,
        description: presetDescription || undefined,
        training_method: trainingMethod,
        config: getCurrentConfig(),
      });
      await loadPresets();
      setShowPresetDialog(false);
      setPresetName("");
      setPresetDescription("");
      alert("Preset saved successfully");
    } catch (error: any) {
      console.error("Failed to save preset:", error);
      alert(error.response?.data?.detail || "Failed to save preset");
    }
  };

  const handleLoadPreset = (preset: TrainingPreset) => {
    const config = preset.config || {};
    // The preset carries its own optimizer hyperparameters; without this the
    // optimizer-change effect replaces them with the new optimizer's defaults.
    skipOptimizerHyperparamResetRef.current = true;
    applyParamsToState(presetConfigToParams(config));
    // applyParamsToState() infers the steps/epochs radio from which key is
    // present; the preset carries both, so its own flag wins.
    if (config.useEpochs !== undefined) setUseEpochs(config.useEpochs);
    if (preset.training_method) setTrainingMethod(preset.training_method);
    setShowLoadPresetDialog(false);
    // Cleared after this render's effects, same pattern as handleCopyFromRun:
    // the effect may not fire at all (identical optimizer), so it cannot own the
    // reset without poisoning the next genuine optimizer change.
    setTimeout(() => { skipOptimizerHyperparamResetRef.current = false; }, 0);
  };

  const handleDeletePreset = async (presetId: number) => {
    if (!confirm("Are you sure you want to delete this preset?")) return;

    try {
      await deleteTrainingPreset(presetId);
      await loadPresets();
    } catch (error) {
      console.error("Failed to delete preset:", error);
      alert("Failed to delete preset");
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    if (referenceUploadsRef.current.size > 0 || orderedReferenceUploadsRef.current.size > 0) {
      e.preventDefault();
      setError("Wait for reference image uploads to finish before saving.");
      return;
    }
    if (editRunId && restoredEditRunId !== editRunId) {
      e.preventDefault();
      setError("Wait for the saved configuration to load before saving. Reopen Edit Config if loading failed.");
      return;
    }
    e.preventDefault();

    if (!commonRefinerResizeAvailable && ((params.latent_refiner_width ?? 0) > 0
        || params.latent_refiner_profile === "image_p2_l4" || params.latent_refiner_resize_policy === "truncate")) {
      setError("Width changes need updated backend defaults. Wait for them to load, or stop training and restart the backend.");
      return;
    }

    if ((trainingMethod === "lora" || trainingMethod === "relora") && adapterConfigError) {
      setError(adapterConfigError);
      return;
    }

    if (rewiringSaveBlocked) {
      setError(rewiringSaveError);
      return;
    }

    if (conceptOrder?.enabled) {
      if (conceptOrderUnsupported) {
        setError(conceptOrderUnsupported);
        return;
      }
      if (!conceptDefaults || conceptDefaults.batch_multiplier === undefined
          || conceptDefaults.batch_multiplier_min === undefined
          || conceptDefaults.batch_multiplier_max === undefined
          || conceptDefaults.tail_packing_mode === undefined) {
        setError("Wait for training defaults to load before saving concept settings.");
        return;
      }
      const multiplierValues = [conceptOrder.batch_multiplier, conceptOrder.batch_multiplier_min, conceptOrder.batch_multiplier_max];
      if (multiplierValues.some(value => !Number.isInteger(value) || value < 1 || value > 64) ||
          conceptOrder.batch_multiplier_min > conceptOrder.batch_multiplier_max) {
        setError("Sample exposure counts must be integers from 1 to 64, with minimum ≤ maximum.");
        return;
      }
      const multiplied = conceptOrder.batch_multiplier_mode === "uniform_int"
        ? conceptOrder.batch_multiplier_max > 1 : conceptOrder.batch_multiplier > 1;
      const packed = conceptOrder.tail_packing_mode === "bounded_window";
      if (packed && (!Number.isInteger(conceptOrder.tail_packing_window_batches)
          || conceptOrder.tail_packing_window_batches < 1 || conceptOrder.tail_packing_window_batches > 4096
          || (conceptOrder.tail_packing_max_focus_boundaries !== null && (
            !Number.isInteger(conceptOrder.tail_packing_max_focus_boundaries)
            || conceptOrder.tail_packing_max_focus_boundaries < 0 || conceptOrder.tail_packing_max_focus_boundaries > 4096)))) {
        setError("Tail packing needs an integer window 1–4096 and transition cap 0–4096 (or blank).");
        return;
      }
      if ((multiplied || packed) && params.text_encoding_mode === "pre_encoded_cache") {
        setError("Sample exposures need swap_onthefly, cpu_prefetch or onthefly_gpu text encoding.");
        return;
      }
      if (priorityEnabled && priorityText.trim()) {
        setError("Concept batch order cannot be combined with Priority Training.");
        return;
      }
      try {
        const aliases = JSON.parse(conceptAliasText);
        if (!aliases || typeof aliases !== "object" || Array.isArray(aliases) ||
            Object.values(aliases).some(value => !Array.isArray(value) ||
              (value as unknown[]).some(name => typeof name !== "string"))) {
          throw new Error("Expected an object of string arrays");
        }
      } catch {
        setError("Caption aliases must be JSON such as {\"hatsune_miku\": [\"Hatsune Miku\"]}.");
        return;
      }
    }
    console.log("[TrainingConfig] Form submitted");
    console.log("[TrainingConfig] Run name:", runName);
    console.log("[TrainingConfig] Dataset configs:", datasetConfigs);
    console.log("[TrainingConfig] Base model path:", baseModelPath);

    // Validate at least one dataset is selected
    if (datasetConfigs.length === 0 || datasetConfigs.every(c => c.dataset_id === 0)) {
      setError("Please select at least one dataset");
      return;
    }

    if (!baseModelPath.trim()) {
      setError("Base model path is required");
      return;
    }

    // Validate that at least one component is being trained (not applicable for ControlNet)
    const captionBridgeScope = params.train_adapter === true && (
      ((isMingImageModel || isIris3BModel) && ["lora", "full_finetune"].includes(trainingMethod)) ||
      (isMossImageModel && ["lora", "full_finetune", "relora"].includes(trainingMethod))
    );
    if (trainingMethod !== "controlnet" && !trainUnet && !effectiveTrainTextEncoder && !captionBridgeScope && !(isIris3BModel && trainingMethod === "full_finetune" && params.use_reference_images && params.train_vision_encoder) && !(isMossImageModel && (trainImageEncoder || trainVisionEncoder))) {
      setError("At least one component (DiT/U-Net or conditioner) must be trained");
      return;
    }

    if (params.anima_partition_execution === "stagewise" && (!isAnimaModel(baseModelPath)
        || trainingMethod !== "full_finetune" || !params.dit_partition_training_enabled || !trainUnet
        || params.dit_partition_halo_tokens || params.anima_partition_position_enabled
        || (trainingCompileMode && trainingCompileMode !== "off"))) {
      setError("Stagewise Anima requires Full partition training, DiT training, zero halo, torch.compile off and no new legacy learned position branch.");
      return;
    }
    if (params.anima_partition_execution === "global_kv" && (!isAnimaModel(baseModelPath)
        || trainingMethod !== "full_finetune" || !params.dit_partition_training_enabled || !trainUnet
        || params.anima_partition_position_enabled)) {
      setError("Anima Global-KV requires Full partition training, DiT training, and no legacy learned position branch.");
      return;
    }
    if (params.dit_partition_mode === "tile_budget") {
      if (!isAnimaModel(baseModelPath) || (params.anima_partition_execution !== "stagewise" && params.anima_partition_execution !== "global_kv")) {
        setError("Tile budgets require stagewise or global_kv Anima Full fine-tuning.");
        return;
      }
      if (!animaTileBudgets.length || animaTileBudgets.some(({ max_tokens, weight }) =>
        !Number.isSafeInteger(max_tokens) || max_tokens < 1 || !Number.isFinite(weight) || weight <= 0)
        || new Set(animaTileBudgets.map(({ max_tokens }) => max_tokens)).size !== animaTileBudgets.length) {
        setError("Add distinct positive tile token budgets and positive weights.");
        return;
      }
    }
    const fullFrameProbability = params.anima_partition_full_frame_mix_probability;
    if (showAnimaFullFrameMix && fullFrameProbability !== undefined
        && (!Number.isFinite(fullFrameProbability) || fullFrameProbability < 0 || fullFrameProbability > 1)) {
      setError("Full-frame mix must be between 0% and 100%.");
      return;
    }
    if (showAnimaFullFrameMix && fullFrameProbability) {
      const ceiling = params.anima_partition_full_frame_mix_max_tokens;
      const threshold = params.dit_partition_full_frame_max_tokens ?? schemaTrainingDefaults?.dit_partition_full_frame_max_tokens;
      if (!activationDispatchEnable || ceiling == null || !Number.isSafeInteger(ceiling)
          || threshold == null || ceiling <= threshold) {
        setError("Full-frame mixing requires Activation Dispatch and a token ceiling above the normal full-frame limit.");
        return;
      }
    }
    if (params.anima_partition_position_enabled && (!isAnimaModel(baseModelPath)
        || trainingMethod !== "full_finetune" || !params.dit_partition_global_adapter_enabled
        || !params.dit_partition_training_enabled || !trainUnet)) {
      setError("Anima absolute-coordinate conditioning requires Full fine-tuning, global summaries, region training and DiT training.");
      return;
    }
    if ((isMingImageModel || isAnimaModel(baseModelPath)) && params.dit_partition_global_adapter_enabled &&
        (!params.dit_partition_training_enabled || !trainUnet)) {
      setError("Global summaries require tiled training and DiT training. Enable both or disable global summaries.");
      return;
    }
    if (isAnimaModel(baseModelPath) && params.dit_partition_global_adapter_enabled && trainingMethod !== "full_finetune") {
      setError("Anima trainable global summaries currently require full fine-tuning. Disable global summaries for LoRA.");
      return;
    }

    if (isMingImageModel && trainingMethod === "lora" && trainTextEncoder) {
      setError("Ming LoRA currently requires a frozen conditioner. Disable text encoder training.");
      return;
    }

    if (isMingImageModel && effectiveTrainTextEncoder && textEncodingMode === "cpu_prefetch") {
      setError("Ming CPU prefetch requires frozen conditioner groups. Select on-the-fly encoding for conditioner training.");
      return;
    }

    if (lrInputError) {
      setError(lrInputError);
      return;
    }

    setLoading(true);
    setError(null);

    const requestData = getRequestData();
    if (requestData.concept_batch_order?.enabled) {
      requestData.concept_batch_order = { ...conceptOrder! };
      requestData.concept_batch_order.caption_aliases = JSON.parse(conceptAliasText);
      requestData.concept_batch_order.include = conceptIncludeText.split(",").map(s => s.trim()).filter(Boolean);
      requestData.concept_batch_order.exclude = conceptExcludeText.split(",").map(s => s.trim()).filter(Boolean);
    } else if (requestData.concept_supplement?.enabled) {
      // The supplement selects concepts through concept ordering and is refused without it.
      requestData.concept_supplement = { ...requestData.concept_supplement, enabled: false };
    }

    console.log("[TrainingConfig] Request data:", requestData);
    console.log("[TrainingConfig] Learning rates:", {
      base_lr: requestData.learning_rate,
      unet_lr: requestData.unet_lr,
      text_encoder_lr: requestData.text_encoder_lr,
      text_encoder_1_lr: requestData.text_encoder_1_lr,
      text_encoder_2_lr: requestData.text_encoder_2_lr,
    });

    try {
      if (editRunId) {
        const updatedRun = await updateTrainingRun(editRunId, requestData);
        console.log("[TrainingConfig] Training run updated:", updatedRun);
        if (onRunUpdated) {
          onRunUpdated(updatedRun);
        }
      } else {
        const newRun = await createTrainingRun(requestData);
        console.log("[TrainingConfig] Training run created:", newRun);
        onRunCreated(newRun);
      }
    } catch (err: any) {
      console.error("[TrainingConfig] Error details:", err);
      console.error("[TrainingConfig] Error response:", err.response);
      console.error("[TrainingConfig] Error data:", err.response?.data);
      setError(trainingRequestError(err, editRunId ? "Failed to update training run" : "Failed to create training run"));

    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="h-full overflow-y-auto">
      <div className="p-3 sm:p-4 border-b border-gray-700 flex items-center justify-between bg-gray-800/50 sticky top-0 z-10">
        <h2 className="text-base sm:text-lg font-semibold truncate mr-2">{editRunId ? "Edit Training Run" : "New Training Run"}</h2>
        <div className="flex items-center gap-1.5 sm:gap-2 flex-shrink-0">
          <button
            type="button"
            onClick={() => setShowLoadPresetDialog(true)}
            className="hidden sm:flex items-center gap-2 px-2 sm:px-3 py-1.5 bg-blue-600 hover:bg-blue-500 rounded text-xs sm:text-sm transition-colors"
          >
            <FolderOpen className="h-3.5 w-3.5 sm:h-4 sm:w-4" />
            Load Preset
          </button>
          <button
            type="button"
            onClick={() => setShowLoadPresetDialog(true)}
            className="sm:hidden p-1.5 bg-blue-600 hover:bg-blue-500 rounded transition-colors"
            title="Load Preset"
          >
            <FolderOpen className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={() => setShowPresetDialog(true)}
            className="hidden sm:flex items-center gap-2 px-2 sm:px-3 py-1.5 bg-green-600 hover:bg-green-500 rounded text-xs sm:text-sm transition-colors"
          >
            <Save className="h-3.5 w-3.5 sm:h-4 sm:w-4" />
            Save Preset
          </button>
          <button
            type="button"
            onClick={() => setShowPresetDialog(true)}
            className="sm:hidden p-1.5 bg-green-600 hover:bg-green-500 rounded transition-colors"
            title="Save Preset"
          >
            <Save className="h-4 w-4" />
          </button>
          <button
            onClick={onClose}
            className="p-1.5 hover:bg-gray-700 rounded transition-colors"
          >
            <X className="h-5 w-5" />
          </button>
        </div>
      </div>

      <form onSubmit={handleSubmit} className="p-3 sm:p-4">
        {error && (
          <div className="bg-red-900/20 border border-red-500 text-red-400 rounded p-2.5 sm:p-3 text-xs sm:text-sm mb-3 sm:mb-4">
            {error}
          </div>
        )}

        <div className="columns-1 lg:columns-2 gap-3 sm:gap-4 space-y-3 sm:space-y-4">
        {/* Copy settings from an existing run (new-run mode only) */}
        {!editRunId && copySourceRuns.length > 0 && (
          <div className="break-inside-avoid">
            <label className="block text-xs sm:text-sm font-medium mb-1.5 sm:mb-2">
              Copy settings from existing run{" "}
              <span className="text-gray-500 text-xxs sm:text-xs font-normal">(optional — fills the form from a previous run)</span>
            </label>
            <select
              defaultValue=""
              disabled={copyingFromRun}
              onChange={(e) => { const id = Number(e.target.value); if (id) handleCopyFromRun(id); e.target.value = ""; }}
              className="w-full px-2.5 sm:px-3 py-1.5 sm:py-2 bg-gray-800 border border-gray-700 rounded text-xs sm:text-sm focus:outline-none focus:border-blue-500 disabled:opacity-50"
            >
              <option value="">{copyingFromRun ? "Copying…" : "Select a run to copy from…"}</option>
              {copySourceRuns.map((r) => (
                <option key={r.id} value={r.id}>
                  #{r.id} {r.run_name} ({r.training_method || "?"}{r.status ? `, ${r.status}` : ""})
                </option>
              ))}
            </select>
            <p className="text-xs text-gray-500 mt-1">Run name and dataset selection should be reviewed after copying.</p>
          </div>
        )}

        {/* Run Name */}
        <div className="break-inside-avoid">
          <label className="block text-xs sm:text-sm font-medium mb-1.5 sm:mb-2">
            Run Name {editRunId ? (
              <span className="text-gray-500 text-xxs sm:text-xs font-normal">(cannot be changed after creation)</span>
            ) : (
              <span className="text-gray-500 text-xxs sm:text-xs font-normal">(optional, auto-generated if empty)</span>
            )}
          </label>
          <input
            type="text"
            value={runName}
            onChange={(e) => setRunName(e.target.value)}
            placeholder="Leave empty for auto-generated name (e.g., 20251130_174523_a1b2c3d4)"
            className={`w-full px-2.5 sm:px-3 py-1.5 sm:py-2 bg-gray-800 border border-gray-700 rounded text-xs sm:text-sm focus:outline-none focus:border-blue-500 ${editRunId ? 'opacity-50 cursor-not-allowed' : ''}`}
            disabled={!!editRunId}
          />
        </div>

        {/* GPU Selection */}
        <div className="break-inside-avoid">
          <GpuSelect
            value={params.gpu_index ?? null}
            onChange={(v) => updateParam("gpu_index", v)}
            label="GPU"
          />
        </div>

        {/* Datasets */}
        <div className="break-inside-avoid border border-gray-700 rounded p-4 space-y-3">
          <div className="flex justify-between items-center">
            <label className="block text-sm font-medium">
              Datasets <span className="text-red-400">*</span>
            </label>
            <button
              type="button"
              onClick={() => setDatasetConfigs([...datasetConfigs, { dataset_id: datasets[0]?.id || 0, caption_types: [], filters: {} }])}
              className="px-3 py-1 bg-blue-600 hover:bg-blue-500 rounded text-xs transition-colors"
              disabled={datasets.length === 0}
            >
              + Add Dataset
            </button>
          </div>

          {datasetConfigs.map((config, index) => (
            <div key={index} className="border border-gray-600 rounded p-3 space-y-2">
              <div className="flex justify-between items-center mb-2">
                <span className="text-xs text-gray-400">Dataset {index + 1}</span>
                {datasetConfigs.length > 1 && (
                  <button
                    type="button"
                    onClick={() => setDatasetConfigs(datasetConfigs.filter((_, i) => i !== index))}
                    className="text-red-400 hover:text-red-300 text-xs"
                  >
                    Remove
                  </button>
                )}
              </div>

              <select
                value={config.dataset_id}
                onChange={(e) => {
                  const newDatasetId = parseInt(e.target.value);
                  const updated = [...datasetConfigs];
                  updated[index].dataset_id = newDatasetId;
                  updated[index].caption_types = []; // Reset caption types when dataset changes
                  updated[index].task_views = [];
                  setDatasetConfigs(updated);
                }}
                className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
              >
                <option value={0}>Select dataset...</option>
                {datasets.map((ds) => (
                  <option key={ds.id} value={ds.id}>
                    {ds.name} ({ds.total_items} items)
                  </option>
                ))}
              </select>

              {/* Caption Types: Moved to Dataset Management > Caption Processing */}
              {/* Configure caption types in Dataset Management page for each dataset */}

              {/* VE Reconstruction Mode - only shown when VE is configured */}
              {(visionEncoderPath || (isMossImageModel && useReferenceImages)) && (
                <div className="flex items-center space-x-2 mt-1.5">
                  <input
                    type="checkbox"
                    id={`ve-recon-mode-${index}`}
                    checked={config.ve_reconstruction_mode || false}
                    onChange={(e) => {
                      const updated = [...datasetConfigs];
                      updated[index] = { ...updated[index], ve_reconstruction_mode: e.target.checked };
                      setDatasetConfigs(updated);
                    }}
                    className="w-4 h-4 text-blue-600 bg-gray-700 border-gray-600 rounded focus:ring-blue-500"
                  />
                  <label htmlFor={`ve-recon-mode-${index}`} className="text-xs text-gray-400 cursor-pointer">
                    VE Reconstruction Mode
                  </label>
                </div>
              )}

              {isSenseNovaModel(baseModelPath) && (
                <div className="mt-3 border-t border-gray-700 pt-3 space-y-2">
                  <div className="flex items-center justify-between">
                    <div>
                      <div className="text-xs font-medium text-gray-300">SenseNova task views</div>
                      <div className="text-xxs text-gray-500">Empty keeps legacy image-generation training.</div>
                    </div>
                    <button
                      type="button"
                      onClick={() => {
                        const updated = [...datasetConfigs];
                        updated[index] = {
                          ...updated[index],
                          task_views: [...(updated[index].task_views || []), newSenseNovaTaskView()],
                        };
                        setDatasetConfigs(updated);
                      }}
                      className="px-2 py-1 bg-violet-700 hover:bg-violet-600 rounded text-xxs"
                    >
                      + Add task view
                    </button>
                  </div>
                  {(config.task_views || []).map((view, viewIndex) => {
                    const updateView = (patch: Partial<SenseNovaTaskView>) => {
                      const updated = [...datasetConfigs];
                      const taskViews = [...(updated[index].task_views || [])];
                      taskViews[viewIndex] = { ...taskViews[viewIndex], ...patch };
                      updated[index] = { ...updated[index], task_views: taskViews };
                      setDatasetConfigs(updated);
                    };
                    return (
                      <div key={viewIndex} className="rounded border border-violet-900/70 bg-gray-900/60 p-2 space-y-2">
                        <div className="flex gap-2">
                          <select
                            value={view.task}
                            onChange={(e) => updateView({ task: e.target.value as SenseNovaTaskView["task"] })}
                            className="flex-1 px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs"
                          >
                            <option value="t2i">Text → image</option>
                            <option value="ti2i">Text + ref → image</option>
                            <option value="i2t_caption">Image → caption</option>
                            <option value="i2t_caption_tags">Image → caption + tags</option>
                            <option value="i2t_tags">Image → tags</option>
                          </select>
                          <button
                            type="button"
                            onClick={() => {
                              const updated = [...datasetConfigs];
                              updated[index] = {
                                ...updated[index],
                                task_views: (updated[index].task_views || []).filter((_, i) => i !== viewIndex),
                              };
                              setDatasetConfigs(updated);
                            }}
                            className="text-red-400 hover:text-red-300 text-xxs"
                          >Remove</button>
                        </div>
                        <input
                          value={view.target_caption_types.join(", ")}
                          onChange={(e) => updateView({ target_caption_types: captionTypeList(e.target.value) })}
                          placeholder="Target caption types (comma-separated)"
                          className="w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs"
                        />
                        {view.task.startsWith("i2t_") && (
                          <input
                            value={view.hint_caption_types.join(", ")}
                            onChange={(e) => updateView({ hint_caption_types: captionTypeList(e.target.value) })}
                            placeholder="Input hint caption types (comma-separated, optional)"
                            className="w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs"
                          />
                        )}
                        <div className="grid grid-cols-3 gap-2">
                          <label className="text-xxs text-gray-500">Draw weight
                            <input type="number" min="0.000001" step="0.1" value={view.weight}
                              onChange={(e) => updateView({ weight: Number(e.target.value) })}
                              className="mt-1 w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs" />
                          </label>
                          <label className="text-xxs text-gray-500">Loss weight
                            <input type="number" min="0.000001" step="0.1" value={view.loss_weight}
                              onChange={(e) => updateView({ loss_weight: Number(e.target.value) })}
                              className="mt-1 w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs" />
                          </label>
                          <label className="text-xxs text-gray-500">Hint dropout
                            <input type="number" min="0" max="1" step="0.05" value={view.hint_dropout}
                              onChange={(e) => updateView({ hint_dropout: Number(e.target.value) })}
                              className="mt-1 w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs" />
                          </label>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          ))}
        </div>

        {/* Training Method */}
        <div className="break-inside-avoid">
          <label className="block text-sm font-medium mb-2">Training Method</label>
          <div className="flex space-x-4">
            <label className="flex items-center space-x-2 cursor-pointer">
              <input
                type="radio"
                name="training_method"
                value="lora"
                checked={trainingMethod === "lora"}
                onChange={() => setTrainingMethod("lora")}
                disabled={fromScratchMiniT2I}
                className="text-blue-600 focus:ring-blue-500"
              />
              <span className={`text-sm ${fromScratchMiniT2I ? 'text-gray-500' : ''}`}>LoRA (Recommended)</span>
            </label>
            {(() => {
              const fullFtReason = unsupportedTrainingMethod("full_finetune");
              const fullFtBlocked = !!fullFtReason;
              const title = fullFtReason;
              return (
            <label
              className={`flex items-center space-x-2 ${fullFtBlocked ? 'cursor-not-allowed' : 'cursor-pointer'}`}
              title={title}
            >
              <input
                type="radio"
                name="training_method"
                value="full_finetune"
                checked={trainingMethod === "full_finetune"}
                onChange={() => setTrainingMethod("full_finetune")}
                disabled={fullFtBlocked}
                className="text-blue-600 focus:ring-blue-500"
              />
              <span className={`text-sm ${fullFtBlocked ? 'text-gray-500' : ''}`}>
                Full Fine-tune{fullFtReason ? ' (not supported for this model)' : ''}
              </span>
            </label>
              );
            })()}
            {(() => {
              const controlnetReason = unsupportedTrainingMethod("controlnet");
              const controlnetBlocked = fromScratchMiniT2I || !!controlnetReason;
              return (
            <label
              className={`flex items-center space-x-2 ${controlnetBlocked ? 'cursor-not-allowed' : 'cursor-pointer'}`}
              title={controlnetReason}
            >
              <input
                type="radio"
                name="training_method"
                value="controlnet"
                checked={trainingMethod === "controlnet"}
                onChange={() => setTrainingMethod("controlnet")}
                disabled={controlnetBlocked}
                className="text-blue-600 focus:ring-blue-500"
              />
              <span className={`text-sm ${controlnetBlocked ? 'text-gray-500' : ''}`}>
                {isMossImageModel ? 'Control (MOSS native)' : 'ControlNet (SD1.5/SDXL)'}{controlnetReason ? ' (not supported for this model)' : ''}
              </span>
            </label>
              );
            })()}
            {(() => {
              const reloraReason = unsupportedTrainingMethod("relora");
              const reloraBlocked = fromScratchMiniT2I || !!reloraReason;
              const title = reloraReason;
              return (
            <label
              className={`flex items-center space-x-2 ${reloraBlocked ? 'cursor-not-allowed' : 'cursor-pointer'}`}
              title={title}
            >
              <input
                type="radio"
                name="training_method"
                value="relora"
                checked={trainingMethod === "relora"}
                onChange={() => setTrainingMethod("relora")}
                disabled={reloraBlocked}
                className="text-blue-600 focus:ring-blue-500"
              />
              <span className={`text-sm ${reloraBlocked ? 'text-gray-500' : ''}`}>
                ReLoRA (Periodic Merge + Reinit){reloraReason ? ' (not supported for this model)' : ''}
              </span>
            </label>
              );
            })()}
          </div>

          {/* The contract this architecture + method runs under, and what this
              form had to change to meet it. Shown here because the method radio
              above is what selects the contract. */}
          {Object.keys(requiredValues).length > 0 && (
            <div className="mt-2 p-2 border border-amber-700/60 bg-amber-950/30 rounded text-xs space-y-1">
              <p className="text-amber-300">
                {archDisplayName(archCapabilities, baseModelArch)} requires
                these settings for {trainingMethod === "full_finetune" ? "full fine-tuning" : trainingMethod}:
              </p>
              <ul className="list-disc list-inside text-gray-300">
                {Object.entries(requiredValues).map(([param, entry]) => (
                  <li key={param}>
                    <span className="text-gray-200">{param} = {String(entry.value)}</span>
                    {entry.unless && (
                      <span className="text-amber-300"> unless {describeRequirementLift(entry.unless)}</span>
                    )}
                    {contractAdjusted[param] !== undefined && (
                      <span className="text-amber-400"> (changed from {contractAdjusted[param]})</span>
                    )}
                    <span className="text-gray-500"> — {entry.reason}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>

        {/* Base Model */}
        <div className="break-inside-avoid">
          <label className="block text-sm font-medium mb-2">
            Base Model <span className="text-red-400">*</span>
          </label>

          {/* Model Architecture Filter (one checkbox per architecture present) */}
          <div className="flex items-center flex-wrap gap-x-4 gap-y-1 mb-2 text-xs">
            <span className="text-gray-400">Filter:</span>
            {archFilterOptions.map(({ arch, label }) => (
              <label key={arch} className="flex items-center gap-1.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={!hiddenArchs.includes(arch)}
                  onChange={(e) =>
                    setHiddenArchs((prev) =>
                      e.target.checked
                        ? prev.filter((a) => a !== arch)
                        : [...prev, arch]
                    )
                  }
                  className="w-3.5 h-3.5"
                />
                <span className="text-gray-300">{label}</span>
              </label>
            ))}
          </div>

          <select
            value={baseModelPath}
            onChange={(e) => setBaseModelPath(e.target.value)}
            disabled={fromScratchMiniT2I}
            className="w-full px-3 py-2 bg-gray-800 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500 disabled:opacity-50"
            required={!fromScratchMiniT2I}
          >
            <option value="">Select a model...</option>
            {baseModelPath && !fromScratchMiniT2I && !selectedModel && (
              <option value={baseModelPath}>{baseModelPath} (saved model; not in index)</option>
            )}
            {filteredModels.map((model) => {
              // For MiniT2I show the latent format (vae_type) since it is fixed per
              // model and determines training/inference (pixel vs sdxl/flux1 latent).
              const label = (model.architecture === "minit2i" && model.vae_type)
                ? `${model.architecture.toUpperCase()} · ${model.vae_type === "none" ? "pixel" : model.vae_type + " latent"}`
                : model.architecture.toUpperCase();
              return (
                <option key={model.path} value={sameModelPath(model.path, baseModelPath) ? baseModelPath : model.path}>
                  {model.name} ({label})
                </option>
              );
            })}
          </select>
          {baseModelPath && !fromScratchMiniT2I && !selectedModel && (
            <p className="text-xs text-amber-400 mt-1">The saved model path is retained, but its architecture is unavailable in the model index. Check that the file exists in a configured models directory.</p>
          )}
          {availableModels.length === 0 && (
            <p className="text-xs text-gray-500 mt-1">No models available. Please add models to the models directory.</p>
          )}
          {filteredModels.length === 0 && availableModels.length > 0 && (
            <p className="text-xs text-gray-500 mt-1">No models match the selected filters.</p>
          )}

          {/* Train a MiniT2I from scratch (in-memory random init; no init model on disk).
              The trainer builds the model from variant + latent VAE; Full Fine-tune only. */}
          {(!baseModelPath || isMiniT2IModel(baseModelPath) || fromScratchMiniT2I) && (
          <div className="mt-2 p-3 bg-gray-800/60 border border-gray-700 rounded space-y-2">
            <label className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={fromScratchMiniT2I}
                onChange={(e) => setFromScratchMiniT2I(e.target.checked)}
                className="w-3.5 h-3.5"
              />
              <span className="text-sm text-gray-300">Train MiniT2I from scratch</span>
            </label>
            {fromScratchMiniT2I && (
              <>
                <div className="flex gap-2">
                  <div className="flex-1">
                    <label className="block text-xs text-gray-400 mb-1">Variant</label>
                    <select value={scratchVariant} onChange={(e) => setScratchVariant(e.target.value)}
                            className="w-full px-2 py-1 bg-gray-900 border border-gray-700 rounded text-xs">
                      <option value="b16">B/16 (~0.26B)</option>
                      <option value="l16">L/16 (~1.8B)</option>
                    </select>
                  </div>
                  <div className="flex-1">
                    <label className="block text-xs text-gray-400 mb-1">Latent VAE</label>
                    <select value={scratchVaeType} onChange={(e) => setScratchVaeType(e.target.value)}
                            className="w-full px-2 py-1 bg-gray-900 border border-gray-700 rounded text-xs">
                      <option value="sdxl">SDXL VAE (4ch)</option>
                      <option value="flux1">FLUX.1 VAE (16ch)</option>
                      <option value="none">None (pixel-space)</option>
                    </select>
                  </div>
                </div>
                <div>
                  <label className="block text-xs text-gray-400 mb-1">Inherit weights from (optional)</label>
                  <select
                    value={params.minit2i_scratch_init_from || ""}
                    onChange={(e) => updateParam("minit2i_scratch_init_from", e.target.value)}
                    className="w-full px-2 py-1 bg-gray-900 border border-gray-700 rounded text-xs"
                  >
                    <option value="">None (random init)</option>
                    {availableModels.filter((m) => m.architecture === "minit2i").map((m) => (
                      <option key={m.path} value={m.path}>{m.name}</option>
                    ))}
                  </select>
                  <p className="text-xs text-gray-500 mt-1">
                    Same variant only. Transformer body + proj2 + embedders copy fully; the
                    in/out layers copy overlapping channels when the patch is unchanged
                    (latent↔latent), else they are re-initialized (pixel→latent).
                  </p>
                  {params.minit2i_scratch_init_from ? (
                    <label className="flex items-center gap-2 cursor-pointer mt-2">
                      <input
                        type="checkbox"
                        checked={!!params.minit2i_inherit_final_layer}
                        onChange={(e) => updateParam("minit2i_inherit_final_layer", e.target.checked)}
                        className="w-3.5 h-3.5"
                      />
                      <span className="text-xs text-gray-300">
                        Inherit output head (final_layer) when shape matches
                      </span>
                    </label>
                  ) : null}
                </div>
                <p className="text-xs text-gray-500">
                  Random-initialized in memory and trained with Full Fine-tune. Latent variants
                  (SDXL/FLUX.1) load the VAE by type at train/inference time. Base model:
                  <span className="font-mono text-gray-400"> scratch:minit2i:{scratchVariant}:{scratchVaeType}</span>
                </p>
              </>
            )}
          </div>
          )}

          {!tokenRoutingUnsupported && (trainingMethod === "lora" || trainingMethod === "full_finetune" || (isIris3BModel && trainingMethod === "controlnet")) && (
            <div className="mt-2 p-3 bg-gray-800/60 border border-gray-700 rounded space-y-2">
              <label className="flex gap-2 text-sm text-gray-300">
                <input type="checkbox" checked={Boolean(params.tread_enable ?? schemaTrainingDefaults?.tread_enable)}
                  disabled={params.tread_enable === undefined && !schemaTrainingDefaults}
                  onChange={(e) => updateParam("tread_enable", e.target.checked)} />
                TREAD Token Routing
              </label>
              {(params.tread_enable ?? schemaTrainingDefaults?.tread_enable) && (
                <div className="grid grid-cols-3 gap-2">
                  {([
                    ["tread_drop_ratio", "Drop ratio [0,1)", 1, 0.05],
                    ["tread_start_block", "First routed block", undefined, 1],
                    ["tread_end_block", "End (exclusive)", undefined, 1],
                  ] as const).map(([key, label, max, step]) => (
                    <label key={key} className="text-xs text-gray-400">
                      {label}
                      <input type="number" min={0} max={max} step={step}
                        value={params[key] ?? schemaTrainingDefaults?.[key] ?? ""}
                        disabled={params[key] === undefined && !schemaTrainingDefaults}
                        onChange={(e) => updateParam(key, e.target.value === "" ? undefined : Number(e.target.value))}
                        className="mt-1 w-full px-2 py-1 bg-gray-700 rounded" />
                    </label>
                  ))}
                </div>
              )}
              <p className="text-xs text-gray-500">
                A random image-token subset bypasses the routed span and returns afterward.
                Sampling uses all tokens. Keep REPA taps outside the span.
                {isIris3BModel && " Iris keeps every text token and restores the complete patch grid before pixel refinement. The end is capped at trunk depth. Standard and LLLite Control use the same kept tokens as the base. Native region training caches one local set per region for Control and auxiliary replay; active routed spans are protected from stochastic depth. Block Swap must remain disabled for region training. Outside region training it requires CUDA, checkpointing and its usual fused-update ownership rules; quality effects are unmeasured."}
              </p>
            </div>
          )}

          {!foldedBlockskipUnsupported && (trainingMethod === "lora" || trainingMethod === "full_finetune" || (isIris3BModel && trainingMethod === "controlnet")) && (
            <div className="mt-2 p-3 bg-gray-800/60 border border-gray-700 rounded space-y-2">
              <label className="flex gap-2 text-sm text-gray-300">
                <input type="checkbox"
                  checked={Boolean(params.blockskip_enable ?? schemaTrainingDefaults?.blockskip_enable)}
                  disabled={loading || !schemaTrainingDefaults}
                  onChange={(e) => updateParam("blockskip_enable", e.target.checked)} />
                Folded BlockSkip
              </label>
              {(params.blockskip_enable ?? schemaTrainingDefaults?.blockskip_enable) && (
                <div className="grid grid-cols-2 gap-2">
                  {([ ["blockskip_front", "Leading blocks"], ["blockskip_back", "Trailing blocks"] ] as const).map(([key,label]) => (
                    <label key={key} className="text-xs text-gray-400">
                      {label}
                      <input type="number" min={0} step={1}
                        value={params[key] ?? schemaTrainingDefaults?.[key] ?? ""}
                        disabled={loading || !schemaTrainingDefaults}
                        onChange={(e) => updateParam(key,e.target.value === "" ? undefined : Number(e.target.value))}
                        className="mt-1 w-full px-2 py-1 bg-gray-700 rounded" />
                    </label>
                  ))}
                </div>
              )}
              <p className="text-xs text-gray-500">
                Runs a full pass without gradients, then trains the middle using detached span residuals.
                Keep at least one middle block. Disable TREAD and stochastic depth.
                {!isIris3BModel && " Disable Block Swap."}
                {isIris3BModel && " Native Full/LoRA and Standard/LLLite Control support region training; Control folds the same base/branch span. Use native topology. Block Swap requires region training enabled, CUDA/checkpointing, mutable transfers and a conventional CPU-capable optimizer with zero groups. Host gradient buffers require extra RAM; physical CUDA acceptance is pending. Sampling runs every block."}
                Skipped parameters stay in optimizer groups and receive no gradient. Sampling runs all blocks.
                {isIris3BModel && " Iris folds image and text streams, preserves dropout masks, and trains pixel refinement. Use native topology; REPA taps must stay in the middle. GPU memory and quality effects are unmeasured."}
              </p>
            </div>
          )}

          {!stochasticDepthUnsupported && (trainingMethod === "lora" || trainingMethod === "full_finetune" || (isIris3BModel && trainingMethod === "controlnet")) && (
            <div className="mt-2 p-3 bg-gray-800/60 border border-gray-700 rounded space-y-2">
              <h4 className="text-sm text-gray-300">Stochastic Depth</h4>
              <div className="grid grid-cols-3 gap-2">
                {([
                  ["block_skip_rate", "Drop probability", 0.35, 0.01],
                  ["block_skip_protect_start", "Protected start", undefined, 1],
                  ["block_skip_protect_end", "Protected end", undefined, 1],
                ] as const).map(([key, label, max, step]) => (
                  <label key={key} className="text-xs text-gray-400">
                    {label}
                    <input type="number" min={0} max={max} step={step}
                      value={params[key] ?? schemaTrainingDefaults?.[key] ?? ""}
                      disabled={params[key] === undefined && !schemaTrainingDefaults}
                      onChange={(e) => updateParam(key, e.target.value === "" ? undefined : Number(e.target.value))}
                      className="mt-1 w-full px-2 py-1 bg-gray-700 rounded" />
                  </label>
                ))}
              </div>
              <p className="text-xs text-gray-500">
                Zero disables dropout. Protected blocks always run; eligible blocks are randomly
                skipped during training. Sampling runs every block.
                {isIris3BModel && " Iris applies this to the patch trunk and keeps all pixel refinement blocks. Standard and LLLite Control share the base drop mask; TREAD spans are protected. Use native topology. Region training shares one mask across regions and seam replay; keep Block Swap disabled for region training. Block Swap outside region training requires CUDA, checkpointing and its usual fused-update ownership rules. Its effect on image quality has not been evaluated."}
              </p>
            </div>
          )}

          {/* REPA (Representation Alignment): aligns a DiT hidden state with frozen
              clean-image features to accelerate convergence (arXiv:2410.06940). Offered
              where the backend declares a tap, never from an architecture name here. */}
          {!repaUnsupported && (
            <div className="mt-2 p-3 bg-gray-800/60 border border-gray-700 rounded space-y-2">
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={!!(params.repa_enable ?? schemaTrainingDefaults?.repa_enable)}
                  onChange={(e) => updateParam("repa_enable", e.target.checked)}
                  className="w-3.5 h-3.5"
                />
                <span className="text-sm text-gray-300">REPA (Representation Alignment)</span>
              </label>
              {isIris3BModel && (params.repa_enable ?? schemaTrainingDefaults?.repa_enable) && (
                <p className="text-xs text-blue-300">
                  Iris aligns native RGB patch features to a frozen teacher. Latent stems are unavailable.
                  Region mode aligns core tokens to one full-image teacher target, without counting halo tokens twice.
                  An unreadable, nonfinite or incompatible saved projector stops restoration. Profiling uses CUDA timers.
                </p>
              )}
              {isMossImageModel && <p className="text-xs text-gray-500">
                MOSS aligns the selected joint block’s image grid with a frozen pixel teacher,
                including parent/coarse U-Net grids. Continuation requires the matching projector
                sidecar and teacher. Native Control supports recorded random-crop latent windows and offline disk latents with matching teacher pixels. Fine-tuning quality and convergence remain experimental.
              </p>}
              <div>
                <label className="block text-xs text-gray-400 mb-1">Profile calls (0 = off)</label>
                <input
                  type="number"
                  min={0}
                  value={params.repa_profile_steps ?? schemaTrainingDefaults?.repa_profile_steps ?? ""}
                  onChange={(e) => updateParam("repa_profile_steps", e.target.value === '' ? (undefined as any) : parseInt(e.target.value))}
                  onBlur={(e) => { if (e.target.value === '' || isNaN(parseInt(e.target.value))) updateParam("repa_profile_steps", schemaTrainingDefaults?.repa_profile_steps); }}
                  className="w-full px-2 py-1 bg-gray-900 border border-gray-700 rounded text-xs"
                />
                <p className="mt-1 text-xs text-gray-500">
                  Direct timing for an on/off diagnostic; no database timestamps.
                  {isIris3BModel && " Region REPA sums projector time across cores and runs the teacher once per full-canvas training pair."}
                </p>
              </div>
              {(params.repa_enable ?? schemaTrainingDefaults?.repa_enable) && (
                <>
                  <div className="flex gap-2">
                    <div className="flex-1">
                      <label className="block text-xs text-gray-400 mb-1">Encoder source</label>
                      <select
                        value={params.repa_encoder_source ?? schemaTrainingDefaults?.repa_encoder_source}
                        onChange={(e) => updateParam("repa_encoder_source", e.target.value)}
                        className="w-full px-2 py-1 bg-gray-900 border border-gray-700 rounded text-xs"
                      >
                        <option value="tagger">Anime tagger (SigLIP2, domain-matched)</option>
                        <option value="siglip2">google/siglip2 (off-the-shelf)</option>
                      </select>
                    </div>
                    <div className="flex-1">
                      <label className="block text-xs text-gray-400 mb-1">Align depth (-1 = auto)</label>
                      <input
                        type="number"
                        value={params.repa_align_depth ?? schemaTrainingDefaults?.repa_align_depth ?? ""}
                        onChange={(e) => updateParam("repa_align_depth", e.target.value === '' ? (undefined as any) : parseInt(e.target.value))}
                        onBlur={(e) => { if (e.target.value === '' || isNaN(parseInt(e.target.value))) updateParam("repa_align_depth", schemaTrainingDefaults?.repa_align_depth); }}
                        className="w-full px-2 py-1 bg-gray-900 border border-gray-700 rounded text-xs"
                      />
                    </div>
                  </div>
                  {(params.repa_encoder_source ?? schemaTrainingDefaults?.repa_encoder_source) === "tagger" ? (
                    <div>
                      <label className="block text-xs text-gray-400 mb-1">Tagger model path (empty = auto-pick)</label>
                      <input
                        type="text"
                        value={params.repa_tagger_model_dir || ""}
                        onChange={(e) => updateParam("repa_tagger_model_dir", e.target.value)}
                        placeholder="tagger_models/<uuid>/v2_01a/model.onnx"
                        className="w-full px-2 py-1 bg-gray-900 border border-gray-700 rounded text-xs font-mono"
                      />
                    </div>
                  ) : (
                    <div>
                      <label className="block text-xs text-gray-400 mb-1">SigLIP2 repo</label>
                      <input
                        type="text"
                        value={params.repa_siglip2_repo || ""}
                        onChange={(e) => updateParam("repa_siglip2_repo", e.target.value)}
                        placeholder="google/siglip2-so400m-patch14-384"
                        className="w-full px-2 py-1 bg-gray-900 border border-gray-700 rounded text-xs font-mono"
                      />
                    </div>
                  )}
                  <div className="flex gap-2">
                    <div className="flex-1">
                      <label className="block text-xs text-gray-400 mb-1">Teacher input</label>
                      <select
                        value={params.repa_target_source ?? schemaTrainingDefaults?.repa_target_source}
                        onChange={(e) => updateParam("repa_target_source", e.target.value)}
                        className="w-full px-2 py-1 bg-gray-900 border border-gray-700 rounded text-xs"
                      >
                        <option value="pixel">Clean pixels</option>
                        <option
                          value="latent_stem"
                          disabled={!isSDXLModel(baseModelPath) || (params.repa_encoder_source ?? schemaTrainingDefaults?.repa_encoder_source) !== "tagger"}
                        >
                          Distilled latent stem (SDXL + tagger)
                        </option>
                      </select>
                    </div>
                    {(params.repa_target_source ?? schemaTrainingDefaults?.repa_target_source) === "latent_stem" && (
                      <div className="flex-[2]">
                        <label className="block text-xs text-gray-400 mb-1">Latent stem artifact</label>
                        <input
                          type="text"
                          value={params.repa_latent_stem_path || ""}
                          onChange={(e) => updateParam("repa_latent_stem_path", e.target.value)}
                          placeholder="models/repa_stems/sdxl_tagger.safetensors"
                          className="w-full px-2 py-1 bg-gray-900 border border-gray-700 rounded text-xs font-mono"
                        />
                      </div>
                    )}
                  </div>
                  <div className="flex gap-2">
                    <div className="flex-1">
                      <label className="block text-xs text-gray-400 mb-1">Weight (λ)</label>
                      <input
                        type="number"
                        step="any"
                        value={params.repa_weight ?? schemaTrainingDefaults?.repa_weight ?? ""}
                        onChange={(e) => updateParam("repa_weight", e.target.value === '' ? (undefined as any) : parseFloat(e.target.value))}
                        onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) updateParam("repa_weight", schemaTrainingDefaults?.repa_weight); }}
                        className="w-full px-2 py-1 bg-gray-900 border border-gray-700 rounded text-xs"
                      />
                    </div>
                    <div className="flex-1">
                      <label className="block text-xs text-gray-400 mb-1">Projector LR factor</label>
                      <input
                        type="number"
                        step="any"
                        value={params.repa_proj_lr_factor ?? schemaTrainingDefaults?.repa_proj_lr_factor ?? ""}
                        onChange={(e) => updateParam("repa_proj_lr_factor", e.target.value === '' ? (undefined as any) : parseFloat(e.target.value))}
                        onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) updateParam("repa_proj_lr_factor", schemaTrainingDefaults?.repa_proj_lr_factor); }}
                        min={0}
                        className="w-full px-2 py-1 bg-gray-900 border border-gray-700 rounded text-xs"
                      />
                    </div>
                    <div className="flex-1">
                      <label className="block text-xs text-gray-400 mb-1">Enc. res (0 = native)</label>
                      <input
                        type="number"
                        value={params.repa_encoder_resolution ?? schemaTrainingDefaults?.repa_encoder_resolution ?? ""}
                        onChange={(e) => updateParam("repa_encoder_resolution", e.target.value === '' ? (undefined as any) : parseInt(e.target.value))}
                        onBlur={(e) => { if (e.target.value === '' || isNaN(parseInt(e.target.value))) updateParam("repa_encoder_resolution", schemaTrainingDefaults?.repa_encoder_resolution); }}
                        className="w-full px-2 py-1 bg-gray-900 border border-gray-700 rounded text-xs"
                      />
                    </div>
                  </div>
                  <p className="text-xs text-gray-500">
                    Aligns a DiT hidden state (at the align depth) with frozen clean-image
                    patch features from the encoder, accelerating convergence (arXiv:2410.06940).
                    Training-only; the projector is not saved into the model.
                  </p>
                </>
              )}
            </div>
          )}
        </div>

        {/* External reference encoder */}
        {(isSDOrSDXLModel(baseModelPath) || isMossImageModel) && (
          <div className="break-inside-avoid bg-gray-800/50 rounded-lg p-3 space-y-2">
            <label className="block text-xs text-gray-400 font-medium">
              Vision Encoder (SigLIP2)
              <span className="ml-1 text-gray-500 font-normal">— optional, SD/SDXL/MOSS</span>
            </label>
            <VisionEncoderSelector
              value={visionEncoderPath || null}
              onChange={(path) => {
                updateParam("vision_encoder_path", path || "");
                updateParam("use_reference_images", isMossImageModel ? !!path || useReferenceImages : !!path);
                if (!path) {
                  updateParam("train_vision_encoder", false);
                  updateParam("gradient_routing_ve", false);
                }
              }}
              label=""
            />
            <p className="text-xs text-gray-500">
              Selecting a VE enables reference conditioning. MOSS requires a local portable SigLIP2 file; a model/checkpoint with an embedded VE can leave this selector empty. Tokens condition referenced items; unpaired items remain text-conditioned.
            </p>
          </div>
        )}

        {/* LoRA Settings */}
        {lowRankTraining && (
          <div className="break-inside-avoid bg-gray-800/50 rounded-lg p-3 space-y-3">
            <h3 className="text-sm font-semibold">LoRA Settings</h3>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs text-gray-400 mb-1">Rank</label>
                <input
                  type="number"
                  value={loraRank}
                  onChange={(e) => updateParam("lora_rank", e.target.value === '' ? (undefined as any) : parseInt(e.target.value))} onBlur={(e) => { if (e.target.value === '' || isNaN(parseInt(e.target.value))) updateParam("lora_rank", schemaTrainingDefaults?.lora_rank!); }}
                  min="1"
                  max="256"
                  className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                />
              </div>

              <div>
                <label className="block text-xs text-gray-400 mb-1">Alpha</label>
                <input
                  type="number"
                  value={loraAlpha}
                  onChange={(e) => updateParam("lora_alpha", e.target.value === '' ? (undefined as any) : parseInt(e.target.value))} onBlur={(e) => { if (e.target.value === '' || isNaN(parseInt(e.target.value))) updateParam("lora_alpha", schemaTrainingDefaults?.lora_alpha!); }}
                  min="1"
                  max="256"
                  className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                />
              </div>
            </div>

            <div>
              <label className="block text-xs text-gray-400 mb-1">LoRA Weight Dtype</label>
              <select
                value={loraDtype}
                onChange={(e) => updateParam("lora_dtype", e.target.value as "fp32" | "fp16" | "bf16")}
                className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
              >
                <option value="fp32">FP32 (Full Precision)</option>
                <option value="bf16">BF16 (Brain Float 16)</option>
                <option value="fp16">FP16 (Half Precision)</option>
              </select>
            </div>

            {adapterAlgorithmChoices.length > 1 && (
              <div>
                <label className="block text-xs text-gray-400 mb-1">Adapter Algorithm</label>
                <select
                  value={adapterAlgorithm}
                  onChange={(e) => updateParam("adapter_algorithm", e.target.value as "lora" | "loha" | "lokr")}
                  className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                >
                  {adapterAlgorithmChoices.map((name) => (
                    <option key={name} value={name}>
                      {ADAPTER_ALGORITHM_LABELS[name]}
                    </option>
                  ))}
                </select>
                <p className="text-xs text-gray-500 mt-1">
                  {ADAPTER_ALGORITHM_NOTES[adapterAlgorithm]}
                </p>
                {adapterAlgorithm !== "lora" && (
                  <p className="text-xs text-gray-500 mt-1">
                    Block swap is not available with this algorithm.
                  </p>
                )}
              </div>
            )}
            <AdapterOptionsEditor value={params.adapter_config}
              defaults={schemaTrainingDefaults?.adapter_config ?? undefined}
              disabled={loading || !schemaTrainingDefaults}
              onChange={value => updateParam("adapter_config", value)} onError={setAdapterConfigError} />
            {adapterAlgorithmCollapsedNote && (
              <p className="text-xs text-gray-500">{adapterAlgorithmCollapsedNote}</p>
            )}

            {weightDecomposeAvailable && (
              <div>
                <label className="flex items-center gap-2 text-xs text-gray-300">
                  <input
                    type="checkbox"
                    checked={weightDecompose}
                    onChange={(e) => updateParam("weight_decompose", e.target.checked)}
                    className="rounded"
                  />
                  Weight decomposition ({decomposedAdapterFamily(adapterAlgorithm).toUpperCase()})
                </label>
                <p className="text-xs text-gray-500 mt-1">
                  One magnitude vector per target (dora_scale) on top of the
                  algebra&apos;s factors. {isMossImageModel
                    ? "Requires floating trainable targets. Block swap is supported for compatible MOSS runs; quantized targets are refused."
                    : "Not available with block swap or an FP8 base."}
                </p>
              </div>
            )}
            {!weightDecomposeAvailable && weightDecomposeUnavailableNote && (
              <p className="text-xs text-gray-500">{weightDecomposeUnavailableNote}</p>
            )}
          </div>
        )}

        {/* ReLoRA Settings */}
        {trainingMethod === "relora" && (
          <div className="break-inside-avoid bg-gray-800/50 rounded-lg p-3 space-y-3">
            <h3 className="text-sm font-semibold">ReLoRA Settings</h3>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs text-gray-400 mb-1">Merge Interval</label>
                <input
                  type="number"
                  value={reloraMergeEvery ?? ""}
                  onChange={(e) => updateParam("relora_merge_every", e.target.value === '' ? (undefined as any) : parseInt(e.target.value))}
                  onBlur={(e) => { if (e.target.value === '' || isNaN(parseInt(e.target.value))) updateParam("relora_merge_every", schemaTrainingDefaults?.relora_merge_every); }}
                  min="1"
                  className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                />
              </div>

              <div>
                <label className="block text-xs text-gray-400 mb-1">Merge Unit</label>
                <select
                  value={reloraMergeUnit ?? ""}
                  onChange={(e) => updateParam("relora_merge_unit", e.target.value as "steps" | "epochs")}
                  className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                >
                  <option value="steps">Steps</option>
                  <option value="epochs">Epochs</option>
                </select>
              </div>
            </div>

            <div>
              <label className="block text-xs text-gray-400 mb-1">Restart Warmup Steps</label>
              <input
                type="number"
                value={restartWarmupSteps ?? ""}
                onChange={(e) => updateParam("restart_warmup_steps", e.target.value === '' ? (undefined as any) : parseInt(e.target.value))}
                onBlur={(e) => { if (e.target.value === '' || isNaN(parseInt(e.target.value))) updateParam("restart_warmup_steps", schemaTrainingDefaults?.restart_warmup_steps); }}
                min="0"
                className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
              />
              <p className="text-xs text-gray-500 mt-1">LR warmup steps after each merge-reinit cycle</p>
            </div>

            <div>
              <label className="block text-xs text-gray-400 mb-1">Optimizer Reset Strategy</label>
              <select
                value={optimizerResetStrategy ?? ""}
                onChange={(e) => updateParam("optimizer_reset_strategy", e.target.value as "full_reset" | "magnitude_pruning" | "random_pruning")}
                className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
              >
                <option value="full_reset">Full Reset (Clear all optimizer state)</option>
                <option value="magnitude_pruning">Magnitude Pruning (clear smallest moments)</option>
                <option value="random_pruning">Random Pruning (clear moments randomly)</option>
              </select>
            </div>

            {optimizerResetStrategy && optimizerResetStrategy !== "full_reset" && (
              <div>
                <label className="block text-xs text-gray-400 mb-1">
                  Pruning Ratio: {optimizerPruningRatio?.toFixed(2) ?? ""}
                </label>
                <input
                  type="range"
                  min="0"
                  max="1"
                  step="0.05"
                  value={optimizerPruningRatio ?? ""}
                  disabled={optimizerPruningRatio === undefined}
                  onChange={(e) => updateParam("optimizer_pruning_ratio", parseFloat(e.target.value))}
                  className="w-full h-2 bg-gray-700 rounded-lg appearance-none cursor-pointer"
                />
                <p className="text-xs text-gray-500 mt-1">Fraction of moment entries to clear. 0 preserves them; 1 clears them all. Magnitude ties can increase the cleared fraction.</p>
              </div>
            )}
          </div>
        )}

        {/* ControlNet Settings */}
        {trainingMethod === "controlnet" && (
          <div className="break-inside-avoid bg-gray-800/50 rounded-lg p-3 space-y-3">
            <h3 className="text-sm font-semibold">ControlNet Settings</h3>
            {isIris3BModel && <p className="text-xs text-yellow-300">Iris LLLite freezes the RGB transformer; the text decoder can also be trained. CPU update, resume and preview checks pass; official-weight GPU and owner UI acceptance are pending. Init from UNet does not copy weights into LLLite.</p>}

            <div>
              <label className="block text-xs text-gray-400 mb-1">ControlNet Type</label>
              <select
                value={controlnetType}
                onChange={(e) => updateParam("controlnet_type", e.target.value as "standard" | "lllite")}
                className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
              >
                <option value="standard" disabled={isMossImageModel}>{isIris3BModel ? "Native Iris Standard DiT" : "Standard (diffusers ControlNetModel)"}</option>
                <option value="lllite" disabled={conditioningMode === "outpaint" && !(isIris3BModel || isMossImageModel)}>{isIris3BModel ? "Native Iris LLLite" : isMossImageModel ? "MOSS native image-token Control" : "LLLite (kohya-ss sd-scripts compatible)"}{conditioningMode === "outpaint" && !(isIris3BModel || isMossImageModel) ? " - unavailable in Outpaint-native mode" : ""}</option>
              </select>
              {isMossImageModel && <p className="mt-1 text-xs text-gray-400">Use paired RGB conditions or self-supervised Outpaint-native crop-mask conditions. Resize or ordinary center/random crops keep them aligned. SD Control checkpoints are unavailable. For U-Net Control, select an equipped checkpoint and inherit its topology, including its parent-token profile.</p>}
            </div>

            <div>
              <label className="block text-xs text-gray-400 mb-1">Conditioning Source</label>
              <select
                value={conditioningMode}
                onChange={(e) => {
                  const mode = e.target.value as "preprocessor" | "outpaint";
                  updateParam("conditioning_mode", mode);
                  if (mode === "outpaint" && isIris3BModel) updateParam("condition_preprocessors", []);
                  // Legacy LLLite accepts RGB only.
                  if (mode === "outpaint" && controlnetType === "lllite" && !(isIris3BModel || isMossImageModel)) {
                    updateParam("controlnet_type", "standard");
                  }
                }}
                className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
              >
                <option value="preprocessor">{isIris3BModel ? "Paired reference / source preprocessing" : "Preprocessor (paired / aux)"}</option>
                <option value="outpaint">Outpaint-native (crop→full)</option>
              </select>
              <p className="text-xs text-gray-500 mt-1">Outpaint-native builds a self-supervised crop-to-full conditioning pair from each dataset item&apos;s own image (no paired condition images needed).</p>
            </div>

            {conditioningMode === "outpaint" && (
              <div className={`text-xs rounded p-2 border ${isIris3BModel || outpaintGeometryAligned ? "border-gray-700 bg-gray-900/50 text-gray-400" : "border-yellow-700 bg-yellow-900/20 text-yellow-300"}`}>
                {isIris3BModel ? <>Native Iris Standard and LLLite build outpaint from the exact transformed target RGB, including priority repeats and lower-resolution warmup. Resize, center/random crop and epoch-dynamic crop augmentation are supported; epoch-dynamic crops require bucketing.</>
                  : <>Outpaint-native conditioning requires <strong>{isMossImageModel ? "MOSS native Control" : "ControlNet Type = Standard"}</strong>, <strong>{isMossImageModel ? "Resize or ordinary Center/Random crop" : "Bucketing Strategy = Resize"}</strong>{isMossImageModel ? ". Epoch crop augmentation aligns both target and known-region conditioning." : <>, and <strong>Crop Augmentation = disabled</strong> (Dataset / Bucketing section).</>} Mismatched settings will fail training at startup.</>}
                {!isIris3BModel && !outpaintGeometryAligned && (
                  <> Current: bucket_strategy=&quot;{bucketStrategy}&quot;, crop_augment_enable={String(!!params.crop_augment_enable)}.</>
                )}
              </div>
            )}

            {conditioningMode === "outpaint" && (
              <div className="space-y-3 border-t border-gray-700 pt-3">
                <h4 className="text-xs font-semibold text-gray-300">Outpaint Conditioning Settings</h4>
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label className="block text-xs text-gray-400 mb-1">Crop Min Area</label>
                    <input
                      type="number"
                      value={outpaintCropMinArea}
                      onChange={(e) => updateParam("outpaint_crop_min_area", e.target.value === '' ? (undefined as any) : parseFloat(e.target.value))}
                      onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) updateParam("outpaint_crop_min_area", DEFAULT_PARAMS.outpaint_crop_min_area); }}
                      min="0.0"
                      max="1.0"
                      step="any"
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                    />
                  </div>
                  <div>
                    <label className="block text-xs text-gray-400 mb-1">Crop Max Area</label>
                    <input
                      type="number"
                      value={outpaintCropMaxArea}
                      onChange={(e) => updateParam("outpaint_crop_max_area", e.target.value === '' ? (undefined as any) : parseFloat(e.target.value))}
                      onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) updateParam("outpaint_crop_max_area", DEFAULT_PARAMS.outpaint_crop_max_area); }}
                      min="0.0"
                      max="1.0"
                      step="any"
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                    />
                  </div>
                  <div>
                    <label className="block text-xs text-gray-400 mb-1">Edge Anchor Probability</label>
                    <input
                      type="number"
                      value={outpaintEdgeAnchorProb}
                      onChange={(e) => updateParam("outpaint_edge_anchor_prob", e.target.value === '' ? (undefined as any) : parseFloat(e.target.value))}
                      onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) updateParam("outpaint_edge_anchor_prob", DEFAULT_PARAMS.outpaint_edge_anchor_prob); }}
                      min="0.0"
                      max="1.0"
                      step="any"
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                    />
                  </div>
                  <div>
                    <label className="block text-xs text-gray-400 mb-1">Corner Anchor Probability</label>
                    <input
                      type="number"
                      value={outpaintCornerAnchorProb}
                      onChange={(e) => updateParam("outpaint_corner_anchor_prob", e.target.value === '' ? (undefined as any) : parseFloat(e.target.value))}
                      onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) updateParam("outpaint_corner_anchor_prob", DEFAULT_PARAMS.outpaint_corner_anchor_prob); }}
                      min="0.0"
                      max="1.0"
                      step="any"
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                    />
                  </div>
                  <div>
                    <label className="block text-xs text-gray-400 mb-1">Known-region Loss Weight</label>
                    <input
                      type="number"
                      value={outpaintKnownLossWeight}
                      onChange={(e) => updateParam("outpaint_known_loss_weight", e.target.value === '' ? (undefined as any) : parseFloat(e.target.value))}
                      onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) updateParam("outpaint_known_loss_weight", DEFAULT_PARAMS.outpaint_known_loss_weight); }}
                      min="0.0"
                      max="0.499"
                      step="any"
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                    />
                    <p className="text-xs text-gray-500 mt-1">Must stay below 0.5 (backend clamps to [0, 0.5)).</p>
                  </div>
                  <div>
                    <label className="block text-xs text-gray-400 mb-1">Seam Loss Boost</label>
                    <input
                      type="number"
                      value={outpaintSeamLossBoost}
                      onChange={(e) => updateParam("outpaint_seam_loss_boost", e.target.value === '' ? (undefined as any) : parseFloat(e.target.value))}
                      onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) updateParam("outpaint_seam_loss_boost", DEFAULT_PARAMS.outpaint_seam_loss_boost); }}
                      min="0.0"
                      max="1.0"
                      step="any"
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                    />
                  </div>
                  <div>
                    <label className="block text-xs text-gray-400 mb-1">Seam Ring Width ({isIris3BModel ? "pixels" : "latent cells"})</label>
                    <select
                      value={outpaintSeamRingWidth}
                      onChange={(e) => updateParam("outpaint_seam_ring_width", parseInt(e.target.value, 10))}
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                    >
                      <option value={1}>1 (single ring)</option>
                      <option value={2}>2 (adds a second ring at half the boost increment)</option>
                    </select>
                    <p className="text-xs text-gray-500 mt-1">Number of seam rings Seam Loss Boost covers. No effect when Seam Loss Boost is 0.</p>
                  </div>
                  <div>
                    <label className="block text-xs text-gray-400 mb-1">Seam Continuity Lambda</label>
                    <input
                      type="number"
                      value={outpaintSeamGradLambda}
                      onChange={(e) => updateParam("outpaint_seam_grad_lambda", e.target.value === '' ? (undefined as any) : parseFloat(e.target.value))}
                      onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) updateParam("outpaint_seam_grad_lambda", DEFAULT_PARAMS.outpaint_seam_grad_lambda); }}
                      min="0.0"
                      max="1.0"
                      step="any"
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                    />
                    <p className="text-xs text-gray-500 mt-1">Weight of the cross-seam prediction-error continuity term. 0 (default) disables it.</p>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-3">
                  {(["outpaint_edge_feather_min_px", "outpaint_edge_feather_max_px"] as const).map((key, index) => (
                    <div key={key}>
                      <label className="block text-xs text-gray-400 mb-1">Edge Feather {index === 0 ? "Min" : "Max"} (px)</label>
                      <input type="number" min="0" step="any"
                        value={params[key] ?? DEFAULT_PARAMS[key]}
                        onChange={(e) => updateParam(key, e.target.value === "" ? undefined : Number(e.target.value))}
                        onBlur={(e) => { if (e.target.value === "" || !Number.isFinite(Number(e.target.value))) updateParam(key, DEFAULT_PARAMS[key]); }}
                        className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm" />
                    </div>
                  ))}
                </div>

                <div>
                  <label className="flex items-center space-x-2 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={outpaintMaskChannel}
                      onChange={(e) => updateParam("outpaint_mask_channel", e.target.checked)}
                      className="w-4 h-4"
                    />
                    <span className="text-sm">Add known-region mask channel (4-ch conditioning)</span>
                  </label>
                  <p className="text-xs text-gray-500 mt-1">Adds a known-region mask as a 4th conditioning channel alongside crop RGB. Edge feathering softens its inner boundary.</p>
                </div>

                <div>
                  <label className="flex items-center space-x-2 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={outpaintLossNormalize}
                      onChange={(e) => updateParam("outpaint_loss_normalize", e.target.checked)}
                      className="w-4 h-4"
                    />
                    <span className="text-sm">Normalize loss by weight-sum (opt-in)</span>
                  </label>
                  <p className="text-xs text-gray-500 mt-1">Decouples per-sample loss scale from the known/generate rect area. Default off preserves existing behavior.</p>
                </div>
              </div>
            )}

            {controlnetType === "standard" && (
              <div>
                <label className="flex items-center space-x-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={controlnetInitFromUnet}
                    onChange={(e) => updateParam("controlnet_init_from_unet", e.target.checked)}
                    className="w-4 h-4"
                  />
                  <span className="text-sm">{isIris3BModel ? "Initialize from base DiT weights" : "Initialize from UNet weights"}</span>
                </label>
                <p className="text-xs text-gray-500 mt-1">{isIris3BModel ? "Copies the base DiT and its U-Net topology into an independent floating branch. INT8, ConvRot and FP8 weights are dequantized for this copy; the base stays quantized. Uncheck for random initialization. Pretrained weights override this choice. A full trainable DiT branch requires substantially more memory than LLLite. Gradient checkpointing and checkpoint CPU offload also apply to this branch." : "Copy UNet encoder weights to ControlNet for faster convergence"}</p>
              </div>
            )}

            <div>
              <label className="block text-xs text-gray-400 mb-1">Pretrained ControlNet (optional)</label>
              <select
                value={controlnetPretrainedPath}
                onChange={(e) => updateParam("controlnet_pretrained_path", e.target.value)}
                className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
              >
                <option value="">None (initialize from scratch)</option>
                {isMossImageModel && controlnetPretrainedPath && !availableControlNets.some(cn => cn.path === controlnetPretrainedPath) &&
                  <option value={controlnetPretrainedPath}>指定したMOSS Control path</option>}
                {availableControlNets.map((cn) => (
                  <option key={cn.path} value={cn.path}>{cn.name}</option>
                ))}
              </select>
              {isMossImageModel && <input aria-label="MOSS Control initialization path" value={controlnetPretrainedPath}
                onChange={(e) => updateParam("controlnet_pretrained_path", e.target.value)}
                placeholder="MOSS Control .safetensors path"
                className="mt-1 w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm" />}
              <p className="text-xs text-gray-500 mt-1">Initialize weights from an existing checkpoint. Exact continuation uses the run&apos;s resume setting.</p>
              {isMossImageModel && <p className="text-xs text-gray-500 mt-1">decoder更新後のControlは、対応するdecoder反映済みモデルを選び、変換で作成したpathを指定します。新規学習の初期重みとして使い、optimizerや学習位置は引き継ぎません。</p>}
              {isMossImageModel && <p className="text-xs text-gray-500 mt-1">Saved caption/Qwen components stay active when frozen. On a new run, enable the caption bridge, text encoder or visual encoder components to update; disabled saved components remain outside optimizer/EMA. Adapter algebra and rank/alpha must match. Exact resume preserves saved ownership.</p>}
            </div>

            {(controlnetType === "lllite" || isIris3BModel) && (
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block text-xs text-gray-400 mb-1">{isIris3BModel ? "Condition encoder width" : "Conditioning Channels"}</label>
                  <input
                    type="number"
                    value={llliteConditioningChannels}
                    onChange={(e) => updateParam("lllite_conditioning_channels", parseInt(e.target.value) || schemaTrainingDefaults?.lllite_conditioning_channels)}
                    min={isIris3BModel ? 1 : 8}
                    max="128"
                    className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                  />
                </div>
                {controlnetType === "lllite" && <div>
                  <label className="block text-xs text-gray-400 mb-1">Rank</label>
                  <input
                    type="number"
                    value={llliteRank}
                    onChange={(e) => updateParam("lllite_rank", parseInt(e.target.value) || schemaTrainingDefaults?.lllite_rank)}
                    min={isIris3BModel ? 1 : 4}
                    max="256"
                    className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                  />
                </div>}
              </div>
            )}

            {conditioningMode === "preprocessor" && (
              <div>
                <label className="block text-xs text-gray-400 mb-1">Condition Image Preprocessors</label>
                {isIris3BModel && nativeConditionProcessorError && <p role="alert" className="text-xs text-red-400">Could not load processor choices: {nativeConditionProcessorError}</p>}
                <div className="flex flex-wrap gap-2 mt-1">
                  {(isIris3BModel ? nativeConditionProcessors : ["canny", "hed", "lineart", "lineart_anime", "depth_midas", "depth_zoe", "normal_bae", "openpose", "pidi", "shuffle", "teed", "anyline"]).map((pp) => (
                    <label key={pp} className="flex items-center space-x-1 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={conditionPreprocessors.includes(pp)}
                        onChange={(e) => {
                          if (e.target.checked) {
                            updateParam("condition_preprocessors", [...conditionPreprocessors, pp]);
                          } else {
                            updateParam("condition_preprocessors", conditionPreprocessors.filter(p => p !== pp));
                          }
                        }}
                        className="w-3.5 h-3.5"
                      />
                      <span className="text-xs text-gray-300">{pp}</span>
                    </label>
                  ))}
                </div>
                <p className="text-xs text-gray-500 mt-1">{isIris3BModel ? "Paired references take priority. Otherwise preprocess the full source, then resize to the target. Selection is deterministic per image and epoch. Online images derive conditions from their training source. Pre-generate mode caches new images on first use." : "Auto-generate condition images when reference images are not provided. Multiple selections = random per image."}</p>
                {isMossImageModel && <p className="text-xs text-amber-400">MOSS preprocessors run on CPU when no paired image exists. Selection repeats for the same seed, item and epoch. Pre-generate caches the epoch before updates; failures stop training. Learned preprocessors may download weights.</p>}
              </div>
            )}

            {conditioningMode === "preprocessor" && conditionPreprocessors.length > 0 && (
              <div>
                <label className="block text-xs text-gray-400 mb-1">Cache Mode</label>
                <select
                  value={conditionCacheMode}
                  onChange={(e) => updateParam("condition_cache_mode", e.target.value as "on_the_fly" | "pre_generate")}
                  className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                >
                  <option value="on_the_fly">On-the-fly (generate during training)</option>
                  <option value="pre_generate">Pre-generate (cache before training)</option>
                </select>
              </div>
            )}

            {/* Condition image for sample generation is now configured per-prompt in the Sample Generation section */}

            <p className="text-xs text-gray-500">{isIris3BModel ? "Iris Control training freezes the RGB transformer. Enable Train Text Encoder to also train and bundle its language decoder; retain matching local tokenizer/config assets." : "ControlNet training freezes UNet/VAE/Text Encoder. Only the ControlNet module is trained."}</p>
          </div>
        )}

        {isMossImageModel && (
          <div className="break-inside-avoid bg-gray-800/50 rounded-lg p-3 space-y-3">
            <h3 className="text-sm font-semibold">MOSS training depth</h3>
            <label className="flex items-center gap-2 text-sm">
              <input type="checkbox" checked={Boolean(params.blockskip_enable)} onChange={e => updateParam("blockskip_enable",e.target.checked)} />
              DiT-BlockSkip two-pass training
            </label>

            <label className="flex items-center gap-2 text-sm">
              <input type="checkbox" checked={Boolean(params.tread_enable)} onChange={e => updateParam("tread_enable",e.target.checked)} />
              TREAD image token routing
            </label>
            <div className="grid grid-cols-2 gap-3">
              {([
                ["blockskip_front", "BlockSkip front blocks"],
                ["blockskip_back", "BlockSkip back blocks"],
                ["tread_drop_ratio", "Routed image fraction"],
                ["tread_start_block", "Route start block"],
                ["tread_end_block", "Route end block (exclusive)"],
                ["block_skip_rate", "Stochastic depth probability"],
                ["block_skip_protect_start", "Protected start block"],
                ["block_skip_protect_end", "Protected end block (exclusive)"],
              ] as const).map(([key,label]) => (
                <label key={key} className="text-xs text-gray-400">{label}
                  <input type="number" min="0" step={key.endsWith("ratio") || key.endsWith("rate") ? "0.01" : "1"}
                    value={params[key] ?? ""} onChange={e => updateParam(key,e.target.value === "" ? undefined : Number(e.target.value))}
                    className="w-full px-2 py-1.5 mt-1 bg-gray-900 border border-gray-700 rounded text-sm" />
                </label>
              ))}
            </div>
            <p className="text-xs text-amber-400">Resident or conventional streaming required. U-Net supports stochastic depth across resolutions and teacher replay; TREAD restores dense grids before U-Net structural operators; U-Net folded BlockSkip keeps dense teacher values with identity joint-block surrogate gradients and live dense structural gradients. Control keeps spatial residuals dense before each routed DiT block, shares stochastic drop masks and combined residual scaling, and freezes outer Control blocks for folded BlockSkip while training the shared encoder. H2D-only LoRA/Control and conventional Full/ReLoRA streaming support these transforms. Text rows stay intact. Stochastic depth accepts 0–0.35 and excludes the routed span. REPA needs a protected tap outside that span. DiT-BlockSkip supports LoRA/Full/ReLoRA/Control, excludes skipped block parameters, and uses an approximate identity gradient through the frozen spans; it cannot combine with TREAD or stochastic depth. Previews run the full model. Quality and speed gains are unverified.</p>
          </div>
        )}

        {/* Training Parameters */}
        <div className="break-inside-avoid bg-gray-800/50 rounded-lg p-3 space-y-3">
          <h3 className="text-sm font-semibold">Training Parameters</h3>

          {/* Steps/Epochs Toggle */}
          <div className="flex items-center space-x-4 mb-2">
            <label className="flex items-center space-x-2 cursor-pointer">
              <input
                type="radio"
                checked={!useEpochs}
                onChange={() => setUseEpochs(false)}
                className="text-blue-600 focus:ring-blue-500"
              />
              <span className="text-sm">Steps</span>
            </label>
            <label className="flex items-center space-x-2 cursor-pointer">
              <input
                type="radio"
                checked={useEpochs}
                onChange={() => setUseEpochs(true)}
                className="text-blue-600 focus:ring-blue-500"
              />
              <span className="text-sm">Epochs</span>
            </label>
          </div>

          <div className="grid grid-cols-2 gap-3">
            {!useEpochs ? (
              <div>
                <label className="block text-xs text-gray-400 mb-1">Steps</label>
                <input
                  type="number"
                  value={totalSteps}
                  onChange={(e) => updateParam("total_steps", e.target.value === '' ? (undefined as any) : parseInt(e.target.value))} onBlur={(e) => { if (e.target.value === '' || isNaN(parseInt(e.target.value))) updateParam("total_steps", 1000); }}
                  min="1"
                  className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                />
              </div>
            ) : (
              <div>
                <label className="block text-xs text-gray-400 mb-1">Epochs</label>
                <input
                  type="number"
                  value={epochs}
                  onChange={(e) => updateParam("epochs", e.target.value === '' ? (undefined as any) : parseInt(e.target.value))} onBlur={(e) => { if (e.target.value === '' || isNaN(parseInt(e.target.value))) updateParam("epochs", 10); }}
                  min="1"
                  className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                />
              </div>
            )}

            <div>
              <label className="block text-xs text-gray-400 mb-1">Batch Size</label>
              <input
                type="number"
                value={batchSize}
                onChange={(e) => updateParam("batch_size", e.target.value === '' ? (undefined as any) : parseInt(e.target.value))} onBlur={(e) => { if (e.target.value === '' || isNaN(parseInt(e.target.value))) updateParam("batch_size", requiredValue("batch_size") ? Number(requiredValue("batch_size")!.value) : 1); }}
                min="1"
                disabled={!!requiredValue("batch_size")}
                title={requiredValue("batch_size")?.reason}
                className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500 disabled:opacity-60"
              />
              <RequiredValueNote entry={requiredValue("batch_size")} />
            </div>

            <div>
              <label className="block text-xs text-gray-400 mb-1">Gradient Accumulation Steps</label>
              <input
                type="number"
                value={params.gradient_accumulation_steps ?? 1}
                onChange={(e) => updateParam("gradient_accumulation_steps", e.target.value === '' ? (undefined as any) : parseInt(e.target.value))} onBlur={(e) => { if (e.target.value === '' || isNaN(parseInt(e.target.value)) || parseInt(e.target.value) < 1) updateParam("gradient_accumulation_steps", 1); }}
                min="1"
                disabled={!!requiredValue("gradient_accumulation_steps")}
                title={requiredValue("gradient_accumulation_steps")?.reason}
                className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500 disabled:opacity-60"
              />
              <RequiredValueNote entry={requiredValue("gradient_accumulation_steps")} />
              <p className="text-xs text-gray-500 mt-1">Effective batch = Batch Size × this. Reduces gradient noise without extra VRAM.</p>
            </div>

            <div>
              <label className="block text-xs text-gray-400 mb-1">Max Grad Norm</label>
              <input
                type="number"
                step="any"
                value={maxGradNorm ?? ""}
                onChange={(e) => updateParam("max_grad_norm", e.target.value === '' ? (undefined as any) : parseFloat(e.target.value))}
                onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) updateParam("max_grad_norm", undefined); }}
                min="0"
                className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
              />
              <p className="text-xs text-gray-500 mt-1">Clips one shared norm across all optimizer groups. 0 disables clipping.</p>
              {gradClippingIgnoredReason && (
                <p className="text-xs text-amber-400 mt-1">{gradClippingIgnoredReason}</p>
              )}
            </div>

            <div>
              <label className="block text-xs text-gray-400 mb-1">
                Per-Parameter Grad Clip
              </label>
              <input
                type="number"
                step="any"
                min="0"
                value={gradClipFactor ?? ""}
                disabled={gradClipFactor === undefined}
                onChange={(e) => updateParam("fused_grad_clip_factor", e.target.value === '' ? (undefined as any) : parseFloat(e.target.value))}
                onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) updateParam("fused_grad_clip_factor", undefined); }}
                className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
              />
              <p className="text-xs text-gray-500 mt-1">
                0 disables. Bounds each parameter&apos;s gradient at N × its own
                running scale. On ordinary optimizer steps this runs before Max
                Grad Norm; on fused backward steps Max Grad Norm cannot apply.
                {isMossImageModel ? "MOSS checkpoints restore named scales and warmup; ReLoRA merges reset them." : "Running scales are relearned after a resume."}
              </p>
              {gradClipFactor !== undefined && gradClipFactor > 0 && (
                <div className="mt-2">
                  <label className="block text-xs text-gray-400 mb-1">
                    Clip warmup (updates per parameter)
                  </label>
                  <input
                    type="number"
                    min="1"
                    step="1"
                    value={gradClipWarmup ?? ""}
                    disabled={gradClipWarmup === undefined}
                    onChange={(e) => updateParam("fused_grad_clip_warmup_steps", e.target.value === '' ? (undefined as any) : parseInt(e.target.value))}
                    onBlur={(e) => { if (e.target.value === '' || isNaN(parseInt(e.target.value))) updateParam("fused_grad_clip_warmup_steps", undefined); }}
                    className="w-full px-2 py-1 bg-gray-900 border border-gray-700 rounded text-xs"
                  />
                  <p className="text-xs text-gray-500 mt-1">
                    Updates a parameter contributes before its running scale is used
                    to clip. Below this the scale is built from too few gradients.
                    {isMossImageModel ? "MOSS resumes the saved count; a ReLoRA merge starts fresh warmup." : "Counted per process, so it starts again after every resume."}
                  </p>
                </div>
              )}
            </div>

            <div>
              <label className="flex items-center gap-2 text-xs text-gray-400">
                <input
                  type="checkbox"
                  checked={!!gradProbe}
                  disabled={gradProbe === undefined}
                  onChange={(e) => updateParam("per_parameter_grad_probe", e.target.checked)}
                />
                Probe per-parameter gradient spikes
              </label>
              <p className="text-xs text-gray-500 mt-1">
                Records pre-clip parameter norms and ratios every 10 steps, even
                with clipping enabled or spike logging disabled. Global spike records
                include these values when spike logging is enabled. Clip factor 0
                observes without clipping.
              </p>
            </div>

            <div>
              <label className="block text-xs text-gray-400 mb-1">
                Gradient Spike Log
              </label>
              <input
                type="number"
                step="any"
                min="0"
                value={gradSpikeFactor ?? ""}
                disabled={gradSpikeFactor === undefined}
                onChange={(e) => updateParam("grad_spike_log_factor", e.target.value === '' ? (undefined as any) : parseFloat(e.target.value))}
                onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) updateParam("grad_spike_log_factor", undefined); }}
                className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
              />
              <p className="text-xs text-gray-500 mt-1">
                0 disables. A step whose gradient norm exceeds N × the trailing median
                is written to grad_spikes.jsonl in the run&apos;s output directory with
                the batch that produced it: image paths, bucket size, captions, the
                timesteps drawn, the loss and the learning rate. Nothing is written on
                a step that is not an outlier, and the file stops at 500 records per
                process — later spikes are still counted and reported live.
              </p>
            </div>

            <div>
              <label className="block text-xs text-gray-400 mb-1">
                Multi Noise-Timesteps (MNT)
              </label>
              <input
                type="number"
                value={multiNoiseTimesteps ?? ""}
                onChange={(e) => updateParam("multi_noise_timesteps", e.target.value === '' ? (undefined as any) : parseInt(e.target.value))}
                onBlur={(e) => {
                  if ((e.target.value === '' || isNaN(parseInt(e.target.value)))
                      && schemaTrainingDefaults?.multi_noise_timesteps !== undefined) {
                    updateParam("multi_noise_timesteps", schemaTrainingDefaults.multi_noise_timesteps);
                  }
                }}
                min="1"
                className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
              />
              <p className="text-xs text-gray-500 mt-1">
                Process each batch with multiple different timesteps
              </p>
            </div>

            {typeof multiNoiseTimesteps === "number" && multiNoiseTimesteps > 1 && (
              <div>
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={Boolean(stratifiedTimesteps)}
                    disabled={stratifiedTimesteps === undefined}
                    onChange={(e) => updateParam("stratified_timesteps", e.target.checked)}
                    className="w-3.5 h-3.5"
                  />
                  <span className="text-xs text-gray-400">Stratified timesteps</span>
                </label>
                <p className="text-xs text-gray-500 mt-1">
                  Draw one timestep per equal-probability stratum across the {multiNoiseTimesteps}
                  {" "}MNT iterations instead of drawing each independently. Each draw keeps the same
                  marginal distribution, so the configured timestep density is unchanged.
                  Not available for the beta distribution.
                  {isMossImageModel && (
                    <> MOSS checkpoints bind this setting, the MNT iteration count and noise
                      mode. Keep them unchanged when resuming; older MNT checkpoints without
                      the sampling contract require a fresh run.</>
                  )}
                </p>
              </div>
            )}

            {((typeof multiNoiseTimesteps === "number" && multiNoiseTimesteps > 1) || gradientCosineProbe) && (
              <div>
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={gradCosineProbe ?? false}
                    disabled={!trainingDefaults}
                    onChange={(e) => updateParam("grad_timestep_cosine_probe", e.target.checked)}
                    className="w-3.5 h-3.5"
                  />
                  <span className="text-xs text-gray-400">Gradient cosine probe (noisy vs clean timesteps)</span>
                </label>
                <p className="text-xs text-gray-500 mt-1">
                  Diagnostic. Splits each MNT window&apos;s gradients at the sampler&apos;s median
                  timestep and charts a sketched cosine estimate per branch
                  (grad_cos_t_*). Supports ordinary and fused backward. Requires
                  batch size 1 and MNT greater than 1; otherwise disabled.
                  Only 2-D trainable parameters are measured. A negative estimate
                  suggests conflict; check sampling variance before drawing conclusions.
                </p>
                {gradientCosineProbe && gradientCosineSketchDim != null && (
                  <div className="mt-2">
                    <label className="block text-xs text-gray-400 mb-1">Sketch dimension</label>
                    <NumberInput
                      value={gradientCosineSketchDim}
                      onCommit={(v) => updateParam("grad_timestep_cosine_sketch_dim", v)}
                      defaultValue={schemaTrainingDefaults?.grad_timestep_cosine_sketch_dim}
                      min={1}
                      max={64}
                      step={1}
                      parse="int"
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                    />
                    <p className="text-xs text-gray-500 mt-1">
                      Higher is a less noisy cosine estimate at more compute
                    </p>
                  </div>
                )}
              </div>
            )}

            {/* MNT Mode */}
            <div>
              <label className="block text-xs text-gray-400 mb-1">
                MNT Mode
              </label>
              <select
                value={multiNoiseMode}
                onChange={(e) => updateSelectParam("multi_noise_mode", e.target.value, ["independent","shared","trajectory","antithetic"])}
                className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
              >
                {multiNoiseMode === undefined && <option value="" disabled>Loading defaults...</option>}
                <option value="independent">Independent (Different noise)</option>
                <option value="shared">Shared (Same noise)</option>
                <option value="trajectory">Trajectory (Correlated noise)</option>
                <option value="antithetic">Antithetic (Paired noise)</option>
              </select>
              <p className="text-xs text-gray-500 mt-1">
                {multiNoiseMode === "independent" && "Each MNT iteration uses different noise"}
                {multiNoiseMode === "shared" && "All MNT iterations lie on one clean-to-noise trajectory"}
                {multiNoiseMode === "trajectory" && "Each noise draw keeps unit variance while sharing the selected correlation with one trajectory anchor"}
                {multiNoiseMode === "antithetic" && "Pair each noise draw with its negative to reduce finite-window noise bias"}
              </p>
            </div>

            {/* Trajectory Blend Alpha (only for trajectory mode) */}
            {multiNoiseMode === "trajectory" && (
              <div>
                <label className="block text-xs text-gray-400 mb-1">
                  Trajectory Blend Alpha
                </label>
                <input
                  type="number"
                  value={trajectoryBlendAlpha ?? ""}
                  onChange={(e) => updateParam("trajectory_blend_alpha", e.target.value === '' ? (undefined as any) : parseFloat(e.target.value))}
                  onBlur={(e) => {
                    if ((e.target.value === '' || isNaN(parseFloat(e.target.value)))
                        && schemaTrainingDefaults?.trajectory_blend_alpha !== undefined) {
                      updateParam("trajectory_blend_alpha", schemaTrainingDefaults.trajectory_blend_alpha);
                    }
                  }}
                  min="0.0"
                  max="1.0"
                  step="any"
                  className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                />
                <p className="text-xs text-gray-500 mt-1">
                  Correlation with the shared trajectory: 0.0=independent,
                  1.0=fully shared. Unit noise variance is preserved.
                </p>
              </div>
            )}

            {/* Timestep Sampling */}
            {(() => {
              const timestepConvention = getTimestepConvention(baseModelPath, noiseProcess);
              const cleanEndLabel = timestepConvention === "t1"
                ? "1.0 = clean, 0.0 = fully noised"
                : timestepConvention === "auto"
                  ? "0.0 = clean, 1.0 = fully noised for noise_process=flow; the reverse for noise_process=ddpm"
                  : "0.0 = clean, 1.0 = fully noised";
              const meanBiasNote = timestepConvention === "t1"
                ? "Mean: positive = high timesteps (clean), negative = low timesteps (noisy). Std: spread"
                : timestepConvention === "auto"
                  ? "Mean sign meaning depends on noise_process (flow: positive=noisy/negative=clean; ddpm: reversed). Std: spread"
                  : "Mean: positive = high timesteps (noisy), negative = low timesteps (clean). Std: spread";
              const graphAxisLabel = timestepConvention === "t1"
                ? "X-axis: Timestep (0=noisy, 1=clean) | Y-axis: Sampling probability"
                : timestepConvention === "auto"
                  ? "X-axis: Timestep (0=clean/1=noisy for flow; reversed for ddpm) | Y-axis: Sampling probability"
                  : "X-axis: Timestep (0=clean, 1=noisy) | Y-axis: Sampling probability";
              return (
            <div className="col-span-2 border-t border-gray-700 pt-4">
              <h3 className="text-sm font-semibold text-gray-300 mb-3">Timestep Sampling</h3>
              <div className="grid grid-cols-1 gap-4">
                <div>
                  <label className="block text-xs text-gray-400 mb-1">Distribution</label>
                  <select
                    value={timestepDistribution}
                    onChange={(e) => setTimestepDistribution(e.target.value)}
                    className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                  >
                    <option value="uniform">Uniform (Default)</option>
                    <option value="logit_normal">Logit-Normal (FLUX/SD3)</option>
                    <option value="normal">Normal (Gaussian, truncated to range)</option>
                    <option value="beta">Beta Distribution</option>
                  </select>
                  <p className="text-xs text-gray-500 mt-1">
                    Probability distribution for sampling timesteps during training
                  </p>
                </div>

                <div className="grid grid-cols-2 gap-4">
                  <div>
                    <label className="block text-xs text-gray-400 mb-1">Min Timestep</label>
                    <input
                      type="number"
                      value={timestepMin}
                      onChange={(e) => setTimestepMin(e.target.value === ''  ? '' as any : parseFloat(e.target.value))} onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) setTimestepMin(0.0); }}
                      min="0.0"
                      max="1.0"
                      step="any"
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                    />
                  </div>
                  <div>
                    <label className="block text-xs text-gray-400 mb-1">Max Timestep</label>
                    <input
                      type="number"
                      value={timestepMax}
                      onChange={(e) => setTimestepMax(e.target.value === ''  ? '' as any : parseFloat(e.target.value))} onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) setTimestepMax(1.0); }}
                      min="0.0"
                      max="1.0"
                      step="any"
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                    />
                  </div>
                </div>
                <p className="text-xs text-gray-500">
                  Timestep range for sampling ({cleanEndLabel})
                </p>

                {/* Distribution-specific parameters: Mean/Std for logit_normal and normal */}
                {(timestepDistribution === "logit_normal" || timestepDistribution === "lognormal" || timestepDistribution === "normal") && (
                  <div className="grid grid-cols-2 gap-4 mt-2">
                    <div>
                      <label className="block text-xs text-gray-400 mb-1">
                        Mean {timestepDistribution === "normal" ? "(center)" : "(bias)"}
                      </label>
                      <input
                        type="number"
                        value={timestepMean}
                        onChange={(e) => setTimestepMean(e.target.value === '' ? '' as any : parseFloat(e.target.value))}
                        onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) setTimestepMean(timestepDistribution === "normal" ? 0.5 : 0.0); }}
                        step="any"
                        className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                      />
                    </div>
                    <div>
                      <label className="block text-xs text-gray-400 mb-1">Std (spread)</label>
                      <input
                        type="number"
                        value={timestepStd}
                        onChange={(e) => setTimestepStd(e.target.value === '' ? '' as any : parseFloat(e.target.value))}
                        onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) setTimestepStd(1.0); }}
                        min="0.01"
                        step="any"
                        className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                      />
                    </div>
                    <p className="col-span-2 text-xs text-gray-500">
                      {timestepDistribution === "normal" ? (
                        <>Mean: center of the Gaussian. Std: spread. Probability is renormalized within Min/Max, without piling up at the endpoints.</>
                      ) : (
                        <>{meanBiasNote}</>
                      )}
                    </p>
                  </div>
                )}

                {/* Distribution-specific parameters: Alpha/Beta for beta distribution */}
                {timestepDistribution === "beta" && (
                  <div className="grid grid-cols-2 gap-4 mt-2">
                    <div>
                      <label className="block text-xs text-gray-400 mb-1">Alpha</label>
                      <input
                        type="number"
                        value={timestepAlpha}
                        onChange={(e) => setTimestepAlpha(e.target.value === '' ? '' as any : parseFloat(e.target.value))}
                        onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) setTimestepAlpha(2.0); }}
                        min="0.1"
                        step="any"
                        className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                      />
                    </div>
                    <div>
                      <label className="block text-xs text-gray-400 mb-1">Beta</label>
                      <input
                        type="number"
                        value={timestepBeta}
                        onChange={(e) => setTimestepBeta(e.target.value === '' ? '' as any : parseFloat(e.target.value))}
                        onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) setTimestepBeta(2.0); }}
                        min="0.1"
                        step="any"
                        className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                      />
                    </div>
                    <p className="col-span-2 text-xs text-gray-500">
                      α=β=1: uniform, α=β=2: bell-shaped, α&gt;β: bias to high timesteps, α&lt;β: bias to low timesteps
                    </p>
                  </div>
                )}

                {/* Morph on resume */}
                <div className="mt-4 space-y-2 p-2 bg-gray-800/30 rounded border border-gray-700/30">
                  <label className="flex items-center gap-2 text-xs text-gray-300">
                    <input
                      type="checkbox"
                      checked={morphEnabled}
                      onChange={(e) => {
                        setMorphEnabled(e.target.checked);
                        if (e.target.checked) setAdaptiveMode("off");
                      }}
                      className="rounded"
                    />
                    <span className="font-semibold">Morph on resume</span>
                  </label>
                  <p className="text-xs text-gray-500">
                    When this run is resumed with a different distribution, move
                    from the previous one to this one gradually instead of
                    switching on the first step. Set it BEFORE starting the
                    resume. Has no effect on a fresh run, or when the
                    distribution is unchanged.
                  </p>
                  {morphEnabled && (
                    <div className="grid grid-cols-2 gap-2">
                      <div>
                        <label className="block text-xs text-gray-400 mb-1">
                          Transition length (optimizer updates)
                        </label>
                        <input
                          type="number"
                          value={morphSteps}
                          onChange={(e) => setMorphSteps(e.target.value === '' ? '' as any : parseInt(e.target.value, 10))}
                          onBlur={(e) => { if (e.target.value === '' || isNaN(parseInt(e.target.value, 10)) || parseInt(e.target.value, 10) < 1) setMorphSteps(2000); }}
                          min="1"
                          step="1"
                          className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                        />
                        <p className="text-[10px] text-gray-500 mt-1">
                          Counted in weight updates, not steps: unaffected by MNT
                          or gradient accumulation.
                        </p>
                      </div>
                      <div>
                        <label className="block text-xs text-gray-400 mb-1">Curve</label>
                        <select
                          value={morphCurve}
                          onChange={(e) => setMorphCurve(e.target.value)}
                          className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                        >
                          <option value="cosine">Cosine (flat at both ends)</option>
                          <option value="linear">Linear</option>
                        </select>
                      </div>
                      <div className="col-span-2">
                        <label className="block text-xs text-gray-400 mb-1">Interpolation</label>
                        <select
                          value={morphInterpolation}
                          onChange={(e) => setMorphInterpolation(e.target.value)}
                          className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                        >
                          <option value="quantile">Quantile (mass moves between the two)</option>
                          <option value="mixture">Mixture (draw from either, by probability)</option>
                        </select>
                        <p className="text-[10px] text-gray-500 mt-1">
                          Quantile falls back to mixture when an endpoint has no
                          quantile function (beta).
                        </p>
                      </div>
                    </div>
                  )}
                </div>

                {/* Runtime adaptive distribution controller */}
                <div className="mt-4 space-y-3 p-2 bg-gray-800/30 rounded border border-gray-700/30">
                  <div>
                    <label className="block text-xs text-gray-400 mb-1">
                      Adaptive timestep controller
                    </label>
                    <select
                      value={adaptiveMode}
                      onChange={(e) => {
                        const mode = e.target.value as "off" | "observe" | "auto" | "bounded";
                        setAdaptiveMode(mode);
                        if (mode !== "off") setMorphEnabled(false);
                      }}
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                    >
                      <option value="off">Off</option>
                      <option value="observe">Observe only</option>
                      <option value="auto">Auto: observe → bounded</option>
                      <option value="bounded">Bounded adaptation</option>
                    </select>
                    <p className="text-xs text-gray-500 mt-1">
                      SenseNova SDXL Chimera at batch size 1 only. Observe records
                      recommendations without changing draws. Bounded adjusts the
                      base law from per-log-SNR learning progress while retaining a
                      density floor. Mutually exclusive with Morph on resume.
                    </p>
                  </div>
                  {adaptiveMode !== "off" && (
                    <div className="grid grid-cols-2 gap-2">
                      <div>
                        <label className="block text-xs text-gray-400 mb-1">Warmup updates</label>
                        <input type="number" value={adaptiveWarmup}
                          onChange={(e) => setAdaptiveWarmup(parseInt(e.target.value, 10))}
                          min="0" step="1" className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500" />
                      </div>
                      <div>
                        <label className="block text-xs text-gray-400 mb-1">Control interval</label>
                        <input type="number" value={adaptiveInterval}
                          onChange={(e) => setAdaptiveInterval(parseInt(e.target.value, 10))}
                          min="1" step="1" className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500" />
                      </div>
                      <div>
                        <label className="block text-xs text-gray-400 mb-1">Log-SNR bins</label>
                        <input type="number" value={adaptiveBins}
                          onChange={(e) => setAdaptiveBins(parseInt(e.target.value, 10))}
                          min="2" max="32" step="1" className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500" />
                      </div>
                      <div>
                        <label className="block text-xs text-gray-400 mb-1">Morph updates</label>
                        <input type="number" value={adaptiveMorphUpdates}
                          onChange={(e) => setAdaptiveMorphUpdates(parseInt(e.target.value, 10))}
                          min="1" step="1" className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500" />
                      </div>
                      <div>
                        <label className="block text-xs text-gray-400 mb-1">Cooldown updates</label>
                        <input type="number" value={adaptiveCooldown}
                          onChange={(e) => setAdaptiveCooldown(parseInt(e.target.value, 10))}
                          min="0" step="1" className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500" />
                      </div>
                      <div>
                        <label className="block text-xs text-gray-400 mb-1">Minimum observations</label>
                        <input type="number" value={adaptiveMinObservations}
                          onChange={(e) => setAdaptiveMinObservations(parseInt(e.target.value, 10))}
                          min={adaptiveBins} step="1" className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500" />
                      </div>
                      <div>
                        <label className="block text-xs text-gray-400 mb-1">Log-SNR minimum</label>
                        <input type="number" value={adaptiveLogSnrMin}
                          onChange={(e) => setAdaptiveLogSnrMin(parseFloat(e.target.value))}
                          step="0.5" className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500" />
                      </div>
                      <div>
                        <label className="block text-xs text-gray-400 mb-1">Log-SNR maximum</label>
                        <input type="number" value={adaptiveLogSnrMax}
                          onChange={(e) => setAdaptiveLogSnrMax(parseFloat(e.target.value))}
                          step="0.5" className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500" />
                      </div>
                      <div>
                        <label className="block text-xs text-gray-400 mb-1">Coverage floor</label>
                        <input type="number" value={adaptiveCoverageFloor}
                          onChange={(e) => setAdaptiveCoverageFloor(parseFloat(e.target.value))}
                          min="0.01" max="1" step="0.01"
                          className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500" />
                      </div>
                      <div>
                        <label className="block text-xs text-gray-400 mb-1">Max density ratio</label>
                        <input type="number" value={adaptiveMaxRatio}
                          onChange={(e) => setAdaptiveMaxRatio(parseFloat(e.target.value))}
                          min="1" step="0.1"
                          className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500" />
                      </div>
                      <div className="col-span-2">
                        <label className="block text-xs text-gray-400 mb-1">Controller gain</label>
                        <input type="number" value={adaptiveGain}
                          onChange={(e) => setAdaptiveGain(parseFloat(e.target.value))}
                          min="0" max="1" step="0.01"
                          className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500" />
                      </div>
                    </div>
                  )}
                  {adaptiveMode === "auto" && (
                    <div className="grid grid-cols-3 gap-2 border-t border-gray-700/50 pt-3">
                      <div>
                        <label className="block text-xs text-gray-400 mb-1">Observe controls</label>
                        <input type="number" value={adaptiveAutoControls}
                          onChange={(e) => setAdaptiveAutoControls(parseInt(e.target.value, 10))}
                          min="1" step="1" className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500" />
                      </div>
                      <div>
                        <label className="block text-xs text-gray-400 mb-1">Samples / active bin</label>
                        <input type="number" value={adaptiveAutoMinBinObservations}
                          onChange={(e) => setAdaptiveAutoMinBinObservations(parseInt(e.target.value, 10))}
                          min="1" step="1" className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500" />
                      </div>
                      <div>
                        <label className="block text-xs text-gray-400 mb-1">Active-bin probability</label>
                        <input type="number" value={adaptiveAutoMinBinProbability}
                          onChange={(e) => setAdaptiveAutoMinBinProbability(parseFloat(e.target.value))}
                          min="0" max="1" step="0.005" className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500" />
                      </div>
                      <p className="col-span-3 text-[10px] text-gray-500">
                        Promotion requires this many observation controls and enough
                        samples in every base-distribution bin whose probability is
                        at least the active-bin threshold.
                      </p>
                    </div>
                  )}
                </div>

                {/* Distribution Preview Graph */}
                <div className="mt-4">
                  <label className="block text-xs text-gray-400 mb-2">Distribution Preview</label>
                  <TimestepDistributionGraph
                    distribution={timestepDistribution}
                    minTimestep={timestepMin}
                    maxTimestep={timestepMax}
                    mean={timestepMean}
                    std={timestepStd}
                    alpha={timestepAlpha}
                    beta={timestepBeta}
                  />
                  <p className="text-[10px] text-gray-500 mt-1 text-center">
                    {graphAxisLabel}
                  </p>
                </div>
              </div>
            </div>
              );
            })()}

            {/* Regularization Settings */}
            <div className="space-y-4 p-3 bg-gray-900/50 rounded border border-gray-700/50">
              <div>
                <label className="block text-xs text-gray-400 mb-1 font-semibold">
                  Latent Regularization
                </label>
                <p className="text-xs text-gray-500 mt-1">
                  SNR and energy losses compare predicted clean samples with the training target. Enable either or both independently.
                </p>
              </div>

              <label className="block text-xs text-gray-400">
                Active penalty
                <select value={regularizationType ?? "none"} onChange={(e) => updateSelectParam("regularization_type", e.target.value, ["none","snr","energy","both"])} className="ml-2 rounded bg-gray-800 text-gray-200">
                  <option value="none">None</option>
                  <option value="snr">SNR</option>
                  <option value="energy">Energy</option>
                  <option value="both">SNR and Energy</option>
                </select>
              </label>

              {/* SNR Regularization */}
              <div className="space-y-3 p-2 bg-gray-800/30 rounded border border-gray-700/30">
                <div className="flex items-center justify-between">
                  <label className="block text-xs text-gray-300 font-semibold">
                    SNR Regularization (Signal Statistics)
                  </label>
                  <div className="flex items-center space-x-2">
                    <input
                      type="checkbox"
                      id="enable-snr-reg"
                      checked={snrRegularizationEnabled}
                      onChange={(e) => setRegularizationEnabled("snr", e.target.checked)}
                      className="w-4 h-4"
                    />
                    <label htmlFor="enable-snr-reg" className="text-xs text-gray-400 cursor-pointer">
                      Enable
                    </label>
                  </div>
                </div>
                <p className="text-xs text-gray-500">
                  Penalizes a change in signal power relative to spatial variance in predicted clean samples.
                </p>

              {snrRegularizationEnabled && (
                <>
                  <div>
                    <label className="block text-xs text-gray-400 mb-1">
                      SNR Weight
                    </label>
                    <input
                      type="number"
                      value={snrRegularizationWeight ?? ""}
                      onChange={(e) => updateParam("snr_regularization_weight", e.target.value === '' ? (undefined as any) : parseFloat(e.target.value))} onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) { if (schemaTrainingDefaults?.snr_regularization_weight !== undefined) updateParam("snr_regularization_weight", schemaTrainingDefaults.snr_regularization_weight); } }}
                      min="0.0"
                      max="1.0"
                      step="any"
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                    />
                    <p className="text-xs text-gray-500 mt-1">Default weight: {schemaTrainingDefaults?.snr_regularization_weight}</p>
                  </div>

                  <div className="flex items-center space-x-2">
                    <input
                      type="checkbox"
                      id="snr-timestep-adaptive"
                      checked={snrTimestepAdaptive}
                      onChange={(e) => updateParam("snr_timestep_adaptive", e.target.checked)}
                      className="w-4 h-4"
                    />
                    <label htmlFor="snr-timestep-adaptive" className="text-xs text-gray-300 cursor-pointer">
                      Timestep Adaptive (stronger penalty at low timesteps)
                    </label>
                  </div>

                  <div>
                    <label className="block text-xs text-gray-400 mb-1">
                      Penalty Mode
                    </label>
                    <select
                      value={snrPenaltyMode}
                      onChange={(e) => updateParam("snr_penalty_mode", e.target.value)}
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                    >
                      <option value="relu">ReLU (one-sided, penalize only over-denoising)</option>
                      <option value="abs">Absolute (two-sided, penalize any deviation)</option>
                    </select>
                  </div>
                </>
              )}
              </div>

              {/* Energy Regularization */}
              <div className="space-y-3 p-2 bg-gray-800/30 rounded border border-gray-700/30">
                <div className="flex items-center justify-between">
                  <label className="block text-xs text-gray-300 font-semibold">
                    Energy Regularization
                  </label>
                  <div className="flex items-center space-x-2">
                    <input
                      type="checkbox"
                      id="enable-energy-reg"
                      checked={energyRegularizationEnabled}
                      onChange={(e) => setRegularizationEnabled("energy", e.target.checked)}
                      className="w-4 h-4"
                    />
                    <label htmlFor="enable-energy-reg" className="text-xs text-gray-400 cursor-pointer">
                      Enable
                    </label>
                  </div>
                </div>
                <p className="text-xs text-gray-500">
                  Penalizes energy deviation in predicted clean samples.
                </p>

              {energyRegularizationEnabled && (
                <>
                  <div>
                    <label className="block text-xs text-gray-400 mb-1">
                      Energy Weight
                    </label>
                    <input
                      type="number"
                      value={energyRegularizationWeight ?? ""}
                      onChange={(e) => updateParam("energy_regularization_weight", e.target.value === '' ? (undefined as any) : parseFloat(e.target.value))} onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) { if (schemaTrainingDefaults?.energy_regularization_weight !== undefined) updateParam("energy_regularization_weight", schemaTrainingDefaults.energy_regularization_weight); } }}
                      min="0.0"
                      max="1.0"
                      step="any"
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                    />
                    <p className="text-xs text-gray-500 mt-1">Default weight: {schemaTrainingDefaults?.energy_regularization_weight}</p>
                  </div>

                  <div className="flex items-center space-x-2">
                    <input
                      type="checkbox"
                      id="energy-timestep-adaptive"
                      checked={energyTimestepAdaptive}
                      onChange={(e) => updateParam("energy_timestep_adaptive", e.target.checked)}
                      className="w-4 h-4"
                    />
                    <label htmlFor="energy-timestep-adaptive" className="text-xs text-gray-300 cursor-pointer">
                      Timestep Adaptive (stronger penalty at low timesteps)
                    </label>
                  </div>

                  <div>
                    <label className="block text-xs text-gray-400 mb-1">
                      Penalty Mode
                    </label>
                    <select
                      value={energyPenaltyMode}
                      onChange={(e) => updateParam("energy_penalty_mode", e.target.value)}
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                    >
                      <option value="under">Under (one-sided, penalize only energy loss)</option>
                      <option value="abs">Absolute (two-sided, penalize any deviation)</option>
                    </select>
                  </div>

                  <div className="flex items-center space-x-2">
                    <input
                      type="checkbox"
                      id="energy-normalize-by-pixels"
                      checked={energyNormalizeByPixels}
                      onChange={(e) => updateParam("energy_normalize_by_pixels", e.target.checked)}
                      className="w-4 h-4"
                    />
                    <label htmlFor="energy-normalize-by-pixels" className="text-xs text-gray-300 cursor-pointer">
                      Normalize by Pixels (resolution-independent)
                    </label>
                  </div>
                </>
              )}
              </div>
            </div>

            {/* Unified Training Framework Settings */}
            <div className="bg-gray-800 p-3 rounded space-y-3">
              <div>
                <label className="block text-xs text-gray-300 font-semibold mb-2">
                  Unified Training Framework
                </label>
                <p className="text-xs text-gray-500 mb-3">
                  Configure noise process and prediction target for training
                </p>

                <div className="space-y-3">
                  <div>
                    <label className="block text-xs text-gray-400 mb-1">
                      Noise Process
                    </label>
                    <select
                      value={noiseProcess ?? ""}
                      disabled={noiseProcess === undefined}
                      onChange={(e) => updateParam("noise_process", e.target.value)}
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                    >
                      <option value="auto">Auto (detect from model)</option>
                      {isIris3BModel && noiseProcess !== undefined
                        && !["auto", "ddpm", "flow"].includes(noiseProcess) && (
                        <option value={noiseProcess} disabled>Unsupported restored value ({noiseProcess})</option>
                      )}
                      <option value="ddpm" disabled={isIris3BModel}>DDPM (Scheduled, for SDXL/SD1.5)</option>
                      <option value="flow">Flow Matching</option>
                    </select>
                    <p className="text-xs text-gray-500 mt-1">
                      How noise is added during training. Auto-detect uses model&apos;s original configuration.
                    </p>
                  </div>

                  <div>
                    <label className="block text-xs text-gray-400 mb-1">
                      Prediction Target
                    </label>
                    <select
                      value={predictionTarget ?? ""}
                      disabled={predictionTarget === undefined}
                      onChange={(e) => updateParam("prediction_target", e.target.value)}
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                    >
                      <option value="auto">Auto (detect from model)</option>
                      {isIris3BModel && predictionTarget !== undefined
                        && !["auto", "epsilon", "velocity", "sample"].includes(predictionTarget) && (
                        <option value={predictionTarget} disabled>Unsupported restored value ({predictionTarget})</option>
                      )}
                      <option value="epsilon" disabled={isIris3BModel}>Epsilon (predict noise)</option>
                      <option value="velocity">Velocity (predict direction)</option>
                      <option value="sample" disabled={isIris3BModel}>Sample (predict x₀)</option>
                    </select>
                    <p className="text-xs text-gray-500 mt-1">
                      What the model predicts during training. Auto-detect uses model&apos;s original configuration.
                    </p>
                  </div>

                  {isIris3BModel && <p className="text-xs text-amber-400">
                    Iris requires flow matching and velocity prediction. Other objectives
                    are rejected even when strict validation is off. For a restored recipe,
                    select Auto or the native objective above.
                  </p>}

                  {isIris3BModel && <div className="text-xs text-gray-400 space-y-1">
                    <p>Iris trains RGB pixels without a VAE. VAE dtype and SDXL crop conditioning are unused.
                      A restored VAE bundle or swap request must be cleared before training.</p>
                    <p>Saved latent cache modes resolve to live RGB processing for Full/LoRA and native Control.
                      No VAE latent disk cache is created; Control reuses the target image transforms.</p>
                    <p>The Qwen encoder stays frozen. Text, image and vision encoder learning rates do not apply;
                      use the DiT and conditioning adapter learning rate controls.</p>
                    {(params.bundle_vae === true || !!params.vae_swap_source
                      || !!params.sdxl_vae_type && !["none", "sdxl"].includes(String(params.sdxl_vae_type).trim().toLowerCase())) && (
                      <button type="button" disabled={loading || !schemaTrainingDefaults}
                        onClick={() => setParams(prev => ({ ...prev,
                          bundle_vae: schemaTrainingDefaults?.bundle_vae,
                          vae_swap_source: schemaTrainingDefaults?.vae_swap_source,
                          sdxl_vae_type: schemaTrainingDefaults?.sdxl_vae_type,
                        }))}
                        className="text-blue-300 underline disabled:opacity-50">
                        Clear restored VAE bundle and swap settings
                      </button>
                    )}
                  </div>}

                  {!vaeSwapUnsupported && trainingMethod === "full_finetune" && (
                    <VaeSwapSourceSelector
                      value={params.vae_swap_source ?? ""}
                      onChange={(source) => setParams(prev => ({
                        ...prev, vae_swap_source: source, sdxl_vae_type: "none",
                        bundle_vae: source && !prev.vae_swap_source
                          ? bundleVaeDefaultsByArch?.["_swapped"] ?? prev.bundle_vae
                          : prev.bundle_vae,
                      }))}
                      arch={baseModelArch || null}
                      baseModelPath={baseModelPath || null}
                    />
                  )}

                  {!vaeSwapUnsupported && trainingMethod === "full_finetune" && vaeSwapAdvisory && (
                    <p className="text-xs text-amber-400">{vaeSwapAdvisory.reason}</p>
                  )}

                  {!vaeSwapUnsupported && trainingMethod === "full_finetune"
                    && !!params.vae_swap_source && (
                    <div className="border border-gray-700 rounded p-2 space-y-2">
                      <p className="text-xs text-gray-400">
                        {baseModelArch === "acestep"
                          ? "Paired temporal calibration uses the target codec time grid and bounded audio windows from this run's dataset. Resume restores the saved bridges. RVQ conditioning keeps the original codec."
                          : "Paired spatial calibration uses the target VAE token grid. First swap calibrates from this run's dataset; resume restores the saved bridges. RGB VAEs discard alpha."}
                      </p>
                      {baseModelArch === "acestep" && (
                        <p className="text-xs text-amber-400">
                          ACE requires a bundled 48kHz stereo Oobleck codec and trainable DiT.
                          {params.bundle_vae === false && " Enable Bundle VAE before saving this run."}
                          {params.train_unet === false && " Enable DiT training before saving this run."}
                        </p>
                      )}
                      {(baseModelArch === "ltx2" || baseModelArch === "minimax_h3") && (
                        <p className="text-xs text-amber-400">
                          {baseModelArch === "ltx2" ? "LTX" : "H3"} requires a bundled RGB codec and trainable DiT. The target codec owns
                          spatial and temporal compression; the audio codec is retained.
                          {params.bundle_vae === false && " Enable Bundle VAE before saving this run."}
                          {params.train_unet === false && " Enable DiT training before saving this run."}
                        </p>
                      )}
                      {baseModelArch === "sensenova_sdxl_chimera" && (
                        <p className="text-xs text-amber-400">
                          Chimera requires the U-Net or Joint stage and a bundled RGB/RGBA VAE.
                          Source and target flow statistics are saved separately.
                          {params.bundle_vae === false && " Enable Bundle VAE before saving this run."}
                          {params.chimera_training_stage === "bridge_align"
                            && " Select U-Net or Joint; Bridge Alignment does not train the latent bridges."}
                        </p>
                      )}
                      {isMossImageModel && <p className="text-xs text-amber-400">MOSS starts a paired Full VAE swap from a native unequipped base with DiT training enabled. Packed weights require the materialization opt-in. Saved swaps restore their codec and calibrated parent IO.</p>}
                      <label className="block text-xs text-gray-400">
                        Initialization
                        <select value={params.vae_swap_new_channel_init ?? ""}
                          onChange={(e) => updateParam("vae_swap_new_channel_init",
                            e.target.value === "" ? undefined : e.target.value as "auto" | "zero" | "paired_spatial" | "paired_temporal")}
                          className="ml-2 bg-gray-800 border border-gray-600 rounded px-2 py-1">
                          <option value="">Default ({baseModelArch === "acestep" ? "paired temporal" : "paired spatial"})</option>
                          <option value="auto">Auto ({baseModelArch === "acestep" ? "paired temporal" : "paired spatial"})</option>
                          <option value="paired_spatial" disabled={baseModelArch === "acestep"}>Paired spatial</option>
                          <option value="paired_temporal" disabled={baseModelArch !== "acestep"}>Paired temporal (audio)</option>
                          <option value="zero" disabled={pixelSpaceMiniT2I || !["zimage", "krea2", "lens", "flux2", "anima", "sd15", "sdxl", "minit2i", "sensenova"].includes(baseModelArch || "")}>Legacy zero</option>
                        </select>
                      </label>
                      {!params.dit_structure_transition && <VaeSwapTokenPolicySelector
                        value={params.vae_swap_token_policy}
                        onChange={value => updateParam("vae_swap_token_policy", value)} />}
                      <label className="block text-xs text-gray-400">
                        Swap channel layout
                        <select value={params.vae_swap_channel_policy ?? ""}
                          onChange={e => updateParam("vae_swap_channel_policy", e.target.value === "" ? undefined : e.target.value as "auto" | "target" | "legacy")}
                          className="ml-2 bg-gray-800 border border-gray-600 rounded px-2 py-1">
                          <option value="">Default (from server)</option>
                          <option value="auto">Auto (target VAE channels)</option>
                          <option value="target">Target VAE channels</option>
                          {params.vae_swap_channel_policy === "legacy" && <option value="legacy" disabled>Legacy layout (restore only)</option>}
                        </select>
                        <span className="block mt-1">Fresh swaps use the target VAE channel count. Saved checkpoints retain their declared layout.</span>
                        {baseModelArch === "anima" && <span className="block mt-1">Fresh Anima swaps calibrate a clean prediction head with no output R. Calibration can soften the initial output.</span>}
                        <span className="block mt-1">A smaller channel count can change the initial output.</span>
                      </label>
                      {params.vae_swap_token_policy === "target_native" && ["zimage", "krea2", "anima", "qwen_image_21", "sd15", "sdxl", "lens", "flux2", "ming_image_01", "sensenova_sdxl_chimera"].includes(baseModelArch || "") && (
                        <p className="text-xs text-gray-400">
                          Fresh paired swaps to a stronger compression with at least as many latent channels
                          preserve calibrated Gaussian noise. Saved checkpoints keep their own noise policy.
                        </p>
                      )}
                      {params.vae_swap_token_policy === "target_native" && (pixelSpaceMiniT2I || baseModelArch === "sensenova") && (
                        <p className="text-xs text-gray-400">
                          Fresh paired swaps from pixel space also calibrate the input noise response.
                          Saved checkpoints keep their own noise policy.
                        </p>
                      )}
                      <label className="block text-xs text-gray-400">
                        {baseModelArch === "acestep" ? "Calibration audio clips" : (baseModelArch === "ltx2" || baseModelArch === "minimax_h3") ? "Calibration images/clips" : "Calibration images"}
                        <input type="number" min={2} max={256}
                          value={params.vae_swap_calibration_samples ?? ""}
                          placeholder="Default"
                          onChange={(e) => updateParam("vae_swap_calibration_samples",
                            e.target.value === "" ? undefined : Number(e.target.value))}
                          className="ml-2 bg-gray-800 border border-gray-600 rounded px-2 py-1" />
                      </label>
                      {baseModelArch !== "acestep" && <label className="block text-xs text-gray-400">
                        Target calibration resolution
                        <select value={params.vae_swap_calibration_resolution ?? ""}
                          onChange={(e) => updateParam("vae_swap_calibration_resolution",
                            e.target.value === "" ? undefined : Number(e.target.value) as 128 | 256 | 512 | 768 | 1024 | 1536)}
                          className="ml-2 bg-gray-800 border border-gray-600 rounded px-2 py-1">
                          <option value="">Default</option>
                          {[128, 256, 512, 768, 1024, 1536].map(size => <option key={size} value={size}>{size}</option>)}
                        </select>
                      </label>}
                      {(baseModelArch === "anima" || isMossImageModel) && (["vae_swap_io_lr_factor", "vae_swap_bridge_lr_factor"] as const).map(key => (
                        <label key={key} className="block text-xs text-gray-400">
                          {key === "vae_swap_io_lr_factor" ? "Latent IO LR factor" : "Codec correction LR factor"}
                          <input type="number" min={0} step={0.1}
                            value={params[key] ?? ""}
                            placeholder="Default"
                            onChange={(e) => updateParam(key, e.target.value === "" ? undefined : Number(e.target.value))}
                            className="ml-2 w-24 bg-gray-800 border border-gray-600 rounded px-2 py-1" />
                        </label>
                      ))}
                      {(baseModelArch === "anima" || isMossImageModel) && (
                        <p className="text-xs text-gray-400">
                          Auto/Target uses the replacement codec channel count, including smaller widths.
                          The IO factor scales target projections and spatial halos; the correction factor scales
                          codec biases and noise corrections. Saved checkpoints retain their layout.
                          {isMossImageModel && " MOSS binds these factors on resume; older codec optimizer layouts require a fresh run."}
                        </p>
                      )}
                    </div>
                  )}

                  {baseModelArch === "sensenova" && trainingMethod === "full_finetune"
                    && !!params.vae_swap_source && (
                    <div className="border border-gray-700 rounded p-2 space-y-2">
                      <label className="block text-xs text-gray-400">
                        Generation noise scale (SenseNova, swapped latent space)
                      </label>
                      <label className="flex items-center gap-2 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={!!params.sensenova_noise_scale_auto}
                          onChange={(e) => setParams(prev => ({
                            ...prev,
                            sensenova_noise_scale_auto: e.target.checked,
                            sensenova_noise_scale_gain: e.target.checked
                              ? 0 : prev.sensenova_noise_scale_gain,
                          }))}
                          className="w-3.5 h-3.5" />
                        <span className="text-xs text-gray-300">
                          Measure from this run&apos;s data at start
                        </span>
                      </label>
                      {!params.sensenova_noise_scale_auto && (
                        <div>
                          <label className="block text-xs text-gray-400 mb-1">
                            Gain (0 = keep the checkpoint&apos;s value)
                          </label>
                          <input
                            type="number" min={0} step="any"
                            value={params.sensenova_noise_scale_gain ?? 0}
                            onChange={(e) => updateParam(
                              "sensenova_noise_scale_gain",
                              parseFloat(e.target.value) || 0)}
                            className="w-full px-2 py-1 bg-gray-900 border border-gray-700 rounded text-xs" />
                        </div>
                      )}
                      <p className="text-xs text-gray-500">
                        The noise-scale formula carries no data-scale term, so the
                        checkpoint&apos;s constant encodes the RMS of the data it was
                        trained on. That distribution is unpublished; this repo&apos;s
                        training images stand in for it at 0.6842 in [-1,1]. A VAE
                        normalises to unit variance, so a swapped run trains at a
                        different signal-to-noise ratio than the schedule was
                        calibrated for, and 1 / 0.6842 = 1.462 restores it. The scale
                        is also a conditioning input, so a gain moves that too.
                        Written into the checkpoint, so training and inference read
                        one value; a checkpoint that already records a gain inherits
                        it rather than re-measuring.
                      </p>
                    </div>
                  )}

                  <div>
                    <label className="block text-xs text-gray-400 mb-1">
                      SDXL Text Encoder swap (SDXL only)
                    </label>
                    <select
                      value={params.sdxl_te_type ?? "none"}
                      onChange={(e) => updateParam("sdxl_te_type", e.target.value)}
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                    >
                      <option value="none">None (standard CLIP)</option>
                      <option value="siglip2_text">SigLIP2 text tower</option>
                      <option value="flan_t5">FLAN-T5</option>
                      <option value="qwen3">Qwen3</option>
                    </select>
                    {params.sdxl_te_type && params.sdxl_te_type !== "none" ? (
                      <div className="mt-2 grid grid-cols-2 gap-2">
                        <div>
                          <label className="block text-xs text-gray-400 mb-1">Hidden layer (-2=penultimate)</label>
                          <input type="number" value={params.sdxl_te_hidden_layer ?? -2}
                            onChange={(e) => updateParam("sdxl_te_hidden_layer", parseInt(e.target.value))}
                            className="w-full px-2 py-1 bg-gray-900 border border-gray-700 rounded text-xs" />
                        </div>
                        <div>
                          <label className="block text-xs text-gray-400 mb-1">Max token length</label>
                          <input type="number" min={16} value={params.sdxl_te_max_len ?? 256}
                            onChange={(e) => updateParam("sdxl_te_max_len", parseInt(e.target.value) || 256)}
                            className="w-full px-2 py-1 bg-gray-900 border border-gray-700 rounded text-xs" />
                        </div>
                        <label className="col-span-2 flex items-center gap-2 cursor-pointer">
                          <input type="checkbox" checked={!!params.sdxl_te_train_encoder}
                            onChange={(e) => updateParam("sdxl_te_train_encoder", e.target.checked)}
                            className="w-3.5 h-3.5" />
                          <span className="text-xs text-gray-300">
                            Train encoder body too (off = freeze TE, train bridge adapters only)
                          </span>
                        </label>
                      </div>
                    ) : null}
                    <p className="text-xs text-gray-500 mt-1">
                      Replaces CLIP with the selected encoder + trainable adapters bridging to
                      the U-Net (2048 / 1280). Produces a non-standard &quot;sdxl-custom&quot; checkpoint.
                    </p>
                  </div>

                  <div className="flex items-center space-x-2">
                    <input
                      type="checkbox"
                      id="strict-validation"
                      checked={Boolean(strictValidation)}
                      onChange={(e) => updateParam("strict_validation", e.target.checked)}
                      className="w-4 h-4"
                    />
                    <label htmlFor="strict-validation" className="text-xs text-gray-300 cursor-pointer">
                      Strict Validation (abort training if mismatch detected)
                    </label>
                  </div>
                  <p className="text-xs text-gray-500">
                    When enabled, training aborts if noise_process/prediction_target doesn&apos;t match model&apos;s config. When disabled, shows warning and continues.
                  </p>
                </div>
              </div>
            </div>

            <div>
              <label className="block text-xs text-gray-400 mb-1">Learning Rate</label>
              <input
                type="text"
                value={localLrText}
                onChange={(e) => setLocalLrText(e.target.value)}
                onBlur={(e) => {
                  const v = parseLearningRate(e.target.value);
                  if (v !== undefined) updateParam("learning_rate", v);
                }}
                placeholder="e.g., 1e-4"
                className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
              />
            </div>

            {/* Keep component rates beside the base LR. */}
            <div className="pt-3 mt-3 border-t border-gray-700">
              <h4 className="text-xs font-medium text-gray-400 mb-2">Trainable Components &amp; Learning Rates</h4>

            {/* Train toggles in 2 columns */}
            <div className="grid grid-cols-2 gap-3 mb-2">
              {/* Train U-Net */}
              <div className="flex items-center space-x-2" title={requiredValue("train_unet")?.reason}>
                <input
                  type="checkbox"
                  id="train-unet"
                  checked={trainingMethod === "controlnet" ? false : trainUnet}
                  onChange={(e) => updateParam("train_unet", e.target.checked)}
                  disabled={trainingMethod === "controlnet" || !!requiredValue("train_unet")}
                  className="w-4 h-4 disabled:opacity-50 disabled:cursor-not-allowed"
                />
                <label htmlFor="train-unet" className="text-xs text-gray-300 cursor-pointer">
                  {baseModelArch === "sd15" || baseModelArch === "sdxl" || baseModelArch === "sensenova_sdxl_chimera"
                    ? "Train U-Net" : "Train Denoiser / Transformer"}
                </label>
              </div>

              {/* Train Text Encoder */}
              {!textEncoderTrainingUnsupported && <div>
                <div className="flex items-center space-x-2" title={textEncoderTrainingUnsupported ?? textEncoderTrainingAdvisory?.reason}>
                  <input
                    type="checkbox"
                    id="train-text-encoder"
                    checked={trainTextEncoder && !textEncoderTrainingUnsupported}
                    onChange={(e) => {
                      const enabled = e.target.checked;
                      setParams(prev => ({ ...prev, train_text_encoder: enabled,
                        ...(isMossImageModel && prev.use_reference_images && enabled ? { text_encoding_mode: "onthefly_gpu" } : {}) }));
                    }}
                    disabled={!!textEncoderTrainingUnsupported}
                    className="w-4 h-4 disabled:opacity-50 disabled:cursor-not-allowed"
                  />
                  <label htmlFor="train-text-encoder" className="text-xs text-gray-300 cursor-pointer">
                    Train Text Encoder
                    {!textEncoderTrainingUnsupported && textEncoderTrainingAdvisory?.level === "high_memory" && ' (high memory)'}
                    {isMiniT2IModel(baseModelPath) && '(FLAN-T5)'}
                  </label>
                </div>
                {/* Advisory, not a refusal: the run is accepted either way. */}
                {!textEncoderTrainingUnsupported && textEncoderTrainingAdvisory && (
                  <p className="text-xs text-amber-400 mt-1">{textEncoderTrainingAdvisory.reason}</p>
                )}
                {isIris3BModel && trainingMethod === "relora" && (
                  <p className="text-xs text-gray-400 mt-1">ReLoRA merges adapters into floating base weights. Keep the adapter, companion merged base and complete checkpoint set together. Training previews use the merged base. For generation, load the companion base with its adapter; official-weight GPU acceptance is pending.</p>
                )}
                {isIris3BModel && trainingMethod === "controlnet" && trainTextEncoder && (
                  <p className="text-xs text-gray-400 mt-1">Control and the language decoder train together. Encoding runs live each step. Checkpoints bundle both components; resume requires their complete checkpoint set and matching local tokenizer/config assets.</p>
                )}
                {isIris3BModel && (trainingMethod === "full_finetune" || trainingMethod === "lora") && trainTextEncoder && (
                  <p className="text-xs text-gray-400 mt-1">Disable denoiser and bridge training for decoder-only training. Encoding runs live each step. {trainingMethod === "full_finetune" ? "Checkpoints include decoder weights;" : "LoRA checkpoints include decoder attention/MLP adapters;"} keep the local tokenizer/config package.</p>
                )}
              </div>}

            </div>

            {isMossImageModel && <div className="rounded border border-gray-700 p-3 space-y-2">
              <label className="flex gap-2 text-sm text-gray-300"><input type="checkbox" id="train-native-vision"
                checked={trainImageEncoder} onChange={event => {
                  const enabled = event.target.checked;
                  setParams(prev => ({ ...prev, train_image_encoder: enabled,
                    ...(enabled ? { use_reference_images: true, text_encoding_mode: "onthefly_gpu", train_vision_encoder: false, gradient_routing_ve: false, vision_encoder_path: "" } : {}) }));
                }} />Train native Qwen vision</label>
              <p className="text-xs text-gray-500">Requires explicit reference images and live encoding. Language and DiT updates remain independent. Full saves complete Qwen weights; LoRA, ReLoRA and Control train visual Linear adapters, keeping patch projection, position embeddings and norms frozen. ReLoRA requires FP32 weights, computation and factors; packed merge targets require explicit materialization.</p>
              {trainImageEncoder && <label className="block text-xs text-gray-400">Vision LR (empty = base LR)
                <input type="text" value={imageEncoderLr} onChange={event => setLocalImageEncoderLrText(event.target.value)}
                  onBlur={event => { const value = parseComponentLearningRate(event.target.value); if (value !== undefined) updateParam("image_encoder_lr", value); }}
                  className="w-full rounded bg-gray-900 px-2 py-1.5 mt-1" />
              </label>}
            </div>}

            {isMingImageModel && trainingMethod === "full_finetune" && (
              <MingConditionerTraining groups={params.ming_conditioner_groups} rates={params.ming_conditioner_lrs}
                trainTextEncoder={Boolean(trainTextEncoder)}
                onGroups={value => updateParam("ming_conditioner_groups", value)}
                onRates={value => updateParam("ming_conditioner_lrs", value)} />
            )}

            {/* U-Net Learning Rate */}
            {(trainUnet || (isIris3BModel && trainingMethod === "controlnet")) && (
              <div className="mb-3">
                <label className="block text-xs text-gray-400 mb-1">
                  {isIris3BModel && trainingMethod === "controlnet" ? "Control LR" : "Denoiser LR"} <span className="text-xs text-gray-500">(empty = use base LR)</span>
                </label>
                <input
                  type="text"
                  value={unetLr}
                  onChange={(e) => setLocalUnetLrText(e.target.value)}
                  onBlur={(e) => { const v = parseComponentLearningRate(e.target.value); if (v !== undefined) updateParam("unet_lr", v); }}
                  placeholder={`Default: ${learningRate} (e.g., 1e-4)`}
                  className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                />
              </div>
            )}

            {(trainingMethod === "lora" || trainingMethod === "full_finetune" || isMossImageModel && (trainingMethod === "relora" || trainingMethod === "controlnet")) &&
             (isQwenImage21Model || isAnimaModel(baseModelPath) || isMingImageModel || isMossImageModel || isIris3BModel) && (
              <div className="mb-3 space-y-2 rounded border border-gray-700 p-3">
                <label className="block text-xs text-gray-300">
                  Conditioning adapter ({isQwenImage21Model ? "Qwen txt_in" : isMingImageModel ? "Ming caption projection" : isMossImageModel ? "MOSS caption bridge" : "Anima LLM Adapter"})
                </label>
                <select
                  value={params.train_adapter == null ? "inherit" : String(params.train_adapter)}
                  onChange={(e) => updateParam("train_adapter", e.target.value === "inherit" ? null : e.target.value === "true")}
                  className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm"
                >
                  <option value="inherit">Architecture default</option>
                  <option value="true">Train adapter</option>
                  <option value="false">Freeze adapter</option>
                </select>
                <label className="block text-xs text-gray-400">Adapter LR (empty = architecture default)</label>
                <input
                  type="number"
                  min={0}
                  step="any"
                  value={params.adapter_lr ?? ""}
                  onChange={(e) => updateParam("adapter_lr", e.target.value === "" ? null : Number(e.target.value))}
                  className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm"
                />
                <p className="text-xs text-gray-500">
                  This is the bridge inside the denoiser, not the text encoder or LoRA algorithm.
                  Qwen and Ming LoRA default to frozen; enable this for projection-only training. Ming full fine-tune inherits DiT trainability unless overridden. Qwen full fine-tune and Anima retain their established adapter policy. Iris full/LoRA inherit DiT trainability; explicit Train adapter supports bridge-only training, and Freeze adapter excludes the bridge.
                  Qwen and Ming LoRA default to frozen; enable this for projection-only training. Ming full fine-tune and MOSS LoRA/full inherit DiT trainability unless overridden. MOSS Control keeps the caption bridge frozen by default; enable it to train caption LoRA with Control. Qwen full fine-tune and Anima retain their established adapter policy.
                </p>
              </div>
            )}

            {((isQwenImage21Model || isMingImageModel || isMossImageModel || isIris3BModel) && trainingMethod === "full_finetune" || isMossImageModel && (trainingMethod === "relora" || trainingMethod === "lora")) && (
              <label className="mb-3 flex items-start gap-2 text-xs text-gray-300">
                <input
                  type="checkbox"
                  checked={Boolean(params.full_finetune_dequantize_int8_base ?? DEFAULT_PARAMS.full_finetune_dequantize_int8_base)}
                  onChange={(e) => updateParam("full_finetune_dequantize_int8_base", e.target.checked)}
                  className="mt-0.5 h-4 w-4"
                />
                <span>Allow explicit quantized-base dequantization for Full or MOSS LoRA/LoHa/LoKr/DoRA/DoHa/DoKr and ordinary ReLoRA training. Ming supports INT8, E4M3 fallback and ConvRot in the DiT and trainable conditioner path; Qwen and MOSS support ConvRot. MOSS Full DiT/caption materialization follows component ownership; frozen targets stay packed. MOSS ReLoRA expands owned targets to FP32. MOSS LoRA/LoHa/LoKr and their weight-decomposed forms can start fresh with selected targets expanded, or inherit the saved declaration from an initializer or resume; it requires FP32 base/training/LoRA and mixed precision off. Starting weights retain quantization loss; memory use increases.</span>
              </label>
            )}

            {(isQwenImage21Model || isMingImageModel || isMossImageModel || isIris3BModel) && trainingMethod === "full_finetune" && (
              <div className="mb-3">
                <label className="block text-xs text-gray-400 mb-1">Inference export after normal completion</label>
                <select
                  value={params.training_export_format ?? DEFAULT_PARAMS.training_export_format}
                  onChange={(e) => updateParam("training_export_format", e.target.value as "none" | "int8_convrot")}
                  className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm"
                >
                  <option value="none">None</option>
                  <option value="int8_convrot">INT8 ConvRot</option>
                </select>
                <p className="text-xs text-gray-500 mt-1">The floating checkpoint remains available for exact resume. No periodic INT8 export is made. {isMossImageModel && "MOSS compresses DiT/caption blocks; bundled Qwen/VAE keep their stored precision."}</p>
              </div>
            )}

            {isMossImageModel && trainingMethod === "lora" && (
              <p className="mb-3 text-xs text-gray-400">
                Qwen-only MOSS adapters retain configured native U-Net structure and fixed gate/hybrid weights. The DiT stays outside the optimizer. Native structural adapters require U-Net application during generation; gate/hybrid payloads require strength 1 and no step range.
              </p>
            )}
            {isMossImageModel && trainingMethod === "relora" && (
              <p className="mb-3 text-xs text-gray-400">
                MOSS ReLoRA trains FP32 owned targets; packed targets require explicit materialization. Keep the merged-base resume companion and optimizer/state files to continue after a merge.
                Native bases can configure residual, gated or hybrid U-Net structure; new gate/hybrid weights can stay frozen during caption/Qwen-only training. Equipped U-Net and Parent sources inherit their saved structure without edits. Gate/hybrid payloads require generation strength 1 and no step range. Caption/Qwen-only training can also inherit an equipped U-Net with structural weights and gates frozen.
                Accumulated gradients merge at the first successful optimizer update after the interval is due; pending step intervals coalesce.
                Cumulative adapter rank and storage grow with each merge cycle.
              </p>
            )}
            {isMossImageModel && (
              <label className="mb-3 block text-xs text-gray-400">
                MOSS prompt token budget (including chat template; VAE uses native FP32)
                {trainingMethod === "lora" && weightDecompose && <span className="mt-1 block">DoRA requires a floating base checkpoint. Export a floating Full checkpoint before training DoRA from ConvRot weights.</span>}
                {trainingMethod === "lora" && <span className="mt-1 block">Parent-token LoRA inherits an equipped Full checkpoint; its parent IO stays frozen.</span>}
                <input type="number" min={1} max={4096} step={1}
                  value={params.moss_image_max_sequence_length ?? DEFAULT_PARAMS.moss_image_max_sequence_length}
                  onChange={(e) => { const value = Number(e.target.value); if (Number.isInteger(value) && value >= 1 && value <= 4096) updateParam("moss_image_max_sequence_length", value); }}
                  className="mt-1 w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm" />
              </label>
            )}

            {isMossImageModel && (trainingMethod === "lora" || trainingMethod === "relora") && (
              <label className="mb-3 block text-xs text-gray-400">
                MOSS adapter initialization (optional local path)
                <input type="text" value={params.moss_adapter_initialization_path ?? DEFAULT_PARAMS.moss_adapter_initialization_path}
                  onChange={e => updateParam("moss_adapter_initialization_path",e.target.value)}
                  className="mt-1 w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm" />
                <span className="mt-1 block">Start a new run from adapter weights with matching exported rank, alpha, scope, codec and base. Optimizer, EMA, REPA and ReLoRA history start fresh. Normal resume uses its saved state and does not need this file. For LoRA/ReLoRA, disabling text encoder training inherits and freezes existing Qwen adapter weights; DiT/caption scope must still match. Frozen Qwen keeps its original rank across ReLoRA merges.</span>
              </label>
            )}

            {isMossImageModel && trainingMethod === "full_finetune" && (
              <label className="mb-3 block text-xs text-gray-400">
                MOSS shared optimizer seed (optional local path)
                <input type="text" value={params.moss_optimizer_warmstart_path ?? DEFAULT_PARAMS.moss_optimizer_warmstart_path}
                  onChange={e => updateParam("moss_optimizer_warmstart_path",e.target.value)}
                  className="mt-1 w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm" />
                <span className="mt-1 block">New Full run with resident parameters or conventional host-gradient Block Swap, using explicit AdamW or Adafactor. The converted codec, structure, optimizer settings and unchanged initial weights must match. An explicit first refiner attach starts fresh; compatible inactive base moments remain parked for later mode changes. Newly parked state retains the target optimizer policy. MOSS Full can stage a fresh frozen refiner in base_only mode for later activation. Full refiner_only can stream its frozen DiT with H2D-only Block Swap; optimizer warmstart still requires resident or host-gradient execution. Its frozen INT8 DiT may keep packed storage with declared decoded-weight execution; materialization applies to owned weights. Shared moments transfer; IO moments, scheduler, EMA, dataset position and pending gradients start fresh. Normal resume uses its saved optimizer and does not need this file.</span>
              </label>
            )}

            {isMossImageModel && (
              <div className="mb-3 text-xs text-gray-400">
                <label className="mb-1 block">Frozen DiT FP8 weights (adapters / partial Full / ReLoRA)</label>
                <select value={params.fp8_base_dtype ?? (trainingDefaults?.fp8_base_dtype as string | null | undefined) ?? ""}
                  disabled={(trainingMethod === "lora" && weightDecompose && !mossControlText) || !trainingDefaults}
                  onChange={(e) => updateParam("fp8_base_dtype", e.target.value || null)}
                  className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm">
                  <option value="">Native floating / ConvRot base</option>
                  <option value="fp8_e4m3fn">FP8 E4M3FN</option>
                  <option value="fp8_e5m2">FP8 E5M2</option>
                </select>
                <p className="mt-1">Full updates and ReLoRA merges keep owned weights floating; FP8 applies to the frozen native Linear complement. Full needs a frozen component, skipped blocks or refiner-only mode. Saved adapters replay their frozen FP8 function during active windows. Full checkpoints preserve exact FP8 restoration; a fresh run can expand frozen weights, while resume requires the same scope and precision. Use automatic ConvRot execution. For training block swap, Full/ReLoRA support conventional host-gradient or merge-refresh streaming. H2D-only keeps LoRA/Control adapters resident; fused/grouped mutable slots retain their GAS1/no-EMA limits. Generation retains the original base for switching and may use more memory. GPU speed, memory and quality are unverified.</p>
                {params.fp8_base_dtype && <button type="button" className="mt-1 underline" onClick={() => updateParam("fp8_base_dtype", null)}>Clear FP8 base request</button>}
              </div>
            )}

            {/* Text Encoder Learning Rates */}
            {effectiveTrainTextEncoder && (
              <div className="space-y-2">
                <div>
                  <label className="block text-xs text-gray-400 mb-1">
                    Text Encoder LR <span className="text-xs text-gray-500">(base, empty = use base LR)</span>
                  </label>
                  <input
                    type="text"
                    value={textEncoderLr}
                    onChange={(e) => setLocalTextEncoderLrText(e.target.value)}
                    onBlur={(e) => { const v = parseComponentLearningRate(e.target.value); if (v !== undefined) updateParam("text_encoder_lr", v); }}
                    placeholder={`Default: ${learningRate} (e.g., 1e-5)`}
                    className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                  />
                </div>

                {/* SDXL-specific TE1/TE2 in 2 columns */}
                {(baseModelArch === "sdxl" || baseModelArch === "sensenova_sdxl_chimera") &&
                <div className="pl-3 space-y-2 border-l-2 border-gray-700">
                  <p className="text-xs text-gray-500">SDXL: Individual TEs (optional)</p>

                  <div className="grid grid-cols-2 gap-3">
                    {/* TE1 LR (CLIP-L) */}
                    <div>
                      <label className="block text-xs text-gray-400 mb-1">
                        TE1 LR <span className="text-xs text-gray-500">(CLIP-L)</span>
                      </label>
                      <input
                        type="text"
                        value={textEncoder1Lr}
                        onChange={(e) => setLocalTextEncoder1LrText(e.target.value)}
                        onBlur={(e) => { const v = parseComponentLearningRate(e.target.value); if (v !== undefined) updateParam("text_encoder_1_lr", v); }}
                        placeholder={`Default: ${textEncoderLr || learningRate}`}
                        className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                      />
                    </div>

                    {/* TE2 LR (CLIP-G) */}
                    <div>
                      <label className="block text-xs text-gray-400 mb-1">
                        TE2 LR <span className="text-xs text-gray-500">(CLIP-G)</span>
                      </label>
                      <input
                        type="text"
                        value={textEncoder2Lr}
                        onChange={(e) => setLocalTextEncoder2LrText(e.target.value)}
                        onBlur={(e) => { const v = parseComponentLearningRate(e.target.value); if (v !== undefined) updateParam("text_encoder_2_lr", v); }}
                        placeholder={`Default: ${textEncoderLr || learningRate}`}
                        className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                      />
                    </div>
                  </div>
                </div>}
              </div>
            )}

            {/* Vision Encoder LR — shown only when VE is selected on SD/SDXL */}
            {((visionEncoderPath && isSDOrSDXLModel(baseModelPath)) || isMossImageModel) && (
              <div className="mt-3 pt-3 border-t border-gray-700 space-y-2">
                <div className="flex items-center space-x-2">
                  <input
                    type="checkbox"
                    id="train-vision-encoder"
                    checked={trainVisionEncoder}
                    onChange={(e) => {
                      const enabled = e.target.checked;
                      if (isMossImageModel) setParams(prev => ({ ...prev, train_vision_encoder: enabled,
                        ...(enabled ? { use_reference_images: true, text_encoding_mode: "onthefly_gpu", train_image_encoder: false } : {}) }));
                      else updateParam("train_vision_encoder", enabled);
                    }}
                    className="w-4 h-4 text-blue-600 bg-gray-700 border-gray-600 rounded focus:ring-blue-500"
                  />
                  <label htmlFor="train-vision-encoder" className="text-xs text-gray-300 cursor-pointer">
                    Train Vision Encoder
                  </label>
                </div>
                {trainVisionEncoder && (
                  <div>
                    <label className="block text-xs text-gray-400 mb-1">
                      VE LR <span className="text-xs text-gray-500">(empty = use text encoder LR)</span>
                    </label>
                    <input
                      type="text"
                      value={visionEncoderLr}
                      onChange={(e) => setLocalVisionEncoderLrText(e.target.value)}
                      onBlur={(e) => { const v = parseComponentLearningRate(e.target.value); if (v !== undefined) updateParam("vision_encoder_lr", v); }}
                      placeholder={`Default: ${textEncoderLr || learningRate}`}
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                    />
                  </div>
                )}
                {effectiveTrainTextEncoder && (
                  <div className="flex items-center space-x-2">
                    <input
                      type="checkbox"
                      id="gradient-routing-ve"
                      checked={!!gradientRoutingVE}
                      onChange={(e) => updateParam("gradient_routing_ve", e.target.checked)}
                      className="w-4 h-4 text-blue-600 bg-gray-700 border-gray-600 rounded focus:ring-blue-500"
                    />
                    <label htmlFor="gradient-routing-ve" className="text-xs text-gray-300 cursor-pointer">
                      Block text-encoder gradients on reference items
                    </label>
                  </div>
                )}
              </div>
            )}

            </div>

            {lrSettings && <>
            <div>
              <label className="block text-xs text-gray-400 mb-1">LR Scheduler</label>
              <select
                value={lrScheduler}
                onChange={(e) => updateParam("lr_scheduler", e.target.value)}
                className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
              >
                {LR_SCHEDULER_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>{opt.label}</option>
                ))}
                {/* Accepted, not offered: it is the same curve as Constant. Shown
                    only so an older run that stored it does not read as blank. */}
                {lrScheduler === "constant_with_warmup" && (
                  <option value="constant_with_warmup">Constant with Warmup</option>
                )}
              </select>
              <p className="text-xs text-gray-500 mt-1">
                {trainingMethod === "relora"
                  ? "ReLoRA ignores this selection: its schedule is a cosine that restarts with a warmup at every merge. Its live curve is available after training starts. LR Warmup Steps, Restart Warmup Steps and LR Floor Ratio do apply to it."
                  : (LR_SCHEDULER_OPTIONS.find((o) => o.value === lrScheduler)?.note ??
                     "Warmup, then holds the base LR. Same curve as Constant.")}
              </p>
            </div>

            <div>
              <label className="block text-xs text-gray-400 mb-1">LR Warmup Steps</label>
              <NumberInput
                value={lrSettings.lr_warmup_steps}
                onCommit={(v) => updateParam("lr_warmup_steps", v)}
                defaultValue={trainingDefaults?.lr_warmup_steps as number | undefined}
                min={0}
                step={1}
                parse="int"
                className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              {usesLearningRateSchedule(lrSettings, "plateau_cosine_floor") && (
                <div>
                  <label className="block text-xs text-gray-400 mb-1">Decay Start Ratio</label>
                  <NumberInput
                    value={lrSettings.lr_decay_start_ratio}
                    onCommit={(v) => updateParam("lr_decay_start_ratio", v)}
                    defaultValue={trainingDefaults?.lr_decay_start_ratio as number | undefined}
                    min={0}
                    max={1}
                    step="any"
                    parse="float"
                    className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                  />
                  <p className="text-xs text-gray-500 mt-1">Fraction of total steps where the plateau ends</p>
                </div>
              )}
              {/* Every schedule but Constant decays to this floor -- including
                  ReLoRA's, whose lr_scheduler value is ignored. */}
              {(trainingMethod === "relora" || hasLearningRateDecay(lrSettings)) && (
                <div>
                  <label className="block text-xs text-gray-400 mb-1">LR Floor Ratio</label>
                  <NumberInput
                    value={lrSettings.lr_floor_ratio}
                    onCommit={(v) => updateParam("lr_floor_ratio", v)}
                    defaultValue={trainingDefaults?.lr_floor_ratio as number | undefined}
                    min={0}
                    max={1}
                    step="any"
                    parse="float"
                    className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                  />
                  <p className="text-xs text-gray-500 mt-1">Floor as a fraction of base LR (held after decay)</p>
                </div>
              )}
              {usesLearningRateSchedule(lrSettings, "wsd") && (
                <>
                  <div>
                    <label className="block text-xs text-gray-400 mb-1">Decay Start Step</label>
                    <NumberInput
                      value={lrSettings.lr_decay_start_step}
                      onCommit={(v) => updateParam("lr_decay_start_step", v)}
                      defaultValue={trainingDefaults?.lr_decay_start_step as number | undefined}
                      min={0}
                      step={1}
                      parse="int"
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                    />
                    <p className="text-xs text-gray-500 mt-1">
                      Training step the plateau ends at, counted like Total Steps (both are
                      divided by Gradient Accumulation Steps). 0 = the config never starts
                      the decay; send &quot;Decay now&quot; to the running run instead.
                    </p>
                  </div>
                  <div>
                    <label className="block text-xs text-gray-400 mb-1">Decay Steps</label>
                    <NumberInput
                      value={lrSettings.lr_decay_steps}
                      onCommit={(v) => updateParam("lr_decay_steps", v)}
                      defaultValue={trainingDefaults?.lr_decay_steps as number | undefined}
                      min={0}
                      step={1}
                      parse="int"
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                    />
                    <p className="text-xs text-gray-500 mt-1">
                      How long the decay runs, counted like Total Steps. 0 = to the end of
                      the run. A length in steps is not stretched if total steps is raised
                      later.
                    </p>
                  </div>
                  <div>
                    <label className="block text-xs text-gray-400 mb-1">Decay Shape</label>
                    <select
                      value={lrSettings.lr_decay_shape}
                      onChange={(e) => updateParam("lr_decay_shape", e.target.value)}
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                    >
                      <option value="cosine">Cosine</option>
                      <option value="linear">Linear</option>
                      <option value="rex">REX</option>
                    </select>
                    <p className="text-xs text-gray-500 mt-1">
                      Also the shape a &quot;Decay now&quot; command uses, under any scheduler.
                    </p>
                  </div>
                </>
              )}
              {usesLearningRateSchedule(lrSettings, "cosine_with_restarts") && (
                <>
                  <div>
                    <label className="block text-xs text-gray-400 mb-1">Cycle Steps</label>
                    <NumberInput
                      value={lrSettings.lr_cycle_steps}
                      onCommit={(v) => updateParam("lr_cycle_steps", v)}
                      defaultValue={trainingDefaults?.lr_cycle_steps as number | undefined}
                      min={0}
                      step={1}
                      parse="int"
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                    />
                    <p className="text-xs text-gray-500 mt-1">
                      Length of one cosine cycle, counted like Total Steps. 0 = one cycle
                      over the whole run, which is a plain cosine.
                    </p>
                  </div>
                  <div>
                    <label className="block text-xs text-gray-400 mb-1">Cycle Peak Decay</label>
                    <NumberInput
                      value={lrSettings.lr_cycle_peak_decay}
                      onCommit={(v) => updateParam("lr_cycle_peak_decay", v)}
                      defaultValue={trainingDefaults?.lr_cycle_peak_decay as number | undefined}
                      min={0.01}
                      max={1}
                      step="any"
                      parse="float"
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                    />
                    <p className="text-xs text-gray-500 mt-1">
                      Cycle i peaks at this value to the power i. 1.0 = every restart
                      returns to the base LR.
                    </p>
                  </div>
                </>
              )}
            </div>

            {/* Layer-wise LR decay. Hidden where the backend says the
                architecture's blocks have no forward order to be deep in. */}
            {!layerDecayUnsupported && lrLayerDecay !== undefined && (
              <div>
                <label className="block text-xs text-gray-400 mb-1">Layer-wise LR Decay</label>
                <NumberInput
                  value={lrLayerDecay}
                  onCommit={(v) => updateParam("lr_layer_decay", v)}
                  defaultValue={trainingDefaults?.lr_layer_decay as number | undefined}
                  min={0.01}
                  max={1}
                  step="any"
                  parse="float"
                  className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                />
                <p className="text-xs text-gray-500 mt-1">
                  Block at depth d of n trains at lr x this^(n-1-d): the last block keeps
                  the group&apos;s rate, earlier ones are scaled down. Anything outside the
                  block stack stays at 1.0. 1.0 = uniform.
                  {!isMossImageModel && <> Not available with Fused Optimizer Groups.
                    Changing the group structure starts with fresh optimizer moments.</>}
                  {isMossImageModel && trainingMethod === "controlnet" && <>
                    Control residual blocks follow the matching DiT depth; the conditioning encoder keeps its base rate.
                    Exact continuation requires the same depth policy and factor; older unmapped Control states need a fresh run.
                  </>}
                </p>
              </div>
            )}

            <details className="rounded border border-gray-700 bg-gray-900/40 p-2">
              <summary className="text-xs text-gray-400 cursor-pointer">
                Per-component LR schedules{lrGroupSchedules && Object.keys(lrGroupSchedules).length > 0
                  ? ` (${Object.keys(lrGroupSchedules).length} set)` : " (off)"}
              </summary>
              <p className="text-xs text-gray-500 mt-2">
                Give a component a different schedule NAME. Warmup, floor, decay and cycle
                values stay run-wide, and so does the decay/cancel command. A component this
                run has no optimizer group for is reported in the run&apos;s warnings. The
                preview below includes configured component curves. Ignored by ReLoRA.
                {!isMossImageModel && <> Not available with Fused Optimizer Groups.</>}
              </p>
              <div className="grid grid-cols-2 gap-3 mt-2">
                {["unet", "text_encoder", "text_encoder_1", "text_encoder_2", "vision_encoder",
                  ...(isMossImageModel ? ["adapter", "controlnet"] : [])].map((component) => (
                  <div key={component}>
                    <label className="block text-xs text-gray-400 mb-1">{component}</label>
                    <select
                      value={lrGroupSchedules?.[component] ?? ""}
                      onChange={(e) => {
                        const next: Record<string, string> = { ...(lrGroupSchedules ?? {}) };
                        if (e.target.value) next[component] = e.target.value;
                        else delete next[component];
                        updateParam("lr_group_schedules",
                          Object.keys(next).length > 0 ? next : null);
                      }}
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                    >
                      <option value="">Run default ({lrScheduler})</option>
                      {LR_SCHEDULER_OPTIONS.map((opt) => (
                        <option key={opt.value} value={opt.value}>{opt.label}</option>
                      ))}
                    </select>
                  </div>
                ))}
              </div>
            </details>

            {trainingMethod !== "relora" && <div className="rounded border border-gray-700 bg-gray-900/60 p-2">
              <div className="flex items-baseline justify-between">
                <span className="text-xs text-gray-400">Schedule preview</span>
                <span className="text-xxs text-gray-500">
                  {lrPreview
                    ? `${lrPreview.scheduler_total_steps.toLocaleString()} optimizer steps`
                    : ""}
                </span>
              </div>
              {lrPreviewError ? (
                <p className="text-xs text-red-400 mt-1">{lrPreviewError}</p>
              ) : (
                <svg
                  viewBox="0 0 100 100"
                  preserveAspectRatio="none"
                  className="w-full h-20 mt-1"
                >
                  <line x1="0" y1="0" x2="100" y2="0" stroke="#374151" strokeWidth="1"
                        vectorEffect="non-scaling-stroke" />
                  <line x1="0" y1="100" x2="100" y2="100" stroke="#374151" strokeWidth="1"
                        vectorEffect="non-scaling-stroke" />
                  {!!lrPreview && lrPreview.floor_ratio > 0 && (
                    <line
                      x1="0" y1={100 - lrPreview.floor_ratio * 100}
                      x2="100" y2={100 - lrPreview.floor_ratio * 100}
                      stroke="#4b5563" strokeWidth="1" strokeDasharray="4 3"
                      vectorEffect="non-scaling-stroke"
                    />
                  )}
                  {lrPreviewPaths.map((path, index) => <path key={lrPreviewCurves[index].label} d={path} fill="none"
                    stroke={lrPreviewColors[index % lrPreviewColors.length]} strokeWidth="1.5" vectorEffect="non-scaling-stroke" />)}
                </svg>
              )}
              <div className="flex flex-wrap gap-3 text-xxs mt-1">
                {lrPreviewCurves.map((curve, index) => <span key={curve.label} style={{ color: lrPreviewColors[index % lrPreviewColors.length] }}>
                  {curve.label}: {curve.preview.lr_scheduler}
                </span>)}
              </div>
              <p className="text-xxs text-gray-500 mt-1">
                Multiplier on the base LR, 0 at the bottom and 1 at the top, sampled by the
                backend. {useEpochs
                  ? "Epoch mode: the run's total step count is computed at start, so this uses the Total Steps box."
                  : ""}
              </p>
            </div>}

            {lrSettings.lr_warmup_steps > 0 && (
              <div>
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={lrSettings.rewarmup_on_optimizer_reset}
                    onChange={(e) => updateParam("rewarmup_on_optimizer_reset", e.target.checked)}
                    className="w-3.5 h-3.5"
                  />
                  <span className="text-xs text-gray-400">Re-apply warmup if a resume resets the optimizer</span>
                </label>
                <p className="text-xs text-gray-500 mt-1">
                  When a resume finds no usable optimizer state, the schedule has already
                  advanced past its warmup. This re-applies the {lrSettings.lr_warmup_steps}-step ramp
                  from the resumed step without moving the schedule.
                </p>
              </div>
            )}

            </>}

            <div className="space-y-2">
              <div className="flex items-center space-x-2">
                <input
                  type="checkbox"
                  id="use-ema"
                  checked={!!useEma}
                  onChange={(e) => updateParam("use_ema", e.target.checked)}
                  disabled={useEma === undefined || !!requiredValue("use_ema")}
                  title={requiredValue("use_ema")?.reason}
                  className="w-4 h-4 disabled:opacity-60"
                />
                <label htmlFor="use-ema" className="text-xs text-gray-300 cursor-pointer">
                  Weight EMA
                </label>
              </div>
              <RequiredValueNote entry={requiredValue("use_ema")} />
              <p className="text-xs text-gray-500">
                Maintains an exponential moving average of the trained weights and saves it
                as a separate, loadable checkpoint alongside each normal checkpoint
                (run name suffix &quot;_ema&quot;).
              </p>
              {isIris3BModel && trainingMethod === "relora" && useEma && (
                <p className="text-xs text-amber-400">
                  Iris ReLoRA EMA keeps dense FP32 weights, including enabled text-encoder targets.
                  Allow extra RAM/VRAM at 4 bytes per averaged parameter and larger checkpoints.
                </p>
              )}
              {useEma && emaDecay !== undefined && emaUpdateEvery !== undefined && emaDevice !== undefined && (
                <div className="grid grid-cols-3 gap-3">
                  <div>
                    <label className="block text-xs text-gray-400 mb-1">EMA Decay</label>
                    <NumberInput
                      value={emaDecay}
                      onCommit={(v) => updateParam("ema_decay", v)}
                      defaultValue={schemaTrainingDefaults?.ema_decay}
                      min={0}
                      max={1}
                      step="any"
                      parse="float"
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                    />
                  </div>
                  <div>
                    <label className="block text-xs text-gray-400 mb-1">Update Every N Optimizer Steps</label>
                    <NumberInput
                      value={emaUpdateEvery}
                      onCommit={(v) => updateParam("ema_update_every", Math.max(1, Math.round(v)))}
                      defaultValue={schemaTrainingDefaults?.ema_update_every}
                      min={1}
                      step={1}
                      parse="int"
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                    />
                    <p className="text-xs text-gray-500 mt-1">Decay is raised to the power N. The update cadence is preserved when resuming training.</p>
                  </div>
                  <div>
                    <label className="block text-xs text-gray-400 mb-1">Shadow Device</label>
                    <select
                      value={emaDevice}
                      onChange={(e) => updateParam("ema_device", e.target.value)}
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                    >
                      <option value="cpu">CPU (no extra VRAM)</option>
                      <option value="cuda">CUDA (no sync, uses VRAM)</option>
                    </select>
                  </div>
                </div>
              )}
            </div>

            {/* Optimizer Selection */}
            <div className="space-y-3">
              <div>
                <label className="block text-xs text-gray-400 mb-1">Optimizer</label>
                <select
                  value={optimizer}
                  onChange={(e) => updateParam("optimizer", e.target.value)}
                  disabled={!!requiredValue("optimizer")
                            && !requiredValue("optimizer")!.values}
                  title={requiredValue("optimizer")?.reason}
                  className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500 disabled:opacity-60"
                >
                  {/* Narrowed to the admitted set when the backend constrains
                      it, so the list never offers a value the run is refused
                      for. One admitted value also disables the control. */}
                  {requiredValue("optimizer") ? (
                    (requiredValue("optimizer")!.values
                     ?? [requiredValue("optimizer")!.value]).map((v) => (
                      <option key={String(v)} value={String(v)}>
                        {OPTIMIZER_CONFIGS[String(v)]?.label ?? String(v)}
                      </option>
                    ))
                  ) : (
                    <>
                  <option value="adamw">AdamW</option>
                  <option value="adamw8bit">AdamW 8-bit</option>
                  <option value="adamw8bit_ringbuffer">AdamW 8-bit Ring Buffer</option>
                  <option value="lion8bit">Lion 8-bit</option>
                  <option value="lion8bit_ringbuffer">Lion 8-bit Ring Buffer</option>
                  <option value="adafactor">Adafactor</option>
                    </>
                  )}
                </select>
                <RequiredValueNote entry={requiredValue("optimizer")} />
                {isMossImageModel && <p className="text-xs text-amber-400 mt-1">MOSS stops on optimizer initialization errors. Fix the reported dependency or configuration and retry. Adafactor uses its fixed no-momentum/epsilon policy. Adam uses beta/epsilon controls; Lion uses beta controls.</p>}
                <p className="text-xs text-gray-500 mt-1">
                  {optimizer === "adafactor" && "Adaptive learning rate"}
                  {optimizer === "lion8bit" && "Sign-based momentum, 8-bit quantization"}
                  {optimizer === "lion8bit_ringbuffer" && "Sign-based momentum, 8-bit quantization, CPU state allocation"}
                  {optimizer === "adamw8bit_ringbuffer" && "8-bit quantization, CPU state allocation"}
                  {optimizer === "adamw8bit" && "8-bit quantization"}
                  {optimizer === "adamw" && "Full precision"}
                </p>
              </div>

              {/* Optimizer Options */}
              <div className="grid grid-cols-2 gap-3">
                {/* No "Paged (CPU offload)" checkbox: paging is selected by the
                    optimizer name (paged_adamw / paged_adamw8bit /
                    paged_lion8bit), which this dropdown does not offer. The
                    checkbox set a flag no trainer read. */}

                {/* cautious option (Ring Buffer optimizers only) */}
                {OPTIMIZER_CONFIGS[optimizer]?.supportsCautious && (
                  <div className="flex items-center space-x-2">
                    <input
                      type="checkbox"
                      id="optimizer-cautious"
                      checked={optimizerCautious}
                      onChange={(e) => {
                        updateParam("optimizer_cautious", e.target.checked);
                        for (const key of disabledOptimizerFlags("optimizer_cautious", e.target.checked)) updateParam(key, false);
                      }}
                      className="w-4 h-4"
                    />
                    <label htmlFor="optimizer-cautious" className="text-xs text-gray-300 cursor-pointer">
                      Cautious (sign mask)
                    </label>
                  </div>
                )}

                {/* Lion Schedule-Free is refused by the optimizer. */}
                {OPTIMIZER_CONFIGS[optimizer]?.supportsScheduleFree && (
                  <div className="space-y-2">
                    <div className="flex items-center space-x-2">
                      <input
                        type="checkbox"
                        id="optimizer-schedule-free"
                        checked={optimizerScheduleFree}
                        disabled={optimizer !== "adamw8bit_ringbuffer"}
                        onChange={(e) => {
                          updateParam("optimizer_schedule_free", e.target.checked);
                          for (const key of disabledOptimizerFlags("optimizer_schedule_free", e.target.checked)) updateParam(key, false);
                        }}
                        className="w-4 h-4"
                      />
                      <label htmlFor="optimizer-schedule-free" className="text-xs text-gray-300 cursor-pointer">
                        Schedule-Free (learning rate scheduling)
                      </label>
                    </div>

                    {optimizerScheduleFree && (
                      <div className="ml-6 space-y-2 border-l-2 border-gray-600 pl-3">
                        {/* RAdam toggle */}
                        <div className="flex items-center gap-2">
                          <input
                            type="checkbox"
                            id="optimizer-use-radam"
                            checked={optimizerUseRadam}
                            onChange={(e) => updateParam("optimizer_use_radam", e.target.checked)}
                            className="w-4 h-4"
                          />
                          <label htmlFor="optimizer-use-radam" className="text-xs text-gray-300 cursor-pointer">
                            Use RAdam (Rectified Adam)
                          </label>
                        </div>

                        {/* Schedule-Free r (hidden when RAdam is enabled) */}
                        {!optimizerUseRadam && (
                          <div>
                            <label className="block text-xs text-gray-400 mb-1">r (warmup parameter)</label>
                            <input
                              type="text"
                              value={optimizerScheduleFreeR}
                              onChange={(e) => setLocalScheduleFreeRText(e.target.value)}
                              onBlur={(e) => { const v = parseFloat(e.target.value); if (!isNaN(v)) updateParam("optimizer_schedule_free_r", v); }}
                              className="w-full px-2 py-1 bg-gray-800 border border-gray-600 rounded text-xs focus:outline-none focus:border-blue-500"
                            />
                            <p className="text-xs text-gray-500 mt-1">Default: 0.0 (no warmup)</p>
                          </div>
                        )}

                        {/* Schedule-Free weight_lr_power */}
                        <div>
                          <label className="block text-xs text-gray-400 mb-1">Weight LR Power</label>
                          <input
                            type="text"
                            value={optimizerScheduleFreeWeightLrPower}
                            onChange={(e) => setLocalScheduleFreeWeightLrPowerText(e.target.value)}
                            onBlur={(e) => { const v = parseFloat(e.target.value); if (!isNaN(v)) updateParam("optimizer_schedule_free_weight_lr_power", v); }}
                            className="w-full px-2 py-1 bg-gray-800 border border-gray-600 rounded text-xs focus:outline-none focus:border-blue-500"
                          />
                          <p className="text-xs text-gray-500 mt-1">Default: 2.0</p>
                        </div>
                      </div>
                    )}
                  </div>
                )}

                {!OPTIMIZER_CONFIGS[optimizer]?.supportsScheduleFree && (
                  optimizerScheduleFree || optimizerUseRadam || (schemaTrainingDefaults && (
                    (params.optimizer_schedule_free_r !== undefined
                      && params.optimizer_schedule_free_r !== schemaTrainingDefaults.optimizer_schedule_free_r)
                    || (params.optimizer_schedule_free_weight_lr_power !== undefined
                      && params.optimizer_schedule_free_weight_lr_power !== schemaTrainingDefaults.optimizer_schedule_free_weight_lr_power)
                  ))
                ) && (
                  <div className="text-xs text-amber-400">
                    This restored recipe contains Schedule-Free options for an unsupported optimizer.
                    Choose AdamW 8-bit Ring Buffer or
                    <button type="button" className="underline ml-1" disabled={!schemaTrainingDefaults}
                      onClick={() => {
                        if (!schemaTrainingDefaults) return;
                        updateParam("optimizer_schedule_free", schemaTrainingDefaults.optimizer_schedule_free);
                        updateParam("optimizer_use_radam", schemaTrainingDefaults.optimizer_use_radam);
                        updateParam("optimizer_schedule_free_r", schemaTrainingDefaults.optimizer_schedule_free_r);
                        updateParam("optimizer_schedule_free_weight_lr_power", schemaTrainingDefaults.optimizer_schedule_free_weight_lr_power);
                        setLocalScheduleFreeRText(String(schemaTrainingDefaults.optimizer_schedule_free_r ?? ""));
                        setLocalScheduleFreeWeightLrPowerText(String(schemaTrainingDefaults.optimizer_schedule_free_weight_lr_power ?? ""));
                      }}>reset Schedule-Free options</button>.
                  </div>
                )}

                {/* Iris LoRA rounding follows trainable adapter dtype. */}
                {optimizer !== "adamw" && (() => {
                  const forcedBf16 = FORCED_BF16_ARCHITECTURES.has(
                    getModelArchitecture(baseModelPath) ?? ""
                  );
                  const iris = getModelArchitecture(baseModelPath) === "iris_3b";
                  const parameterDtype = iris && trainingMethod !== "full_finetune" ? loraDtype : weightDtype;
                  const bf16Params = iris
                    ? parameterDtype === "bf16"
                    : forcedBf16 || weightDtype === "bf16" || trainingDtype === "bf16";
                  return (
                    <div className="col-span-2">
                      <label className={`block text-xs mb-1 ${bf16Params ? "text-gray-300" : "text-gray-500"}`}>
                        Stochastic Rounding (BF16 parameters)
                      </label>
                      <select
                        disabled={!bf16Params}
                        value={optimizerStochasticRounding}
                        onChange={(e) => {
                          const v = e.target.value;
                          updateParam(
                            "optimizer_stochastic_rounding",
                            v === "on" ? true : v === "off" ? false : null
                          );
                        }}
                        className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs"
                      >
                        <option value="auto">Default (On)</option>
                        <option value="on">On</option>
                        <option value="off">Off</option>
                      </select>
                      <p className="text-xs text-gray-500 mt-1">
                        {iris
                          ? bf16Params
                            ? "Rounds BF16 trainable updates stochastically. Iris enables BF16 rounding unless explicitly Off. Mixed base/LoRA dtypes require compatible autocast. Adafactor uses the shared per-parameter implementation when On. Running rounding consumes RNG; new Iris checkpoints restore its stream on resume."
                            : `Unavailable for ${parameterDtype?.toUpperCase() ?? "unset"} trainable parameters. Iris LoRA uses LoRA dtype; full fine-tuning uses weight dtype. Set that dtype to BF16 to enable rounding.`
                          : bf16Params
                            ? "Rounds each BF16 parameter update up or down with probability equal to its fractional part. Without it, an update smaller than half a BF16 step is rounded away every step and the weight never changes. On unless set to Off; SenseNova and YuE2 full fine-tunes refuse Off."
                            : `Unavailable: this run's parameters are ${(weightDtype ?? "").toUpperCase()}. Stochastic rounding applies to BF16 parameters only. Set the weight or training dtype to BF16 to enable it.`}
                      </p>
                    </div>
                  );
                })()}

                {optimizer === "adamw" && params.optimizer_stochastic_rounding === true && (
                  <p className="col-span-2 text-xs text-amber-400">
                    This recipe requests stochastic rounding, but ordinary AdamW cannot apply it.
                    Choose a supported optimizer or
                    <button type="button" className="underline ml-1" disabled={!schemaTrainingDefaults}
                      onClick={() => {
                        if (schemaTrainingDefaults) updateParam("optimizer_stochastic_rounding", schemaTrainingDefaults.optimizer_stochastic_rounding);
                      }}>reset to the schema default</button>.
                  </p>
                )}

                {isIris3BModel && !optimizer.endsWith("_ringbuffer") && params.optimizer_state_host_resident === true && (
                  <p className="col-span-2 text-xs text-amber-400">
                    This optimizer cannot use the saved host-resident state setting.
                    Choose a ring-buffer optimizer or
                    <button type="button" className="underline ml-1" disabled={!schemaTrainingDefaults || loading}
                      onClick={() => {
                        if (schemaTrainingDefaults) updateParam("optimizer_state_host_resident", schemaTrainingDefaults.optimizer_state_host_resident);
                      }}>reset to the schema default</button>.
                  </p>
                )}

                {/* Ring-buffer-only allocator choice. SenseNova full
                    fine-tuning REFUSES those two optimizers without it. */}
                {optimizer.endsWith("_ringbuffer") && (
                  <div className="col-span-2">
                    <div className="flex items-center space-x-2">
                      <input
                        type="checkbox"
                        id="optimizer-state-host-resident"
                        checked={params.optimizer_state_host_resident ?? false}
                        onChange={(e) => updateParam("optimizer_state_host_resident", e.target.checked)}
                        className="w-4 h-4"
                      />
                      <label htmlFor="optimizer-state-host-resident" className="text-xs text-gray-300 cursor-pointer">
                        Host-resident optimizer state (pinned CPU memory)
                      </label>
                    </div>
                    <p className="text-xs text-gray-500 mt-1">
                      Allocates the 8-bit optimizer state as pinned host memory
                      instead of GPU memory; absmax stays on the GPU. Measured:
                      GPU state falls from 2.031250 to 0.031250 bytes per
                      parameter (AdamW) or 1.015625 to 0.015625 (Lion), against
                      2.0 / 1.0 bytes per parameter pinned on the host. The host
                      allocation cannot be paged out and is held for the whole
                      run. SenseNova full fine-tuning requires this for these two
                      optimizers and refuses the run without it.
                    </p>
                  </div>
                )}
              </div>

              {/* Optimizer Hyperparameters */}
              <div className="bg-gray-900 border border-gray-700 rounded p-3 space-y-2">
                <div className="flex items-center justify-between mb-2">
                  <span className="text-xs font-medium text-gray-400">Hyperparameters</span>
                  <button
                    type="button"
                    onClick={() => {
                      const config = OPTIMIZER_CONFIGS[optimizer];
                      if (!config) return;
                      const { beta1, beta2, epsilon, weight_decay } = config.defaults;
                      if (beta1 !== undefined) { setLocalBeta1Text(beta1); updateParam("optimizer_beta1", parseFloat(beta1)); }
                      if (beta2 !== undefined) { setLocalBeta2Text(beta2); updateParam("optimizer_beta2", parseFloat(beta2)); }
                      if (epsilon !== undefined) { setLocalEpsilonText(epsilon); updateParam("optimizer_epsilon", parseFloat(epsilon)); }
                      if (weight_decay !== undefined) { setLocalWeightDecayText(weight_decay); updateParam("optimizer_weight_decay", parseFloat(weight_decay)); }
                    }}
                    className="text-xs text-blue-400 hover:text-blue-300"
                  >
                    Reset to Defaults
                  </button>
                </div>

                <div className="grid grid-cols-2 gap-2">
                  {/* Beta1 (not for Adafactor) */}
                  {OPTIMIZER_CONFIGS[optimizer]?.defaults.beta1 !== undefined && (
                    <div>
                      <label className="block text-xs text-gray-400 mb-1">Beta1</label>
                      <input
                        type="text"
                        value={optimizerBeta1}
                        onChange={(e) => setLocalBeta1Text(e.target.value)}
                        onBlur={(e) => { const v = parseFloat(e.target.value); if (!isNaN(v)) updateParam("optimizer_beta1", v); }}
                        className="w-full px-2 py-1 bg-gray-800 border border-gray-600 rounded text-xs focus:outline-none focus:border-blue-500"
                      />
                    </div>
                  )}

                  {/* Beta2 (not for Adafactor) */}
                  {OPTIMIZER_CONFIGS[optimizer]?.defaults.beta2 !== undefined && (
                    <div>
                      <label className="block text-xs text-gray-400 mb-1">Beta2</label>
                      <input
                        type="text"
                        value={optimizerBeta2}
                        onChange={(e) => setLocalBeta2Text(e.target.value)}
                        onBlur={(e) => { const v = parseFloat(e.target.value); if (!isNaN(v)) updateParam("optimizer_beta2", v); }}
                        className="w-full px-2 py-1 bg-gray-800 border border-gray-600 rounded text-xs focus:outline-none focus:border-blue-500"
                      />
                    </div>
                  )}

                  {/* Epsilon (not for Lion) */}
                  {OPTIMIZER_CONFIGS[optimizer]?.defaults.epsilon !== undefined && (
                    <div>
                      <label className="block text-xs text-gray-400 mb-1">Epsilon</label>
                      <input
                        type="text"
                        value={optimizerEpsilon}
                        onChange={(e) => setLocalEpsilonText(e.target.value)}
                        onBlur={(e) => { const v = parseFloat(e.target.value); if (!isNaN(v)) updateParam("optimizer_epsilon", v); }}
                        className="w-full px-2 py-1 bg-gray-800 border border-gray-600 rounded text-xs focus:outline-none focus:border-blue-500"
                      />
                    </div>
                  )}

                  {(((baseModelArch === "anima" || baseModelArch === "moss_image") && trainingMethod === "full_finetune") || params.multiscale_optimizer_epsilon != null) && (
                    <div className="col-span-2">
                      <MultiscaleEpsilonInput value={params.multiscale_optimizer_epsilon}
                        supported={(baseModelArch === "anima" || baseModelArch === "moss_image") && trainingMethod === "full_finetune"
                          && weightDtype === "fp32" && blocksToSwap === 0 && numOptimizerGroups === 0
                          && (optimizer === "adamw" || optimizer === "adamw8bit")}
                        inheritedEpsilon={params.optimizer_epsilon ?? schemaTrainingDefaults?.optimizer_epsilon!}
                        onChange={value => updateParam("multiscale_optimizer_epsilon", value)} />
                    </div>
                  )}

                  {(((baseModelArch === "anima" || baseModelArch === "moss_image") && trainingMethod === "full_finetune") || params.multiscale_coarse_scale != null) && (
                    <div className="col-span-2">
                      <MultiscaleCoarseScaleInput value={params.multiscale_coarse_scale} initialScale={coarseScaleDefault}
                        supported={(baseModelArch === "anima" || baseModelArch === "moss_image") && trainingMethod === "full_finetune" && ["adamw", "adamw8bit"].includes(params.optimizer ?? "") && !params.blocks_to_swap && !params.num_optimizer_groups}
                        onChange={value => updateParam("multiscale_coarse_scale", value)} />
                    </div>
                  )}

                  {/* Weight Decay (all optimizers) */}
                  <div>
                    <label className="block text-xs text-gray-400 mb-1">Weight Decay</label>
                    <input
                      type="text"
                      value={optimizerWeightDecay}
                      onChange={(e) => setLocalWeightDecayText(e.target.value)}
                      onBlur={(e) => { const v = parseFloat(e.target.value); if (!isNaN(v)) updateParam("optimizer_weight_decay", v); }}
                      className="w-full px-2 py-1 bg-gray-800 border border-gray-600 rounded text-xs focus:outline-none focus:border-blue-500"
                    />
                  </div>
                </div>
              </div>
            </div>
          </div>

        </div>

        {/* Precision Settings (VRAM Optimization) */}
        <div className="break-inside-avoid border border-gray-700 rounded p-4 space-y-3">
          <h3 className="text-sm font-medium text-gray-300 mb-3">Precision Settings (VRAM Optimization)</h3>

          <div className="grid grid-cols-2 gap-3">
            {/* Weight dtype */}
            <div>
              <label className="block text-xs text-gray-400 mb-1">Weight dtype</label>
              <select
                value={weightDtype}
                disabled={params.weight_dtype === undefined && !schemaTrainingDefaults}
                onChange={(e) => updateParam("weight_dtype", e.target.value)}
                className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
              >
                <option value="fp32">FP32 (推奨)</option>
                <option value="bf16">BF16</option>
                <option value="fp16">FP16 (非推奨)</option>
                <option value="fp8_e4m3fn">FP8 E4M3FN (非推奨)</option>
                <option value="fp8_e5m2">FP8 E5M2 (非推奨)</option>
              </select>
            </div>

            {/* Training/Activation dtype */}
            <div>
              <label className="block text-xs text-gray-400 mb-1">Training dtype</label>
              <select
                value={trainingDtype}
                disabled={params.training_dtype === undefined && !schemaTrainingDefaults}
                onChange={(e) => updateParam("training_dtype", e.target.value)}
                className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
              >
                <option value="fp32">FP32</option>
                <option value="fp16">FP16</option>
                <option value="bf16">BF16</option>
                <option value="fp8_e4m3fn">FP8 E4M3FN (動作保証対象外)</option>
                <option value="fp8_e5m2">FP8 E5M2 (動作保証対象外)</option>
              </select>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            {/* Output dtype */}
            <div>
              <label className="block text-xs text-gray-400 mb-1">Output dtype</label>
              <select
                value={outputDtype}
                disabled={params.output_dtype === undefined && !schemaTrainingDefaults}
                onChange={(e) => updateParam("output_dtype", e.target.value)}
                className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
              >
                <option value="fp32">FP32</option>
                <option value="fp16">FP16</option>
                <option value="bf16">BF16</option>
              </select>
            </div>

            {/* VAE dtype */}
            {!vaeUnsupported && (
            <div>
              <label className="block text-xs text-gray-400 mb-1">VAE dtype</label>
              <select
                value={vaeDtype}
                disabled={params.vae_dtype === undefined && !schemaTrainingDefaults}
                onChange={(e) => updateParam("vae_dtype", e.target.value)}
                className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
              >
                <option value="fp32">FP32 (推奨)</option>
                <option value="fp16">FP16 (SDXL madebyollin VAEのみ許容)</option>
                <option value="bf16">BF16 (非推奨)</option>
                <option value="fp8_e4m3fn">FP8 E4M3FN (動作保証対象外)</option>
                <option value="fp8_e5m2">FP8 E5M2 (動作保証対象外)</option>
              </select>
            </div>
            )}
          </div>

          <div className="space-y-2">
            {/* Mixed Precision */}
            <div className="flex items-center space-x-2">
              <input
                type="checkbox"
                id="mixed-precision"
                checked={Boolean(mixedPrecision)}
                disabled={params.mixed_precision === undefined && !schemaTrainingDefaults}
                onChange={(e) => updateParam("mixed_precision", e.target.checked)}
                className="w-4 h-4"
              />
              <label htmlFor="mixed-precision" className="text-xs text-gray-300 cursor-pointer">
                Mixed Precision (Autocast)
              </label>
            </div>

            {/* Bundle VAE (full-parameter save only) */}
            {!vaeUnsupported && (
            <div className="flex items-center space-x-2">
              <input
                type="checkbox"
                id="bundle-vae"
                checked={!!params.bundle_vae}
                onChange={(e) => updateParam("bundle_vae", e.target.checked)}
                className="w-4 h-4"
              />
              <label htmlFor="bundle-vae" className="text-xs text-gray-300 cursor-pointer">
                Bundle VAE weights into the checkpoint
              </label>
            </div>
            )}

            {/* Attention Backend */}
            <div className="space-y-1">
              <label htmlFor="attention-backend" className="block text-xs text-gray-300">
                Attention Backend
              </label>
              <select
                id="attention-backend"
                value={attentionBackend}
                onChange={(e) => {
                  const backend = e.target.value;
                  updateParam("attention_backend", backend);
                  // R6: keep the deprecated compat mirror synchronized.
                  // use_flash_attention is true ONLY for the flash backend; tq and native map to false.
                  updateParam("use_flash_attention", backend === "flash");
                }}
                className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs"
              >
                <option value="native">Native (PyTorch SDPA)</option>
                <option value="flash">Flash Attention</option>
                <option value="tq">TQ (Triton-Quantized)</option>
                <option value="sage" disabled title="Sage Attention is inference only (no backward pass)">
                  Sage (inference only)
                </option>
              </select>
              <p className="text-xs text-gray-500 mt-1">
                TQ runs through the conduit on supported 64/128-dimension attention; unsupported masks and dimensions use native.
              </p>
            </div>

            {attentionBackend === "tq" && (
              <div className="space-y-1">
                <label htmlFor="tq-backward-mode" className="block text-xs text-gray-300">
                  TQ Backward
                </label>
                <select
                  id="tq-backward-mode"
                  disabled={loading || !schemaTrainingDefaults}
                  value={tqBackwardMode}
                  onChange={(e) => updateSelectParam("tq_backward_mode", e.target.value, ["auto","triton","fa2","fa2_deterministic"])}
                  className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs"
                >
                  <option value="triton">Triton exact-P (deterministic, lowest VRAM)</option>
                  <option value="fa2">FA2 hybrid (fast, non-deterministic)</option>
                  <option value="fa2_deterministic">FA2 hybrid deterministic (high overhead)</option>
                  <option value="auto">Auto (FA2 hybrid when available)</option>
                </select>
                <p className="text-xs text-gray-500 mt-1">
                  Selects the backward implementation only where TQ is supported; masks and unsupported dimensions use native attention.
                  A TQ kernel failure stops training.
                  CUDA repeatability, memory and speed depend on the kernel and have not been accepted for Iris.
                </p>
              </div>
            )}

            {/* Only these training paths consume attention_impl. */}
            {(baseModelArch === "sd15" || baseModelArch === "sdxl" || baseModelArch === "flux2" || isIris3BModel) &&
            <div className="space-y-1">
              <label htmlFor="attention-impl" className="block text-xs text-gray-300">
                Attention Impl
              </label>
              <select
                id="attention-impl"
                disabled={loading || !trainingDefaults}
                value={attentionImpl ?? ""}
                onChange={(e) => updateParam("attention_impl", e.target.value)}
                className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs"
              >
                {attentionImpl == null && <option value="" disabled>Loading training defaults...</option>}
                <option value="conduit">Conduit (unified dispatch)</option>
                {!isIris3BModel && <option value="diffusers">Diffusers (legacy set_attention_backend)</option>}
                {isIris3BModel && attentionImpl != null && attentionImpl !== "conduit" && (
                  <option value={attentionImpl} disabled>Unsupported saved value ({attentionImpl})</option>
                )}
              </select>
              <p className="text-xs text-gray-500 mt-1">
                {isIris3BModel ? "Iris uses conduit for fresh and resumed runs. Select conduit to replace an unsupported saved value."
                  : 'Selects which registry runs the attention kernel. "diffusers" reproduces the legacy path on SDXL/SD1.5 and FLUX.2.'}
              </p>
            </div>}

            {/* Min-SNR Gamma */}
            {(baseModelArch === "sd15" || baseModelArch === "sdxl") &&
            <div className="space-y-1">
              <label htmlFor="min-snr-gamma" className="block text-xs text-gray-300">
                Min-SNR Gamma (loss weighting)
              </label>
              <input
                type="number"
                id="min-snr-gamma"
                value={minSnrGamma}
                onChange={(e) => updateParam("min_snr_gamma", e.target.value === '' ? (undefined as any) : parseFloat(e.target.value))}
                onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) updateParam("min_snr_gamma", 5.0); }}
                step="any"
                min={0}
                max={20}
                className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs"
              />
              <p className="text-xs text-gray-500">
                Default: 5.0. Set to 0 to disable. Prevents overfitting to high-noise timesteps.
              </p>
            </div>}

            {/* CFG unconditional drop rate. Hidden entirely on an architecture
                the backend declares has no aligned null condition: there an
                explicit value -- 0 included -- is answered 400. */}
            {!cfgUncondDropUnsupported && (
              <div className="space-y-1">
                <label htmlFor="cfg-uncond-drop-rate" className="block text-xs text-gray-300">
                  CFG unconditional drop rate
                </label>
                <input
                  type="number"
                  id="cfg-uncond-drop-rate"
                  value={params.cfg_uncond_drop_rate ?? ""}
                  onChange={(e) => {
                    const rate = e.target.value === "" ? undefined : parseFloat(e.target.value);
                    setParams(prev => ({
                      ...prev,
                      cfg_uncond_drop_rate: rate,
                      qwen_cfg_null_sigma_schedule: (isQwenImage21Model || isMingImageModel || isMossImageModel) &&
                        (prev.cfg_uncond_drop_rate ?? cfgUncondDropDefaultRate ?? 0) <= 0 &&
                        (rate ?? cfgUncondDropDefaultRate ?? 0) > 0 &&
                        prev.guidance_loss_mix_mode === "stochastic" &&
                        (prev.guidance_loss_weight ?? 0) > 0 &&
                        (prev.guidance_loss_weight ?? 0) < 1
                        ? true : prev.qwen_cfg_null_sigma_schedule,
                    }));
                  }}
                  step="any"
                  min={0}
                  max={1}
                  placeholder={cfgUncondDropDefaultRate !== undefined ? String(cfgUncondDropDefaultRate) : ""}
                  className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs"
                />
                <p className="text-xs text-gray-500">
                  Per-sample probability of training the item against the same
                  null condition this architecture&apos;s inference CFG uncond
                  branch builds. Leave empty for the architecture default
                  ({cfgUncondDropDefaultRate ?? "none"}); 0 disables it.
                  On models whose CFG null is an empty caption, this uses the
                  same encoding as caption dropout but keeps its own run-level
                  probability and metrics. On other models it builds the
                  architecture-specific null. A run that sets both is refused.
                  {isMingImageModel ? (
                    <>Ming zeros both encoded streams at their original lengths and
                      keeps native reference latents and Layer supervision intact.</>
                  ) : (
                    <>A nonzero rate is also refused together with reference
                      images: the null trained here is the text-only one, while a
                      reference-conditioned generation blends against the
                      reference-conditioned branch at the default img_cfg_scale 1.</>
                  )}
                </p>
                <label className="flex items-center space-x-2 cursor-pointer mt-2">
                  <input
                    type="checkbox"
                    checked={params.cfg_uncond_drop_per_mnt ?? DEFAULT_PARAMS.cfg_uncond_drop_per_mnt}
                    onChange={(e) => updateParam("cfg_uncond_drop_per_mnt", e.target.checked)}
                    className="w-3.5 h-3.5"
                  />
                  <span className="text-xs text-gray-300">
                    Draw the CFG-null label independently for each multi-noise timestep
                  </span>
                </label>
                <p className="text-xs text-gray-500">
                  Only applies when multi_noise_timesteps &gt; 1. With this off, one draw
                  covers the whole multi-noise-timestep window for an item instead of each
                  iteration drawing its own.
                  {isMossImageModel ? (
                    <>MOSS supports this with frozen or trainable Qwen. Each transform uses its selected positive or empty-caption condition.</>
                  ) : (
                    <>For empty-caption CFG models with multi_noise_timesteps &gt; 1,
                    turn this off; that combination cannot change an already
                    encoded caption within the window.</>
                  )}
                </p>
              </div>
            )}

            {/* Reconstruction Loss Weight */}
            <div>
              <label htmlFor="reconstruction-loss-weight" className="block text-xs font-medium text-gray-400 mb-1">
                Reconstruction Loss Weight
              </label>
              <input
                type="number"
                id="reconstruction-loss-weight"
                value={reconstructionLossWeight}
                onChange={(e) => updateParam("reconstruction_loss_weight", e.target.value === '' ? (undefined as any) : parseFloat(e.target.value))}
                onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) updateParam("reconstruction_loss_weight", 0.0); }}
                step="any"
                min={0}
                max={1.0}
                className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs"
              />
              <p className="text-xs text-gray-500">
                Default: 0.0 (prediction loss only). Dual loss: loss = (1-β)*pred_loss + β*recon_loss. Try 0.1 for faster learning in noisy timesteps.
              </p>
            </div>

            {/* Audio Loss Weight (MiniMax-H3 only) */}
            {isMiniMaxH3Model && (
              <div>
                <label htmlFor="audio-loss-weight" className="block text-xs font-medium text-gray-400 mb-1">
                  Audio Loss Weight
                </label>
                <input
                  type="number"
                  id="audio-loss-weight"
                  value={audioLossWeight}
                  onChange={(e) => updateParam("audio_loss_weight", e.target.value === '' ? (undefined as any) : parseFloat(e.target.value))}
                  onBlur={(e) => {
                    const v = parseFloat(e.target.value);
                    if (e.target.value === '' || isNaN(v) || v < 0) updateParam("audio_loss_weight", 1.0);
                  }}
                  step="any"
                  min={0}
                  className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs"
                />
                <p className="text-xs text-gray-500">
                  Default: 1.0. loss = video_mean + weight * audio_mean (each modality&apos;s
                  velocity MSE averaged over tokens, channels and samples before weighting).
                  0 trains on the video half only; the audio rows still ride along in the
                  packed sequence because they are part of its structure.
                </p>
              </div>
            )}
          </div>

          <p className="text-xs text-gray-500">
            Lower precision dtypes reduce VRAM usage. FP8 can save ~50% VRAM. Use FP32 output for best loss calculation accuracy. Flash Attention improves training speed and reduces memory usage. Min-SNR gamma reweights loss to balance learning across all timesteps. Reconstruction loss weight enables dual loss training (direct image quality optimization).
          </p>
        </div>

        {isChimeraModel(baseModelPath) && trainingMethod === "full_finetune" && (
          <div className="break-inside-avoid border border-cyan-900/70 rounded p-4 space-y-3">
            <h3 className="text-sm font-medium text-cyan-200">SenseNova SDXL Chimera</h3>
            <div>
              <label className="block text-xs text-gray-400 mb-1">Flow contract</label>
              <select
                value={params.chimera_flow_version ?? "auto"}
                onChange={(e) => updateSelectParam("chimera_flow_version", e.target.value, ["auto","v1","v2","v3","v4"])}
                className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs"
              >
                <option value="auto">Artifact default</option>
                <option value="v1">v1 direct velocity</option>
                <option value="v2">v2 endpoint-observable residual</option>
                <option value="v3">v3 polar tangent flow</option>
                <option value="v4">v4 destruction-coordinate tangent flow</option>
              </select>
            </div>

            {(params.chimera_flow_version ?? "auto") === "v2" && (
              <div className="grid grid-cols-2 gap-2">
                <label className="col-span-2 text-xs text-gray-400">v2 parameterization
                  <select
                    value={params.chimera_v2_parameterization ?? "auto"}
                    onChange={(e) => updateSelectParam("chimera_v2_parameterization", e.target.value, ["auto","analytic_residual","direct_velocity"])}
                    className="mt-1 w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs"
                  >
                    <option value="auto">Artifact default (new migration: analytic residual)</option>
                    <option value="analytic_residual">Analytic residual (skip first U-Net evaluation)</option>
                    <option value="direct_velocity">Direct velocity (evaluate U-Net at pure noise)</option>
                  </select>
                </label>
                <div className="text-xs text-gray-400">Latent mean (channels 0–3)
                  <div className="mt-1 grid grid-cols-4 gap-1">
                    {[0, 1, 2, 3].map((channel) => (
                      <input key={channel} type="number" step="any"
                        aria-label={`Chimera latent mean channel ${channel}`}
                        value={params.chimera_v2_latent_mean?.[channel] ?? ""}
                        onChange={(e) => {
                          if (e.target.value === "") {
                            updateParam("chimera_v2_latent_mean", null);
                            return;
                          }
                          const values = [...(params.chimera_v2_latent_mean ?? [0, 0, 0, 0])];
                          values[channel] = Number(e.target.value);
                          updateParam("chimera_v2_latent_mean", values);
                        }}
                        className="w-full px-1 py-1 bg-gray-700 border border-gray-600 rounded" />
                    ))}
                  </div>
                </div>
                <label className="text-xs text-gray-400">Centered second moment
                  <input type="number" step="any" min={Number.MIN_VALUE}
                    value={params.chimera_v2_latent_centered_second_moment ?? ""}
                    onChange={(e) => updateParam("chimera_v2_latent_centered_second_moment",
                      e.target.value === "" ? null : Number(e.target.value))}
                    className="mt-1 w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded" />
                </label>
                <p className="col-span-2 text-xs text-amber-400">
                  Required when migrating v1 weights. Values are measured after the bundled VAE scaling and shift.
                </p>
              </div>
            )}
            <div>
              <label className="block text-xs text-gray-400 mb-1">Training stage</label>
              <select
                value={params.chimera_training_stage ?? "unet"}
                onChange={(e) => updateSelectParam("chimera_training_stage", e.target.value, ["bridge_align","unet","joint"])}
                className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs"
              >
                <option value="bridge_align">Bridge alignment</option>
                <option value="unet">U-Net</option>
                <option value="joint">Joint (experimental)</option>
              </select>
            </div>
            {(params.chimera_training_stage ?? "unet") !== "bridge_align" && (
              <div>
                <label className="block text-xs text-gray-400 mb-1">
                  Initial bridge alignment steps
                </label>
                <input type="number" step={1} min={0}
                  value={params.chimera_bridge_align_steps ?? 0}
                  onChange={(e) => updateParam("chimera_bridge_align_steps", Math.max(0, Number(e.target.value) || 0))}
                  className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs" />
                <p className="mt-1 text-xs text-gray-500">
                  0 disables. A positive value trains only the bridge first, then switches
                  automatically to the selected U-Net or joint stage.
                </p>
              </div>
            )}
            <label className="flex items-center gap-2 text-xs text-gray-300">
              <input type="checkbox" checked={params.chimera_conditioning_cache ?? true}
                onChange={(e) => updateParam("chimera_conditioning_cache", e.target.checked)} />
              Cache conditioning in U-Net stage
            </label>
            <label className="flex items-center gap-2 text-xs text-gray-300">
              <input type="checkbox" checked={params.chimera_prefix_prefetch ?? true}
                onChange={(e) => updateParam("chimera_prefix_prefetch", e.target.checked)} />
              Prefetch next frozen KV prefix
            </label>
            {params.chimera_prefix_prefetch !== false && (
              <div className="grid grid-cols-2 gap-2">
                <label className="text-xs text-gray-400">Prefix prefetch device
                  <select value={params.chimera_prefix_prefetch_device ?? "auto"}
                    onChange={(e) => updateSelectParam("chimera_prefix_prefetch_device", e.target.value, ["auto","cpu","cuda"])}
                    className="mt-1 w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded">
                    <option value="auto">Auto</option>
                    <option value="cpu">CPU pinned</option>
                    <option value="cuda">CUDA stream</option>
                  </select>
                </label>
                <label className="text-xs text-gray-400">Prefetch depth
                  <input type="number" step={1} min={1} max={4}
                    value={params.chimera_prefix_prefetch_depth ?? 1}
                    onChange={(e) => updateParam("chimera_prefix_prefetch_depth", Math.min(4, Math.max(1, Number(e.target.value) || 1)))}
                    className="mt-1 w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded" />
                </label>
              </div>
            )}
            <label className="flex items-center gap-2 text-xs text-amber-300">
              <input type="checkbox" checked={params.chimera_allow_unaligned_scratch ?? false}
                onChange={(e) => updateParam("chimera_allow_unaligned_scratch", e.target.checked)} />
              Allow unaligned native Chimera bridge (unsafe override)
            </label>
            <div className="grid grid-cols-2 gap-2">
              <label className="text-xs text-gray-400">Bridge LR
                <input type="number" step="any" min={0}
                  value={params.chimera_bridge_lr ?? ""}
                  onChange={(e) => updateParam("chimera_bridge_lr", e.target.value === "" ? null : Number(e.target.value))}
                  className="mt-1 w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded" />
              </label>
              <label className="text-xs text-gray-400">Context dropout
                <input type="number" step="0.01" min={0} max={1}
                  value={params.chimera_context_dropout ?? 0.1}
                  onChange={(e) => updateParam("chimera_context_dropout", Number(e.target.value))}
                  className="mt-1 w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded" />
              </label>
            </div>
            {((params.chimera_training_stage ?? "unet") === "bridge_align" ||
              (params.chimera_bridge_align_steps ?? 0) > 0) && (
              <div className="grid grid-cols-2 gap-2">
                <label className="text-xs text-gray-400">Hidden RMS weight
                  <input type="number" step="any" min={0}
                    value={params.chimera_clip_hidden_weight ?? ""}
                    onChange={(e) => updateParam("chimera_clip_hidden_weight", e.target.value === "" ? null : Number(e.target.value))}
                    className="mt-1 w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded" />
                </label>
                <label className="text-xs text-gray-400">Pooled weight
                  <input type="number" step="any" min={0}
                    value={params.chimera_clip_pooled_weight ?? ""}
                    onChange={(e) => updateParam("chimera_clip_pooled_weight", e.target.value === "" ? null : Number(e.target.value))}
                    className="mt-1 w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded" />
                </label>
              </div>
            )}
          </div>
        )}

        {/* One interlocked setting, not two independent toggles — the backend
            refuses eviction + train_text_encoder without the split, and the
            split without either of them. Gated on the capability tables, so a
            method that stops advertising it loses the section. The arch check is
            belt-and-braces for the window before /schema/arch-capabilities
            resolves, when the table answers "supported" for everything. */}
        {isSenseNovaModel(baseModelPath) && !motEvictionUnsupported && (trainingMethod === "lora" || trainingMethod === "full_finetune") && (
          <div className="break-inside-avoid border border-gray-700 rounded p-4 space-y-2">
            <h3 className="text-sm font-medium text-gray-300">SenseNova Training Memory</h3>
            <div className="flex items-center space-x-2">
              <input
                type="checkbox"
                id="sensenova-mot-phase-eviction"
                checked={params.sensenova_mot_phase_eviction ?? false}
                onChange={(e) => {
                  updateParam("sensenova_mot_phase_eviction", e.target.checked);
                  if (!e.target.checked) updateParam("sensenova_four_phase_eviction", false);
                  if (!e.target.checked) updateParam("sensenova_mot_pageable_staging", false);
                  if (!e.target.checked) updateParam("sensenova_mot_overlap_transfer", false);
                }}
                className="w-4 h-4"
              />
              <label htmlFor="sensenova-mot-phase-eviction" className="text-xs text-gray-300 cursor-pointer">
                MoT Phase Eviction
              </label>
            </div>
            <p className="text-xs text-gray-500">
              Keeps only the active understanding or generation weight half on GPU. Opt-in. With Block Swap enabled, this manages only the physical layers left resident; the branch-aware block ring owns the swapped layers.
            </p>

            {params.sensenova_mot_phase_eviction && (
              <div className="flex items-center space-x-2">
                <input
                  type="checkbox"
                  id="sensenova-mot-pageable-staging"
                  checked={params.sensenova_mot_pageable_staging ?? false}
                  onChange={(e) => {
                    updateParam("sensenova_mot_pageable_staging", e.target.checked);
                    // Refused as a pair before the model loads, so this is not a
                    // preference: async copies need pinned host memory.
                    if (e.target.checked) updateParam("sensenova_mot_overlap_transfer", false);
                  }}
                  className="w-4 h-4"
                />
                <label htmlFor="sensenova-mot-pageable-staging" className="text-xs text-gray-300 cursor-pointer">
                  Pageable Host Staging
                </label>
              </div>
            )}
            {params.sensenova_mot_phase_eviction && (
              <p className="text-xs text-gray-500">
                Stages the evicted half to ordinary host memory instead of pinned. Trades the pinned pool&apos;s high-water, which stays allocated for the rest of the run, for host RAM the OS can reclaim, at an unmeasured transfer-time cost.
              </p>
            )}

            {params.sensenova_mot_phase_eviction && (
              <div className="flex items-center space-x-2">
                <input
                  type="checkbox"
                  id="sensenova-mot-overlap-transfer"
                  checked={params.sensenova_mot_overlap_transfer ?? false}
                  onChange={(e) => {
                    updateParam("sensenova_mot_overlap_transfer", e.target.checked);
                    if (e.target.checked) updateParam("sensenova_mot_pageable_staging", false);
                  }}
                  className="w-4 h-4"
                />
                <label htmlFor="sensenova-mot-overlap-transfer" className="text-xs text-gray-300 cursor-pointer">
                  Overlapped Half Swap
                </label>
              </div>
            )}
            {params.sensenova_mot_phase_eviction && (
              <p className="text-xs text-gray-500">
                A half swap moves one module out and its twin in, pair by pair. This issues each pair&apos;s two legs on separate CUDA streams instead of back to back, so the two directions can use their own copy engines. The transfer term&apos;s arithmetic ceiling drops from the sum of the two directions to the larger of them; what a real run reaches is unmeasured. Holds at most four extra modules on GPU while a swap is in flight, and cannot be combined with Pageable Host Staging.
              </p>
            )}

            {trainingMethod === "full_finetune" && (
              <>
                <div className="flex items-center space-x-2" title={fourPhaseBlockedReason}>
                  <input
                    type="checkbox"
                    id="sensenova-four-phase-eviction"
                    checked={params.sensenova_four_phase_eviction ?? false}
                    onChange={(e) => updateParam("sensenova_four_phase_eviction", e.target.checked)}
                    disabled={!!fourPhaseBlockedReason}
                    className="w-4 h-4 disabled:opacity-50 disabled:cursor-not-allowed"
                  />
                  <label htmlFor="sensenova-four-phase-eviction" className={`text-xs cursor-pointer ${fourPhaseBlockedReason ? 'text-gray-500' : 'text-gray-300'}`}>
                    Four-Phase Backward Split
                  </label>
                </div>
                {fourPhaseBlockedReason && (
                  <p className="text-xs text-gray-500">{fourPhaseBlockedReason}</p>
                )}

                {/* Only rendered on top of the split, which is what the backend
                    requires; the effect above clears it when the split goes. */}
                {params.sensenova_four_phase_eviction && !fourPhaseBlockedReason && (
                  <div className="pl-6 space-y-2 border-l border-gray-700">
                    <div className="flex items-center space-x-2">
                      <input
                        type="checkbox"
                        id="sensenova-four-phase-shared-prefix"
                        checked={params.sensenova_four_phase_shared_prefix ?? false}
                        onChange={(e) => updateParam("sensenova_four_phase_shared_prefix", e.target.checked)}
                        className="w-4 h-4"
                      />
                      <label htmlFor="sensenova-four-phase-shared-prefix" className="text-xs text-gray-300 cursor-pointer">
                        Share One Prefix Across the Multi-Noise Window
                      </label>
                    </div>
                    <p className="text-xs text-gray-500">
                      Cuts the prefix once per multi-noise-timestep window instead of once per iteration, so the understanding half stays on CPU for the whole window and its backward runs once. Only has an effect at Multi-Noise Timesteps above 1.
                    </p>
                    {params.sensenova_four_phase_shared_prefix && (
                      <>
                        <p className="text-xs text-amber-400">
                          This changes what is trained. With N multi-noise timesteps the understanding half takes ONE update per window, computed at the weights the window started with, while the generation half takes N. Adafactor&apos;s step counter for that half advances once per window, so its beta2 schedule moves N times more slowly, and the single update uses the learning rate reached after all N iterations. The TE1 gradient-norm series becomes N-1 zeros and one spike per window, because the understanding half only receives a gradient on the step that closes the window. A batch skipped mid-window ends that batch and discards the window&apos;s accumulated understanding gradient while the generation updates it already applied stand; the count is reported on the training log and charted.
                        </p>
                        <div>
                          <label className="block text-xs text-gray-400 mb-1">Window Gradient Reduction</label>
                          <select
                            value={params.sensenova_four_phase_grad_reduction ?? "sum"}
                            onChange={(e) => updateSelectParam("sensenova_four_phase_grad_reduction", e.target.value, ["sum","mean"])}
                            className="w-full bg-gray-800 border border-gray-700 rounded px-2 py-1 text-xs text-gray-200"
                          >
                            <option value="sum">Sum (gradient of the window&apos;s summed loss)</option>
                            <option value="mean">Mean (gradient of the window&apos;s averaged loss)</option>
                          </select>
                          <p className="text-xs text-gray-500 mt-1">
                            Sum is what the accumulation itself produces. Mean divides by the number of iterations in the window, giving an understanding-side update N times smaller. Neither matches the generation half, which takes N separate updates from N separate gradients.
                          </p>
                        </div>
                      </>
                    )}
                  </div>
                )}
              </>
            )}
            {/* Outside the full-fine-tune block: the pair is refused under LoRA
                too, and there the split is not the way out. */}
            {evictionPairRefusal && (
              <p className="text-xs text-red-400">{evictionPairRefusal}</p>
            )}
            {motEvictionBranchRefusal && (
              <p className="text-xs text-red-400">{motEvictionBranchRefusal}</p>
            )}
            {motEvictionAdvisory && (
              <p className="text-xs text-amber-400">{motEvictionAdvisory.reason}</p>
            )}
          </div>
        )}

        {isSenseNovaModel(baseModelPath) && (
          <div className="break-inside-avoid border border-gray-700 rounded p-4 space-y-2">
            <h3 className="text-sm font-medium text-gray-300">SenseNova Objective Scopes</h3>
            <p className="text-xs text-gray-500">
              Required when task views are configured. An empty selection uses the full generation path (gen-all).
            </p>
            {SENSENOVA_SCOPE_OPTIONS.map((scope) => {
              const selected = params.sensenova_train_scopes || [];
              return (
                <label key={scope.value} className="flex items-center space-x-2 text-xs text-gray-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={selected.includes(scope.value)}
                    onChange={(e) => updateParam(
                      "sensenova_train_scopes",
                      e.target.checked
                        ? [...selected, scope.value]
                        : selected.filter((value) => value !== scope.value),
                    )}
                    className="w-4 h-4"
                  />
                  <span>{scope.label}</span>
                </label>
              );
            })}
          </div>
        )}

        {isMossImageModel && commonRefinerAdvisory && ["lora", "relora", "controlnet"].includes(trainingMethod) && (
          <div className="break-inside-avoid border border-gray-700 rounded p-4 space-y-3">
            <h3 className="text-sm font-medium text-gray-300">Frozen Local Refiner</h3>
            <select aria-label="Frozen Local Refiner source" value={params.latent_refiner ?? commonRefinerDefaults?.latent_refiner}
              onChange={event => event.target.value === "inherit" ? inheritFrozenRefiner()
                : updateParam("latent_refiner", event.target.value as TrainingRunCreateRequest["latent_refiner"])}
              className="w-full px-2 py-1 bg-gray-700 rounded">
              <option value="off">Base without refiner</option><option value="inherit">Inherit frozen checkpoint refiner</option>
              <option value="attach" disabled>Attach (Full only)</option><option value="detach" disabled>Remove (Full only)</option>
            </select>
            <button type="button" className="text-xs text-blue-400" onClick={inheritFrozenRefiner}>Use source refiner settings</button>
            <p className="text-xs text-gray-400">Uses the source refiner without updating it; gradients still reach the selected adapters or Control. Requires floating, declared decoded-weight INT8 ConvRot or source-bound frozen FP8 DiT execution and the same refiner for continuation and generation. LoRA/Control can use H2D-only Block Swap; ReLoRA can use conventional merge-refresh with H2D-only disabled. The refiner and adapter leaves stay resident. LoRA/Control also support explicit transient/cached/prefetched ConvRot BF16 with the existing CUDA/BF16 requirements. Cached modes cannot combine with Block Swap. Full training owns branch creation, resizing and updates.</p>
          </div>
        )}

        {commonRefinerAdvisory && trainingMethod === "full_finetune" && (
          <div className="break-inside-avoid border border-gray-700 rounded p-4 space-y-3">
            <h3 className="text-sm font-medium text-gray-300">Target-grid Local Refiner</h3>
            {commonRefinerUnsupported ? <p className="text-xs text-yellow-500">{commonRefinerUnsupported}</p> : (
              <>
                <p className="text-xs text-gray-500">Attach or resize at a stopped optimizer boundary. Expansion preserves the current prediction; reduction requires Truncate.</p>
                {isMossImageModel && <p className="text-xs text-gray-500">MOSS supports NAG previews. With REPA, select Joint or Base only; Refiner only is unavailable.</p>}
                <div className="grid grid-cols-2 gap-3">
                  <label className="text-xs text-gray-400">State
                    <select value={params.latent_refiner ?? commonRefinerDefaults?.latent_refiner}
                      onChange={(e) => updateParam("latent_refiner", e.target.value as TrainingRunCreateRequest["latent_refiner"])}
                      className="w-full px-2 py-1 bg-gray-700 rounded">
                      <option value="off">Off / remove branch</option><option value="inherit">Inherit checkpoint</option><option value="attach">Attach / continue</option><option value="detach">Remove branch</option>
                    </select>
                  </label>
                  <label className="text-xs text-gray-400">Initial profile / preset
                    <select value={params.latent_refiner_profile ?? commonRefinerDefaults?.latent_refiner_profile}
                      disabled={!commonRefinerEnabled}
                      onChange={(e) => updateParam("latent_refiner_profile", e.target.value as TrainingRunCreateRequest["latent_refiner_profile"])}
                      className="w-full px-2 py-1 bg-gray-700 rounded">
                      <option value="">Inherit saved structure</option>
                      <option value="image_p2_l4" disabled={!commonRefinerResizeAvailable}>Image patch 2 · custom width · depth 4</option>
                      <option value="image_p2_k128_l4">Image patch 2 · width 128 · depth 4</option>
                      <option value="image_p2_k256_l4">Image patch 2 · width 256 · depth 4</option>
                    </select>
                  </label>
                  <label className="text-xs text-gray-400">Width override (0 = saved / initial preset)
                    <input type="number" min="0" step="1" disabled={!commonRefinerEnabled || !commonRefinerResizeAvailable}
                      value={params.latent_refiner_width ?? commonRefinerDefaults?.latent_refiner_width ?? ""}
                      onChange={(e) => updateParam("latent_refiner_width", e.target.value === "" ? undefined : Number(e.target.value))}
                      className="w-full px-2 py-1 bg-gray-700 rounded" />
                  </label>
                  <label className="text-xs text-gray-400">Width change
                    <select value={params.latent_refiner_resize_policy ?? commonRefinerDefaults?.latent_refiner_resize_policy}
                      disabled={!commonRefinerEnabled || !commonRefinerResizeAvailable}
                      onChange={(e) => updateParam("latent_refiner_resize_policy", e.target.value as TrainingRunCreateRequest["latent_refiner_resize_policy"])}
                      className="w-full px-2 py-1 bg-gray-700 rounded">
                      <option value="preserve">Preserve · expand only</option>
                      <option value="truncate">Truncate · allow lossy reduction</option>
                    </select>
                  </label>
                  <label className="text-xs text-gray-400">Update scope
                    <select value={params.latent_refiner_training_mode ?? commonRefinerDefaults?.latent_refiner_training_mode}
                      disabled={!commonRefinerEnabled}
                      onChange={(e) => updateParam("latent_refiner_training_mode", e.target.value as TrainingRunCreateRequest["latent_refiner_training_mode"])}
                      className="w-full px-2 py-1 bg-gray-700 rounded">
                      <option value="joint">Existing scope + branch</option><option value="refiner_only">Branch only</option>
                      <option value="base_only">Existing scope only</option>
                    </select>
                  </label>
                  <label className="text-xs text-gray-400">Branch LR factor
                    <input type="number" min="0" step="any" disabled={!commonRefinerEnabled}
                      value={params.latent_refiner_lr_factor ?? commonRefinerDefaults?.latent_refiner_lr_factor ?? ""}
                      onChange={(e) => updateParam("latent_refiner_lr_factor", e.target.value === "" ? undefined : Number(e.target.value))}
                      className="w-full px-2 py-1 bg-gray-700 rounded" />
                  </label>
                </div>
                {!commonRefinerResizeAvailable && commonRefinerDefaults && (
                  <p className="text-xs text-yellow-500">Width controls require an updated backend. Stop active training before restarting it.</p>
                )}
                {isMossImageModel && <p className="text-xs text-gray-400">API/YAML mode omission inherits the saved refiner mode before optimizer/offload validation; an explicit selection overrides it. Repeating the saved Parent structure preserves frozen INT8 storage; codec and structural edits keep their floating-source requirements.</p>}
                <p className="text-xs text-yellow-500">Resizing resets only branch optimizer moments and reuses the configured warmup. A width below target channels limits correction rank. Quality acceptance is pending.</p>
              </>
            )}
          </div>
        )}

        {isSenseNovaModel(baseModelPath) && trainingMethod === "full_finetune" && (
          <div className="break-inside-avoid border border-gray-700 rounded p-4 space-y-3">
            <h3 className="text-sm font-medium text-gray-300">SenseNova Latent Refiner</h3>
            {latentRefinerUnsupported ? (
              <p className="text-xs text-yellow-500">{latentRefinerUnsupported}</p>
            ) : (
              <>
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label className="block text-xs text-gray-400 mb-1">State</label>
                    <select
                      value={params.sensenova_latent_refiner ?? "inherit"}
                      onChange={(e) => updateSelectParam("sensenova_latent_refiner", e.target.value, ["inherit","attach","detach"])}
                      disabled={!!requiredValue("sensenova_latent_refiner")}
                      className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs disabled:opacity-60"
                    >
                      <option value="inherit">Inherit checkpoint</option>
                      <option value="attach">Attach / continue</option>
                      <option value="detach">Detach</option>
                    </select>
                  </div>
                  <div>
                    <label className="block text-xs text-gray-400 mb-1">Training mode</label>
                    <select
                      value={params.sensenova_refiner_training_mode ?? "joint"}
                      onChange={(e) => updateSelectParam("sensenova_refiner_training_mode", e.target.value, ["joint","refiner_only","base_only"])}
                      className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs"
                    >
                      <option value="joint">Joint (base + refiner)</option>
                      <option value="refiner_only">Refiner only</option>
                      <option value="base_only">Base only</option>
                    </select>
                  </div>
                </div>
                <div className="grid grid-cols-3 gap-3">
                  <label className="text-xs text-gray-400">
                    Width (0 = inherit/128)
                    <input type="number" min={0} max={1024} step={16}
                      value={params.sensenova_refiner_width ?? 0}
                      onChange={(e) => updateParam("sensenova_refiner_width", parseInt(e.target.value) || 0)}
                      className="mt-1 w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs" />
                  </label>
                  <label className="text-xs text-gray-400">
                    Depth (0 = inherit/3)
                    <input type="number" min={0} max={8}
                      value={params.sensenova_refiner_depth ?? 0}
                      onChange={(e) => updateParam("sensenova_refiner_depth", parseInt(e.target.value) || 0)}
                      className="mt-1 w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs" />
                  </label>
                  <label className="text-xs text-gray-400">
                    LR factor
                    <input type="number" min={0.0001} step="any"
                      value={params.sensenova_refiner_lr_factor ?? 1}
                      onChange={(e) => updateParam("sensenova_refiner_lr_factor", parseFloat(e.target.value) || 1)}
                      className="mt-1 w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs" />
                  </label>
                </div>
                {(params.sensenova_latent_refiner ?? "inherit") === "detach" && (
                  <div className="grid grid-cols-2 gap-3">
                    <select value={params.sensenova_refiner_detach_mode ?? "anneal"}
                      onChange={(e) => updateSelectParam("sensenova_refiner_detach_mode", e.target.value, ["anneal","hard"])}
                      className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs">
                      <option value="anneal">Anneal gate</option>
                      <option value="hard">Hard detach</option>
                    </select>
                    <input type="number" min={1}
                      value={params.sensenova_refiner_detach_steps ?? 1000}
                      onChange={(e) => updateParam("sensenova_refiner_detach_steps", parseInt(e.target.value) || 1000)}
                      disabled={(params.sensenova_refiner_detach_mode ?? "anneal") === "hard"}
                      className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs disabled:opacity-60" />
                  </div>
                )}
                <RequiredValueNote entry={requiredValue("sensenova_latent_refiner")} />
                <p className="text-xs text-gray-500">
                  Refiner-only freezes the distributed base and trains only the local latent-grid branch.
                  It requires the Mixed checkpoint format. Base-only keeps the refiner fixed while gradients
                  continue through it into the generation base.
                </p>
              </>
            )}
          </div>
        )}

        {isSenseNovaModel(baseModelPath) && trainingMethod === "full_finetune" && (
          <div className="break-inside-avoid border border-gray-700 rounded p-4 space-y-2">
            <h3 className="text-sm font-medium text-gray-300">SenseNova Checkpoint Format</h3>
            <select
              id="sensenova-full-finetune-save-format"
              value={params.sensenova_full_finetune_save_format ?? "mixed"}
              onChange={(e) => updateParam("sensenova_full_finetune_save_format", e.target.value)}
              className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs"
            >
              <option value="mixed">Mixed (preserve frozen INT8; BF16 for a BF16 base)</option>
              <option value="bf16">BF16 (both halves)</option>
              <option value="int8">INT8 (quantize floating decoder weights)</option>
            </select>
            <p className="text-xs text-gray-500">
              Measured on the distributed checkpoint with the generation half trained:
              mixed 25.12 GiB on disk / 25.43 GiB peak VRAM at inference; BF16 32.66 GiB / 32.99 GiB.
              On an untrained model both reproduce the INT8 base bitwise.
              These measurements use the INT8 base. Complete native BF16 bases keep floating weights;
              mixed saves from them are written as BF16. Complete BF16 or uniform supported INT8 can
              start a new run; a mixed BF16/INT8 half uses the original run&apos;s resume path.
            </p>
            <p className="text-xs text-gray-500">
              INT8 discards weight updates below half a grid step. Measured over all 294 generation
              Linears (8,103,395,328 elements, element-weighted mean grid step 2.70e-3) with a
              synthetic isotropic Gaussian update applied in FP32, not a real optimizer trajectory:
              at update std 1e-4, 99.94% of elements do not move and 0.55% of the update direction
              survives; at 3.16e-4, 95.57% do not move; at 1e-3, 52.09%; at 1e-2, 1.81% and 99.96%
              of the direction survives. In a run the trained half is BF16, whose ULP at unit scale
              is the same order as half the mean grid step, so an unmeasured share of the
              immobility at the smallest update sizes belongs to BF16 storage rather than to this
              requantization. Requantizing an untrained half gives RMS relative error 6.58e-4,
              max 7.81e-3. Training both halves leaves no INT8 half, so mixed writes the BF16 file.
            </p>
          </div>
        )}

        {isSenseNovaModel(baseModelPath) && !fmModulesUnsupported && trainingMethod === "full_finetune" && (
          <div className="break-inside-avoid border border-gray-700 rounded p-4 space-y-2">
            <h3 className="text-sm font-medium text-gray-300">SenseNova Trained Scope</h3>
            <div className="flex items-center space-x-2">
              <input
                type="checkbox"
                id="sensenova-train-generation-norms"
                checked={params.sensenova_train_generation_norms ?? true}
                onChange={(e) => updateParam("sensenova_train_generation_norms", e.target.checked)}
                className="w-4 h-4"
              />
              <label htmlFor="sensenova-train-generation-norms" className="text-xs text-gray-300 cursor-pointer">
                Train Generation RMSNorms
              </label>
            </div>
            <div className="flex items-center space-x-2">
              <input
                type="checkbox"
                id="sensenova-train-fm-modules"
                checked={params.sensenova_train_fm_modules ?? true}
                onChange={(e) => updateParam("sensenova_train_fm_modules", e.target.checked)}
                disabled={!!requiredValue("sensenova_train_fm_modules")}
                title={requiredValue("sensenova_train_fm_modules")?.reason}
                className="w-4 h-4 disabled:opacity-60"
              />
              <label htmlFor="sensenova-train-fm-modules" className="text-xs text-gray-300 cursor-pointer">
                Train Flow-Matching Modules (fm_modules)
              </label>
            </div>
            <RequiredValueNote entry={requiredValue("sensenova_train_fm_modules")} />
            <p className="text-xs text-gray-500">
              By default, a generation full fine-tune trains gen-all: the 294 decoder Linears,
              all 253 generation-side decoder RMSNorm tensors, and fm_modules. The Linears are the set the
              INT8 load dequantizes; fm_modules contains the
              generation ViT&apos;s patch and dense embeddings, the timestep and noise-scale
              embedders and the two fm_head convolutions — 16 tensors, 63,117,504 parameters
              (120.4 MiB in BF16). This switch keeps them in the generation parameter group at
              the U-Net learning rate; disabling it keeps only this flow container frozen.
              Every save format already writes them, so an update is kept.
              Generation RMSNorms use a separate trailing optimizer group. On a legacy resume,
              the decoder and fm_modules moments are restored unchanged, while only the new norm
              group starts fresh and receives the configured resume warmup.
              Cost is not measured. Enabling this makes the training step build an autograd graph
              over the generation ViT and the timestep/noise-scale embedders, which it did not
              build before — with these frozen that stage runs under no_grad and builds no graph
              at all — so expect extra activation memory when the option is on.
            </p>
            {fmModulesInertReason && (
              <p className="text-xs text-amber-400">{fmModulesInertReason}</p>
            )}
          </div>
        )}

        {baseModelPath && !guidanceLossUnsupported && (
          <TrainingObjective
            arch={getModelArchitecture(baseModelPath) ?? ""}
            archLabel={archDisplayName(archCapabilities, getModelArchitecture(baseModelPath) ?? "")}
            params={params}
            defaults={trainingDefaults}
            onChange={(patch) => setParams(prev => ({ ...prev, ...patch }))}
          />
        )}

        {(getModelArchitecture(baseModelPath ?? "") === "anima" && trainingMethod === "full_finetune"
          || params.anima_fuse_pointwise) && (
          <section className="break-inside-avoid rounded border border-gray-700 p-4 space-y-2">
            <label className="flex gap-2 text-sm text-gray-200">
              <input type="checkbox" checked={Boolean(animaFusion.anima_fuse_pointwise)}
                disabled={(!trainingDefaults?._anima_full_fusion_defaults
                  || !(getModelArchitecture(baseModelPath ?? "") === "anima"
                    && trainingMethod === "full_finetune")) && !animaFusion.anima_fuse_pointwise}
                onChange={event => {
                  animaFusionExplicitRef.current.add("anima_fuse_pointwise");
                  setParams(prev => ({ ...prev, anima_fuse_pointwise: event.target.checked }));
                }} />
              Fuse Anima DiT and CNN operations
            </label>
            {Boolean(animaFusion.anima_fuse_pointwise) && (
              <label className="flex items-center gap-2 text-sm text-gray-200">Fusion mode
                <select className="bg-gray-800 rounded px-2 py-1"
                  disabled={!trainingDefaults?._anima_full_fusion_defaults}
                  value={animaFusion.anima_fusion_mode ?? ""}
                  onChange={event => {
                    animaFusionExplicitRef.current.add("anima_fusion_mode");
                    setParams(prev => ({ ...prev, anima_fusion_mode: event.target.value as "native_norm" | "fused_norm" }));
                  }}>
                  <option value="" disabled>Waiting for updated backend defaults</option>
                  <option value="native_norm">Keep native normalization and gradient sums</option>
                  <option value="fused_norm">Fuse normalization and gradient sums (rounding differences)</option>
                </select>
              </label>
            )}
            <p className="text-xs text-gray-400">Fuses DiT modulation and gated residual forward/backward, plus CNN helpers.
              Fused normalization allows rounding differences in exchange for potential speed or memory savings.
              Keeps convolution, checkpoint placement and batch size as configured.
              First use compiles the kernels. CUDA graphs are disabled; whole-model compile must be off.
              Compare measured speed and VRAM before enabling for a long run.</p>
            {trainingDefaults && !trainingDefaults._anima_full_fusion_defaults && (
              <p className="text-xs text-amber-400">The running backend needs an update before enabling DiT fusion.</p>
            )}
          </section>
        )}
        <AnimaExperiments params={params} defaults={trainingDefaults}
          available={getModelArchitecture(baseModelPath ?? "") === "anima" && trainingMethod === "full_finetune"}
          onChange={(patch) => setParams(prev => ({ ...prev, ...patch }))} />

        {/* Block Swap Settings (VRAM Optimization) */}
        <div className="break-inside-avoid border border-gray-700 rounded p-4 space-y-3">
          <h3 className="text-sm font-medium text-gray-300 mb-3">Block Swap (Training VRAM Optimization)</h3>
          {baseModelArch === "iris_3b" && <p className="text-xs text-gray-400">
            Counts trunk blocks followed by Pixel-head blocks. Shared modulation cores stay resident.
            Requires CUDA and gradient checkpointing. Hybrid U-Net is currently incompatible.
            {trainingMethod === "controlnet" ? (controlnetType === "standard"
              ? " Standard streams both the frozen base and its independent branch; choose optimizer groups or a fused-backward optimizer."
              : " LLLite streams the frozen base and keeps its adapter resident; regular optimizers can use zero groups.")
              : " A fused optimizer update path is required."}
          </p>}

          {blockSwapUnsupported && (
            <p className="text-xs text-yellow-500">
              Block Swap is not available for this base model: {blockSwapUnsupported}
            </p>
          )}

          <div className="space-y-3">
            {/* Blocks to Swap */}
            {!blockSwapUnsupported && (
            <div>
              <label htmlFor="blocks-to-swap" className="block text-xs text-gray-300 mb-1">
                Blocks to Swap (0 to disable)
              </label>
              <input
                type="number"
                id="blocks-to-swap"
                value={blocksToSwap}
                onChange={(e) => updateParam("blocks_to_swap", e.target.value === '' ? (undefined as any) : parseInt(e.target.value))} onBlur={(e) => { if (e.target.value === '' || isNaN(parseInt(e.target.value))) updateParam("blocks_to_swap", 0); }}
                min={0}
                max={baseModelArch === "iris_3b" ? (blockSwapLayerCount === null ? undefined : blockSwapLayerCount - 1) : (senseNovaBlockSwap || isMossImageModel) ? 41 : undefined}
                step={1}
                className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs"
              />
              <p className="text-xs text-gray-500 mt-1">
                Number of transformer blocks to swap between GPU and CPU during training. Higher values reduce resident weight memory but may slow training. Default: 0 (disabled).{senseNovaBlockSwap ? " SenseNova accepts 1-41 of its 42 layers and requires gradient checkpointing." : ""}
              </p>
              {isIris3BModel && blocksToSwap > 0 && (
                <p className="text-xs text-gray-500 mt-1">
                  Iris region Block Swap requires native or residual topology, CUDA, gradient checkpointing,
                  mutable transfers and a conventional CPU-capable optimizer with zero groups.
                  Region gradients use additional host RAM and blocking copies.
                  Packed LoRA and Control keep the frozen base packed; Full requires explicit dequantization
                  and trains floating weights. Native Folded BlockSkip is supported.
                  Physical CUDA memory and speed for these combinations remain unverified.
                </p>
              )}
              {isIris3BModel && blocksToSwap > 0 && !!params.block_swap_h2d_only && (
                <p className="text-xs text-amber-400">
                  Iris Block Swap requires mutable transfers. This recipe has H2D-only mode enabled.
                  <button id="iris-block-swap-h2d-reset" type="button" className="underline ml-1"
                    disabled={!schemaTrainingDefaults || loading}
                    onClick={() => {
                      if (schemaTrainingDefaults && !loading) {
                        updateParam("block_swap_h2d_only", schemaTrainingDefaults.block_swap_h2d_only);
                      }
                    }}>Reset to the schema default</button>.
                </p>
              )}
              {isIris3BModel && blocksToSwap > 0 && irisGradientCheckpointing === false && (
                <p className="text-xs text-amber-400">
                  Iris Block Swap requires gradient checkpointing.
                  <button id="iris-block-swap-checkpoint-enable" type="button" className="underline ml-1"
                    disabled={!schemaTrainingDefaults || loading}
                    onClick={() => {
                      if (schemaTrainingDefaults && !loading) updateParam("gradient_checkpointing", true);
                    }}>Enable gradient checkpointing</button>.
                </p>
              )}
              {irisConventionalBackward && numOptimizerGroups !== undefined && numOptimizerGroups > 0 && (
                <p className="text-xs text-amber-400">
                  Iris region or hybrid Block Swap requires zero optimizer groups.
                  <button id="iris-region-optimizer-groups-reset" type="button" className="underline ml-1"
                    disabled={!schemaTrainingDefaults || loading}
                    onClick={() => {
                      if (schemaTrainingDefaults && !loading) {
                        updateParam("num_optimizer_groups", schemaTrainingDefaults.num_optimizer_groups);
                      }
                    }}>Reset groups to the schema default</button>.
                </p>
              )}
              {baseModelArch === "iris_3b" && blockSwapLayerCount !== null && <p className="text-xs text-gray-500 mt-1">
                Inspected swap layers: {blockSwapLayerCount}. Choose 0–{blockSwapLayerCount - 1}; at least one layer stays resident.
              </p>}
              {baseModelArch === "iris_3b" && blockSwapLayerCount !== null && blocksToSwap >= blockSwapLayerCount && <p className="text-xs text-amber-400" role="alert">
                This recipe streams too many blocks for the selected model. Reduce Blocks to Swap to {blockSwapLayerCount - 1} or less.
              </p>}
              {baseModelArch === "iris_3b" && blockSwapLayerCount === null && <p className="text-xs text-gray-500 mt-1">
                Block count is unavailable until model inspection succeeds.
                {irisBlockCountRequest?.modelPath === baseModelPath && irisBlockCountRequest.method === trainingMethod
                  && irisBlockCountRequest.error && !rewiringMethodSupported && <>
                    {" "}{irisBlockCountRequest.error}{" "}
                    <button id="iris-block-count-retry" type="button" className="underline"
                      disabled={loading || irisBlockCountRequest.pending}
                      onClick={() => setIrisBlockCountRevision(value => value + 1)}>Retry block inspection</button>.
                  </>}
              </p>}
              {isMossImageModel && <p className="text-xs text-amber-400 mt-1">MOSS always checkpoints swapped tail blocks. Full partitions use CPU weight/gradient masters with AdamW or Adafactor; ReLoRA partitions keep factors resident and refresh CPU merges. These use conventional backward and support GAS/MNT; Full supports EMA. Host RAM and gradient transfer costs increase. Full-frame Full/ReLoRA also select conventional streaming with AdamW, accumulation, EMA, depth transforms or a refiner; Full requires AdamW/Adafactor. Other mutable runs keep the fused optimizer and GAS1. LoRA/Control can select H2D-only for resident adapters. Partition and full-frame streaming support TREAD, stochastic depth and folded BlockSkip for Full/ReLoRA or H2D-only LoRA/Control; Full also supports all refiner update modes. New streaming-mode CUDA acceptance is pending.</p>}
              {blocksToSwap > 0 && blockSwapLayerCount !== null && (baseModelArch !== "iris_3b" || blocksToSwap < blockSwapLayerCount) && (
                <p id="training-block-swap-share" className="text-xs text-blue-400 mt-1">
                  {baseModelArch === "iris_3b" ? <>Streamed blocks: {blocksToSwap}/{blockSwapLayerCount} ({Math.round((blocksToSwap / blockSwapLayerCount) * 100)}% of blocks)</>
                    : <>Approximate transformer-layer share streamed: ~{Math.min(100, Math.round((blocksToSwap / blockSwapLayerCount) * 100))}%</>}
                </p>
              )}
              {senseNovaBlockSwap && blocksToSwap > 0 && (
                <p className="text-xs text-gray-500 mt-1">
                  Understanding and generation weights use separate branch keys. LoRA streams the frozen base automatically; full fine-tuning writes updated weights back. MoT Phase Eviction and 4-phase eviction remain optional and can cover the resident layers.
                </p>
              )}
            </div>
            )}

            {/* Use Pinned Memory */}
            {!blockSwapUnsupported && blocksToSwap > 0 && (
              <div className="flex items-center space-x-2">
                <input
                  type="checkbox"
                  id="use-pinned-memory"
                  checked={usePinnedMemory}
                  onChange={(e) => updateParam("use_pinned_memory", e.target.checked)}
                  className="w-4 h-4"
                />
                <label htmlFor="use-pinned-memory" className="text-xs text-gray-300 cursor-pointer">
                  Use Pinned Memory {isIris3BModel ? "(request pinned block-swap buffers; allocation may fall back)" : "(faster CPU-GPU transfer)"}
                </label>
              </div>
            )}

            {/* H2D-only block swap (selectable on non-SenseNova paths) */}
            {!blockSwapUnsupported && blocksToSwap > 0 && ((baseModelArch === "flux2" && trainingMethod === "lora") || mossFrozenBlockSwapAllowed) && (
              <div className="flex items-center space-x-2">
                <input
                  type="checkbox"
                  id="block-swap-h2d-only"
                  checked={Boolean(params.block_swap_h2d_only ?? trainingDefaults?.block_swap_h2d_only)}
                  onChange={(e) => updateParam("block_swap_h2d_only", e.target.checked)}
                  className="w-4 h-4"
                />
                <label htmlFor="block-swap-h2d-only" className="text-xs text-gray-300 cursor-pointer">
                  {isMossImageModel ? "H2D-only (MOSS LoRA/Control or Full refiner_only: frozen DiT streams; trainable leaves remain resident; supports partitions, GAS and EMA)" : "H2D-only (FLUX.2 LoRA: no device-to-host of frozen base; requires gradient checkpointing)"}
                </label>
              </div>
            )}

            {/* Transfer ring size */}
            {!blockSwapUnsupported && blocksToSwap > 0 && (
              <div>
                <label className="block text-xs text-gray-400 mb-1">Ring Size (GPU weight buffer slots)</label>
                <input
                  type="number"
                  min={senseNovaBlockSwap ? 2 : 1}
                  max={4}
                  value={params.block_swap_ring_size ?? 2}
                  onChange={(e) => updateParam("block_swap_ring_size", e.target.value === '' ? (undefined as any) : parseInt(e.target.value))}
                  onBlur={(e) => {
                    const value = parseInt(e.target.value);
                    const minimum = senseNovaBlockSwap ? 2 : 1;
                    if (e.target.value === '' || isNaN(value) || value < minimum) {
                      updateParam("block_swap_ring_size", 2);
                    }
                  }}
                  className="w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200"
                />
                {senseNovaBlockSwap && (
                  <p className="text-xs text-gray-500 mt-1">
                    Minimum 2: mixed-token calls can need both branches of one layer simultaneously.
                  </p>
                )}
              </div>
            )}

            {rewiringArchitectures.includes(getModelArchitecture(baseModelPath) ?? "") && showsTrainingRewiring(baseModelArch, trainingMethod) && (
              <DiTRewiringEditor key={rewiringSourceKey} modelPath={rewiringModelPath} resolution={Math.max(...baseResolutions)}
                trainingResume={rewiringResume}
                mode={params.dit_rewiring_mode} spec={params.dit_rewiring_spec}
                transition={params.dit_structure_transition}
                tokenPolicy={params.vae_swap_token_policy}
                onTokenPolicyChange={trainingMethod === 'full_finetune' ? value => updateParam("vae_swap_token_policy", value) : undefined}
                onTransition={trainingMethod === 'full_finetune' ? enabled => {
                  setValidatedRewiring(null);
                  setParams(prev => ({ ...prev, dit_structure_transition: enabled }));
                } : undefined}
                onValidated={onRewiringValidated}
                onInspected={onRewiringInspected}
                onInspectionStatus={onRewiringInspectionStatus}
                onUseLatestCheckpoint={rewiringResume ? () => updateParam("resume_from_checkpoint", "latest") : undefined}
                inheritOnly={baseModelArch === "iris_3b" && trainingMethod === "controlnet"}
                onInitialized={async (path) => {
                  const response = await getModels(true);
                  const models: ModelInfo[] = response.models ?? [];
                  const exported = models.find(model => sameModelPath(model.path, path));
                  if (!exported) throw new Error("Initialized checkpoint was saved, but is absent from the model list. Refresh the model index before selecting it.");
                  setAvailableModels(models);
                  setBaseModelPath(exported.path);
                  setValidatedRewiring(null);
                  setParams(prev => ({ ...prev, dit_rewiring_mode: "inherit", dit_rewiring_spec: null,
                    dit_structure_transition: undefined, resume_from_checkpoint: null }));
                }}
                onChange={(mode, spec) => {
                  setValidatedRewiring(null);
                  setParams(prev => ({ ...prev, dit_rewiring_mode: mode, dit_rewiring_spec: spec }));
                }} />
            )}

            {/* Per-bucket activation offload dispatcher */}
            <div className="pt-2 border-t border-gray-700">
              <div className="flex items-center space-x-2">
                <input
                  type="checkbox"
                  id="activation-dispatch-enable"
                  checked={Boolean(activationDispatchEnable)}
                  disabled={params.activation_dispatch_enable === undefined && !schemaTrainingDefaults}
                  onChange={(e) => updateParam("activation_dispatch_enable", e.target.checked)}
                  className="w-4 h-4"
                />
                <label htmlFor="activation-dispatch-enable" className="text-xs text-gray-300 cursor-pointer">
                  Per-Bucket Activation Offload
                </label>
              </div>
              <p className="text-xs text-gray-500 mt-1">
                Predicts the training peak per resolution bucket before the forward pass and offloads
                saved activations to CPU only on buckets that would exceed the VRAM budget. Proactive
                (no OOM detection). Off by default.
              </p>
              {activationDispatchEnable && (
                <div className="mt-2 space-y-2">
                  <label className="flex items-center gap-2 text-xs text-gray-300 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={Boolean(activationDispatchAllowBatchReduction)}
                      disabled={activationDispatchAllowBatchReduction === undefined}
                      onChange={(e) => updateParam("activation_dispatch_allow_batch_reduction", e.target.checked)}
                      className="w-4 h-4"
                    />
                    Allow micro-batch reduction on predicted/actual overflow
                  </label>
                  <p className="text-xs text-gray-500">
                    Disable to keep the execution batch fixed. The dispatcher widens activation offload instead and fails if the same batch still cannot fit. Fused backward never permits splitting.
                  </p>
                  <label className="block text-xs text-gray-300">Activation Transfer</label>
                  <select
                    value={activationTransferMode ?? ""}
                    disabled={activationTransferMode === undefined}
                    onChange={(e) => updateParam("activation_offload_transfer_mode", e.target.value as "sync" | "async")}
                    className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs"
                  >
                    <option value="" disabled>Loading defaults…</option>
                    <option value="sync">Synchronous pageable (stable)</option>
                    <option value="async">Asynchronous bounded pinned arena</option>
                  </select>
                  <p className="text-xs text-gray-500">
                    Async overlaps device-to-host saves with compute. Restores wait on CUDA events; tensors beyond the fixed pinned budget fall back to synchronous pageable copies.
                  </p>
                  {activationTransferMode === "async" && (
                    <div>
                      <label className="block text-xs text-gray-300 mb-1">Pinned Arena Budget (MB)</label>
                      <input
                        type="number" min={64} max={16384} step={64}
                        value={activationPinnedBudgetMb ?? ""}
                        onChange={(event) => {
                          if (event.target.value === "") updateParam("activation_offload_pinned_budget_mb", undefined);
                          else {
                            const value = Number(event.target.value);
                            if (Number.isInteger(value)) updateParam("activation_offload_pinned_budget_mb", Math.max(64, Math.min(16384, value)));
                          }
                        }}
                        className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs"
                      />
                    </div>
                  )}
                  <label htmlFor="activation-dispatch-margin" className="block text-xs text-gray-300 mb-1">
                    VRAM Safety Margin (GB)
                  </label>
                  <input
                    type="number"
                    id="activation-dispatch-margin"
                    value={activationDispatchMarginGb ?? ""}
                    onChange={(event) => {
                      const value = event.target.value === "" ? undefined : Number(event.target.value);
                      if (value === undefined || Number.isFinite(value) && value >= 0) updateParam("activation_dispatch_margin_gb", value);
                    }}
                    min={0}
                    step="any"
                    className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs"
                  />
                  <p className="text-xs text-gray-500 mt-1">
                    Headroom kept free when deciding offload, to avoid driver spill.
                  </p>
                  <div className="grid grid-cols-3 gap-2">
                    {([
                      ["activation_dispatch_seed_coef", "Initial GiB / workload cell", undefined, "any"],
                      ["activation_dispatch_residual_frac", "Initial resident fraction", 1, 0.05],
                      ["activation_dispatch_threshold_mb", "Saved-tensor threshold (MB)", undefined, 1],
                    ] as const).map(([key, label, max, step]) => (
                      <label key={key} className="text-xs text-gray-400">
                        {label}
                        <input type="number" min={0} max={max} step={step}
                          value={params[key] ?? schemaTrainingDefaults?.[key] ?? ""}
                          disabled={params[key] === undefined && !schemaTrainingDefaults}
                          onChange={(e) => updateParam(key, e.target.value === "" ? undefined : Number(e.target.value))}
                          className="mt-1 w-full px-2 py-1 bg-gray-700 rounded" />
                      </label>
                    ))}
                  </div>
                  <p className="text-xs text-gray-500">
                    Initial estimates are calibrated from measured peaks and packed bytes.
                    {isIris3BModel && " Iris uses full RGB dimensions and a separate predictor. GPU offload speed and memory savings remain unmeasured."}
                  </p>
                </div>
              )}
            </div>

            {(isQwenImage21Model || isMingImageModel || isMossImageModel || isIris3BModel) && (
              <div className="pt-2 border-t border-gray-700">
                <label className="block text-xs text-gray-400 mb-1">Full-KV Query Chunk Tokens</label>
                <input type="number" min={0} step={128}
                  value={params.qwen_full_kv_query_chunk_tokens ?? schemaTrainingDefaults?.qwen_full_kv_query_chunk_tokens ?? ""}
                  disabled={loading || !schemaTrainingDefaults}
                  onChange={(event) => {
                    const value = Number.parseInt(event.target.value);
                    updateParam("qwen_full_kv_query_chunk_tokens", Number.isFinite(value)
                      ? Math.max(0, value) : schemaTrainingDefaults?.qwen_full_kv_query_chunk_tokens);
                  }}
                  className="w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200" />
                <p className="text-xs text-gray-500 mt-1">
                  Chunk query rows while retaining the complete attention context in keys and values. 0 disables it.
                  {isMossImageModel && " MOSS applies this to caption and joint attention. Partitions retain each tile’s full context."}
                  {isMingImageModel && " Ming retains every target layer, reference and caption in the joint context."}
                  {isIris3BModel && " Iris retains image and text K/V at each trunk site and all local pixel K/V in its head. CUDA memory and speed are unmeasured."}
                  FlashAttention may already provide the same memory behavior internally.
                </p>
              </div>
            )}

            {isIris3BModel && (
              <div className="pt-2 border-t border-gray-700 space-y-2">
                <label className="block text-xs text-gray-400">Checkpointed Patch-Trunk Blocks</label>
                <input type="number" min={0} step={1} placeholder="auto"
                  value={params.dit_gradient_checkpointing_blocks ?? ""}
                  onChange={(e) => updateParam("dit_gradient_checkpointing_blocks",
                    e.target.value === "" ? null : Number(e.target.value))}
                  className="w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200" />
                <p className="text-xs text-gray-500">
                  Empty uses every trunk block when gradient checkpointing is enabled.
                  A count selects the prefix; pixel refinement follows the global switch.
                  Swapped trunk blocks remain checkpointed. The server validates the model&apos;s saved depth.
                  Lower counts trade activation memory for less recomputation; Iris performance is unmeasured.
                </p>
              </div>
            )}

            {isIris3BModel && schemaTrainingDefaults && (
              <div className="pt-2 border-t border-gray-700 space-y-2">
                {trainingMethod === "controlnet" && controlSummaryInspection?.modelPath === baseModelPath && <>
                  {controlSummaryInspection.status === "loading" && <p className="text-xs text-gray-400">Reading saved summary headers…</p>}
                  {controlSummaryInspection.status === "error" && <div className="text-xs text-amber-400" role="alert">
                    <p>{controlSummaryInspection.error}</p>
                  </div>}
                  {controlSummaryInspection.status === "ready" && !savedIrisSummary && <p className="text-xs text-gray-400">
                    This model has no saved RGB summaries. Control cannot introduce new summaries; disable summary reuse.
                  </p>}
                </>}
                {savedIrisSummary && <div className="space-y-1 text-xs text-gray-400">
                  <p>Saved summaries require rank {savedIrisSummary.metadata.rank} and {savedIrisSummary.metadata.summary_tokens} tokens.</p>
                  {((params.dit_partition_global_rank ?? schemaTrainingDefaults.dit_partition_global_rank) !== savedIrisSummary.metadata.rank
                    || (params.dit_partition_global_tokens ?? schemaTrainingDefaults.dit_partition_global_tokens) !== savedIrisSummary.metadata.summary_tokens)
                    && <p className="text-amber-400">Current summary dimensions differ from this checkpoint.</p>}
                  <button type="button" disabled={loading} className="px-2 py-1 bg-gray-700 rounded"
                    onClick={() => setParams(prev => {
                      const next = { ...prev, dit_partition_global_adapter_enabled: true,
                        dit_partition_global_rank: savedIrisSummary.metadata.rank, dit_partition_global_tokens: savedIrisSummary.metadata.summary_tokens };
                      if (trainingMethod !== "controlnet") {
                        next.dit_partition_training_enabled = true;
                        delete next.qwen_partition_training_enabled;
                      }
                      delete next.qwen_partition_global_adapter_enabled;
                      delete next.qwen_partition_global_rank;
                      delete next.qwen_partition_global_tokens;
                      return next;
                    })}>Use saved summary settings</button>
                  <p>{trainingMethod === "controlnet"
                    ? "Reuses frozen summary weights. Region and DiT training settings are preserved."
                    : "Enables region and summary training. DiT training must also be enabled."}</p>
                </div>}
                <label className="flex items-center gap-2 text-xs text-gray-300">
                  <input type="checkbox" disabled={loading}
                    checked={params.dit_partition_training_enabled ?? schemaTrainingDefaults.dit_partition_training_enabled}
                    onChange={(e) => updateParam("dit_partition_training_enabled", e.target.checked)} />
                  Complete-Coverage Iris Region Training
                </label>
                <p className="text-xs text-gray-500">
                  Shares full-image noise and timesteps; each pixel contributes once through its core.
                  Local attention changes the training objective. CUDA memory, speed and quality remain unmeasured.
                  Requires conventional backward. Native/residual/hybrid region Block Swap uses CUDA, checkpointing, mutable H2D/D2H policy and a CPU-capable conventional optimizer with zero optimizer groups. Streamed gradients accumulate on CPU, requiring additional host memory and blocking transfers; physical CUDA acceptance is pending. Token-threshold full-frame fallback keeps the original full-frame objective. Hybrid Block Swap supports full-frame or region training without encoder replay; ReLoRA and fused backward remain refused. REPA uses one full-image teacher grid and area-weighted core alignment on native/residual/hybrid Full/LoRA and Standard/LLLite Control; taps must satisfy routing, folding and dropout constraints. Native TREAD caches one local token set per region for Control and auxiliary replay; active routed spans are excluded from stochastic depth. Native folded BlockSkip supports Full/LoRA and Standard/LLLite Control, including auxiliary replay and region Block Swap with host gradient accumulation and zero optimizer groups; residual/hybrid folded combinations remain refused. Native RGB crop loss chooses one full-image crop with the selected metric and SNR band; it uses a second forward pass per region shared with seam and regularization replay. SNR/Energy regularization preserves full-image statistics with a second forward pass per region. Native stochastic depth shares one mask across all regions and Control branches, including seam replay.
                  Standard and LLLite Control support aligned conditions and full-image outpaint loss normalization.
                  Outpaint seam-gradient loss includes region boundaries. Nonzero seam weights add a second forward pass per region.
                </p>
                <label className="flex items-center gap-2 text-xs text-gray-300">
                  <input type="checkbox" disabled={loading || (trainingMethod === "controlnet" && !savedIrisSummary
                    && !(params.dit_partition_global_adapter_enabled ?? schemaTrainingDefaults.dit_partition_global_adapter_enabled))}
                    checked={params.dit_partition_global_adapter_enabled ?? schemaTrainingDefaults.dit_partition_global_adapter_enabled}
                    onChange={(e) => updateParam("dit_partition_global_adapter_enabled", e.target.checked)} />
                  {trainingMethod === "controlnet" ? "Reuse frozen RGB summaries from checkpoint" : "Train full-image RGB summaries"}
                </label>
                {(params.dit_partition_global_adapter_enabled ?? schemaTrainingDefaults.dit_partition_global_adapter_enabled) && <>
                  <div className="grid grid-cols-2 gap-2">
                    {([
                      ["dit_partition_global_rank", "Summary rank", 512],
                      ["dit_partition_global_tokens", "Summary tokens", 256],
                    ] as const).map(([key, label, maximum]) => (
                      <label key={key} className="text-xs text-gray-400">{label}
                        <input type="number" min={1} max={maximum} step={1} disabled={loading || (trainingMethod === "controlnet" && !!savedIrisSummary)}
                          value={params[key] ?? schemaTrainingDefaults[key] ?? ""}
                          onChange={(e) => updateParam(key, e.target.value === "" ? schemaTrainingDefaults[key] : Number(e.target.value))}
                          className="block w-full bg-gray-800 text-gray-200" />
                      </label>
                    ))}
                  </div>
                  {trainingMethod === "controlnet" ? <p className="text-xs text-gray-500">
                    Control retains the checkpoint&apos;s existing summaries frozen. Use its saved dimensions;
                    Control cannot create or resize summaries. Full-frame and region training both support reuse.
                  </p> : <p className="text-xs text-gray-500">
                    Full saves the complete summary module; LoRA includes its full weights alongside low-rank branches.
                    Generation restores the module. Resume requires the same rank and token count.
                    Hybrid structural payloads still require strength 1 and a full generation step range.
                    LoRA on a Full checkpoint keeps its existing summaries frozen and trains an additional summary branch. Use matching summary dimensions and retain the same base for resume and generation.
                  </p>}
                  {trainingMethod !== "controlnet" && (!(params.dit_partition_training_enabled ?? schemaTrainingDefaults.dit_partition_training_enabled)
                    || !trainUnet || !["full_finetune", "lora"].includes(trainingMethod)) && <p className="text-xs text-amber-400">
                    Enable region training and DiT training with Full or LoRA, or disable summaries before submitting.
                  </p>}
                </>}
                {(params.dit_partition_training_enabled ?? schemaTrainingDefaults.dit_partition_training_enabled) && <div className="grid grid-cols-2 gap-2">
                  <label className="text-xs text-gray-400">When to partition
                    <select disabled={loading} value={params.dit_partition_mode ?? schemaTrainingDefaults.dit_partition_mode}
                      onChange={(e) => updateParam("dit_partition_mode", e.target.value as "fixed" | "token_threshold")}
                      className="block w-full bg-gray-800 text-gray-200">
                      <option value="token_threshold">Full / 2 / 4 regions by patch tokens</option>
                      <option value="fixed">Fixed count for every image</option>
                    </select>
                  </label>
                  <label className="text-xs text-gray-400">Fixed region count
                    <select disabled={loading} value={params.dit_partition_fixed_count ?? schemaTrainingDefaults.dit_partition_fixed_count}
                      onChange={(e) => updateParam("dit_partition_fixed_count", Number(e.target.value) as 2 | 4)}
                      className="block w-full bg-gray-800 text-gray-200">
                      <option value={2}>2</option><option value={4}>4</option>
                    </select>
                  </label>
                  {([
                    ["dit_partition_full_frame_max_tokens", "Full-frame patch-token limit", 1, undefined, 1],
                    ["dit_partition_halo_tokens", "Halo in patch tokens (even)", 0, undefined, 2],
                    ["dit_partition_split_ratio_min", "Minimum split ratio", 0.0001, 0.5, 0.01],
                    ["dit_partition_split_ratio_max", "Maximum split ratio", 0.5, 0.9999, 0.01],
                    ["dit_partition_seed", "Partition seed", undefined, undefined, 1],
                  ] as const).map(([key, label, minimum, maximum, step]) => (
                    <label key={key} className="text-xs text-gray-400">{label}
                      <input type="number" disabled={loading} min={minimum} max={maximum} step={step}
                        value={params[key] ?? schemaTrainingDefaults[key] ?? ""}
                        onChange={(e) => updateParam(key, e.target.value === "" ? schemaTrainingDefaults[key] : Number(e.target.value))}
                        className="block w-full bg-gray-800 text-gray-200" />
                    </label>
                  ))}
                  <label className="text-xs text-gray-400">Partition checkpoint prefix
                    <input type="number" disabled={loading} min={0} step={1} placeholder="Use main policy"
                      value={params.dit_partition_gradient_checkpointing_blocks ?? ""}
                      onChange={(e) => updateParam("dit_partition_gradient_checkpointing_blocks", e.target.value === "" ? null : Number(e.target.value))}
                      className="block w-full bg-gray-800 text-gray-200" />
                  </label>
                  <label className="flex items-center gap-2 text-xs text-gray-400">
                    <input type="checkbox" disabled={loading}
                      checked={params.dit_partition_profile ?? schemaTrainingDefaults.dit_partition_profile}
                      onChange={(e) => updateParam("dit_partition_profile", e.target.checked)} />
                    Record region wall time and token counts
                  </label>
                  <p className="col-span-2 text-xs text-gray-500">
                    Counts (pixel H / native patch size) × (pixel W / native patch size).
                    At the limit: full frame; above: 2 regions; at 4×: 4 regions.
                    U-net and hybrid inputs expand to aligned halos; small canvases may keep full-image inputs.
                    Empty checkpoint prefix preserves the main policy. The server checks the saved depth.
                  </p>
                </div>}
              </div>
            )}

            {(isQwenImage21Model || isMingImageModel || isAnimaModel(baseModelPath) || isMossImageModel) && (
              <div className="pt-2 border-t border-gray-700 space-y-2">
                <div className="flex items-center space-x-2">
                  <input
                    type="checkbox"
                    id="qwen-partition-training"
                    checked={params.dit_partition_training_enabled ?? DEFAULT_PARAMS.dit_partition_training_enabled}
                    onChange={(e) => updateParam("dit_partition_training_enabled", e.target.checked)}
                    className="w-4 h-4"
                  />
                  <label htmlFor="qwen-partition-training" className="text-xs text-gray-300 cursor-pointer">
                    Complete-Coverage Tiled Training (experimental baseline)
                  </label>
                </div>
                <p className="text-xs text-amber-400">
                  Processes every image region before one optimizer step and may lower peak activation,
                  but removes target attention between regions. This is not numerically equivalent to a full forward.
                </p>
                {isMossImageModel && <p className="text-xs text-gray-400">
                  MOSS counts the active parent-grid H × W tokens, or packed latent tokens without a parent grid, and replays each tile during backward. Native codec and residual/gated/hybrid U-Nets are supported, including equipped spatial parent grids. Calibrated target-native codecs also support partitions and summaries. LoRA/Control can combine partitions with H2D-only Block Swap and resident adapters. Full/ReLoRA partitions use conventional streaming: Full updates CPU weight/gradient masters with AdamW/Adafactor; ReLoRA refreshes merged CPU bases. Host RAM and gradient transfer costs increase. Native flat grids support TREAD, stochastic depth and folded BlockSkip with per-tile replay plans. Full local refiners support flat-grid depth plans in all three update modes, including refiner-only with a frozen DiT. U-Net supports stochastic depth with a shared block mask across resolutions and teacher replay; TREAD supports U-Net grids; pooling, upsampling and learned structural operators keep the full grid. U-Net folded BlockSkip keeps dense teacher values and live dense structural gradients; it corrects restored features before one full-canvas refiner call. U-Net cores and halos align to cumulative downsampling and parent ratios; halos also cover hybrid convolutions and rational parent resampling. Small grids may not fit the requested split count. New codec swaps require Full training; LoRA/ReLoRA/Control inherit a calibrated source. Full training can refine the stitched prediction and features once across the complete canvas; all three refiner modes are supported. Block limits are validated against the saved model depth. Full-frame previews remain available.
                </p>}
                {isMossImageModel && trainingMethod !== "full_finetune" && trainingMethod !== "lora" && trainingMethod !== "relora" && trainingMethod !== "controlnet" && params.dit_partition_global_adapter_enabled && <p className="text-xs text-amber-400">
                  MOSS global summaries require Full, LoRA, FP32 ReLoRA or Control training with a native or calibrated target-native codec.
                  <button type="button" onClick={() => updateParam("dit_partition_global_adapter_enabled", false)} className="ml-2 underline">Disable global summaries</button>
                </p>}
                {(isMingImageModel || isAnimaModel(baseModelPath) || isMossImageModel) && params.dit_partition_global_adapter_enabled &&
                  ((!isMossImageModel && !params.dit_partition_training_enabled) || (!trainUnet && !(isMossImageModel && trainingMethod === "controlnet"))) && (
                    <p className="text-xs text-amber-400">
                      {isMossImageModel ? "MOSS global summaries support full-frame or tiled training; enable DiT training except for Control." : "Global summaries require tiled training and DiT training. Restore both settings or disable global summaries before submitting."}
                      <button type="button" onClick={() => updateParam("dit_partition_global_adapter_enabled", false)} className="ml-2 underline">Disable global summaries</button>
                    </p>
                  )}
                {showConvRotTrainingControls && <div>
                  <label className="block text-xs text-gray-400 mb-1">ConvRot Training Backward Cache</label>
                  <select
                    value={convrotTrainingForward ?? ""}
                    onChange={(e) => updateParam("qwen_convrot_training_forward", e.target.value as NonNullable<TrainingRunCreateRequest["qwen_convrot_training_forward"]>)}
                    className="w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200"
                  >
                    <option value="auto">{isMossImageModel ? "Auto (preserve native MOSS behavior)" : "Auto (bounded prefetch for compatible ConvRot bases)"}</option>
                    <option value="cached_bf16" disabled={isMossImageModel && trainingMethod !== "lora" && trainingMethod !== "controlnet" && !mossFrozenRefiner}>Full BF16 backward cache</option>
                    <option value="prefetch_bf16" disabled={isMossImageModel && trainingMethod !== "lora" && trainingMethod !== "controlnet" && !mossFrozenRefiner}>Bounded block cache + async prefetch</option>
                    <option value="transient_bf16" disabled={isMossImageModel && trainingMethod !== "lora" && trainingMethod !== "controlnet" && !mossFrozenRefiner}>Transient per-layer rebuild (diagnostic)</option>
                    <option value="dequant" disabled={isMossImageModel && trainingMethod !== "lora" && trainingMethod !== "controlnet" && !mossFrozenRefiner}>Dense dequant forward</option>
                  </select>
                  {isMossImageModel && <p className="mt-1 text-xs text-amber-400">
                    Auto preserves the existing MOSS path. Explicit overrides require LoRA, Control or Full refiner-only with a frozen DiT. Auto retains a saved optimized artifact function. Optimized modes require CUDA and BF16 weights/training; cached modes exclude Block Swap. CPU wiring and artifact checks are separate from pending CUDA speed, memory and quality acceptance. Saved adapters bind the base function across resume and generation.
                    {trainingMethod !== "lora" && trainingMethod !== "controlnet" && !mossFrozenRefiner && " Select Auto to clear this override before starting this method."}
                  </p>}
                  {isMingImageModel && <p className="mt-1 text-xs text-gray-400">
                    Optimized modes require a ConvRot base, CUDA and BF16 training. Cached modes exclude block swap.
                    Auto keeps dense or incompatible bases on dequant. Ming speed and memory use await hardware validation.
                  </p>}
                </div>}
                {showConvRotTrainingControls && (trainingMethod === "lora" || (isMossImageModel && (trainingMethod === "controlnet" || mossFrozenRefiner))) && (convrotTrainingForward === "prefetch_bf16" || (!isMossImageModel && convrotTrainingForward === "auto")) ? (
                  <div className="grid grid-cols-2 gap-2">
                    <div>
                      <label className="block text-xs text-gray-400 mb-1">Cache Blocks</label>
                      <input
                        type="number" min={1} max={8}
                        value={params.qwen_convrot_backward_cache_blocks ?? (trainingDefaults?.qwen_convrot_backward_cache_blocks as number | undefined) ?? ""}
                        onChange={(e) => {
                          if (!e.target.value) return;
                          const blocks = Math.max(1, Math.min(8, Math.trunc(Number(e.target.value))));
                          if (!Number.isFinite(blocks)) return;
                          updateParam("qwen_convrot_backward_cache_blocks", blocks);
                          const depth = params.qwen_convrot_backward_prefetch_depth ?? trainingDefaults?.qwen_convrot_backward_prefetch_depth;
                          if (typeof depth === "number" && Number.isFinite(depth) && depth >= blocks) updateParam("qwen_convrot_backward_prefetch_depth", blocks - 1);
                        }}
                        className="w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200"
                      />
                    </div>
                    <div>
                      <label className="block text-xs text-gray-400 mb-1">Prefetch Depth</label>
                      <input
                        type="number" min={0} max={7}
                        value={params.qwen_convrot_backward_prefetch_depth ?? (trainingDefaults?.qwen_convrot_backward_prefetch_depth as number | undefined) ?? ""}
                        onChange={(e) => {
                          if (!e.target.value) return;
                          const depth = Math.trunc(Number(e.target.value));
                          const blocks = params.qwen_convrot_backward_cache_blocks ?? trainingDefaults?.qwen_convrot_backward_cache_blocks;
                          if (Number.isFinite(depth) && typeof blocks === "number" && Number.isFinite(blocks))
                            updateParam("qwen_convrot_backward_prefetch_depth", Math.max(0, Math.min(7, blocks - 1, depth)));
                        }}
                        className="w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200"
                      />
                    </div>
                  </div>
                ) : null}
                <div>
                  <label className="block text-xs text-gray-400 mb-1">Checkpoint placement</label>
                  <select
                    value={params.dit_gradient_checkpointing_policy ?? (trainingDefaults?.dit_gradient_checkpointing_policy as string | undefined) ?? ""}
                    onChange={(e) => updateParam("dit_gradient_checkpointing_policy", e.target.value as "prefix" | "token_grid")}
                    className="w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200"
                  >
                    <option value="" disabled>Loading API default</option>
                    <option value="prefix">First blocks (prefix)</option>
                    <option value="token_grid">Larger token grids first</option>
                  </select>
                  <p className="text-xs text-gray-500 mt-1">Uses the same block count. Larger-grid placement prioritizes fine U-Net blocks; flat grids keep index order.</p>
                </div>
                {!isMossImageModel && (
                <div>
                  <label className="block text-xs text-gray-400 mb-1">Full-frame Checkpointed Blocks</label>
                  <input
                    type="number"
                    min={0}
                    max={isMingImageModel || isMossImageModel ? undefined : isAnimaModel(baseModelPath) ? 28 : 32}
                    placeholder="auto"
                    value={params.dit_gradient_checkpointing_blocks ?? ""}
                    onChange={(e) => updateParam(
                      "dit_gradient_checkpointing_blocks",
                      e.target.value === "" ? null : Math.max(0, (isMingImageModel || isMossImageModel) ? (parseInt(e.target.value) || 0) : Math.min(isAnimaModel(baseModelPath) ? 28 : 32, parseInt(e.target.value) || 0))
                    )}
                    className="w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200"
                  />
                  <p className="text-xs text-gray-500 mt-1">
                    {isAnimaModel(baseModelPath) ? "Empty preserves the Anima checkpointing mode on all blocks. The server validates the saved model's native depth." : isMingImageModel ? "When checkpointing is enabled, empty checkpoints all main blocks. Refiners follow the global checkpointing switch; the server checks the native main-stream depth." : "Empty uses the Qwen resolution policy (16/24/32). Lower values trade VRAM for less recomputation only when measured safe."}
                  </p>
                </div>
                )}
                {params.dit_partition_training_enabled && (
                  <div className="grid grid-cols-2 gap-2">
                    <div className="col-span-2">
                      <label className="block text-xs text-gray-400 mb-1">When to partition</label>
                      <select
                        value={params.dit_partition_mode ?? DEFAULT_PARAMS.dit_partition_mode}
                        onChange={(e) => updateParam("dit_partition_mode", e.target.value as TrainingRunCreateRequest["dit_partition_mode"])}
                        className="w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200"
                      >
                        <option value="token_threshold">Full / 2 / 4 regions by latent tokens</option>
                        <option value="fixed">Every image (legacy fixed mode)</option>
                        {isAnimaModel(baseModelPath) && <option value="tile_budget" disabled={params.anima_partition_execution !== "stagewise" && params.anima_partition_execution !== "global_kv"}>Weighted tile budgets</option>}
                      </select>
                    </div>
                    {(params.dit_partition_mode ?? DEFAULT_PARAMS.dit_partition_mode) !== "fixed" && (
                      <div className="col-span-2">
                        <label className="block text-xs text-gray-400 mb-1">Full-frame limit (latent image tokens)</label>
                        <input
                          type="number"
                          min={1}
                          step={1}
                          value={params.dit_partition_full_frame_max_tokens ?? ""}
                          placeholder="Server default"
                          onChange={(e) => updateParam("dit_partition_full_frame_max_tokens", Number.isFinite(e.target.valueAsNumber) ? Math.max(1, Math.round(e.target.valueAsNumber)) : undefined)}
                          className="w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200"
                        />
                        <p className="text-xs text-gray-500 mt-1">
                          {params.dit_partition_mode === "tile_budget" ? "Images at or below this limit stay full frame. Above it, choose a weighted tile budget and use the fewest regions that fit." : isMingImageModel ? "Counts target frames × native patch-grid tokens, including any parent lift. References are retained in full. At the limit: full frame; above: 2 regions; at 4×: 4 regions." : isAnimaModel(baseModelPath) ? "Counts fine hidden tokens after parent lift. At the limit: full frame; above: 2 regions; at 4×: 4 regions. Halos can make individual regions larger than the trigger." : "At or below this latent H × W: full frame. Above it: 2 regions; at 4× the limit or above: 4 regions."}
                        </p>
                      </div>
                    )}
                    {showAnimaFullFrameMix && <div className="col-span-2 space-y-2 text-xs">
                      <div className="grid grid-cols-2 gap-2">
                        <label>Full-frame mix (%) <input type="number" min={0} max={100} step="any"
                          value={params.anima_partition_full_frame_mix_probability == null ? "" : params.anima_partition_full_frame_mix_probability * 100}
                          placeholder="Server default" className="w-full rounded bg-gray-800 p-1"
                          onChange={e => updateParam("anima_partition_full_frame_mix_probability", e.target.value === "" ? undefined : e.target.valueAsNumber / 100)} /></label>
                        <label>Mixed full-frame token ceiling <input type="number" min={1} step={1}
                          value={params.anima_partition_full_frame_mix_max_tokens ?? ""}
                          className="w-full rounded bg-gray-800 p-1"
                          onChange={e => updateParam("anima_partition_full_frame_mix_max_tokens", e.target.value === "" ? undefined : e.target.valueAsNumber)} /></label>
                      </div>
                      <p className="text-gray-500">Mix full-frame and tiled batches between the normal limit and this ceiling. Activation Dispatch selects tiles before the forward pass when full frame exceeds the GPU budget.</p>
                    </div>}
                    {params.dit_partition_mode === "tile_budget" && <div className="col-span-2 space-y-2 text-xs">
                      <p className="text-gray-400">Tile token limits and relative weights for split batches.</p>
                      {animaTileBudgets.map((budget, index) => <div key={index} className="flex flex-wrap items-center gap-2">
                        <label>Max tokens <input type="number" min={1} step={1} value={budget.max_tokens || ""}
                          className="w-24 rounded bg-gray-800 p-1"
                          onChange={e => updateParam("anima_partition_tile_budgets", animaTileBudgets.map((entry, i) =>
                            i === index ? { ...entry, max_tokens: Number(e.target.value) } : entry))} /></label>
                        <label>Weight <input type="number" min={0} step="any" value={budget.weight || ""}
                          className="w-20 rounded bg-gray-800 p-1"
                          onChange={e => updateParam("anima_partition_tile_budgets", animaTileBudgets.map((entry, i) =>
                            i === index ? { ...entry, weight: Number(e.target.value) } : entry))} /></label>
                        <button type="button" className="rounded bg-gray-800 px-2 py-1"
                          onClick={() => updateParam("anima_partition_tile_budgets", animaTileBudgets.filter((_, i) => i !== index))}>Remove</button>
                      </div>)}
                      <button type="button" className="rounded bg-gray-800 px-2 py-1"
                        onClick={() => updateParam("anima_partition_tile_budgets", [...animaTileBudgets, { max_tokens: 0, weight: 1 }])}>Add tile budget</button>
                      <label className="ml-3">Max regions <input type="number" min={2} max={16} step={1}
                        value={params.anima_partition_max_regions ?? ""} placeholder="Server default" className="w-28 rounded bg-gray-800 p-1"
                        onChange={e => updateParam("anima_partition_max_regions", e.target.value === "" ? undefined : e.target.valueAsNumber)} /></label>
                    </div>}
                    {(params.dit_partition_mode ?? DEFAULT_PARAMS.dit_partition_mode) === "fixed" && <div>
                      <label className="block text-xs text-gray-400 mb-1">Regions</label>
                      <select
                        value={params.dit_partition_fixed_count ?? DEFAULT_PARAMS.dit_partition_fixed_count}
                        onChange={(e) => updateParam("dit_partition_fixed_count", parseInt(e.target.value) as 2 | 4)}
                        className="w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200"
                      >
                        <option value={2}>2 regions</option>
                        <option value={4}>4 regions</option>
                      </select>
                    </div>}
                    <div>
                      <label className="block text-xs text-gray-400 mb-1">Halo ({isMossImageModel ? "packed tokens" : isMingImageModel ? "spatial patch tokens" : "latent tokens"})</label>
                      <input
                        type="number"
                        min={0}
                        step={isMossImageModel ? 1 : 2}
                        value={params.dit_partition_halo_tokens ?? DEFAULT_PARAMS.dit_partition_halo_tokens}
                        onChange={(e) => updateParam("dit_partition_halo_tokens", Math.max(0, parseInt(e.target.value) || 0))}
                        className="w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200"
                      />
                    </div>
                    <div>
                      <label className="block text-xs text-gray-400 mb-1">Partition Checkpointed Blocks</label>
                      <input
                        type="number"
                        min={0}
                        max={isMingImageModel || isMossImageModel ? undefined : isAnimaModel(baseModelPath) ? 28 : 32}
                        placeholder="auto"
                        value={params.dit_partition_gradient_checkpointing_blocks ?? ""}
                        onChange={(e) => {
                          updateParam(
                            "dit_partition_gradient_checkpointing_blocks",
                            e.target.value === "" ? null : Math.max(0, (isMingImageModel || isMossImageModel) ? (parseInt(e.target.value) || 0) : Math.min(isAnimaModel(baseModelPath) ? 28 : 32, parseInt(e.target.value) || 0))
                          );
                        }}
                        className="w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200"
                      />
                      <p className="text-xs text-gray-500 mt-1">
                        Empty preserves the resolved full-frame checkpoint count; a lower override can increase peak VRAM. {isQwenImage21Model && "Zero was slower and larger in the SM89 probe."}
                      </p>
                    </div>
                    {(isQwenImage21Model || isMingImageModel || isAnimaModel(baseModelPath) || isMossImageModel) && <label className="flex items-center gap-2 self-end pb-1 text-xs text-gray-300 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={params.dit_partition_profile ?? DEFAULT_PARAMS.dit_partition_profile}
                        onChange={(e) => updateParam("dit_partition_profile", e.target.checked)}
                        className="w-4 h-4"
                      />
                      Synchronized CUDA timing
                    </label>}

                  </div>
                )}
                {(params.dit_partition_training_enabled || isMossImageModel) && (
                  <div className="grid grid-cols-2 gap-3">
                    {(!isMossImageModel || trainingMethod === "full_finetune" || trainingMethod === "lora" || trainingMethod === "relora" || trainingMethod === "controlnet") && (<>
                    <label className="col-span-2 flex items-center gap-2 text-xs text-gray-300 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={params.dit_partition_global_adapter_enabled ?? DEFAULT_PARAMS.dit_partition_global_adapter_enabled}
                        onChange={(e) => updateParam("dit_partition_global_adapter_enabled", e.target.checked)}
                        className="w-4 h-4"
                      />
                      Train low-rank full-canvas summary adapter
                    </label>
                    {isAnimaModel(baseModelPath) && <div className="col-span-2 space-y-1">
                      <label className="block text-xs text-gray-400">Partition execution</label>
                      <select
                        value={params.anima_partition_execution ?? ""}
                        onChange={e => updateParam("anima_partition_execution", (e.target.value || undefined) as TrainingRunCreateRequest["anima_partition_execution"])}
                        className="w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200">
                        <option value="">Server default</option>
                        <option value="local">Local regions</option>
                        <option value="stagewise">Fine tiles with shared coarse stage</option>
                        <option value="global_kv">Tile-complete with Global-Pass KV &amp; anchors</option>
                      </select>
                      <p className="text-xs text-gray-500">A saved stagewise or global_kv checkpoint retains its architecture when Local regions is selected.</p>
                      {params.anima_partition_execution === "global_kv" && <div className="grid grid-cols-3 gap-2 pt-1">
                        <div>
                          <label className="block text-xs text-gray-400">Global-KV rank</label>
                          <input type="number" min={16} max={512} step={1}
                            value={params.anima_global_kv_rank ?? ""} placeholder="Server default"
                            onChange={e => updateParam("anima_global_kv_rank", Number.isFinite(e.target.valueAsNumber) ? Math.min(512, Math.max(16, Math.round(e.target.valueAsNumber))) : undefined)}
                            className="w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200" />
                        </div>
                        <div>
                          <label className="block text-xs text-gray-400">Global max tokens</label>
                          <input type="number" min={256} max={4096} step={64}
                            value={params.anima_global_kv_max_tokens ?? ""} placeholder="Server default"
                            onChange={e => updateParam("anima_global_kv_max_tokens", Number.isFinite(e.target.valueAsNumber) ? Math.min(4096, Math.max(256, Math.round(e.target.valueAsNumber))) : undefined)}
                            className="w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200" />
                        </div>
                        <div>
                          <label className="block text-xs text-gray-400">Global-KV LR factor</label>
                          <input type="number" min={0.1} max={10000} step={1}
                            value={params.anima_global_kv_lr_factor ?? ""} placeholder="Server default"
                            onChange={e => updateParam("anima_global_kv_lr_factor", Number.isFinite(e.target.valueAsNumber) ? e.target.valueAsNumber : undefined)}
                            className="w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200" />
                        </div>
                        <div>
                          <label className="block text-xs text-gray-400">Global-KV LR decay steps</label>
                          <input type="number" min={0} max={1000000} step={100}
                            value={params.anima_global_kv_lr_decay_steps ?? ""} placeholder="Server default"
                            onChange={e => updateParam("anima_global_kv_lr_decay_steps", Number.isFinite(e.target.valueAsNumber) ? Math.min(1000000, Math.max(0, Math.round(e.target.valueAsNumber))) : undefined)}
                            className="w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200" />
                        </div>
                        <div>
                          <label className="block text-xs text-gray-400">Global-KV backbone hold steps</label>
                          <input type="number" min={0} max={1000000} step={100}
                            value={params.anima_global_kv_hold_steps ?? ""} placeholder="Server default"
                            onChange={e => updateParam("anima_global_kv_hold_steps", Number.isFinite(e.target.valueAsNumber) ? Math.min(1000000, Math.max(0, Math.round(e.target.valueAsNumber))) : undefined)}
                            className="w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200" />
                          <p className="text-xs text-gray-500">Partitioned updates that train only the Global-KV coupling; the backbone gets no gradient. Arming restarts the coupling LR convergence. 0 = off.</p>
                        </div>
                      </div>}
                      {params.anima_partition_execution === "stagewise" && <>
                        <p className="text-xs text-gray-500">Experimental native hybrid execution. Requires zero halo; saved global summaries are bypassed. Resource and quality acceptance are required before production.</p>
                        <label className="block text-xs text-gray-400">Fixed position coefficient</label>
                        <input type="number" min={0} step={0.001}
                          value={params.anima_stagewise_position_scale ?? ""} placeholder="Server default"
                          onChange={e => updateParam("anima_stagewise_position_scale", Number.isFinite(e.target.valueAsNumber) ? e.target.valueAsNumber : undefined)}
                          className="w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200" />
                        <p className="text-xs text-gray-500">Zero is the comparison control. A saved coefficient applies to full-frame and tiled generation alike.</p>
                      </>}
                      <label className="flex items-center gap-2 text-xs text-gray-300">
                        <input type="checkbox"
                          checked={Boolean(params.anima_partition_position_enabled ?? DEFAULT_PARAMS.anima_partition_position_enabled)}
                          onChange={(e) => updateParam("anima_partition_position_enabled", e.target.checked)} />
                        Add direct absolute-coordinate conditioning
                      </label>
                      <p className="text-xs text-gray-500">
                        Full fine-tuning with global summaries only. Adds a zero-initialized position branch alongside summaries;
                        existing weights and optimizer moments continue. Once saved, the branch restores automatically in partitioned generation and training.
                        Unchecking does not remove a branch already saved in the checkpoint.
                      </p>
                    </div>}
                    {params.dit_partition_global_adapter_enabled && (
                      <>
                        <div>
                          <label className="block text-xs text-gray-400 mb-1">Global Rank</label>
                          <input
                            type="number" min={1} max={512}
                            value={params.dit_partition_global_rank ?? ""}
                            placeholder="Server default"
                            onChange={(e) => updateParam("dit_partition_global_rank", Number.isFinite(e.target.valueAsNumber) ? Math.min(512, Math.max(1, Math.round(e.target.valueAsNumber))) : undefined)}
                            className="w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200"
                          />
                        </div>
                        <div>
                          <label className="block text-xs text-gray-400 mb-1">Global Summary Tokens</label>
                          <input
                            type="number" min={1} max={256}
                            value={params.dit_partition_global_tokens ?? ""}
                            placeholder="Server default"
                            onChange={(e) => updateParam("dit_partition_global_tokens", Number.isFinite(e.target.valueAsNumber) ? Math.min(256, Math.max(1, Math.round(e.target.valueAsNumber))) : undefined)}
                            className="w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200"
                          />
                        </div>
                        <p className="col-span-2 text-xs text-gray-500">
                          {isMossImageModel ? "MOSS trains summaries in full-frame or tiled execution and saves FP32 summaries in Full checkpoints or source-bound LoRA/ReLoRA/Control payloads. Codec-bound payloads require the same saved alignment. Control follows strength/window/spatial gate with a GLOBAL weight. ReLoRA keeps summary weights and optimizer state through factor merges. Generation applies the LoRA summary difference with its strength/window and restores it on unload." : <>Carries learned global content into each tile, only when the batch is split. {isAnimaModel(baseModelPath) ? "Saved with full-parameter checkpoints. Non-partitioned training and full-frame generation bypass the adapter." : isMingImageModel ? "Saved with LoRA or full-parameter checkpoints; Layer summaries include every target layer. Full-frame generation ignores the summary branch." : "Saved with the LoRA checkpoint; full-frame generation ignores this training-only branch."}</>}
                        </p>
                      </>
                    )}
                    </>)}
                  </div>
                )}
              </div>
            )}

            {isIris3BModel && (
              <div className="space-y-2">
                <label className="flex items-center gap-2 text-xs text-gray-300">
                  <input type="checkbox"
                    checked={!!(params.cpu_offload_checkpointing ?? schemaTrainingDefaults?.cpu_offload_checkpointing)}
                    onChange={(e) => updateParam("cpu_offload_checkpointing", e.target.checked)} />
                  CPU-offload checkpoint inputs
                </label>
                <label className="flex items-center gap-2 text-xs text-gray-300">
                  <input type="checkbox"
                    checked={!!(params.async_cpu_offload_checkpointing ?? schemaTrainingDefaults?.async_cpu_offload_checkpointing)}
                    onChange={(e) => updateParam("async_cpu_offload_checkpointing", e.target.checked)} />
                  Pinned CPU storage and asynchronous restore
                </label>
                <p className="text-xs text-gray-500">
                  Requires gradient checkpointing. Applies to checkpointed trunk and pixel
                  blocks and hybrid down/up, refiner, skip and boundary-fusion modules.
                  Pinned mode takes precedence when both are enabled. CPU packing is blocking;
                  restore can be asynchronous. Speed and VRAM savings depend on the run.
                </p>
              </div>
            )}

            {/* Anima-only Phase D memory-optimisation toggles */}
            {isAnimaModel(baseModelPath) && (
              <>
                <div className="flex items-center space-x-2">
                  <input
                    type="checkbox"
                    id="cpu-offload-checkpointing"
                    checked={!!params.cpu_offload_checkpointing}
                    onChange={(e) => updateParam("cpu_offload_checkpointing", e.target.checked)}
                    className="w-4 h-4"
                  />
                  <label htmlFor="cpu-offload-checkpointing" className="text-xs text-gray-300 cursor-pointer">
                    CPU-offload checkpointing (blocking)
                  </label>
                </div>
                <div className="flex items-center space-x-2">
                  <input
                    type="checkbox"
                    id="async-cpu-offload-checkpointing"
                    checked={!!params.async_cpu_offload_checkpointing}
                    onChange={(e) => updateParam("async_cpu_offload_checkpointing", e.target.checked)}
                    className="w-4 h-4"
                  />
                  <label htmlFor="async-cpu-offload-checkpointing" className="text-xs text-gray-300 cursor-pointer">
                    Async CPU-offload checkpointing (non-blocking, faster)
                  </label>
                </div>
                {trainingMethod === "lora" && (
                  <div>
                    <label htmlFor="fp8-base-dtype" className="block text-xs text-gray-300 mb-1">
                      FP8 base weights (LoRA only)
                    </label>
                    <select
                      id="fp8-base-dtype"
                      value={params.fp8_base_dtype ?? ""}
                      onChange={(e) =>
                        updateParam("fp8_base_dtype", e.target.value === "" ? null : e.target.value)
                      }
                      className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs"
                    >
                      <option value="">None (BF16 base)</option>
                      <option value="fp8_e4m3fn">FP8 E4M3</option>
                      <option value="fp8_e5m2">FP8 E5M2</option>
                    </select>
                    <p className="text-xs text-gray-500 mt-1">
                      Quantise the frozen Anima DiT base to FP8 before LoRA wrap.
                    </p>
                  </div>
                )}

                {/* LoRA scope — which DiT module families get LoRA wraps. */}
                {trainingMethod === "lora" && (() => {
                  const scopeCsv: string = (params.anima_lora_scope ?? "attention,mlp,llm_adapter");
                  const scopeSet = new Set(scopeCsv.split(",").map((s: string) => s.trim()).filter(Boolean));
                  const toggle = (tok: string) => {
                    const next = new Set(scopeSet);
                    if (next.has(tok)) next.delete(tok); else next.add(tok);
                    // Keep a deterministic order so YAML diffs stay stable.
                    const ordered = ["attention", "mlp", "mod", "llm_adapter"].filter((t) => next.has(t));
                    updateParam("anima_lora_scope", ordered.join(","));
                  };
                  return (
                    <div>
                      <label className="block text-xs text-gray-300 mb-1">
                        LoRA Scope (which module families get wrapped)
                      </label>
                      <div className="grid grid-cols-2 gap-1.5">
                        {[
                          ["attention", "Attention (Q/K/V/Out)"],
                          ["mlp", "MLP / FFN"],
                          ["mod", "AdaLN modulation"],
                        ].map(([tok, label]) => (
                          <label key={tok} className="flex items-center gap-1.5 text-xs text-gray-300 cursor-pointer">
                            <input
                              type="checkbox"
                              checked={scopeSet.has(tok)}
                              onChange={() => toggle(tok)}
                              className="w-3.5 h-3.5"
                            />
                            <span>{label}</span>
                          </label>
                        ))}
                      </div>
                      <p className="text-xs text-gray-500 mt-1">
                        Default: attention + mlp. Adapter is controlled above. AdaLN modulation is off
                        by default (typically small and easy to overfit).
                      </p>
                    </div>
                  );
                })()}

                {/* Per-group LR multipliers — Full FT only. */}
                {trainingMethod !== "lora" && (
                  <div className="grid grid-cols-2 gap-2">
                    <div>
                      <label htmlFor="anima-attn-mlp-lr-factor" className="block text-xs text-gray-300 mb-1">
                        Attn+MLP LR ×
                      </label>
                      <input
                        type="number"
                        id="anima-attn-mlp-lr-factor"
                        value={params.anima_attn_mlp_lr_factor ?? 1.0}
                        onChange={(e) => updateParam("anima_attn_mlp_lr_factor", e.target.value === '' ? (undefined as any) : parseFloat(e.target.value))}
                        onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) updateParam("anima_attn_mlp_lr_factor", 1.0); }}
                        min={0}
                        step="any"
                        className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm"
                      />
                    </div>
                    <div>
                      <label htmlFor="anima-mod-lr-factor" className="block text-xs text-gray-300 mb-1">
                        AdaLN-mod LR ×
                      </label>
                      <input
                        type="number"
                        id="anima-mod-lr-factor"
                        value={params.anima_mod_lr_factor ?? 1.0}
                        onChange={(e) => updateParam("anima_mod_lr_factor", e.target.value === '' ? (undefined as any) : parseFloat(e.target.value))}
                        onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) updateParam("anima_mod_lr_factor", 1.0); }}
                        min={0}
                        step="any"
                        className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm"
                      />
                    </div>
                  </div>
                )}
              </>
            )}

            {/* Lens-only options */}
            {isLensModel(baseModelPath) && (
              <>
                <div className="flex items-center space-x-2">
                  <input
                    type="checkbox"
                    id="lens-cpu-offload-checkpointing"
                    checked={!!params.cpu_offload_checkpointing}
                    onChange={(e) => updateParam("cpu_offload_checkpointing", e.target.checked)}
                    className="w-4 h-4"
                  />
                  <label htmlFor="lens-cpu-offload-checkpointing" className="text-xs text-gray-300 cursor-pointer">
                    CPU-offload checkpointing (blocking)
                  </label>
                </div>
                <div className="flex items-center space-x-2">
                  <input
                    type="checkbox"
                    id="lens-async-cpu-offload-checkpointing"
                    checked={!!params.async_cpu_offload_checkpointing}
                    onChange={(e) => updateParam("async_cpu_offload_checkpointing", e.target.checked)}
                    className="w-4 h-4"
                  />
                  <label htmlFor="lens-async-cpu-offload-checkpointing" className="text-xs text-gray-300 cursor-pointer">
                    Async CPU-offload checkpointing (non-blocking, faster)
                  </label>
                </div>
                {trainingMethod === "lora" && (
                  <div>
                    <label htmlFor="lens-fp8-base-dtype" className="block text-xs text-gray-300 mb-1">
                      FP8 base weights (LoRA only)
                    </label>
                    <select
                      id="lens-fp8-base-dtype"
                      value={params.fp8_base_dtype ?? ""}
                      onChange={(e) =>
                        updateParam("fp8_base_dtype", e.target.value === "" ? null : e.target.value)
                      }
                      className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs"
                    >
                      <option value="">None (BF16 base)</option>
                      <option value="fp8_e4m3fn">FP8 E4M3</option>
                      <option value="fp8_e5m2">FP8 E5M2</option>
                    </select>
                    <p className="text-xs text-gray-500 mt-1">
                      Quantise the frozen Lens DiT base to FP8 before LoRA wrap.
                    </p>
                  </div>
                )}

                {/* LoRA scope — which Lens DiT module families get LoRA wraps. */}
                {trainingMethod === "lora" && (() => {
                  const scopeCsv: string = (params.lens_lora_scope ?? "img_attn,txt_attn,img_mlp,txt_mlp");
                  const scopeSet = new Set(scopeCsv.split(",").map((s: string) => s.trim()).filter(Boolean));
                  const toggle = (tok: string) => {
                    const next = new Set(scopeSet);
                    if (next.has(tok)) next.delete(tok); else next.add(tok);
                    const ordered = ["img_attn", "txt_attn", "img_mlp", "txt_mlp", "mod"].filter((t) => next.has(t));
                    updateParam("lens_lora_scope", ordered.join(","));
                  };
                  return (
                    <div>
                      <label className="block text-xs text-gray-300 mb-1">
                        LoRA Scope (Lens DiT module families)
                      </label>
                      <div className="grid grid-cols-2 gap-1.5">
                        {[
                          ["img_attn", "Image Attention (QKV/Out)"],
                          ["txt_attn", "Text Attention (QKV/Out)"],
                          ["img_mlp", "Image MLP (GateMLP)"],
                          ["txt_mlp", "Text MLP (GateMLP)"],
                          ["mod", "AdaLN modulation"],
                        ].map(([tok, label]) => (
                          <label key={tok} className="flex items-center gap-1.5 text-xs text-gray-300 cursor-pointer">
                            <input
                              type="checkbox"
                              checked={scopeSet.has(tok)}
                              onChange={() => toggle(tok)}
                              className="w-3.5 h-3.5"
                            />
                            <span>{label}</span>
                          </label>
                        ))}
                      </div>
                      <p className="text-xs text-gray-500 mt-1">
                        Default: img_attn + txt_attn + img_mlp + txt_mlp. AdaLN modulation is off by default.
                      </p>
                    </div>
                  );
                })()}

                {/* Per-stream LR multipliers — Full FT only. */}
                {trainingMethod !== "lora" && (
                  <div className="grid grid-cols-2 gap-2">
                    <div>
                      <label htmlFor="lens-img-lr-factor" className="block text-xs text-gray-300 mb-1">
                        Image stream LR ×
                      </label>
                      <input
                        type="number"
                        id="lens-img-lr-factor"
                        value={params.lens_img_lr_factor ?? 1.0}
                        onChange={(e) => updateParam("lens_img_lr_factor", e.target.value === '' ? (undefined as any) : parseFloat(e.target.value))}
                        onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) updateParam("lens_img_lr_factor", 1.0); }}
                        min={0}
                        step="any"
                        className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm"
                      />
                    </div>
                    <div>
                      <label htmlFor="lens-txt-lr-factor" className="block text-xs text-gray-300 mb-1">
                        Text stream LR ×
                      </label>
                      <input
                        type="number"
                        id="lens-txt-lr-factor"
                        value={params.lens_txt_lr_factor ?? 1.0}
                        onChange={(e) => updateParam("lens_txt_lr_factor", e.target.value === '' ? (undefined as any) : parseFloat(e.target.value))}
                        onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) updateParam("lens_txt_lr_factor", 1.0); }}
                        min={0}
                        step="any"
                        className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm"
                      />
                    </div>
                  </div>
                )}
              </>
            )}

            {/* YuE2 token-native score-planner training */}
            {baseModelArch === "yue2" && (trainingMethod === "lora" || trainingMethod === "full_finetune") && (
              <div className="space-y-3 rounded border border-cyan-900/60 bg-cyan-950/20 p-3">
                <div>
                  <div className="text-xs font-medium text-cyan-200">YuE2 ABC score planner</div>
                  <p className="mt-1 text-xs text-gray-400">
                    Trains the AR planner from style, structured lyrics, and a sibling .abc score.
                    {trainingMethod === "full_finetune" && " Full fine-tuning requires the complete dense-BF16 single file and updates all AR planner parameters; ConvRot INT8 is LoRA-only."}
                    Semantic-token and acoustic NAR training are not released.
                  </p>
                </div>
                <div>
                  <label htmlFor="yue2-abc-mode" className="block text-xs text-gray-300 mb-1">
                    Planning mode
                  </label>
                  <select
                    id="yue2-abc-mode"
                    value={params.yue2_abc_mode ?? "full"}
                    onChange={(e) => updateParam("yue2_abc_mode", e.target.value as "full" | "melody")}
                    className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs"
                  >
                    <option value="full">Full arrangement</option>
                    <option value="melody">Melody</option>
                  </select>
                </div>
                {trainingMethod === "lora" && (() => {
                  const scope = params.yue2_lora_scope ?? "attention";
                  const includeMlp = scope === "attention,mlp";
                  return (
                    <div>
                      <div className="text-xs text-gray-300 mb-1">LoRA targets</div>
                      <label className="flex items-center gap-1.5 text-xs text-gray-300">
                        <input type="checkbox" checked readOnly className="w-3.5 h-3.5" />
                        Attention Q/K/V/Out (all 28 AR layers)
                      </label>
                      <label className="mt-1 flex items-center gap-1.5 text-xs text-gray-300 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={includeMlp}
                          onChange={(e) => updateParam(
                            "yue2_lora_scope", e.target.checked ? "attention,mlp" : "attention"
                          )}
                          className="w-3.5 h-3.5"
                        />
                        Also train MLP gate/up/down projections
                      </label>
                    </div>
                  );
                })()}
                <label className="flex items-start gap-2 text-xs text-amber-200 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={!!params.yue2_allow_truncated_targets}
                    onChange={(e) => updateParam("yue2_allow_truncated_targets", e.target.checked)}
                    className="mt-0.5 w-3.5 h-3.5"
                  />
                  <span>
                    Allow reviewed ABC targets to be truncated at the model context limit.
                    Leave off to reject lossy targets and sidecars marked truncated.
                  </span>
                </label>
              </div>
            )}

            {isIris3BModel && trainingMethod === "lora" && (
              <div>
                <label htmlFor="iris-fp8-base-dtype" className="block text-xs text-gray-300 mb-1">
                  FP8 frozen base weights
                </label>
                <select id="iris-fp8-base-dtype" value={params.fp8_base_dtype ?? ""}
                  disabled={!schemaTrainingDefaults || loading}
                  onChange={(e) => updateParam("fp8_base_dtype", e.target.value || schemaTrainingDefaults?.fp8_base_dtype)}
                  className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs">
                  <option value="">None (floating base)</option>
                  <option value="fp8_e4m3fn">FP8 E4M3</option>
                  <option value="fp8_e5m2">FP8 E5M2</option>
                </select>
                <p className="text-xs text-gray-500 mt-1">
                  Converts aligned frozen Linear weights before installing adapters.
                  Newly converted bases are saved in the run folder; an already matching packed base is reused.
                  Select that matching base when generating with this adapter.
                  CUDA memory and speed gains remain unmeasured.
                </p>
              </div>
            )}
            {isIris3BModel && trainingMethod === "full_finetune" && !!params.fp8_base_dtype && (
              <p className="text-xs text-amber-400">
                Iris full-parameter training keeps a floating base and ignores this saved FP8 setting.
                <button type="button" className="underline ml-1" disabled={!schemaTrainingDefaults || loading}
                  onClick={() => {
                    if (schemaTrainingDefaults) updateParam("fp8_base_dtype", schemaTrainingDefaults.fp8_base_dtype);
                  }}>Reset to the schema default</button>.
              </p>
            )}

            {/* LTX-2.3-only options */}
            {isLtx2Model(baseModelPath) && trainingMethod === "lora" && (
              <div>
                <label htmlFor="ltx2-fp8-base-dtype" className="block text-xs text-gray-300 mb-1">
                  FP8 base weights (LoRA only)
                </label>
                <select
                  id="ltx2-fp8-base-dtype"
                  value={params.fp8_base_dtype ?? ""}
                  onChange={(e) =>
                    updateParam("fp8_base_dtype", e.target.value === "" ? null : e.target.value)
                  }
                  className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs"
                >
                  <option value="">None (BF16 base)</option>
                  <option value="fp8_e4m3fn">FP8 E4M3</option>
                  <option value="fp8_e5m2">FP8 E5M2</option>
                </select>
                <p className="text-xs text-gray-500 mt-1">
                  Quantise the frozen LTX-2.3 DiT base to FP8 before LoRA wrap.
                </p>
              </div>
            )}

            {/* Ideogram 4 dual-DiT options */}
            {isIdeogram4Model(baseModelPath) && (trainingMethod === "lora" || trainingMethod === "full_finetune") && (
              <>
                {trainingMethod === "lora" && (() => {
                  const scopeCsv: string = (params.ideogram4_lora_scope ?? "attn,mlp");
                  const scopeSet = new Set(scopeCsv.split(",").map((s: string) => s.trim()).filter(Boolean));
                  const toggle = (tok: string) => {
                    const next = new Set(scopeSet);
                    if (next.has(tok)) next.delete(tok); else next.add(tok);
                    const ordered = ["attn", "mlp", "mod"].filter((t) => next.has(t));
                    updateParam("ideogram4_lora_scope", ordered.join(","));
                  };
                  return (
                    <div>
                      <label className="block text-xs text-gray-300 mb-1">
                        LoRA Scope (Ideogram 4 DiT module families)
                      </label>
                      <div className="grid grid-cols-2 gap-1.5">
                        {[
                          ["attn", "Attention (Q/K/V/Out)"],
                          ["mlp", "MLP (SwiGLU)"],
                          ["mod", "AdaLN modulation"],
                        ].map(([tok, label]) => (
                          <label key={tok} className="flex items-center gap-1.5 text-xs text-gray-300 cursor-pointer">
                            <input
                              type="checkbox"
                              checked={scopeSet.has(tok)}
                              onChange={() => toggle(tok)}
                              className="w-3.5 h-3.5"
                            />
                            <span>{label}</span>
                          </label>
                        ))}
                      </div>
                      <p className="text-xs text-gray-500 mt-1">
                        Default: attn + mlp. AdaLN modulation is off by default.
                      </p>
                    </div>
                  );
                })()}

                <div className="flex items-center space-x-2">
                  <input
                    type="checkbox"
                    id="ideogram4-train-uncond"
                    checked={!!params.ideogram4_train_uncond}
                    onChange={(e) => updateParam("ideogram4_train_uncond", e.target.checked)}
                    className="w-4 h-4"
                  />
                  <label htmlFor="ideogram4-train-uncond" className="text-xs text-gray-300 cursor-pointer">
                    Also train unconditional transformer (asymmetric-CFG branch)
                  </label>
                </div>

                {trainingMethod === "full_finetune" && !!params.vae_swap_source && !params.ideogram4_train_uncond && (
                  <p className="text-xs text-amber-400">VAE swap requires both DiTs to train. Enable the unconditional transformer above.</p>
                )}

                {params.ideogram4_train_uncond && (
                  <div>
                    <label htmlFor="ideogram4-uncond-loss-weight" className="block text-xs text-gray-300 mb-1">
                      Unconditional loss weight
                    </label>
                    <input
                      type="number"
                      id="ideogram4-uncond-loss-weight"
                      value={params.ideogram4_uncond_loss_weight ?? 1.0}
                      onChange={(e) => updateParam("ideogram4_uncond_loss_weight", e.target.value === '' ? (undefined as any) : parseFloat(e.target.value))}
                      onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) updateParam("ideogram4_uncond_loss_weight", 1.0); }}
                      min={0}
                      step="any"
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm"
                    />
                  </div>
                )}

                <div>
                  <label htmlFor="ideogram4-lr-factor" className="block text-xs text-gray-300 mb-1">
                    LoRA LR ×
                  </label>
                  <input
                    type="number"
                    id="ideogram4-lr-factor"
                    value={params.ideogram4_lr_factor ?? 1.0}
                    onChange={(e) => updateParam("ideogram4_lr_factor", e.target.value === '' ? (undefined as any) : parseFloat(e.target.value))}
                    onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) updateParam("ideogram4_lr_factor", 1.0); }}
                    min={0}
                    step="any"
                    className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm"
                  />
                </div>
              </>
            )}

            {/* Krea 2 (single-stream flow-matching MMDiT) LoRA options */}
            {isKrea2Model(baseModelPath) && trainingMethod === "lora" && (
              <>
                {(() => {
                  const scopeCsv: string = (params.krea2_lora_scope ?? "attn,mlp");
                  const scopeSet = new Set(scopeCsv.split(",").map((s: string) => s.trim()).filter(Boolean));
                  const toggle = (tok: string) => {
                    const next = new Set(scopeSet);
                    if (next.has(tok)) next.delete(tok); else next.add(tok);
                    const ordered = ["attn", "mlp", "text_fusion", "proj"].filter((t) => next.has(t));
                    updateParam("krea2_lora_scope", ordered.join(","));
                  };
                  return (
                    <div>
                      <label className="block text-xs text-gray-300 mb-1">
                        LoRA Scope (Krea 2 DiT module families)
                      </label>
                      <div className="grid grid-cols-2 gap-1.5">
                        {[
                          ["attn", "Attention (Q/K/V/Gate/Out)"],
                          ["mlp", "MLP (SwiGLU)"],
                          ["text_fusion", "Text fusion + projector"],
                          ["proj", "Input/output projections"],
                        ].map(([tok, label]) => (
                          <label key={tok} className="flex items-center gap-1.5 text-xs text-gray-300 cursor-pointer">
                            <input
                              type="checkbox"
                              checked={scopeSet.has(tok)}
                              onChange={() => toggle(tok)}
                              className="w-3.5 h-3.5"
                            />
                            <span>{label}</span>
                          </label>
                        ))}
                      </div>
                      <p className="text-xs text-gray-500 mt-1">
                        Default: attn + mlp (28 main blocks). Qwen3-VL text encoder is frozen.
                      </p>
                    </div>
                  );
                })()}

                <div>
                  <label htmlFor="krea2-lr-factor" className="block text-xs text-gray-300 mb-1">
                    LoRA LR ×
                  </label>
                  <input
                    type="number"
                    id="krea2-lr-factor"
                    value={params.krea2_lr_factor ?? 1.0}
                    onChange={(e) => updateParam("krea2_lr_factor", e.target.value === '' ? (undefined as any) : parseFloat(e.target.value))}
                    onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) updateParam("krea2_lr_factor", 1.0); }}
                    min={0}
                    step="any"
                    className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm"
                  />
                </div>

                <div>
                  <label htmlFor="krea2-flow-shift" className="block text-xs text-gray-300 mb-1">
                    Discrete flow shift
                  </label>
                  <input
                    type="number"
                    id="krea2-flow-shift"
                    value={params.krea2_discrete_flow_shift ?? 2.5}
                    onChange={(e) => updateParam("krea2_discrete_flow_shift", e.target.value === '' ? (undefined as any) : parseFloat(e.target.value))}
                    onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) updateParam("krea2_discrete_flow_shift", 2.5); }}
                    min={1}
                    step="any"
                    className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm"
                  />
                  <p className="text-xs text-gray-500 mt-1">
                    Timestep shift applied to sampled sigma. Set to 1 to disable.
                  </p>
                </div>
              </>
            )}

            {/* MiniT2I (pixel-space MM-JiT) LoRA options */}
            {isMiniT2IModel(baseModelPath) && trainingMethod === "lora" && (
              <>
                {(() => {
                  const scopeCsv: string = (params.minit2i_lora_scope ?? "attn,mlp,txt_embed");
                  const scopeSet = new Set(scopeCsv.split(",").map((s: string) => s.trim()).filter(Boolean));
                  const toggle = (tok: string) => {
                    const next = new Set(scopeSet);
                    if (next.has(tok)) next.delete(tok); else next.add(tok);
                    const ordered = ["attn", "mlp", "txt_embed"].filter((t) => next.has(t));
                    updateParam("minit2i_lora_scope", ordered.join(","));
                  };
                  return (
                    <div>
                      <label className="block text-xs text-gray-300 mb-1">
                        LoRA Scope (MiniT2I MM-JiT module families)
                      </label>
                      <div className="grid grid-cols-2 gap-1.5">
                        {[
                          ["attn", "Attention (QKV/Proj)"],
                          ["mlp", "MLP (SwiGLU w1/w2/w3)"],
                          ["txt_embed", "Text embedders"],
                        ].map(([tok, label]) => (
                          <label key={tok} className="flex items-center gap-1.5 text-xs text-gray-300 cursor-pointer">
                            <input
                              type="checkbox"
                              checked={scopeSet.has(tok)}
                              onChange={() => toggle(tok)}
                              className="w-3.5 h-3.5"
                            />
                            <span>{label}</span>
                          </label>
                        ))}
                      </div>
                      <p className="text-xs text-gray-500 mt-1">
                        Default: attn + mlp + txt_embed.
                      </p>
                    </div>
                  );
                })()}

                <div>
                  <label htmlFor="minit2i-label-drop-rate" className="block text-xs text-gray-300 mb-1">
                    CFG label-drop rate
                  </label>
                  <input
                    type="number"
                    id="minit2i-label-drop-rate"
                    value={params.minit2i_label_drop_rate ?? ""}
                    onChange={(e) => updateParam("minit2i_label_drop_rate", e.target.value === '' ? (undefined as any) : parseFloat(e.target.value))}
                    onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) updateParam("minit2i_label_drop_rate", undefined as any); }}
                    min={0}
                    max={1}
                    step="any"
                    placeholder={minit2iLabelDropDefault !== undefined ? String(minit2iLabelDropDefault) : ""}
                    className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm"
                  />
                  <p className="text-xs text-gray-500 mt-1">
                    Deprecated spelling of cfg_uncond_drop_rate. When both carry
                    a value only cfg_uncond_drop_rate is sent; sending both is
                    answered 400. Cleared = not supplied, which resolves to
                    {" "}{minit2iLabelDropDefault ?? "the backend default"}.
                  </p>
                </div>

                <div>
                  <label htmlFor="minit2i-lr-factor" className="block text-xs text-gray-300 mb-1">
                    LoRA LR ×
                  </label>
                  <input
                    type="number"
                    id="minit2i-lr-factor"
                    value={params.minit2i_lr_factor ?? 1.0}
                    onChange={(e) => updateParam("minit2i_lr_factor", e.target.value === '' ? (undefined as any) : parseFloat(e.target.value))}
                    onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) updateParam("minit2i_lr_factor", 1.0); }}
                    min={0}
                    step="any"
                    className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm"
                  />
                </div>

                {/* TE (FLAN-T5) LoRA scope — shown when Train Text Encoder is on */}
                {trainTextEncoder && (() => {
                  const teScopeCsv: string = (params.minit2i_te_lora_scope ?? "attn,ff");
                  const teScopeSet = new Set(teScopeCsv.split(",").map((s: string) => s.trim()).filter(Boolean));
                  const toggleTe = (tok: string) => {
                    const next = new Set(teScopeSet);
                    if (next.has(tok)) next.delete(tok); else next.add(tok);
                    const ordered = ["attn", "ff"].filter((t) => next.has(t));
                    updateParam("minit2i_te_lora_scope", ordered.join(","));
                  };
                  return (
                    <div>
                      <label className="block text-xs text-gray-300 mb-1">
                        TE LoRA Scope (FLAN-T5)
                      </label>
                      <div className="grid grid-cols-2 gap-1.5">
                        {[
                          ["attn", "Attention (q/k/v/o)"],
                          ["ff", "FeedForward (wi/wo)"],
                        ].map(([tok, label]) => (
                          <label key={tok} className="flex items-center gap-1.5 text-xs text-gray-300 cursor-pointer">
                            <input
                              type="checkbox"
                              checked={teScopeSet.has(tok)}
                              onChange={() => toggleTe(tok)}
                              className="w-3.5 h-3.5"
                            />
                            <span>{label}</span>
                          </label>
                        ))}
                      </div>
                      <p className="text-xs text-gray-500 mt-1">
                        Applied to FLAN-T5 when Train Text Encoder is enabled. Default: attn + ff.
                      </p>
                    </div>
                  );
                })()}
              </>
            )}

            {/* Fused Optimizer Groups */}
            {!fusedGroupsUnsupported && (blocksToSwap > 0 || ((baseModelArch === "iris_3b" || isMossImageModel) && numOptimizerGroups !== undefined && numOptimizerGroups > 0)) && (
              <div>
                <label htmlFor="num-optimizer-groups" className="block text-xs text-gray-300 mb-1">
                  {baseModelArch === "iris_3b" ? "Fused Optimizer Groups (0 to disable)" : "Fused Optimizer Groups (0 to disable, recommended 4-10)"}
                </label>
                <input
                  type="number"
                  id="num-optimizer-groups"
                  value={numOptimizerGroups ?? ""}
                  onChange={(e) => updateParam("num_optimizer_groups", e.target.value === '' ? (undefined as any) : parseInt(e.target.value))} onBlur={(e) => { if ((e.target.value === '' || isNaN(parseInt(e.target.value))) && schemaTrainingDefaults?.num_optimizer_groups !== undefined) updateParam("num_optimizer_groups", schemaTrainingDefaults.num_optimizer_groups); }}
                  min={0}
                  max={baseModelArch === "iris_3b" ? undefined : 20}
                  step={1}
                  className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs"
                />
                <p className="text-xs text-gray-500 mt-1">
                  {baseModelArch === "iris_3b" ? <>
                    Keeps each streamed block in a separate ownership group. Choose 0 or at least {blocksToSwap + 1} groups;
                    resident weights have their own group. Positive counts require Block Swap. Compatible non-8-bit optimizers can use this path. Iris region training requires zero groups and conventional accumulated updates; region Block Swap also requires a CPU-capable optimizer.
                  </> : <>Divides parameters into N groups with separate optimizers. Updates each group immediately after gradients are computed. Works with ANY optimizer (AdamW, AdamW8bit, Lion8bit, etc.). Set to 0 to use Fused Backward Pass (Adafactor only).</>}
                  {isMossImageModel
                    ? "MOSS groups follow mutable joint-block boundaries, preserving caption/Qwen rates and schedules. Use AdamW/Adafactor, GAS1 and no EMA. Frozen swap, partitions, depth and compile are incompatible. Every MNT backward updates weights; global norm clipping is unavailable. The server checks required ring capacity; effective group count may be smaller."
                    : "Divides parameters into N groups with separate optimizers. Updates each group immediately after gradients are computed. Works with ANY optimizer (AdamW, AdamW8bit, Lion8bit, etc.). Set to 0 to use Fused Backward Pass (Adafactor only)."}
                </p>
                {isMossImageModel && numOptimizerGroups !== undefined && numOptimizerGroups > 0 && <button type="button" onClick={() => updateParam("num_optimizer_groups", 0)} className="text-xs underline">Disable optimizer groups</button>}
              </div>
            )}
          </div>

          <div className="text-xs text-gray-500 space-y-1">
            <p><strong>Block Swap:</strong> Offloads transformer blocks to CPU during training, reducing VRAM usage. Only active during forward and backward passes.</p>
            <p><strong>Pinned Memory:</strong> Uses CUDA pinned memory for faster transfer between CPU and GPU. Recommended if you have sufficient system RAM.</p>
            <p><strong>Fused Optimizer Groups:</strong> Divides parameters into ownership groups for supported optimizers. Required group counts depend on the architecture and streamed blocks.</p>
            <p id="iris-block-swap-optimizer-help" className="text-blue-500"><strong>Optimizer Compatibility:</strong>{" "}
              {irisConventionalBackward
                ? blocksToSwap > 0
                  ? "Iris region training and full-frame hybrid Block Swap use conventional backward with zero optimizer groups; active Block Swap requires a CPU-capable optimizer. AdamW and non-fused Adafactor have bounded CPU acceptance with native/residual/hybrid region and full-frame hybrid Block Swap; physical CUDA memory and speed remain unverified. Fused updates, hybrid encoder replay and hybrid ReLoRA Block Swap are refused."
                  : "Iris region training uses conventional accumulated updates with zero optimizer groups. With Block Swap disabled, optimizer device compatibility follows the selected optimizer. Fused backward remains refused."
                : "Streamed trainable weights require supported fused-backward updates or fused optimizer groups. Fused groups reject 8-bit optimizers. Resident-only Iris LLLite parameters can use a regular optimizer with zero groups."}
            </p>
            <p className="text-yellow-500"><strong>Note:</strong> Supported training methods depend on the architecture. Training speed may decrease with higher block swap counts. Requires PyTorch 2.1+ for fused backward/optimizer.</p>
          </div>
        </div>

        {/* Encoding: text and latent side by side. Both are residency choices
            with the same three modes; text adds a CPU-prefetch worker. */}
        <div className="border border-gray-700 rounded p-4 space-y-3">
          <h3 className="text-sm font-medium text-gray-300 mb-3">Encoding</h3>

          <div className={`grid grid-cols-1 gap-4 ${latentEncodingAvailable ? "lg:grid-cols-2" : ""}`}>
            {/* Text */}
            <div className="space-y-3">
              <h4 className="text-xs font-medium text-gray-300 uppercase tracking-wide">Text (Text Encoder)</h4>

              <div>
                <label className="block text-xs text-gray-400 mb-1">Encoding Mode</label>
                <select
                  value={textEncodingMode}
                  onChange={(e) => updateParam("text_encoding_mode", e.target.value)}
                  disabled={!!requiredValue("text_encoding_mode")}
                  title={isMossImageModel && useReferenceImages ? "MOSS references support live encoding; frozen Qwen also supports swap, disk cache and CPU prefetch." : requiredValue("text_encoding_mode")?.reason}
                  className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500 disabled:opacity-60"
                >
                  <option value="swap_onthefly" disabled={isMossImageModel && useReferenceImages && (effectiveTrainTextEncoder || trainImageEncoder || trainVisionEncoder)}>Swap On-the-Fly (default)</option>
                  <option value="pre_encoded_cache" disabled={isMossImageModel && useReferenceImages && (effectiveTrainTextEncoder || trainImageEncoder || trainVisionEncoder)}>Pre-Encoded Cache (Disk)</option>
                  <option value="onthefly_gpu">On-the-Fly GPU Encoding</option>
                  <option value="cpu_prefetch" disabled={(isMingImageModel && effectiveTrainTextEncoder) || (isMossImageModel && useReferenceImages && (effectiveTrainTextEncoder || trainImageEncoder || trainVisionEncoder))}>{isMingImageModel ? "CPU Prefetch (background thread; frozen conditioner only)" : "CPU Prefetch (background thread; TE pinned to CPU)"}</option>
                </select>
                <RequiredValueNote entry={requiredValue("text_encoding_mode")} />
              </div>

              {textEncodingMode === "cpu_prefetch" && (
                <div>
                  <label htmlFor="text-encoding-prefetch-depth" className="block text-xs text-gray-400 mb-1">
                    Prefetch Depth (batches ahead)
                  </label>
                  <input
                    type="number"
                    id="text-encoding-prefetch-depth"
                    value={params.text_encoding_prefetch_depth ?? 4}
                    onChange={(e) => updateParam("text_encoding_prefetch_depth", e.target.value === '' ? (undefined as any) : parseInt(e.target.value))}
                    onBlur={(e) => { if (e.target.value === '' || isNaN(parseInt(e.target.value))) updateParam("text_encoding_prefetch_depth", 4); }}
                    min={1}
                    max={32}
                    step={1}
                    className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                  />
                  <p className="text-xs text-gray-500 mt-1">
                    How many batches ahead the worker encodes. Stall ratio is logged at epoch end.
                  </p>
                </div>
              )}

              {textEncodingMode === "swap_onthefly" && (
                <div>
                  <label htmlFor="text-encoding-swap-interval" className="block text-xs text-gray-400 mb-1">
                    Swap Interval (steps)
                  </label>
                  <input
                    type="number"
                    id="text-encoding-swap-interval"
                    value={textEncodingSwapInterval}
                    onChange={(e) => updateParam("text_encoding_swap_interval", e.target.value === '' ? (undefined as any) : parseInt(e.target.value))} onBlur={(e) => { if (e.target.value === '' || isNaN(parseInt(e.target.value))) updateParam("text_encoding_swap_interval", 256); }}
                    min={1}
                    max={1024}
                    step={1}
                    className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs"
                  />
                  <p className="text-xs text-gray-500 mt-1">
                    Memory usage: ~{Math.ceil(textEncodingSwapInterval * 2 / 1024)}MB DRAM (swap_interval × 2MB)
                  </p>
                </div>
              )}

              <div className="text-xs text-gray-500 space-y-1">
                <p><strong>Swap On-the-Fly:</strong> text encoder and main model take turns on the GPU every N steps; the embeddings for the interval are held in DRAM.</p>
                <p><strong>Pre-Encoded Cache:</strong> captions are encoded to a disk cache before step 1, so the text encoder is not loaded during training.</p>
                <p><strong>On-the-Fly GPU:</strong> text encoder stays on the GPU and encodes each batch.</p>
                <p><strong>CPU Prefetch:</strong> text encoder is pinned to the CPU and a worker thread encodes ahead of the training loop.</p>
              </div>
            </div>

            {/* Latent */}
            {latentEncodingAvailable && (
            <div className="space-y-3 lg:border-l lg:border-gray-800 lg:pl-4">
              <h4 className="text-xs font-medium text-gray-300 uppercase tracking-wide">Latent (VAE)</h4>

              <div>
                <label className="block text-xs text-gray-400 mb-1">Encoding Mode</label>
                <select
                  value={latentEncodingMode}
                  onChange={(e) => updateParam("latent_encoding_mode", e.target.value)}
                  disabled={!!requiredValue("latent_encoding_mode")}
                  title={requiredValue("latent_encoding_mode")?.reason}
                  className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500 disabled:opacity-60"
                >
                  <option value="swap_onthefly" disabled={isMossImageModel && useReferenceImages && (effectiveTrainTextEncoder || trainImageEncoder || trainVisionEncoder)}>Swap On-the-Fly (default)</option>
                  <option value="pre_encoded_cache" disabled={isMossImageModel && useReferenceImages && (effectiveTrainTextEncoder || trainImageEncoder || trainVisionEncoder)}>Pre-Encoded Cache (Disk)</option>
                  <option value="onthefly_gpu">On-the-Fly GPU Encoding</option>
                </select>
                <RequiredValueNote entry={requiredValue("latent_encoding_mode")} />
                {isMossImageModel && trainingMethod === "controlnet" && <p className="mt-1 text-xs text-gray-400">Disk latents support offline Resize or Center crop with separate caches and reproducible regeneration. Random crop, epoch crops and online collection need on-the-fly latents.</p>}
              </div>

              {latentEncodingMode === "swap_onthefly" && (
                <div>
                  <label htmlFor="latent-encoding-swap-interval" className="block text-xs text-gray-400 mb-1">
                    Swap Interval (steps)
                  </label>
                  <input
                    type="number"
                    id="latent-encoding-swap-interval"
                    value={latentEncodingSwapInterval}
                    onChange={(e) => updateParam("latent_encoding_swap_interval", e.target.value === '' ? (undefined as any) : parseInt(e.target.value))} onBlur={(e) => { if (e.target.value === '' || isNaN(parseInt(e.target.value))) updateParam("latent_encoding_swap_interval", 256); }}
                    min={1}
                    max={1024}
                    step={1}
                    className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs"
                  />
                  <p className="text-xs text-gray-500 mt-1">
                    Memory usage: ~{Math.ceil(latentEncodingSwapInterval * 0.25)}MB DRAM (swap_interval × 256KB)
                  </p>
                </div>
              )}

              {usesLatentDiskCache && (
                <div className="bg-gray-900 border border-gray-700 rounded p-2 space-y-1 text-xs">
                  <div className="text-gray-300">Latent cache on disk</div>
                  {selectedDatasetIdsKey === "" && (
                    <p className="text-gray-500">Select a dataset to see its cache.</p>
                  )}
                  {selectedDatasetIdsKey.split(",").filter(Boolean).map(Number).map((id) => {
                    const st = latentCacheStatuses[id];
                    const name = datasets.find(d => d.id === id)?.name ?? `Dataset ${id}`;
                    return (
                      <div key={id} className="text-gray-500">
                        <span className="text-gray-400">{name}:</span>{" "}
                        {st === undefined
                          ? "checking..."
                          : st === null
                          ? "cache state unavailable"
                          : st.namespaces.length === 0
                          ? `no cache yet - generated when training starts (${st.item_count} items)`
                          : `${st.total_entries} entries across ${st.namespaces.length} VAE namespace(s), ` +
                            `${formatCacheBytes(st.total_bytes)} (${st.item_count} items)`}
                      </div>
                    );
                  })}
                  <p className="text-gray-500">
                    A cache belongs to a (dataset, VAE) pair, not to this run: whatever is
                    missing is encoded at start. Inspect, rebuild or delete it on the dataset
                    screen — rebuilding is deleting, and the next run re-encodes.
                  </p>
                </div>
              )}

              <div className="text-xs text-gray-500 space-y-1">
                <p><strong>Swap On-the-Fly:</strong> VAE and main model take turns on the GPU every N steps; the latents for the interval are held in DRAM.</p>
                <p><strong>Pre-Encoded Cache:</strong> the whole dataset is encoded to disk before step 1 and the VAE then leaves the GPU. The encode is paid up front and the latents occupy disk, which fits dataset sizes of the LoRA kind.</p>
                <p className="text-gray-400"><strong>Video datasets:</strong> a cached clip is addressed by its WINDOW, so this mode encodes and reuses ONE fixed (centred) window per video for the whole run — no temporal augmentation. The other two modes sample a fresh random window every time the clip is encoded.</p>
                <p><strong>On-the-Fly GPU:</strong> VAE stays on the GPU and encodes each batch.</p>
              </div>
            </div>
            )}
          </div>
        </div>

        {/* Reference Image Conditioning (hidden where the trainer has no such path) */}
        {!referenceImagesUnsupported &&
          (isFlux2Model(baseModelPath) || isSenseNovaModel(baseModelPath) || isMossImageModel || isIris3BModel) && (
        <div className="border border-gray-700 rounded p-4 space-y-3">
          <h3 className="text-sm font-medium text-gray-300 mb-3">Reference Image Conditioning</h3>
          <div className="flex items-center space-x-3">
            <input
              type="checkbox"
              id="use-reference-images"
              checked={useReferenceImages}
              onChange={(e) => {
                const enabled = e.target.checked;
                setParams(prev => ({ ...prev, use_reference_images: enabled,
                  ...(isMossImageModel && !enabled ? { train_image_encoder: false, train_vision_encoder: false, gradient_routing_ve: false, vision_encoder_path: "" } : {}),
                  ...(isMossImageModel && enabled ? { text_encoding_mode: (prev.train_text_encoder || prev.train_image_encoder || prev.train_vision_encoder) ? "onthefly_gpu" : prev.text_encoding_mode } : {}) }));
              }}
              className="w-4 h-4 text-blue-600 bg-gray-700 border-gray-600 rounded focus:ring-blue-500"
            />
            <label htmlFor="use-reference-images" className="text-sm text-gray-400">
              Enable reference image conditioning ({isIris3BModel ? "Iris-3B" : isMossImageModel ? "MOSS-Image" : isSenseNovaModel(baseModelPath) ? "SenseNova" : "FLUX.2"})
            </label>
          </div>
          {isIris3BModel && (
            <div>
              <label className="flex items-center gap-2 text-xs text-gray-400">
                <input type="checkbox" checked={!!params.train_vision_encoder}
                  disabled={loading || !useReferenceImages || trainingMethod !== "full_finetune"}
                  onChange={event => updateParam("train_vision_encoder", event.target.checked)} />
                Train Qwen Vision
              </label>
              <label className="block text-xs text-gray-400 mt-2 mb-1">Vision learning rate (Auto uses text/global rate)</label>
              <input type="number" min={0} step="any" value={localVisionEncoderLrText}
                disabled={loading || !params.train_vision_encoder || !useReferenceImages || trainingMethod !== "full_finetune"}
                onChange={event => setLocalVisionEncoderLrText(event.target.value)}
                onBlur={event => { const value = Number.parseFloat(event.target.value);
                  updateParam("vision_encoder_lr", Number.isFinite(value) && value >= 0 ? value : null); }}
                className="w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200" />
              <label className="block text-xs text-gray-400 mt-2 mb-1">Qwen Vision source directory (optional)</label>
              <input type="text" value={visionEncoderPath} disabled={loading || !useReferenceImages}
                placeholder="Use the model's Qwen Vision source"
                onChange={event => updateParam("vision_encoder_path", event.target.value)}
                className="w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200" />
              <p className="text-xs text-gray-500 mt-1">Selects Vision weights from a compatible local Qwen3-VL directory. Keeps the text decoder and tokenizer. Image processor and Vision configuration must preserve the model&apos;s conditioning recipe. Full resume keeps the checkpoint Vision weights; the directory is checked for compatibility. Keep the same source weights when resuming adapter/Control training. For adapter generation, select the same Vision directory or use a base bundle containing it.</p>
              <p className="text-xs text-gray-500 mt-1">Dense Vision updates require Full training. For Vision-only Full, every update needs reference images and CFG unconditional drop must be zero. Mixed Full can also train on text-only items without updating Vision. LoRA/ReLoRA/Control keep Vision frozen.</p>
              <label className="flex items-center gap-2 text-xs text-gray-400 mt-2">
                <input type="checkbox" checked={!!gradientRoutingVE}
                  disabled={loading || !useReferenceImages}
                  onChange={event => updateParam("gradient_routing_ve", event.target.checked)} />
                Freeze text decoder gradients in reference batches
              </label>
              <p className="text-xs text-gray-500 mt-1">Keeps Vision and RGB/Control gradients. The whole batch uses this policy when any active reference remains after CFG dropout. Decoder-only reference updates have no gradient path. Decoder checkpoint recomputation is bypassed in these forwards, which can increase memory use. Keep this setting unchanged when resuming.</p>
              {trainingMethod === "controlnet" && useReferenceImages && (
                <p className="text-xs text-gray-500 mt-1">Reference Control checkpoints require the matching Qwen Vision source or learned reference model. Keep that source and the complete checkpoint set for generation and resume.</p>
              )}
              {trainingMethod === "relora" && useReferenceImages && (
                <p className="text-xs text-gray-500 mt-1">Reference ReLoRA saves the full decoder and frozen Vision in each base, including EMA bases. Keep the complete checkpoint set; these saves use more disk space.</p>
              )}
              <label className="block text-xs text-gray-400 mt-2 mb-1">Reference Image Token Budget</label>
              <input type="number" min={1} step={1}
                value={params.iris_reference_max_tokens ?? schemaTrainingDefaults?.iris_reference_max_tokens ?? ""}
                placeholder="Auto"
                disabled={loading || !schemaTrainingDefaults}
                onChange={(event) => {
                  const value = Number.parseInt(event.target.value);
                  updateParam("iris_reference_max_tokens", Number.isFinite(value)
                    ? Math.max(1, value) : null);
                }}
                className="w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-xs text-gray-200" />
              <p className="text-xs text-gray-500 mt-1">
                Auto inherits the saved reference recipe or uses the native limit within Qwen&apos;s context.
                An explicit budget must match an existing reference bundle.
              </p>
            </div>
          )}
          <div className="text-xs text-gray-500 space-y-1">
            <p>
              {isIris3BModel
                ? "Ordered reference images enter the Qwen Vision prompt prefix; caption and suffix output length stays fixed."
                : isMossImageModel
                ? "Native Qwen image tokens or an inherited frozen SigLIP2 asset condition the positive branch. Static items keep explicit references; journaled online targets remain unpaired. Use live encoding for Qwen language updates, or swap/disk cache/CPU prefetch with frozen Qwen. Native Qwen vision updates require native references. External SigLIP2 trains its backbone and header independently with live encoding; VE gradient routing blocks language updates only on referenced items. Frozen external VE supports the same cache and prefetch modes. CFG dropout removes both caption and references."
                : isSenseNovaModel(baseModelPath)
                ? "Reference images are encoded by the understanding vision tower and inserted as a prompt prefix."
                : "Reference images are encoded to latents and concatenated to the FLUX.2 image sequence."}
            </p>
            <p>Items without a reference image remain normally conditioned.</p>
            <p>Dataset items must have reference images configured (e.g., <code className="bg-gray-800 px-1 rounded">image_ref.png</code> suffix).</p>
          </div>
        </div>
        )}

        {/* SigLIP2 Vision Encoder — info only; selector is near Base Model, train/LR are in Component-Specific LR */}
        {isSDOrSDXLModel(baseModelPath) && (
        <div className="border border-gray-700 rounded p-4 space-y-2">
          <h3 className="text-sm font-medium text-gray-300 mb-2">SigLIP2 Vision Encoder</h3>
          <div className="text-xs text-gray-500 space-y-1">
            <p>参照画像を持つデータセットアイテムにのみ VE 条件付けが適用されます。参照画像なしのアイテムは通常のトレーニングが行われます。</p>
            <p>VE チェックポイントは <code className="bg-gray-800 px-1 rounded">*_vision_encoder_step_*.safetensors</code> として保存されます。</p>
            <p className="text-yellow-500/80">⚠️ SD 1.5 / SDXL モデルのみ対応。VE 選択はモデル選択欄の下にあります。</p>
          </div>
        </div>
        )}

        {/* Priority Training */}
        <div className="border border-gray-700 rounded p-4 space-y-3">
          <h3 className="text-sm font-medium text-gray-300">Concept Batch Order</h3>
          <label className="flex items-center gap-2 text-sm text-gray-300">
            <input type="checkbox" checked={conceptOrder?.enabled ?? false}
              disabled={!conceptOrder || (!!conceptOrderUnsupported && !conceptOrder.enabled)}
              onChange={e => updateConceptOrder({ enabled: e.target.checked })} />
            Group Character or Artist batches during training
          </label>
          {conceptOrderUnsupported && <p className="text-xs text-yellow-400">{conceptOrderUnsupported}</p>}
          {conceptOrderAdvisory && <p className="text-xs text-yellow-400">{conceptOrderAdvisory.reason}</p>}
          {conceptOrder?.enabled && (
            <div className="space-y-3 text-xs text-gray-400">
              <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
                <label>Category
                  <select className="block w-full bg-gray-800 border border-gray-600 rounded p-1 text-white"
                    value={conceptOrder.category}
                    onChange={e => updateConceptOrder({ category: e.target.value as ConceptCategory })}>
                    {CONCEPT_CATEGORY_OPTIONS.map(([value, label]) => <option key={value} value={value}>{label}</option>)}
                  </select>
                </label>
                <label>Minimum images per concept
                  <input type="number" min={1} className="block w-full bg-gray-800 border border-gray-600 rounded p-1 text-white"
                    value={conceptOrder.min_items_per_concept}
                    onChange={e => updateConceptOrder({ min_items_per_concept: Number(e.target.value) })} />
                </label>
                <label>Focus batches (0 = finish concept)
                  <input type="number" min={0} className="block w-full bg-gray-800 border border-gray-600 rounded p-1 text-white"
                    value={conceptOrder.focus_batches}
                    onChange={e => updateConceptOrder({ focus_batches: Number(e.target.value) })} />
                </label>
                <label>Boundary swap width
                  <input type="number" min={0} max={32} className="block w-full bg-gray-800 border border-gray-600 rounded p-1 text-white"
                    value={conceptOrder.local_swap_window}
                    onChange={e => updateConceptOrder({ local_swap_window: Number(e.target.value) })} />
                </label>
                <ConceptHistoryOptions config={conceptOrder} onChange={updateConceptOrder} />
                <label>Sample exposure mode
                  <select className="block w-full bg-gray-800 border border-gray-600 rounded p-1 text-white"
                    value={conceptOrder.batch_multiplier_mode}
                    onChange={e => updateConceptOrder({ batch_multiplier_mode: e.target.value as "fixed" | "uniform_int" })}>
                    <option value="fixed">Fixed exposures per sample</option>
                    <option value="uniform_int">Random exposures per sample / epoch</option>
                  </select>
                </label>
                {conceptOrder.batch_multiplier_mode === "uniform_int" ? (
                  <div className="grid grid-cols-2 gap-2">
                    <label>Minimum exposures
                      <input type="number" min={1} max={64} step={1}
                        className="block w-full bg-gray-800 border border-gray-600 rounded p-1 text-white"
                        value={conceptOrder.batch_multiplier_min}
                        onChange={e => updateConceptOrder({ batch_multiplier_min: Number(e.target.value) })} />
                    </label>
                    <label>Maximum exposures
                      <input type="number" min={1} max={64} step={1}
                        className="block w-full bg-gray-800 border border-gray-600 rounded p-1 text-white"
                        value={conceptOrder.batch_multiplier_max}
                        onChange={e => updateConceptOrder({ batch_multiplier_max: Number(e.target.value) })} />
                    </label>
                  </div>
                ) : (
                  <label>Total exposures per sample
                    <input type="number" min={1} max={64} step={1}
                      className="block w-full bg-gray-800 border border-gray-600 rounded p-1 text-white"
                      value={conceptOrder.batch_multiplier}
                      onChange={e => updateConceptOrder({ batch_multiplier: Number(e.target.value) })} />
                  </label>
                )}
                <label>Background placement
                  <select className="block w-full bg-gray-800 border border-gray-600 rounded p-1 text-white"
                    value={conceptOrder.background_placement}
                    onChange={e => updateConceptOrder({ background_placement: e.target.value as "front" | "spread" })}>
                    <option value="front">Front (finish concepts early)</option>
                    <option value="spread">Spread across epoch</option>
                  </select>
                </label>
                <label>Background interval
                  <input type="number" min={0} disabled={conceptOrder.background_placement === "spread"}
                    className="block w-full bg-gray-800 border border-gray-600 rounded p-1 text-white disabled:opacity-40"
                    value={conceptOrder.background_interval}
                    onChange={e => updateConceptOrder({ background_interval: Number(e.target.value) })} />
                </label>
                <label>Replay interval (0 = off)
                  <input type="number" min={0} className="block w-full bg-gray-800 border border-gray-600 rounded p-1 text-white"
                    value={conceptOrder.replay_interval}
                    onChange={e => updateConceptOrder({ replay_interval: Number(e.target.value) })} />
                </label>
              </div>
              <p className="text-gray-400">Exposures stay inside each focus segment and are rebatched by bucket. Background stays at one exposure.
                Caption randomization and null conditioning are drawn per exposure; focus length counts base batches before multiplication.</p>
              {(conceptOrder.batch_multiplier_mode === "uniform_int"
                ? conceptOrder.batch_multiplier_max > 1 : conceptOrder.batch_multiplier > 1) && (
                <div className="rounded border border-gray-600 p-2 space-y-2">
                  <p>Exposure captions are fixed by occurrence ID, including epoch shuffle/dropout settings. Use swap_onthefly, cpu_prefetch or onthefly_gpu text encoding.</p>
                  <p className="text-xs text-gray-400">Illustration with four compatible samples and batch size 2; actual batches depend on the dataset and buckets.</p>
                  <div className="flex flex-wrap items-center gap-2 font-mono" aria-label="Sample rebatching example">
                    <span className="rounded bg-blue-900 px-2 py-1">A₀ B₀</span>
                    <span className="rounded bg-blue-900 px-2 py-1">C₀ D₀</span>
                    <span aria-hidden="true">→</span>
                    <span className="rounded bg-purple-900 px-2 py-1">B₁ D₁</span>
                    <span className="rounded bg-purple-900 px-2 py-1">A₁ C₁</span>
                  </div>
                  {conceptOrder.batch_multiplier_mode === "uniform_int" && (
                    <p>Each sample draws {conceptOrder.batch_multiplier_min}–{conceptOrder.batch_multiplier_max} total exposures;
                      expected mean {(conceptOrder.batch_multiplier_min + conceptOrder.batch_multiplier_max) / 2}.</p>
                  )}
                  <ExposureResolutionControls settings={conceptOrder} defaults={conceptDefaults ?? undefined}
                    baseResolutions={baseResolutions} bucketingEnabled={!!(params.enable_bucketing ?? schemaTrainingDefaults?.enable_bucketing)}
                    onChange={updateConceptOrder} />
                </div>
              )}
              <div className="rounded border border-gray-700 p-3 space-y-2">
                <label className="text-xs">Focused remainder packing
                  <select className="ml-2 bg-gray-800 rounded p-1" value={conceptOrder.tail_packing_mode ?? conceptDefaults?.tail_packing_mode}
                    onChange={e => updateConceptOrder({ tail_packing_mode: e.target.value as "off" | "bounded_window" })}>
                    <option value="off">Off</option><option value="bounded_window">Bounded window</option>
                  </select>
                </label>
                {conceptOrder.tail_packing_mode === "bounded_window" && <div className="flex flex-wrap gap-3 text-xs">
                  <label>Source batch window <input type="number" min={1} max={4096} className="w-20 bg-gray-800 p-1"
                    value={conceptOrder.tail_packing_window_batches} onChange={e => updateConceptOrder({ tail_packing_window_batches: Number(e.target.value) })} /></label>
                  <label>Max focus transitions (blank: unlimited) <input type="number" min={0} max={4096} className="w-20 bg-gray-800 p-1"
                    value={conceptOrder.tail_packing_max_focus_boundaries ?? ""} onChange={e => updateConceptOrder({ tail_packing_max_focus_boundaries: e.target.value === "" ? null : Number(e.target.value) })} /></label>
                  <label>Enable on resume <select className="bg-gray-800 p-1" value={conceptOrder.tail_packing_resume_policy}
                    onChange={e => updateConceptOrder({ tail_packing_resume_policy: e.target.value as "epoch_boundary" | "remaining" })}>
                    <option value="epoch_boundary">Completed epoch only</option><option value="remaining">Unprocessed suffix (GAS 1)</option>
                  </select></label>
                </div>}
                <p className="text-xs text-gray-400">Preserves image exposures and full/background batches. Compatible focused tails can cross concepts;
                  optimizer updates and stochastic draws change. LR and batch-mean loss are unchanged. Actual source/packed counts and mixed exposures are logged per epoch.</p>
              </div>
              <p>{conceptOrder.background_placement === "spread"
                ? "Spread visits concepts throughout the epoch; stopping early may leave concepts unvisited."
                : "Front visits concepts early, leaving more background batches after they finish."}</p>
              <div className="grid grid-cols-2 gap-3">
                <label>Include tags (comma separated)
                  <input className="block w-full bg-gray-800 border border-gray-600 rounded p-1 text-white"
                    value={conceptIncludeText}
                    onChange={e => setConceptIncludeText(e.target.value)}
                    onBlur={() => updateConceptOrder({ include: conceptIncludeText.split(",").map(s => s.trim()).filter(Boolean) })} />
                </label>
                <label>Exclude tags (comma separated)
                  <input className="block w-full bg-gray-800 border border-gray-600 rounded p-1 text-white"
                    value={conceptExcludeText}
                    onChange={e => setConceptExcludeText(e.target.value)}
                    onBlur={() => updateConceptOrder({ exclude: conceptExcludeText.split(",").map(s => s.trim()).filter(Boolean) })} />
                </label>
              </div>
              <label className="flex items-center gap-2">
                <input type="checkbox" checked={conceptOrder.match_natural_language}
                  onChange={e => updateConceptOrder({ match_natural_language: e.target.checked })} />
                Match natural language captions
              </label>
              {conceptOrder.match_natural_language && (
                <div className="space-y-2">
                <ConceptCaptionOptions config={conceptOrder} onChange={updateConceptOrder} />
                <label className="block">Caption aliases (JSON: concept name to spellings)
                  <textarea rows={4} className="block w-full bg-gray-800 border border-gray-600 rounded p-2 font-mono text-white"
                    value={conceptAliasText}
                    onChange={e => setConceptAliasText(e.target.value)}
                    onBlur={() => {
                      try {
                        const parsed = JSON.parse(conceptAliasText);
                        if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
                          updateConceptOrder({ caption_aliases: parsed });
                        }
                      } catch { /* Submit reports incomplete JSON. */ }
                    }} />
                </label>
                </div>
              )}
              <ConceptRefreshSettings config={conceptOrder} defaults={conceptDefaults ?? undefined}
                onChange={updateConceptOrder} />
              <ConceptSupplementSettings settings={params.concept_supplement}
                defaults={schemaTrainingDefaults?.concept_supplement} category={conceptOrder.category}
                runId={editRunId} onChange={next => updateParam("concept_supplement", next)}
                cacheDir={params.danbooru_cache_dir ?? schemaTrainingDefaults?.danbooru_cache_dir ?? ""}
                onCacheDirChange={value => updateParam("danbooru_cache_dir", value)} datasets={datasets} />
              {priorityEnabled && priorityText.trim() &&
                <p className="text-yellow-400">Disable Priority Training to use concept ordering.</p>}
            </div>
          )}
        </div>
        <div className="border border-gray-700 rounded p-4 space-y-3">
          <h3 className="text-sm font-medium text-gray-300 mb-2">Implied Tag Dropout</h3>
          <ImpliedTagDropoutSettings settings={params.implied_tag_dropout}
            defaults={schemaTrainingDefaults?.implied_tag_dropout}
            onChange={next => updateParam("implied_tag_dropout", next)}
            datasetIds={datasetConfigs.map(c => c.dataset_id).filter(id => id !== 0)}
            conceptOrder={conceptOrder?.enabled ? conceptOrder as ConceptBatchOrderConfig : null} />
        </div>
        <div className="border border-gray-700 rounded p-4 space-y-3">
          <h3 className="text-sm font-medium text-gray-300 mb-2">Priority Training</h3>
          <label className="flex items-center gap-2 cursor-pointer">
            <input
              type="checkbox"
              checked={priorityEnabled}
              onChange={(e) => setPriorityEnabled(e.target.checked)}
              className="w-4 h-4 text-blue-600 bg-gray-700 border-gray-600 rounded"
            />
            <span className="text-sm text-gray-300">Enable Priority Training</span>
          </label>

          {priorityEnabled && (
            <div className="space-y-3">
              <div className="flex items-center gap-3">
                <label className="text-xs text-gray-400">Multiplier</label>
                <input
                  type="number"
                  min={1}
                  max={50}
                  value={priorityMultiplier}
                  onChange={(e) => setPriorityMultiplier(Math.max(1, parseInt(e.target.value) || 1))}
                  className="w-16 px-2 py-1 bg-gray-700 border border-gray-600 rounded text-sm text-white"
                />
                <span className="text-xs text-gray-500">x per epoch</span>
              </div>
              {isIris3BModel && (
                <p className="text-xs text-gray-500">Iris repeats matching batches at the beginning of each epoch. With epoch-dynamic crops enabled, repeats use the same crop within that epoch.</p>
              )}

              <div>
                <div className="flex items-center justify-between mb-1">
                  <label className="text-xs text-gray-400">
                    Priority entries ({priorityText.split("\n").filter(l => l.trim()).length} items)
                  </label>
                  <button
                    type="button"
                    onClick={() => setPriorityExpanded(true)}
                    className="text-xs text-blue-400 hover:text-blue-300"
                  >
                    Expand
                  </button>
                </div>
                <TextareaWithTagSuggestions
                  value={priorityText}
                  onChange={(e) => setPriorityText(e.target.value)}
                  rows={Math.min(15, Math.max(5, priorityText.split("\n").length + 1))}
                  placeholder={"hatsune_miku\nkagamine_rin\nblue_hair, twintails\ncaption:dragon"}
                  tagSeparator="newline"
                />
              </div>

              <div className="text-xs text-gray-500 space-y-0.5">
                <p>One entry per line. Format:</p>
                <p><code className="bg-gray-800 px-1 rounded">tag_name</code> — single tag match</p>
                <p><code className="bg-gray-800 px-1 rounded">tag1, tag2</code> — AND condition (both required)</p>
                <p><code className="bg-gray-800 px-1 rounded">caption:text</code> — caption substring match</p>
              </div>
            </div>
          )}

          {!priorityEnabled && (
            <p className="text-xs text-gray-500">Focus training on specific tags/concepts at the beginning of each epoch.</p>
          )}
        </div>

        {/* Priority Training Expand Modal */}
        {priorityExpanded && (
          <div className="fixed inset-0 bg-black/70 z-50 flex items-center justify-center p-4">
            <div className="bg-gray-800 rounded-lg w-full max-w-3xl h-[80vh] flex flex-col">
              <div className="flex items-center justify-between p-3 border-b border-gray-700">
                <span className="text-sm font-medium text-gray-300">
                  Priority Entries ({priorityText.split("\n").filter(l => l.trim()).length} items)
                </span>
                <button
                  type="button"
                  onClick={() => setPriorityExpanded(false)}
                  className="text-gray-400 hover:text-white text-lg px-2"
                >
                  &times;
                </button>
              </div>
              <div className="flex-1 m-3 min-h-0">
                <TextareaWithTagSuggestions
                  value={priorityText}
                  onChange={(e) => setPriorityText(e.target.value)}
                  rows={30}
                  placeholder={"hatsune_miku\nkagamine_rin\nblue_hair, twintails\ncaption:dragon"}
                  tagSeparator="newline"
                />
              </div>
              <div className="p-3 border-t border-gray-700 flex justify-end">
                <button
                  type="button"
                  onClick={() => setPriorityExpanded(false)}
                  className="px-4 py-2 bg-blue-600 hover:bg-blue-500 rounded text-sm text-white"
                >
                  Done
                </button>
              </div>
            </div>
          </div>
        )}

        <DanbooruAugmentationSection params={params} updateParam={updateParam} journaledCrops={isMossImageModel && cropSettings?.crop_augment_enable === true} journaledConcept={isMossImageModel && conceptOrder?.enabled === true} retainedPixels={isMossImageModel && trainingMethod === "controlnet" && conditioningMode === "outpaint"}
          notice={isIris3BModel ? (trainingMethod === "controlnet"
            ? (conditioningMode === "outpaint"
              ? "Online Iris Control images supply both the RGB target and outpaint known region. Enabled epoch crops are planned at injection."
              : "Online Iris Control images require a selected condition preprocessor. Enabled epoch crops are planned at injection. Paired references remain usable for local dataset images.")
            : "Iris has no VAE and processes RGB images on the fly. Saved latent cache modes resolve to on-the-fly processing; the latent swap interval is unused. Online images remain active and receive enabled epoch crops at injection.") : null} />
        {/* Advanced Settings */}
        <div className="break-inside-avoid border border-gray-700 rounded p-4 space-y-3">
          <h3 className="text-sm font-medium text-gray-300 mb-3">Advanced Settings</h3>

          <div className="space-y-3 pb-3 border-b border-gray-700">
            <label className="flex items-center space-x-2 cursor-pointer">
              <input
                type="checkbox"
                checked={Boolean(params.gradient_checkpointing ?? schemaTrainingDefaults?.gradient_checkpointing)}
                disabled={params.gradient_checkpointing === undefined && !schemaTrainingDefaults}
                onChange={(e) => updateParam("gradient_checkpointing", e.target.checked)}
                className="w-4 h-4 text-blue-600 bg-gray-700 border-gray-600 rounded"
              />
              <span className="text-sm text-gray-300">Gradient checkpointing</span>
            </label>
            <p className="text-xs text-gray-500">
              Recomputes activations during backward to reduce VRAM. Disabling it can be
              faster, but substantially increases peak memory.
            </p>
            {isMossImageModel && (
              <label className="block text-xs text-gray-400">
                Checkpointed MOSS joint blocks
                <input type="number" min={0} step={1} placeholder="all native blocks"
                  disabled={params.gradient_checkpointing === false}
                  value={params.dit_gradient_checkpointing_blocks ?? ""}
                  onChange={(event) => {
                    if (event.target.value === "") updateParam("dit_gradient_checkpointing_blocks", null);
                    else {
                      const value = Number(event.target.value);
                      if (Number.isInteger(value) && value >= 0) updateParam("dit_gradient_checkpointing_blocks", value);
                    }
                  }}
                  className="mt-1 w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm disabled:opacity-50" />
                <span className="mt-1 block text-gray-500">Empty checkpoints every joint block; 0 disables block recomputation. The server checks the actual model depth. The global switch takes precedence.</span>
              </label>
            )}

            {isMossImageModel && (
              <div className="space-y-2">
                <label className="flex items-center gap-2 text-xs text-gray-300">
                  <input type="checkbox"
                    checked={Boolean(params.cpu_offload_checkpointing ?? trainingDefaults?.cpu_offload_checkpointing)}
                    disabled={params.gradient_checkpointing === false && !params.cpu_offload_checkpointing}
                    onChange={(event) => updateParam("cpu_offload_checkpointing", event.target.checked)} />
                  CPU checkpoint-input offload
                </label>
                <label className="flex items-center gap-2 text-xs text-gray-300">
                  <input type="checkbox"
                    checked={Boolean(params.async_cpu_offload_checkpointing ?? trainingDefaults?.async_cpu_offload_checkpointing)}
                    disabled={params.gradient_checkpointing === false && !params.async_cpu_offload_checkpointing}
                    onChange={(event) => updateParam("async_cpu_offload_checkpointing", event.target.checked)} />
                  Bounded async CPU checkpoint offload
                </label>
                {Boolean(params.async_cpu_offload_checkpointing ?? trainingDefaults?.async_cpu_offload_checkpointing) && (
                  <label className="block text-xs text-gray-300">
                    Shared pinned arena budget (MB)
                    <input type="number" min={64} max={16384} step={64}
                      value={activationPinnedBudgetMb ?? ""}
                      onChange={(event) => {
                          if (event.target.value === "") updateParam("activation_offload_pinned_budget_mb", undefined);
                          else {
                            const value = Number(event.target.value);
                            if (Number.isInteger(value)) updateParam("activation_offload_pinned_budget_mb", Math.max(64, Math.min(16384, value)));
                          }
                        }}
                      className="ml-2 w-28 px-2 py-1 bg-gray-900 border border-gray-700 rounded" />
                  </label>
                )}
                <p className="text-xs text-gray-500">MOSS moves selected joint-block and partition-checkpoint inputs to CPU. Requires gradient checkpointing; async mode takes precedence. CUDA saves/restores use one bounded event-ordered pool, shared with async activation dispatch. Overflow uses synchronous pageable copies. CPU runs do not allocate CUDA pinned memory. GPU speed and memory effects remain unverified.</p>
              </div>
            )}

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs text-gray-400 mb-1">torch.compile</label>
                <select
                  value={trainingCompileMode ?? ""}
                  onChange={(e) => updateSelectParam("torch_compile", e.target.value, ["off","default","reduce-overhead","max-autotune","max-autotune-no-cudagraphs"])}
                  className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm"
                >
                  <option value="off">Off</option>
                  <option value="default">Default</option>
                  <option value="reduce-overhead">Reduce overhead</option>
                  <option value="max-autotune">Max autotune</option>
                  <option value="max-autotune-no-cudagraphs">Max autotune without CUDA graphs</option>
                </select>
              </div>
              <div>
                <label className="block text-xs text-gray-400 mb-1">Dynamic shapes</label>
                <select
                  value={trainingCompileDynamic == null ? "auto" : String(trainingCompileDynamic)}
                  onChange={(e) => updateParam(
                    "torch_compile_dynamic",
                    e.target.value === "auto" ? null : e.target.value === "true"
                  )}
                  disabled={trainingCompileMode === "off"}
                  className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm disabled:opacity-50"
                >
                  <option value="auto">Auto</option>
                  <option value="true">Enabled</option>
                  <option value="false">Disabled</option>
                </select>
              </div>
            </div>
            <p className="text-xs text-gray-500">
              {isMossImageModel ? "MOSS supports resident or streamed LoRA, ReLoRA, Full and Control training; streamed modes disable CUDA graphs for reused slots. Qwen and Control branches stay eager. Local refiners stay eager in joint, refiner-only and base-only modes, with complete-canvas refinement after partition assembly. CUDA speed and memory require measurement."
                : "Compilation is opt-in for full-parameter DiT training and native Iris Standard/LLLite Control, and skips LoRA or Block Swap. Each resolution may require compilation. Setup/forward failures fall back to eager; backward errors propagate. Speedup is not guaranteed."}
            </p>
          </div>

          {/* Save Checkpoint Every */}
          <div>
            <label className="block text-sm text-gray-400 mb-2">Save Checkpoint Every</label>
            <div className="flex items-center space-x-4 mb-2">
              <label className="flex items-center space-x-2 cursor-pointer">
                <input
                  type="radio"
                  checked={saveEveryUnit === "steps"}
                  onChange={() => updateParam("save_every_unit", "steps")}
                  className="text-blue-500 focus:ring-blue-500"
                />
                <span className="text-sm">Steps</span>
              </label>
              <label className="flex items-center space-x-2 cursor-pointer">
                <input
                  type="radio"
                  checked={saveEveryUnit === "epochs"}
                  onChange={() => updateParam("save_every_unit", "epochs")}
                  className="text-blue-500 focus:ring-blue-500"
                />
                <span className="text-sm">Epochs</span>
              </label>
            </div>
            <input
              type="number"
              min="0"
              value={saveEvery}
              onChange={(e) => updateParam("save_every", e.target.value === '' ? (undefined as any) : parseInt(e.target.value))} onBlur={(e) => { if (e.target.value === '' || isNaN(parseInt(e.target.value))) updateParam("save_every", schemaTrainingDefaults?.save_every); }}
              className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded text-sm focus:outline-none focus:border-blue-500"
              placeholder={saveEveryUnit === "steps" ? "e.g., 100" : "e.g., 1"}
            />
            {saveEveryUnit === "epochs" && (
              <p className="text-xs text-gray-500 mt-1">Epoch intervals use completed dataset passes, including bucketing and multiple noise timesteps.</p>
            )}
            {saveEvery === 0 && (
              <p className="text-xs text-yellow-400 mt-1">
                0 = never save periodically. Successful completion writes a final checkpoint.
                A checkpoint is also attempted if you stop the run or it fails, but that attempt can produce nothing —
                a failure that leaves the CUDA context dead, or one detected
                before any training happened, writes no checkpoint. With 0 there
                is no earlier checkpoint to fall back on.
              </p>
            )}
          </div>

          <HubUploadOptions params={params} defaults={trainingDefaults as Partial<TrainingRunCreateRequest> | null} onChange={updateParam} />

          {/* Max Checkpoints to Keep */}
          <div>
            <label className="block text-sm text-gray-400 mb-2">Max Checkpoints to Keep</label>
            <input
              type="number"
              min="1"
              value={maxStepSavesToKeep ?? ""}
              onChange={(e) => updateParam("max_step_saves_to_keep", e.target.value === '' ? null : parseInt(e.target.value))}
              onBlur={(e) => { if (e.target.value !== '' && isNaN(parseInt(e.target.value))) updateParam("max_step_saves_to_keep", null); }}
              className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded text-sm focus:outline-none focus:border-blue-500"
              placeholder="Method default (LoRA: 10, Full-FT: 3, ControlNet: 5)"
            />
            <p className="text-xs text-gray-500 mt-1">
              Number of most recent checkpoints to keep on disk (older ones are pruned). Leave empty to use the training method default.
              If the output volume cannot hold the next save, this is temporarily reduced (never below one complete checkpoint) and you are warned.
            </p>
          </div>

          {/* Max Optimizer States to Keep */}
          <div>
            <label className="block text-sm text-gray-400 mb-2">Max Optimizer States to Keep</label>
            <input
              type="number"
              min="0"
              value={maxOptimizerSavesToKeep}
              onChange={(e) => updateParam("max_optimizer_saves_to_keep", e.target.value === '' ? (undefined as any) : parseInt(e.target.value))}
              onBlur={(e) => { if (e.target.value === '' || isNaN(parseInt(e.target.value))) updateParam("max_optimizer_saves_to_keep", DEFAULT_PARAMS.max_optimizer_saves_to_keep); }}
              className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded text-sm focus:outline-none focus:border-blue-500"
              placeholder={String(DEFAULT_PARAMS.max_optimizer_saves_to_keep)}
            />
            <p className="text-xs text-gray-500 mt-1">
              Optimizer state files ({".pt"}) to keep, pruned independently of the checkpoints above. 0 = keep all.
              An optimizer state is about the size of the weights and only the newest one is used when resuming;
              with 1, falling back to an older checkpoint resumes without optimizer state.
            </p>
          </div>

          {/* Resume from Checkpoint */}
          <div>
            <label htmlFor="training-resume-checkpoint" className="block text-sm text-gray-400 mb-1.5">Resume from Checkpoint</label>
            <select
              id="training-resume-checkpoint"
              value={resumeFromCheckpoint || ""}
              onChange={(e) => updateParam("resume_from_checkpoint", e.target.value || null)}
              className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded text-sm focus:outline-none focus:border-blue-500"
            >
              <option value="">Start from Beginning</option>
              <option value="latest">Resume from Latest (Auto-detect)</option>
              {resumeFromCheckpoint && resumeFromCheckpoint !== "latest" &&
                !availableCheckpoints.some(ckpt => ckpt.filename === resumeFromCheckpoint) &&
                <option value={resumeFromCheckpoint}>Saved checkpoint · {resumeFromCheckpoint}</option>}
              {availableCheckpoints.map((ckpt) => (
                <option key={ckpt.filename} value={ckpt.filename}>
                  Step {ckpt.step} - {ckpt.filename}
                </option>
              ))}
            </select>
            <p className="text-xs text-gray-500 mt-1">
              Latest checkpoint will be auto-detected from the output directory
            </p>
          </div>
          <div>
            <label className="block text-sm text-gray-400 mb-1.5">Dataset Changes on Resume</label>
            <select
              value={params.resume_dataset_change_policy ??
                schemaTrainingDefaults?.resume_dataset_change_policy ?? ""}
              onChange={(e) => updateParam("resume_dataset_change_policy", e.target.value as TrainingRunCreateRequest["resume_dataset_change_policy"])}
              className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded text-sm focus:outline-none focus:border-blue-500"
            >
              <option value="" disabled>Loading default…</option>
              <option value="existing">Restart epoch on dataset changes</option>
              <option value="strict">Reject changes</option>
              <option value="rebase_remaining">Continue remaining batches</option>
            </select>
            <p className="text-xs text-gray-500 mt-1">
              Restart epoch keeps weights, optimizer and step count, rebuilding batch order
              from the new dataset. Previously seen images can be trained again.
              In restart mode, completed steps still count toward the run&apos;s step limit.
              An epoch-based limit is recalculated from the selected data; increase the limit
              if you want to train a complete new epoch after restarting.
              Continue remaining batches requires a checkpoint saved with this mode enabled.
              It accepts dataset selection changes and rejects changes inside retained datasets.
              Validation runs after model and optimizer loading, so an incompatible selection stops then.
            </p>
            {isMossImageModel && useReferenceImages && <p className="text-xs text-gray-500 mt-1">
              MOSS references bind ordered reference paths and decoded RGB contents in the batch ledger.
              Retained or reselected datasets must keep those references unchanged; PNG metadata-only changes are accepted.
            </p>}
          </div>
        </div>

        {/* Sample Generation */}
        {!trainingSamplesUnsupported && (
        <div className="break-inside-avoid border border-gray-700 rounded p-4 space-y-3">
          <h3 className="text-sm font-medium text-gray-300 mb-3">Sample Generation (Optional)</h3>
          {selectedTrainingSampleNote && (
            <p className="text-xs text-amber-400">{selectedTrainingSampleNote}</p>
          )}

          {/* Sample Every */}
          <div>
            <label className="block text-sm text-gray-400 mb-1.5">Generate Sample Every (steps)</label>
            <input
              type="number"
              min="0"
              value={sampleEvery}
              onChange={(e) => updateParam("sample_every", e.target.value === '' ? (undefined as any) : parseInt(e.target.value))} onBlur={(e) => { if (e.target.value === '' || isNaN(parseInt(e.target.value))) updateParam("sample_every", DEFAULT_PARAMS.sample_every); }}
              className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded text-sm focus:outline-none focus:border-blue-500"
              placeholder="e.g., 100 (0 to disable)"
            />
            <p className="text-xs text-gray-500 mt-1">
              Set to 0 to disable sample generation during training
            </p>
          </div>

          <label className="block text-sm text-gray-400">Saved sample format
            <select value={String(params.sample_image_format ?? trainingDefaults?.sample_image_format ?? "")}
              onChange={(e) => updateParam("sample_image_format", e.target.value as "webp" | "png")}
              className="mt-1 w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded text-sm">
              <option value="" disabled>Loading default...</option>
              <option value="webp">WebP (quality 80)</option>
              <option value="png">PNG (lossless)</option>
            </select>
          </label>
          {/* Convergence Diagnostics (Phase 1) */}
          <div className="pt-2 border-t border-gray-700/60">
            <div className="flex items-center justify-between">
              <label className="text-sm text-gray-300">Convergence Diagnostics</label>
              <input
                type="checkbox"
                checked={Boolean(convergenceDiagnostics)}
                onChange={(e) => updateParam("convergence_diagnostics_enable", e.target.checked)}
                className="rounded bg-gray-700 border-gray-600 text-blue-600 focus:ring-blue-500"
              />
            </div>
            <p className="text-xs text-gray-400 mt-1">
              {isMossImageModel ? "Uses paired training latents and a conditional Euler rollout from the same exposure. Runs at completed batch boundaries, independently of previews. Rollout depth follows sample steps; timing and target provenance are saved with the metrics." : "Measures drift/graying and 8px grid noise without altering training dynamics. Saves 3 companion images (single-step x0, rollout, GT roundtrip) and records diagnostic metrics."}
            </p>
            {isMossImageModel && <label className="block text-xs text-gray-400 mt-2">
              Diagnostic interval (0 disables)
              <input type="number" min="0" value={params.convergence_diagnostics_interval ?? DEFAULT_PARAMS.convergence_diagnostics_interval} onChange={(e) => updateParam("convergence_diagnostics_interval", Number.isFinite(e.target.valueAsNumber) ? Math.trunc(e.target.valueAsNumber) : DEFAULT_PARAMS.convergence_diagnostics_interval)} className="ml-2 w-24 rounded bg-gray-800 text-gray-200" />
            </label>}
          </div>

          {convergenceDiagnostics && <div>
            <label className="block text-xs text-gray-400 mb-1">Diagnostics interval (steps)</label>
            <input type="number" min="0" step="1" value={convergenceDiagnosticsInterval ?? ""}
              disabled={convergenceDiagnosticsInterval === undefined}
              onChange={(e) => updateParam("convergence_diagnostics_interval",
                e.target.value === "" ? undefined : parseInt(e.target.value))}
              onBlur={(e) => {
                const value = Number(e.target.value);
                if (e.target.value === "" || !Number.isInteger(value) || value < 0) {
                  updateParam("convergence_diagnostics_interval", schemaTrainingDefaults?.convergence_diagnostics_interval);
                }
              }}
              className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-sm" />
            <p className="text-xs text-gray-500 mt-1">0 disables evaluation. Measurements run at scheduled sample boundaries.</p>
          </div>}

          {isIris3BModel && <p className="text-xs text-gray-400">
            Iris diagnostics use RGB pixels directly. Channel mean/std measure normalized
            RGB, and GT metrics need a reference image on the first sample prompt.
          </p>}

          {/* Native MOSS Control shares its architecture training loss. */}
          {(["iris_3b", "sd15", "sdxl", "sensenova", "zimage", "moss_image"].includes(baseModelArch ?? "")) &&
          <fieldset className="pt-2 border-t border-gray-700/60" disabled={!schemaTrainingDefaults}>
            <div className="flex items-center justify-between">
              <label className="text-sm text-gray-300">{isIris3BModel ? "RGB Crop Auxiliary Loss" : "Crop Decode Auxiliary Loss"}</label>
              <input
                type="checkbox"
                checked={!!(params.crop_decode_loss_enable ?? schemaTrainingDefaults?.crop_decode_loss_enable)}
                onChange={(e) => updateParam("crop_decode_loss_enable", e.target.checked)}
                className="rounded bg-gray-700 border-gray-600 text-blue-600 focus:ring-blue-500"
              />
            </div>
            <p className="text-xs text-gray-400 mt-1">
              {isIris3BModel
                ? "Applies reconstruction loss to a crop of predicted RGB and target pixels. No VAE or decode margin is used. Region training chooses one full-image crop and uses a second forward pass per region, shared with seam and regularization replay. LPIPS requires crops and images at least 32 pixels per side; quality effects need validation."
                : "Decodes a context-padded crop for auxiliary pixel reconstruction loss. MOSS uses the target-codec cells and a frozen FP32 decoder."}
            </p>
            {(params.crop_decode_loss_enable ?? schemaTrainingDefaults?.crop_decode_loss_enable) && (
              <div className="mt-3 grid grid-cols-2 gap-3 pl-2 border-l-2 border-blue-600/40">
                <div>
                  <label className="block text-xs text-gray-400 mb-1">Loss Weight</label>
                  <input
                    type="number"
                    step="0.01"
                    min="0"
                    value={params.crop_decode_loss_weight ?? schemaTrainingDefaults?.crop_decode_loss_weight ?? ""}
                    onChange={(e) => updateParam("crop_decode_loss_weight", Number.isFinite(parseFloat(e.target.value)) ? parseFloat(e.target.value) : schemaTrainingDefaults?.crop_decode_loss_weight)}
                    className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs text-white"
                  />
                </div>
                <div>
                  <label className="block text-xs text-gray-400 mb-1">Metric</label>
                  <select
                    value={params.crop_decode_loss_metric ?? DEFAULT_PARAMS.crop_decode_loss_metric}
                    onChange={(e) => updateSelectParam("crop_decode_loss_metric", e.target.value, ["lpips","l1","mse","ycbcr_dc"])}
                    className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs text-white"
                  >
                    <option value="lpips">LPIPS (Perceptual)</option>
                    <option value="l1">L1 Loss</option>
                    <option value="mse">MSE Loss</option>
                    <option value="ycbcr_dc">YCbCr DC</option>
                  </select>
                </div>
                {!isIris3BModel && <div>
                  <label className="block text-xs text-gray-400 mb-1">Margin Cells</label>
                  <input
                    type="number"
                    min="0"
                    value={params.crop_decode_loss_margin_cells ?? schemaTrainingDefaults?.crop_decode_loss_margin_cells ?? ""}
                    onChange={(e) => updateParam("crop_decode_loss_margin_cells", Number.isFinite(parseInt(e.target.value)) ? parseInt(e.target.value) : schemaTrainingDefaults?.crop_decode_loss_margin_cells)}
                    className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs text-white"
                  />
                </div>}
                <div>
                  <label className="block text-xs text-gray-400 mb-1">{isIris3BModel ? "Crop Pixels (Interior)" : "Out Cells (Interior)"}</label>
                  <input
                    type="number"
                    min={isIris3BModel && (params.crop_decode_loss_metric ?? schemaTrainingDefaults?.crop_decode_loss_metric) === "lpips" ? 32 : 4}
                    value={params.crop_decode_loss_out_cells ?? schemaTrainingDefaults?.crop_decode_loss_out_cells ?? ""}
                    onChange={(e) => updateParam("crop_decode_loss_out_cells", Number.isFinite(parseInt(e.target.value)) ? parseInt(e.target.value) : schemaTrainingDefaults?.crop_decode_loss_out_cells)}
                    className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs text-white"
                  />
                </div>
                <div className="col-span-2">
                  <label className="block text-xs text-gray-400 mb-1">SNR Range (min,max or empty)</label>
                  <input
                    type="text"
                    placeholder="e.g. 0.1,10.0 or empty for full range"
                    value={params.crop_decode_loss_snr_range ?? schemaTrainingDefaults?.crop_decode_loss_snr_range ?? ""}
                    onChange={(e) => updateParam("crop_decode_loss_snr_range", e.target.value)}
                    className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-xs text-white"
                  />
                </div>
                {isIris3BModel && <p className="col-span-2 text-xs text-gray-500">SNR uses the shifted model sigma, ((1-sigma)/sigma)^2. Bounds are inclusive; use none for an open endpoint.</p>}
              </div>
            )}
          </fieldset>}

          {/* Sample Prompts */}
          <div>
            <div className="flex justify-between items-center mb-2">
              <label className="block text-sm text-gray-400">Sample Prompts</label>
              <button
                type="button"
                onClick={handleImportFromGeneration}
                className="px-2 py-1 bg-green-600 hover:bg-green-500 rounded text-xs transition-colors"
                title="Import prompt and settings from Txt2Img panel"
              >
                Import from Txt2Img
              </button>
            </div>

            {samplePrompts.map((prompt, index) => (
              <div key={index} className="mb-3 p-3 bg-gray-800 rounded border border-gray-700">
                <div className="flex justify-between items-center mb-2">
                  <span className="text-xs text-gray-400">Sample {index + 1}</span>
                  <div className="flex space-x-2">
                    <button
                      type="button"
                      onClick={() => handleRandomPrompt(index)}
                      className="px-2 py-0.5 bg-purple-600 hover:bg-purple-500 rounded text-xs transition-colors"
                      title="Get random prompt from selected datasets"
                    >
                      Random
                    </button>
                    {samplePrompts.length > 1 && (
                      <button
                        type="button"
                        onClick={() => setSamplePrompts(samplePrompts.filter((_, i) => i !== index))}
                        className="text-red-400 hover:text-red-300 text-xs"
                      >
                        Remove
                      </button>
                    )}
                  </div>
                </div>
                <div className="space-y-2">
                  <div>
                    <label className="block text-xs text-gray-500 mb-1">Positive Prompt</label>
                    <textarea
                      value={prompt.positive}
                      onChange={(e) => {
                        const updated = [...samplePrompts];
                        updated[index].positive = e.target.value;
                        setSamplePrompts(updated);
                      }}
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                      rows={2}
                      placeholder="Enter positive prompt..."
                    />
                  </div>
                  <div>
                    <label className="block text-xs text-gray-500 mb-1">Negative Prompt</label>
                    <textarea
                      value={prompt.negative}
                      onChange={(e) => {
                        const updated = [...samplePrompts];
                        updated[index].negative = e.target.value;
                        setSamplePrompts(updated);
                      }}
                      className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                      rows={2}
                      placeholder="Enter negative prompt..."
                    />
                  </div>
                  {trainingMethod === "controlnet" && (
                    <div>
                      <label className="block text-xs text-gray-500 mb-1">Condition Image</label>
                      <div
                        className={`relative border border-dashed rounded p-2 text-center transition-colors ${
                          conditionImagePreviews[index]
                            ? "border-green-600 bg-green-900/10"
                            : "border-gray-600 hover:border-blue-500 bg-gray-900/50"
                        }`}
                        onDragOver={(e) => { e.preventDefault(); e.stopPropagation(); }}
                        onDrop={(e) => handleConditionImageDrop(index, e)}
                      >
                        <input
                          type="file"
                          accept="image/*"
                          className="hidden"
                          ref={(el) => { conditionImageInputRefs.current[index] = el; }}
                          onChange={(e) => {
                            const file = e.target.files?.[0];
                            if (file) handleConditionImageUpload(index, file);
                            e.target.value = "";
                          }}
                        />
                        {conditionImagePreviews[index] ? (
                          <div className="flex items-center space-x-2">
                            <img
                              src={conditionImagePreviews[index]}
                              alt="Condition"
                              className="h-16 w-16 object-cover rounded border border-gray-700"
                            />
                            <div className="flex-1 text-left">
                              <p className="text-xs text-green-400">Condition image set</p>
                              <p className="text-xs text-gray-500 truncate max-w-[200px]">
                                {prompt.condition_image_path?.replace("temp_img://", "") || ""}
                              </p>
                            </div>
                            <button
                              type="button"
                              onClick={() => handleConditionImageRemove(index)}
                              className="text-red-400 hover:text-red-300 text-xs px-2 py-1"
                            >
                              Remove
                            </button>
                          </div>
                        ) : (
                          <button
                            type="button"
                            onClick={() => conditionImageInputRefs.current[index]?.click()}
                            className="w-full py-2 text-xs text-gray-400 hover:text-gray-300"
                          >
                            Click to select or drag & drop condition image
                          </button>
                        )}
                      </div>
                      <p className="text-xs text-gray-500 mt-1">
                        If empty, the first reference image from the dataset is used.
                      </p>
                    </div>
                  )}
                  {isIris3BModel && (trainingMethod === "full_finetune" || trainingMethod === "lora" || trainingMethod === "relora" || trainingMethod === "controlnet") && useReferenceImages && (
                    <OrderedSampleReferences paths={prompt.reference_image_paths} owner={prompt} disabled={loading}
                      onBusyChange={(busy, token) => { if (busy) orderedReferenceUploadsRef.current.add(token);
                        else orderedReferenceUploadsRef.current.delete(token); }}
                      onChange={paths => setSamplePrompts(prev => prev.map((entry, position) => position === index
                        ? { ...entry, reference_image_paths: paths } : entry))} />
                  )}
                  {(trainingMethod !== "controlnet" || isMossImageModel) &&
                    (referenceConditioningEnabled || (isIris3BModel && convergenceDiagnostics && index === 0)) && (
                    <div>
                      <label className="block text-xs text-gray-500 mb-1">
                        {isIris3BModel ? "Diagnostics reference image" : "Reference Image"}
                        <span className="text-gray-600 ml-1">
                          ({isIris3BModel ? "GT comparison" : isFlux2Model(baseModelPath)
                            ? "Latent concat"
                            : isSenseNovaModel(baseModelPath)
                              ? "Understanding prompt prefix"
                              : isMossImageModel ? "Qwen / inherited SigLIP2 references" : "Vision Encoder"})
                        </span>
                      </label>
                      <div
                        className={`relative border border-dashed rounded p-2 text-center transition-colors ${
                          referenceImagePreviews[index]
                            ? "border-green-600 bg-green-900/10"
                            : "border-gray-600 hover:border-blue-500 bg-gray-900/50"
                        }`}
                        onDragOver={(e) => { e.preventDefault(); e.stopPropagation(); }}
                        onDrop={(e) => handleReferenceImageDrop(index, e)}
                      >
                        <input
                          type="file"
                          accept="image/*"
                          className="hidden"
                          ref={(el) => { referenceImageInputRefs.current[index] = el; }}
                          onChange={(e) => {
                            const file = e.target.files?.[0];
                            if (file) handleReferenceImageUpload(index, file);
                            e.target.value = "";
                          }}
                        />
                        {referenceImagePreviews[index] ? (
                          <div className="flex items-center space-x-2">
                            <img
                              src={referenceImagePreviews[index]}
                              alt="Reference"
                              className="h-16 w-16 object-cover rounded border border-gray-700"
                            />
                            <div className="flex-1 text-left">
                              <p className="text-xs text-green-400">Reference image set</p>
                              <p className="text-xs text-gray-500 truncate max-w-[200px]">
                                {prompt.reference_image_path?.replace("temp_img://", "") || ""}
                              </p>
                            </div>
                            <button
                              type="button"
                              onClick={() => handleReferenceImageRemove(index)}
                              className="text-red-400 hover:text-red-300 text-xs px-2 py-1"
                            >
                              Remove
                            </button>
                          </div>
                        ) : (
                          <button
                            type="button"
                            onClick={() => referenceImageInputRefs.current[index]?.click()}
                            className="w-full py-2 text-xs text-gray-400 hover:text-gray-300"
                          >
                            Click to select or drag & drop reference image
                          </button>
                        )}
                      </div>
                      <p className="text-xs text-gray-500 mt-1">
                        {isIris3BModel
                          ? "Used only to compare diagnostic predictions with GT. It does not condition Iris generation; the uploaded image is saved with the run."
                          : "If set, this image is used for reference conditioning during sample generation."}
                      </p>
                    </div>
                  )}
                </div>
              </div>
            ))}
            <button
              type="button"
              onClick={() => setSamplePrompts([...samplePrompts, { positive: "", negative: "" }])}
              className="w-full px-3 py-2 bg-gray-700 hover:bg-gray-600 border border-gray-600 rounded text-sm transition-colors"
            >
              + Add Sample Prompt
            </button>
          </div>

          {/* Sample Parameters */}
          <div className="grid grid-cols-2 gap-3">
            <div>
              <div className="flex items-center justify-between mb-1">
                <label className="text-xs text-gray-400">Width</label>
                {Object.keys(referenceImagePreviews).length > 0 && (
                  <button
                    type="button"
                    onClick={applyRefImageSize}
                    className="text-xs text-blue-400 hover:text-blue-300 transition-colors"
                    title="Set width and height from reference image (floor to multiple of 8)"
                  >
                    From ref image
                  </button>
                )}
              </div>
              <input
                type="number"
                min="512"
                max="2048"
                step="8"
                value={sampleWidth}
                onChange={(e) => updateParam("sample_width", e.target.value === '' ? (undefined as any) : parseInt(e.target.value))} onBlur={(e) => { if (e.target.value === '' || isNaN(parseInt(e.target.value))) updateParam("sample_width", DEFAULT_PARAMS.sample_width); }}
                className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
              />
            </div>
            <div>
              <label className="block text-xs text-gray-400 mb-1">Height</label>
              <input
                type="number"
                min="512"
                max="2048"
                step="8"
                value={sampleHeight}
                onChange={(e) => updateParam("sample_height", e.target.value === '' ? (undefined as any) : parseInt(e.target.value))} onBlur={(e) => { if (e.target.value === '' || isNaN(parseInt(e.target.value))) updateParam("sample_height", DEFAULT_PARAMS.sample_height); }}
                className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
              />
            </div>
            <div>
              <label className="block text-xs text-gray-400 mb-1">Steps</label>
              <input
                type="number"
                min="1"
                max="150"
                value={sampleSteps}
                onChange={(e) => { sampleDefaultsExplicitlySetRef.current = true; updateParam("sample_steps", e.target.value === '' ? (undefined as any) : parseInt(e.target.value)); }} onBlur={(e) => { if (e.target.value === '' || isNaN(parseInt(e.target.value))) updateParam("sample_steps", sampleStepsDefault); }}
                className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
              />
            </div>
            <div>
              <label className="block text-xs text-gray-400 mb-1">CFG Scale</label>
              <input
                type="number"
                min="1"
                max="30"
                step="any"
                value={sampleCfgScale}
                onChange={(e) => { sampleDefaultsExplicitlySetRef.current = true; updateParam("sample_cfg_scale", e.target.value === '' ? (undefined as any) : parseFloat(e.target.value)); }} onBlur={(e) => { if (e.target.value === '' || isNaN(parseFloat(e.target.value))) updateParam("sample_cfg_scale", sampleCfgScaleDefault); }}
                className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
              />
            </div>
            {isMingImageModel && availableModels.find(model => sameModelPath(model.path, baseModelPath))?.profile === "layer_decompose" && <div>
              <label className="block text-xs text-gray-400 mb-1">Layer preview layers</label>
              <input type="number" min="1" step="1"
                value={params.ming_image_01_sample_layers ?? DEFAULT_PARAMS.ming_image_01_sample_layers ?? ""}
                onChange={e => {
                  const value = Number(e.target.value);
                  if (Number.isInteger(value) && value >= 1) updateParam("ming_image_01_sample_layers", value);
                }}
                className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500" />
              <p className="text-xs text-gray-500 mt-1">Auxiliary canvas + selected RGBA layers. A reference image is required.</p>
            </div>}
            {sampleSamplerSupported && <div>
              <label className="block text-xs text-gray-400 mb-1">Sampler</label>
              <select
                value={sampleSampler}
                onChange={(e) => updateParam("sample_sampler", e.target.value)}
                className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
              >
                {(trainingSampleArch === "iris_3b" ? [
                  { id: "dpmpp_2m", name: "DPM++ 2M" },
                  { id: "euler", name: "Euler" },
                  { id: "heun", name: "Heun" },
                ] : samplerOptions).map((sampler) => (
                  <option key={sampler.id} value={sampler.id}>
                    {sampler.name}
                  </option>
                ))}
              </select>
            </div>}
            {sampleScheduleSupported && <div>
              <label className="block text-xs text-gray-400 mb-1">Schedule Type</label>
              <select
                value={sampleScheduleType}
                onChange={(e) => updateParam("sample_schedule_type", e.target.value)}
                className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
              >
                {isIris3BModel && sampleScheduleType === "sgm_uniform" && (
                  <option value="sgm_uniform">Uniform (legacy sgm_uniform)</option>
                )}
                {scheduleTypes.map((scheduleType) => (
                  <option key={scheduleType.id} value={scheduleType.id}>
                    {scheduleType.name}
                  </option>
                ))}
              </select>
            </div>}
          </div>

          {/* Flow-preview controls belong to the preview, not to the
              memory options they used to sit among -- eleven cards away from
              the section they configure, which is where they were looked for
              and not found. */}
          {(
            animaTimestepShiftSupported || sensenovaTimestepShiftSupported || sensenovaImgCfgSupported || sensenovaCfgNormSupported
          ) && (
            <details className="border border-gray-700 rounded p-3">
              <summary className="text-sm text-gray-300 cursor-pointer">Flow Preview Options</summary>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 mt-3">
                {animaTimestepShiftSupported && <div>
                  <label className="block text-xs text-gray-400 mb-1">Anima Sampling Shift</label>
                  <input type="number" min="0.001" step="any"
                    value={params.anima_sample_timestep_shift ?? ""}
                    onChange={(e) => updateParam("anima_sample_timestep_shift", e.target.value === "" ? undefined : parseFloat(e.target.value))}
                    className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500" />
                  <p className="text-xs text-gray-500 mt-1">Sampling only; the training timestep distribution is unchanged.</p>
                </div>}
                {sensenovaTimestepShiftSupported && <div>
                  <label className="block text-xs text-gray-400 mb-1">Timestep Shift</label>
                  <input
                    type="number"
                    min="0"
                    step="any"
                    value={params.sensenova_sample_timestep_shift ?? ""}
                    onChange={(e) => updateParam("sensenova_sample_timestep_shift", e.target.value === "" ? undefined : parseFloat(e.target.value))}
                    className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                  />
                </div>}
                {sensenovaImgCfgSupported && <div>
                  <label className="block text-xs text-gray-400 mb-1">Image CFG Scale</label>
                  <input
                    type="number"
                    min="0"
                    step="any"
                    value={params.sensenova_sample_img_cfg_scale ?? ""}
                    onChange={(e) => updateParam("sensenova_sample_img_cfg_scale", e.target.value === "" ? undefined : parseFloat(e.target.value))}
                    className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                  />
                </div>}
                {sensenovaCfgNormSupported && <div>
                  <label className="block text-xs text-gray-400 mb-1">CFG Norm</label>
                  <select
                    value={params.sensenova_sample_cfg_norm ?? ""}
                    onChange={(e) => updateParam("sensenova_sample_cfg_norm", e.target.value as "none" | "global")}
                    className="w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm focus:outline-none focus:border-blue-500"
                  >
                    <option value="global">Global</option>
                    <option value="none">None</option>
                  </select>
                </div>}
              </div>
              <p className="text-xs text-gray-500 mt-2">
                These settings affect SenseNova and Chimera training previews. Image CFG is SenseNova-only and is used when the sample includes a reference image.
              </p>
              {trainingSampleArch === "sensenova" && <>
              <div className="flex items-center space-x-2 mt-2">
                <input
                  type="checkbox"
                  id="sensenova-sample-kv-cache-streaming"
                  checked={params.sensenova_sample_kv_cache_streaming ?? false}
                  onChange={(e) => updateParam("sensenova_sample_kv_cache_streaming", e.target.checked)}
                  className="w-4 h-4"
                />
                <label htmlFor="sensenova-sample-kv-cache-streaming" className="text-xs text-gray-300 cursor-pointer">
                  Stream Sample KV Cache
                </label>
              </div>
              <p className="text-xs text-gray-500 mt-1">
                Applies only to the in-training sample image, not to training steps. Streams each layer&apos;s prefix KV cache from pinned host memory through a 2-slot GPU ring instead of holding the full per-layer, per-branch KV cache resident during the sample&apos;s denoise loop. Independent of MoT Phase Eviction in the SenseNova Training Memory section. If the install fails, the sample runs with the full resident cache and a warning is logged.
              </p>
              </>}
            </details>
          )}

          {sampleAdvancedCfgSupported && (
            <details className="border border-gray-700 rounded p-3">
              <summary className="text-sm text-gray-300 cursor-pointer">Advanced sampling guidance</summary>
              {trainingSampleArch === "anima" && <GuidanceIntervalControls arch="anima"
                values={{cfg_guidance_interval_enabled: params.sample_cfg_guidance_interval_enabled,
                  cfg_guidance_interval_sigma_max: params.sample_cfg_guidance_interval_sigma_max}}
                onChange={patch => {for (const [key,value] of Object.entries(patch)) updateParam(("sample_"+key) as keyof typeof params, value as any);}} />}
              {trainingSampleArch === "anima" && <InitialCfgControls arch="anima"
                values={{sampler: "euler", cfg_initial_update_enabled: params.sample_cfg_initial_update_enabled,
                  cfg_initial_update_max_rms: params.sample_cfg_initial_update_max_rms,
                  cfg_initial_update_sigma_min: params.sample_cfg_initial_update_sigma_min}}
                onChange={patch => {for (const [key,value] of Object.entries(patch)) updateParam(("sample_"+key) as keyof typeof params, value as any);}} />}
              <p className="text-xs text-gray-400 mt-2">Sample generation only; training loss and weights are unaffected. Legacy SNR uses branch prediction ratios. Raw prediction clipping is not x0 rescaling.</p>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mt-3">
                <label className="text-xs text-gray-400">CFG schedule
                  <select value={sampleCfgScheduleType} onChange={(e) => updateParam("sample_cfg_schedule_type", e.target.value)} className="mt-1 w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm">
                    {['constant', 'linear', 'cosine', 'exponential', 'quadratic',
                      ...(trainingSampleParameterSupported(archCapabilities, trainingSampleArch,
                        'sample_cfg_rescale_snr_alpha') ? ['snr_based'] : [])
                    ].map(v => <option key={v} value={v}>{v}</option>)}
                  </select>
                </label>
                {([
                  ['sample_cfg_schedule_min', 'CFG start (noise)'],
                  ['sample_cfg_schedule_max', 'CFG end (clean; blank = scale)'],
                  ['sample_cfg_schedule_power', 'CFG power'],
                  ['sample_cfg_rescale_snr_alpha', 'Branch-ratio alpha (legacy SNR)'],
                  ['sample_dynamic_threshold_percentile', 'Dynamic threshold %'],
                  ['sample_dynamic_threshold_mimic_scale', 'Minimum prediction clip magnitude'],
                ] as const).filter(([key]) => trainingSampleParameterSupported(archCapabilities, trainingSampleArch, key)).map(([key, label]) => (
                  <label key={key} className="text-xs text-gray-400">{label}
                    <input type="number" step="any" value={params[key] ?? ''}
                      onChange={(e) => updateParam(key, e.target.value === '' ? (key === 'sample_cfg_schedule_max' ? null : undefined as any) : parseFloat(e.target.value))}
                      className="mt-1 w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm" />
                  </label>
                ))}
              </div>
              {sampleNagSupported && <label className="flex items-center gap-2 mt-4 text-sm text-gray-300">
                <input type="checkbox" checked={Boolean(params.sample_nag_enable)} onChange={(e) => updateParam("sample_nag_enable", e.target.checked)} />
                Enable NAG
              </label>}
              {sampleNagSupported && params.sample_nag_enable && trainingSampleArch === "iris_3b" && <p className="text-xs text-gray-500 mt-2">Iris applies NAG to joint attention image tokens. Sigma end uses the noise-to-signal ratio; 0 keeps NAG active throughout sampling.</p>}
              {sampleNagSupported && params.sample_nag_enable && <div className="grid grid-cols-2 md:grid-cols-5 gap-3 mt-3">
                {([
                  ['sample_nag_scale', 'NAG scale'], ['sample_nag_tau', 'NAG tau'],
                  ['sample_nag_alpha', 'NAG alpha'], ['sample_nag_sigma_end', 'NAG sigma end'],
                ] as const).map(([key, label]) => (
                  <label key={key} className="text-xs text-gray-400">{label}
                    <input type="number" step="any" value={params[key] ?? ''} onChange={(e) => updateParam(key, e.target.value === '' ? undefined as any : parseFloat(e.target.value))}
                      className="mt-1 w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm" />
                  </label>
                ))}
                <label className="text-xs text-gray-400 md:col-span-5">NAG negative prompt (blank uses sample negative prompt)
                  <textarea value={params.sample_nag_negative_prompt ?? ''} onChange={(e) => updateParam("sample_nag_negative_prompt", e.target.value)} rows={2}
                    className="mt-1 w-full px-2 py-1.5 bg-gray-900 border border-gray-700 rounded text-sm" />
                </label>
              </div>}
            </details>
          )}

          {/* Sample Seed */}
          <div>
            <label className="block text-sm text-gray-400 mb-1.5">Seed</label>
            <input
              type="number"
              value={sampleSeed}
              onChange={(e) => updateParam("sample_seed", e.target.value === '' ? (undefined as any) : parseInt(e.target.value))} onBlur={(e) => { if (e.target.value === '' || isNaN(parseInt(e.target.value))) updateParam("sample_seed", DEFAULT_PARAMS.sample_seed); }}
              className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded text-sm focus:outline-none focus:border-blue-500"
              placeholder="-1 for random"
            />
            <p className="text-xs text-gray-500 mt-1">
              Use -1 for random seed (different each time)
            </p>
          </div>
        </div>
        )}

        {/* Debug Options */}
        <div className="border border-gray-700 rounded p-4 space-y-3">
          <h3 className="text-sm font-medium text-gray-300 mb-3">Debug Options</h3>

          {/* Rescan datasets before training */}
          <div className="space-y-1">
            <label htmlFor="rescan-before-training" className="text-sm text-gray-300">
              Rescan datasets before training
            </label>
            <select
              id="rescan-before-training"
              disabled={!schemaTrainingDefaults}
              value={
                typeof rescanBeforeTraining === "boolean"
                  ? (rescanBeforeTraining ? "path" : "off")
                  : (rescanBeforeTraining ?? "")
              }
              onChange={(e) => updateParam("rescan_before_training", e.target.value as "off" | "path" | "smart" | "force")}
              className="w-full px-2 py-1 bg-gray-700 border border-gray-600 rounded text-sm text-gray-200 focus:ring-blue-500 focus:border-blue-500"
            >
              {!schemaTrainingDefaults && <option value="" disabled>Loading defaults...</option>}
              <option value="off">Off — skip pre-flight check</option>
              <option value="path">Path drift only — detect added / missing files</option>
              <option value="smart">Smart — path drift + caption mtime (catches in-place edits)</option>
              <option value="force">Force — always rescan, no drift detection</option>
            </select>
            <p className="text-xs text-gray-500">
              When the chosen mode detects drift (or in &quot;force&quot;), runs a full
              rescan and cleans up orphan latent cache.  Pre-flight walk adds
              ~1 directory-walk worth of time per dataset.
            </p>
          </div>

          {/* Debug Latents Toggle */}
          <div className="flex items-center space-x-3">
            <input
              type="checkbox"
              id="debug-latents"
              checked={Boolean(debugLatents)}
              onChange={(e) => updateParam("debug_latents", e.target.checked)}
              className="w-4 h-4 text-blue-600 bg-gray-700 border-gray-600 rounded focus:ring-blue-500"
            />
            <label htmlFor="debug-latents" className="text-sm text-gray-400">
              Save debug latents during training
            </label>
          </div>

          {/* Debug Latents Every (only shown if enabled) */}
          {debugLatents && (
            <div>
              <label className="block text-sm text-gray-400 mb-1.5">Save Debug Latents Every (steps)</label>
              <input
                type="number"
                min="0"
                value={debugLatentsEvery ?? ""}
                disabled={debugLatentsEvery === undefined}
                onChange={(e) => updateParam("debug_latents_every", e.target.value === '' ? (undefined as any) : parseInt(e.target.value))} onBlur={(e) => { if (e.target.value === '' || isNaN(parseInt(e.target.value))) updateParam("debug_latents_every", schemaTrainingDefaults?.debug_latents_every); }}
                className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded text-sm focus:outline-none focus:border-blue-500"
                placeholder="e.g., 50"
              />
              <p className="text-xs text-gray-500 mt-1">
                Saves noisy latents, predicted latents, and timestep info to debug/ folder for debugging training issues
              </p>
              <label className="block text-sm text-gray-400 mb-1.5 mt-3">Keep All Debug Folders Within (steps, 0 = keep all)</label>
              <input
                type="number"
                min="0"
                value={debugLatentsKeepRecent}
                onChange={(e) => updateParam("debug_latents_keep_recent_steps", Math.max(0, parseInt(e.target.value) || 0))}
                className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded text-sm focus:outline-none focus:border-blue-500"
                placeholder="e.g., 5000"
              />
              <p className="text-xs text-gray-500 mt-1">
                Older folders are thinned when a new one is written: every N/5 steps back to 10N, then every 2N steps.
              </p>
            </div>
          )}
          {debugLatents && (isQwenImage21Model || isMingImageModel || isMossImageModel || isAnimaModel(baseModelPath)) && (
            <div>
              <label className="block text-sm text-gray-400 mb-1.5">{isMossImageModel ? "MOSS" : isMingImageModel ? "Ming" : isAnimaModel(baseModelPath) ? "Anima" : "Qwen"} Debug Comparison</label>
              <select
                value={params.qwen_debug_latent_view ?? DEFAULT_PARAMS.qwen_debug_latent_view}
                onChange={(e) => updateParam("qwen_debug_latent_view", e.target.value as "latent" | "pixel")}
                className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded text-sm"
              >
                <option value="latent">Latent channels (no VAE decode)</option>
                <option value="pixel">Decoded pixels (target / noisy / predicted)</option>
              </select>
              <p className="text-xs text-gray-500 mt-1">Pixel previews decode after backward and briefly stage the VAE on the training device.</p>
            </div>
          )}
        </div>

        {/* Parameter Change Tracking */}
        <div className="border border-gray-700 rounded p-4 space-y-3">
          <h3 className="text-sm font-medium text-gray-300 mb-3">Parameter Change Tracking</h3>

          <div className="flex items-center space-x-3">
            <input
              type="checkbox"
              id="param-tracking"
              checked={Boolean(paramTracking)}
              disabled={paramTracking === undefined}
              onChange={(e) => updateParam("param_tracking", e.target.checked)}
              className="w-4 h-4 text-blue-600 bg-gray-700 border-gray-600 rounded focus:ring-blue-500"
            />
            <label htmlFor="param-tracking" className="text-sm text-gray-400">
              Track per-component parameter change norms (Update Norm / Cumulative Drift)
            </label>
          </div>
          {isIris3BModel && trainingMethod === "controlnet" && (
            <p className="text-xs text-gray-500">Tracks the Control branch and any trainable decoder. Frozen RGB-base and Vision weights are excluded.</p>
          )}

          {paramTracking && (
            <div>
              <label className="block text-sm text-gray-400 mb-1.5">Tracking Interval ({isMossImageModel ? "optimizer updates" : "steps"})</label>
              <input
                type="number"
                min="1"
                value={paramTrackingInterval ?? ""}
                disabled={paramTrackingInterval === undefined}
                onChange={(e) => updateParam("param_tracking_interval", e.target.value === '' ? (undefined as any) : parseInt(e.target.value))}
                onBlur={(e) => { if (e.target.value === '' || isNaN(parseInt(e.target.value))) updateParam("param_tracking_interval", schemaTrainingDefaults?.param_tracking_interval); }}
                className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded text-sm focus:outline-none focus:border-blue-500"
                placeholder="e.g., 100"
              />
              <p className="text-xs text-gray-500 mt-1">
                {"Computes ||θ_t - θ_{t-K}||_F (update norm) and ||θ_t - θ_0||_F / ||θ_0||_F (cumulative drift) per component on CPU"}
                {isMossImageModel && <> MOSS measures optimizer-owned parameters every N successful updates. DiT, Control and REPA use the UNet chart; Qwen uses TE1. FP16 snapshots are approximate and restart on resume; ReLoRA tracks its live factors.</>}
              </p>
            </div>
          )}
        </div>

        {/* Bucketing Options */}
        <div className="border border-gray-700 rounded p-4 space-y-3">
          <h3 className="text-sm font-medium text-gray-300 mb-3">Training Resolution &amp; Aspect Ratio Bucketing</h3>

          {/* Enable Bucketing Toggle */}
          <div className="flex items-center space-x-3">
            <input
              type="checkbox"
              id="enable-bucketing"
              checked={enableBucketing}
              onChange={(e) => {
                const enabled = e.target.checked;
                updateParam("enable_bucketing", enabled);
                if (!enabled && baseResolutions.length > 1) {
                  updateParam("base_resolutions", [Math.max(...baseResolutions)]);
                }
              }}
              className="w-4 h-4 text-blue-600 bg-gray-700 border-gray-600 rounded focus:ring-blue-500"
            />
            <label htmlFor="enable-bucketing" className="text-sm text-gray-400">
              Enable aspect ratio bucketing
            </label>
          </div>
          <p className="text-xs text-gray-500">
            Allows training on images with different aspect ratios by bucketing them into similar sizes
          </p>

          {/* Base resolutions also bound oversized images when bucketing is off. */}
          <>
              {/* Base Resolutions */}
              <div>
                <label className="block text-sm text-gray-400 mb-1.5">
                  {enableBucketing ? "Base Resolutions" : "Base Resolution"}
                </label>
                <div className="grid grid-cols-3 gap-2">
                  {[
                    [256, 512, 768, 1024],
                    [1280, 1536, 1792, 2048],
                    [2304, 2560, 3072, 4096],
                  ].map((resGroup, groupIdx) => (
                    <div key={groupIdx} className="space-y-2">
                      {resGroup.map(res => (
                        <div key={res} className="flex items-center space-x-2">
                          <input
                            type={enableBucketing ? "checkbox" : "radio"}
                            name={enableBucketing ? undefined : "base-resolution"}
                            id={`res-${res}`}
                            checked={baseResolutions.includes(res)}
                            onChange={(e) => {
                              if (!enableBucketing) {
                                updateParam("base_resolutions", [res]);
                              } else if (e.target.checked) {
                                updateParam("base_resolutions", [...baseResolutions, res].sort((a, b) => a - b));
                              } else {
                                // Prevent unchecking the last resolution
                                if (baseResolutions.length > 1) {
                                  updateParam("base_resolutions", baseResolutions.filter(r => r !== res));
                                }
                              }
                            }}
                            disabled={enableBucketing && baseResolutions.length === 1 && baseResolutions.includes(res)}
                            className="w-4 h-4"
                          />
                          <label htmlFor={`res-${res}`} className="text-sm text-gray-300 cursor-pointer">
                            {res}
                          </label>
                        </div>
                      ))}
                    </div>
                  ))}
                </div>
                <p className="text-xs text-gray-500 mt-2">
                  Selected: {baseResolutions.length > 0 ? baseResolutions.join(", ") : "None"}
                </p>
                <p className="text-xs text-gray-500 mt-1">
                  {enableBucketing
                    ? "Each image is assigned to a resolution bucket according to the mode below."
                    : "Oversized images are fitted into this resolution area while smaller images keep their source size."}
                </p>
              </div>

              {curriculumSettings && (<div className="border-t border-gray-700 pt-3 space-y-3">
                <label className="flex items-center space-x-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={curriculumSettings.res_curriculum_enable}
                    onChange={(e) => updateParam("res_curriculum_enable", e.target.checked)}
                    className="w-4 h-4 text-blue-600 bg-gray-700 border-gray-600 rounded"
                  />
                  <span className="text-sm text-gray-300">Lower-resolution warmup</span>
                </label>
                <p className="text-xs text-gray-500">
                  Starts below the selected base resolutions, then switches to them at an
                  epoch boundary. {isIris3BModel && "Iris counts priority repeats and MNT passes; epoch crops take precedence over resolution warmup."} This reduces early-step attention cost. {isMossImageModel && "MOSS epoch crops count actual warmup batches, including priority repetition or concept exposures and replay, before switching grids. Concept ordering also supports regular bucketing or area fitting without epoch crops."}
                </p>
                {curriculumSettings.res_curriculum_enable && (
                  <div className="grid grid-cols-2 gap-3">
                    <div>
                      <label className="block text-xs text-gray-400 mb-1">Warmup steps</label>
                      <NumberInput
                        min={0} step={1}
                        value={curriculumSettings.res_curriculum_warmup_steps}
                        defaultValue={trainingDefaults?.res_curriculum_warmup_steps as number | undefined}
                        placeholder="e.g. 500"
                        onCommit={(v) => updateParam("res_curriculum_warmup_steps", v)}
                        className="w-full px-3 py-2 text-sm"
                      />
                    </div>
                    <div>
                      <label className="block text-xs text-gray-400 mb-1">Linear scale</label>
                      <NumberInput
                        min={0.1} max={0.99} step="any" parse="float"
                        value={curriculumSettings.res_curriculum_warmup_scale}
                        defaultValue={trainingDefaults?.res_curriculum_warmup_scale as number | undefined}
                        onCommit={(v) => updateParam("res_curriculum_warmup_scale", v)}
                        className="w-full px-3 py-2 text-sm"
                      />
                    </div>
                  </div>
                )}
              </div>
              )}

            {/* Bucketing-specific settings */}
            {enableBucketing && (
              <>

              {/* Multi-Resolution Mode (only show if multiple resolutions) */}
              {baseResolutions.length > 1 && (
                <div>
                  <label className="block text-sm text-gray-400 mb-1.5">Multi-Resolution Mode</label>
                  <select
                    value={multiResolutionMode}
                    onChange={(e) => updateParam("multi_resolution_mode", e.target.value as "max" | "random")}
                    className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded text-sm focus:outline-none focus:border-blue-500"
                  >
                    <option value="max">Max (use largest resolution that fits)</option>
                    <option value="random">Random (randomly select resolution)</option>
                  </select>
                  <p className="text-xs text-gray-500 mt-1">
                    Random chooses from the selected resolutions independently for each image.
                    Small datasets may use only one resolution.
                  </p>
                </div>
              )}

              {/* Bucket Strategy */}
              <div>
                <label className="block text-sm text-gray-400 mb-1.5">Bucket Strategy</label>
                <select
                  value={bucketStrategy}
                  onChange={(e) => updateParam("bucket_strategy", e.target.value as "resize" | "crop" | "random_crop")}
                  className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded text-sm focus:outline-none focus:border-blue-500"
                >
                  <option value="resize">Resize (Lanczos)</option>
                  <option value="crop">Center Crop</option>
                  <option value="random_crop">Random Crop</option>
                </select>
                <p className="text-xs text-gray-500 mt-1">
                  How to handle images that don&apos;t fit bucket exactly
                </p>
              </div>

              {/* Shared deterministic image crop planner. */}
              {(isSDXLModel(baseModelPath) || isMossImageModel || isIris3BModel) && cropSettings && (
              <div className="border-t border-gray-700 pt-3">
                <label className="flex items-center space-x-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={cropSettings.crop_augment_enable}
                    onChange={(e) => updateParam("crop_augment_enable", e.target.checked)}
                    className="w-4 h-4 text-blue-600 bg-gray-700 border-gray-600 rounded"
                  />
                  <span className="text-sm text-gray-300">Epoch-dynamic crop augmentation</span>
                </label>
                <p className="text-xs text-gray-500 mt-1">
                  Per (image, epoch), two independent axes decide presentation: crop
                  (full image vs random crop) and bucket size (largest-fitting vs smaller).
                  Re-bucketed each epoch. Forces on-the-fly latent encoding (no latent
                  cache). {isMossImageModel && <>MOSS LoRA/Full/FP32 ReLoRA/Control uses codec/U-Net-aligned buckets. Priority entries and repetition retain the same epoch crop plan. Resolution warmup switches crop grids at complete epoch boundaries. Online injection is not connected.</>}
                </p>

                {cropSettings.crop_augment_enable && (
                  <div className="mt-3 space-y-3 pl-2 border-l-2 border-gray-700">
                    {/* Mix proportions (2x2 axes) */}
                    <div>
                      <label className="block text-sm text-gray-400 mb-1">
                        Full-image probability: {cropSettings.crop_full_image_prob.toFixed(2)}
                      </label>
                      <input
                        type="range" min={0} max={1} step={0.05}
                        value={cropSettings.crop_full_image_prob}
                        onChange={(e) => updateParam("crop_full_image_prob", parseFloat(e.target.value))}
                        className="w-full"
                      />
                      <p className="text-xs text-gray-500">P(full image, minimal crop only); rest are random crops.</p>
                    </div>
                    <div>
                      <label className="block text-sm text-gray-400 mb-1">
                        Max-bucket probability: {cropSettings.crop_max_bucket_prob.toFixed(2)}
                      </label>
                      <input
                        type="range" min={0} max={1} step={0.05}
                        value={cropSettings.crop_max_bucket_prob}
                        onChange={(e) => updateParam("crop_max_bucket_prob", parseFloat(e.target.value))}
                        className="w-full"
                      />
                      <p className="text-xs text-gray-500">P(largest-fitting bucket = least downscale); rest use a smaller bucket.</p>
                    </div>

                    {/* Random-crop controls */}
                    <div className="grid grid-cols-2 gap-3">
                      <div>
                        <label className="block text-sm text-gray-400 mb-1">Min area ratio</label>
                        <NumberInput
                          min={0.01} max={1} step="any" parse="float"
                          value={cropSettings.crop_min_area_ratio}
                          defaultValue={trainingDefaults?.crop_min_area_ratio as number | undefined}
                          onCommit={(v) => updateParam("crop_min_area_ratio", v)}
                          className="w-full px-3 py-2 text-sm"
                        />
                      </div>
                      <div>
                        <label className="block text-sm text-gray-400 mb-1">Min short side (px)</label>
                        <NumberInput
                          min={64} step={64}
                          value={cropSettings.crop_min_short_side_px}
                          defaultValue={trainingDefaults?.crop_min_short_side_px as number | undefined}
                          onCommit={(v) => updateParam("crop_min_short_side_px", v)}
                          className="w-full px-3 py-2 text-sm"
                        />
                      </div>
                    </div>

                    <div className="grid grid-cols-2 gap-3">
                      <div>
                        <label className="block text-sm text-gray-400 mb-1">Crop aspect</label>
                        <select
                          value={cropSettings.crop_aspect_mode}
                          onChange={(e) => updateParam("crop_aspect_mode", e.target.value as "source" | "free")}
                          className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded text-sm"
                        >
                          <option value="source">Source (keep image aspect)</option>
                          <option value="free">Free (any aspect)</option>
                        </select>
                      </div>
                      <div>
                        <label className="block text-sm text-gray-400 mb-1">Crop position</label>
                        <select
                          value={cropSettings.crop_position_mode}
                          onChange={(e) => updateParam("crop_position_mode", e.target.value as "random" | "corner")}
                          className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded text-sm"
                        >
                          <option value="random">Random point</option>
                          <option value="corner">Include a corner</option>
                        </select>
                      </div>
                    </div>

                    {/* Smaller-bucket controls */}
                    <div className="grid grid-cols-2 gap-3">
                      <div>
                        <label className="block text-sm text-gray-400 mb-1">Smaller-bucket mode</label>
                        <select
                          value={cropSettings.crop_smaller_bucket_mode}
                          onChange={(e) => updateParam("crop_smaller_bucket_mode", e.target.value as "base_res" | "scale_range")}
                          className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded text-sm"
                        >
                          <option value="base_res">Smaller base resolution</option>
                          <option value="scale_range">Continuous scale range</option>
                        </select>
                        <p className="text-xs text-gray-500 mt-0.5">base_res needs multiple base_resolutions.</p>
                      </div>
                      <div>
                        <label className="block text-sm text-gray-400 mb-1">Full-image crop position</label>
                        <select
                          value={cropSettings.full_crop_position_mode}
                          onChange={(e) => updateParam("full_crop_position_mode", e.target.value as "center" | "fixed_corner" | "random")}
                          className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded text-sm"
                        >
                          <option value="center">Center</option>
                          <option value="fixed_corner">Fixed corner (top-left)</option>
                          <option value="random">Random per epoch</option>
                        </select>
                      </div>
                    </div>

                    <div className="grid grid-cols-2 gap-3">
                      <div>
                        <label className="block text-sm text-gray-400 mb-1">Smaller scale min</label>
                        <NumberInput
                          min={0.1} max={1} step="any" parse="float"
                          value={cropSettings.crop_smaller_scale_range[0]}
                          defaultValue={(trainingDefaults?.crop_smaller_scale_range as number[] | undefined)?.[0]}
                          onCommit={(v) => updateParam("crop_smaller_scale_range", [v, cropSettings.crop_smaller_scale_range[1]])}
                          className="w-full px-3 py-2 text-sm"
                        />
                      </div>
                      <div>
                        <label className="block text-sm text-gray-400 mb-1">Smaller scale max (≤ 1.0)</label>
                        <NumberInput
                          min={0.1} max={1} step="any" parse="float"
                          value={cropSettings.crop_smaller_scale_range[1]}
                          defaultValue={(trainingDefaults?.crop_smaller_scale_range as number[] | undefined)?.[1]}
                          onCommit={(v) => updateParam("crop_smaller_scale_range", [cropSettings.crop_smaller_scale_range[0], v])}
                          className="w-full px-3 py-2 text-sm"
                        />
                      </div>
                    </div>

                    <div>
                      <label className="block text-sm text-gray-400 mb-1">Plan seed (0 = train seed)</label>
                      <NumberInput
                        min={0} step={1}
                        value={cropSettings.crop_plan_seed}
                        defaultValue={trainingDefaults?.crop_plan_seed as number | undefined}
                        onCommit={(v) => updateParam("crop_plan_seed", v)}
                        className="w-full px-3 py-2 text-sm"
                      />
                    </div>
                    <p className="text-xs text-gray-500">
                      {isIris3BModel ? "Iris uses cropped RGB pixels directly." : isMossImageModel ? "MOSS has no SDXL time_ids; the kohya field does not change its conditioning." : "Micro-conditioning: kohya (original_size = full image)."}
                      Crops are deterministic per (seed, epoch, image) for reproducible resume.
                    </p>
                  </div>
                )}
              </div>
              )}
            </>
            )}
          </>
        </div>
        </div>

        {/* Buttons - Outside grid */}
        <div className="flex flex-col sm:flex-row justify-end gap-2 sm:gap-3 pt-3 sm:pt-4 mt-3 sm:mt-4">
          <button
            type="button"
            onClick={onClose}
            className="px-3 sm:px-4 py-1.5 sm:py-2 bg-gray-700 hover:bg-gray-600 rounded text-xs sm:text-sm transition-colors"
            disabled={loading}
          >
            Cancel
          </button>
          <button
            type="submit"
            className="px-3 sm:px-4 py-1.5 sm:py-2 bg-blue-600 hover:bg-blue-500 rounded text-xs sm:text-sm transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
            disabled={loading || rewiringSaveBlocked || (!!editRunId && restoredEditRunId !== editRunId)}
          >
            {loading ? (editRunId ? "Updating..." : "Creating...") : (editRunId ? "Update Training Run" : "Create Training Run")}
          </button>
        </div>
      </form>

      {/* Save Preset Dialog */}
      {showPresetDialog && (
        <div className="fixed inset-0 bg-black/50 flex items-center justify-center z-50 p-2 sm:p-4">
          <div className="bg-gray-800 border border-gray-700 rounded-lg p-4 sm:p-6 w-full max-w-md">
            <h3 className="text-base sm:text-lg font-semibold mb-3 sm:mb-4">Save Training Preset</h3>
            <div className="space-y-3 sm:space-y-4">
              <div>
                <label className="block text-xs sm:text-sm text-gray-300 mb-1">Preset Name *</label>
                <input
                  type="text"
                  value={presetName}
                  onChange={(e) => setPresetName(e.target.value)}
                  className="w-full px-2.5 sm:px-3 py-1.5 sm:py-2 bg-gray-700 border border-gray-600 rounded text-xs sm:text-sm focus:outline-none focus:border-blue-500"
                  placeholder="e.g., SDXL LoRA Quick"
                />
              </div>
              <div>
                <label className="block text-xs sm:text-sm text-gray-300 mb-1">Description (Optional)</label>
                <textarea
                  value={presetDescription}
                  onChange={(e) => setPresetDescription(e.target.value)}
                  className="w-full px-2.5 sm:px-3 py-1.5 sm:py-2 bg-gray-700 border border-gray-600 rounded text-xs sm:text-sm focus:outline-none focus:border-blue-500"
                  rows={3}
                  placeholder="Describe this preset..."
                />
              </div>
              <div className="flex flex-col sm:flex-row gap-2 justify-end">
                <button
                  type="button"
                  onClick={() => setShowPresetDialog(false)}
                  className="px-3 sm:px-4 py-1.5 sm:py-2 bg-gray-700 hover:bg-gray-600 rounded text-xs sm:text-sm transition-colors"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  onClick={handleSavePreset}
                  className="px-3 sm:px-4 py-1.5 sm:py-2 bg-green-600 hover:bg-green-500 rounded text-xs sm:text-sm transition-colors"
                >
                  Save
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Load Preset Dialog */}
      {showLoadPresetDialog && (
        <div className="fixed inset-0 bg-black/50 flex items-center justify-center z-50 p-2 sm:p-4">
          <div className="bg-gray-800 border border-gray-700 rounded-lg p-4 sm:p-6 w-full max-w-2xl max-h-[80vh] overflow-y-auto">
            <h3 className="text-lg font-semibold mb-4">Load Training Preset</h3>
            {presets.length === 0 ? (
              <p className="text-gray-400 text-sm">No presets saved yet</p>
            ) : (
              <div className="space-y-2">
                {presets.map((preset) => (
                  <div
                    key={preset.id}
                    className="bg-gray-700/50 border border-gray-600 rounded p-3 hover:bg-gray-700 transition-colors"
                  >
                    <div className="flex items-start justify-between">
                      <div className="flex-1">
                        <div className="flex items-center gap-2 mb-1">
                          <h4 className="font-medium">{preset.name}</h4>
                          <span className="text-xs px-2 py-0.5 bg-blue-600 rounded">
                            {preset.training_method === "lora" ? "LoRA" : preset.training_method === "relora" ? "ReLoRA" : preset.training_method === "controlnet" ? "ControlNet" : "Full Finetune"}
                          </span>
                        </div>
                        {preset.description && (
                          <p className="text-sm text-gray-400 mb-2">{preset.description}</p>
                        )}
                        <p className="text-xs text-gray-500">
                          Created: {new Date(preset.created_at).toLocaleString()}
                        </p>
                      </div>
                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          onClick={() => handleLoadPreset(preset)}
                          className="px-3 py-1.5 bg-blue-600 hover:bg-blue-500 rounded text-sm transition-colors"
                        >
                          Load
                        </button>
                        <button
                          type="button"
                          onClick={() => handleDeletePreset(preset.id)}
                          className="p-1.5 bg-red-600 hover:bg-red-500 rounded transition-colors"
                          title="Delete preset"
                        >
                          <Trash2 className="h-4 w-4" />
                        </button>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            )}
            <div className="mt-4 flex justify-end">
              <button
                type="button"
                onClick={() => setShowLoadPresetDialog(false)}
                className="px-4 py-2 bg-gray-700 hover:bg-gray-600 rounded text-sm transition-colors"
              >
                Close
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
