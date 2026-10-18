"use client";

import { useState, useEffect, useRef } from "react";
import {
  createTaggerTrainingRun,
  updateTaggerTrainingRun,
  listDatasets,
  Dataset,
  TaggerTrainingRun,
  TaggerTrainingRunCreateRequest,
  TaggerDatasetConfig,
} from "@/utils/api";
import { useStartup } from "@/contexts/StartupContext";
import NumberInput from "../../common/NumberInput";
import GpuSelect from "../GpuSelect";
import { TAG_CATEGORY_ORDER } from "../../tagger/taggerCategories";

interface TaggerTrainingConfigProps {
  onClose: () => void;
  onRunCreated: (run: TaggerTrainingRun) => void;
  editRun?: TaggerTrainingRun;
}

type ConfigState = Omit<TaggerTrainingRunCreateRequest, "dataset_configs">;

const FOVEA_INPUT_FIELDS = [
  ["fovea_overview_size", "Overview canvas", 1],
  ["fovea_local_size", "Source-local canvas", 1],
  ["fovea_local_views", "Local views per image", 0],
  ["fovea_feature_dim", "Evidence feature width", 1],
  ["fovea_max_source_pixels", "Source pixel cap (larger images skipped)", 1],
  ["fovea_seed", "Sampling / split seed", 0],
  ["fovea_candidate_count", "Router candidates", 1],
  ["fovea_random_count", "Training exploration slots", 0],
  ["fovea_oracle_interval", "Oracle interval (steps)", 1],
  ["fovea_oracle_chunk_size", "Oracle encoder chunk", 1],
  ["fovea_router_weight", "Router loss weight", 0],
] as const;

function configFromDefaults(
  defaults: Record<string, unknown>,
  editRun?: TaggerTrainingRun,
): ConfigState {
  const merged = {
    ...defaults,
    ...(editRun?.config ?? {}),
    run_name: editRun?.run_name ?? "",
    vision_encoder_path: editRun?.vision_encoder_path ?? defaults.vision_encoder_path ?? "",
  } as ConfigState;
  if (editRun?.config.architecture === "foveatag" && editRun.config.fovea_learned_routing === undefined) {
    merged.fovea_learned_routing = false;
  }
  return merged;
}

export default function TaggerTrainingConfig({
  onClose,
  onRunCreated,
  editRun,
}: TaggerTrainingConfigProps) {
  const isEditMode = !!editRun;

  const initialDatasetIds: number[] = isEditMode
    ? ((editRun.dataset_configs as unknown as TaggerDatasetConfig[]) ?? []).map((dc) => dc.dataset_id)
    : [];

  const [config, setConfig] = useState<ConfigState | null>(null);
  const { isBackendReady, taggerTrainingDefaults } = useStartup();
  const initializedForRef = useRef<string | null>(null);

  useEffect(() => {
    if (!taggerTrainingDefaults) return;
    const identity = editRun?.run_id ?? "new";
    if (initializedForRef.current === identity) return;
    initializedForRef.current = identity;
    setConfig(configFromDefaults(taggerTrainingDefaults, editRun));
  }, [taggerTrainingDefaults, editRun]);

  const [selectedDatasetIds, setSelectedDatasetIds] = useState<number[]>(initialDatasetIds);
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const ALL_CATEGORIES = TAG_CATEGORY_ORDER.filter((category) => category !== "Unknown");

  const tagDatasets = datasets.filter((d) => d.has_tags_captions);

  useEffect(() => {
    listDatasets()
      .then((res) => setDatasets(res.datasets || []))
      .catch((loadError: unknown) => {
        setError(loadError instanceof Error ? loadError.message : "データセットを取得できませんでした");
      });
  }, []);

  if (!config) {
    return (
      <div className="flex h-full items-center justify-center text-sm text-gray-400">
        <span>{isBackendReady ? "学習設定を取得できませんでした" : "学習設定を読み込み中…"}</span>
        <button onClick={onClose} className="ml-3 text-blue-400 hover:text-blue-300">閉じる</button>
      </div>
    );
  }

  const handleDatasetToggle = (datasetId: number) => {
    setSelectedDatasetIds((prev) =>
      prev.includes(datasetId)
        ? prev.filter((id) => id !== datasetId)
        : [...prev, datasetId]
    );
  };

  const handleSave = async () => {
    if (!config.run_name.trim()) {
      setError("Run name is required.");
      return;
    }
    if (selectedDatasetIds.length === 0) {
      setError("At least one dataset must be selected.");
      return;
    }
    if (config.architecture === "foveatag" && config.training_method === "lora" && !config.vision_encoder_path.trim()) {
      setError("FoveaTag LoRAにはスクラッチ事前学習済みencoderが必要です。完全スクラッチから始める場合はFull Parameterを選択してください。");
      return;
    }
    setSaving(true);
    setError(null);
    try {
      const datasetConfigs: TaggerDatasetConfig[] = selectedDatasetIds.map((id) => ({
        dataset_id: id,
        caption_types: [],
      }));
      const payload = {
        ...config,
        dataset_configs: datasetConfigs,
        // A disabled collection path contributes weight 0 regardless of the
        // (preserved) UI value, so the backend never selects an inactive path.
        danbooru_query_weight_static: config.danbooru_query_enable ? config.danbooru_query_weight_static : 0,
        danbooru_query_weight_new_tag: config.danbooru_vocab_expand ? config.danbooru_query_weight_new_tag : 0,
        danbooru_query_weight_low_f1: config.danbooru_low_f1_enable ? config.danbooru_query_weight_low_f1 : 0,
        danbooru_query_weight_train_count: config.danbooru_train_count_enable ? config.danbooru_query_weight_train_count : 0,
        danbooru_query_weight_cooc: config.danbooru_cooc_expand_enable ? config.danbooru_query_weight_cooc : 0,
      };
      const run = isEditMode
        ? await updateTaggerTrainingRun(editRun!.run_id, payload)
        : await createTaggerTrainingRun(payload);
      onRunCreated(run);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setError(msg);
    } finally {
      setSaving(false);
    }
  };

  const setField = <K extends keyof ConfigState>(
    key: K,
    value: ConfigState[K]
  ) => setConfig((prev) => prev ? ({ ...prev, [key]: value }) : prev);

  return (
    <div className="flex flex-col h-full">
      <div className="flex items-center justify-between p-4 border-b border-gray-700 flex-shrink-0">
        <h2 className="text-lg font-semibold">{isEditMode ? "Edit Training Run" : "New Tagger Training Run"}</h2>
        <button onClick={onClose} className="text-gray-400 hover:text-white transition-colors">
          <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
          </svg>
        </button>
      </div>

      <div className="flex-1 overflow-y-auto p-4 space-y-6">

        <section>
          <label className="block text-sm font-medium text-gray-300 mb-1">Run Name</label>
          <input
            type="text"
            value={config.run_name}
            onChange={(e) => setField("run_name", e.target.value)}
            placeholder="e.g. siglip2_tagger_v1_20260409"
            className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white placeholder-gray-500 focus:outline-none focus:border-blue-500"
          />
        </section>

        <section>
          <GpuSelect
            value={config.gpu_index ?? null}
            onChange={(v) => setField("gpu_index", v)}
            label="GPU"
          />
        </section>

        <section>
          <label className="block text-sm font-medium text-gray-300 mb-2">Training Method</label>
          <div className="flex gap-3">
            {(["lora", "full"] as const).map((method) => (
              <button
                key={method}
                onClick={() => setConfig((prev) => prev ? ({
                  ...prev, training_method: method,
                  ...(prev.architecture === "foveatag" && method === "full" ? { checkpoint_save_mode: "full" } : {}),
                }) : prev)}
                className={`px-4 py-2 rounded text-sm border transition-colors ${
                  config.training_method === method
                    ? "border-blue-500 bg-blue-600 text-white"
                    : "border-gray-600 bg-gray-800 text-gray-300 hover:bg-gray-700"
                }`}
              >
                {method === "lora" ? "LoRA" : "Full Parameter"}
              </button>
            ))}
          </div>
        </section>

        <section>
          <label className="block text-sm font-medium text-gray-300 mb-2">Architecture</label>
          <select
            value={config.architecture}
            onChange={(e) => setConfig((prev) => prev ? ({
              ...prev, architecture: e.target.value as ConfigState["architecture"],
              vision_encoder_path: "", init_head_from: undefined,
              cls_dim: undefined, hidden_proj_dim: undefined,
              ...(e.target.value === "foveatag" && prev.training_method === "full" ? { checkpoint_save_mode: "full" } : {}),
              ...(e.target.value === "siglip2" && prev.checkpoint_save_mode === "full"
                ? { checkpoint_save_mode: taggerTrainingDefaults?.checkpoint_save_mode as ConfigState["checkpoint_save_mode"] } : {}),
            }) : prev)}
            className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white"
          >
            <option value="siglip2">SigLIP2</option>
            <option value="foveatag">FoveaTag · scratch</option>
          </select>
          <p className="text-xs text-gray-500 mt-1">Architectureを変更すると、別形式の重みを誤用しないようencoderとheadの指定をクリアします。</p>
        </section>

        {config.architecture === "foveatag" && (
          <section>
            <label className="block text-sm font-medium text-gray-300 mb-3">FoveaTag input</label>
            <label className="flex items-center gap-2 text-sm text-gray-300 mb-3">
              <input type="checkbox" checked={!!config.fovea_learned_routing}
                onChange={e => setField("fovea_learned_routing", e.target.checked)} />
              Learned router（既存の非router checkpointとは互換性なし）
            </label>
            <div className="grid grid-cols-2 gap-4">
              {FOVEA_INPUT_FIELDS.map(([key, label, minimum]) => (
                <div key={key}>
                  <label className="block text-xs text-gray-400 mb-1">{label}</label>
                  <NumberInput value={config[key]!} min={minimum} step={key === "fovea_router_weight" ? 0.01 : 1}
                    onCommit={(v) => setField(key, v)}
                    className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white" />
                </div>
              ))}
            </div>
            <p className="text-xs text-gray-500 mt-2">Router有効時は固定正方形overviewから原画像の局所viewを選択します。学習時のみ探索枠を残します。無効時のviewはモデルの選択ではありません。入力・router構造の変更には新しいRunが必要です。</p>
          </section>
        )}

        <section>
          <label className="block text-sm font-medium text-gray-300 mb-1">
            Vision Encoder Path
          </label>
          <input
            type="text"
            value={config.vision_encoder_path}
            onChange={(e) => setField("vision_encoder_path", e.target.value)}
            className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white placeholder-gray-500 focus:outline-none focus:border-blue-500"
          />
          <p className="text-xs text-gray-500 mt-1">
            {config.architecture === "foveatag"
              ? "Local scratch encoder .safetensorsと対応metadataを指定してください。Full Parameterでは空欄ならencoderも新規初期化します。SigLIP2重みは使用しません。"
              : <>Local SigLIP2 encoder / tagger checkpoint, or a HuggingFace repo ID / URL.</>}
          </p>
        </section>

        <section>
          <label className="block text-sm font-medium text-gray-300 mb-1">
            Init Head From <span className="text-gray-500 font-normal">(optional)</span>
          </label>
          <input
            type="text"
            value={config.init_head_from ?? ""}
            onChange={(e) => setField("init_head_from", e.target.value)}
            placeholder={config.architecture === "foveatag" ? "leave empty to initialize a new native head" : "leave empty to zero-initialize head"}
            className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white placeholder-gray-500 focus:outline-none focus:border-blue-500"
          />
          <p className="text-xs text-gray-500 mt-1">
            {config.architecture === "foveatag"
              ? "同じfeature幅のnative FoveaTag checkpointだけを受け付けます。SigLIP2 headの重みは移植しません。"
              : "Path to a tagger checkpoint to inherit head weights from. Rows are copied and expanded (zero-init) or trimmed to match the current vocabulary size."}
          </p>
        </section>

        <section>
          <label className="block text-sm font-medium text-gray-300 mb-2">
            Datasets <span className="text-gray-500">(tags format only)</span>
          </label>
          {datasets.length === 0 ? (
            <p className="text-sm text-gray-500">Loading datasets...</p>
          ) : tagDatasets.length === 0 ? (
            <p className="text-sm text-gray-500">
              No datasets with tags-format captions found. Scan a dataset that has tag captions first.
            </p>
          ) : (
            <div className="flex flex-wrap gap-2">
              {tagDatasets.map((dataset) => {
                const selected = selectedDatasetIds.includes(dataset.id);
                return (
                  <label
                    key={dataset.id}
                    className={`flex items-center gap-2 px-3 py-1.5 rounded border cursor-pointer transition-colors text-sm ${
                      selected
                        ? "border-blue-500 bg-blue-900/30 text-white"
                        : "border-gray-600 bg-gray-800 text-gray-300 hover:bg-gray-700"
                    }`}
                  >
                    <input
                      type="checkbox"
                      checked={selected}
                      onChange={() => handleDatasetToggle(dataset.id)}
                      className="accent-blue-500"
                    />
                    <span className="font-medium">{dataset.name}</span>
                    <span className="text-xs text-gray-400">
                      {dataset.total_items.toLocaleString()} imgs · {dataset.total_tags.toLocaleString()} tagged
                    </span>
                  </label>
                );
              })}
            </div>
          )}

        </section>

        <section>
          <label className="block text-sm font-medium text-gray-300 mb-3">Tag Filtering</label>

          <div className="mb-4">
            <label className="block text-xs text-gray-400 mb-2">
              Excluded Categories
              <span className="text-gray-500 ml-1">(checked categories will NOT be trained)</span>
            </label>
            <div className="flex flex-wrap gap-2">
              {ALL_CATEGORIES.map((cat) => {
                const excluded = (config.excluded_categories as string[]).includes(cat);
                return (
                  <label
                    key={cat}
                    className={`flex items-center gap-1.5 px-2.5 py-1 rounded border cursor-pointer text-xs transition-colors ${
                      excluded
                        ? "border-red-500 bg-red-900/30 text-red-300"
                        : "border-gray-600 bg-gray-800 text-gray-300 hover:bg-gray-700"
                    }`}
                  >
                    <input
                      type="checkbox"
                      checked={excluded}
                      onChange={() => {
                        const curr = (config.excluded_categories as string[]);
                        setField(
                          "excluded_categories" as keyof ConfigState,
                          (excluded ? curr.filter((c) => c !== cat) : [...curr, cat]) as ConfigState[keyof ConfigState]
                        );
                      }}
                      className="accent-red-500"
                    />
                    <span>{cat}</span>
                  </label>
                );
              })}
            </div>
          </div>

          <div>
            <label className="block text-xs text-gray-400 mb-1">
              Ban Tags
              <span className="text-gray-500 ml-1 font-normal">— one per line. Exact tag or wildcard (* matches any string, ? matches one char). e.g. <code className="text-gray-400">some tag</code>, <code className="text-gray-400">prefix_*</code>, <code className="text-gray-400">bad*</code></span>
            </label>
            <textarea
              value={typeof config.ban_tags === "string" ? config.ban_tags : ""}
              onChange={(e) => setField("ban_tags" as keyof ConfigState, e.target.value as ConfigState[keyof ConfigState])}
              placeholder={"some tag\nprefix_*\nbad*\n"}
              rows={4}
              className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white placeholder-gray-600 font-mono focus:outline-none focus:border-blue-500 resize-y"
            />
          </div>

          <div>
            <label className="flex items-center gap-2 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={config.use_tag_aliases ?? false}
                onChange={(e) => setField("use_tag_aliases", e.target.checked)}
                className="w-4 h-4 rounded border-gray-600 bg-gray-800 text-blue-500 focus:ring-0"
              />
              <span className="text-sm text-gray-300">Resolve tag aliases</span>
              <span className="text-xs text-gray-500">(maps deprecated tags to canonical form via tagother/tag_aliases.json)</span>
            </label>
          </div>

          <div>
            <label className="flex items-center gap-2 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={config.vocab_use_gelbooru_categories ?? true}
                onChange={(e) => setField("vocab_use_gelbooru_categories", e.target.checked)}
                className="w-4 h-4 rounded border-gray-600 bg-gray-800 text-blue-500 focus:ring-0"
              />
              <span className="text-sm text-gray-300">Use Gelbooru categories</span>
              <span className="text-xs text-gray-500">(resolves Unknown tag categories via taglist_gel/ when not found in the Danbooru taglist; Danbooru takes precedence)</span>
            </label>
          </div>
          <div>
            <label className="flex items-center gap-2 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={config.save_base_model ?? true}
                onChange={(e) => setField("save_base_model", e.target.checked)}
                className="w-4 h-4 rounded border-gray-600 bg-gray-800 text-blue-500 focus:ring-0"
              />
              <span className="text-sm text-gray-300">Save base model</span>
              <span className="text-xs text-gray-500">(copies base weights into training directory for self-contained checkpoints)</span>
            </label>
          </div>
          <div>
            <label className="block text-sm text-gray-300 mb-1">Quality tag masking</label>
            <select
              value={config.quality_masking_mode ?? "intra_group"}
              onChange={(e) => setField("quality_masking_mode", e.target.value as "intra_group" | "cross_group")}
              className="w-full px-2 py-1 bg-gray-800 border border-gray-600 rounded text-sm text-gray-200 focus:ring-0"
            >
              <option value="intra_group">Intra-group (recommended) — mask siblings within the labelled group</option>
              <option value="cross_group">Cross-group (legacy) — train all non-positive quality tags as negatives</option>
            </select>
            <p className="text-xs text-gray-500 mt-1">
              When a quality tag is present on a sample:
              {" "}<b>intra-group</b> masks siblings (best/high/normal/medium share gradients, low/bad/worst share gradients) so cross-group good-vs-bad is the only signal.
              {" "}<b>cross-group</b> trains every non-positive quality tag as a negative — only correct when intra-group labels are truly mutually exclusive and prevalence-balanced.
            </p>
          </div>
          <div>
            <label className="block text-sm text-gray-300 mb-1">Rescan datasets before training</label>
            <select
              value={
                typeof config.rescan_before_training === "boolean"
                  ? (config.rescan_before_training ? "path" : "off")
                  : (config.rescan_before_training ?? "off")
              }
              onChange={(e) => setField("rescan_before_training", e.target.value as "off" | "path" | "smart" | "force")}
              className="w-full px-2 py-1 bg-gray-800 border border-gray-600 rounded text-sm text-gray-200 focus:ring-0"
            >
              <option value="off">Off — skip pre-flight check</option>
              <option value="path">Path drift only — detect added / missing files</option>
              <option value="smart">Smart — path drift + caption mtime (catches in-place edits)</option>
              <option value="force">Force — always rescan, no drift detection</option>
            </select>
            <p className="text-xs text-gray-500 mt-1">
              When the chosen mode detects drift (or always in &quot;force&quot;), runs a
              full rescan.  Pre-flight walk adds ~5 min per 3M items on NVMe.
            </p>
          </div>
          <div>
            <label className="flex items-center gap-2 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={config.build_lr_matrix_on_start ?? false}
                onChange={(e) => setField("build_lr_matrix_on_start", e.target.checked)}
                className="w-4 h-4 rounded border-gray-600 bg-gray-800 text-blue-500 focus:ring-0"
              />
              <span className="text-sm text-gray-300">Build LR matrix at start</span>
              <span className="text-xs text-gray-500">
                (precomputes co-occurrence statistics for conditional inference; adds ~5-30 min once at training start)
              </span>
            </label>
            {config.build_lr_matrix_on_start && (
              <div className="mt-2 ml-6 grid grid-cols-2 lg:grid-cols-4 gap-3">
                <div>
                  <label className="block text-xs text-gray-400 mb-1">Top anchors</label>
                  <NumberInput
                    min={100}
                    max={97000}
                    value={config.lr_top_anchors ?? 10000}
                    defaultValue={10000}
                    onCommit={(v) => setField("lr_top_anchors", v)}
                    className="w-full bg-gray-800 border border-gray-600 rounded px-2 py-1 text-xs text-white focus:outline-none focus:border-blue-500"
                  />
                </div>
                <div>
                  <label className="block text-xs text-gray-400 mb-1">Top targets / anchor</label>
                  <NumberInput
                    min={10}
                    max={10000}
                    value={config.lr_top_targets ?? 1000}
                    defaultValue={1000}
                    onCommit={(v) => setField("lr_top_targets", v)}
                    className="w-full bg-gray-800 border border-gray-600 rounded px-2 py-1 text-xs text-white focus:outline-none focus:border-blue-500"
                  />
                </div>
                <div>
                  <label className="block text-xs text-gray-400 mb-1">|LR| threshold</label>
                  <NumberInput
                    step="any"
                    min={0}
                    parse="float"
                    value={config.lr_threshold ?? 1.0}
                    defaultValue={1.0}
                    onCommit={(v) => setField("lr_threshold", v)}
                    className="w-full bg-gray-800 border border-gray-600 rounded px-2 py-1 text-xs text-white focus:outline-none focus:border-blue-500"
                  />
                </div>
                <div>
                  <label className="block text-xs text-gray-400 mb-1">Min anchor count</label>
                  <NumberInput
                    min={1}
                    value={config.lr_min_anchor_count ?? 10}
                    defaultValue={10}
                    onCommit={(v) => setField("lr_min_anchor_count", v)}
                    className="w-full bg-gray-800 border border-gray-600 rounded px-2 py-1 text-xs text-white focus:outline-none focus:border-blue-500"
                  />
                </div>
              </div>
            )}
          </div>
        </section>

        {config.training_method === "lora" && (
          <section>
            <label className="block text-sm font-medium text-gray-300 mb-3">LoRA Parameters</label>
            <div className="grid grid-cols-2 gap-4">
              <div>
                <label className="block text-xs text-gray-400 mb-1">Rank</label>
                <NumberInput
                  min={1}
                  max={256}
                  value={config.lora_rank}
                  defaultValue={32}
                  onCommit={(v) => setField("lora_rank", v)}
                  className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
                />
              </div>
              <div>
                <label className="block text-xs text-gray-400 mb-1">Alpha</label>
                <NumberInput
                  min={1}
                  max={256}
                  value={config.lora_alpha}
                  defaultValue={16}
                  onCommit={(v) => setField("lora_alpha", v)}
                  className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
                />
              </div>
            </div>
          </section>
        )}

        {config.training_method === "full" && config.architecture !== "foveatag" && (
          <section>
            <label className="block text-sm font-medium text-gray-300 mb-3">
              Custom Attention Pooling <span className="text-xs text-gray-500">(Full FT only)</span>
            </label>
            <div className="grid grid-cols-2 gap-4">
              <div>
                <label className="block text-xs text-gray-400 mb-1">
                  cls_dim <span className="text-gray-600">(empty = use pooler_output)</span>
                </label>
                <input
                  type="number"
                  min={64}
                  max={4096}
                  placeholder="e.g. 768"
                  value={config.cls_dim ?? ""}
                  onChange={(e) => setField("cls_dim" as keyof ConfigState, e.target.value === "" ? undefined : (parseInt(e.target.value) || undefined) as ConfigState[keyof ConfigState])}
                  className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white placeholder-gray-600 focus:outline-none focus:border-blue-500"
                />
              </div>
              <div>
                <label className="block text-xs text-gray-400 mb-1">
                  hidden_proj_dim <span className="text-gray-600">(empty = proj to cls_dim directly)</span>
                </label>
                <input
                  type="number"
                  min={64}
                  max={8192}
                  placeholder="e.g. 2048"
                  disabled={!config.cls_dim}
                  value={config.hidden_proj_dim ?? ""}
                  onChange={(e) => setField("hidden_proj_dim" as keyof ConfigState, e.target.value === "" ? undefined : (parseInt(e.target.value) || undefined) as ConfigState[keyof ConfigState])}
                  className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white placeholder-gray-600 focus:outline-none focus:border-blue-500 disabled:opacity-40 disabled:cursor-not-allowed"
                />
              </div>
            </div>
          </section>
        )}

        <section>
          <label className="block text-sm font-medium text-gray-300 mb-3">Training Parameters</label>
          <div className="grid grid-cols-2 gap-4">
            <div>
              <label className="block text-xs text-gray-400 mb-1">Learning Rate</label>
              <NumberInput
                step="any"
                min={Number.MIN_VALUE}
                max={1}
                parse="float"
                value={config.learning_rate}
                defaultValue={3e-4}
                onCommit={(v) => setField("learning_rate", v)}
                className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
              />
            </div>
            <div>
              <label className="block text-xs text-gray-400 mb-1">Head LR Multiplier</label>
              <NumberInput
                step="any"
                min={0}
                max={100}
                parse="float"
                value={config.head_lr_multiplier}
                defaultValue={10}
                onCommit={(v) => setField("head_lr_multiplier", v)}
                className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
              />
            </div>
            <div>
              <label className="block text-xs text-gray-400 mb-1">Epochs</label>
              <NumberInput
                min={1}
                max={1000}
                value={config.epochs}
                defaultValue={10}
                onCommit={(v) => setField("epochs", v)}
                className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
              />
            </div>
            <div>
              <label className="block text-xs text-gray-400 mb-1">
                Min Tag Count
              </label>
              <NumberInput
                min={1}
                value={config.vocab_min_count}
                defaultValue={1}
                onCommit={(v) => setField("vocab_min_count", v)}
                className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
              />
            </div>
            <div>
              <label className="block text-xs text-gray-400 mb-1">Batch Size</label>
              <NumberInput
                min={1}
                max={512}
                value={config.batch_size}
                defaultValue={32}
                onCommit={(v) => setField("batch_size", v)}
                className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
              />
            </div>
            <div>
              <label className="block text-xs text-gray-400 mb-1">Num Workers</label>
              <NumberInput
                min={0}
                max={16}
                value={config.num_workers}
                defaultValue={0}
                onCommit={(v) => setField("num_workers", v)}
                className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
              />
            </div>
            <div>
              <label className="block text-xs text-gray-400 mb-1">
                Num Workers Override
                <span className="text-gray-500 ml-1">(0 = force single-process)</span>
              </label>
              <input
                type="number"
                min={0}
                max={16}
                placeholder="not set"
                value={config.num_workers_override ?? ""}
                onChange={(e) => {
                  const v = e.target.value === "" ? null : parseInt(e.target.value);
                  setField("num_workers_override", v);
                }}
                className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
              />
            </div>
            <div className="col-span-2 border border-gray-700 rounded p-2 space-y-2">
              <label className="flex items-center gap-2 cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={config.tag_refresh_enable}
                  onChange={(e) => setField("tag_refresh_enable", e.target.checked)}
                  className="w-4 h-4 rounded accent-blue-500"
                />
                <span className="text-sm text-gray-300">Live tag refresh</span>
                <span className="text-[10px] text-gray-500">
                  学習中のタグ編集を再起動なしで反映（iter速度に影響なし）
                </span>
              </label>
              {config.tag_refresh_enable && (
                <div className="flex items-center gap-2 pl-6">
                  <label className="text-[11px] text-gray-400">Poll interval (s)</label>
                  <NumberInput
                    min={5}
                    max={3600}
                    value={config.tag_refresh_interval_seconds}
                    defaultValue={60}
                    onCommit={(v) => setField("tag_refresh_interval_seconds", v)}
                    className="w-24 bg-gray-800 border border-gray-600 rounded px-2 py-1 text-sm text-white focus:outline-none focus:border-blue-500"
                  />
                </div>
              )}
            </div>
            <div>
              <label className="block text-xs text-gray-400 mb-1">
                Save Every N Steps
                <span className="text-gray-500 ml-1">(0 = disabled)</span>
              </label>
              <NumberInput
                min={0}
                step={100}
                value={config.save_every_n_steps}
                defaultValue={0}
                onCommit={(v) => setField("save_every_n_steps", v)}
                className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
              />
            </div>
            <div>
              <label className="block text-xs text-gray-400 mb-1">
                Save Every N Epochs
                <span className="text-gray-500 ml-1">(0 = disabled)</span>
              </label>
              <NumberInput
                min={0}
                step={1}
                value={config.save_every_n_epochs ?? 0}
                defaultValue={0}
                onCommit={(v) => setField("save_every_n_epochs", v)}
                className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
              />
            </div>
            <div>
              <label className="block text-xs text-gray-400 mb-1">
                Keep Last N Checkpoints
                <span className="text-gray-500 ml-1">(0 = keep all)</span>
              </label>
              <NumberInput
                min={0}
                value={config.keep_last_n_checkpoints}
                defaultValue={0}
                onCommit={(v) => setField("keep_last_n_checkpoints", v)}
                className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
              />
            </div>
            <div>
              <label className="block text-xs text-gray-400 mb-1">
                Checkpoint Save Mode
              </label>
              <select
                value={config.checkpoint_save_mode}
                onChange={(e) => setField("checkpoint_save_mode", e.target.value)}
                className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
              >
                <option value="lora">LoRA only (compact, requires base encoder)</option>
                <option value="merged">Merged full model (standalone, larger file)</option>
                {config.architecture === "foveatag" && <option value="full">Full unmerged resume weights only</option>}
              </select>
              {config.architecture === "foveatag" && <p className="text-xs text-gray-500 mt-1">
                再開用には常に完全な未merge重みとoptimizer等を保存します。LoRA学習時のLoRA / Mergedは別の推論exportファイルです。Full Parameterでは完全な重みを保存します。
              </p>}
            </div>
            <div>
              <label className="block text-xs text-gray-400 mb-1">Warmup Steps</label>
              <NumberInput
                min={0}
                max={10000}
                value={config.warmup_steps}
                defaultValue={0}
                onCommit={(v) => setField("warmup_steps", v)}
                className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
              />
            </div>
            <div>
              <label className="block text-xs text-gray-400 mb-1">Validate Every (epochs)</label>
              <NumberInput
                min={1}
                max={100}
                value={config.validate_every}
                defaultValue={1}
                onCommit={(v) => setField("validate_every", v)}
                className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
              />
            </div>
            <div className="col-span-2">
              <label className="block text-xs text-gray-400 mb-1">Validation Split</label>
              <div className="flex gap-2">
                <select
                  value={config.val_split_mode}
                  onChange={(e) => setField("val_split_mode", e.target.value)}
                  className="bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
                >
                  <option value="percent">Percent (%)</option>
                  <option value="fixed">Fixed (samples)</option>
                </select>
                {config.val_split_mode === "fixed" ? (
                  <NumberInput
                    min={1}
                    step={1}
                    value={config.val_fixed_size ?? 500}
                    defaultValue={500}
                    onCommit={(v) => setField("val_fixed_size", v)}
                    className="flex-1 bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
                    placeholder="500"
                  />
                ) : (
                  <NumberInput
                    min={1}
                    max={50}
                    step={1}
                    value={Math.round((config.val_split ?? 0.05) * 100)}
                    defaultValue={5}
                    onCommit={(v) => setField("val_split", v / 100)}
                    className="flex-1 bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
                    placeholder="5"
                  />
                )}
                <span className="flex items-center text-xs text-gray-500">
                  {config.val_split_mode === "fixed" ? "samples" : "%"}
                </span>
              </div>
            </div>
            <div>
              <label className="block text-xs text-gray-400 mb-1">Training F1 Eval Interval (steps)</label>
              <NumberInput
                min={0}
                step={10}
                value={config.train_f1_eval_every_n_steps ?? 100}
                defaultValue={0}
                onCommit={(v) => setField("train_f1_eval_every_n_steps", v)}
                className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
              />
            </div>
            <div>
              <label className="block text-xs text-gray-400 mb-1">Threshold Search Interval (steps)</label>
              <NumberInput
                min={0}
                step={100}
                value={config.train_f1_threshold_search_every_n_steps ?? 500}
                defaultValue={0}
                onCommit={(v) => setField("train_f1_threshold_search_every_n_steps", v)}
                className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
              />
            </div>
            <div>
              <label className="block text-xs text-gray-400 mb-1">Initial Threshold</label>
              <NumberInput
                min={0}
                max={1}
                step="any"
                parse="float"
                value={config.train_f1_initial_threshold ?? 0.35}
                defaultValue={0.35}
                onCommit={(v) => setField("train_f1_initial_threshold", v)}
                className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
              />
            </div>
            <div>
              <label className="block text-xs text-gray-400 mb-1">Training F1 Buffer (batches)</label>
              <NumberInput
                min={1}
                max={256}
                step={1}
                value={config.train_f1_buffer_batches ?? 16}
                defaultValue={16}
                onCommit={(v) => setField("train_f1_buffer_batches", v)}
                className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
              />
            </div>
          </div>
        </section>

        <section>
          <label className="block text-sm font-medium text-gray-300 mb-2">Optimizer</label>
          <select
            value={config.optimizer}
            onChange={(e) => setField("optimizer", e.target.value)}
            className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
          >
            <option value="adamw">AdamW</option>
            <option value="adamw8bit">AdamW 8-bit</option>
            <option value="lion8bit">Lion 8-bit</option>
          </select>
        </section>

        <section>
          <label className="block text-sm font-medium text-gray-300 mb-2">Mixed Precision</label>
          <select
            value={config.mixed_precision}
            onChange={(e) => setField("mixed_precision", e.target.value)}
            className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
          >
            <option value="bf16">bf16</option>
            <option value="fp16">fp16</option>
            <option value="fp32">fp32 (no AMP)</option>
          </select>
        </section>

        <section>
          <label className="block text-sm font-medium text-gray-300 mb-3">
            Loss Function
          </label>
          <select
            value={config.loss_function}
            onChange={(e) => setField("loss_function", e.target.value)}
            className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
          >
            <option value="asl">ASL (Asymmetric Loss)</option>
            <option value="cs_asl">CS-ASL (Continuous Symmetric ASL)</option>
            <option value="h_cs_asl">H-CS-ASL (Hierarchical CS-ASL)</option>
            <option value="la_s_asl">LA-S-ASL (Logit-Adjusted Symmetric ASL)</option>
            <option value="fw_bbce">FW-BBCE (Fisher-Weighted Balanced BCE)</option>
          </select>
        </section>

        {config.loss_function === "asl" && (
          <section>
            <label className="block text-sm font-medium text-gray-300 mb-3">
              Asymmetric Loss Parameters
            </label>
            <div className="grid grid-cols-2 gap-4">
              <div>
                <label className="block text-xs text-gray-400 mb-1">gamma_neg</label>
                <NumberInput
                  step="any"
                  min={0}
                  max={10}
                  parse="float"
                  value={config.loss_gamma_neg}
                  defaultValue={4}
                  onCommit={(v) => setField("loss_gamma_neg", v)}
                  className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
                />
              </div>
              <div>
                <label className="block text-xs text-gray-400 mb-1">gamma_pos</label>
                <NumberInput
                  step="any"
                  min={0}
                  max={10}
                  parse="float"
                  value={config.loss_gamma_pos}
                  defaultValue={1}
                  onCommit={(v) => setField("loss_gamma_pos", v)}
                  className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
                />
              </div>
              <div>
                <label className="block text-xs text-gray-400 mb-1">clip</label>
                <NumberInput
                  step="any"
                  min={0}
                  max={0.5}
                  parse="float"
                  value={config.loss_clip}
                  defaultValue={0}
                  onCommit={(v) => setField("loss_clip", v)}
                  className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
                />
              </div>
            </div>
          </section>
        )}

        {(["cs_asl", "h_cs_asl", "la_s_asl"] as string[]).includes(config.loss_function ?? "") && (
          <section>
            <label className="block text-sm font-medium text-gray-300 mb-3">
              π-Adjusted Loss Parameters
            </label>
            <div className="grid grid-cols-2 gap-4">
              <div>
                <label className="block text-xs text-gray-400 mb-1">gamma0</label>
                <NumberInput
                  step="any"
                  min={0}
                  max={10}
                  parse="float"
                  value={config.loss_gamma0}
                  defaultValue={4}
                  onCommit={(v) => setField("loss_gamma0", v)}
                  className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
                />
              </div>
              <div>
                <label className="block text-xs text-gray-400 mb-1">m0</label>
                <NumberInput
                  step="any"
                  min={0}
                  max={1}
                  parse="float"
                  value={config.loss_m0}
                  defaultValue={0.2}
                  onCommit={(v) => setField("loss_m0", v)}
                  className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
                />
              </div>
              <div>
                <label className="block text-xs text-gray-400 mb-1">beta</label>
                <NumberInput
                  step="any"
                  min={0}
                  max={10}
                  parse="float"
                  value={config.loss_beta}
                  defaultValue={2}
                  onCommit={(v) => setField("loss_beta", v)}
                  className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
                />
              </div>
              {config.loss_function !== "la_s_asl" && (
                <div>
                  <label className="block text-xs text-gray-400 mb-1">rho</label>
                  <NumberInput
                    step="any"
                    min={0}
                    max={1}
                    parse="float"
                    value={config.loss_rho}
                    defaultValue={0.5}
                    onCommit={(v) => setField("loss_rho", v)}
                    className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
                  />
                </div>
              )}
              <div>
                <label className="block text-xs text-gray-400 mb-1">clip</label>
                <NumberInput
                  step="any"
                  min={0}
                  max={0.5}
                  parse="float"
                  value={config.loss_clip}
                  defaultValue={0}
                  onCommit={(v) => setField("loss_clip", v)}
                  className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
                />
              </div>
            </div>
          </section>
        )}

        {config.loss_function === "h_cs_asl" && (
          <section>
            <label className="block text-sm font-medium text-gray-300 mb-3">
              Label Weighting (H-CS-ASL)
            </label>
            <select
              value={config.loss_label_weight}
              onChange={(e) => setField("loss_label_weight", e.target.value)}
              className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
            >
              <option value="fisher">Fisher information</option>
              <option value="entropy_fisher">Entropy × Fisher</option>
              <option value="effective">Effective number</option>
            </select>
          </section>
        )}

        <section className="space-y-3">
          <label className="flex items-center gap-3 cursor-pointer">
            <input
              type="checkbox"
              checked={config.gradient_checkpointing}
              onChange={(e) => setField("gradient_checkpointing", e.target.checked)}
              className="accent-blue-500"
            />
            <span className="text-sm text-gray-300">Gradient Checkpointing</span>
          </label>
          <label className="flex items-center gap-3 cursor-pointer">
            <input
              type="checkbox"
              checked={config.use_flash_attention}
              onChange={(e) => setField("use_flash_attention", e.target.checked)}
              className="accent-blue-500"
            />
            <span className="text-sm text-gray-300">
              {config.architecture === "foveatag"
                ? "External FlashAttention-2 (global + packed local windows; CUDA bf16/fp16)"
                : "FlashAttention-2 (encoder; requires bf16/fp16)"}
            </span>
          </label>
          <label className="flex items-center gap-3 cursor-pointer">
            <input
              type="checkbox"
              checked={config.save_best_only}
              onChange={(e) => setField("save_best_only", e.target.checked)}
              className="accent-blue-500"
            />
            <span className="text-sm text-gray-300">
              {config.architecture === "foveatag"
                ? "Save Best Only (by F1; latest/stop resume checkpoints retained)"
                : "Save Best Only (by F1)"}
            </span>
          </label>
        </section>

        <section className="space-y-3 border-t border-gray-700 pt-4">
          <h3 className="text-sm font-semibold text-gray-300">Online Danbooru Augmentation</h3>
          <label className="flex items-center gap-3 cursor-pointer">
            <input
              type="checkbox"
              checked={!!config.enable_danbooru_augmentation}
              onChange={(e) => setField("enable_danbooru_augmentation", e.target.checked)}
              className="accent-blue-500"
            />
            <span className="text-sm text-gray-300">Enable Danbooru Augmentation</span>
          </label>

          {config.enable_danbooru_augmentation && (
            <div className="space-y-3 pl-2">
              <div className="p-3 bg-yellow-900/30 border border-yellow-700 rounded text-xs text-yellow-300">
                ⚠ Danbooru API rate limit: minimum 1.4 s between calls. Avoid accessing Danbooru from other
                processes while this is running.
              </div>

              <div className="flex items-center gap-3">
                <label className="text-xs text-gray-400 w-48">Injection interval (base steps)</label>
                <NumberInput
                  min={1}
                  max={64}
                  value={config.danbooru_injection_interval ?? 4}
                  defaultValue={4}
                  onCommit={(v) => setField("danbooru_injection_interval", v)}
                  className="w-24 bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm text-white focus:outline-none focus:border-blue-500"
                />
                <span className="text-xs text-gray-500">
                  Interrupt-batch every N base steps. LR scheduler & global_step do not advance
                  on injection batches (resume-safe).
                </span>
              </div>

              <div className="flex items-center gap-3">
                <label className="text-xs text-gray-400 w-48">Injection batch size ratio</label>
                <NumberInput
                  min={0.1}
                  max={1.0}
                  step="any"
                  parse="float"
                  value={config.danbooru_injection_batch_size_ratio ?? 1.0}
                  defaultValue={1.0}
                  onCommit={(v) => setField("danbooru_injection_batch_size_ratio", v)}
                  className="w-24 bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm text-white focus:outline-none focus:border-blue-500"
                />
                <span className="text-xs text-gray-500">1.0 = full batch (B), 0.5 = B/2.</span>
              </div>

              <div className="flex items-center gap-3">
                <label className="text-xs text-gray-400 w-48">Min post score</label>
                <NumberInput
                  min={0}
                  value={config.danbooru_min_score ?? 0}
                  defaultValue={0}
                  onCommit={(v) => setField("danbooru_min_score", v)}
                  className="w-24 bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm text-white focus:outline-none focus:border-blue-500"
                />
              </div>

              <div className="flex items-center gap-3">
                <label className="text-xs text-gray-400 w-48">Max posts per query</label>
                <NumberInput
                  min={1}
                  max={1000}
                  value={config.danbooru_max_posts_per_query ?? 200}
                  defaultValue={200}
                  onCommit={(v) => setField("danbooru_max_posts_per_query", v)}
                  className="w-24 bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm text-white focus:outline-none focus:border-blue-500"
                />
                <span className="text-xs text-gray-500">
                  Cap on posts fetched per single Danbooru search (page 1). Per <strong>resolved tag</strong>
                  when Query Expand is on (wildcards are expanded at resolution, then each tag is searched
                  individually); per <strong>query string</strong> (whole wildcard) when off. The per-mode
                  &quot;Posts/tag/epoch&quot; caps below are the cumulative per-tag limit across an epoch — effective
                  per-tag ≈ min of the two.
                </span>
              </div>

              <div className="pt-2 border-t border-gray-700 space-y-2">
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={!!config.danbooru_speed_check_enable}
                    onChange={(e) => setField("danbooru_speed_check_enable", e.target.checked)}
                  />
                  <span className="text-sm text-gray-300">Download-speed safety (throttle/ban avoidance)</span>
                </label>
                <p className="text-xs text-gray-500">
                  Pause Danbooru collection when download speed stays degraded (Danbooru often throttles
                  bandwidth before a hard ban). Robust to transient dips — a sustained slow streak is
                  required before pausing. Live speed + manual resume are in the metrics panel.
                </p>
                {config.danbooru_speed_check_enable && (
                  <div className="space-y-2 pl-4">
                    {([
                      ["Degraded below (KB/s)", "danbooru_speed_degraded_kbps", 250],
                      ["Slow streak to trip", "danbooru_speed_min_slow_streak", 8],
                      ["Sustained at least (s)", "danbooru_speed_min_slow_seconds", 90],
                      ["Cooldown (s)", "danbooru_speed_cooldown_seconds", 3600],
                    ] as const).map(([label, key, def]) => (
                      <div key={key} className="flex items-center gap-3">
                        <label className="text-xs text-gray-400 w-48">{label}</label>
                        <NumberInput
                          min={0}
                          value={(config[key] as number) ?? def}
                          defaultValue={def}
                          onCommit={(v) => setField(key, v)}
                          className="w-24 bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm text-white focus:outline-none focus:border-blue-500"
                        />
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div className="flex items-center gap-3">
                <label className="text-xs text-gray-400 w-48">Buffer size (samples)</label>
                <input
                  type="number"
                  min={0}
                  max={512}
                  value={config.danbooru_buffer_size ?? 0}
                  onChange={(e) => {
                    const v = parseInt(e.target.value);
                    setField("danbooru_buffer_size", Number.isFinite(v) && v > 0 ? v : null);
                  }}
                  className="w-24 bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm text-white focus:outline-none focus:border-blue-500"
                />
                <span className="text-xs text-gray-500">0 = auto (2 × batch_size).</span>
              </div>

              <div className="pt-2 border-t border-gray-700">
                <label className="flex items-center gap-3 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={config.danbooru_query_enable ?? true}
                    onChange={(e) => setField("danbooru_query_enable", e.target.checked)}
                    className="w-4 h-4 rounded"
                  />
                  <span className="text-sm text-gray-300">
                    Query mode (collect via the Danbooru queries below; uses the Query weight at the bottom)
                  </span>
                </label>

                {config.danbooru_query_enable && (
                  <div className="pl-6 space-y-2 mt-2">
                    <div>
                      <label className="block text-xs text-gray-400 mb-1">Tag Queries (one per line)</label>
                      <textarea
                        rows={4}
                        value={config.danbooru_tags ?? ""}
                        onChange={(e) => setField("danbooru_tags", e.target.value)}
                        placeholder={"1girl score:>50\n1boy score:>30\nsolo -monochrome score:>20"}
                        className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500 resize-y"
                      />
                      <p className="text-xs text-gray-500 mt-1">
                        Danbooru tag search queries. Space-separated terms are ANDed.
                        Prefix a tag with <code>!</code> or <code>-</code> to exclude
                        (e.g. <code>solo !furry</code>). Use a negative-style query line to
                        collect posts that are deliberately outside your target tag set —
                        this improves robustness against false positives.
                      </p>
                    </div>

                    <label className="flex items-center gap-2 cursor-pointer select-none">
                      <input
                        type="checkbox"
                        checked={!!config.danbooru_query_expand_enable}
                        onChange={(e) => setField("danbooru_query_expand_enable", e.target.checked)}
                        className="w-4 h-4 rounded border-gray-600 bg-gray-800 text-blue-500 focus:ring-0"
                      />
                      <span className="text-sm text-gray-300">Expand vocabulary from queries</span>
                      <span className="text-xs text-gray-500">(resolve query tags/wildcards → add new tags, collect per-tag)</span>
                    </label>

                    {config.danbooru_query_expand_enable && (
                      <div className="pl-6 grid grid-cols-2 gap-2">
                        <div>
                          <label className="block text-xs text-gray-400 mb-1">Min post_count</label>
                          <NumberInput
                            min={0}
                            value={config.danbooru_query_new_tag_min_count ?? 200}
                            defaultValue={200}
                            onCommit={(v) => setField("danbooru_query_new_tag_min_count", v)}
                            className="w-full bg-gray-800 border border-gray-600 rounded px-2 py-1 text-sm text-white focus:outline-none focus:border-blue-500"
                          />
                        </div>
                        <div>
                          <label className="block text-xs text-gray-400 mb-1">Top-K per query (0=∞)</label>
                          <NumberInput
                            min={0}
                            value={config.danbooru_query_resolve_top_k ?? 50}
                            defaultValue={50}
                            onCommit={(v) => setField("danbooru_query_resolve_top_k", v)}
                            className="w-full bg-gray-800 border border-gray-600 rounded px-2 py-1 text-sm text-white focus:outline-none focus:border-blue-500"
                          />
                        </div>
                        <div>
                          <label className="block text-xs text-gray-400 mb-1">Max expanded (run, 0=∞)</label>
                          <NumberInput
                            min={0}
                            value={config.danbooru_query_max_expanded_tags ?? 0}
                            defaultValue={0}
                            onCommit={(v) => setField("danbooru_query_max_expanded_tags", v)}
                            className="w-full bg-gray-800 border border-gray-600 rounded px-2 py-1 text-sm text-white focus:outline-none focus:border-blue-500"
                          />
                        </div>
                        <div>
                          <label className="block text-xs text-gray-400 mb-1">Re-resolve interval (s)</label>
                          <NumberInput
                            min={60}
                            value={config.danbooru_query_resolve_interval ?? 3600}
                            defaultValue={3600}
                            onCommit={(v) => setField("danbooru_query_resolve_interval", v)}
                            className="w-full bg-gray-800 border border-gray-600 rounded px-2 py-1 text-sm text-white focus:outline-none focus:border-blue-500"
                          />
                        </div>
                        <div>
                          <label className="block text-xs text-gray-400 mb-1">Posts/tag/epoch (0=∞)</label>
                          <NumberInput
                            min={0}
                            value={config.danbooru_query_collect_per_epoch ?? 0}
                            defaultValue={0}
                            onCommit={(v) => setField("danbooru_query_collect_per_epoch", v)}
                            className="w-full bg-gray-800 border border-gray-600 rounded px-2 py-1 text-sm text-white focus:outline-none focus:border-blue-500"
                          />
                        </div>
                        <div className="col-span-2 text-xs text-gray-500">
                          Resolved tags are collected PER-TAG within the Query pool (bounded by the Query
                          weight), so a wildcard that resolves to N tags contributes N collection units —
                          not one. Eligible categories: General / Copyright / Character.
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>

              <div className="pt-2 border-t border-gray-700">
                <label className="flex items-center gap-3 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={!!config.danbooru_vocab_expand}
                    onChange={(e) => setField("danbooru_vocab_expand", e.target.checked)}
                    className="w-4 h-4 rounded"
                  />
                  <span className="text-sm text-gray-300">Vocab Expansion (auto-add new Danbooru tags during training)</span>
                </label>

                {config.danbooru_vocab_expand && (
                  <div className="mt-3 space-y-3 pl-7">
                    <div className="flex items-center gap-3">
                      <label className="text-xs text-gray-400 w-48">Min post count</label>
                      <NumberInput
                        min={1}
                        value={config.danbooru_new_tag_min_count ?? 200}
                        defaultValue={200}
                        onCommit={(v) => setField("danbooru_new_tag_min_count", v)}
                        className="w-24 bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm text-white focus:outline-none focus:border-blue-500"
                      />
                    </div>
                    <div className="flex items-center gap-3">
                      <label className="text-xs text-gray-400 w-48">Lookback days</label>
                      <NumberInput
                        min={1}
                        max={365}
                        value={config.danbooru_new_tag_lookback_days ?? 90}
                        defaultValue={90}
                        onCommit={(v) => setField("danbooru_new_tag_lookback_days", v)}
                        className="w-24 bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm text-white focus:outline-none focus:border-blue-500"
                      />
                    </div>
                    <div className="flex items-center gap-3">
                      <label className="text-xs text-gray-400 w-48">Survey interval (sec)</label>
                      <NumberInput
                        min={60}
                        value={config.danbooru_new_tag_survey_interval ?? 3600}
                        defaultValue={3600}
                        onCommit={(v) => setField("danbooru_new_tag_survey_interval", v)}
                        className="w-24 bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm text-white focus:outline-none focus:border-blue-500"
                      />
                    </div>
                    <div className="flex items-center gap-3">
                      <label className="text-xs text-gray-400 w-48">Max dynamic tags</label>
                      <NumberInput
                        min={0}
                        value={config.danbooru_max_dynamic_tags ?? 0}
                        defaultValue={0}
                        onCommit={(v) => setField("danbooru_max_dynamic_tags", v)}
                        className="w-24 bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm text-white focus:outline-none focus:border-blue-500"
                      />
                      <span className="text-xs text-gray-500">
                        LRU cap on the persisted new-tag collection list (0 = unlimited). Evicts the
                        least-recently-collected tag; a regressed tag is re-collected by Low-F1.
                      </span>
                    </div>
                    <div className="flex items-center gap-3">
                      <label className="text-xs text-gray-400 w-48">Posts/tag/epoch (0=∞)</label>
                      <NumberInput
                        min={0}
                        value={config.danbooru_new_tag_collect_per_epoch ?? 0}
                        defaultValue={0}
                        onCommit={(v) => setField("danbooru_new_tag_collect_per_epoch", v)}
                        className="w-24 bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm text-white focus:outline-none focus:border-blue-500"
                      />
                      <span className="text-xs text-gray-500">
                        Per-tag per-epoch collection cap so a high-post_count new tag does not
                        monopolise the injected batches. Reset each epoch.
                      </span>
                    </div>

                    <div className="flex items-start gap-3">
                      <label className="text-xs text-gray-400 w-48 pt-1">Tag categories</label>
                      <div className="flex flex-wrap gap-3">
                        {[
                          { code: 0, label: "General" },
                          { code: 4, label: "Character" },
                          { code: 3, label: "Copyright" },
                          { code: 1, label: "Artist" },
                          { code: 5, label: "Meta" },
                        ].map(({ code, label }) => {
                          const cats = config.danbooru_new_tag_categories ?? [0, 3, 4];
                          const checked = cats.includes(code);
                          return (
                            <label key={code} className="flex items-center gap-1.5 cursor-pointer">
                              <input
                                type="checkbox"
                                checked={checked}
                                onChange={(e) => {
                                  const cur = config.danbooru_new_tag_categories ?? [0, 3, 4];
                                  const next = e.target.checked
                                    ? [...cur, code].sort((a, b) => a - b)
                                    : cur.filter((c) => c !== code);
                                  setField("danbooru_new_tag_categories", next);
                                }}
                                className="w-3.5 h-3.5 rounded accent-blue-500"
                              />
                              <span className="text-xs text-gray-300">{label}</span>
                            </label>
                          );
                        })}
                      </div>
                    </div>

                    {(config.danbooru_new_tag_categories ?? [0, 3, 4]).length > 0 && (
                      <div className="flex items-start gap-3">
                        <label className="text-xs text-gray-400 w-48 pt-1">Per-category min count</label>
                        <div className="flex flex-col gap-2">
                          <p className="text-xs text-gray-500">
                            Override the shared min post count per category (blank = use the shared value).
                            Copyright post counts dwarf individual characters, so a higher copyright bar
                            keeps it from over-dominating the discovered tags.
                          </p>
                          {[
                            { code: 0, label: "General" },
                            { code: 4, label: "Character" },
                            { code: 3, label: "Copyright" },
                            { code: 1, label: "Artist" },
                            { code: 5, label: "Meta" },
                          ]
                            .filter(({ code }) => (config.danbooru_new_tag_categories ?? [0, 3, 4]).includes(code))
                            .map(({ code, label }) => {
                              const map = config.danbooru_new_tag_min_count_by_cat ?? {};
                              return (
                                <div key={code} className="flex items-center gap-3">
                                  <label className="text-xs text-gray-400 w-24">{label}</label>
                                  <input
                                    type="number" min={1}
                                    value={map[String(code)] ?? ""}
                                    placeholder={String(config.danbooru_new_tag_min_count ?? 200)}
                                    onChange={(e) => {
                                      const next: Record<string, number> = { ...(config.danbooru_new_tag_min_count_by_cat ?? {}) };
                                      const v = parseInt(e.target.value);
                                      if (Number.isFinite(v) && v > 0) next[String(code)] = v;
                                      else delete next[String(code)];
                                      setField("danbooru_new_tag_min_count_by_cat", next);
                                    }}
                                    className="w-24 bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm text-white focus:outline-none focus:border-blue-500"
                                  />
                                </div>
                              );
                            })}
                        </div>
                      </div>
                    )}

                    <div className="pt-2 border-t border-gray-700/50">
                      <label className="flex items-center gap-3 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={!!config.danbooru_cooc_expand_enable}
                          onChange={(e) => setField("danbooru_cooc_expand_enable", e.target.checked)}
                          className="w-4 h-4 rounded"
                        />
                        <span className="text-sm text-gray-300">
                          Co-occurrence discovery (add vocab-absent tags seen in collected posts)
                        </span>
                      </label>
                      {config.danbooru_cooc_expand_enable && (
                        <div className="mt-2 ml-7 space-y-2">
                          <p className="text-xs text-gray-500">
                            Adds tags that co-occur in collected posts at least N times, filtered to its own
                            categories below (independent of the surveyor&apos;s). Unlike the surveyor it ignores
                            creation date, so it also catches older tags missing from your vocabulary (e.g. a
                            new character&apos;s copyright — added even if Copyright is off in the surveyor above).
                          </p>
                          <div className="flex items-center gap-3">
                            <label className="text-xs text-gray-400 w-48">Min co-occurrence count</label>
                            <NumberInput
                              min={1}
                              value={config.danbooru_cooc_min_count ?? 50}
                              defaultValue={50}
                              onCommit={(v) => setField("danbooru_cooc_min_count", v)}
                              className="w-24 bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm text-white focus:outline-none focus:border-blue-500"
                            />
                            <span className="text-xs text-gray-500">Times a tag must appear before it is added.</span>
                          </div>
                          <div className="flex items-start gap-3">
                            <label className="text-xs text-gray-400 w-48 pt-1">Categories</label>
                            <div className="flex flex-wrap gap-3">
                              {[
                                { code: 0, label: "General" },
                                { code: 4, label: "Character" },
                                { code: 3, label: "Copyright" },
                                { code: 1, label: "Artist" },
                                { code: 5, label: "Meta" },
                              ].map(({ code, label }) => {
                                const cats = config.danbooru_cooc_categories ?? [0, 3, 4];
                                return (
                                  <label key={code} className="flex items-center gap-1.5 cursor-pointer">
                                    <input
                                      type="checkbox"
                                      checked={cats.includes(code)}
                                      onChange={(e) => {
                                        const cur = config.danbooru_cooc_categories ?? [0, 3, 4];
                                        const next = e.target.checked
                                          ? [...cur, code].sort((a, b) => a - b)
                                          : cur.filter((c) => c !== code);
                                        setField("danbooru_cooc_categories", next);
                                      }}
                                      className="w-3.5 h-3.5 rounded accent-blue-500"
                                    />
                                    <span className="text-xs text-gray-300">{label}</span>
                                  </label>
                                );
                              })}
                            </div>
                          </div>
                          <div className="pt-2 border-t border-gray-700/50 space-y-2">
                            <p className="text-xs text-gray-500">
                              Active collection: keep collecting promoted cooc tags across epochs
                              (order:random, lightly), so they get trained — not just expanded.
                            </p>
                            <div className="flex items-center gap-3">
                              <label className="text-xs text-gray-400 w-48">Active weight</label>
                              <NumberInput
                                min={0} step="any"
                                parse="float"
                                value={config.danbooru_query_weight_cooc ?? 0.1}
                                defaultValue={0.1}
                                onCommit={(v) => setField("danbooru_query_weight_cooc", v)}
                                className="w-24 bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm text-white focus:outline-none focus:border-blue-500"
                              />
                              <span className="text-xs text-gray-500">vs new-tag 1.0. 0 = expand vocab only (no active collection).</span>
                            </div>
                            <div className="flex items-center gap-3">
                              <label className="text-xs text-gray-400 w-48">Collect per epoch (per tag)</label>
                              <NumberInput
                                min={0}
                                value={config.danbooru_cooc_collect_per_epoch ?? 50}
                                defaultValue={50}
                                onCommit={(v) => setField("danbooru_cooc_collect_per_epoch", v)}
                                className="w-24 bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm text-white focus:outline-none focus:border-blue-500"
                              />
                              <span className="text-xs text-gray-500">Balanced quota: max images per cooc tag per epoch.</span>
                            </div>
                            <label className="flex items-center gap-2 cursor-pointer">
                              <input
                                type="checkbox"
                                checked={config.danbooru_cooc_order_random ?? true}
                                onChange={(e) => setField("danbooru_cooc_order_random", e.target.checked)}
                                className="w-3.5 h-3.5 rounded accent-blue-500"
                              />
                              <span className="text-xs text-gray-300">order:random (diverse sampling; weakens spurious companion co-occurrence)</span>
                            </label>
                          </div>
                        </div>
                      )}
                    </div>

                  </div>
                )}
              </div>

              <div className="pt-2 border-t border-gray-700">
                <label className="flex items-center gap-3 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={!!config.danbooru_low_f1_enable}
                    onChange={(e) => setField("danbooru_low_f1_enable", e.target.checked)}
                    className="w-4 h-4 rounded"
                  />
                  <span className="text-sm text-gray-300">
                    Low-F1 Deficiency Collection (collect existing vocab tags with low per-tag F1)
                  </span>
                </label>
                {config.danbooru_low_f1_enable && (
                  <div className="mt-2 ml-7 space-y-2">
                    <p className="text-xs text-gray-500">
                      Requires training F1 metrics enabled. Targets are recomputed at the threshold-search
                      interval; existing vocab tags with a valid F1 below the threshold are collected
                      (untrained tags with no F1 yet are excluded).
                    </p>
                    <div className="flex items-center gap-3">
                      <label className="text-xs text-gray-400 w-48">F1 threshold</label>
                      <NumberInput
                        min={0} max={1} step="any"
                        parse="float"
                        value={config.danbooru_low_f1_threshold ?? 0.5}
                        defaultValue={0.5}
                        onCommit={(v) => setField("danbooru_low_f1_threshold", v)}
                        className="w-24 bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm text-white focus:outline-none focus:border-blue-500"
                      />
                      <span className="text-xs text-gray-500">Tags below this F1 are targeted.</span>
                    </div>
                    <div className="flex items-center gap-3">
                      <label className="text-xs text-gray-400 w-48">Top-K tags</label>
                      <NumberInput
                        min={1} step={1}
                        value={config.danbooru_low_f1_top_k ?? 500}
                        defaultValue={500}
                        onCommit={(v) => setField("danbooru_low_f1_top_k", v)}
                        className="w-24 bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm text-white focus:outline-none focus:border-blue-500"
                      />
                      <span className="text-xs text-gray-500">Max worst-F1 tags to collect.</span>
                    </div>
                    <div className="flex items-center gap-3">
                      <label className="text-xs text-gray-400 w-48">Min Danbooru posts</label>
                      <NumberInput
                        min={1} max={200} step={1}
                        value={config.danbooru_low_f1_min_posts ?? 50}
                        defaultValue={50}
                        onCommit={(v) => setField("danbooru_low_f1_min_posts", v)}
                        className="w-24 bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm text-white focus:outline-none focus:border-blue-500"
                      />
                      <span className="text-xs text-gray-500">Skip tags with fewer page-1 posts than this (≤200).</span>
                    </div>
                    <div className="flex items-center gap-3">
                      <label className="text-xs text-gray-400 w-48">Posts/tag/epoch (0=∞)</label>
                      <NumberInput
                        min={0}
                        value={config.danbooru_low_f1_collect_per_epoch ?? 0}
                        defaultValue={0}
                        onCommit={(v) => setField("danbooru_low_f1_collect_per_epoch", v)}
                        className="w-24 bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm text-white focus:outline-none focus:border-blue-500"
                      />
                      <span className="text-xs text-gray-500">
                        Per-tag per-epoch collection cap so a high-post_count low-F1 tag does not
                        monopolise the injected batches. Reset each epoch.
                      </span>
                    </div>
                  </div>
                )}
              </div>

              <div className="pt-2 border-t border-gray-700">
                <label className="flex items-center gap-3 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={!!config.danbooru_train_count_enable}
                    onChange={(e) => setField("danbooru_train_count_enable", e.target.checked)}
                    className="w-4 h-4 rounded"
                  />
                  <span className="text-sm text-gray-300">
                    Train-count Deficiency Collection (rebalance under-exposed tags by cumulative training count)
                  </span>
                </label>

                {config.danbooru_train_count_enable && (
                  <div className="pl-6 space-y-2 mt-2">
                    <p className="text-xs text-gray-500">
                      Targets tags whose cumulative training-exposure count is well below what their
                      <em> current</em> per-epoch rate implies — i.e. characters/tags added or grown
                      mid-run (e.g. a newly viral character). Genuinely-rare-but-stable tags are excluded
                      (the Low-F1 path covers those). Activates after ≥2 completed epochs. Keeps the
                      per-tag count accumulating even if training-F1 metrics are off.
                    </p>
                    <div className="flex items-center gap-3">
                      <label className="text-xs text-gray-400 w-48">Min deficit ratio</label>
                      <NumberInput
                        min={0} max={1} step="any"
                        parse="float"
                        value={config.danbooru_train_count_min_deficit_ratio ?? 0.3}
                        defaultValue={0.3}
                        onCommit={(v) => setField("danbooru_train_count_min_deficit_ratio", v)}
                        className="w-24 bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm text-white focus:outline-none focus:border-blue-500"
                      />
                      <span className="text-xs text-gray-500">Target tags ≥ this fraction under-exposed (0–1).</span>
                    </div>
                    <div className="flex items-center gap-3">
                      <label className="text-xs text-gray-400 w-48">Top-K targeted</label>
                      <NumberInput
                        min={1}
                        value={config.danbooru_train_count_top_k ?? 500}
                        defaultValue={500}
                        onCommit={(v) => setField("danbooru_train_count_top_k", v)}
                        className="w-24 bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm text-white focus:outline-none focus:border-blue-500"
                      />
                      <span className="text-xs text-gray-500">Cap on number of worst-deficit tags collected.</span>
                    </div>
                    <div className="flex items-center gap-3">
                      <label className="text-xs text-gray-400 w-48">Min exposures/epoch</label>
                      <NumberInput
                        min={1}
                        value={config.danbooru_train_count_min_per_epoch ?? 10}
                        defaultValue={10}
                        onCommit={(v) => setField("danbooru_train_count_min_per_epoch", v)}
                        className="w-24 bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm text-white focus:outline-none focus:border-blue-500"
                      />
                      <span className="text-xs text-gray-500">Noise floor: ignore tags with fewer positives/epoch.</span>
                    </div>
                    <div className="flex items-center gap-3">
                      <label className="text-xs text-gray-400 w-48">Min Danbooru posts</label>
                      <NumberInput
                        min={1} max={200} step={1}
                        value={config.danbooru_train_count_min_posts ?? 50}
                        defaultValue={50}
                        onCommit={(v) => setField("danbooru_train_count_min_posts", v)}
                        className="w-24 bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm text-white focus:outline-none focus:border-blue-500"
                      />
                      <span className="text-xs text-gray-500">Skip tags with fewer page-1 posts than this (≤200).</span>
                    </div>
                    <div className="flex items-center gap-3">
                      <label className="text-xs text-gray-400 w-48">Posts/tag/epoch (0=∞)</label>
                      <NumberInput
                        min={0}
                        value={config.danbooru_train_count_collect_per_epoch ?? 0}
                        defaultValue={0}
                        onCommit={(v) => setField("danbooru_train_count_collect_per_epoch", v)}
                        className="w-24 bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm text-white focus:outline-none focus:border-blue-500"
                      />
                      <span className="text-xs text-gray-500">
                        Per-tag per-epoch collection cap. Reset each epoch.
                      </span>
                    </div>
                  </div>
                )}
              </div>

              <div className="pt-2 border-t border-gray-700 space-y-2">
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={!!config.danbooru_quality_tag_enable}
                    onChange={(e) => setField("danbooru_quality_tag_enable", e.target.checked)}
                  />
                  <span className="text-sm text-gray-300">Add quality tag from Danbooru score</span>
                </label>
                <p className="text-xs text-gray-500">
                  Derive a quality tag from each collected post&apos;s Danbooru score and add it to the
                  label set. It trains only for tiers present in the vocabulary (others are ignored).
                </p>
                {config.danbooru_quality_tag_enable && (
                  <div className="space-y-2 pl-4">
                    <label className="flex items-center gap-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={!!config.danbooru_quality_tag_attach_negative}
                        onChange={(e) => setField("danbooru_quality_tag_attach_negative", e.target.checked)}
                      />
                      <span className="text-xs text-gray-300">Also attach low/worst-quality tiers</span>
                    </label>
                    <div>
                      <label className="block text-xs text-gray-400 mb-1">
                        Thresholds — one &quot;&lt;min_score&gt; &lt;tag&gt;&quot; per line (empty = Animagine XL 3.0 default)
                      </label>
                      <textarea
                        value={config.danbooru_quality_tag_thresholds ?? ""}
                        onChange={(e) => setField("danbooru_quality_tag_thresholds", e.target.value)}
                        rows={4}
                        placeholder={"151 masterpiece\n100 best quality\n75 high quality\n25 medium quality\n0 normal quality\n-5 low quality\n-1000000 worst quality"}
                        className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-xs font-mono text-white focus:outline-none focus:border-blue-500"
                      />
                    </div>
                  </div>
                )}
              </div>

              <div className="pt-2 border-t border-gray-700 space-y-2">
                <div className="text-sm text-gray-300">Collection Path Weights</div>
                <p className="text-xs text-gray-500">
                  Weighted random selection among the enabled collection paths. A path with no
                  available queries is skipped and the remaining weights renormalize. A disabled
                  path (New-tag / Low-F1 unchecked above) is forced to weight 0.
                </p>
                <div className="flex items-center gap-3">
                  <label className="text-xs text-gray-400 w-48">Query weight</label>
                  <NumberInput
                    min={0} step="any"
                    parse="float"
                    disabled={!config.danbooru_query_enable}
                    value={config.danbooru_query_enable ? (config.danbooru_query_weight_static ?? 1.0) : 0}
                    defaultValue={0}
                    onCommit={(v) => setField("danbooru_query_weight_static", v)}
                    className="w-24 bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm text-white focus:outline-none focus:border-blue-500 disabled:opacity-40"
                  />
                  <span className="text-xs text-gray-500">User queries (per-tag when Expand is on, else per-string).</span>
                </div>
                <div className="flex items-center gap-3">
                  <label className="text-xs text-gray-400 w-48">New-tag weight</label>
                  <NumberInput
                    min={0} step="any"
                    parse="float"
                    disabled={!config.danbooru_vocab_expand}
                    value={config.danbooru_vocab_expand ? (config.danbooru_query_weight_new_tag ?? 1.0) : 0}
                    defaultValue={0}
                    onCommit={(v) => setField("danbooru_query_weight_new_tag", v)}
                    className="w-24 bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm text-white focus:outline-none focus:border-blue-500 disabled:opacity-50 disabled:cursor-not-allowed"
                  />
                  <span className="text-xs text-gray-500">Discovered new tags (0 unless Vocab Expansion is enabled).</span>
                </div>
                <div className="flex items-center gap-3">
                  <label className="text-xs text-gray-400 w-48">Low-F1 weight</label>
                  <NumberInput
                    min={0} step="any"
                    parse="float"
                    disabled={!config.danbooru_low_f1_enable}
                    value={config.danbooru_low_f1_enable ? (config.danbooru_query_weight_low_f1 ?? 1.0) : 0}
                    defaultValue={0}
                    onCommit={(v) => setField("danbooru_query_weight_low_f1", v)}
                    className="w-24 bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm text-white focus:outline-none focus:border-blue-500 disabled:opacity-50 disabled:cursor-not-allowed"
                  />
                  <span className="text-xs text-gray-500">Deficiency collection (0 unless Low-F1 is enabled).</span>
                </div>
                <div className="flex items-center gap-3">
                  <label className="text-xs text-gray-400 w-48">Train-count weight</label>
                  <NumberInput
                    min={0} step="any"
                    parse="float"
                    disabled={!config.danbooru_train_count_enable}
                    value={config.danbooru_train_count_enable ? (config.danbooru_query_weight_train_count ?? 1.0) : 0}
                    defaultValue={0}
                    onCommit={(v) => setField("danbooru_query_weight_train_count", v)}
                    className="w-24 bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm text-white focus:outline-none focus:border-blue-500 disabled:opacity-50 disabled:cursor-not-allowed"
                  />
                  <span className="text-xs text-gray-500">Exposure balancing (0 unless Train-count is enabled).</span>
                </div>
              </div>
            </div>
          )}
        </section>

        {error && (
          <div className="p-3 bg-red-900/30 border border-red-700 rounded text-sm text-red-400">
            {error}
          </div>
        )}
      </div>

      <div className="flex-shrink-0 p-4 border-t border-gray-700 flex justify-end gap-3">
        <button
          onClick={onClose}
          className="px-4 py-2 text-sm text-gray-300 hover:text-white transition-colors"
        >
          Cancel
        </button>
        <button
          onClick={handleSave}
          disabled={saving}
          className="px-4 py-2 bg-blue-600 hover:bg-blue-500 disabled:bg-gray-600 disabled:text-gray-400 rounded text-sm transition-colors"
        >
          {saving
            ? (isEditMode ? "Saving..." : "Creating...")
            : (isEditMode ? "Save Changes" : "Create Run")}
        </button>
      </div>
    </div>
  );
}
