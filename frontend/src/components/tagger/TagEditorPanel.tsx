"use client";

import {
  useState,
  useEffect,
  useCallback,
  useRef,
  useMemo,
  KeyboardEvent,
} from "react";
import {
  BrowserImageEntry,
  browserImageUrl,
  browserGetTags,
  browserSaveTags,
  predictSigLIP2Tags,
} from "@/utils/api";
import InputWithTagSuggestions from "@/components/common/InputWithTagSuggestions";
import { useTagSuggestions } from "@/contexts/TagSuggestionsContext";
import { usePanelResize } from "@/hooks/usePanelResize";
import { getSemanticGroup, SEMANTIC_GROUP_NAMES } from "@/utils/semanticGroups";
import {
  TAG_CATEGORY_HEX,
  TAG_EDITOR_CATEGORY_ORDER,
  type TagEditorCategory,
} from "./taggerCategories";

interface TagEditorPanelProps {
  workspaceId: string;
  image: BrowserImageEntry;
  modelLoaded: boolean;
  onPrev: () => void;
  onNext: () => void;
  hasPrev: boolean;
  hasNext: boolean;
  onTagsSaved?: (relPath: string, hasTags: boolean) => void;
  onDirtyChange?: (dirty: boolean) => void;
}

interface ActionEntry {
  type: "add" | "remove";
  tag: string;
  category?: string;
}

const SEMANTIC_SUB_COLOR = "#2d6b47";

interface TagGroupEntry {
  key: string;
  label: string;
  dotColor: string;
  labelColor?: string;
  tags: string[];
  isSubGroup?: boolean;
}

const MAX_ACTION_HISTORY = 5;

export default function TagEditorPanel({
  workspaceId,
  image,
  modelLoaded,
  onPrev,
  onNext,
  hasPrev,
  hasNext,
  onTagsSaved,
  onDirtyChange,
}: TagEditorPanelProps) {
  const [tags, setTags] = useState<string[]>([]);
  const [savedTags, setSavedTags] = useState<string[]>([]);
  const [tagCategories, setTagCategories] = useState<Map<string, string>>(new Map());
  const [inputValue, setInputValue] = useState("");
  const [tagSearch, setTagSearch] = useState("");
  const [dirty, setDirty] = useState(false);
  const [saving, setSaving] = useState(false);
  const [inferring, setInferring] = useState(false);
  const [inferError, setInferError] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [semanticMode, setSemanticMode] = useState(false);
  const [actionHistory, setActionHistory] = useState<ActionEntry[]>([]);
  const [imgLoaded, setImgLoaded] = useState(false);
  const [tagsReady, setTagsReady] = useState(false);

  // Undo/Redo
  const [history, setHistory] = useState<string[][]>([[]]);
  const [historyIdx, setHistoryIdx] = useState(0);

  const tagSuggestionsCtx = useTagSuggestions();

  useEffect(() => onDirtyChange?.(dirty), [dirty, onDirtyChange]);
  useEffect(() => {
    const warnBeforeUnload = (event: BeforeUnloadEvent) => {
      if (!dirty) return;
      event.preventDefault();
    };
    window.addEventListener("beforeunload", warnBeforeUnload);
    return () => window.removeEventListener("beforeunload", warnBeforeUnload);
  }, [dirty]);

  // Resizable split between image and tag editor
  const splitContainerRef = useRef<HTMLDivElement>(null);

  // Auto-focus on mount so keyboard shortcuts work immediately after image navigation
  useEffect(() => {
    splitContainerRef.current?.focus();
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  const [tagPanelWidthPx, setTagPanelWidthPx] = useState<number | null>(null);
  const { onMouseDown: onDividerMouseDown } = usePanelResize({
    containerRef: splitContainerRef,
    direction: "horizontal",
    minPx: 160,
    maxRatio: 0.75,
    onResize: (imagePx) => {
      const el = splitContainerRef.current;
      if (!el) return;
      const total = el.getBoundingClientRect().width;
      setTagPanelWidthPx(Math.max(160, total - imagePx - 6));
    },
  });

  const resolveCategories = useCallback(
    async (tagList: string[]) => {
      if (tagList.length === 0) return;
      try {
        const map = await tagSuggestionsCtx.getCategoriesForTags(tagList);
        setTagCategories(map);
      } catch {
        // category lookup failure is non-fatal
      }
    },
    [tagSuggestionsCtx]
  );

  useEffect(() => {
    setInputValue("");
    setTagSearch("");
    setDirty(false);
    setInferError(null);
    setLoadError(null);
    setSaveError(null);
    setHistory([[]]);
    setHistoryIdx(0);
    setTagCategories(new Map());
    setActionHistory([]);
    setTagsReady(false);
    setImgLoaded(false);

    browserGetTags(workspaceId, image.rel_path)
      .then(({ tags: loaded }) => {
        setTags(loaded);
        setSavedTags(loaded);
        setHistory([loaded]);
        setHistoryIdx(0);
        resolveCategories(loaded);
        setTagsReady(true);
      })
      .catch((e) => {
        setLoadError(String(e));
        setTagsReady(true); // still unblock image on error
      });
  }, [workspaceId, image.rel_path]); // eslint-disable-line react-hooks/exhaustive-deps

  const handleSave = useCallback(async () => {
    if (!dirty || saving) return;
    setSaving(true);
    setSaveError(null);
    try {
      await browserSaveTags(workspaceId, image.rel_path, tags);
      setSavedTags(tags);
      setDirty(false);
      onTagsSaved?.(image.rel_path, tags.length > 0);
    } catch (error) {
      setSaveError(String(error));
    } finally {
      setSaving(false);
    }
  }, [workspaceId, image.rel_path, tags, dirty, saving, onTagsSaved]);

  const handleDiscard = useCallback(() => {
    setTags(savedTags);
    setHistory([savedTags]);
    setHistoryIdx(0);
    setDirty(false);
    setActionHistory([]);
    setSaveError(null);
  }, [savedTags]);

  const pushHistory = useCallback(
    (newTags: string[]) => {
      setHistory((h) => {
        const next = h.slice(0, historyIdx + 1);
        next.push([...newTags]);
        return next.slice(-30);
      });
      setHistoryIdx((i) => Math.min(i + 1, 29));
    },
    [historyIdx]
  );

  const applyTags = useCallback(
    (newTags: string[], pushHist = true) => {
      setTags(newTags);
      setDirty(true);
      if (pushHist) pushHistory(newTags);
    },
    [pushHistory]
  );

  const recordAction = useCallback((entry: ActionEntry) => {
    setActionHistory((prev) => {
      // Don't duplicate the same action at slot 0
      if (prev.length > 0 && prev[0].type === entry.type && prev[0].tag === entry.tag) {
        return prev;
      }
      return [entry, ...prev].slice(0, MAX_ACTION_HISTORY);
    });
  }, []);

  const addTag = useCallback(
    (tag: string, category?: string, suppressHistory = false) => {
      const normalized = tag.trim().replace(/ /g, "_");
      if (!normalized) return;
      if (tags.includes(normalized)) {
        setInputValue("");
        return;
      }
      applyTags([...tags, normalized]);
      if (category) {
        setTagCategories((prev) => {
          const next = new Map(prev);
          next.set(normalized, category);
          return next;
        });
      }
      setInputValue("");
      if (!suppressHistory) recordAction({ type: "add", tag: normalized, category });
    },
    [tags, applyTags, recordAction]
  );

  const removeTag = useCallback(
    (tag: string, suppressHistory = false) => {
      applyTags(tags.filter((t) => t !== tag));
      if (!suppressHistory) recordAction({ type: "remove", tag });
    },
    [tags, applyTags, recordAction]
  );

  const replayAction = useCallback(
    (entry: ActionEntry) => {
      if (entry.type === "add") addTag(entry.tag, entry.category, true);
      else removeTag(entry.tag, true);
    },
    [addTag, removeTag]
  );

  const dismissHistorySlot = useCallback((idx: number) => {
    setActionHistory((prev) => prev.filter((_, i) => i !== idx));
  }, []);

  const undo = useCallback(() => {
    if (historyIdx <= 0) return;
    const newIdx = historyIdx - 1;
    setHistoryIdx(newIdx);
    setTags(history[newIdx]);
    setDirty(true);
  }, [history, historyIdx]);

  const redo = useCallback(() => {
    if (historyIdx >= history.length - 1) return;
    const newIdx = historyIdx + 1;
    setHistoryIdx(newIdx);
    setTags(history[newIdx]);
    setDirty(true);
  }, [history, historyIdx]);

  const handleKeyDown = useCallback(
    (e: KeyboardEvent<HTMLDivElement>) => {
      if (e.ctrlKey || e.metaKey) {
        if (e.key.toLowerCase() === "s") { e.preventDefault(); void handleSave(); }
        else if (e.key === "z") { e.preventDefault(); undo(); }
        else if (e.key === "y") { e.preventDefault(); redo(); }
      } else if (!e.target || (e.target as HTMLElement).tagName !== "INPUT") {
        if (e.key === "ArrowLeft") onPrev();
        else if (e.key === "ArrowRight") onNext();
        else if (e.key === "PageUp" || e.key === "k") { e.preventDefault(); onPrev(); }
        else if (e.key === "PageDown" || e.key === "j") { e.preventDefault(); onNext(); }
        else if (e.key === ".") {
          if (actionHistory.length > 0) { e.preventDefault(); replayAction(actionHistory[0]); }
        } else if (e.key >= "1" && e.key <= "5") {
          const idx = parseInt(e.key, 10) - 1;
          if (idx < actionHistory.length) { e.preventDefault(); replayAction(actionHistory[idx]); }
        }
      }
    },
    [handleSave, undo, redo, onPrev, onNext, actionHistory, replayAction]
  );

  const handleInfer = useCallback(async () => {
    if (!modelLoaded || inferring) return;
    setInferring(true);
    setInferError(null);
    try {
      const imgRes = await fetch(browserImageUrl(workspaceId, image.rel_path, 0));
      const blob = await imgRes.blob();
      const base64 = await new Promise<string>((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () =>
          resolve((reader.result as string).split(",")[1] ?? "");
        reader.onerror = reject;
        reader.readAsDataURL(blob);
      });
      const result = await predictSigLIP2Tags(base64, 0.5);
      const inferred = (result.tags ?? []).map(tag => tag.tag);
      if (tags.length === 0 || confirm(`既存の ${tags.length} タグを上書きしますか？`)) {
        applyTags(inferred);
        resolveCategories(inferred);
      }
    } catch (e) {
      setInferError(String(e));
    } finally {
      setInferring(false);
    }
  }, [workspaceId, modelLoaded, inferring, image.rel_path, tags.length, applyTags, resolveCategories]);

  const groupedTags = useMemo((): TagGroupEntry[] => {
    const search = tagSearch.toLowerCase();
    const filtered = search
      ? tags.filter((t) => t.toLowerCase().includes(search))
      : tags;

    // Collect per-category arrays
    const catMap = new Map<TagEditorCategory, string[]>(
      TAG_EDITOR_CATEGORY_ORDER.map((c) => [c, []])
    );
    for (const tag of filtered) {
      const raw = tagCategories.get(tag) ?? "Unknown";
      const cat: TagEditorCategory = TAG_EDITOR_CATEGORY_ORDER.includes(raw as TagEditorCategory)
        ? (raw as TagEditorCategory)
        : "Unknown";
      catMap.get(cat)!.push(tag);
    }
    for (const arr of catMap.values()) arr.sort();

    const result: TagGroupEntry[] = [];

    for (const cat of TAG_EDITOR_CATEGORY_ORDER) {
      const catTags = catMap.get(cat)!;
      if (catTags.length === 0) continue;
      const color = TAG_CATEGORY_HEX[cat];

      // Semantic sub-grouping applies only to General / Unknown
      if (semanticMode && (cat === "General" || cat === "Unknown")) {
        const subMap = new Map<string, string[]>(
          SEMANTIC_GROUP_NAMES.map((g) => [g, []])
        );
        for (const tag of catTags) {
          subMap.get(getSemanticGroup(tag))!.push(tag);
        }
        for (const subName of SEMANTIC_GROUP_NAMES) {
          const subTags = subMap.get(subName)!;
          if (subTags.length === 0) continue;
          result.push({
            key: `${cat}:${subName}`,
            label: `${cat} › ${subName}`,
            dotColor: SEMANTIC_SUB_COLOR,
            labelColor: "#86efac", // text-green-300 equivalent
            tags: subTags,
            isSubGroup: true,
          });
        }
      } else {
        result.push({
          key: cat,
          label: cat,
          dotColor: color,
          tags: catTags,
        });
      }
    }

    return result;
  }, [tags, tagCategories, tagSearch, semanticMode]);

  const totalGrouped = useMemo(
    () => groupedTags.reduce((s, g) => s + g.tags.length, 0),
    [groupedTags]
  );

  return (
    <div
      ref={splitContainerRef}
      className="flex flex-row h-full min-h-0 outline-none"
      tabIndex={-1}
      onKeyDown={handleKeyDown}
    >
      {/* Left: image + navigation */}
      <div className="flex flex-col min-h-0 flex-1 min-w-0 border-r border-gray-700">
        {/* Navigation */}
        <div className="flex items-center gap-2 px-2 py-1.5 flex-shrink-0 border-b border-gray-700">
          <button
            onClick={onPrev}
            disabled={!hasPrev}
            className="px-2 py-1 text-sm bg-gray-700 hover:bg-gray-600 disabled:opacity-40 rounded"
          >
            ← 前
          </button>
          <span className="text-xs text-gray-400 truncate flex-1 text-center">
            {image.rel_path}
          </span>
          <button
            onClick={onNext}
            disabled={!hasNext}
            className="px-2 py-1 text-sm bg-gray-700 hover:bg-gray-600 disabled:opacity-40 rounded"
          >
            次 →
          </button>
        </div>

        {/* Image — progressive: blur placeholder → 1200px cross-fade */}
        <div className="flex-1 min-h-0 bg-gray-900 overflow-hidden relative">
          {/* Blur placeholder — always rendered, fades out when full image is ready */}
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            src={browserImageUrl(workspaceId, image.rel_path, 160)}
            alt=""
            aria-hidden
            className={`absolute inset-0 object-contain w-full h-full transition-opacity duration-200 ${
              imgLoaded ? "opacity-0 pointer-events-none" : "opacity-100"
            }`}
            style={{ filter: "blur(12px)", transform: "scale(1.08)" }}
          />
          {/* Full image — src set only after tags are ready (tags get network priority) */}
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            src={tagsReady ? browserImageUrl(workspaceId, image.rel_path, 1200) : undefined}
            alt={image.rel_path}
            className={`absolute inset-0 object-contain w-full h-full transition-opacity duration-200 ${
              imgLoaded ? "opacity-100" : "opacity-0"
            }`}
            fetchPriority="high"
            decoding="async"
            onLoad={() => setImgLoaded(true)}
          />
        </div>

        {loadError && (
          <p className="text-red-400 text-xs px-2 pb-1 flex-shrink-0">
            読込エラー: {loadError}
          </p>
        )}
      </div>

      {/* Drag divider */}
      <div
        onMouseDown={onDividerMouseDown}
        className="w-1.5 flex-shrink-0 cursor-col-resize flex items-center justify-center bg-gray-700 hover:bg-blue-600 transition-colors group"
        title="ドラッグして幅を調整"
      >
        <div className="w-0.5 h-8 bg-gray-500 rounded group-hover:bg-blue-300 transition-colors" />
      </div>

      {/* Right: tag editor panel */}
      <div
        className="flex flex-col min-h-0 flex-shrink-0"
        style={
          tagPanelWidthPx !== null
            ? { width: tagPanelWidthPx }
            : { width: "20rem" /* 320px = w-80 */ }
        }
      >
        {/* Action bar */}
        <div className="flex items-center gap-1.5 px-2 py-1.5 flex-shrink-0 border-b border-gray-700 flex-wrap">
          <button
            onClick={handleInfer}
            disabled={!modelLoaded || inferring}
            className="px-3 py-1.5 text-sm bg-blue-600 hover:bg-blue-500 disabled:opacity-40 rounded"
          >
            {inferring ? "推論中..." : "推論"}
          </button>
          <button
            onClick={() => void handleSave()}
            disabled={!dirty || saving}
            className="px-3 py-1.5 text-sm bg-green-700 hover:bg-green-600 disabled:opacity-40 rounded"
            title="Ctrl+S"
          >
            {saving ? "保存中..." : "保存"}
          </button>
          <button
            onClick={handleDiscard}
            disabled={!dirty || saving}
            className="px-2 py-1.5 text-xs bg-gray-700 hover:bg-gray-600 disabled:opacity-40 rounded"
          >
            破棄
          </button>
          <button
            onClick={undo}
            disabled={historyIdx <= 0}
            className="px-2 py-1.5 text-xs bg-gray-700 hover:bg-gray-600 disabled:opacity-40 rounded"
            title="Ctrl+Z"
          >
            元に戻す
          </button>
          <button
            onClick={redo}
            disabled={historyIdx >= history.length - 1}
            className="px-2 py-1.5 text-xs bg-gray-700 hover:bg-gray-600 disabled:opacity-40 rounded"
            title="Ctrl+Y"
          >
            やり直し
          </button>
          <button
            onClick={() => setSemanticMode((v) => !v)}
            className={`px-2 py-1.5 text-xs rounded ${
              semanticMode
                ? "bg-green-700 text-green-100"
                : "bg-gray-700 hover:bg-gray-600 text-gray-300"
            }`}
            title="General/Unknownタグをセマンティックグループに分類"
          >
            意味分類
          </button>
          <span className="ml-auto text-xs text-gray-500">
            {dirty ? "未保存" : `${tags.length} タグ`}
          </span>
        </div>

        {inferError && (
          <p className="text-red-400 text-xs px-2 pt-1 flex-shrink-0">
            推論エラー: {inferError}
          </p>
        )}
        {saveError && (
          <p className="text-red-400 text-xs px-2 pt-1 flex-shrink-0">
            保存エラー: {saveError}
          </p>
        )}

        {/* Action history pills */}
        {actionHistory.length > 0 && (
          <div className="px-2 pt-1.5 flex-shrink-0 flex flex-wrap gap-1">
            {actionHistory.map((entry, idx) => (
              <span
                key={`${entry.type}-${entry.tag}-${idx}`}
                className="inline-flex items-center gap-0.5 rounded text-xs"
                style={{
                  backgroundColor: entry.type === "add" ? "#14532d" : "#450a0a",
                  color: entry.type === "add" ? "#86efac" : "#fca5a5",
                  padding: "2px 6px",
                }}
              >
                <button
                  onClick={() => replayAction(entry)}
                  className="hover:underline"
                  title={`再実行 (${idx === 0 ? "." : idx + 1}キー)`}
                >
                  {entry.type === "add" ? "+" : "−"}{entry.tag}
                </button>
                <button
                  onClick={() => dismissHistorySlot(idx)}
                  className="ml-0.5 opacity-60 hover:opacity-100 text-sm leading-none"
                  title="履歴から削除"
                >
                  ×
                </button>
              </span>
            ))}
          </div>
        )}

        {/* Tag input */}
        <div className="px-2 pt-2 flex-shrink-0">
          <InputWithTagSuggestions
            value={inputValue}
            onChange={setInputValue}
            onTagAdd={(tag, category) => addTag(tag, category)}
            placeholder="タグを追加..."
            showSuggestionsAbove={false}
            className="w-full px-2 py-1.5 text-sm bg-gray-800 border border-gray-600 rounded text-white placeholder-gray-500 focus:outline-none focus:border-blue-500"
          />
        </div>

        {/* Tag search */}
        <div className="px-2 pt-1.5 pb-2 flex-shrink-0">
          <input
            type="text"
            value={tagSearch}
            onChange={(e) => setTagSearch(e.target.value)}
            placeholder="タグを検索..."
            className="w-full px-2 py-1 text-xs bg-gray-800 border border-gray-600 rounded text-white placeholder-gray-500 focus:outline-none focus:border-blue-500"
          />
        </div>

        {/* Category-grouped tags (scrollable) */}
        <div className="flex-1 min-h-0 overflow-y-auto px-2 pb-2">
          {tags.length === 0 ? (
            <span className="text-gray-600 text-sm">タグなし</span>
          ) : totalGrouped === 0 ? (
            <span className="text-gray-600 text-sm">一致なし</span>
          ) : (
            groupedTags.map((group) => (
              <div key={group.key} className={group.isSubGroup ? "mb-2" : "mb-3"}>
                {/* Group header */}
                <div className="flex items-center gap-1.5 mb-1.5">
                  <span
                    className="w-2 h-2 rounded-full flex-shrink-0"
                    style={{ backgroundColor: group.dotColor }}
                  />
                  <span
                    className={`text-xs font-semibold ${group.isSubGroup ? "" : "text-gray-300"}`}
                    style={group.labelColor ? { color: group.labelColor } : undefined}
                  >
                    {group.label}
                  </span>
                  <span className="text-xs text-gray-600">
                    ({group.tags.length})
                  </span>
                </div>
                {/* Tag chips */}
                <div className="flex flex-wrap gap-1.5 pl-4">
                  {group.tags.map((tag) => {
                    const chipColor = TAG_CATEGORY_HEX[
                      tagCategories.get(tag) as TagEditorCategory
                    ] ?? TAG_CATEGORY_HEX.Unknown;
                    return (
                      <span
                        key={tag}
                        className="inline-flex items-center gap-1 px-2.5 py-1 rounded text-sm text-white"
                        style={{
                          backgroundColor: "#374151",
                          borderLeft: `3px solid ${chipColor}`,
                        }}
                      >
                        {tag}
                        <button
                          onClick={() => removeTag(tag)}
                          className="text-gray-400 hover:text-white ml-0.5 text-base leading-none"
                          title="削除"
                        >
                          ×
                        </button>
                      </span>
                    );
                  })}
                </div>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
