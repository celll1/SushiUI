"use client";

import { useEffect, useRef, type MutableRefObject } from "react";
import {
  queueItemBelongsToPanel,
  type GenerationFailureSnapshot,
  type GenerationPanelId,
  type GenerationProgressSnapshot,
  type QueueItem,
} from "@/contexts/GenerationQueueContext";
import {
  externalDisplayAction, generationKey, selectExternalGeneration, type ExternalGeneration, type ShownExternal,
} from "@/utils/externalGenerations";

interface ProgressSetters {
  setIsGenerating: (value: boolean) => void;
  setProgress: (value: number) => void;
  setTotalSteps: (value: number) => void;
  setProgressMessage: (value: string) => void;
  setPreviewImage: (value: string | null) => void;
}

interface GenerationPanelProgressOptions extends ProgressSetters {
  panel: GenerationPanelId;
  currentItem: QueueItem | null;
  progressSnapshot: GenerationProgressSnapshot | null;
  reportSubProgress: (step: number, subProgress?: number) => void;
  onItemStart: (item: QueueItem) => void;
  isOwnRunRef?: MutableRefObject<boolean>;
  // A generation this tab did not start, shown only while the panel runs no item of its own.
  externalGenerations?: readonly ExternalGeneration[];
  setExternalActive?: (value: boolean) => void;
  // Clears the panel's result for the external preview; returns how to put it back
  // if the external generation ends without publishing a result.
  onExternalStart?: () => (() => void) | void;
  completedRevision?: number;
}

export function initialGenerationTotalSteps(
  item: QueueItem,
  panel: GenerationPanelId,
): number {
  const params = item.params as {
    steps?: number;
    denoising_strength?: number;
    num_inference_steps?: number;
    inference_steps?: number;
  };
  if (item.type === "txt2aud" || item.type === "aud2aud" || item.type === "outpaint_aud") {
    return params.num_inference_steps || params.inference_steps || 8;
  }
  if (item.type === "ref2vid") {
    return params.num_inference_steps || (panel === "img2img" ? 20 : 8);
  }
  if (["txt2vid", "img2vid", "chain_vid", "inpaint_vid", "outpaint_vid"].includes(item.type)) {
    return params.num_inference_steps || 8;
  }
  if (item.type === "txt2img") return params.steps || 20;
  const denoisingStrength = panel === "outpaint"
    ? (params.denoising_strength ?? 1.0)
    : (params.denoising_strength || 0.75);
  return Math.ceil((params.steps || 20) * denoisingStrength);
}

export function useGenerationPanelProgress({
  panel,
  currentItem,
  progressSnapshot,
  reportSubProgress,
  onItemStart,
  isOwnRunRef,
  externalGenerations,
  setExternalActive,
  onExternalStart,
  completedRevision,
  setIsGenerating,
  setProgress,
  setTotalSteps,
  setProgressMessage,
  setPreviewImage,
}: GenerationPanelProgressOptions): void {
  const clearedForItemRef = useRef<string | null>(null);
  const shownExternalRef = useRef<ShownExternal | null>(null);
  const restoreExternalRef = useRef<(() => void) | null>(null);
  // What the previous effect run saw, to tell a result published in this commit.
  const previousRunRef = useRef({ wasOwn: false, revision: completedRevision });
  const onItemStartRef = useRef(onItemStart);
  onItemStartRef.current = onItemStart;
  const onExternalStartRef = useRef(onExternalStart);
  onExternalStartRef.current = onExternalStart;
  const ownsCurrent = queueItemBelongsToPanel(currentItem, panel);
  const external = ownsCurrent || !externalGenerations ? null : selectExternalGeneration(externalGenerations, panel);

  useEffect(() => {
    const previousRun = previousRunRef.current;
    previousRunRef.current = { wasOwn: queueItemBelongsToPanel(currentItem, panel), revision: completedRevision };
    if (!queueItemBelongsToPanel(currentItem, panel)) {
      if (isOwnRunRef) isOwnRunRef.current = false;
      setIsGenerating(false);
      setExternalActive?.(external !== null);
      const key = external ? generationKey(external) : null;
      const action = externalDisplayAction(shownExternalRef.current, key, completedRevision, previousRun);
      if (action === "restore") {
        restoreExternalRef.current?.();
        setPreviewImage(null);
      }
      if (action === "restore" || action === "end") {
        restoreExternalRef.current = null;
        shownExternalRef.current = null;
      } else if (action === "start" || action === "adopt") {
        restoreExternalRef.current = action === "start" ? onExternalStartRef.current?.() || null : null;
        shownExternalRef.current = { key: key!, revision: completedRevision };
        setPreviewImage(null);
      } else if (action === "continue") {
        shownExternalRef.current = { key: key!, revision: shownExternalRef.current!.revision };
        setPreviewImage(null);
      }
      if (!external) return;
      setProgress(external.step ?? 0);
      setTotalSteps(external.totalSteps ?? 0);
      setProgressMessage(external.message);
      reportSubProgress(external.step ?? 0, external.subProgress);
      if (external.previewImage) setPreviewImage(external.previewImage);
      return;
    }
    shownExternalRef.current = null;
    restoreExternalRef.current = null;
    setExternalActive?.(false);
    if (isOwnRunRef) isOwnRunRef.current = true;
    setIsGenerating(true);
    if (clearedForItemRef.current !== currentItem.id) {
      clearedForItemRef.current = currentItem.id;
      onItemStartRef.current(currentItem);
      setProgress(0);
      setProgressMessage("");
      setPreviewImage(null);
      setTotalSteps(initialGenerationTotalSteps(currentItem, panel));
    }
    if (progressSnapshot?.itemId !== currentItem.id) return;
    setProgress(progressSnapshot.step);
    setTotalSteps(progressSnapshot.totalSteps);
    setProgressMessage(progressSnapshot.message);
    reportSubProgress(progressSnapshot.step, progressSnapshot.subProgress);
    if (progressSnapshot.previewImage) {
      setPreviewImage(progressSnapshot.previewImage);
    }
  }, [
    completedRevision,
    currentItem,
    external,
    isOwnRunRef,
    panel,
    progressSnapshot,
    reportSubProgress,
    setExternalActive,
    setIsGenerating,
    setPreviewImage,
    setProgress,
    setProgressMessage,
    setTotalSteps,
  ]);
}

interface RestoreImageOnCancelOptions {
  panel: GenerationPanelId;
  lastFailure: GenerationFailureSnapshot | null;
  previousImageRef: MutableRefObject<string | null>;
  setGeneratedImage: (value: string | null) => void;
  setPreviewImage: (value: string | null) => void;
}

export function useRestoreImageOnCancel({
  panel,
  lastFailure,
  previousImageRef,
  setGeneratedImage,
  setPreviewImage,
}: RestoreImageOnCancelOptions): void {
  const lastFailureRevisionRef = useRef(0);

  useEffect(() => {
    if (!lastFailure || lastFailure.panel !== panel) return;
    if (lastFailure.revision === lastFailureRevisionRef.current) return;
    lastFailureRevisionRef.current = lastFailure.revision;
    if (!lastFailure.cancelled) return;
    if (localStorage.getItem("restore_image_on_cancel") !== "true") return;
    if (previousImageRef.current) {
      setGeneratedImage(previousImageRef.current);
      setPreviewImage(null);
    }
  }, [lastFailure, panel, previousImageRef, setGeneratedImage, setPreviewImage]);
}
