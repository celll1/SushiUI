"use client";

import { useEffect, useRef, useState } from "react";
import { type AudioEditHistoryResponse, getAudioEditHistory, mediaRequestErrorMessage } from "@/utils/api";

/** GET /images/{id}/audio/edit-history, cached per id while the caller is mounted; null while loading or on failure. */
export function useAudioEditHistory(imageId: number | null | undefined): AudioEditHistoryResponse | null {
  const cache = useRef(new Map<number, AudioEditHistoryResponse>());
  const [state, setState] = useState<{ id: number; history: AudioEditHistoryResponse } | null>(null);

  useEffect(() => {
    if (imageId == null) return;
    const cached = cache.current.get(imageId);
    if (cached) {
      setState({ id: imageId, history: cached });
      return;
    }
    const controller = new AbortController();
    getAudioEditHistory(imageId, controller.signal).then(
      (history) => {
        if (controller.signal.aborted) return;
        cache.current.set(imageId, history);
        setState({ id: imageId, history });
      },
      async (error) => {
        if (controller.signal.aborted) return;
        console.warn(`[AudioPlayer] Edit history for #${imageId} unavailable: ${await mediaRequestErrorMessage(error)}`);
      },
    );
    return () => controller.abort();
  }, [imageId]);

  return state && state.id === imageId ? state.history : null;
}
