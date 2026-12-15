"use client";

import { useEffect, useState } from "react";
import { type AudioAnalysisResponse, getAudioAnalysis, mediaRequestErrorMessage } from "@/utils/api";

export interface AudioAnalysisState {
  analysis: AudioAnalysisResponse | null;
  loading: boolean;
  error: string | null;
}

/** GET /images/{id}/audio/analysis for a gallery item; aborts when the id changes. */
export function useAudioAnalysis(imageId: number | null | undefined): AudioAnalysisState {
  const [state, setState] = useState<AudioAnalysisState>({ analysis: null, loading: false, error: null });
  useEffect(() => {
    if (imageId == null) {
      setState({ analysis: null, loading: false, error: null });
      return;
    }
    const controller = new AbortController();
    setState({ analysis: null, loading: true, error: null });
    getAudioAnalysis(imageId, controller.signal).then(
      (analysis) => {
        if (!controller.signal.aborted) setState({ analysis, loading: false, error: null });
      },
      async (error) => {
        const message = await mediaRequestErrorMessage(error);
        if (!controller.signal.aborted) setState({ analysis: null, loading: false, error: message });
      },
    );
    return () => controller.abort();
  }, [imageId]);
  return state;
}
