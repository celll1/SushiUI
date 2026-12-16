"use client";

import { useEffect, useState } from "react";
import {
  type AudioHarmony,
  analyzeAudioHarmony,
  getAudioHarmony,
  getCachedAudioHarmony,
  mediaRequestErrorMessage,
} from "@/utils/api";
import { harmonyUploadName } from "@/utils/audioHarmonyDisplay";

/** A gallery row, or a clip the page can fetch (object URL or same-origin server URL). */
export type AudioHarmonySource = { imageId: number } | { src: string } | null;

export interface AudioHarmonyState {
  harmony: AudioHarmony | null;
  loading: boolean;
  error: string | null;
}

export interface HarmonyFetchEnv {
  fetch: (input: string, init?: { signal?: AbortSignal }) => Promise<{ ok: boolean; status: number; blob(): Promise<Blob> }>;
  /** Missing outside secure contexts (e.g. a phone on http://192.168.x.x). */
  subtle: Pick<SubtleCrypto, "digest"> | null | undefined;
}

const defaultEnv = (): HarmonyFetchEnv => ({
  fetch: (input, init) => fetch(input, init),
  subtle: globalThis.crypto?.subtle,
});

const hex = (buffer: ArrayBuffer): string =>
  Array.from(new Uint8Array(buffer), (byte) => byte.toString(16).padStart(2, "0")).join("");

/** Reads the clip, asks GET /audio/harmony/{sha256} when the digest can be computed, else (or on a miss) uploads it. */
export async function loadHarmonyFromSrc(src: string, signal: AbortSignal, env: HarmonyFetchEnv = defaultEnv()): Promise<AudioHarmony> {
  const response = await env.fetch(src, { signal });
  if (!response.ok) throw new Error(`The audio could not be read (HTTP ${response.status})`);
  const blob = await response.blob();
  if (env.subtle) {
    let digest: string | null = null;
    try {
      digest = hex(await env.subtle.digest("SHA-256", await blob.arrayBuffer()));
    } catch {
      digest = null;
    }
    if (digest) {
      try {
        const cached = await getCachedAudioHarmony(digest, signal);
        if (cached) return cached;
      } catch (error) {
        if (signal.aborted) throw error;
      }
    }
  }
  return analyzeAudioHarmony(blob, harmonyUploadName(src, blob.type), signal);
}

const MEMO_LIMIT = 16;
const memo = new Map<string, AudioHarmony>();

const remember = (key: string, harmony: AudioHarmony) => {
  memo.delete(key);
  memo.set(key, harmony);
  while (memo.size > MEMO_LIMIT) memo.delete(memo.keys().next().value as string);
};

const IDLE: AudioHarmonyState = { harmony: null, loading: false, error: null };

/** Keys and chords for a gallery row or a fetchable clip; aborts on source change and unmount, results memoised per source. */
export function useAudioHarmony(source: AudioHarmonySource): AudioHarmonyState {
  const imageId = source && "imageId" in source ? source.imageId : null;
  const src = source && "src" in source ? source.src : null;
  const key = imageId != null ? `image:${imageId}` : src ? `src:${src}` : null;
  const [state, setState] = useState<AudioHarmonyState & { key: string | null }>({ ...IDLE, key: null });

  useEffect(() => {
    if (key == null) {
      setState({ ...IDLE, key });
      return;
    }
    const known = memo.get(key);
    if (known) {
      setState({ harmony: known, loading: false, error: null, key });
      return;
    }
    const controller = new AbortController();
    setState({ harmony: null, loading: true, error: null, key });
    const request = imageId != null
      ? getAudioHarmony(imageId, controller.signal)
      : loadHarmonyFromSrc(src as string, controller.signal);
    request.then(
      (harmony) => {
        if (controller.signal.aborted) return;
        remember(key, harmony);
        setState({ harmony, loading: false, error: null, key });
      },
      async (error) => {
        const message = await mediaRequestErrorMessage(error);
        if (!controller.signal.aborted) setState({ harmony: null, loading: false, error: message, key });
      },
    );
    return () => controller.abort();
  }, [key, imageId, src]);

  // The render before the effect runs for a new source must not show the previous source's result.
  if (state.key !== key) {
    const known = key != null ? memo.get(key) : undefined;
    return known ? { harmony: known, loading: false, error: null } : { ...IDLE, loading: key != null };
  }
  return { harmony: state.harmony, loading: state.loading, error: state.error };
}
