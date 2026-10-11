"use client";

import { useEffect, useRef, useState } from "react";
import { loadTempImage, tempImageDataUrlToFile } from "@/utils/tempImageStorage";

export function useIrisGenerationReferences(storageKey: string) {
  const [paths, setPaths] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setErrorState] = useState<string | null>(null);
  const mounted = useRef(true);
  const errorRef = useRef<string | null>(null);
  const setError = (value: string | null) => { errorRef.current = value; if (mounted.current) setErrorState(value); };
  const revision = useRef(0);
  const uploads = useRef(new Set<symbol>());
  const rebuilding = useRef(false);
  const files = useRef<File[]>([]);
  const refreshBusy = () => { if (mounted.current) setBusy(rebuilding.current || uploads.current.size > 0); };
  const rebuild = async (next: string[], persist: boolean) => {
    const token = ++revision.current;
    rebuilding.current = true; refreshBusy(); setError(null);
    try {
      const rebuilt: File[] = [];
      for (const [index, path] of next.entries()) {
        const data = await loadTempImage(path);
        if (!data) throw new Error(`Reference image ${index + 1} is unavailable. Remove it or upload it again.`);
        rebuilt.push(await tempImageDataUrlToFile(data, `iris-reference-${index + 1}.png`));
      }
      if (!mounted.current || token !== revision.current) return;
      if (persist) localStorage.setItem(storageKey, JSON.stringify(next));
      files.current = rebuilt;
    } catch (failure) {
      if (mounted.current && token === revision.current) {
        files.current = [];
        setError(failure instanceof Error ? failure.message : "Could not load reference images");
      }
    } finally {
      if (token === revision.current) { rebuilding.current = false; refreshBusy(); }
    }
  };
  const change = (next: string[]) => {
    setPaths(next);
    void rebuild(next, true);
  };
  useEffect(() => {
    mounted.current = true;
    try {
      const saved: unknown = JSON.parse(localStorage.getItem(storageKey) ?? "[]");
      if (!Array.isArray(saved) || saved.some(path => typeof path !== "string" || !path.startsWith("temp_img://"))) {
        throw new Error("Saved Iris reference images are invalid. Upload them again.");
      }
      setPaths(saved); void rebuild(saved, false);
    } catch (failure) { setError(failure instanceof Error ? failure.message : "Could not load references"); }
    return () => { mounted.current = false; revision.current += 1; };
  }, [storageKey]);
  return {
    paths, busy, error, change,
    uploadBusy: (active: boolean, token: symbol) => {
      if (active) uploads.current.add(token); else uploads.current.delete(token);
      refreshBusy();
    },
    snapshot: () => rebuilding.current || uploads.current.size > 0 || errorRef.current ? null : [...files.current],
  };
}
