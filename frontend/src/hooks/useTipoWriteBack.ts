"use client";

import { useCallback, useEffect, useRef, useState } from "react";

/** The prompt TIPO expanded and the box text it may replace. */
export interface TipoWriteBack {
  source: string;
  textbox: string;
}

/**
 * Writing TIPO's expansion back into the prompt box.
 *
 * TIPO always expands the prompt the user wrote: while the box still shows the last
 * expansion written into it, ``sourceFor`` returns the prompt that expansion came from, so
 * each generation re-expands the original instead of extending the previous result.
 */
export function useTipoWriteBack(storageKey: string) {
  const [enabled, setEnabledState] = useState(false);
  const last = useRef<{ source: string; written: string } | null>(null);

  useEffect(() => {
    try {
      setEnabledState(localStorage.getItem(storageKey) === "1");
    } catch {
      /* per-viewer convenience only */
    }
  }, [storageKey]);

  const setEnabled = useCallback((value: boolean) => {
    setEnabledState(value);
    try {
      localStorage.setItem(storageKey, value ? "1" : "0");
    } catch {
      /* per-viewer convenience only */
    }
  }, [storageKey]);

  const sourceFor = useCallback((prompt: string) =>
    last.current && prompt === last.current.written ? last.current.source : prompt, []);

  const record = useCallback((source: string, written: string) => {
    last.current = { source, written };
  }, []);

  return { enabled, setEnabled, sourceFor, record };
}
