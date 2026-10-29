"use client";

import { useEffect, useRef } from "react";

interface PollOptions {
  identity: string | number;
  enabled: boolean;
  intervalMs: number | null;
  immediate?: boolean;
  onError?: (error: unknown) => void;
}

export function useSerialPolling<T>(
  load: (signal: AbortSignal) => Promise<T>,
  apply: (value: T) => void,
  options: PollOptions,
) {
  const latest = useRef({ load, apply, options });
  latest.current = { load, apply, options };
  const { identity, enabled, intervalMs } = options;
  const immediate = options.immediate ?? true;

  useEffect(() => {
    if (!enabled) return;
    let active = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const controller = new AbortController();
    const ownsRequest = () => active && latest.current.options.enabled
      && latest.current.options.identity === identity;
    const tick = async () => {
      try {
        const value = await latest.current.load(controller.signal);
        if (ownsRequest()) latest.current.apply(value);
      } catch (error) {
        if (ownsRequest() && !controller.signal.aborted) latest.current.options.onError?.(error);
      } finally {
        if (ownsRequest() && intervalMs !== null) timer = setTimeout(tick, intervalMs);
      }
    };
    if (immediate) void tick();
    else if (intervalMs !== null) timer = setTimeout(tick, intervalMs);
    return () => { active = false; clearTimeout(timer); controller.abort(); };
  }, [identity, enabled, intervalMs, immediate]);
}
