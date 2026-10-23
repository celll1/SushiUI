"use client";

import { useRef, type KeyboardEvent } from "react";

export const MONITOR_TABS = [
  ["metrics", "Metrics"], ["structure", "Structure"], ["schedules", "Schedules"],
  ["checkpoints", "Checkpoints"], ["settings", "Settings"],
] as const;
export type MonitorTab = typeof MONITOR_TABS[number][0];

export default function TrainingMonitorTabs({ value, onChange, prefix }: {
  value: MonitorTab; onChange: (value: MonitorTab) => void; prefix: string;
}) {
  const buttons = useRef<(HTMLButtonElement | null)[]>([]);
  const navigate = (event: KeyboardEvent<HTMLButtonElement>, index: number) => {
    let next: number;
    if (event.key === "ArrowRight") next = (index + 1) % MONITOR_TABS.length;
    else if (event.key === "ArrowLeft") next = (index + MONITOR_TABS.length - 1) % MONITOR_TABS.length;
    else if (event.key === "Home") next = 0;
    else if (event.key === "End") next = MONITOR_TABS.length - 1;
    else return;
    event.preventDefault(); onChange(MONITOR_TABS[next][0]); buttons.current[next]?.focus();
  };
  return <div role="tablist" aria-label="Training monitor views"
    className="sticky top-0 z-10 flex shrink-0 gap-1 lg:static overflow-x-auto border-y border-gray-800 bg-gray-900 px-3">
    {MONITOR_TABS.map(([key, label], index) => <button key={key} type="button" role="tab"
      ref={node => { buttons.current[index] = node; }} id={`${prefix}-tab-${key}`}
      aria-controls={`${prefix}-panel-${key}`} aria-selected={value === key} tabIndex={value === key ? 0 : -1}
      onKeyDown={event => navigate(event, index)} onClick={() => onChange(key)}
      className={`shrink-0 border-b-2 px-3 py-2 text-xs font-medium focus-visible:outline focus-visible:outline-2 focus-visible:outline-sky-400 ${value === key ? "border-sky-400 text-sky-300" : "border-transparent text-gray-400 hover:text-gray-200"}`}>
      {label}
    </button>)}
  </div>;
}
