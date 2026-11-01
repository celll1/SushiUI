"use client";

import { ImgHTMLAttributes, useCallback, useEffect, useRef, useState } from "react";
import { animaPartitionLayout, containedImageRect, partitionLines } from "@/utils/partitionOverlay";

const preference = "sushiui:partition-lines";
const changed = "sushiui:partition-lines-changed";

function usePartitionLines() {
  const [visible, setVisible] = useState(true);
  useEffect(() => {
    const refresh = () => {
      try { setVisible(localStorage.getItem(preference) !== "off"); } catch { /* Storage may be disabled. */ }
    };
    refresh();
    window.addEventListener(changed, refresh);
    window.addEventListener("storage", refresh);
    return () => {
      window.removeEventListener(changed, refresh);
      window.removeEventListener("storage", refresh);
    };
  }, []);
  return [visible, () => {
    setVisible(!visible);
    try {
      localStorage.setItem(preference, visible ? "off" : "on");
      window.dispatchEvent(new Event(changed));
    } catch { /* The current pane can still toggle without persistence. */ }
  }] as const;
}

/** The parent must be positioned; SVG coordinates follow the contained image. */
export default function PartitionImage({ partition, onLoad, ...props }:
  ImgHTMLAttributes<HTMLImageElement> & { partition?: unknown }) {
  const imageRef = useRef<HTMLImageElement>(null);
  const layout = animaPartitionLayout(partition);
  const [visible, toggle] = usePartitionLines();
  const [rect, setRect] = useState<{ left: number; top: number; width: number; height: number } | null>(null);
  const measure = useCallback(() => {
    const image = imageRef.current;
    const parent = image?.parentElement;
    if (!image || !parent || !image.naturalWidth || !image.naturalHeight) { setRect(null); return; }
    const box = image.getBoundingClientRect(), host = parent.getBoundingClientRect();
    const content = containedImageRect(box.width, box.height, image.naturalWidth, image.naturalHeight);
    const next = { ...content, left: box.left-host.left-parent.clientLeft+parent.scrollLeft+content.left,
      top: box.top-host.top-parent.clientTop+parent.scrollTop+content.top };
    setRect(prev => prev && Object.keys(next).every(key => prev[key as keyof typeof next] === next[key as keyof typeof next]) ? prev : next);
  }, []);
  const hasLayout = layout !== null;
  useEffect(() => {
    if (!hasLayout) return;
    measure();
    const observer = new ResizeObserver(measure);
    const image = imageRef.current;
    if (image) {
      observer.observe(image);
      if (image.parentElement) observer.observe(image.parentElement);
    }
    return () => observer.disconnect();
  }, [props.src, hasLayout, measure]);
  return <>
    <img {...props} ref={imageRef} onLoad={event => { measure(); onLoad?.(event); }} />
    {layout && rect && rect.width > 0 && rect.height > 0 && <>
      {visible && <svg aria-hidden="true" className="absolute pointer-events-none" style={{ ...rect, zIndex: 10 }}
        viewBox={`0 0 ${layout.patch_width} ${layout.patch_height}`} preserveAspectRatio="none">
        {partitionLines(layout).map(([x1, y1, x2, y2], index) => <g key={index}>
          <line {...{ x1, y1, x2, y2 }} stroke="black" strokeWidth="3" strokeDasharray="4 4" strokeOpacity="0.7" vectorEffect="non-scaling-stroke" />
          <line {...{ x1, y1, x2, y2 }} stroke="#67e8f9" strokeWidth="1.5" strokeDasharray="4 4" vectorEffect="non-scaling-stroke" />
        </g>)}
      </svg>}
      <button type="button" data-image-viewer-interactive="true" aria-pressed={visible}
        title="Show or hide partition boundaries" className="absolute z-20 rounded bg-black/70 px-2 py-1 text-xs text-white hover:bg-black/90"
        style={{ left: rect.left+8, top: rect.top+8 }}
        onDoubleClick={event => event.stopPropagation()} onClick={event => { event.stopPropagation(); toggle(); }}>
        Partition lines: {visible ? "On" : "Off"}
      </button>
    </>}
  </>;
}
