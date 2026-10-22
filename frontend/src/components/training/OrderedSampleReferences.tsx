"use client";

import { useEffect, useRef, useState } from "react";
import { saveTempImage, loadTempImage, deleteTempImageRef } from "@/utils/tempImageStorage";

function Thumbnail({ path }: { path: string }) {
  const [source, setSource] = useState("");
  useEffect(() => {
    let active = true;
    setSource("");
    if (path.startsWith("temp_img://")) {
      void loadTempImage(path).then(value => { if (active) setSource(value); });
    } else setSource(`/api/serve-image?path=${encodeURIComponent(path)}`);
    return () => { active = false; };
  }, [path]);
  return source ? <img src={source} alt="Reference" className="h-12 w-12 rounded object-cover" /> : null;
}

function readImage(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error("Could not read the image"));
    reader.readAsDataURL(file);
  });
}

interface Props {
  label?: string;
  description?: string;
  paths?: string[] | null;
  disabled?: boolean;
  owner?: object;
  onBusyChange?: (busy: boolean, token: symbol) => void;
  onChange: (paths: string[]) => void;
}

export default function OrderedSampleReferences({ label, description, paths, disabled, owner, onBusyChange, onChange }: Props) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const mounted = useRef(true);
  const revision = useRef(0);
  const current = useRef(paths);
  current.current = paths;
  const currentOwner = useRef(owner);
  currentOwner.current = owner;
  const currentChange = useRef(onChange);
  currentChange.current = onChange;
  const currentDisabled = useRef(disabled);
  currentDisabled.current = disabled;
  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; revision.current += 1; };
  }, []);
  const values = paths ?? [];
  const upload = async (files: File[]) => {
    const busyToken = Symbol();
    const snapshot = current.current;
    const ownerSnapshot = currentOwner.current;
    const token = ++revision.current;
    const active = () => mounted.current && token === revision.current && current.current === snapshot &&
      currentOwner.current === ownerSnapshot && !currentDisabled.current;
    const created: string[] = [];
    let committed = false;
    setBusy(true); setError(null); onBusyChange?.(true, busyToken);
    try {
      for (const file of files) {
        const image = await readImage(file);
        if (!active()) throw new Error("Sample images changed during upload. Please retry.");
        const reference = await saveTempImage(image);
        if (!reference.startsWith("temp_img://")) throw new Error("Image upload failed. Please retry.");
        created.push(reference);
      }
      if (!active()) throw new Error("Sample images changed during upload. Please retry.");
      currentChange.current([...(snapshot ?? []), ...created]);
      committed = true;
    } catch (failure) {
      if (mounted.current) setError(failure instanceof Error ? failure.message : "Image upload failed");
    } finally {
      if (!committed) await Promise.allSettled(created.map(path => deleteTempImageRef(path)));
      onBusyChange?.(false, busyToken);
      if (mounted.current && token === revision.current) setBusy(false);
    }
  };
  const move = (index: number, direction: number) => {
    const next = [...values];
    [next[index], next[index + direction]] = [next[index + direction], next[index]];
    onChange(next);
  };
  return <div className="space-y-2 rounded border border-gray-700 p-2">
    <p className="text-xs text-gray-300">{label ?? "Preview reference images"}</p>
    <p className="text-xs text-gray-500">{description ?? "Images are used in the order shown. Diagnostic GT is separate."}</p>
    {values.map((path, index) => <div key={index} className="flex items-center gap-2">
      <Thumbnail path={path} />
      <span className="min-w-0 flex-1 truncate text-xs text-gray-400">{index + 1}. {path.split(/[\\/]/).pop()}</span>
      <button type="button" aria-label={`Move reference ${index + 1} up`} disabled={disabled || busy || index === 0}
        onClick={() => move(index, -1)}>↑</button>
      <button type="button" aria-label={`Move reference ${index + 1} down`} disabled={disabled || busy || index === values.length - 1}
        onClick={() => move(index, 1)}>↓</button>
      <button type="button" disabled={disabled || busy} className="text-xs text-red-400"
        onClick={() => onChange(values.filter((_, position) => position !== index))}>Remove</button>
    </div>)}
    <input type="file" accept="image/*" multiple disabled={disabled || busy}
      onChange={event => {
        const files = Array.from(event.target.files ?? []);
        event.target.value = "";
        if (files.length) void upload(files);
      }} className="w-full text-xs text-gray-400" />
    {busy && <p className="text-xs text-gray-400">Uploading images…</p>}
    {error && <p className="text-xs text-red-400">{error}</p>}
  </div>;
}
