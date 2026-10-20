"use client";

import Slider from "./Slider";
import NumberInput from "./NumberInput";
import type { OutpaintParams } from "@/utils/api";

type Options=Pick<OutpaintParams,"outpaint_commit_strength"|"outpaint_commit_near"|"outpaint_commit_far"|"outpaint_commit_distance">;

export default function OutpaintCommitControls({value,defaults,supported,disabled,onChange}:{
  value:Options;defaults?:Partial<Options>;supported:boolean;disabled:boolean;onChange:(patch:Partial<Options>)=>void;
}) {
  if(!supported)return null;
  if(!defaults)return <p className="text-xs text-gray-400">Loading commitment defaults…</p>;
  const field=(key:keyof Options,label:string,min:number,max?:number,step=.05)=>{
    const current=value[key]??defaults[key];
    if(typeof current!=="number" || !Number.isFinite(current))return null;
    if(max===undefined)return <label key={key} className="block text-sm text-gray-300">{label}<NumberInput label={label} min={min} step="any" parse="float" value={current} disabled={disabled} onCommit={number=>onChange({[key]:number})} /></label>;
    return <Slider key={key} label={label} min={min} max={max} step={step} value={current} disabled={disabled}
      onChange={event=>onChange({[key]:Number(event.target.value)})} />;
  };
  return <div className="space-y-2">
    <div className="text-sm font-medium text-gray-300">Commitment front (experimental)</div>
    <p className="text-xs text-gray-500">Stabilizes coarse generated structure from the boundary outward using a low-frequency EMA anchor. Strength 0 disables it. MOSS updates the anchor once per new logical step; RePaint revisits and solver substeps reuse it. Distance uses the active packed latent grid.</p>
    {field("outpaint_commit_strength","Commitment Strength (0 = off)",0,1)}
    {field("outpaint_commit_near","Near Progress",0,1)}
    {field("outpaint_commit_far","Far Progress",0,1)}
    {field("outpaint_commit_distance","Distance Cap (latent cells)",1,undefined,1)}
  </div>;
}
