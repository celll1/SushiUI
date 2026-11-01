"use client";

import { useEffect } from "react";
import { useStartup } from "@/contexts/StartupContext";
import type { QwenPartitionConfig } from "@/utils/api";
import QwenPartitionControls from "./QwenPartitionControls";

type Props = { value?: QwenPartitionConfig | null; onChange: (value: QwenPartitionConfig | undefined) => void;
  width?: number; height?: number };

export default function AnimaPartitionControls(props: Props) {
  const { modelInfo } = useStartup();
  useEffect(() => {
    if (modelInfo?.type && modelInfo.type !== "anima" && props.value) props.onChange(undefined);
  }, [modelInfo?.type, props.value, props.onChange]);
  const stride = modelInfo?.dit_rewiring_token_stride;
  if (modelInfo?.type !== "anima" || typeof stride !== "number" || stride < 1) return null;
  return <>
    <QwenPartitionControls {...props} architecture="anima" pixelStride={stride} />
    {props.value?.mode && props.value.mode !== "off" && <p className="text-xs text-gray-400">
      Auto replans at each loop size. LoRA is supported; ControlNet, Reference Guide and Style Transfer are unavailable with Anima partitions.
    </p>}
  </>;
}
