"use client";

import { useEffect } from "react";
import { useStartup } from "@/contexts/StartupContext";
import type { QwenPartitionConfig } from "@/utils/api";
import QwenPartitionControls from "./QwenPartitionControls";

type Props = { value?: QwenPartitionConfig | null; onChange: (value: QwenPartitionConfig | undefined) => void;
  width?: number; height?: number };

export default function SDPartitionControls(props: Props) {
  const { modelInfo } = useStartup();
  const supported = modelInfo?.type === "sd15" || modelInfo?.type === "sdxl";
  useEffect(() => {
    if (modelInfo?.type && !supported && props.value) props.onChange(undefined);
  }, [modelInfo?.type, supported, props.value, props.onChange]);
  const stride = modelInfo?.partition_pixel_stride;
  if (!supported || typeof stride !== "number" || stride < 1) return null;
  return <QwenPartitionControls {...props} architecture="sd" pixelStride={stride} />;
}
