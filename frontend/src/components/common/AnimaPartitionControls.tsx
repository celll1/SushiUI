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
  return <QwenPartitionControls {...props} architecture="anima" pixelStride={stride} />;
}
