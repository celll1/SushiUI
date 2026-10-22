export default function IrisPixelLoopNotice({ arch }: { arch?: string }) {
  if (arch !== "iris_3b") return null;
  return <p className="text-xs text-gray-400">
    Iris loop steps can preserve full RGB precision between generations.
    Final step only with Resize Float RGB skips intermediate images and gallery entries. Other decode modes save RGB images.
  </p>;
}
