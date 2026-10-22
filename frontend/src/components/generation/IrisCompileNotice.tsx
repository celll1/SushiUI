export default function IrisCompileNotice() {
  return <p className="text-xs text-orange-200">
    Iris compiles main and pixel blocks for this request. Initial compilation can be slow;
    shape, attention and adapter changes may require recompilation. CUDA graphs are disabled
    for transfer and adapter compatibility. Compiler failures appear in generation warnings
    and continue with eager execution. Speed and memory depend on the workload.
  </p>;
}
