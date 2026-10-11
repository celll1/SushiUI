"""One-time native Iris runtime packing with transactional publication."""

RUNTIME_FORMATS={"int8":"int8", "fp8_e4m3fn":"fp8", "fp8_e5m2":"fp8_e5m2"}


def runtime_selection(value):
    if value is None:return None
    selected=str(value).strip().lower()
    if selected in ("","none"):return None
    if selected not in RUNTIME_FORMATS:
        raise ValueError("Iris runtime quantization requires int8, fp8_e4m3fn or fp8_e5m2")
    return selected


def apply_runtime(model,value,*,cancelled,warn,progress_callback=None):
    from .runtime import IrisCancelled
    from .training_quantization import packed_contract
    from .quantization import convert_model
    selected=runtime_selection(value)
    previous=getattr(model,"_iris_runtime_quantization",None)
    if selected is None:
        if previous is not None:
            warn(f"Iris runtime {previous['selection']} weights remain active until original weights are reloaded.",
                 "runtime_quantization_persistent")
        return previous
    if cancelled():raise IrisCancelled("Iris runtime quantization cancelled")
    if previous is not None:
        if previous["selection"]!=selected:
            raise ValueError("Reload original Iris weights before changing runtime quantization format")
        return previous
    if packed_contract(model) is not None:
        warn("Iris checkpoint is already quantized; runtime conversion was not applied. Reload original weights to change its format.",
             "quantization_superseded")
        return None
    import time
    from torch import nn
    alignment=16 if selected.startswith("fp8") else 8
    total=sum(isinstance(layer,nn.Linear) and layer.in_features%alignment==0
              and layer.out_features%alignment==0 for layer in model.modules())
    last=[0.]
    def progress(done,path):
        if cancelled():raise IrisCancelled("Iris runtime quantization cancelled")
        now=time.monotonic()
        if progress_callback is not None and (done==total or now-last[0]>=.5):
            last[0]=now
            try:
                progress_callback(done,total,None,phase_label=f"Iris weight quantization ({selected}, one-time)")
            except Exception:pass
        if cancelled():raise IrisCancelled("Iris runtime quantization cancelled")
    report=convert_model(model,RUNTIME_FORMATS[selected],progress_callback=progress)
    if not report["converted"]:raise ValueError("Iris model has no eligible runtime quantization targets")
    report["selection"]=selected
    model._iris_runtime_quantization=report
    return report
