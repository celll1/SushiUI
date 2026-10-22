"""One-time native Iris runtime packing with transactional publication."""

TEXT_RUNTIME_FORMATS={"fp8_e4m3fn":"fp8", "fp8_e5m2":"fp8_e5m2"}

RUNTIME_FORMATS={"int8":"int8", "fp8_e4m3fn":"fp8", "fp8_e5m2":"fp8_e5m2"}


def runtime_selection(value,*,component="transformer"):
    if value is None:return None
    selected=str(value).strip().lower()
    if selected in ("","none"):return None
    formats=TEXT_RUNTIME_FORMATS if component=="text_encoder" else RUNTIME_FORMATS
    if selected not in formats:
        raise ValueError(f"Iris {component} runtime quantization requires {', '.join(formats)}")
    return selected


def apply_runtime(model,value,*,cancelled,warn,progress_callback=None,component="transformer"):
    from .runtime import IrisCancelled
    from .training_quantization import packed_contract
    from .quantization import convert_model
    selected=runtime_selection(value,component=component)
    label="text encoder" if component=="text_encoder" else "transformer"
    phase="Iris text encoder weight quantization" if component=="text_encoder" else "Iris weight quantization"
    previous=getattr(model,"_iris_runtime_quantization",None)
    if selected is None:
        if previous is not None:
            warn(f"Iris {label} runtime {previous['selection']} weights remain active until original weights are reloaded.",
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
                progress_callback(done,total,None,phase_label=f"{phase} ({selected}, one-time)")
            except Exception:pass
        if cancelled():raise IrisCancelled("Iris runtime quantization cancelled")
    report=convert_model(model,RUNTIME_FORMATS[selected],progress_callback=progress,component=component)
    if component=="text_encoder":
        from .training_quantization import pin_dequantized
        pin_dequantized(model)
    if not report["converted"]:raise ValueError("Iris model has no eligible runtime quantization targets")
    report["selection"]=selected
    model._iris_runtime_quantization=report
    return report
