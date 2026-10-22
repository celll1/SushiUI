"""Request-owned RGB references and per-evaluation main-stream style capture."""
from contextlib import contextmanager
from dataclasses import dataclass,replace
import numpy as np
from PIL import Image
import torch
from core.inference.reference_style import StyleContext
from .style_attention import configuration,style_scope


@dataclass
class PreparedStyle:
    clean: torch.Tensor
    noise: torch.Tensor
    config: object


def normalize_styles(model,params):
    entries=params.get("style_transfers")
    if entries is None or entries==[]:
        entry=params.get("style_transfer")
        entries=[] if entry is None else [entry]
    if not isinstance(entries,(list,tuple)):
        raise ValueError("Iris styles require an ordered decoded reference list")
    combine=params.get("style_combine_mode")
    if combine is None:
        from api.param_defaults import STYLE_TRANSFER_UI_DEFAULTS
        combine=STYLE_TRANSFER_UI_DEFAULTS["style_combine_mode"]
    if combine not in ("stack","common_concept"):
        raise ValueError("Iris style combine mode must be stack or common_concept")
    result=[]
    for entry in entries:
        if not isinstance(entry,dict) or not isinstance(entry.get("image"),Image.Image):
            raise ValueError("Iris style requires a decoded reference image")
        cfg=configuration(entry,len(model.blocks),model.cfg.hidden_size//model.cfg.num_heads)
        if cfg.transfer_type not in ("style","character"):
            raise ValueError("Iris style transfer type is unsupported")
        if cfg.inject_all_cfg_branches:
            raise ValueError("Iris style supports conditional-branch injection only")
        if model.cfg.rope_frame_pairs:
            raise ValueError("Iris style with reserved frame RoPE pairs is not implemented")
        result.append((entry["image"],cfg))
    return result,combine


class IrisStyleExecutor:
    def __init__(self,model,entries,combine,*,width,height,seed,cancelled):
        self.model,self.combine,self.cancelled=model,combine,cancelled
        self.styles=[];self.closed=False;self.index=0;self.total=1
        for index,(image,cfg) in enumerate(entries):
            self.check_cancel()
            if cfg.ref_k_strength==0 and cfg.adain_strength==0:continue
            pixels=np.asarray(image.convert("RGB").resize((width,height),Image.Resampling.BILINEAR)).copy()
            clean=torch.from_numpy(pixels).permute(2,0,1).float().unsqueeze(0)/127.5-1
            generator=torch.Generator(device="cpu").manual_seed((seed+29023+index)%(2**63))
            noise=torch.randn(clean.shape,generator=generator,dtype=torch.float32)
            self.styles.append(PreparedStyle(clean,noise,cfg))
        self.check_cancel()

    @property
    def enabled(self):return bool(self.styles)

    def check_cancel(self):
        if self.cancelled():
            from .runtime import IrisCancelled
            raise IrisCancelled("Iris generation cancelled during style capture")

    def begin_step(self,index,total):
        if self.closed:raise RuntimeError("Iris style executor is closed")
        self.index,self.total=index,total

    @torch.no_grad()
    def predict(self,target,*,sigma,time,positive,positive_mask,first,batch):
        if self.closed:raise RuntimeError("Iris style executor is closed")
        if not 0<=sigma<=1:raise ValueError("Iris style requires native sigma within [0,1]")
        self.check_cancel()
        progress=0. if self.total<=1 else self.index/(self.total-1)
        stores=[]
        try:
            for style in self.styles:
                cfg=style.config
                if not cfg.is_step_active(self.index,self.total):continue
                fade=1.
                if 0<cfg.late_release<1 and progress>cfg.late_release:
                    fade=(1-progress)/(1-cfg.late_release)
                if fade<=0:continue
                active=replace(cfg,ref_k_strength=cfg.ref_k_strength*fade,adain_strength=cfg.adain_strength*fade)
                self.check_cancel()
                reference=((1-sigma)*style.clean+sigma*style.noise).to(device=positive.device,dtype=positive.dtype)
                reference=reference.expand(batch,-1,-1,-1)
                capture=StyleContext("capture",active,progress=progress)
                stores.append((capture.store,active))
                with style_scope(self.model,capture,first=0,count=batch):
                    # Scene controls/NAG belong to the target, not the style reference.
                    self.model(reference,time[first:first+batch],positive,y_mask=positive_mask)
                self.check_cancel()
            if not stores:return target()
            context=StyleContext("inject",stores[0][1],refs=stores,
                                 combine_mode=self.combine,progress=progress)
            with style_scope(self.model,context,first=first,count=batch):result=target()
            self.check_cancel()
            return result
        finally:
            for store,_ in stores:store.clear()

    def close(self):
        self.styles.clear();self.closed=True


@contextmanager
def generation_styles(model,params,*,width,height,seed,cancelled):
    entries,combine=normalize_styles(model,params)
    executor=IrisStyleExecutor(model,entries,combine,width=width,height=height,seed=seed,cancelled=cancelled)
    try:yield executor
    finally:executor.close()
