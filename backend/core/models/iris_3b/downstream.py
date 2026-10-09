"""Local Iris downstream packages and cancellable native inference."""
from dataclasses import dataclass
import math
from threading import Lock
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from PIL import Image, ImageOps
from safetensors import safe_open
import torch

from .attention import attention_backend
from .loader import parse_config
from .runtime import IrisCancelled
from .vendor.downstream.depth import DepthPredictor, IrisDepth, colorize
from .vendor.downstream.restoration import Restorer, tile_positions
from .vendor.models import IrisDiT


def inspect_downstream_package(source, task):
    if task not in ("depth", "restoration"):
        raise ValueError("Iris downstream task must be depth or restoration")
    path=Path(source)
    if path.name=="model.safetensors":path=path.parent
    if not path.is_dir():raise ValueError("Iris downstream requires an existing local package")
    for name in ("config.yaml", "model.safetensors", "empty_prompt.safetensors"):
        if not (path/name).is_file():raise ValueError(f"Iris downstream package is missing {name}")
    raw=OmegaConf.to_container(OmegaConf.load(path/"config.yaml"),resolve=True)
    settings=raw.get("task")
    if not isinstance(settings,dict) or settings.get("name")!=task:
        raise ValueError(f"Iris package is not a {task} export")
    cfg=parse_config(raw)
    if cfg.model.pixel is None or not cfg.model.pixel.enabled:
        raise ValueError("Iris downstream requires a pixel head")
    if task=="restoration":
        tile=settings.get("tile")
        sigma=settings.get("sigma")
        if isinstance(tile,bool) or not isinstance(tile,int) or tile<2 or tile%cfg.model.patch_size:
            raise ValueError("Iris restoration tile must be a positive patch-aligned integer")
        if isinstance(sigma,bool) or not isinstance(sigma,(int,float)) or not math.isfinite(sigma) or not 0<sigma<1:
            raise ValueError("Iris restoration sigma must be finite and between zero and one")
    with safe_open(str(path/"empty_prompt.safetensors"),framework="pt",device="cpu") as handle:
        if set(handle.keys())!={"embeddings","mask"}:raise ValueError("Invalid Iris empty prompt keys")
        embeddings,mask=handle.get_tensor("embeddings"),handle.get_tensor("mask")
    expected=(1,cfg.model.text_len,len(cfg.text_encoder.hidden_layers),cfg.model.text_dim)
    if tuple(embeddings.shape)!=expected or not embeddings.is_floating_point() or not torch.isfinite(embeddings).all():
        raise ValueError("Invalid Iris empty prompt embeddings")
    if tuple(mask.shape)!=expected[:2] or not ((mask==0)|(mask==1)).all() or not mask.any():
        raise ValueError("Invalid Iris empty prompt mask")
    with torch.device("meta"):
        model=IrisDepth(cfg.model) if task=="depth" else IrisDiT(cfg.model)
    expected_state=model.state_dict()
    with safe_open(str(path/"model.safetensors"),framework="pt",device="cpu") as handle:
        if set(handle.keys())!=set(expected_state):raise ValueError("Iris downstream weight keys disagree with its task")
        for key,value in expected_state.items():
            tensor=handle.get_slice(key)
            if tuple(tensor.get_shape())!=tuple(value.shape) or tensor.get_dtype() not in ("F32","F16","BF16"):
                raise ValueError(f"Invalid Iris downstream weight: {key}")
    return path,cfg,settings


@dataclass
class DownstreamResult:
    image: Image.Image
    relative_log_depth: np.ndarray | None = None


class DownstreamModel:
    def __init__(self,source,task,*,device):
        path,self.config,self.settings=inspect_downstream_package(source,task)
        self.task=task
        self._lock=Lock()
        self.device=torch.device(device)
        self.predictor=(DepthPredictor if task=="depth" else Restorer)(str(path),device="cpu")

    def _check(self,cancelled):
        if cancelled is not None and cancelled():raise IrisCancelled("Iris downstream operation cancelled")

    def depth(self,image,*,max_side,attention_type,progress=None,cancelled=None):
        if self.task!="depth":raise ValueError("This Iris package does not estimate depth")
        if isinstance(max_side,bool) or not isinstance(max_side,int) or max_side<0:
            raise ValueError("Iris depth max_side must be a nonnegative integer")
        self._check(cancelled)
        if not self._lock.acquire(blocking=False):raise ValueError("Iris downstream model is already running")
        try:
            self.predictor.to(self.device)
            with attention_backend(self.predictor.model.pixel,attention_type):
                depth=self.predictor(image,max_side=max_side)
            self._check(cancelled)
            if not np.isfinite(depth).all():raise ValueError("Iris depth prediction contains nonfinite values")
            result=DownstreamResult(colorize(depth),depth)
            if progress is not None:progress(1,1)
            self._check(cancelled)
            return result
        finally:
            try:self.predictor.to("cpu")
            finally:self._lock.release()

    def restore(self,image,*,scale,color_fix,attention_type,progress=None,cancelled=None):
        if self.task!="restoration":raise ValueError("This Iris package does not restore images")
        if isinstance(scale,bool) or not isinstance(scale,(int,float)) or not math.isfinite(scale) or scale<=0:
            raise ValueError("Iris restoration scale must be finite and positive")
        if not isinstance(color_fix,bool):raise ValueError("Iris color_fix must be boolean")
        image=ImageOps.exif_transpose(image).convert("RGB")
        size=tuple(int(side*scale) for side in image.size)
        if min(size)<1:raise ValueError("Iris restoration output is empty")
        tile,patch=self.predictor.tile,self.predictor.patch
        if min(size)<=tile:
            ratio=tile/min(size)
            work=tuple(max(tile,round(side*ratio)) for side in size)
        else:work=size
        work=tuple(side+(-side%patch) for side in work)
        total=math.prod(len(tile_positions(side,tile,tile//2)) for side in work)
        completed=0
        original=self.predictor.restore_tile
        original_attribute=self.predictor.__dict__.get("restore_tile")
        def restore_tile(x):
            nonlocal completed
            self._check(cancelled)
            value=original(x)
            self._check(cancelled)
            if not torch.isfinite(value).all():raise ValueError("Iris restoration prediction contains nonfinite values")
            completed+=1
            if progress is not None:progress(completed,total)
            return value
        self._check(cancelled)
        if not self._lock.acquire(blocking=False):raise ValueError("Iris downstream model is already running")
        try:
            self.predictor.to(self.device)
            self.predictor.restore_tile=restore_tile
            with attention_backend(self.predictor.model,attention_type):
                result=self.predictor(image,scale=scale,color_fix=color_fix)
            self._check(cancelled)
            return DownstreamResult(result)
        finally:
            if original_attribute is None:self.predictor.__dict__.pop("restore_tile",None)
            else:self.predictor.restore_tile=original_attribute
            try:self.predictor.to("cpu")
            finally:self._lock.release()
