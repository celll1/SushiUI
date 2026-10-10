"""Deterministic training condition selection and validated derived PNG cache."""
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4
import numpy as np
from PIL import Image, PngImagePlugin
import torch
from core.training.image_preprocessing import flatten_to_rgb
from .control_generation import preprocess_condition


def processors(value):
    from typing import get_args
    from core.extensions.controlnet_preprocessor import PreprocessorType
    if value is None:return ()
    if not isinstance(value,list) or any(not isinstance(name,str) or name not in get_args(PreprocessorType) for name in value):
        raise ValueError("Iris training condition preprocessors require a list of canonical processor names")
    if len(set(value))!=len(value):raise ValueError("Iris training condition preprocessors must be distinct")
    return tuple(value)


def pixels_digest(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


class IrisConditionProvider:
    def __init__(self, names, mode, folder, seed):
        from core.extensions.controlnet_preprocessor import ControlNetPreprocessor
        if mode not in ("on_the_fly","pre_generate"):
            raise ValueError("Iris condition cache mode is invalid")
        self.names=processors(names)
        self.mode=mode
        self.folder=Path(folder)/"cache"/"iris_conditions"
        self.seed=seed
        self.processor=ControlNetPreprocessor(device="cpu")
        from api.param_defaults import CONTROLNET_PREPROCESSOR_DEFAULTS
        sources=[Path(__file__),Path(preprocess_condition.__code__.co_filename),Path(ControlNetPreprocessor.preprocess.__code__.co_filename)]
        from importlib.metadata import version,PackageNotFoundError
        versions={}
        for package in ("Pillow","torch","opencv-python","opencv-python-headless","controlnet-aux"):
            try:versions[package]=version(package)
            except PackageNotFoundError:versions[package]=None
        self.signature=hashlib.sha256(b"".join(path.read_bytes() for path in sources)+
            json.dumps([CONTROLNET_PREPROCESSOR_DEFAULTS,versions],sort_keys=True).encode()).hexdigest()

    def selected(self, epoch, identity):
        if not self.names:raise ValueError("Iris condition requires a paired reference or a selected preprocessor")
        digest=hashlib.sha256(json.dumps([self.seed,epoch,str(identity)],ensure_ascii=False).encode()).digest()
        return self.names[int.from_bytes(digest[:8],"big")%len(self.names)]

    def source(self, item, source_bytes=None):
        payload=source_bytes if source_bytes is not None else item.get("_danbooru_image_bytes")
        if payload is not None:
            from io import BytesIO
            with Image.open(BytesIO(payload)) as image:return flatten_to_rgb(image).copy()
        with Image.open(item["image_path"]) as image:return flatten_to_rgb(image).copy()

    def processed(self, source, name):
        key=hashlib.sha256(json.dumps([self.signature,name,source.size,pixels_digest(source)],sort_keys=True).encode()).hexdigest()
        path=self.folder/(key+".png")
        if self.mode=="pre_generate" and path.is_file():
            try:
                with Image.open(path) as cached:
                    cached.load()
                    if cached.mode!="RGB" or cached.info.get("iris_condition_key")!=key or cached.info.get("iris_condition_pixels")!=pixels_digest(cached):
                        raise ValueError("Invalid derived condition cache")
                    return cached.copy()
            except (OSError,ValueError):pass
        result=preprocess_condition(source,name,processor=self.processor).convert("RGB")
        if self.mode=="pre_generate":
            self.folder.mkdir(parents=True,exist_ok=True)
            metadata=PngImagePlugin.PngInfo()
            metadata.add_text("iris_condition_key",key)
            metadata.add_text("iris_condition_pixels",pixels_digest(result))
            temporary=path.with_name(path.name+"."+uuid4().hex+".tmp")
            try:
                result.save(temporary,format="PNG",pnginfo=metadata)
                os.replace(temporary,path)
            finally:temporary.unlink(missing_ok=True)
        return result

    def prepare(self,datasets,progress=None,stop_check=None):
        if self.mode!="pre_generate" or not self.names:return
        items=[item for dataset in datasets for item in dataset.items if not item.get("reference_images")]
        total=len(items)*len(self.names)
        if progress and total:progress("condition_cache",0,total,detail="Preparing control conditions")
        completed=0
        for item in items:
            if stop_check:stop_check()
            source=self.source(item)
            for name in self.names:
                if stop_check:stop_check()
                self.processed(source,name)
                completed+=1
                if progress:progress("condition_cache",completed,total,detail="Preparing control conditions")

    def load(self,item,width,height,epoch,*,source_bytes=None,geometry=None):
        if geometry is not None and geometry.target_size!=(width,height):
            raise ValueError("Iris condition transforms disagree with the requested target size")
        references=item.get("reference_images") or []
        if references:
            with Image.open(references[0]) as image:condition=flatten_to_rgb(image).copy()
        else:
            condition=self.processed(self.source(item,source_bytes),self.selected(epoch,item["image_path"]))
        condition=geometry.apply(condition) if geometry is not None else condition.resize((width,height),Image.Resampling.LANCZOS)
        return torch.from_numpy(np.asarray(condition).copy()).permute(2,0,1).unsqueeze(0).float()/255
