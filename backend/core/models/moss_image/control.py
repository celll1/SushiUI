"""Native image-token Control residuals; artifacts are distinct from SD LLLite."""
import json
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from api.param_defaults import TRAINING_DEFAULTS as D
from .model import CONFIG_FIELDS

FORMAT='moss-image-control-v1'
UNET_FORMAT='moss-image-control-unet-v1'
CODEC_FORMAT='moss-image-control-codec-v1'
OUTPAINT_FORMAT='moss-image-control-outpaint-v1'


class MossImageControl(nn.Module):
    def __init__(self,config,*,rank=None,conditioning_channels=None,topology=None,codec_geometry=None,input_channels=3,conditioning_mode=None):
        super().__init__()
        from core.training.lllite_module import LLLiteConditioningEncoder,LLLiteLinearLayers
        self.native_config={key:config[key] for key in CONFIG_FIELDS}
        self.codec_geometry=codec_geometry
        self._moss_fp8_record=None
        self._moss_convrot_record=None
        self.conditioning_mode=D['conditioning_mode'] if conditioning_mode is None else conditioning_mode
        self.input_channels=input_channels
        if (self.conditioning_mode not in ('preprocessor','outpaint') or type(input_channels) is not int
                or input_channels not in (3,4) or self.conditioning_mode=='preprocessor' and input_channels!=3):
            raise ValueError('MOSS Control input channels must match RGB or outpaint crop-mask mode')
        from .residual_unet import validate_topology_identity
        self.topology=None if topology is None else validate_topology_identity(topology,config)
        self.rank=D['lllite_rank'] if rank is None else rank
        self.conditioning_channels=D['lllite_conditioning_channels'] if conditioning_channels is None else conditioning_channels
        if any(type(value) is not int or value<1 for value in (self.rank,self.conditioning_channels)):
            raise ValueError('MOSS Control rank and conditioning channels must be positive integers')
        self.encoder=LLLiteConditioningEncoder(in_channels=self.input_channels,conditioning_channels=self.conditioning_channels)
        self.blocks=nn.ModuleList([LLLiteLinearLayers(config['dim'],self.conditioning_channels,self.rank)
            for _ in range(config['num_layers'])])

    @property
    def artifact_format(self):return OUTPAINT_FORMAT if self.conditioning_mode=='outpaint' else CODEC_FORMAT if self.codec_geometry is not None else UNET_FORMAT if self.topology is not None else FORMAT

    def encode(self,images,*,batch,height,width,pixel_stride=16):
        if images is None or images.ndim!=4 or images.shape[:2]!=(batch,self.input_channels) or images.shape[-2:]!=(height*pixel_stride,width*pixel_stride):
            raise ValueError(f'MOSS Control requires aligned RGB/mask [B,{self.input_channels},H*{pixel_stride},W*{pixel_stride}] conditions')
        if not torch.isfinite(images).all() or torch.any((images<0)|(images>1)):
            raise ValueError('MOSS Control conditions must be finite in [0,1]')
        reference=next(self.parameters())
        pixels=images.to(device=reference.device,dtype=reference.dtype)*2-1
        if min(pixels.shape[-2:])<32:
            pixels=F.interpolate(pixels,scale_factor=2,mode='bilinear',align_corners=False)
        with torch.autocast(device_type=reference.device.type,enabled=False):features=self.encoder(pixels)
        return F.interpolate(features,size=(height,width),mode='bilinear',align_corners=False)

    def select_batch(self,features,index):return features[index:index+1]

    def image_residual(self,image,features,index):
        with torch.autocast(device_type=image.device.type,enabled=False):
            return self.blocks[index](image.to(next(self.parameters()).dtype),features)

    def apply_block(self,tokens,features,index,height,width,strength):
        count=height*width
        image=tokens[:,:count]
        # Resize in two spatial dimensions before the shared primitive flattens.
        features=F.interpolate(features,size=(height,width),mode='bilinear',align_corners=False)
        residual=self.image_residual(image,features,index)
        return torch.cat((image+residual.to(image.dtype)*strength,tokens[:,count:]),dim=1)

    def save(self,path,*,step=0,epoch=0,extra_metadata=None,extra_tensors=None):
        import os
        from safetensors.torch import save_file
        if any(value.dtype!=torch.float32 or not torch.isfinite(value).all() for value in self.state_dict().values()):
            raise ValueError('MOSS Control artifacts require finite FP32 parameters')
        from .frozen_refiner import KEY as refiner_key,read as read_refiner
        inherited=getattr(self,'_moss_frozen_refiner_record',None)
        selected=read_refiner(extra_metadata or {})
        if inherited is not None and selected not in (None,inherited):raise ValueError('MOSS Control frozen-refiner binding changed')
        if inherited is not None:extra_metadata={**(extra_metadata or {}),refiner_key:json.dumps(inherited,sort_keys=True)}
        from .convrot_training import KEY as convrot_key,read_record as read_convrot
        from .convrot_control import read_live
        convrot=read_live(getattr(self,'_moss_convrot_record',None))
        selected=read_convrot(extra_metadata or {})
        if selected not in (None,convrot):raise ValueError('MOSS Control ConvRot metadata differs from its frozen base')
        if convrot is not None:extra_metadata={**(extra_metadata or {}),convrot_key:json.dumps(convrot,sort_keys=True)}
        from .fp8_base import metadata as fp8_metadata,read_record
        if read_record(extra_metadata or {}) not in (None,self._moss_fp8_record):raise ValueError('MOSS Control FP8 metadata differs from its frozen base')
        from .external_vision import KEY as EXTERNAL_KEY
        if getattr(self,'_moss_external_record',None) is not None and EXTERNAL_KEY not in (extra_metadata or {}):
            from .external_artifact import copy_payload
            external,external_metadata=copy_payload(self._moss_external_source,target_dim=self.native_config['text_dim'],expected_record=self._moss_external_record)
            extra_tensors={**(extra_tensors or {}),**external}
            extra_metadata={**(extra_metadata or {}),**external_metadata}
        metadata=dict(fp8_metadata(self),**(extra_metadata or {}))
        read_record(metadata)
        if read_convrot(metadata) is not None and read_record(metadata) is not None:
            raise ValueError('MOSS Control cannot combine FP8 and explicit ConvRot execution')
        from .control_depth import read as read_depth
        read_depth(metadata,self.native_config['num_layers'])
        metadata.update(moss_control_codec=json.dumps(self.codec_geometry,sort_keys=True),moss_control_topology=json.dumps(self.topology,sort_keys=True),format=self.artifact_format,model_type='moss_image',moss_control_config=json.dumps(self.native_config,sort_keys=True),
            rank=str(self.rank),conditioning_channels=str(self.conditioning_channels),step=str(step),epoch=str(epoch))
        if self.conditioning_mode=='outpaint':
            metadata.update(conditioning_mode=self.conditioning_mode,input_channels=str(self.input_channels),
                moss_control_condition='crop_rgb_known_mask_v1' if self.input_channels==4 else 'crop_rgb_mask_ablation_v1')
        from .control_global import metadata_for
        metadata.update(metadata_for(self))
        path=Path(path);temporary=path.with_name(path.name+'.tmp')
        try:
            tensors=dict(self.state_dict())
            if set(tensors)&set(extra_tensors or {}):raise ValueError('MOSS Control text tensors collide with Control parameters')
            tensors.update(extra_tensors or {})
            from .external_artifact import split_payload
            body,_,_=split_payload(tensors,metadata,target_dim=self.native_config['text_dim'])
            from .control_text import split
            split(body,metadata)
            from .control_global import read
            read(metadata,tensors,self.native_config)
            if any(not value.is_floating_point() or not torch.isfinite(value).all() for value in tensors.values()):raise ValueError('MOSS Control tensors must be finite')
            save_file({key:value.detach().cpu().contiguous() for key,value in tensors.items()},str(temporary),metadata=metadata)
            os.replace(temporary,path)
            from .external_vision import read_record as external_record
            self._moss_external_record=external_record(metadata)
            if self._moss_external_record is not None:self._moss_external_source=str(path.resolve())
        finally:temporary.unlink(missing_ok=True)

    @classmethod
    def header_options(cls,metadata,config,*,topology=None,codec_geometry=None):
        from .convrot_training import read_record as read_convrot
        read_convrot(metadata)
        from .fp8_base import read_record
        read_record(metadata)
        if read_convrot(metadata) is not None and read_record(metadata) is not None:
            raise ValueError('MOSS Control cannot combine FP8 and explicit ConvRot execution')
        from .control_depth import read as read_depth
        read_depth(metadata,config['num_layers'])
        expected={key:config[key] for key in CONFIG_FIELDS}
        outpaint=metadata.get('format')==OUTPAINT_FORMAT
        if metadata.get('format')!=(OUTPAINT_FORMAT if outpaint else CODEC_FORMAT if codec_geometry is not None else UNET_FORMAT if topology is not None else FORMAT) or json.loads(metadata.get('moss_control_config','null'))!=expected:
            raise ValueError('MOSS Control artifact format/native model identity or U-Net topology mismatch')
        try:rank=int(metadata['rank']);channels=int(metadata['conditioning_channels'])
        except (KeyError,ValueError,TypeError) as exc:raise ValueError('Invalid MOSS Control rank/channel metadata') from exc
        mode='preprocessor';inputs=3
        if outpaint:
            try:inputs=int(metadata['input_channels'])
            except (KeyError,TypeError,ValueError) as exc:raise ValueError('Missing MOSS outpaint input channel declaration') from exc
            mode=metadata.get('conditioning_mode')
            if inputs not in (3,4):raise ValueError('MOSS outpaint input channels must be 3 or 4')
            contract='crop_rgb_known_mask_v1' if inputs==4 else 'crop_rgb_mask_ablation_v1'
            if mode!='outpaint' or metadata.get('moss_control_condition')!=contract:
                raise ValueError('MOSS outpaint conditioning contract mismatch')
        elif any(key in metadata for key in ('conditioning_mode','input_channels','moss_control_condition')):
            raise ValueError('MOSS RGB Control cannot carry outpaint declarations')
        if rank<1 or channels<1:raise ValueError('MOSS Control rank/channel metadata must be positive')
        if topology is not None:
            from .residual_unet import validate_topology_identity
            topology=validate_topology_identity(topology,config)
        if json.loads(metadata.get('moss_control_codec','null'))!=codec_geometry:
            raise ValueError('MOSS Control codec identity mismatch')
        if json.loads(metadata.get('moss_control_topology','null'))!=topology:
            raise ValueError('MOSS Control artifact U-Net topology mismatch')
        return dict(rank=rank,conditioning_channels=channels,topology=topology,codec_geometry=codec_geometry,input_channels=inputs,conditioning_mode=mode)

    @classmethod
    def load(cls,path,config,*,device='cpu',topology=None,codec_geometry=None):
        from safetensors import safe_open, SafetensorError
        from safetensors.torch import load_file
        try:
            with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata() or {}
        except (SafetensorError,OSError) as exc:raise ValueError('Invalid MOSS Control artifact header') from exc
        from .frozen_refiner import read as read_refiner
        refiner_record=read_refiner(metadata)
        options=cls.header_options(metadata,config,topology=topology,codec_geometry=codec_geometry)
        control=cls(config,**options)
        control._moss_frozen_refiner_record=refiner_record
        from .convrot_training import read_record as read_convrot
        control._moss_convrot_record=read_convrot(metadata)
        from core.block_ops.ports import META,HASH,read as read_operators
        if {META,HASH}.intersection(metadata):
            read_operators(metadata,'moss_image')
            control._block_operator_metadata={key:metadata[key] for key in (META,HASH)}
        from .fp8_base import read_record
        control._moss_fp8_record=read_record(metadata)
        from .reference_training import read_conditioning as read_references
        control._moss_reference_training=read_references(metadata)
        values=load_file(str(path))
        from .external_artifact import split_payload
        values,_,control._moss_external_record=split_payload(values,metadata,target_dim=config['text_dim'])
        if control._moss_external_record is not None:control._moss_external_source=str(Path(path).resolve())
        from .control_text import split
        values,_=split(values,metadata)
        from .control_global import read
        payload=read(metadata,values,config)
        if payload is not None:
            from .partition import validate_topology
            validate_topology(topology)
            module,record=payload
            control.add_module('moss_partition_global_adapter',module)
            control._moss_global_source=record['source']
            control._moss_global_codec=record.get('codec')
            if (codec_geometry is None)!=(control._moss_global_codec is None):raise ValueError('MOSS Control summary codec declaration differs')
            control._moss_global_artifact=Path(path).name
        first=values.get('encoder.layers.0.weight')
        if first is None or first.ndim!=4 or first.shape[1]!=control.input_channels:
            raise ValueError('MOSS Control input convolution disagrees with its conditioning declaration')
        if any(value.dtype!=torch.float32 or not torch.isfinite(value).all() for value in values.values()):
            raise ValueError('MOSS Control artifacts require finite FP32 parameters')
        control.load_state_dict(values,strict=True)
        return control.to(device)


class MossControlStack(nn.Module):
    def __init__(self,entries):
        super().__init__()
        self.controls=nn.ModuleList([entry['control'] for entry in entries])
        self.entries=entries
        for index,entry in enumerate(entries):self.register_buffer(f'spatial_gate_{index}',entry.get('spatial_gate'),persistent=False)
        self.native_config=self.controls[0].native_config
        self.topology=self.controls[0].topology
        self.codec_geometry=self.controls[0].codec_geometry
        if any(control.topology!=self.topology or control.codec_geometry!=self.codec_geometry for control in self.controls):
            raise ValueError('MOSS Control stack U-Net topology mismatch')
        self.position=0

    def set_step(self,index,total):self.position=1000*index/total

    def execution_signature(self):
        return tuple(entry['start']<=self.position<entry['end'] and bool(entry['strength']) for entry in self.entries)

    def encode(self,images,*,batch,height,width,pixel_stride=16):
        return [control.encode(image,batch=batch,height=height,width=width,pixel_stride=pixel_stride)
            if entry['start']<=self.position<entry['end'] and entry['strength'] else None
            for control,image,entry in zip(self.controls,images,self.entries)]

    def select_batch(self,features,index):
        return [None if value is None else value[index:index+1] for value in features]

    def apply_block(self,tokens,features,index,height,width,strength):
        image=tokens[:,:height*width];output=image
        for entry_index,(control,entry,feature) in enumerate(zip(self.controls,self.entries,features)):
            scale=strength*entry['strength']*entry['weights'].get(index,1.)
            if feature is not None and scale:
                feature=F.interpolate(feature,size=(height,width),mode='bilinear',align_corners=False)
                residual=control.image_residual(image,feature,index).to(image.dtype)
                gate=getattr(self,f'spatial_gate_{entry_index}')
                if gate is not None:
                    gate=F.interpolate(gate.to(device=image.device,dtype=torch.float32),size=(height,width),mode='area')
                    residual=residual*gate.flatten(2).transpose(1,2).to(residual.dtype)
                output=output+residual*scale
        return torch.cat((output,tokens[:,height*width:]),dim=1)


def validate_control(model,control,images,strength,height,width,batch):
    if control is None:
        if images is not None:raise ValueError('MOSS condition images require a native Control module')
        return None
    if not isinstance(control,(MossImageControl,MossControlStack)) or control.native_config!={key:model.config[key] for key in CONFIG_FIELDS}:
        raise ValueError('MOSS Control native model identity mismatch')
    from core.block_ops.ports import validate_binding
    for owner in control.controls if isinstance(control,MossControlStack) else (control,):
        validate_binding(getattr(owner,'_block_operator_metadata',{}),model)
    from .fp8_control import validate_base
    validate_base(model,control)
    from .convrot_control import validate_base as validate_convrot
    validate_convrot(model,control)
    from .vae_alignment import codec_contract
    if control.codec_geometry!=codec_contract(model):raise ValueError('MOSS Control codec identity mismatch')
    if control.topology!=getattr(model,'_residual_unet_spec',None):
        raise ValueError('MOSS Control U-Net topology mismatch')
    if isinstance(strength,bool) or not isinstance(strength,(int,float)) or not math.isfinite(strength) or strength<0:
        raise ValueError('MOSS Control strength must be finite and nonnegative')
    if next(control.parameters()).device!=next(model.parameters()).device:
        raise ValueError('MOSS Control and DiT must reside on the same device')
    from .vae_alignment import latent_geometry
    return control.encode(images,batch=batch,height=height,width=width,pixel_stride=latent_geometry(model)[1])
