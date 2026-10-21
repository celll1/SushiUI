"""MOSS Control owns its native residual module, never an SD down/mid adapter."""
import torch
from copy import deepcopy
from pathlib import Path
from api.param_defaults import TRAINING_DEFAULTS as D
from core.models.moss_image.control import MossImageControl
from .base_controlnet_adapter import BaseControlNetAdapter


class MossImageControlAdapter(BaseControlNetAdapter):
    def create_controlnet(self,init_from_unet=D['controlnet_init_from_unet'],pretrained_path=D['controlnet_pretrained_path']):
        if self.controlnet_type!='lllite':
            raise ValueError('MOSS Control requires the native LLLite-format module')
        owner=self.trainer
        from core.models.moss_image.relora import base_digest,parent_source_digest
        parent=(getattr(owner.transformer,'_residual_unet_spec',None) or {}).get('parent_grid')
        aligned=getattr(owner.transformer,'vae_latent_bridge',None) is not None
        self.base_digest=parent_source_digest(owner.transformer) if parent or aligned else base_digest(owner.transformer)
        from core.models.common.quantized_frozen_training import enable_frozen_training_fused
        enable_frozen_training_fused(owner.transformer,label='MOSS Control frozen ConvRot')
        owner.transformer.requires_grad_(False).train()
        if owner.gradient_checkpointing:owner.transformer.enable_gradient_checkpointing()
        from core.models.moss_image.vae_alignment import codec_contract
        control=MossImageControl(owner.transformer.config,rank=owner.lllite_rank,
            conditioning_channels=owner.lllite_conditioning_channels,
            topology=getattr(owner.transformer,'_residual_unet_spec',None),codec_geometry=codec_contract(owner.transformer),
            input_channels=self.conditioning_channels,conditioning_mode=owner.conditioning_mode).to(device=owner.device,dtype=torch.float32)
        control._moss_fp8_record=getattr(owner,'_moss_fp8_record',None)
        from core.models.moss_image.control_global import install_training
        install_training(self,control)
        from core.models.moss_image.control_text import install
        install(self,getattr(owner,'_controlnet_resume_path',None) or pretrained_path)
        from core.models.moss_image.convrot_training import configure_training
        configure_training(owner)
        control._moss_convrot_record=deepcopy((getattr(owner,'moss_convrot_report',None) or {}).get('record'))
        try:
            if pretrained_path and getattr(owner,'_controlnet_resume_path',None) is None:self._load(control,pretrained_path,resuming=False)
            from core.models.moss_image.block_offload import setup_training_block_swap
            setup_training_block_swap(owner)
            from core.models.moss_image.control_depth import configure
            configure(owner,control)
        except BaseException:
            from core.models.moss_image.convrot_training import release_cache
            release_cache(owner.transformer,'cpu')
            raise
        return control.train()

    def setup_trainable_parameters(self,controlnet):
        from core.training.repa import projector_param_groups
        from core.models.moss_image.control_conditioning import mutable_layers
        return [dict(params=[parameter for parameter in controlnet.parameters() if parameter.requires_grad],lr=self.trainer.unet_lr,
            name='controlnet',component='controlnet')]+([] if self.text_adapter is None else self.text_adapter.arch_param_groups(mutable_layers(self)))+projector_param_groups(self.trainer,label='MOSS Control')

    def save_checkpoint(self,controlnet,step,epoch,output_path):
        from core.models.moss_image.schedule_free_export import save
        return save(self.trainer,output_path,lambda path:self._write_checkpoint(controlnet,step,epoch,path))

    def _write_checkpoint(self,controlnet,step,epoch,output_path):
        from core.models.moss_image.control_conditions import checkpoint_recipe
        from core.models.moss_image.control_text import export
        metadata,tensors=export(self,step,epoch)
        from core.block_ops.ports import metadata as operator_metadata
        metadata.update(operator_metadata(self.trainer.transformer,'moss_image'))
        from core.models.moss_image.schedule_free_export import metadata as sf_metadata
        metadata.update(sf_metadata(self.trainer))
        from core.models.moss_image.control_initialization import metadata as initialization_metadata
        metadata.update(initialization_metadata(self))
        from core.models.moss_image.control_depth import metadata as depth_metadata
        metadata.update(depth_metadata(self.trainer))
        from core.models.moss_image.reference_training import metadata as reference_metadata
        metadata.update(reference_metadata(self.trainer))
        from core.models.moss_image.frozen_refiner import metadata as refiner_metadata
        metadata.update(refiner_metadata(self.trainer))
        from core.models.moss_image.convrot_training import checkpoint_metadata
        metadata.update(checkpoint_metadata(self.trainer))
        from core.models.moss_image.external_artifact import payload as external_payload
        external,external_metadata=external_payload(self.trainer)
        tensors={**tensors,**external};metadata.update(external_metadata)
        controlnet.save(output_path,step=step,epoch=epoch,extra_tensors=tensors,extra_metadata={**metadata,
            'moss_training_base_sha256':self.base_digest, 'moss_condition_recipe':checkpoint_recipe(self.trainer)})
        from core.training.repa import save_projector_sidecar
        save_projector_sidecar(self.trainer,output_path,label='MOSS Control')

    def load_checkpoint(self,controlnet,checkpoint_path):
        return self._load(controlnet,checkpoint_path,resuming=True)

    def _load(self,controlnet,checkpoint_path,*,resuming):
        from core.models.moss_image.external_artifact import checkpoint_scope
        with checkpoint_scope(self.trainer):return self._load_owned(controlnet,checkpoint_path,resuming=resuming)

    def _load_owned(self,controlnet,checkpoint_path,*,resuming):
        from safetensors import safe_open
        source_path=Path(checkpoint_path)
        stamp=(source_path.stat().st_size,source_path.stat().st_mtime_ns)
        with safe_open(str(checkpoint_path),framework='pt',device='cpu') as handle:metadata=handle.metadata() or {}
        from core.models.moss_image.frozen_refiner import validate_metadata as validate_refiner
        validate_refiner(metadata,self.trainer.transformer,required=resuming)
        from core.models.moss_image.convrot_training import validate_resume
        validate_resume(self.trainer,metadata)
        from core.models.moss_image.control_initialization import prepare,install
        initialization=prepare(metadata,checkpoint_path,resuming=resuming)
        from core.models.moss_image.external_artifact import adopt
        adopt(self.trainer,checkpoint_path,initializing=not resuming)
        from core.models.moss_image.reference_training import validate_resume as validate_references
        validate_references(self.trainer,metadata,initializing=not resuming)
        if resuming:
            from core.models.moss_image.control_depth import validate_resume as validate_depth
            validate_depth(self.trainer,metadata)
            from core.models.moss_image.schedule_free_export import refuse_resume
            refuse_resume(metadata)
            from core.models.moss_image.fp8_base import validate_resume
            validate_resume(self.trainer,metadata)
            from core.models.moss_image.control_conditions import validate_checkpoint
            validate_checkpoint(self.trainer,metadata)
        if resuming and metadata.get('moss_training_base_sha256')!=self.base_digest:
            raise ValueError('MOSS Control continuation requires the same frozen native base')
        if resuming and int(metadata.get('step','0'))!=self._extract_step_from_path(Path(checkpoint_path)):
            raise ValueError('MOSS Control checkpoint step metadata does not match its filename')
        restored=MossImageControl.load(checkpoint_path,self.trainer.transformer.config,topology=controlnet.topology,codec_geometry=controlnet.codec_geometry)
        if (restored.rank,restored.conditioning_channels,restored.input_channels,restored.conditioning_mode)!=(
                controlnet.rank,controlnet.conditioning_channels,controlnet.input_channels,controlnet.conditioning_mode):
            raise ValueError('MOSS Control rank/input mode/conditioning channels differ from this run')
        from core.models.moss_image.control_global import validate_training
        validate_training(self,controlnet,restored,resuming=resuming)
        from core.models.moss_image.control_text import restore
        from safetensors.torch import load_file
        from core.models.moss_image.control_text import KEY
        if resuming or KEY in metadata:restore(self,load_file(str(checkpoint_path)),metadata,resuming=resuming,path=checkpoint_path)
        current=source_path.stat()
        if (current.st_size,current.st_mtime_ns)!=stamp:raise ValueError('Control initialization/resume source changed during load')
        controlnet.load_state_dict(dict(controlnet.state_dict(),**restored.state_dict()),strict=True)
        install(self,initialization)
        if resuming:
            from core.models.moss_image.repa import restore
            restore(self.trainer,checkpoint_path)
        return int(metadata.get('step','0'))

    def controlnet_forward(self,*args,**kwargs):
        raise RuntimeError('MOSS Control is consumed by the native joint-token forward')
