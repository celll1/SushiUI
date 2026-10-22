"""MOSS adapters own trainable branches and checkpoint serialization."""
import torch.nn as nn
from core.models.moss_image.lora import iter_targets,flatten_to_key
from core.adapters import is_adapter_covered, MiniMaxH3LoRALinearLayer
from .base_adapter import (BaseLoRAAdapter, BaseFullParameterAdapter, LORA_COMPONENT_UNET,LORA_COMPONENT_ADAPTER,LORA_COMPONENT_TEXT_ENCODER,
    resolve_component_lr)


class MossImageLoRAAdapter(BaseLoRAAdapter):
    LORA_LAYER_CLS=MiniMaxH3LoRALinearLayer

    @property
    def carries_native_structure(self):
        spec=getattr(self.trainer.transformer,'_residual_unet_spec',None)
        return bool(getattr(self.trainer,'_moss_native_base',False)
            and spec is not None)

    @property
    def owns_hybrid_payload(self):
        if hasattr(self.trainer,'relora_merge_every'):return bool(self.trainer.train_unet or self.carries_native_structure)
        return bool(self.trainer.train_unet or self.trainer.config.get('train_adapter') is True or self.carries_native_structure)
    def apply_lora_to_unet(self,lora_layers):
        if (getattr(self.trainer.transformer,'_residual_unet_spec',None) or {}).get('parent_grid') and not hasattr(self.trainer,'_moss_parent_lora_base_digest'):
            from core.models.moss_image.relora import parent_source_digest
            self.trainer._moss_parent_lora_base_digest=parent_source_digest(self.trainer.transformer)
        if hasattr(self.trainer,'relora_merge_every'):
            from core.models.moss_image.relora import initialize
            initialize(self.trainer)
        from core.models.common.quantized_frozen_training import enable_frozen_training_fused
        enable_frozen_training_fused(self.trainer.transformer,label='MOSS frozen ConvRot')
        if getattr(self.trainer,'gradient_checkpointing',False):self.trainer.transformer.enable_gradient_checkpointing()
        self.trainer.transformer.train()
        count=0
        train_dit=bool(self.trainer.train_unet)
        choice=self.trainer.config.get('train_adapter')
        train_bridge=train_dit if choice is None else bool(choice)
        from core.models.moss_image.training_depth import adapter_target_allowed
        for path,parent,slot,current in iter_targets(self.trainer.transformer):
            if not adapter_target_allowed(self.trainer,path):continue
            bridge=path.startswith('text_embedder.')
            if not (train_bridge if bridge else train_dit) or is_adapter_covered(current):continue
            name=flatten_to_key(path)
            branch=self.build_branch(current,name)
            if isinstance(parent,nn.ModuleDict):parent[slot]=branch
            else:setattr(parent,slot,branch)
            self.register_lora_layer(lora_layers,name,branch,LORA_COMPONENT_ADAPTER if bridge else LORA_COMPONENT_UNET)
            count+=1
        from core.models.moss_image.topology_adapter import register_gates
        register_gates(self,lora_layers)
        from core.models.moss_image.partition_global import register_training
        count+=register_training(self,lora_layers)
        return count

    def apply_lora_to_text_encoders(self,lora_layers):
        from core.models.moss_image.vision_training import active
        if not self.trainer.train_text_encoder and not active(self.trainer):return 0
        if hasattr(self.trainer,'relora_merge_every'):
            from core.models.moss_image.relora import initialize
            initialize(self.trainer)
        if self.carries_native_structure and 'moss_unet_gates' not in lora_layers:
            from core.models.moss_image.topology_adapter import register_gates
            register_gates(self,lora_layers)
        from core.models.moss_image.text_adapters import install_training
        return install_training(self,lora_layers)

    def arch_param_groups(self,lora_layers):
        if hasattr(self.trainer,'relora_merge_every'):
            from core.models.moss_image.relora import initialize
            initialize(self.trainer)
        def dit_lr():return resolve_component_lr(self.trainer,'unet_lr',label='MOSS DiT')
        def bridge_lr():
            value=self.trainer.config.get('adapter_lr')
            return dit_lr() if value is None else float(value)
        if getattr(self.trainer,'_moss_lora_frozen_text',False):
            lora_layers={name:layer for name,layer in lora_layers.items()
                if self.lora_components.get(name) not in (LORA_COMPONENT_TEXT_ENCODER,'vision_encoder')}
        return self.component_param_groups(lora_layers,{LORA_COMPONENT_UNET:dit_lr,LORA_COMPONENT_ADAPTER:bridge_lr,
            LORA_COMPONENT_TEXT_ENCODER:lambda:resolve_component_lr(self.trainer,'text_encoder_lr',label='MOSS Qwen'),
            'vision_encoder':lambda:float(self.trainer.config['image_encoder_lr']) if self.trainer.config.get('image_encoder_lr') is not None else resolve_component_lr(self.trainer,'image_encoder_lr',label='MOSS vision')})

    def save_checkpoint(self,lora_layers,step,epoch,output_path):
        from core.models.moss_image.schedule_free_export import save
        writer=super().save_checkpoint
        return save(self.trainer,output_path,lambda path:writer(lora_layers,step,epoch,path))

    def checkpoint_metadata(self,lora_layers,step,epoch):
        import json
        from core.models.moss_image.residual_unet import model_topology_metadata
        from core.models.moss_image.topology_adapter import retired,RETIRED
        from core.models.moss_image.text_adapters import ownership
        from api.param_defaults import TRAINING_DEFAULTS
        from core.models.moss_image.partition_global import payload_metadata
        global_metadata=payload_metadata(self.trainer) if 'moss_partition_global_adapter' in lora_layers else {}
        text=bool(getattr(self.trainer,'train_text_encoder',self.trainer.config.get('train_text_encoder',TRAINING_DEFAULTS['train_text_encoder'])))
        from core.models.moss_image.vision_training import active as visual_active
        text=text or getattr(self.trainer,'_moss_lora_frozen_text',False) or visual_active(self.trainer)
        dit=any(self.lora_components.get(name) in (LORA_COMPONENT_UNET,LORA_COMPONENT_ADAPTER) for name in lora_layers) or self.carries_native_structure
        from core.models.moss_image.convrot_training import checkpoint_metadata as convrot_metadata
        from core.models.moss_image.fp8_base import metadata as fp8_metadata
        from core.models.moss_image.schedule_free_export import metadata as sf_metadata
        from core.models.moss_image.native_io_adapters import metadata as native_adapter_metadata
        from core.models.moss_image.adapter_initialization import metadata as initialization_metadata
        from core.models.moss_image.relora_materialization import export_tag
        material=getattr(self.trainer,'_moss_relora_materialization',None)
        material_metadata={} if material is None else dict(moss_relora_materialization=json.dumps(material,sort_keys=True),
            moss_relora_export=export_tag(material),moss_relora_merges='0')
        values={**material_metadata,**initialization_metadata(self),**native_adapter_metadata(self.trainer.transformer,dit=dit),**sf_metadata(self.trainer),**fp8_metadata(self.trainer),**convrot_metadata(self.trainer),**(model_topology_metadata(self.trainer.transformer) if dit else {}),RETIRED:json.dumps(retired(self.trainer.transformer) if dit else []),
                'moss_parent_lora_base_sha256':getattr(self.trainer,'_moss_parent_lora_base_digest',''),
                'model_type':'moss_image','moss_dit_lora':str(dit).lower(),**global_metadata,
                **({'moss_text_base_sha256':self.trainer._moss_text_base_sha256,
                    'moss_text_scope':json.dumps(ownership(self.trainer),sort_keys=True)} if text else {}),
                'moss_lora_layout':'paths-v2' if text else 'paths-v1','step':str(step),'epoch':str(epoch),
                'format':'pt','lora_rank':str(self.lora_rank*(len(self.trainer._moss_relora_history)+1) if hasattr(self.trainer,'_moss_relora_history') else self.lora_rank),
                'lora_alpha':str(self.lora_rank*(len(self.trainer._moss_relora_history)+1) if getattr(self.trainer,'_moss_relora_history',None) else self.lora_alpha),
                **({'moss_relora_merges':str(len(self.trainer._moss_relora_history)),
                    'moss_relora_export':'cumulative_fp32_v1'} if hasattr(self.trainer,'_moss_relora_history') else {})}

        from core.models.moss_image.reference_training import metadata as reference_metadata
        values.update(reference_metadata(self.trainer))
        from core.models.moss_image.frozen_refiner import metadata as refiner_metadata
        values.update(refiner_metadata(self.trainer))
        from core.models.moss_image.vision_adapters import metadata as visual_metadata
        from core.training.adapters.base_adapter import BaseLoRAAdapter
        if getattr(self.trainer,'_moss_visual_record',None) or getattr(self.trainer,'_moss_frozen_visual_record',None):
            values.update(visual_metadata(self.trainer,BaseLoRAAdapter.export_state_dict(self,lora_layers)))
        from core.models.moss_image.detail_adapters import metadata as detail_metadata
        values.update(detail_metadata(self,lora_layers))
        from core.models.moss_image.lora_frozen_text import metadata as frozen_metadata
        from core.models.moss_image.external_artifact import payload as external_payload
        _,external_metadata=external_payload(self.trainer)
        values.update(external_metadata)
        return frozen_metadata(self,lora_layers,values)

    def export_state_dict(self,lora_layers):
        if getattr(self.trainer,'_moss_relora_failed',False):raise ValueError('Cannot export an incomplete MOSS ReLoRA merge')
        if getattr(self.trainer,'_moss_relora_history',None):
            from core.models.moss_image.relora import export_cumulative
            state=export_cumulative(self,lora_layers)
        else:
            from core.models.moss_image.lora_frozen_text import split,export
            mutable,_=split(lora_layers)
            state={**super().export_state_dict(mutable),**export(self,lora_layers)}
        from core.models.moss_image.external_artifact import payload
        external,_=payload(self.trainer)
        return {**state,**external}

    def after_checkpoint_saved(self,lora_layers,step,epoch,output_path):
        if getattr(self.trainer,'_moss_relora_history',None):
            from core.models.moss_image.relora import save_resume
            save_resume(self,lora_layers,output_path)


class MossImageFullParameterAdapter(BaseFullParameterAdapter):
    def save_checkpoint(self,step,epoch,output_path):
        from core.models.moss_image.schedule_free_export import save
        writer=super().save_checkpoint
        return save(self.trainer,output_path,lambda path:writer(step,epoch,path))

    def prepare_models_for_training(self):
        trainer=self.trainer
        from core.models.moss_image.full_text import prepare as prepare_text
        from core.models.moss_image.owned_weights import prepare as prepare_weights
        prepare_text(trainer)
        prepare_weights(trainer)
        train_dit=bool(trainer.train_unet)
        choice=trainer.config.get('train_adapter')
        detail=getattr(trainer.transformer,'rewiring_detail_gates',None)
        detail_state=None if detail is None else {key:value.detach().clone() for key,value in detail.state_dict().items()}
        trainer.transformer.to(dtype=trainer.weight_dtype).requires_grad_(train_dit).train()
        if detail is not None:
            detail.float().load_state_dict(detail_state,strict=True)
        trainer.transformer.text_embedder.requires_grad_(train_dit if choice is None else bool(choice))
        from core.models.moss_image.training_depth import freeze_skipped_blocks
        freeze_skipped_blocks(trainer)
        from core.models.moss_image.execution import configure_training
        configure_training(trainer)
        if getattr(trainer.transformer,'latent_detail_refiner',None) is not None:
            names={id(p):name for name,p in trainer.transformer.named_parameters()}
            trainer.local_refiner_parameter_recipe=[dict(component=group['component'],
                names=[names[id(p)] for p in group['params']]) for group in self.arch_param_groups()
                if group['component'] not in ('text_encoder','vision_encoder')]
        from core.models.moss_image.local_refiner import prepare_training as prepare_refiner
        prepare_refiner(trainer.transformer)
        trainer.vae.requires_grad_(False).eval()
        if trainer.gradient_checkpointing:trainer.transformer.enable_gradient_checkpointing()

    def arch_param_groups(self):
        from core.models.moss_image.owned_weights import require_floating
        require_floating(self.trainer)
        bridge=self.trainer.transformer.text_embedder
        bridge_ids={id(p) for p in bridge.parameters()}
        refiner=getattr(self.trainer.transformer,'latent_detail_refiner',None)
        refiner_params=[] if refiner is None else [p for p in refiner.parameters() if p.requires_grad]
        refiner_ids={id(p) for p in refiner_params}
        dit=[p for p in self.trainer.transformer.parameters() if p.requires_grad and id(p) not in bridge_ids|refiner_ids]
        text=[p for p in bridge.parameters() if p.requires_grad]
        lr=resolve_component_lr(self.trainer,'unet_lr',label='MOSS DiT')
        bridge_lr=self.trainer.config.get('adapter_lr')
        from core.models.moss_image.vae_alignment import optimizer_groups
        groups=optimizer_groups(self.trainer,dit,lr)
        if text:groups.append(dict(params=text,lr=lr if bridge_lr is None else float(bridge_lr),name='adapter',component='adapter'))
        if refiner_params:
            from api.param_defaults import TRAINING_DEFAULTS as defaults
            groups.append(dict(params=refiner_params,lr=lr*float(self.trainer.config.get(
                'latent_refiner_lr_factor',defaults['latent_refiner_lr_factor'])),name='latent_detail_refiner',component='unet'))
        if self.trainer.train_text_encoder:
            groups.append(dict(params=[p for p in self.trainer.text_encoder.language_model.parameters() if p.requires_grad],
                lr=resolve_component_lr(self.trainer,'text_encoder_lr',label='MOSS Qwen'),name='text_encoder',component='text_encoder'))
        from core.models.moss_image.vision_training import active
        if active(self.trainer):
            groups.append(dict(params=[p for p in self.trainer.text_encoder.visual.parameters() if p.requires_grad],
                lr=resolve_component_lr(self.trainer,'image_encoder_lr',label='MOSS Qwen vision'),name='image_encoder',component='vision_encoder'))
        return groups

    def grad_norm_components(self):
        return {id(parameter):group['component'] for group in self.arch_param_groups() for parameter in group['params']}

    def write_checkpoint(self,step,epoch,output_path):
        import json
        from pathlib import Path
        from core.models.common.quantized_export import ShardWriter,DEFAULT_EXPORT_SHARD_BYTES
        from core.models.moss_image.model import CONFIG_FIELDS
        model=self.trainer.transformer
        from core.models.moss_image.owned_weights import require_floating
        require_floating(self.trainer,label='MOSS full export')
        paths=self.trainer.moss_image_component_paths
        locators={key:str(Path(paths[key]).resolve()) for key in ('text_encoder','vae')}
        from core.models.moss_image.full_text import export_metadata
        text_metadata=export_metadata(self.trainer)
        from core.training.vae_swap import swap_metadata
        swapped,bundled,codec_metadata=swap_metadata(self.trainer)
        if swapped is None:
            from api.param_defaults import resolve_bundle_vae
            bundled=resolve_bundle_vae(getattr(self.trainer,'bundle_vae',None),'moss_image')
            if bundled:
                from core.models.moss_image.codec_artifact import native_metadata
                codec_metadata=native_metadata(self.trainer.vae)
        if (not text_metadata and not Path(locators['text_encoder']).is_dir()) or swapped is None and not bundled and not Path(locators['vae']).is_dir():
            raise ValueError('MOSS full checkpoint requires resolvable local TE/VAE component locators')
        config={key:model.config[key] for key in CONFIG_FIELDS}
        metadata=dict(model_type='moss_image',moss_image_config=json.dumps(config),step=str(step),epoch=str(epoch),
            moss_full_dequantized_from_int8=str(bool(getattr(self.trainer,'moss_full_dequantized_from_int8',False))).lower())
        from core.models.moss_image.schedule_free_export import metadata as sf_metadata
        metadata.update(sf_metadata(self.trainer))
        from core.models.moss_image.reference_training import metadata as reference_metadata
        metadata.update(reference_metadata(self.trainer))
        from core.models.moss_image.fp8_full import metadata as fp8_full_metadata
        metadata.update(fp8_full_metadata(self.trainer))
        from core.models.moss_image.residual_unet import model_topology_metadata
        metadata.update(model_topology_metadata(model))
        from core.models.components.spatial_swap import artifact_metadata
        metadata.update(codec_metadata)
        rebound=getattr(model,'_moss_decoder_rebind_raw',None)
        if rebound is not None:
            from core.models.moss_image.decoder_rebind import KEY as decoder_key,summary as decoder_summary
            metadata[decoder_key]=rebound
            decoder_summary(metadata)
        metadata.update(artifact_metadata(model))
        from core.models.components.native_codec_io import metadata as native_io_metadata
        metadata.update(native_io_metadata(model))
        from core.models.moss_image.native_io_conversion import migration_metadata
        metadata.update(migration_metadata(model))
        from core.models.moss_image.optimizer_warmstart import metadata as warmstart_metadata
        metadata.update(warmstart_metadata(model))
        from core.models.components.local_refiner import metadata_for
        from core.models.moss_image.local_refiner import validate_export
        validate_export(model,metadata)
        metadata.update(metadata_for(model))
        metadata.update(text_metadata)
        from core.models.moss_image.execution import metadata_for as execution_metadata
        metadata.update(execution_metadata(model))
        from core.models.moss_image.materialization import KEY as materialization_key,summary as materialization_summary
        if hasattr(model,'_moss_weight_materialization_raw'):
            metadata[materialization_key]=model._moss_weight_materialization_raw
            materialization_summary(metadata)
        from core.models.moss_image.convrot_training import checkpoint_metadata as convrot_metadata
        metadata.update(convrot_metadata(self.trainer))
        from core.models.moss_image.partition_global import metadata_for as global_metadata
        metadata.update(global_metadata(model))
        from core.models.moss_image.external_artifact import payload as external_payload
        external,external_metadata=external_payload(self.trainer)
        metadata.update(external_metadata)
        writer=ShardWriter(str(output_path),metadata,DEFAULT_EXPORT_SHARD_BYTES)
        try:
            from core.models.moss_image.target_channel_io import precise_tensor
            from core.models.moss_image.fp8_full import state_items,precise_key as fp8_precise_key
            for key,value in state_items(self.trainer):
                dtype=self.trainer.output_dtype if value.is_floating_point() and not fp8_precise_key(key,getattr(self.trainer,'_moss_fp8_record',None)) and not precise_tensor(key) and key!='rope.bands' and not key.endswith('.weight_scale') and not key.startswith(('rewiring_preservation.','rewiring_detail_gates.','rewiring_multiscale.','latent_detail_refiner.','moss_partition_global_adapter.')) else value.dtype
                writer.add(key,value.detach().to(device='cpu',dtype=dtype,copy=True).contiguous())
            if text_metadata:
                for key,value in self.trainer.text_encoder.state_dict().items():
                    writer.add('text_encoder.'+key,value.detach().to(device='cpu',dtype=self.trainer.output_dtype if value.is_floating_point() and not key.endswith('.weight_scale') else value.dtype,copy=True).contiguous())
            for key,value in external.items():writer.add(key,value)
            if bundled:
                vae=getattr(self.trainer.vae,'inner',self.trainer.vae)
                for key,value in vae.state_dict().items():
                    writer.add('vae.'+key,value.detach().to(device='cpu',copy=True).contiguous())
            written=Path(writer.close())
        except BaseException:
            writer.abort()
            raise
        locator_record={'format':'moss-components-v1',**locators}
        if text_metadata:locator_record.update(format='moss-components-v2',tokenizer=str(Path(paths['tokenizer']).resolve()))
        written.with_name(written.name+'.components.json').write_text(json.dumps(locator_record,indent=2)+'\n')
        return written
