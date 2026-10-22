"""Iris-specific control ownership and artifact lifecycle for the native RGB trainer."""
import math
import torch
from api.param_defaults import TRAINING_DEFAULTS
from .base_controlnet_adapter import BaseControlNetAdapter
from core.models.iris_3b.control_network import IrisLLLiteControl
from core.models.iris_3b.standard_control import IrisStandardControl
from core.models.iris_3b.control_artifacts import (load_control,save_control,restore_control,validate_base)


class Iris3BControlAdapter(BaseControlNetAdapter):
    def __init__(self,trainer,controlnet_type,conditioning_channels):
        from core.models.iris_3b.vendor.models import IrisDiT
        if not isinstance(trainer.transformer,IrisDiT):raise ValueError("Iris control requires its native transformer")
        if controlnet_type not in ("lllite","standard"):raise ValueError("Iris control type requires standard or lllite")
        if type(conditioning_channels) is not int or conditioning_channels not in (3,4):
            raise ValueError("Iris control requires RGB or RGB plus known mask")
        super().__init__(trainer,controlnet_type,conditioning_channels)
        self.checkpoint_metadata=None

    def create_controlnet(self,init_from_unet,pretrained_path):
        if type(init_from_unet) is not bool:raise ValueError("Iris control init_from_unet requires a boolean")
        model=self.trainer.transformer
        if any(parameter.requires_grad for parameter in model.parameters()):
            raise ValueError("Iris control requires all base transformer parameters frozen")
        dimensions=dict(input_channels=self.conditioning_channels,
            conditioning_channels=self.trainer.lllite_conditioning_channels)
        if self.controlnet_type=="lllite":dimensions["rank"]=self.trainer.lllite_rank
        device="cpu" if self.trainer.blocks_to_swap else next(model.parameters()).device;dtype=self.trainer.weight_dtype
        if dtype not in (torch.float32,torch.float16,torch.bfloat16):raise ValueError("Iris control requires a floating training dtype")
        if pretrained_path:
            control,self.checkpoint_metadata=load_control(pretrained_path,model,device=device,dtype=dtype,dimensions=dimensions)
        elif self.controlnet_type=="standard":
            control=IrisStandardControl(model,**dimensions,init_from_base=init_from_unet).to(device=device,dtype=dtype)
        else:
            control=IrisLLLiteControl(model,**dimensions).to(device=device,dtype=dtype)
        from core.models.iris_3b.conditioning_contract import validate_conditioning
        validate_conditioning(control,getattr(self.trainer,'iris_3b_encoder',None))
        from core.models.iris_3b.reference_adapters import validate_generation,enabled
        validate_generation(self.trainer.iris_3b_encoder,getattr(control,'_iris_reference_metadata',{}),image_prefix=enabled(self.trainer))
        artifact=getattr(control,'_iris_text_decoder_artifact',None)
        if artifact is not None:
            from core.models.iris_3b.text_artifacts import restore_component
            restore_component(self.trainer.iris_3b_encoder,artifact)
        control.train().requires_grad_(True)
        if isinstance(control,IrisStandardControl):
            control.branch.final_layer.requires_grad_(False)
            for name in ("ac_selective_every","_training_gradient_checkpointing_blocks","_iris_checkpoint_offload","_iris_checkpoint_swap_start"):
                if hasattr(model,name):setattr(control.branch,name,getattr(model,name))
            from core.models.iris_3b.attention import install_attention
            install_attention(control.branch,getattr(self.trainer,"attention_backend",TRAINING_DEFAULTS["attention_backend"]),
                query_chunk_tokens=self.trainer.config.get("qwen_full_kv_query_chunk_tokens",TRAINING_DEFAULTS["qwen_full_kv_query_chunk_tokens"]))
        if self.trainer.blocks_to_swap:
            if isinstance(control,IrisStandardControl):
                from core.training.model_staging import stage_block_model
                from core.models.iris_3b.training_memory import block_layers
                stage_block_model(control,block_layers(control.branch),self.trainer.blocks_to_swap,self.trainer.device)
            else:control.to(self.trainer.device)
        return control

    def setup_trainable_parameters(self,controlnet):
        validate_base(controlnet,self.trainer.transformer)
        if any(p.requires_grad for p in self.trainer.transformer.parameters()):
            raise ValueError("Iris control requires all base transformer parameters frozen")
        if any(not p.requires_grad and not (isinstance(controlnet,IrisStandardControl) and name.startswith("branch.final_layer."))
               for name,p in controlnet.named_parameters()):
            raise ValueError("Iris control unexpectedly frozen trainable parameters")
        params=[p for p in controlnet.parameters() if p.requires_grad]
        base_ids={id(p) for p in self.trainer.transformer.parameters()}
        if not params or any(not p.requires_grad or id(p) in base_ids for p in params):
            raise ValueError("Iris control optimizer must own only trainable control parameters")
        rate=self.trainer.unet_lr
        if isinstance(rate,bool) or not isinstance(rate,(int,float)) or not math.isfinite(rate) or rate<=0:
            raise ValueError("Iris control learning rate must be a finite positive number")
        groups=[dict(params=params,lr=rate,name="controlnet",component="controlnet")]
        if getattr(self.trainer,"train_text_encoder",TRAINING_DEFAULTS["train_text_encoder"]):
            from .base_adapter import resolve_component_lr,reject_quantized_base
            reject_quantized_base(self.trainer.text_encoder,model_label='Iris Control Qwen3-VL decoder')
            text=[p for p in self.trainer.text_encoder.parameters() if p.requires_grad]
            owned_ids=base_ids|{id(parameter) for parameter in params}
            if not text or any(id(p) in owned_ids for p in text):
                raise ValueError('Iris Control decoder optimizer ownership disagrees')
            groups.append(dict(params=text,
                lr=resolve_component_lr(self.trainer,'text_encoder_1_lr','text_encoder_lr',label='Iris Control decoder'),
                name='text_encoder_1',component='text_encoder_1'))
        from core.training.repa import projector_param_groups
        groups.extend(projector_param_groups(self.trainer,label="Iris Control"))
        return groups

    def save_checkpoint(self,controlnet,step,epoch,output_path):
        encoder=getattr(self.trainer,"iris_3b_encoder",None)
        bundled=getattr(self.trainer,"train_text_encoder",TRAINING_DEFAULTS["train_text_encoder"]) or bool(getattr(encoder,'_iris_decoder_checkpoint_identity',None))
        from core.models.iris_3b.text_artifacts import decoder_artifact
        from core.models.iris_3b.conditioning_contract import conditioning_contract
        from core.models.iris_3b.reference_adapters import capture
        spec=save_control(controlnet,self.trainer.transformer,output_path,step=step,epoch=epoch,
                            text_decoder=decoder_artifact(encoder.decoder) if bundled else None,
                            text_conditioning=conditioning_contract(encoder) if encoder is not None else None,
                            training_text_encoder=getattr(self.trainer,"train_text_encoder",TRAINING_DEFAULTS["train_text_encoder"]),
                            reference_metadata=capture(self.trainer))

        from core.models.iris_3b.control_projector_artifacts import save_projector
        save_projector(self.trainer,output_path,step,epoch)
        return spec

    def load_checkpoint(self,controlnet,checkpoint_path):
        from core.models.iris_3b.control_artifacts import _parse
        from core.models.iris_3b.control_projector_artifacts import prepare_projector
        from safetensors import safe_open
        with safe_open(str(checkpoint_path),framework='pt',device='cpu') as handle:spec=_parse(handle.metadata() or {},self.trainer.transformer)
        prepared=prepare_projector(self.trainer,checkpoint_path,spec['step'],spec['epoch'])
        self.checkpoint_metadata=restore_control(controlnet,self.trainer.transformer,checkpoint_path,
            text_encoder=getattr(self.trainer,"iris_3b_encoder",None),require_text_decoder=getattr(self.trainer,"train_text_encoder",TRAINING_DEFAULTS["train_text_encoder"]),
            require_conditioning=getattr(self.trainer,"train_text_encoder",TRAINING_DEFAULTS["train_text_encoder"]),reference_owner=self.trainer)
        if prepared is not None:self.trainer.repa_projector.load_state_dict(prepared,strict=True)
        return self.checkpoint_metadata["step"]

    def make_context(self,controlnet,condition_images):
        if any(p.requires_grad for p in self.trainer.transformer.parameters()):
            raise ValueError("Iris control requires all base transformer parameters frozen")
        if (not isinstance(condition_images,torch.Tensor) or not condition_images.is_floating_point()
                or not torch.isfinite(condition_images).all() or (condition_images<0).any() or (condition_images>1).any()):
            raise ValueError("Iris control conditioning requires finite floating RGB[/known-mask] in [0,1]")
        parameter=next(controlnet.parameters())
        condition=condition_images.to(device=parameter.device,dtype=parameter.dtype)
        return controlnet.context(condition,strength=1.)

    def predict(self,controlnet,noisy_pixels,timesteps,text_embeddings,condition_images,*,y_mask=None,partition_input=None):
        context=self.make_context(controlnet,condition_images)
        return self.trainer.transformer(noisy_pixels,timesteps,text_embeddings,y_mask=y_mask,
            partition_input=partition_input,control_context=context)

    def controlnet_forward(self,controlnet,noisy_latents,timesteps,text_embeddings,condition_images,added_cond_kwargs=None):
        raise ValueError("Iris control requires native RGB predict; UNet down/mid residual execution is unsupported")
