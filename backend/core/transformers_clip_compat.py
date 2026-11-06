"""diffusers single-file CLIP loading against transformers with a flat CLIPTextModel.

transformers 5.17 removed the ``text_model`` level from ``CLIPTextModel`` (the
module is now ``embeddings``/``encoder``/``final_layer_norm`` directly), while
diffusers' ``create_diffusers_clip_model_from_ldm`` still reads
``model.text_model`` and emits ``text_model.*`` keys. diffusers silently skips
keys the model does not have, so fixing only the attribute access would leave the
text encoder on meta. The flat class is loaded through a nested wrapper instead,
so the converted keys match, and the inner model is returned.

LoRA keeps canonical checkpoint names while remapping flat live CLIP targets.
Unsharded adapter loading uses PEFT's public injection/state APIs when the
installed Transformers loader requires unavailable PEFT tensor-parallel helpers.
"""

from transformers import CLIPTextConfig, CLIPTextModel
from transformers.models.clip.modeling_clip import CLIPPreTrainedModel
from functools import wraps
from inspect import signature


class _NestedCLIPTextModel(CLIPPreTrainedModel):
    config_class = CLIPTextConfig

    def __init__(self, config: CLIPTextConfig):
        super().__init__(config)
        self.text_model = CLIPTextModel(config)


def _clip_text_model_is_flat() -> bool:
    return "text_model" not in CLIPTextModel.__init__.__code__.co_names


def text_layers(encoder):
    install_lora_compat()
    return getattr(encoder,"text_model",encoder).encoder.layers


def install_lora_compat():
    if not _clip_text_model_is_flat():
        return
    import diffusers.loaders.lora_base as base
    import diffusers.loaders.lora_pipeline as pipeline
    original=base._load_lora_into_text_encoder
    if getattr(original,"_sushi_clip_lora_compat",False):
        return
    parameters=signature(original)
    @wraps(original)
    def load(*args,**kwargs):
        bound=parameters.bind(*args,**kwargs)
        encoder=bound.arguments['text_encoder']
        if isinstance(encoder,CLIPTextModel) and not hasattr(encoder,'text_model'):
            prefix=bound.arguments.get('prefix') or bound.arguments.get('text_encoder_name','text_encoder')
            def remap(mapping):
                if mapping is None:return None
                result={}
                for key,value in mapping.items():
                    mapped=key.replace(prefix+'.text_model.',prefix+'.',1) if key.startswith(prefix+'.text_model.') else key
                    if mapped in result:raise ValueError('CLIP LoRA contains duplicate flat and nested target keys')
                    result[mapped]=value
                return result
            for key in ('state_dict','network_alphas'):
                if key in bound.arguments:bound.arguments[key]=remap(bound.arguments[key])
            metadata=bound.arguments.get('metadata')
            if metadata:
                metadata=dict(metadata)
                for key in ('rank_pattern','alpha_pattern'):
                    if isinstance(metadata.get(key),dict):
                        metadata[key]={name.removeprefix('text_model.'):value for name,value in metadata[key].items()}
                if isinstance(metadata.get('target_modules'),(list,tuple)):
                    metadata['target_modules']=[name.removeprefix('text_model.') for name in metadata['target_modules']]
                bound.arguments['metadata']=metadata
        from peft.utils import save_and_load
        if hasattr(save_and_load,'_maybe_shard_state_dict_for_tp'):
            return original(*bound.args,**bound.kwargs)
        # Transformers' new loader imports TP-only PEFT helpers even for unsharded CLIP.
        sentinel=object()
        previous=encoder.__dict__.get('load_adapter',sentinel)
        def load_adapter(*,adapter_name,adapter_state_dict,peft_config,low_cpu_mem_usage=False,**options):
            if options.get('hotswap') or getattr(encoder,'_tp_plan',None):
                raise ValueError('This CLIP/PEFT combination requires unsharded, non-hotswap adapter loading')
            if adapter_name in getattr(encoder,'peft_config',{}):
                raise ValueError('CLIP adapter name is already loaded: '+adapter_name)
            from peft import inject_adapter_in_model
            from peft.utils.save_and_load import set_peft_model_state_dict
            inject_adapter_in_model(peft_config,encoder,adapter_name,low_cpu_mem_usage=low_cpu_mem_usage)
            result=set_peft_model_state_dict(encoder,adapter_state_dict,adapter_name=adapter_name,
                low_cpu_mem_usage=low_cpu_mem_usage)
            encoder._hf_peft_config_loaded=True
            for name,parameter in encoder.named_parameters():
                if f'.{adapter_name}.' in name:parameter.requires_grad_(False)
            return result
        encoder.load_adapter=load_adapter
        try:
            return original(*bound.args,**bound.kwargs)
        finally:
            if previous is sentinel:del encoder.load_adapter
            else:encoder.load_adapter=previous
    load._sushi_clip_lora_compat=True
    base._load_lora_into_text_encoder=load
    pipeline._load_lora_into_text_encoder=load


def install() -> None:
    install_lora_compat()
    if not _clip_text_model_is_flat():
        return

    import diffusers.loaders.single_file as single_file
    import diffusers.loaders.single_file_utils as single_file_utils

    original = single_file_utils.create_diffusers_clip_model_from_ldm
    if getattr(original, "_sushi_flat_clip_compat", False):
        return

    def create_diffusers_clip_model_from_ldm(cls, checkpoint, *args, **kwargs):
        if cls is not CLIPTextModel:
            return original(cls, checkpoint, *args, **kwargs)
        return original(_NestedCLIPTextModel, checkpoint, *args, **kwargs).text_model

    create_diffusers_clip_model_from_ldm._sushi_flat_clip_compat = True
    single_file_utils.create_diffusers_clip_model_from_ldm = create_diffusers_clip_model_from_ldm
    single_file.create_diffusers_clip_model_from_ldm = create_diffusers_clip_model_from_ldm
