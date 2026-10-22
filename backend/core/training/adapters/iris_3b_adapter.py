"""Full Iris transformer ownership and strict native artifact writing."""

from pathlib import Path
from api.param_defaults import TRAINING_DEFAULTS

from core.training.adapters.base_adapter import (
    BaseFullParameterAdapter, BaseLoRAAdapter, reject_quantized_base, resolve_component_lr)


def bridge_policy(trainer):
    choice = trainer.config.get('train_adapter', TRAINING_DEFAULTS['train_adapter'])
    enabled = bool(trainer.train_unet) if choice is None else choice
    separate = choice is not None or trainer.config.get('adapter_lr', TRAINING_DEFAULTS['adapter_lr']) is not None
    return enabled, separate


def bridge_lr(trainer):
    value = trainer.config.get('adapter_lr', TRAINING_DEFAULTS['adapter_lr'])
    return float(value) if value is not None else resolve_component_lr(trainer, 'unet_lr', label='Iris bridge')


class Iris3BFullParameterAdapter(BaseFullParameterAdapter):
    def prepare_models_for_training(self):
        trainer = self.trainer
        train_te = bool(getattr(trainer, "train_text_encoder", False) or
                        trainer.config.get("train_text_encoder", TRAINING_DEFAULTS["train_text_encoder"]))
        trainer.train_text_encoder = train_te
        if train_te:
            reject_quantized_base(trainer.text_encoder, model_label="Iris Qwen3-VL decoder")
        choice=trainer.config.get("full_finetune_dequantize_int8_base",TRAINING_DEFAULTS["full_finetune_dequantize_int8_base"])
        if type(choice) is not bool:raise ValueError("Iris full materialization requires a boolean opt-in")
        from core.models.iris_3b.training_quantization import packed_contract
        if choice and packed_contract(trainer.transformer) is not None:
            from core.models.iris_3b.quantization import materialize_model
            device=next(trainer.transformer.parameters()).device
            trainer.transformer.to("cpu")
            try:materialize_model(trainer.transformer,trainer.weight_dtype)
            finally:trainer.transformer.to(device)
        reject_quantized_base(trainer.transformer, model_label="Iris-3B")
        trainer.transformer.requires_grad_(bool(trainer.train_unet)).train()
        trainer.transformer.y_embedder.requires_grad_(bridge_policy(trainer)[0])
        trainer.text_encoder.requires_grad_(train_te).train(train_te)
        if train_te and trainer.gradient_checkpointing:
            trainer.text_encoder.gradient_checkpointing_enable()
        from core.models.iris_3b.full_vision_training import prepare
        prepare(trainer)

    def grad_norm_components(self):
        from .base_adapter import LORA_COMPONENT_VISION_ENCODER
        vision = getattr(self.trainer, 'iris_3b_vision', None)
        return {} if vision is None else {id(p): LORA_COMPONENT_VISION_ENCODER for p in vision.parameters()}

    def arch_param_groups(self):
        owner = self.trainer
        reject_quantized_base(owner.transformer, model_label="Iris-3B")
        _, separate = bridge_policy(owner)
        base, bridge = [], []
        for name, parameter in owner.transformer.named_parameters():
            if parameter.requires_grad:
                (bridge if separate and name.startswith('y_embedder.') else base).append(parameter)
        groups = []
        if base:
            groups.append({'params':base, 'lr':resolve_component_lr(owner, 'unet_lr', label='Iris transformer'),
                           'name':'unet', 'component':'unet'})
        if bridge:
            groups.append({'params':bridge, 'lr':bridge_lr(owner), 'name':'adapter', 'component':'adapter'})
        text_params = [parameter for parameter in owner.text_encoder.parameters() if parameter.requires_grad]
        if text_params:
            groups.append({"params": text_params,
                "lr": resolve_component_lr(owner, "text_encoder_1_lr", "text_encoder_lr", label="Iris Qwen3-VL decoder"),
                "name": "text_encoder_1", "component": "text_encoder_1"})
        from core.models.iris_3b.full_vision_training import parameter_group
        vision_group = parameter_group(owner)
        if vision_group is not None:
            groups.append(vision_group)
        if not groups:
            raise ValueError("Iris full training has no selected parameters")
        return groups

    def write_checkpoint(self, step, epoch, output_path):
        from core.models.iris_3b.loader import save_model
        path = Path(output_path)
        if path.is_dir():
            path = path/f"iris_3b_step_{step}.safetensors"
        elif path.suffix != ".safetensors":
            path = Path(str(path)+".safetensors")
        path.parent.mkdir(parents=True, exist_ok=True)
        from core.models.iris_3b.text_artifacts import decoder_artifact
        encoder = self.trainer.iris_3b_encoder
        bundled = self.trainer.train_text_encoder or bool(getattr(encoder, "_iris_decoder_checkpoint_identity", ""))
        from core.models.iris_3b.training_references import reference_capable
        reference = reference_capable(encoder)
        return Path(save_model(self.trainer.transformer, self.trainer.iris_3b_config,
                               path, dtype=getattr(self.trainer, "output_dtype", None),
                               reference_encoder=encoder if reference else None,
                               text_decoder=decoder_artifact(encoder.decoder) if bundled and not reference else None,
                               extra_metadata={"step":str(step), "epoch":str(epoch)}))


class Iris3BLoRAAdapter(BaseLoRAAdapter):
    def build_branch(self,original_module,lora_name,dtype=None):
        branch=super().build_branch(original_module,lora_name,dtype)
        branch.in_features=original_module.in_features
        branch.out_features=original_module.out_features
        return branch

    def apply_lora_to_unet(self,lora_layers):
        from core.models.iris_3b.lora import iter_lora_slots,flatten_to_key
        from core.adapters import is_adapter_covered
        from .base_adapter import LORA_COMPONENT_UNET, LORA_COMPONENT_ADAPTER
        owner=self.trainer
        train_bridge, separate_bridge = bridge_policy(owner)
        from core.models.iris_3b.training_quantization import packed_contract,pin_dequantized
        owner.iris_packed_base_training=packed_contract(owner.transformer)
        if self.adapter_spec.weight_decompose and owner.iris_packed_base_training is not None:
            raise ValueError("Iris DoRA/DoHa/DoKr requires a floating base; materialize before training")
        pin_dequantized(owner.transformer)
        owner.transformer.requires_grad_(False).train()
        owner.text_encoder.requires_grad_(False).eval()
        count=0
        for parent,attribute,path in list(iter_lora_slots(owner.transformer)):
            is_bridge = path.startswith('y_embedder.')
            if not (train_bridge if is_bridge else owner.train_unet):
                continue
            original=getattr(parent,attribute)
            if is_adapter_covered(original):continue
            name=flatten_to_key(path)
            branch=self.build_branch(original,name)
            setattr(parent,attribute,branch)
            component = LORA_COMPONENT_ADAPTER if is_bridge and separate_bridge else LORA_COMPONENT_UNET
            self.register_lora_layer(lora_layers,name,branch,component)
            count+=1
        from core.models.iris_3b.partition_global import register_training_payload
        register_training_payload(self,lora_layers)
        if not count:raise ValueError("Iris adapter has no selected Linear targets")
        return count

    def apply_lora_to_text_encoders(self,lora_layers):
        from core.models.iris_3b.lora import iter_text_lora_slots, flatten_to_key
        from core.adapters import is_adapter_covered
        from .base_adapter import LORA_COMPONENT_TEXT_ENCODER_1
        owner = self.trainer
        reject_quantized_base(owner.text_encoder, model_label="Iris Qwen3-VL decoder")
        if not lora_layers:
            owner.transformer.requires_grad_(False).train()
        owner.text_encoder.requires_grad_(False).train()
        count = 0
        for parent, attribute, path in list(iter_text_lora_slots(owner.text_encoder)):
            original = getattr(parent, attribute)
            if is_adapter_covered(original):
                continue
            name = flatten_to_key(path, "text_encoder")
            branch = self.build_branch(original, name)
            setattr(parent, attribute, branch)
            self.register_lora_layer(lora_layers, name, branch, LORA_COMPONENT_TEXT_ENCODER_1)
            count += 1
        if not count:
            raise ValueError("Iris text adapter has no selected dense decoder Linear targets")
        if getattr(owner, "gradient_checkpointing", False):
            owner.text_encoder.gradient_checkpointing_enable()
            owner.text_encoder.enable_input_require_grads()
        return count

    def arch_param_groups(self,lora_layers):
        from .base_adapter import LORA_COMPONENT_UNET, LORA_COMPONENT_ADAPTER, LORA_COMPONENT_TEXT_ENCODER_1
        return self.component_param_groups(lora_layers,{
            LORA_COMPONENT_UNET:lambda:resolve_component_lr(self.trainer,"unet_lr",label="Iris adapter"),
            LORA_COMPONENT_ADAPTER:lambda:bridge_lr(self.trainer),
            LORA_COMPONENT_TEXT_ENCODER_1:lambda:resolve_component_lr(self.trainer,"text_encoder_1_lr","text_encoder_lr",label="Iris text adapter")})

    def save_checkpoint(self,lora_layers,step,epoch,output_path):
        if not any(cls.__name__=="ReLoRATrainer" for cls in type(self.trainer).__mro__):
            return super().save_checkpoint(lora_layers,step,epoch,output_path)
        from core.models.iris_3b.relora_artifacts import write_base
        self._relora_base_record=write_base(self.trainer,output_path,step,epoch)
        try:return super().save_checkpoint(lora_layers,step,epoch,output_path)
        finally:del self._relora_base_record

    def checkpoint_metadata(self,lora_layers,step,epoch):
        from core.models.iris_3b.training_quantization import checkpoint_metadata
        from core.models.iris_3b.residual_unet import model_topology_metadata
        import json
        from core.models.iris_3b.relora_artifacts import META_BASE
        from core.models.iris_3b.partition_global import metadata as global_metadata
        extra={META_BASE:json.dumps(self._relora_base_record,sort_keys=True)} if hasattr(self,"_relora_base_record") else {}
        if any(name.startswith("lora_te1_") for name in lora_layers):
            from core.models.iris_3b.lora import TEXT_ADAPTER_CONFIG
            from core.models.iris_3b.text_artifacts import decoder_config
            extra[TEXT_ADAPTER_CONFIG] = json.dumps(decoder_config(self.trainer.text_encoder.config),sort_keys=True)
        from core.models.iris_3b.reference_adapters import capture as reference_metadata
        extra.update(reference_metadata(self.trainer))
        return {**extra,**global_metadata(self.trainer.transformer),**model_topology_metadata(self.trainer.transformer),**checkpoint_metadata(self.trainer),"model_type":"iris_3b","modelspec.architecture":"iris_3b","format":"pt",
            "lora_rank":str(self.lora_rank),"lora_alpha":str(self.lora_alpha),
            "step":str(step),"epoch":str(epoch)}
