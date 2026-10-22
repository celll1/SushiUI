"""Native Iris Control lifecycle and pre-load runner configuration gates."""
import inspect
import json
from pathlib import Path

from api.param_defaults import TRAINING_DEFAULTS
from safetensors import SafetensorError
from core.model_loader import ModelLoader
from .base_trainer import BaseTrainer, FUSED_BACKWARD_OPTIMIZERS, _checkpoint_step_from_name
from .controlnet_trainer import ControlNetTrainer
from .adapters.iris_3b_control_adapter import Iris3BControlAdapter


def validate_control_configuration(train, control, *, topology=None):
    """Run before loading the base for both generated YAML and direct construction."""
    if control.get("type", TRAINING_DEFAULTS["controlnet_type"]) not in ("lllite","standard"):
        raise ValueError("Iris control type requires standard or lllite")
    from core.models.iris_3b.blockskip import validate as validate_blockskip
    validate_blockskip(dict(train,training_method="controlnet"))
    from core.models.iris_3b.training_contract import validate_token_routing,validate_stochastic_depth
    validate_token_routing(train)
    validate_stochastic_depth(train)
    if train.get("dit_rewiring_mode", TRAINING_DEFAULTS["dit_rewiring_mode"]) == "configure":
        raise ValueError("Iris Control requires inherited topology; use a saved native topology or U-Net base checkpoint")
    for key in ("blocks_to_swap", "num_optimizer_groups"):
        value=train.get(key,TRAINING_DEFAULTS[key])
        if type(value) is not int or value < 0:
            raise ValueError(f"Iris control {key} requires a nonnegative integer")
    from core.models.iris_3b.partition_training import config_value
    from core.models.iris_3b.partition_memory import hybrid_swap_enabled
    if (not config_value(train,"training_enabled") and not hybrid_swap_enabled(train,topology)
            and control.get("type",TRAINING_DEFAULTS["controlnet_type"])=="standard"
            and train.get("blocks_to_swap",TRAINING_DEFAULTS["blocks_to_swap"])
            and not train.get("num_optimizer_groups",TRAINING_DEFAULTS["num_optimizer_groups"])
            and str(train.get("optimizer",TRAINING_DEFAULTS["optimizer"])).lower() not in FUSED_BACKWARD_OPTIMIZERS):
        raise ValueError("Iris Standard block swap requires optimizer groups or a fused-backward optimizer")
    from core.models.iris_3b.training_contract import validate_compile_options
    validate_compile_options(train)
    if train.get("bucket_strategy",TRAINING_DEFAULTS["bucket_strategy"]) not in ("resize","crop","random_crop"):
        raise ValueError("Iris Control requires resize, crop or random_crop image geometry")
    dimensions=("lllite_conditioning_channels", "lllite_rank") if control.get("type",TRAINING_DEFAULTS["controlnet_type"])=="lllite" else ("lllite_conditioning_channels",)
    for key in dimensions:
        value=control.get(key,TRAINING_DEFAULTS[key])
        if type(value) is not int or value < 1:
            raise ValueError(f"Iris control {key} requires a positive integer")
    if type(control.get("init_from_unet",TRAINING_DEFAULTS["controlnet_init_from_unet"])) is not bool:
        raise ValueError("Iris control init_from_unet requires a boolean")
    if control.get("condition_cache_mode",TRAINING_DEFAULTS["condition_cache_mode"]) not in ("on_the_fly","pre_generate"):
        raise ValueError("Iris control condition_cache_mode requires on_the_fly or pre_generate")
    if control.get("conditioning_mode",TRAINING_DEFAULTS["conditioning_mode"]) not in ("preprocessor","outpaint"):
        raise ValueError("Iris control conditioning_mode requires preprocessor or outpaint")
    from core.models.iris_3b.condition_cache import processors
    names=processors(control.get("condition_preprocessors"))
    if names and control.get("conditioning_mode",TRAINING_DEFAULTS["conditioning_mode"])=="outpaint":
        raise ValueError("Iris outpaint conditioning cannot combine with image preprocessors")
    if (train.get("danbooru_aug_enable",TRAINING_DEFAULTS["danbooru_aug_enable"])
            and control.get("conditioning_mode",TRAINING_DEFAULTS["conditioning_mode"])=="preprocessor" and not names):
        raise ValueError("Iris online Control images require at least one condition preprocessor")


class Iris3BControlTrainer(ControlNetTrainer):
    supports_mask_lllite = True

    def __init__(self, **kwargs):
        if ModelLoader.detect_model_type(kwargs.get("model_path")) != "iris_3b":
            raise ValueError("Iris control trainer requires an Iris base package")
        config = dict(kwargs.get("train_config") or {})
        for key in ("text_encoder_lr", "text_encoder_1_lr"):
            if key not in kwargs and key in config:kwargs[key]=config[key]
        checked = dict(config)
        for key in ("blocks_to_swap", "num_optimizer_groups", "tread_enable", "blockskip_enable",
                    "dit_partition_training_enabled", "qwen_partition_training_enabled"):
            if key in kwargs: checked[key] = kwargs[key]
        control=dict(kwargs, type=kwargs.get("controlnet_type",TRAINING_DEFAULTS["controlnet_type"]))
        topology=None
        if checked.get('blocks_to_swap',TRAINING_DEFAULTS['blocks_to_swap']):
            from core.models.iris_3b.loader import inspect_package
            from core.rewiring.artifacts import read_artifact_topology
            _,weights,prefixed=inspect_package(kwargs['model_path'])
            topology=read_artifact_topology(weights) if prefixed else None
        validate_control_configuration(checked,control,topology=topology)
        if (checked.get("tread_enable",TRAINING_DEFAULTS["tread_enable"]) and checked.get("tread_drop_ratio",TRAINING_DEFAULTS["tread_drop_ratio"])
                or checked.get("block_skip_rate",TRAINING_DEFAULTS["block_skip_rate"])
                or checked.get("blockskip_enable",TRAINING_DEFAULTS["blockskip_enable"])):
            from core.models.iris_3b.loader import inspect_package
            from core.rewiring.artifacts import read_artifact_topology
            cfg,weights,prefixed=inspect_package(kwargs["model_path"])
            from core.models.iris_3b.training_contract import validate_token_routing
            validate_token_routing(checked,cfg.model.depth)
            from core.models.iris_3b.blockskip import validate as validate_blockskip
            validate_blockskip(dict(checked,training_method="controlnet"),cfg.model.depth)
            if checked.get("dit_rewiring_mode")=="configure" or checked.get("dit_rewiring_spec") or prefixed and read_artifact_topology(weights) is not None:
                raise ValueError("Iris Control TREAD/stochastic depth/folded BlockSkip requires native topology; residual/hybrid integration is pending")
        config["training_method"] = "controlnet"
        kwargs["train_config"] = config
        super().__init__(**kwargs)
        if not self.is_iris_3b:
            raise ValueError("Iris control loaded a different architecture")
        self.log_prefix = "[Iris Control Trainer]"
        from core.models.iris_3b.training_memory import setup_control_block_swap
        try:
            setup_control_block_swap(self)
        except BaseException:
            try:self.cleanup()
            except Exception as error:print(f"{self.log_prefix} WARNING: Initialization cleanup failed: {error}")
            raise

    def _layer_offload_conductors(self):
        conductors=super()._layer_offload_conductors()
        branch=getattr(self,"_iris_control_branch_offloader",None)
        if branch is not None and branch not in conductors:conductors.append(branch)
        return conductors

    def _freeze_base_models(self):
        train_te=self.train_text_encoder
        super()._freeze_base_models()
        self.transformer.requires_grad_(False).eval()
        # Frozen bases still build a backward graph for native control gradients.
        self.transformer._iris_control_checkpoint_replay = self.gradient_checkpointing
        self.train_unet=self.train_image_encoder=False
        self.train_text_encoder=train_te
        if train_te:
            from .adapters.base_adapter import reject_quantized_base
            reject_quantized_base(self.text_encoder,model_label='Iris Control Qwen3-VL decoder')
            self.text_encoder.requires_grad_(True).train()
            if self.gradient_checkpointing:self.text_encoder.gradient_checkpointing_enable()

    def _repa_resume_sidecar_path(self):
        if getattr(self,'resume_from_checkpoint',None):return None
        return super()._repa_resume_sidecar_path()

    def _create_adapter(self):
        if not self.is_iris_3b:
            raise ValueError("Iris control adapter requires an Iris transformer")
        self.adapter = Iris3BControlAdapter(self, self.controlnet_type, self.conditioning_channels)

    def _setup_fused_optimizer_groups(self, optimizer_type, total_steps, lr_scheduler_type):
        configured_rate=self.learning_rate
        self.learning_rate=self.unet_lr
        try:
            return super()._setup_fused_optimizer_groups(optimizer_type,total_steps,lr_scheduler_type)
        finally:
            self.learning_rate=configured_rate

    def get_outpaint_planner(self):
        from .crop_planner import OutpaintControlPlanner
        if self._outpaint_planner is None or self._outpaint_planner.seed != self.run_seed:
            self._outpaint_planner=OutpaintControlPlanner(seed=self.run_seed,
                min_area=self.outpaint_crop_min_area,max_area=self.outpaint_crop_max_area,
                edge_anchor_prob=self.outpaint_edge_anchor_prob,corner_anchor_prob=self.outpaint_corner_anchor_prob,
                edge_feather_min_px=self.outpaint_edge_feather_min_px,edge_feather_max_px=self.outpaint_edge_feather_max_px)
        return self._outpaint_planner

    def save_checkpoint(self, step, epoch):
        path = self.output_dir / f"{self.run_name}_step_{step:06d}.safetensors"
        from core.models.iris_3b.control_bundle import required
        if required(self):
            from core.models.iris_3b.control_bundle import bundle_path
            bundle_path(path).unlink(missing_ok=True)
        self.adapter.save_checkpoint(self.controlnet, step, epoch, path)

    def _save_ema_checkpoint(self,step,epoch):
        super()._save_ema_checkpoint(step,epoch)
        from core.models.iris_3b.control_bundle import required
        if required(self):
            from core.models.iris_3b.control_bundle import publish_bundle
            publish_bundle(self.output_dir/f'{self.run_name}_step_{step:06d}.safetensors',self,step,epoch)

    def _estimate_checkpoint_set_bytes(self,parts):
        """Include frozen bundled components in the first-save budget."""
        from .base_trainer import all_optimizers
        from .checkpoint_space import estimate_set_bytes
        parameters={id(p):p for optimizer in all_optimizers(self)
                    for group in optimizer.param_groups for p in group['params']}
        pending=(sum(p.grad.numel()*p.grad.element_size() for p in parameters.values() if p.grad is not None)
                 if getattr(self,'_concept_multiplier_active',False) else 0)
        measured=max((weights for weights,_ in parts),default=0)+max((state for _,state in parts),default=0)
        if measured:return measured+pending
        state_bytes=estimate_set_bytes(sum(p.numel() for p in parameters.values()),0,self.config.get('optimizer'))
        weights=sum(value.numel()*value.element_size() for value in self.controlnet.state_dict().values())
        owned={id(p) for p in self.controlnet.parameters()}
        encoder=self.iris_3b_encoder
        if self.train_text_encoder or getattr(encoder,'_iris_decoder_checkpoint_identity',None):
            weights+=sum(value.numel()*value.element_size() for value in encoder.decoder.state_dict().values())
            owned.update(id(p) for p in encoder.decoder.parameters())
        weights+=sum(p.numel()*p.element_size() for key,p in parameters.items() if key not in owned)
        total=weights+state_bytes+pending+1024**2
        if self.use_ema:
            total+=weights+sum(value.numel()*value.element_size() for value in self.ema_shadow.values())
        return total

    def _is_complete_controlnet_checkpoint(self, path):
        from core.models.iris_3b.control_artifacts import _read
        try:
            _, _, spec = _read(path, self.transformer, self.controlnet.control_dimensions)
            from core.models.iris_3b.control_projector_artifacts import prepare_projector
            prepare_projector(self,path,spec["step"],spec["epoch"])
            return _checkpoint_step_from_name(Path(path).name) == spec["step"]
        except (OSError, ValueError, RuntimeError, SafetensorError):
            return False

    def _find_latest_controlnet_checkpoint(self):
        incomplete_te=False
        rejection=None
        candidates = []
        for path in self.output_dir.glob(f"{self.run_name}_step_*.safetensors"):
            step = _checkpoint_step_from_name(path.name)
            if step is not None:
                candidates.append((step, path))
        for _, path in sorted(candidates, reverse=True):
            if self._is_complete_controlnet_checkpoint(path):
                from core.models.iris_3b.control_bundle import validate_bundle,bundle_path,requires_bundle_checkpoint,required
                if required(self) or bundle_path(path).is_file() or requires_bundle_checkpoint(path):
                    try:validate_bundle(path,self)
                    except Exception as error:
                        incomplete_te=True
                        if rejection is None:rejection=(path.name,str(error))
                        print(f'{self.log_prefix} Skipping incomplete Control TE bundle {path.name}: {error}')
                        continue
                return path
        from core.models.iris_3b.control_bundle import bundle_path,required
        if candidates and (required(self) or getattr(self,"repa_enable",False) or any(bundle_path(path).is_file() for _,path in candidates) or incomplete_te):
            detail=f": {rejection[0]}: {rejection[1]}" if rejection else ""
            raise ValueError("No complete compatible Iris Control TE bundle is available for latest resume"+detail)
        return None

    def _resume_controlnet_weights(self):
        if str(self.resume_from_checkpoint).lower()!='latest':
            from core.models.iris_3b.control_bundle import validate_bundle,bundle_path,requires_bundle_checkpoint,required
            path=self.output_dir/str(self.resume_from_checkpoint)
            if not path.exists():path=Path(self.resume_from_checkpoint)
            if required(self) or bundle_path(path).is_file() or path.is_file() and requires_bundle_checkpoint(path):validate_bundle(path,self)
        super()._resume_controlnet_weights()
        path = getattr(self, "_loaded_checkpoint_path", None)
        if path is None:
            return
        # Sidecars and the control artifact must describe the same update boundary.
        step = self.adapter.checkpoint_metadata["step"]
        if _checkpoint_step_from_name(Path(path).name) != step:
            raise ValueError("Iris control checkpoint filename and metadata step disagree")
        state_path = Path(path).with_name(Path(path).stem + "_state.json")
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state.get("global_step") != step:
                raise ValueError("Iris control checkpoint and training state step disagree")
            seed = state.get("iris_control_condition_seed")
            if seed is not None:
                if type(seed) is not int or seed < 0:
                    raise ValueError("Iris control condition seed requires a nonnegative integer")
                self.run_seed = seed

    def _cleanup_old_checkpoints(self, max_step_saves_to_keep):
        return BaseTrainer._cleanup_old_checkpoints(self, max_step_saves_to_keep)

    def condition_provider(self):
        if not hasattr(self,"_iris_condition_provider"):
            from core.models.iris_3b.condition_cache import IrisConditionProvider
            self._iris_condition_provider=IrisConditionProvider(self.condition_preprocessors,
                self.condition_cache_mode,self.output_dir,self.run_seed)
        self._iris_condition_provider.seed = self.run_seed
        return self._iris_condition_provider

    @property
    def supports_generated_online_conditions(self):
        return bool(self.condition_preprocessors)

    def load_native_condition(self,item,width,height,epoch,*,source_bytes=None,geometry=None):
        return self.condition_provider().load(item,width,height,epoch,source_bytes=source_bytes,geometry=geometry)

    def train(self, datasets, *args, **kwargs):
        arguments = inspect.signature(BaseTrainer.train).bind(self, datasets, *args, **kwargs).arguments
        if "resume_from_checkpoint" not in arguments and self.resume_from_checkpoint:
            kwargs["resume_from_checkpoint"] = self.resume_from_checkpoint
        strategy = arguments.get("bucket_strategy", TRAINING_DEFAULTS["bucket_strategy"])
        if strategy not in ("resize","crop","random_crop"):
            raise ValueError("Iris Control requires resize, crop or random_crop image geometry")
        if not self._is_outpaint_mode:
            self.condition_provider().prepare(datasets,progress=arguments.get("progress_callback"),stop_check=self._check_stop_requested)
        return super().train(datasets, *args, **kwargs)

    def generate_sample(self, *args, **kwargs):
        arguments=inspect.signature(BaseTrainer.generate_sample).bind(self,*args,**kwargs)
        arguments.apply_defaults()
        options=dict(arguments.arguments);options.pop("self")
        options["seed"]=self._resolve_sample_seed(options["seed"])
        return self._dispatch_sample(**options)

    def cleanup(self):
        self._iris_control_geometry=self._iris_control_bucketed_image=None
        provider=getattr(self,"_iris_condition_provider",None)
        if provider is not None:provider.processor.loaded_preprocessors.clear()
        super().cleanup()
        self._iris_control_branch_offloader=None
        branch=getattr(getattr(self,"controlnet",None),"branch",None)
        if branch is not None:branch._layer_offload_conductor=None
