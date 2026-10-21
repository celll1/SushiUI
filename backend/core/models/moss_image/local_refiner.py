"""Native packed-flow port for the common target-codec refiner."""
from contextlib import nullcontext,contextmanager
import json
import math
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import torch

from core.models.components.local_refiner import (
    CodecGridSpec, PredictionPort, RefinerSpec, StepSpec, MODULE_NAME,
    canonical_digest, create_refiner, read_manifest, manifest_entry, make_manifest, expected_shapes,
)
from core.models.components.vae_registry import _pack_2x2, _unpack_2x2
from core.models.components import native_codec_io

PREFIX = MODULE_NAME + "."
PROFILES = {"image_p2_k128_l4": 128, "image_p2_k256_l4": 256}


def make_spec(config, codec, profile, *, width=0, normalization_channels=None, step_embedding_width=None, alignment=None, topology=None, native_io=None):
    from .codec_artifact import is_native_bundle
    if native_io is not None:
        from core.models.components.native_codec_io import validate
        from core.models.common.vae_source import latent_space_hash
        native_io = validate(native_io)
        channels,scale = native_io['channels'],native_io['scale']
        if (alignment is not None or not isinstance(codec,dict) or not codec.get('embedded')
                or str(codec.get('channels')) != str(channels) or codec.get('scale_factor') != scale
                or codec.get('norm') != native_io['norm'] or codec.get('norm_pack') != native_io['norm_pack']
                or not isinstance(codec.get('config'),dict) or not isinstance(codec.get('hash'),str) or not codec['hash']
                or latent_space_hash(codec['hash'],codec['config']) != native_io['target_identity']
                or config['latent_channels'] != channels*4):
            raise ValueError('MOSS refiner target codec disagrees with its plain native IO')
        source = target = native_io['target_identity']
        contract = dict(codec=codec,native_io=native_io)
    elif alignment is None:
        if not is_native_bundle(codec):
            raise ValueError("MOSS local refiner requires a declared native bundled codec")
        channels = codec["config"]["latent_channels"]
        if config["latent_channels"] != channels * 4:
            raise ValueError("MOSS local refiner packed channels disagree with the codec")
        source = target = codec["hash"]
        contract = codec
        scale = 8
    else:
        from core.models.components.latent_adapter import validate_declaration, uses_exposure_noise, backbone_width
        from core.models.components.parent_grid import native_codec_declaration
        from core.models.common.vae_source import latent_space_hash
        alignment = native_codec_declaration(dict(validate_declaration(alignment)))
        if any(not isinstance(alignment.get(key),str) or not alignment[key] for key in ('source_identity','target_identity')):
            raise ValueError('MOSS refiner requires explicit codec identities')
        if uses_exposure_noise(alignment):
            raise ValueError('MOSS refiner requires a leak-free external codec prediction')
        channels,scale = alignment['new_channels'],alignment['new_scale']
        if (not codec.get('embedded') or str(codec.get('channels')) != str(channels)
                or codec.get('scale_factor') != scale or codec.get('norm') != alignment['norm']
                or codec.get('norm_pack') != alignment['norm_pack']
                or config['latent_channels'] != backbone_width(alignment)*4
                or not isinstance(codec.get('config'),dict) or not isinstance(codec.get('hash'),str) or not codec['hash']
                or latent_space_hash(codec.get('hash'),codec.get('config') or {}) != alignment['target_identity']):
            raise ValueError('MOSS refiner target codec disagrees with its alignment')
        source,target = alignment['source_identity'],alignment['target_identity']
        contract = dict(codec=codec,alignment=alignment)
    profile, width = resolve_profile(profile, width)
    if profile == "image_p2_l4" or width % 2 or width < channels:
        normalization_channels = normalization_channels or width
        step_embedding_width = step_embedding_width or width
    normalization = json.dumps({k: codec[k] for k in ("norm", "norm_pack", "config")}, sort_keys=True)
    grid = CodecGridSpec(channels, ("height", "width"), source, target,
        canonical_digest(contract), normalization, "target_native_image_scale_"+str(scale))
    return RefinerSpec(grid, PredictionPort("x0" if alignment is not None and alignment.get("output_prediction")=="sample_v1" else "eps_minus_x0",
        StepSpec(("sigma",), "t0_clean_physical_sigma")), profile,
        feature_tap(topology), config["dim"], (2, 2), width, 4, (3, 3),
        normalization_channels=normalization_channels, step_embedding_width=step_embedding_width)


def install_from_metadata(model, metadata, codec, *, state_dict, quant_layers=()):
    manifest = read_manifest(metadata, state_dict)
    if manifest is None:
        return
    from .execution import KEY
    if (quant_layers and KEY not in metadata) or len(manifest["entries"]) != 1:
        raise ValueError("MOSS local refiner requires floating or declared decoded-weight execution")
    entry = manifest["entries"][0]
    saved = RefinerSpec.from_dict(entry["spec"])
    expected = make_spec(model.config, codec, saved.profile, width=saved.width,
        normalization_channels=saved.normalization_channels, step_embedding_width=saved.step_embedding_width,
        alignment=getattr(getattr(model,'vae_latent_bridge',None),'declaration',None),topology=getattr(model,'_residual_unet_spec',None),native_io=native_codec_io.declaration(model))
    if (entry["prefix"] != PREFIX or entry["stream"] != "image" or entry["owner"] != "unet"
            or saved != expected):
        raise ValueError("MOSS local-refiner codec/clock/feature declaration mismatch")
    mode = metadata.get("sushi.latent_refiner.training_mode")
    if mode is not None and mode not in ("joint", "refiner_only", "base_only"):
        raise ValueError("Invalid saved MOSS local-refiner training mode")
    model.add_module(MODULE_NAME, create_refiner(saved, seed=entry["seed"]))
    model._moss_refiner_codec = codec
    model.local_refiner_manifest = manifest
    model.local_refiner_saved_mode = mode


def validate_execution(model, *, skip_layers=None, control=None, nag=None):
    from core.adapters import is_adapter_covered, count_quantized_linears
    from .inference_cache import _ACTIVE as inference_cache
    cache = inference_cache.get()
    module = getattr(model, MODULE_NAME, None)
    codec = getattr(model, '_moss_refiner_codec', None)
    inference = not torch.is_grad_enabled() and not model.training and (module is None or not module.training)
    from .frozen_refiner import permitted
    inherited=permitted(model)
    if module is not None and codec is not None:
        expected = make_spec(model.config,codec,module.spec.profile,width=module.spec.width,
            normalization_channels=module.spec.normalization_channels,step_embedding_width=module.spec.step_embedding_width,
            alignment=getattr(getattr(model,'vae_latent_bridge',None),'declaration',None),topology=getattr(model,'_residual_unet_spec',None),native_io=native_codec_io.declaration(model))
        if expected != module.spec:
            raise ValueError('MOSS refiner codec/topology changed without explicit removal')
    if nag is not None and torch.is_grad_enabled() and (model.training or module.training):
        raise ValueError('MOSS refiner NAG is an inference/preview mechanism')
    from .repa import _ACTIVE as repa_capture
    capture=repa_capture.get()
    if capture is not None and capture.model is model:
        validate_repa_mode(dict(repa_enable=True),getattr(model,'local_refiner_training_mode',getattr(model,'local_refiner_saved_mode',None)))
    from .block_offload import FrozenTrainingConductor,RefinerFrozenConductor,check_refiner_ownership
    conductor=getattr(model,'_layer_offload_conductor',None)
    if getattr(conductor,'_closed',False):conductor=None
    frozen_refiner=isinstance(conductor,RefinerFrozenConductor) and not getattr(conductor,'_closed',True)
    if frozen_refiner:check_refiner_ownership(model)
    adapter_stream=(inherited and isinstance(conductor,FrozenTrainingConductor)
        and conductor.frozen_base_only and conductor.conventional_backward and not conductor._closed)
    packed=count_quantized_linears(model)
    packed_training=torch.is_grad_enabled() or model.training
    packed_owned=any(p.requires_grad for name,p in model.named_parameters() if not name.startswith('latent_detail_refiner.'))
    packed_mode=getattr(model,'local_refiner_training_mode',getattr(model,'local_refiner_saved_mode',None))
    if packed and getattr(model,'_moss_dit_execution',None) is not None:
        from .execution import metadata_for
        metadata_for(model)
    if (skip_layers and model.latent_detail_refiner.training and torch.is_grad_enabled()
            or control is not None and not inference and not inherited
            or getattr(model,'latent_detail_refiner',None) is not None and model.latent_detail_refiner.spec.feature_tap != feature_tap(getattr(model,'_residual_unet_spec',None))
            or conductor is not None and not getattr(conductor,'cpu_gradient_masters',False) and not frozen_refiner and not adapter_stream
            or hasattr(model, "_orig_mod")
            or cache is not None and cache.model is model and (torch.is_grad_enabled() or model.training or module.training)
            or packed and (not inherited and getattr(model,'_moss_dit_execution',None) is None
                or packed_training and not inherited and (packed_mode!='refiner_only' or packed_owned))
            or not inference and not inherited and any(is_adapter_covered(layer) for layer in model.modules())):
        raise ValueError("MOSS local refiner requires compatible floating or declared decoded ConvRot execution, admitted training ownership and no prediction reuse")


@contextmanager
def base_context(model,*,conditioning_requires_grad=False):
    mode = getattr(model, "local_refiner_training_mode", getattr(model, "local_refiner_saved_mode", None))
    # Frozen DiT still needs checkpointed input gradients for owned Qwen weights.
    previous=getattr(model,'_moss_refiner_conditioning_grad',False)
    model._moss_refiner_conditioning_grad=previous or conditioning_requires_grad and (
        mode=='refiner_only' or getattr(model,'_moss_frozen_refiner',None) is not None)
    try:
        with torch.no_grad() if mode=='refiner_only' and not conditioning_requires_grad else nullcontext():yield
    finally:model._moss_refiner_conditioning_grad=previous


def refine(model, states, prediction, features, timestep):
    module = getattr(model, MODULE_NAME)
    batch = states.shape[0]
    times = torch.as_tensor(timestep, device=states.device, dtype=torch.float32).reshape(-1)
    if times.numel() == 1:
        times = times.expand(batch)
    if times.shape != (batch,) or not torch.isfinite(times).all() or torch.any((times < 0) | (times > 1000)):
        raise ValueError("MOSS local refiner requires the current timestep in [0,1000] for every image")
    hidden = torch.cat(features)
    raw = module.predict(_unpack_2x2(states), _unpack_2x2(prediction), hidden,
        (times / 1000).reshape(batch, 1), checkpoint_blocks=model.gradient_checkpointing and (
            module.training or getattr(model,'_moss_frozen_refiner',None) is not None and torch.is_grad_enabled()))
    return _pack_2x2(raw)


def validate_export(model, metadata):
    module = getattr(model, MODULE_NAME, None)
    if module is None:
        return
    from core.models.common.vae_source import read_vae_declaration
    spec = module.spec
    expected = make_spec(model.config, read_vae_declaration(metadata), spec.profile, width=spec.width,
        normalization_channels=spec.normalization_channels, step_embedding_width=spec.step_embedding_width,
        alignment=getattr(getattr(model,'vae_latent_bridge',None),'declaration',None),topology=getattr(model,'_residual_unet_spec',None),native_io=native_codec_io.declaration(model))
    if spec != expected:
        raise ValueError("MOSS local-refiner export codec differs from its prediction contract")


def resolve_profile(profile, width=0, *, saved=None):
    if type(width) is not int or width < 0:
        raise ValueError("Local refiner width must be a nonnegative integer")
    if profile not in (None, "", "image_p2_l4", *PROFILES):
        raise ValueError("Unsupported local refiner profile")
    resolved = width or (saved.width if saved is not None else PROFILES.get(profile, 0))
    if not resolved:
        raise ValueError("First local-refiner attach requires an explicit profile or positive width")
    selected = profile if PROFILES.get(profile) == resolved else "image_p2_l4"
    return selected, resolved


def configure_training(trainer):
    from api.param_defaults import TRAINING_DEFAULTS as defaults
    model, config = trainer.transformer, trainer.config
    request = config.get("latent_refiner", defaults["latent_refiner"])
    profile = config.get("latent_refiner_profile", defaults["latent_refiner_profile"])
    width = config.get("latent_refiner_width", defaults["latent_refiner_width"])
    module = getattr(model, MODULE_NAME, None)
    if request not in ("off", "inherit", "attach", "detach"):
        raise ValueError("Invalid MOSS local-refiner request")
    if request in ("off", "detach"):
        if module is not None:
            from core.training.ops.training_method import is_full_finetune
            if not is_full_finetune(trainer):
                raise ValueError('Removing an equipped local refiner requires full_finetune export')
        from core.training.local_refiner import detach
        detach(trainer, model)
        model.__dict__.pop('_moss_refiner_codec',None)
        return
    if request == "inherit" and module is None:
        mode = config.get("latent_refiner_training_mode", defaults["latent_refiner_training_mode"])
        if profile or width or mode != defaults["latent_refiner_training_mode"]:
            raise ValueError("A local-refiner profile requires explicit attach or an equipped artifact")
        return
    from core.training.ops.training_method import is_full_finetune
    if not is_full_finetune(trainer):
        from .frozen_refiner import configure
        configure(trainer)
        return
    if not getattr(trainer, "train_unet", config.get("train_unet", defaults["train_unet"])):
        raise ValueError("MOSS local refiner requires train_unet=true")
    validate_options(dict(config, training_method="full_finetune"))
    mode = config.get("latent_refiner_training_mode", defaults["latent_refiner_training_mode"])
    if not config.get("_local_refiner_mode_explicit", "latent_refiner_training_mode" in config):
        mode = getattr(model, "local_refiner_saved_mode", None) or mode
    if mode=='refiner_only':
        from core.adapters import count_quantized_linears
        if count_quantized_linears(model):
            model.requires_grad_(False).eval()
            model.local_refiner_training_mode=mode
            from .execution import configure_training as configure_execution
            configure_execution(trainer)
    validate_execution(model)
    if request == "attach" and module is None:
        codec = training_codec(trainer)
        resolved = make_spec(model.config, codec, profile, width=width,
            alignment=getattr(getattr(model,'vae_latent_bridge',None),'declaration',None),
            topology=getattr(model,'_residual_unet_spec',None),native_io=native_codec_io.declaration(model))
        seed = (int(getattr(trainer, "seed", config.get("seed", defaults["seed"])) or 0)
                + int(canonical_digest({"spec": resolved.profile, "parent": str(trainer.model_path)})[:15], 16)) % (2**63)
        module = create_refiner(resolved, seed=seed).to(device=next(model.parameters()).device)
        model.add_module(MODULE_NAME, module)
        model._moss_refiner_codec = codec
        model.local_refiner_manifest = make_manifest([manifest_entry(resolved, prefix=PREFIX, seed=seed)])
        trainer.local_refiner_newly_attached = True
    elif module is not None and (profile or width):
        selected, requested_width = resolve_profile(profile, width, saved=module.spec)
        if requested_width != module.spec.width:
            from core.models.components.local_refiner_resize import resize_refiner
            source_manifest = deepcopy(model.local_refiner_manifest)
            entry = source_manifest["entries"][0]
            seed = (entry["seed"] + int(canonical_digest({"width": requested_width,
                    "source": asdict(module.spec)})[:15], 16)) % (2**63)
            policy = config.get("latent_refiner_resize_policy", defaults["latent_refiner_resize_policy"])
            resized = resize_refiner(module, requested_width, seed=seed, profile=selected,
                                     allow_shrink=policy == "truncate")
            source = Path(trainer.model_path)
            state_file = source.with_name(source.name.split(".safetensors", 1)[0]+"_state.json")
            saved_state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.is_file() else {}
            saved_step = saved_state.get("global_step", 0)
            source_mode = (saved_state.get("local_refiner_state") or {}).get("mode")
            source_mode = source_mode or getattr(model, "local_refiner_saved_mode",
                                                getattr(model, "local_refiner_training_mode", None))
            record = dict(stream=entry["stream"], from_width=module.spec.width, to_width=requested_width,
                policy=policy, seed=seed, step=saved_step, parent=str(source),
                source_spec=canonical_digest(asdict(module.spec)), target_spec=canonical_digest(asdict(resized.spec)))
            trainer.local_refiner_resize = dict(source_manifest=source_manifest, source_spec=module.spec,
                source_shapes=expected_shapes(module.spec), seed=seed, record=record,
                source_mode=source_mode)
            model.add_module(MODULE_NAME, resized)
            model.local_refiner_manifest = make_manifest(
                [manifest_entry(resized.spec, prefix=PREFIX, seed=entry["seed"])],
                resizes=[*source_manifest.get("resizes", []), record])
            print(f"[LocalRefiner] Width {module.spec.width} -> {requested_width} ({policy}); "
                  "preserving mapped weights/EMA and resetting branch optimizer moments only")
            from core.rewiring.transition import model_receipt
            retained=(model_receipt(trainer) or {}).get('moss_refiner')
            if retained is not None:
                retained['topology_manifest']=deepcopy(source_manifest)
                retained['target_manifest']=deepcopy(model.local_refiner_manifest)
            module = resized
    validate_repa_mode(config,mode)
    model.local_refiner_training_mode = mode
    source = Path(trainer.model_path)
    state_file = source.with_name(source.name.split(".safetensors", 1)[0]+"_state.json")
    if state_file.is_file():
        from core.training.local_refiner import guard_resume_state
        guard_resume_state(trainer, json.loads(state_file.read_text(encoding="utf-8")))


def prepare_training(model):
    module = getattr(model, MODULE_NAME, None)
    if module is None:
        return
    mode = model.local_refiner_training_mode
    if mode == "refiner_only":
        model.requires_grad_(False).eval()
        module.requires_grad_(True).train()
    elif mode == "base_only":
        module.requires_grad_(False)
    elif mode != "joint":
        raise ValueError("Unknown local refiner training mode")



def validate_options(config):
    from api.param_defaults import TRAINING_DEFAULTS as defaults, resolve_bundle_vae
    from .frozen_refiner import METHODS,validate_options as validate_frozen
    if config.get('training_method') in METHODS:
        return validate_frozen(config)
    if config.get('training_method') != 'full_finetune' or not config.get('train_unet', defaults['train_unet']):
        raise ValueError('MOSS local refiner requires full_finetune with train_unet=true')
    if not resolve_bundle_vae(config.get('bundle_vae', defaults['bundle_vae']), 'moss_image'):
        raise ValueError('MOSS local refiner requires bundle_vae=true')
    from .training_compile import settings as compile_settings
    compile_settings(config,'full_finetune')
    validate_repa_mode(config,config.get('latent_refiner_training_mode',defaults['latent_refiner_training_mode']))
    from .training_depth import validate as validate_depth
    validate_depth(config)
    for key in ('fbcache_enable','spectrum_enable'):
        if config.get(key):raise ValueError(f'MOSS local refiner does not support {key}')
    from .partition_offload import policy,frozen_refiner_scope
    if (config.get('blocks_to_swap',defaults['blocks_to_swap']) > 0 and policy(config)!='host-gradients'
            and not (config.get('block_swap_h2d_only',defaults['block_swap_h2d_only']) and frozen_refiner_scope(config,'full_finetune'))
            or config.get('loras') or config.get('controlnets')):
        raise ValueError('MOSS local refiner requires resident, host-gradient or frozen refiner-only H2D base execution')
    from .fp8_base import settings as fp8_settings
    fp8_settings(config,'full_finetune')
    width=config.get('latent_refiner_width',defaults['latent_refiner_width'])
    factor=config.get('latent_refiner_lr_factor',defaults['latent_refiner_lr_factor'])
    if (type(width) is not int or width<0 or isinstance(factor,bool) or not isinstance(factor,(int,float))
            or not math.isfinite(factor) or factor<=0
            or config.get('latent_refiner_training_mode',defaults['latent_refiner_training_mode']) not in ('joint','refiner_only','base_only')
            or config.get('latent_refiner_resize_policy',defaults['latent_refiner_resize_policy']) not in ('preserve','truncate')):
        raise ValueError('Invalid MOSS local-refiner width/mode/LR factor/resize policy')


def saved_training_mode(metadata):
    source=metadata.get('sushi.latent_refiner.training_mode')
    if source is not None and source not in ('joint','refiner_only','base_only'):
        raise ValueError('Invalid saved MOSS local-refiner training mode')
    return source


def effective_training_mode(config):
    from api.param_defaults import TRAINING_DEFAULTS as defaults
    mode=config.get('latent_refiner_training_mode',defaults['latent_refiner_training_mode'])
    if config.get('_local_refiner_mode_explicit','latent_refiner_training_mode' in config):return mode
    if '_local_refiner_source_mode' in config:
        return saved_training_mode({'sushi.latent_refiner.training_mode':config['_local_refiner_source_mode']}) or mode
    path=config.get('model_path') or config.get('base_model_path')
    if not path:return mode
    from .model import _package_files
    from core.models.common.single_file_format import read_metadata
    return saved_training_mode(read_metadata(str(_package_files(Path(path))[2]))) or mode


def preflight_training_config(config, model_path, *, method, metadata, manifest):
    from api.param_defaults import TRAINING_DEFAULTS as defaults
    from core.models.common.vae_source import read_vae_declaration
    from core.models.components.spatial_swap import read_declaration
    from core.rewiring.spec import read_checkpoint_metadata
    from .model import _package_files
    source_mode=saved_training_mode(metadata)
    from .frozen_refiner import METHODS
    frozen=method in METHODS
    if frozen and (manifest is None or config.get('latent_refiner',defaults['latent_refiner'])!='inherit'):
        raise ValueError('MOSS adapter refiner requires an equipped inherit source')
    explicit=config.get('_local_refiner_mode_explicit','latent_refiner_training_mode' in config)
    config['_local_refiner_mode_explicit']=bool(explicit)
    config['_local_refiner_source_mode']=source_mode
    if not explicit:
        config['latent_refiner_training_mode']='base_only' if frozen else source_mode or config.get('latent_refiner_training_mode',defaults['latent_refiner_training_mode'])
    validate_options(dict(config,training_method=method))
    _,native,_=_package_files(Path(model_path))
    alignment,topology = read_declaration(metadata),read_checkpoint_metadata(metadata)
    if topology is not None:
        from .residual_unet import validate_topology_identity
        validate_topology_identity(topology,native)
    saved=RefinerSpec.from_dict(manifest['entries'][0]['spec']) if manifest else None
    profile,width=resolve_profile(config.get('latent_refiner_profile',defaults['latent_refiner_profile']),
        config.get('latent_refiner_width',defaults['latent_refiner_width']),saved=saved)
    if frozen and width!=saved.width:
        raise ValueError('MOSS frozen adapter refiner cannot change its width')
    if saved is not None:
        codec=read_vae_declaration(metadata)
        entry=manifest['entries'][0]
        if (len(manifest['entries'])!=1 or entry['prefix']!=PREFIX or entry['stream']!='image' or entry['owner']!='unet'
                or saved!=make_spec(native,codec,saved.profile,width=saved.width,
                    normalization_channels=saved.normalization_channels,step_embedding_width=saved.step_embedding_width,
                    alignment=alignment,topology=topology,native_io=native_codec_io.read(metadata))):
            raise ValueError('MOSS local-refiner saved prediction contract mismatch')
        if width<saved.width and config.get('latent_refiner_resize_policy',defaults['latent_refiner_resize_policy'])!='truncate':
            raise ValueError("Local refiner width reduction requires resize policy 'truncate'")


def feature_tap(topology):
    return ('last_joint_image_before_final_norm' if topology is None else
            'restored_joint_image_before_final_norm:'+canonical_digest(topology))


def training_codec(trainer):
    from core.models.common.vae_source import read_vae_declaration
    from core.training.vae_swap import swap_metadata
    swapped,_,metadata = swap_metadata(trainer)
    if swapped is None:
        from .codec_artifact import native_metadata
        metadata = native_metadata(trainer.vae)
    return read_vae_declaration(metadata)


def validate_repa_mode(config,mode):
    from api.param_defaults import TRAINING_DEFAULTS as defaults
    if config.get('repa_enable',defaults['repa_enable']) and mode=='refiner_only':
        raise ValueError('MOSS REPA requires joint/base_only refiner mode; its backbone feature tap cannot train a refiner-only branch')
