"""Explicit hidden-grid/topology transitions; native DiT weights and codec stay fixed."""
from copy import deepcopy
from math import isqrt

import torch


BRANCHES = ('token_lift_io.', 'parent_token_io.', 'rewiring_modules.', 'rewiring_preservation.', 'rewiring_detail_gates.', 'rewiring_phase_lift.', 'rewiring_multiscale.')


def _native(model, architecture, port):
    if architecture == 'minit2i':
        return port.native_config(port.native_model(model))
    if architecture == 'acestep':
        return port.decoder_identity_config(model)
    if architecture == 'sensenova':
        from core.models.sensenova.loader import _serializable_sensenova_config
        return port.native_config(_serializable_sensenova_config(model.config))
    return port.native_config(dict(model.config))


def _pair(model):
    return getattr(model, 'vae_latent_bridge', None) or getattr(model, '_video_latent_alignment', None)


def _without_parent(spec):
    if spec is None:
        return None
    raw=dict(spec)
    raw.pop('token_lift',None)
    raw.pop('parent_grid',None)
    return None if not raw['regions'] and raw['method']=='residual_delta_unet' else raw


def branch_name(name):
    return any(name.startswith(prefix) or '.' + prefix in name for prefix in BRANCHES)


def requested(config):
    from api.param_defaults import TRAINING_DEFAULTS
    value = config.get('dit_structure_transition', TRAINING_DEFAULTS['dit_structure_transition'])
    if type(value) is not bool:
        raise ValueError('dit_structure_transition must be a boolean')
    return value


def validate(config, architecture):
    from .capability import RUNTIME_ARCHITECTURES
    if not requested(config):
        return
    if architecture not in RUNTIME_ARCHITECTURES:
        raise ValueError(f'DiT structure transitions are not supported for {architecture}')
    if config.get('_rewiring_training_method', config.get('training_method')) not in (None, 'full', 'full_finetune'):
        raise ValueError('DiT structure transitions require full-parameter training')


def target(model, config, architecture, port, spec, native):
    from api.param_defaults import TRAINING_DEFAULTS
    from core.models.component_registry import _WIRING_BY_ARCH
    from core.models.components.parent_grid import ParentGrid, native_codec_declaration
    from .parent_grid import swap_topology
    pair = _pair(model)
    declaration = deepcopy(pair.declaration) if pair is not None else None
    if spec is not None and declaration is not None and spec['base_config_sha256']==declaration.get('rewiring_source_config_sha256'):
        from .spec import rebase_spec
        spec=rebase_spec(spec,native)
    policy = config.get('vae_swap_token_policy', TRAINING_DEFAULTS['vae_swap_token_policy'])
    if policy not in ('preserve_nd','target_native'):
        raise ValueError('Unknown VAE swap token policy')
    if policy=='target_native':
        spec=_without_parent(spec)
    if declaration is not None:
        native_codec_declaration(declaration)
        grid = declaration.pop('hidden_grid', None)
        if grid is not None:
            declaration.setdefault('source_token_stride',ParentGrid.read(grid).source_stride)
        if policy == 'preserve_nd':
            if grid is None:
                layout = _WIRING_BY_ARCH[architecture].latent_io
                if layout is not None:
                    source_patch = isqrt(layout.pack_elems)
                else:
                    source_patch=native.get('gen_patch_size',native.get('patch_size'))
                    if isinstance(source_patch,(list,tuple)) and len(source_patch)>=2 and source_patch[-2]==source_patch[-1]:
                        source_patch=source_patch[-1]
                    if type(source_patch) is not int or source_patch<1:
                        raise ValueError('Transition needs an architecture IO packing declaration')
                # External packing (e.g. Flux2) is absent from config.patch_size.
                patch = native.get('patch_spatial',native.get('gen_patch_size',source_patch))
                if architecture=='minit2i':
                    patch=native['patch_size']
                if type(patch) is not int or patch < 1:
                    raise ValueError('Transition needs a declared integer native patch size')
                source_stride=declaration.get('source_token_stride',declaration.get('patch_noise_source_stride'))
                explicit_grid=spec is not None and spec.get('parent_grid') is not None
                if source_stride is None and architecture=='minit2i' and declaration['old_scale']==1 and not explicit_grid:
                    raise ValueError('Legacy pixel MiniT2I swap needs an explicit parent_grid with its original source_stride')
                source_stride=source_stride or declaration['old_scale']*source_patch
                if explicit_grid:
                    source_stride=ParentGrid.read(spec['parent_grid']).source_stride
                declaration.setdefault('source_token_stride',source_stride)
                grid = ParentGrid(source_stride, declaration['new_scale']*patch).declaration()
            declaration['hidden_grid'] = grid
            spec = swap_topology(dict(config, dit_rewiring_mode='inherit', dit_rewiring_spec=spec),
                                 architecture, declaration, lambda: native)
        elif policy == 'target_native':
            spec=_without_parent(spec)
    elif architecture == 'acestep':
        from core.models.acestep.residual_unet import AUDIO_CODEC_KEY, AUDIO_TIME_KEY
        source, codec = native.get(AUDIO_TIME_KEY), native.get(AUDIO_CODEC_KEY)
        if source and codec:
            if policy == 'preserve_nd':
                grid = ParentGrid(source['source_hop']*native['patch_size'], codec['hop_length']*native['patch_size'], dimensions=1)
                spec = swap_topology(dict(config,dit_rewiring_mode='inherit',dit_rewiring_spec=spec),
                    architecture,dict(hidden_grid=grid.declaration()),lambda:native)
            elif spec is not None:
                spec=_without_parent(spec)
        elif spec is not None and spec.get('parent_grid'):
            raise ValueError('Audio parent IO transition requires the codec time contract')
    elif spec is not None and spec.get('token_lift'):
        raise ValueError('Parent IO transition requires a matching native codec alignment')
    if spec is not None:
        spec = port.validate_topology_identity(spec, native)
        from .training import validate_training_features
        validate_training_features(dict(config, dit_rewiring_spec=spec), architecture)
    return spec, declaration


def _rebind_alignment(model, declaration):
    pair = _pair(model)
    if pair is None or pair.declaration == declaration:
        return
    from core.models.components.target_channel_io import TargetChannelIO
    if isinstance(pair, TargetChannelIO):
        pair.rebind_hidden_grid(declaration)
        if hasattr(model, 'register_to_config') and 'vae_alignment' in model.config:
            model.register_to_config(vae_alignment=deepcopy(declaration))
        return
    from core.models.components.latent_adapter import SpatialAlignmentPair
    replacement = SpatialAlignmentPair(declaration)
    # Only declaration identities change; calibrated and learned coefficients stay intact.
    noise = getattr(pair, 'noise_alignment', None)
    if noise is not None:
        noise._identity = replacement.noise_alignment._identity
        noise.identity.copy_(replacement.noise_alignment.identity.to(noise.identity.device))
    pair.declaration = deepcopy(declaration)
    if hasattr(model, 'register_to_config') and 'vae_alignment' in model.config:
        model.register_to_config(vae_alignment=deepcopy(declaration))


def convert(model, config, architecture, spec, *, install=True, native=None):
    from importlib import import_module
    from api.param_defaults import TRAINING_DEFAULTS
    port = import_module('core.models.zimage_residual_unet' if architecture == 'zimage'
                         else f'core.models.{architecture}.residual_unet')
    validate(config, architecture)
    if architecture in ('ltx2','minimax_h3'):
        model=getattr(model,'transformer',model)
    native = _native(model, architecture, port) if native is None else native
    resolved, declaration = target(model, config, architecture, port, spec, native)
    pair = getattr(model, 'vae_latent_bridge', None)
    if (pair is not None and declaration != pair.declaration and getattr(model, 'latent_detail_refiner', None) is not None
            and config.get('latent_refiner',TRAINING_DEFAULTS['latent_refiner']) not in ('off', 'detach') and architecture!='moss_image'):
        raise ValueError('Changing the hidden grid of an equipped refiner requires explicit latent_refiner=off')
    retained=None
    if architecture=='moss_image':
        from core.models.moss_image.structure_transition import retained_refiner
        retained=retained_refiner(model,resolved,config,alignment=declaration)
    if not install:
        return resolved
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise ValueError('DiT structure transition requires an optimizer boundary without live gradients')
    previous = deepcopy(getattr(model, '_residual_unet_spec', None))
    source_alignment=deepcopy(_pair(model).declaration) if _pair(model) is not None else None
    before = dict(model.named_parameters())
    branch_state = {name: value.detach().clone() for name, value in model.state_dict().items() if branch_name(name)}
    _rebind_alignment(model, declaration)
    if previous != resolved:
        model.__dict__.pop('_hybrid_initialization', None)
        # Ports reject implicit module-layout replacement; the explicit conversion owns it.
        for owner in list(model.modules()):
            for name in ('rewiring_modules', 'rewiring_preservation', 'rewiring_detail_gates', 'rewiring_phase_lift', 'rewiring_multiscale'):
                if hasattr(owner, name):
                    delattr(owner, name)
    from .parent_grid import install as install_parent
    for owner in list(model.modules()):
        if getattr(owner,'parent_token_io',None) is not None or owner.__dict__.get('_parent_grid_hooks'):
            install_parent(owner, None, architecture)
    port.restore_topology(model, resolved)
    after = dict(model.named_parameters())
    for name, parameter in before.items():
        if not branch_name(name) and after.get(name) is not parameter:
            raise RuntimeError(f'Transition replaced a shared DiT parameter: {name}')
    live = model.state_dict()
    kept = []
    with torch.no_grad():
        for name, value in branch_state.items():
            if name in live and live[name].shape == value.shape:
                live[name].copy_(value)
                kept.append(name)
    reset = sorted(name for name in after if branch_name(name) and name not in kept)
    removed = sorted(set(before)-set(after))
    receipt = dict(version=1, architecture=architecture, source=previous, target=resolved,
                   source_alignment=source_alignment,target_alignment=deepcopy(declaration),
                   token_policy=config.get('vae_swap_token_policy'), shared_parameters=sum(not branch_name(n) for n in after),
                   kept_branches=kept, fresh_parameters=reset, removed_parameters=removed)
    if retained is not None:
        receipt['moss_refiner'],model.latent_detail_refiner.spec=retained
        model.local_refiner_manifest=deepcopy(receipt['moss_refiner']['target_manifest'])
    if architecture=='moss_image':
        receipt['source_structural_shapes']={name:list(p.shape) for name,p in before.items() if branch_name(name)}
        from core.models.moss_image.depth_conversion import rebind_transition
        rebind_transition(model,receipt)
    model._dit_structure_transition = receipt
    config['dit_rewiring_spec'] = resolved
    return resolved


def model_receipt(trainer):
    for name in ('transformer', 'transformer_original', 'model', 'unet'):
        result = getattr(getattr(trainer, name, None), '_dit_structure_transition', None)
        if result is not None:
            return result
        module = getattr(trainer, name, None)
        if isinstance(module,torch.nn.Module):
            for child in module.modules():
                result=getattr(child,'_dit_structure_transition',None)
                if result is not None:
                    return result
    return None


def restore_training_topology(model, config, architecture, spec, native):
    from importlib import import_module
    if requested(config):
        return convert(model,config,architecture,spec,native=native)
    port=import_module(f'core.models.{architecture}.residual_unet')
    from .multiscale_spec import override_coarse_scale
    return port.restore_topology(model,override_coarse_scale(spec,config))


def guard_resume(trainer, state):
    if model_receipt(trainer) is None:
        return
    if state is None or state.get('occurrence_gradients') or state.get('global_step', 0) % max(1, state.get('gradient_accumulation_steps', 1)):
        raise ValueError('DiT structure transition requires a saved optimizer boundary without pending gradients')


def _live_name(name, live, receipt):
    if name in live or receipt['architecture'] not in ('ltx2','minimax_h3'):
        return name
    for prefix in ('transformer.','transformer.transformer.','transformer_original.'):
        if name.startswith(prefix):
            suffix=name[len(prefix):]
            for target_prefix in ('transformer.','transformer.transformer.','transformer_original.'):
                candidate=target_prefix+suffix
                if candidate in live:
                    return candidate
    return name


def prepare_optimizer(trainer, optimizers, states, *, parked=None):
    """Validate all shared entries before the existing named-state loader touches them."""
    receipt = model_receipt(trainer)
    if receipt is None:
        return states
    name_map = trainer._build_ema_param_name_map()
    parameters=[p for opt in optimizers for group in opt.param_groups for p in group['params']]
    live = {name_map[id(p)]: p for p in parameters}
    if len(live)!=len(parameters):
        raise ValueError('DiT structure transition requires unique live optimizer names')
    from core.training.local_refiner import _resize_names
    resized_refiner=_resize_names(trainer,name_map)
    retained=receipt.get('moss_refiner') is not None
    known=dict(live);parked_names=set()
    if retained:
        from core.training.local_refiner import active_model
        known.update({name_map[id(p)]:p for p in active_model(trainer).parameters() if id(p) in name_map})
        if parked is not None:
            if not isinstance(parked,dict) or parked.get('version')!=1 or not isinstance(parked.get('entries'),dict):
                raise ValueError('Unsupported parked local-refiner optimizer state')
            parked_names=set(parked['entries'])
    saved = {}
    result = []
    reset_moments=[]
    if getattr(trainer, 'local_refiner_detached', None):
        from core.training.local_refiner import _without_branch
        states = _without_branch(states)
    from core.training.optimizers.optimizer_state_convert import incompatible_optimizer_algorithm,detect_state_format,_target_format
    for state in states:
        if not state.get('_sushi_opt_class'):
            raise ValueError('DiT structure transition requires the saved optimizer class')
        for optimizer in optimizers:
            if state['_sushi_opt_class']!=type(optimizer).__name__ and (detect_state_format(state) is None or _target_format(optimizer) is None):
                raise ValueError('DiT structure transition cannot verify optimizer algorithm identity')
            reason = incompatible_optimizer_algorithm(state, optimizer)
            if reason is not None:
                raise ValueError(f'DiT structure transition cannot change optimizer algorithm: {reason}')
        names, groups = state.get('_sushi_param_names'), state.get('param_groups', [])
        if names is None or len(names) != len(groups):
            raise ValueError('DiT structure transition requires named optimizer state')
        state = dict(state, state={int(k):v for k,v in state.get('state', {}).items()}, param_groups=[dict(g) for g in groups], _sushi_param_names=[])
        parameter_ids=set()
        for group_names, group in zip(names, state['param_groups']):
            if len(group_names) != len(group['params']):
                raise ValueError('Malformed named optimizer state')
            kept_names, kept_ids = [], []
            for name, key in zip(group_names, group['params']):
                key=int(key)
                if key in parameter_ids:
                    raise ValueError('Duplicate saved optimizer parameter ID')
                parameter_ids.add(key)
                if isinstance(name,str):
                    name=_live_name(name,live,receipt)
                if not isinstance(name, str) or name in saved:
                    raise ValueError('Missing or duplicate optimizer parameter name')
                entry = state['state'].get(key)
                saved[name] = entry
                if name not in live:
                    if retained and name in known:
                        kept_names.append(name);kept_ids.append(key)
                        continue
                    if not branch_name(name):
                        raise ValueError(f'Transition removed a non-structural optimizer parameter: {name}')
                    state['state'].pop(key, None)
                    continue
                initialized = branch_name(name) and any(name==fresh or name.endswith('.'+fresh)
                    for fresh in receipt.get('fresh_parameters',()))
                if name in resized_refiner and entry is not None:
                    if not trainer._optimizer_state_entry_fits_param(entry,torch.empty(resized_refiner[name],device='meta')):
                        raise ValueError(f'Transition refiner source moments do not fit: {name}')
                    state['state'].pop(key,None);saved[name]=None;reset_moments.append(name)
                elif entry is not None and (initialized or not trainer._optimizer_state_entry_fits_param(entry, live[name])):
                    if not branch_name(name):
                        raise ValueError(f'Transition changed shared optimizer tensor shape: {name}')
                    state['state'].pop(key, None)
                    saved[name]=None
                    reset_moments.append(name)
                kept_names.append(name)
                kept_ids.append(key)
            group['params'] = kept_ids
            state['_sushi_param_names'].append(kept_names)
        result.append(state)
    missing = [name for name in live if name not in saved and name not in parked_names and not branch_name(name)]
    if missing:
        raise ValueError(f'Transition is missing shared optimizer parameters: {missing[:3]}')
    receipt['optimizer'] = dict(saved_records=len(saved), kept_moments=sum(saved.get(n) is not None for n in live),
        removed_records=sum(n not in known for n in saved), fresh_records=sum(n not in saved for n in live),
        reset_moments=reset_moments)
    if retained:receipt['optimizer']['parked_source_records']=sum(n in known and n not in live for n in saved)
    return result


def restore_ema(trainer, shadow):
    receipt=model_receipt(trainer)
    if receipt is None:
        return
    live = trainer.ema_shadow
    from core.training.local_refiner import _resize_names
    resized_refiner=(_resize_names(trainer,trainer._build_ema_param_name_map())
                     if getattr(trainer,'local_refiner_resize',None) else {})
    for name in list(shadow):
        mapped=_live_name(name,live,receipt)
        if mapped!=name:
            if mapped in shadow:
                raise ValueError('Duplicate EMA wrapper aliases')
            shadow[mapped]=shadow.pop(name)
    for name in list(shadow):
        if name in resized_refiner:continue
        if name not in live or shadow[name].shape != live[name].shape:
            detached = getattr(trainer,'local_refiner_detached',None) and 'latent_detail_refiner.' in name
            if not branch_name(name) and not detached:
                raise ValueError(f'Transition changed a shared EMA tensor: {name}')
            del shadow[name]
    for name in live:
        if name not in shadow:
            attached = getattr(trainer,'local_refiner_newly_attached',False) and 'latent_detail_refiner.' in name
            if not branch_name(name) and not attached:
                raise ValueError(f'Transition is missing a shared EMA tensor: {name}')
            shadow[name] = live[name].clone()
