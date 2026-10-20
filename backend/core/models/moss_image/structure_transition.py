"""Validate source recipes across explicit Full topology/refiner transitions."""
from copy import copy


class _SourceModel:
    def __init__(self,model,**overrides):
        self.__dict__.update(overrides)
        self._source=model

    def __getattr__(self,name):return getattr(self._source,name)


def source_view(trainer):
    from core.rewiring.transition import model_receipt
    receipt=model_receipt(trainer)
    detached=getattr(trainer,'local_refiner_detached',None)
    attached=getattr(trainer,'local_refiner_newly_attached',False)
    if receipt is None and not detached and not attached:return None
    if receipt is not None and receipt.get('architecture')!='moss_image':return None
    model=getattr(trainer.transformer,'module',trainer.transformer)
    overrides={}
    if receipt is not None:
        pair=getattr(model,'vae_latent_bridge',None)
        if receipt['target']!=getattr(model,'_residual_unet_spec',None) or receipt['target_alignment']!=(pair.declaration if pair is not None else None):
            raise ValueError('MOSS transition target changed before restoration')
        alignment=receipt['source_alignment']
        if (pair is None)!=(alignment is None):raise ValueError('MOSS transition changed the external codec owner')
        pair=None if pair is None else _SourceModel(pair,declaration=alignment)
        overrides.update(_residual_unet_spec=receipt['source'],vae_latent_bridge=pair)
    retained=(receipt or {}).get('moss_refiner')
    if retained:
        from core.models.components.local_refiner import RefinerSpec
        module=model.latent_detail_refiner
        if (model.local_refiner_manifest!=retained['target_manifest']
                or module.spec!=RefinerSpec.from_dict(retained['target_manifest']['entries'][0]['spec'])):
            raise ValueError('MOSS retained refiner target changed before restoration')
        overrides.update(latent_detail_refiner=_SourceModel(module,spec=RefinerSpec.from_dict(retained['source_manifest']['entries'][0]['spec'])),
            local_refiner_manifest=retained['source_manifest'])
    if detached:
        from types import SimpleNamespace
        from core.models.components.local_refiner import RefinerSpec
        overrides['latent_detail_refiner']=SimpleNamespace(spec=RefinerSpec.from_dict(detached['manifest']['entries'][0]['spec']))
    elif attached:overrides['latent_detail_refiner']=None
    source=_SourceModel(model,**overrides)
    shadow=copy(trainer);shadow.transformer=source;shadow.transformer_original=source
    shadow.config=dict(trainer.config,dit_rewiring_spec=getattr(source,'_residual_unet_spec',None))
    return shadow


def validate_runtime_recipe(trainer,saved,current):
    source=source_view(trainer)
    if source is None or saved!=trainer.arch.training_runtime_recipe(source):
        raise ValueError('Training runtime recipe differs from the saved source checkpoint')


def retained_refiner(model, topology, config, *, alignment=None):
    from copy import deepcopy
    from dataclasses import replace,asdict
    from core.models.components.local_refiner import read_manifest, expected_shapes, make_manifest, manifest_entry, metadata_for,canonical_digest
    from .local_refiner import validate_execution, make_spec, resolve_profile
    from api.param_defaults import TRAINING_DEFAULTS as defaults
    module=getattr(model,'latent_detail_refiner',None)
    if module is None or config.get('latent_refiner',defaults['latent_refiner']) in ('off','detach'):return None
    validate_execution(model)
    source=read_manifest(metadata_for(model),model.state_dict())
    _,width=resolve_profile(config.get('latent_refiner_profile',defaults['latent_refiner_profile']),config.get('latent_refiner_width',defaults['latent_refiner_width']),saved=module.spec)
    if width<module.spec.width and config.get('latent_refiner_resize_policy',defaults['latent_refiner_resize_policy'])!='truncate':
        raise ValueError('MOSS retained refiner width reduction requires truncate policy')
    current=getattr(getattr(model,'vae_latent_bridge',None),'declaration',None)
    alignment=current if alignment is None else alignment
    if current is not None:
        if not isinstance(alignment,dict):raise ValueError('MOSS retained refiner requires its physical codec contract')
        ignored={'hidden_grid','source_token_stride'}
        if {k:v for k,v in current.items() if k not in ignored}!={k:v for k,v in alignment.items() if k not in ignored}:
            raise ValueError('MOSS retained refiner cannot change its physical codec contract')
        from core.models.components.parent_grid import ParentGrid
        stride=current.get('source_token_stride') or (ParentGrid.read(current['hidden_grid']).source_stride if current.get('hidden_grid') else current['old_scale']*2)
        if alignment.get('source_token_stride',stride)!=stride:
            raise ValueError('MOSS retained refiner cannot change the source codec token stride')
    from core.models.components import native_codec_io
    old=module.spec
    target=make_spec(model.config,model._moss_refiner_codec,old.profile,width=old.width,
        normalization_channels=old.normalization_channels,step_embedding_width=old.step_embedding_width,
        alignment=alignment,topology=topology,native_io=native_codec_io.declaration(model))
    if replace(target,feature_tap=old.feature_tap,grid=replace(target.grid,alignment_digest=old.grid.alignment_digest))!=old:
        raise ValueError('MOSS topology transition changes the physical refiner prediction contract')
    if expected_shapes(target)!=expected_shapes(module.spec):raise ValueError('MOSS topology transition changes refiner tensor shapes')
    entry=source['entries'][0]
    history=source.get('resizes',[])
    event=dict(stream=entry['stream'],from_width=module.spec.width,to_width=target.width,policy='preserve',
        seed=entry['seed'],step=max([record['step'] for record in history]+[0]),parent='moss-topology-transition',
        source_spec=canonical_digest(asdict(module.spec)),target_spec=canonical_digest(asdict(target)))
    manifest=make_manifest([manifest_entry(target,prefix=entry['prefix'],seed=entry['seed'],stream=entry['stream'],owner=entry['owner'])],
        resizes=[*history,event])
    return dict(source_manifest=deepcopy(source),target_manifest=manifest),target
