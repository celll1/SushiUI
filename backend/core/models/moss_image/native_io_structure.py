"""Preserve learned hidden-space structure while rebasing native codec IO."""
from copy import deepcopy
from dataclasses import asdict
import json
from .residual_unet import native_config,validate_topology_identity
from core.rewiring.spec import digest

FORMAT='moss-native-io-structure-v1'


def prepare(model,record):
    from core.models.components.local_refiner import MODULE_NAME,metadata_for,read_manifest,expected_shapes,manifest_entry,make_manifest,LocalLatentRefiner
    from .local_refiner import make_spec
    source=native_config(model);target=dict(source,latent_channels=record['channels']*4)
    old=getattr(model,'_residual_unet_spec',None)
    from .native_io_parent import prepare as prepare_parent
    parent=prepare_parent(model,record)
    new=None
    if old is not None:
        old=validate_topology_identity(old,source)
        from .residual_unet import model_topology_metadata
        model_topology_metadata(model)
        new=validate_topology_identity(dict(deepcopy(old),base_config_sha256=digest(target)),target)
        if old['method']=='hybrid_unet_ssdit':
            modules=getattr(model,'rewiring_modules',None)
            if modules is None or modules.declaration!=old:raise ValueError('Native IO hybrid declaration mismatch')
    module=getattr(model,MODULE_NAME,None);manifest=getattr(model,'local_refiner_manifest',None)
    next_spec=next_manifest=None
    if module is not None or manifest is not None:
        if not isinstance(module,LocalLatentRefiner):raise ValueError('Native IO requires a declared MOSS local refiner')
        manifest=read_manifest(metadata_for(model),model.state_dict())
        codec=getattr(model,'_moss_refiner_codec',None)
        settings=dict(width=module.spec.width,normalization_channels=module.spec.normalization_channels,
            step_embedding_width=module.spec.step_embedding_width)
        expected=make_spec(source,codec,module.spec.profile,alignment=model.vae_latent_bridge.declaration,topology=old,**settings)
        if module.spec!=expected:raise ValueError('Native IO source refiner declaration mismatch')
        next_spec=make_spec(target,codec,module.spec.profile,topology=new,native_io=record,**settings)
        if expected_shapes(next_spec)!=expected_shapes(module.spec):raise ValueError('Native IO refiner parameter geometry changed')
        entry=manifest['entries'][0]
        next_manifest=make_manifest([manifest_entry(next_spec,prefix=entry['prefix'],seed=entry['seed'],stream=entry['stream'],owner=entry['owner'])])
    receipt=None if old is None and module is None else dict(format=FORMAT,source_config=source,target_config=target,
        source_topology=old,target_topology=new,source_refiner=manifest,target_refiner=next_manifest,weights='unchanged')
    if parent is not None:
        receipt.update(parent_io=parent['receipt'],weights='unchanged-parent-retained' if parent.get('retained') else 'hidden-unchanged-parent-folded')
    if receipt is not None:read(receipt)
    return dict(topology=new,refiner=next_spec,manifest=next_manifest,parent=parent,receipt=receipt)


def apply(model,plan):
    from .native_io_parent import apply as apply_parent
    apply_parent(model,plan['parent'])
    if plan['topology'] is not None:
        model._residual_unet_spec=plan['topology']
        if hasattr(model,'rewiring_modules'):model.rewiring_modules.declaration=plan['topology']
    if plan['parent'] is not None:
        from .residual_unet import restore_topology
        restore_topology(model,plan['topology'])
    if plan['refiner'] is not None:
        model.latent_detail_refiner.spec=plan['refiner']
        model.local_refiner_manifest=plan['manifest']


def snapshot(model):
    names=('_residual_unet_spec','local_refiner_manifest')
    attrs={name:model.__dict__[name] for name in names if name in model.__dict__}
    hybrid=getattr(model,'rewiring_modules',None);refiner=getattr(model,'latent_detail_refiner',None)
    parent=getattr(model,'parent_token_io',None)
    return attrs,None if hybrid is None else hybrid.declaration,None if refiner is None else refiner.spec,\
        None if parent is None else (parent.features.fine_input,parent.features.phase)


def restore(model,state):
    attrs,hybrid,refiner,parent=state
    for name in ('_residual_unet_spec','local_refiner_manifest'):
        if name in attrs:model.__dict__[name]=attrs[name]
        else:model.__dict__.pop(name,None)
    if hybrid is not None:model.rewiring_modules.declaration=hybrid
    if refiner is not None:model.latent_detail_refiner.spec=refiner
    if parent is not None:
        model.parent_token_io.features.fine_input,model.parent_token_io.features.phase=parent
        from core.rewiring.parent_grid import install as install_parent
        install_parent(model,attrs.get('_residual_unet_spec'),'moss_image')


def read(record):
    from core.models.components.local_refiner import METADATA_KEY,read_manifest,RefinerSpec,expected_shapes,make_manifest,manifest_entry,canonical_digest
    keys={'format','source_config','target_config','source_topology','target_topology','source_refiner','target_refiner','weights'}
    from .native_io_parent import RETAIN_FORMAT
    expected_weights=('unchanged-parent-retained' if isinstance(record,dict) and isinstance(record.get('parent_io'),dict) and record['parent_io'].get('format')==RETAIN_FORMAT else 'hidden-unchanged-parent-folded')
    if not isinstance(record,dict) or set(record) not in (keys,keys|{'parent_io'}) or record['format']!=FORMAT or record['weights']!=(expected_weights if 'parent_io' in record else 'unchanged'):
        raise ValueError('Invalid native IO structure receipt')
    if any(not isinstance(record[key],dict) for key in ('source_config','target_config')):
        raise ValueError('Invalid native IO structure config')
    source=native_config(record['source_config']);target=native_config(record['target_config'])
    if dict(source,latent_channels=target['latent_channels'])!=target:raise ValueError('Native IO changed hidden-space model geometry')
    old,new=record['source_topology'],record['target_topology']
    if (old is None)!=(new is None):raise ValueError('Native IO discarded its U-Net topology')
    result=dict(format=FORMAT,weights=record['weights'])
    if old is not None:
        old=validate_topology_identity(old,source);new=validate_topology_identity(new,target)
        if bool(old.get('parent_grid'))!=('parent_io' in record) or dict(old,base_config_sha256=new['base_config_sha256'])!=new:
            raise ValueError('Native IO changed the learned U-Net structure')
        result['topology']=dict(method=new['method'],source_sha256=digest(old),target_sha256=digest(new))
    if 'parent_io' in record:
        from .native_io_parent import read as read_parent
        result['parent_io']=read_parent(record['parent_io'],source,target,new)
    before,after=record['source_refiner'],record['target_refiner']
    if (before is None)!=(after is None):raise ValueError('Native IO discarded its local refiner')
    if before is not None:
        for manifest in (before,after):read_manifest({METADATA_KEY:json.dumps(manifest)})
        if len(before['entries'])!=1 or len(after['entries'])!=1:raise ValueError('Invalid native IO refiner entries')
        entry=before['entries'][0];updated=after['entries'][0]
        a,b=RefinerSpec.from_dict(entry['spec']),RefinerSpec.from_dict(updated['spec'])
        from .local_refiner import feature_tap
        if (expected_shapes(a)!=expected_shapes(b) or a.feature_tap!=feature_tap(old) or b.feature_tap!=feature_tap(new)
                or dict(asdict(a),grid=asdict(b.grid),feature_tap=b.feature_tap)!=asdict(b)
                or dict(asdict(a.grid),source_identity=b.grid.source_identity,alignment_digest=b.grid.alignment_digest)!=asdict(b.grid)
                or b.grid.source_identity!=b.grid.target_identity
                or dict(entry,spec=updated['spec'])!=updated
                or after!=make_manifest([updated])):raise ValueError('Native IO changed refiner parameter geometry')
        result['refiner']=dict(source_manifest_sha256=canonical_digest(before),target_manifest_sha256=canonical_digest(after),
            archived_resizes=len(before.get('resizes',[])))
    if old is None and before is None:raise ValueError('Empty native IO structure receipt')
    return result
