"""Explicit central-seed migration from a legacy MOSS codec bridge."""
import torch
from torch import nn
from core.models.components import native_codec_io
from api.param_defaults import MOSS_NATIVE_IO_DEFAULTS

CHANGED = ('video_embedder.', 'final_linear_video.', 'vae_latent_bridge.',
           'moss_partition_global_adapter.key.', 'moss_partition_global_adapter.value.',
           'moss_partition_global_adapter.query.',
           'moss_partition_global_adapter.input_halo', 'moss_partition_global_adapter.input_bias', 'moss_partition_global_adapter.input_noise',
           'parent_token_io.features.fine_input.', 'parent_token_io.features.phase')


def changed_parameter(name):
    return name.startswith(CHANGED)


@torch.no_grad()
def convert(model, *, validate_only=False):
    if type(validate_only) is not bool:raise ValueError('Native IO validation-only flag must be boolean')
    from core.adapters import is_adapter_covered
    from core.models.components.latent_adapter import uses_exposure_noise
    pair = getattr(model, 'vae_latent_bridge', None)
    if pair is None or native_codec_io.declaration(model) is not None:
        raise ValueError('Native MOSS IO migration requires a legacy spatial bridge')
    from .target_channel_io import MossTargetChannelIO
    target=isinstance(pair,MossTargetChannelIO)
    if (not target and (not hasattr(pair,'input') or not hasattr(pair,'output'))) or not pair.ready:
        raise ValueError('Native MOSS IO migration requires calibrated legacy coefficients')
    if (model.training or any(p.grad is not None for p in model.parameters())
            or getattr(model, '_layer_offload_conductor', None) is not None
            or hasattr(model, '_orig_mod') or any(is_adapter_covered(m) for m in model.modules())):
        raise ValueError('Native MOSS IO migration requires offline evaluation without live adapters or gradients')
    if (pair.declaration.get('grid_transport')
            or uses_exposure_noise(pair.declaration)):
        raise ValueError('Native MOSS IO migration requires native grids and estimated-noise boundaries')
    if pair.declaration.get('moss_parent_input') is not None and not validate_only:
        raise ValueError('Plain conversion cannot discard full spatial Parent corrections')
    if pair.declaration.get('output_prediction') is not None:
        raise ValueError('Plain velocity IO conversion cannot discard a clean prediction head')
    record = native_codec_io.from_alignment(pair.declaration)
    from .native_io_structure import prepare,apply
    structure=prepare(model,record)
    incoming, outgoing = model.video_embedder, model.final_linear_video
    if type(incoming) is not nn.Linear or type(outgoing) is not nn.Linear:
        raise ValueError('Native MOSS IO migration requires materialized floating patch projections')
    target_plan=None;projection_biases={}
    if target:
        from .native_io_target import prepare as prepare_target
        target_plan=prepare_target(model,record)
        width,channels=target_plan['width'],target_plan['channels']
        ein,bias,readout=target_plan['input'],target_plan['bias'],target_plan['output']
        summary=getattr(model,'moss_partition_global_adapter',None);projections={}
    else:
        a, b = pair.input.projection, pair.output.projection
        width, channels = a.weight.shape[:2]
        hidden = model.config.dim
        if (incoming.weight.shape != (hidden, width*4) or outgoing.weight.shape != (width*4, hidden)
                or incoming.bias is None or outgoing.bias is not None
                or b.weight.shape != (channels, width, 3, 3)
                or channels != record['channels'] or model.config.latent_channels != width*4):
            raise ValueError('Native MOSS IO migration source projections disagree with its codec')
        e, head = incoming.weight.detach().double(), outgoing.weight.detach().double()
        ac = a.weight.detach().to(e)[:, :, 1, 1]
        bc = b.weight.detach().to(head)[:, :, 1, 1]
        # MOSS packs channel before phase on both sides; Anima's output order differs.
        ein = torch.einsum('dcp,cn->dnp', e.reshape(hidden, width, 4), ac).flatten(1)
        bias = incoming.bias.double() + torch.einsum('dcp,c->d', e.reshape(hidden, width, 4), a.bias.to(e))
        readout = torch.einsum('oc,cpd->opd', bc, head.reshape(width, 4, hidden)).flatten(0, 1)
        summary = getattr(model, 'moss_partition_global_adapter', None)
        projections = {}
        if summary is not None:
            if summary.channel_io is not None or summary.channels != width*4:
                raise ValueError('Native MOSS IO migration requires legacy global-summary projections')
            for name in ('key', 'value', 'query'):
                old = getattr(summary, name)
                if type(old) is not nn.Linear or (old.bias is not None)!=summary.projection_bias or old.in_features != width*4+2:
                    raise ValueError('Native MOSS IO migration found incompatible global-summary IO')
                values = old.weight.detach().double()
                folded = torch.einsum('rcp,cn->rnp', values[:, :-2].reshape(summary.rank, width, 4), ac.to(values))
                projections[name] = (old, torch.cat((folded.flatten(1), values[:, -2:]), 1))
                if old.bias is not None:
                    projection_biases[name]=old.bias.detach().double()+torch.einsum('rcp,c->r',values[:,:-2].reshape(summary.rank,width,4),a.bias.double())
    tensors = [ein, bias, readout, *(value for _, value in projections.values())]
    if any(not torch.isfinite(value).all() for value in tensors):
        raise ValueError('Native MOSS IO migration produced nonfinite coefficients')
    def linear(old, weight, bias=None):
        # Allocate all replacements before mutating the source; preserve RNG and ownership.
        with torch.device('meta'):
            result = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None)
        result.weight = nn.Parameter(weight.to(old.weight).clone(), requires_grad=old.weight.requires_grad)
        if bias is not None:
            result.bias = nn.Parameter(bias.to(old.bias).clone(), requires_grad=old.bias.requires_grad)
        if not torch.isfinite(result.weight).all() or bias is not None and not torch.isfinite(result.bias).all():
            raise ValueError('Native MOSS IO migration overflowed the destination precision')
        return result.train(old.training)
    new_input, new_output = linear(incoming, ein, bias), linear(outgoing, readout)
    replacements = {name: linear(old, value,projection_biases.get(name)) for name, (old, value) in projections.items()}
    if validate_only:
        return dict(from_channels=width,to_channels=channels)
    before = dict(model.named_parameters())
    model.video_embedder, model.final_linear_video = new_input, new_output
    model.register_to_config(latent_channels=channels*4)
    if summary is not None:
        for name, layer in replacements.items():
            setattr(summary, name, layer)
        summary.channels = channels*4
    if target_plan is not None and target_plan['summary'] is not None:
        model.moss_partition_global_adapter=target_plan['summary']
    del model.vae_latent_bridge
    model.__dict__.pop('_moss_codec_artifact_identity', None)
    native_codec_io.install(model, record)
    apply(model,structure)
    after = dict(model.named_parameters())
    if any(after.get(name) is not value for name, value in before.items() if not changed_parameter(name)):
        raise RuntimeError('Native MOSS IO migration changed a shared parameter')
    return dict(**({} if not target else dict(source_channel_io='target_channels_v1')),**({} if structure['receipt'] is None else dict(structure=structure['receipt'])),version=1, initialization='central-seed-approximate', from_channels=width,
        to_channels=channels, output_bias='discarded', spatial_halos='discarded', noise_R='discarded',
        shared_parameters=sorted(name for name in after if not changed_parameter(name)),
        fresh_parameters=sorted(name for name in after if changed_parameter(name)),
        removed_parameters=sorted(set(before)-set(after)))


@torch.no_grad()
def export_checkpoint(source, output_dir, *, calibration_manifest=None, ridge=None, optimizer_state=MOSS_NATIVE_IO_DEFAULTS['optimizer_state'], output_prediction=MOSS_NATIVE_IO_DEFAULTS['output_prediction'], cancel_check=None, progress=None):
    """Write a separate converted model; old optimizer states require a fresh run."""
    import json
    from pathlib import Path
    from safetensors import safe_open
    from core.models.common.single_file_format import read_metadata
    from core.models.common.quantized_export import ShardWriter, DEFAULT_EXPORT_SHARD_BYTES
    from core.training.moss_full_export import inventory
    from .loader import load_components
    from .residual_unet import native_config
    from .partition_global import metadata_for
    if cancel_check is not None and not callable(cancel_check):raise ValueError('Native IO cancellation check must be callable')
    cancel_check=(lambda:None) if cancel_check is None else cancel_check
    progress=(lambda value:None) if progress is None else progress
    if not callable(progress):raise ValueError('Native IO progress callback must be callable')
    if optimizer_state not in ('fresh','shared'):raise ValueError('Invalid native IO optimizer state policy')
    if output_prediction not in ('velocity','sample'):raise ValueError('Invalid native IO output prediction')
    if output_prediction=='sample' and calibration_manifest is None:
        raise ValueError('Clean prediction requires calibration manifest/ridge')
    cancel_check()
    if (calibration_manifest is None)!=(ridge is None):
        raise ValueError('Native MOSS calibration requires both a manifest and explicit ridge')
    source, destination = Path(source).resolve(), Path(output_dir).resolve()
    if not source.is_file() or destination.exists() or not destination.parent.is_dir():
        raise ValueError('Native MOSS migration requires a checkpoint and a new output directory with an existing parent')
    metadata = read_metadata(str(source))
    if metadata.get('model_type') != 'moss_image':
        raise ValueError('Native MOSS migration requires a MOSS checkpoint')
    if any(key in metadata for key in ('moss_fp8_full', 'moss_schedule_free_artifact')):
        raise ValueError('Native MOSS migration currently requires ordinary floating or ConvRot checkpoint weights')
    _, locations, _ = inventory(source)
    cancel_check()
    progress(dict(phase='loading'))
    parts = load_components(source, torch_dtype=torch.float32)
    cancel_check()
    model = parts['transformer']
    clean_native=None
    if output_prediction=='sample' and getattr(model,'vae_latent_bridge',None) is None:
        clean_native=native_codec_io.declaration(model)
        if clean_native is None:
            from .codec_artifact import native_metadata
            from core.models.common.vae_source import read_vae_declaration,latent_space_hash
            codec=read_vae_declaration(native_metadata(parts['vae']))
            clean_native=dict(version=1,channels=int(codec['channels']),scale=8,ndim=4,norm='batchnorm',norm_pack=2,
                input_channels=3,source=parts['component_paths']['vae'],
                target_identity=latent_space_hash(codec['hash'],codec['config']))
    if calibration_manifest is None:
        progress(dict(phase='converting'))
        report = convert(model)
    else:
        from .native_io_calibration import prepare_cases,calibrate
        if output_prediction=='sample':
            from .clean_io_conversion import validate_source,calibrate
            validate_source(model,allow_legacy=True,native_record=clean_native)
        else:convert(model,validate_only=True)
        from .native_io_storage import NativeIOStorage
        with NativeIOStorage(destination.parent,cancel_check=cancel_check) as storage:
            training,validation,data=prepare_cases(parts,calibration_manifest,cancel_check=cancel_check,progress=progress,_storage=storage)
            report=calibrate(model,training,validation,ridge=ridge,cancel_check=cancel_check,progress=progress,_storage=storage,
                **({'native_record':clean_native} if output_prediction=='sample' else {}))
            report['calibration']['data']=data
    seed=None
    if optimizer_state=='shared':
        from .optimizer_warmstart import build
        progress(dict(phase='optimizer_capture'));seed=build(source,parts,cancel_check=cancel_check)
    if output_prediction=='sample':
        from core.models.components.spatial_swap import artifact_metadata as spatial_metadata
        from .clean_io_conversion import KEY as clean_key
        metadata.pop(native_codec_io.META_KEY,None)
        previous=metadata.pop('moss_native_io_migration',None)
        if previous is not None:report['source_native_io_migration']=json.loads(previous)
        metadata.pop('moss_optimizer_warmstart',None)
        if clean_native is not None and parts['declared_vae'] is None:
            from .codec_artifact import native_metadata
            metadata.update(native_metadata(parts['vae']))
        metadata.update(spatial_metadata(model))
        metadata[clean_key]=json.dumps(dict(report,source=str(source)),sort_keys=True)
    else:
        metadata.pop('component.vae.alignment', None)
        metadata.update(native_codec_io.metadata(model))
    metadata.update(metadata_for(model))
    from .residual_unet import model_topology_metadata
    from core.models.components.local_refiner import metadata_for as refiner_metadata
    metadata.update(model_topology_metadata(model))
    metadata.update(refiner_metadata(model))
    metadata['moss_image_config'] = json.dumps(native_config(model), sort_keys=True)
    if output_prediction!='sample':metadata['moss_native_io_migration'] = json.dumps(dict(report, source=str(source), optimizer='fresh-run-required'), sort_keys=True)
    # Source component locators may be relative to a different directory.
    paths = parts['component_paths']
    locators = dict(format='moss-components-v2', **{key:paths[key] for key in ('text_encoder', 'vae', 'tokenizer')})
    cancel_check()
    progress(dict(phase='writing'))
    destination.mkdir()
    writer=None;seed_path=None;seed_temporary=None
    try:
        if seed is not None:
            from .optimizer_warmstart import FILENAME,FORMAT
            from .relora import file_digest
            progress(dict(phase='optimizer_writing'));cancel_check()
            seed_path=destination/FILENAME;seed_temporary=destination/(FILENAME+'.tmp')
            class CheckedWriter:
                def __init__(self,stream):self.stream=stream;self.failure=None
                def write(self,value):
                    try:cancel_check();return self.stream.write(value)
                    except BaseException as error:
                        if self.failure is None:self.failure=error
                        raise
                def flush(self):return self.stream.flush()
                def tell(self):return self.stream.tell()
            with seed_temporary.open('wb') as stream:
                checked=CheckedWriter(stream)
                try:torch.save(seed,checked)
                except BaseException:
                    if checked.failure is not None:raise checked.failure from None
                    raise
            cancel_check();seed_temporary.replace(seed_path)
            report['optimizer_seed']=dict(format=FORMAT,file=FILENAME,sha256=file_digest(seed_path),algorithm=seed['algorithm'],
                records=len(seed['entries']),removed_records=seed['removed_records'],discarded_pending_gradients=seed['discarded_pending_gradients'])
            if output_prediction=='sample':
                metadata[clean_key]=json.dumps(dict(report,source=str(source)),sort_keys=True)
            else:metadata['moss_native_io_migration']=json.dumps(dict(report,source=str(source),optimizer='fresh-run-required'),sort_keys=True)
        writer=ShardWriter(str(destination/('moss_image_clean_io.safetensors' if output_prediction=='sample' else 'moss_image_native_io.safetensors')),metadata,DEFAULT_EXPORT_SHARD_BYTES)
        tensors=model.state_dict()
        for index,(name,value) in enumerate(tensors.items()):
            cancel_check()
            if index%max(1,len(tensors)//100)==0:progress(dict(phase='writing',current=index,total=len(tensors)))
            writer.add(name, value.detach().cpu().contiguous())
        progress(dict(phase='writing_companions'))
        embed_native=clean_native is not None and parts['declared_vae'] is None
        if embed_native:
            for name,value in parts['vae'].state_dict().items():
                cancel_check();writer.add('vae.'+name,value.detach().cpu().contiguous())
        for file in sorted(set(locations.values())):
            with safe_open(str(file), framework='pt', device='cpu') as handle:
                for name in handle.keys():
                    if name.startswith(('text_encoder.', 'vae.')) and not (embed_native and name.startswith('vae.')):
                        cancel_check()
                        writer.add(name, handle.get_tensor(name))
        cancel_check()
        written = Path(writer.close())
        written.with_name(written.name+'.components.json').write_text(json.dumps(locators, indent=2)+'\n', encoding='utf-8')
    except BaseException:
        if writer is not None:writer.abort()
        if seed_path is not None:seed_path.unlink(missing_ok=True)
        if seed_temporary is not None:seed_temporary.unlink(missing_ok=True)
        raise
    return written, report


MIGRATION_KEY='moss_native_io_migration'
MIGRATION_ATTR='_moss_native_io_migration_raw'


def migration_summary(metadata):
    import json,math
    from pathlib import Path
    raw=metadata.get(MIGRATION_KEY)
    if raw is None:return None
    if not isinstance(raw,str) or len(raw.encode('utf-8'))>4*1024*1024:raise ValueError('Invalid native IO migration receipt')
    def reject(value):raise ValueError('Nonfinite native IO migration receipt')
    record=json.loads(raw,parse_constant=reject)
    if (not isinstance(record,dict) or type(record.get('version')) is not int or record['version']!=1
            or record.get('initialization')!='central-seed-approximate' or record.get('optimizer')!='fresh-run-required'
            or any(type(record.get(key)) is not int or record[key]<1 for key in ('from_channels','to_channels'))
            or not isinstance(record.get('source'),str) or not record['source']):
        raise ValueError('Invalid native IO migration receipt')
    summary=dict(version=1,initialization=record['initialization'],source_checkpoint=Path(record['source']).name,
        from_channels=record['from_channels'],to_channels=record['to_channels'],optimizer=record['optimizer'])
    if 'source_channel_io' in record:
        if record['source_channel_io']!='target_channels_v1':raise ValueError('Invalid source channel IO receipt')
        summary['source_channel_io']=record['source_channel_io']
    if 'structure' in record:
        from .native_io_structure import read
        summary['structure']=read(record['structure'])
        if (record['structure']['source_config']['latent_channels']!=record['from_channels']*4
                or record['structure']['target_config']['latent_channels']!=record['to_channels']*4):
            raise ValueError('Native IO structure receipt disagrees with converted channels')
    if 'optimizer_seed' in record:
        from .optimizer_warmstart import FORMAT,FILENAME
        seed=record['optimizer_seed']
        if (not isinstance(seed,dict) or seed.get('format')!=FORMAT or seed.get('file')!=FILENAME
                or seed.get('algorithm') not in ('AdamW','Adafactor')
                or any(type(seed.get(key)) is not int or seed[key]<0 for key in ('records','removed_records','discarded_pending_gradients'))
                or not isinstance(seed.get('sha256'),str) or len(seed['sha256'])!=64 or any(c not in '0123456789abcdef' for c in seed['sha256'])):
            raise ValueError('Invalid native IO optimizer seed receipt')
        summary['optimizer_seed']=dict(seed)
    calibration=record.get('calibration')
    if calibration is not None:
        if (not isinstance(calibration,dict) or calibration.get('format')!='moss-plain-io-ridge-v1'
                or calibration.get('quality_acceptance')!='not-established'
                or type(calibration.get('ridge')) not in (int,float) or not 0<calibration['ridge']<=1
                or any(type(calibration.get(key)) is not int or calibration[key]<1 for key in ('training_cases','validation_cases'))):
            raise ValueError('Invalid native IO calibration receipt')
        metrics={}
        for key in ('validation_seed','validation_fitted'):
            value=calibration.get(key)
            if (not isinstance(value,dict) or not {'mse','relative_mse','values','cases'}<=value.keys()
                    or any(type(value.get(k)) is not int or value[k]<1 for k in ('values','cases'))
                    or value['cases']!=calibration['validation_cases']
                    or any(type(value.get(k)) not in (int,float) or not math.isfinite(value[k]) or value[k]<0
                        for k in ('mse',))
                    or value.get('relative_mse') is not None and (type(value['relative_mse']) not in (int,float)
                        or not math.isfinite(value['relative_mse']) or value['relative_mse']<0)):
                raise ValueError('Invalid native IO validation metrics')
            metrics[key]={k:value[k] for k in ('mse','relative_mse','values','cases')}
        data=calibration.get('data');digest=data.get('manifest_sha256') if isinstance(data,dict) else None
        if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Invalid native IO calibration manifest identity')
        summary['calibration']=dict(format=calibration['format'],ridge=calibration['ridge'],
            training_cases=calibration['training_cases'],validation_cases=calibration['validation_cases'],
            manifest_sha256=digest,measurement_stage='migration_initialization',quality_acceptance='not-established',**metrics)
    return summary


def restore_migration(model, metadata):
    from .clean_io_conversion import restore
    restore(model,metadata)
    summary=migration_summary(metadata)
    if summary is None:return
    native=native_codec_io.declaration(model)
    if native is None or native['channels']!=summary['to_channels']:
        raise ValueError('Native IO migration receipt disagrees with the model codec')
    alignment=summary.get('structure',{}).get('parent_io',{}).get('alignment')
    if alignment is not None and native['scale']!=alignment['new_scale']:
        raise ValueError('Native IO migration hidden grid differs from the saved codec scale')
    setattr(model,MIGRATION_ATTR,metadata[MIGRATION_KEY])


def migration_metadata(model):
    from .clean_io_conversion import metadata as clean_metadata
    metadata=clean_metadata(model)
    raw=getattr(model,MIGRATION_ATTR,None)
    if raw is not None:metadata[MIGRATION_KEY]=raw
    restore_migration(model,metadata)
    return metadata
