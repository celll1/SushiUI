"""Explicit offline calibration of a native MOSS clean prediction head."""
from itertools import chain
import math
import torch


def validate_source(model,*,allow_legacy=False,native_record=None):
    from .native_io_conversion import convert as validate_native
    from .target_channel_io import MossTargetChannelIO
    pair=getattr(model,'vae_latent_bridge',None)
    from core.models.components.latent_adapter import SpatialAlignmentPair
    legacy=allow_legacy and isinstance(pair,SpatialAlignmentPair) and pair.declaration.get('channel_io') is None
    native=None
    if pair is None:
        from core.models.components import native_codec_io
        native=native_codec_io.declaration(model) if native_record is None else native_codec_io.validate(native_record)
    if native is None and (not (isinstance(pair,MossTargetChannelIO) or legacy) or pair.declaration.get('output_prediction') is not None):
        raise ValueError('MOSS clean migration requires calibrated spatial or target-channel velocity IO')
    if getattr(model,'latent_detail_refiner',None) is not None:
        raise ValueError('Detach the velocity refiner before MOSS clean migration')
    if native is None:validate_native(model,validate_only=True)
    else:
        from torch import nn
        from core.adapters import is_adapter_covered
        from core.models.components import native_codec_io
        if (model.training or any(p.grad is not None for p in model.parameters())
                or getattr(model,'_layer_offload_conductor',None) is not None or hasattr(model,'_orig_mod')
                or any(is_adapter_covered(m) for m in model.modules())):
            raise ValueError('MOSS clean migration requires offline evaluation without live adapters or gradients')
        if (native_codec_io.declaration(model) not in (None,native) or model.config.latent_channels!=native['channels']*4
                or type(model.video_embedder) is not nn.Linear or type(model.final_linear_video) is not nn.Linear
                or model.video_embedder.weight.shape!=(model.config.dim,native['channels']*4)
                or model.final_linear_video.weight.shape!=(native['channels']*4,model.config.dim)
                or model.final_linear_video.bias is not None):
            raise ValueError('MOSS native clean source projections disagree with its codec')
    if any(p.device.type!='cpu' or p.is_floating_point() and p.dtype!=torch.float32 for p in model.parameters()):
        raise ValueError('MOSS clean migration requires offline FP32 CPU parameters')
    if any(value.device.type!='cpu' for value in model.buffers()):raise ValueError('MOSS clean migration requires CPU buffers')
    return native if native is not None else pair


@torch.no_grad()
def convert(model,coefficient):
    from core.models.components.latent_adapter import validate_declaration
    from .target_channel_io import MossTargetChannelIO
    pair=validate_source(model);hidden=model.config.dim;channels=pair.channels
    if (not torch.is_tensor(coefficient) or coefficient.device.type!='cpu'
            or coefficient.shape!=(channels*4,hidden*2) or not coefficient.is_floating_point()
            or not torch.isfinite(coefficient).all()):
        raise ValueError('MOSS clean fit requires finite native [h,sigma*h] readout coefficients')
    declaration=dict(pair.declaration,output_prediction='sample_v1')
    if declaration.get('noise_policy') is not None:declaration['output_noise_disabled']=True
    declaration=dict(validate_declaration(declaration))
    with torch.random.fork_rng(devices=[]):replacement=MossTargetChannelIO(declaration,hidden,2)
    replacement.to(model.final_linear_video.weight)
    state=replacement.state_dict()
    for name,value in pair.state_dict().items():
        if name!='identity' and name in state:state[name].copy_(value)
    replacement.load_state_dict(state,strict=True)
    replacement.output_time.copy_(coefficient[:,hidden:].to(replacement.output_time))
    replacement.output_halo.zero_();replacement.output_bias.zero_()
    base=coefficient[:,:hidden].to(model.final_linear_video.weight)
    if not torch.isfinite(base).all() or not torch.isfinite(replacement.output_time).all():
        raise ValueError('MOSS clean fit overflowed readout precision')
    for name,parameter in replacement.named_parameters():
        source=dict(pair.named_parameters()).get(name)
        parameter.requires_grad_(model.final_linear_video.weight.requires_grad if source is None else source.requires_grad)
    replacement.train(pair.training)
    model.final_linear_video.weight.copy_(base)
    model.vae_latent_bridge=replacement
    model.__dict__.pop('_moss_codec_artifact_identity',None)
    return dict(format='moss-clean-io-v1',output_prediction='sample_v1',loss_target='sample',
        channels=channels,scale=declaration['new_scale'],output_R_removed=True,quality_acceptance='not-established')


@torch.no_grad()
def _calibrate_target(model,training,validation,*,ridge,cancel_check=None,progress=None,_storage=None):
    from .native_io_calibration import validate_cases,case_digest,capture,prediction,rows,RidgeProjection
    if type(ridge) not in (int,float) or not math.isfinite(ridge) or not 0<ridge<=1:
        raise ValueError('MOSS clean calibration requires ridge in (0,1]')
    pair=validate_source(model);channels=pair.channels*4;hidden=model.config.dim
    cancel_check=(lambda:None) if cancel_check is None else cancel_check
    progress=(lambda value:None) if progress is None else progress
    training=validate_cases(training,model,channels,cancel_check=cancel_check)
    validation=validate_cases(validation,model,channels,cancel_check=cancel_check)
    hashes=set()
    for item in training:
        cancel_check();hashes.add(case_digest(item))
    for item in validation:
        cancel_check()
        if case_digest(item) in hashes:raise ValueError('MOSS clean validation repeats a training case')
    fit=RidgeProjection();targets=[] if _storage is None else _storage.sequence()
    parent=getattr(model,'parent_token_io',None)
    with capture(model) as tapped:
        for index,item in enumerate(chain(training,validation)):
            cancel_check();progress(dict(phase='teacher_capture',current=index,total=len(training)+len(validation)))
            tapped['case']=item
            for key in ('embedding','readout','parent_head'):tapped[key].clear()
            velocity=prediction(model,item)
            sigma=item['timestep'].reshape(-1)/1000
            if len(sigma)==1:sigma=sigma.expand(len(velocity))
            clean=item['state']-sigma[:,None,None,None]*velocity
            if not torch.isfinite(clean).all():raise ValueError('MOSS source clean estimate is nonfinite')
            if index>=len(training):targets.append(clean.detach().clone());continue
            if len(tapped['readout'])!=len(velocity):raise ValueError('MOSS clean capture requires one readout per image')
            for image,features in enumerate(tapped['readout']):
                expected=clean[image:image+1]
                if parent is None:design,truth=features,rows(expected)
                else:
                    from .native_io_parent import regression_rows
                    if len(tapped['parent_head'])!=len(velocity):raise ValueError('MOSS clean capture lost a Parent head')
                    design,truth=regression_rows(parent,features,tapped['parent_head'][image],expected)
                fit.add(torch.cat((design,sigma[image]*design),-1),truth)
    cancel_check();progress(dict(phase='readout_fit'))
    coefficient=fit.finish(ridge)
    if parent is not None:
        coefficient=torch.cat([part.reshape(-1,4,hidden).flatten(0,1) for part in coefficient.chunk(2,1)],1)
    before=model.final_linear_video.weight.detach().clone()
    missing=object();identity=model.__dict__.get('_moss_codec_artifact_identity',missing)
    try:
        report=convert(model,coefficient)
        error=energy=0.;count=0
        for item,target in zip(validation,targets):
            cancel_check();progress(dict(phase='validation_fitted'))
            actual=model(item['state'],item['timestep'],item['text'],item['mask'],return_clean_prediction=True).sample.double()
            if actual.shape!=target.shape or not torch.isfinite(actual).all():raise ValueError('MOSS clean calibration produced an invalid held-out prediction')
            truth=target.double();error+=float((actual-truth).square().sum());energy+=float(truth.square().sum());count+=truth.numel()
        report['calibration']=dict(ridge=float(ridge),training_cases=len(training),validation_cases=len(validation),rows=fit.rows,
            clean_mse=error/count,clean_relative_mse=None if energy==0 else error/energy)
        return report
    except BaseException:
        model.vae_latent_bridge=pair;model.final_linear_video.weight.copy_(before)
        if identity is missing:model.__dict__.pop('_moss_codec_artifact_identity',None)
        else:model._moss_codec_artifact_identity=identity
        raise


@torch.no_grad()
def calibrate(model,training,validation,*,ridge,cancel_check=None,progress=None,_storage=None,native_record=None):
    from .clean_io_legacy import target_input
    with target_input(model,native_record=native_record) as source:
        report=_calibrate_target(model,training,validation,ridge=ridge,cancel_check=cancel_check,progress=progress,_storage=_storage)
        if source is not None:report['source_input_conversion']=source
        return report


KEY='moss_clean_io_migration'
ATTR='_moss_clean_io_migration_raw'


def summary(metadata):
    import json
    from pathlib import Path
    raw=(metadata or {}).get(KEY)
    if raw is None:return None
    if not isinstance(raw,str) or len(raw.encode('utf-8'))>4*1024*1024:raise ValueError('Invalid MOSS clean IO receipt')
    def reject(value):raise ValueError('Nonfinite MOSS clean IO receipt')
    value=json.loads(raw,parse_constant=reject)
    if (not isinstance(value,dict) or value.get('format')!='moss-clean-io-v1'
            or value.get('output_prediction')!='sample_v1' or value.get('loss_target')!='sample'
            or value.get('output_R_removed') is not True or value.get('quality_acceptance')!='not-established'
            or any(type(value.get(k)) is not int or value[k]<1 for k in ('channels','scale'))
            or not isinstance(value.get('source'),str) or not value['source']):
        raise ValueError('Invalid MOSS clean IO receipt')
    calibration=value.get('calibration')
    if (not isinstance(calibration,dict) or not {'ridge','training_cases','validation_cases','rows','clean_mse','clean_relative_mse'}<=calibration.keys()
            or type(calibration.get('ridge')) not in (int,float) or not 0<calibration['ridge']<=1
            or any(type(calibration.get(k)) is not int or calibration[k]<1 for k in ('training_cases','validation_cases','rows'))
            or type(calibration.get('clean_mse')) not in (int,float) or not math.isfinite(calibration['clean_mse']) or calibration['clean_mse']<0
            or calibration.get('clean_relative_mse') is not None and (type(calibration['clean_relative_mse']) not in (int,float)
                or not math.isfinite(calibration['clean_relative_mse']) or calibration['clean_relative_mse']<0)):
        raise ValueError('Invalid MOSS clean IO calibration metrics')
    data=calibration.get('data');digest=data.get('manifest_sha256') if isinstance(data,dict) else None
    if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('Invalid MOSS clean IO manifest identity')
    result=dict(format=value['format'],output_prediction='sample_v1',loss_target='sample',channels=value['channels'],scale=value['scale'],
        source_checkpoint=Path(value['source']).name,output_R_removed=True,quality_acceptance='not-established',
        calibration={**{k:calibration[k] for k in ('ridge','training_cases','validation_cases','rows','clean_mse','clean_relative_mse')},
            'manifest_sha256':digest,'measurement_stage':'migration_initialization'})
    if 'optimizer_seed' in value:
        from .optimizer_warmstart import seed_description
        result['optimizer_seed']=seed_description(value['optimizer_seed'])
    if 'source_input_conversion' in value:
        from .clean_io_legacy import read
        source=read(value['source_input_conversion'])
        if source['output_channels']!=value['channels']:raise ValueError('Legacy clean input receipt channel mismatch')
        result['source_input_conversion']=source
    return result


def restore(model,metadata):
    from core.models.components.target_channel_io import predicts_clean
    value=summary(metadata)
    if value is None:return
    pair=getattr(model,'vae_latent_bridge',None)
    if (not predicts_clean(model) or hasattr(pair,'output_noise') or pair.channels!=value['channels']
            or pair.declaration['new_scale']!=value['scale'] or pair.output_time.shape!=model.final_linear_video.weight.shape):
        raise ValueError('MOSS clean receipt disagrees with its saved prediction head')
    if 'source_input_conversion' in value:
        from .residual_unet import native_config
        from .depth_conversion import matches_config
        if not matches_config(model,value['source_input_conversion']['target_config']):raise ValueError('Legacy clean receipt disagrees with its model configuration')
    source=value.get('source_input_conversion')
    if source is not None and source.get('parent_input')!=pair.declaration.get('moss_parent_input'):
        raise ValueError('Legacy clean receipt disagrees with its Parent input port')
    setattr(model,ATTR,metadata[KEY])


def metadata(model):
    raw=getattr(model,ATTR,None)
    if raw is None:return {}
    value={KEY:raw};restore(model,value)
    return value
