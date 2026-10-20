"""Actual bnb CPU state transport; CUDA optimizer updates remain a separate gate."""
from copy import deepcopy
import json
from types import SimpleNamespace
import pytest
import torch
import bitsandbytes as bnb
from core.training.base_trainer import BaseTrainer
from core.training.local_refiner import prepare_optimizer_states
from core.rewiring.transition import prepare_optimizer
from moss_image_structure_transition_test import tiny,spec_for,config
from moss_image_local_refiner_test import attach,codec
from core.models.moss_image.codec_artifact import native_metadata
from core.models.common.vae_source import read_vae_declaration
from core.models.moss_image.residual_unet import configure_training_topology
from moss_image_schedule_free_test import same

CLASSES=('AdamW8bit','Lion8bit','PagedAdamW8bit','PagedLion8bit')


def optimizer(kind,groups,storage):
    return getattr(bnb.optim,kind)(groups,lr=.003,weight_decay=.01,
        min_8bit_size=0 if storage=='quantized' else 4096,percentile_clipping=99)


def initialize(opt):
    for gi,group in enumerate(opt.param_groups):
        for pi,p in enumerate(group['params']):
            opt.init_state(group,p,gi,pi)
            row=opt.state[p];row['step']=7
            for key in ('state1','state2'):
                if key not in row:continue
                tensor=row[key]
                if tensor.dtype==torch.uint8:
                    tensor.copy_(torch.arange(p.numel()).remainder(256).reshape_as(tensor).to(torch.uint8))
                else:tensor.copy_(torch.linspace(.01,.2,p.numel()).reshape_as(tensor))
            for key in ('absmax1','absmax2'):
                if key in row:row[key].fill_(.125)


def decoded(row,key):
    value=row[key]
    if value.dtype!=torch.uint8:return value.float().flatten()
    suffix=key[-1];ids=torch.arange(value.numel())//256
    return row['qmap'+suffix][value.flatten().long()]*row['absmax'+suffix][ids]


@pytest.mark.parametrize('kind',CLASSES)
@pytest.mark.parametrize('storage',['quantized','clipped_float'])
def test_native_bnb_entry_with_larger_auxiliary_state_fits(kind,storage):
    p=torch.nn.Parameter(torch.ones(3,5));opt=optimizer(kind,[p],storage);initialize(opt)
    row=opt.state[p]
    assert max(v.numel() for v in row.values() if torch.is_tensor(v))>p.numel()
    assert BaseTrainer._optimizer_state_entry_fits_param(row,p)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('kind,key',[(k,key) for k in CLASSES for key in ('state1','state2') if key=='state1' or 'Adam' in k])
@pytest.mark.parametrize('storage',['quantized','clipped_float'])
@pytest.mark.parametrize('damage',['wrong_size','not_tensor'])
def test_each_native_bnb_moment_size_is_checked(kind,key,storage,damage):
    p=torch.nn.Parameter(torch.ones(20,20));opt=optimizer(kind,[p],storage);initialize(opt)
    row=deepcopy(opt.state[p]);row[key]=None if damage=='not_tensor' else torch.zeros(p.numel()-1,dtype=row[key].dtype)
    assert not BaseTrainer._optimizer_state_entry_fits_param(row,p)


def owner(model):
    trainer=SimpleNamespace(transformer=model,device='cpu',log_prefix='[bnb CPU]')
    trainer._build_ema_param_name_map=lambda:{id(p):'transformer.'+n for n,p in model.named_parameters()}
    trainer._optimizer_state_entry_fits_param=BaseTrainer._optimizer_state_entry_fits_param
    return trainer


def groups(model,mode,reverse=False):
    result=[]
    for branch in (False,True):
        if mode=='base_only' and branch or mode=='refiner_only' and not branch:continue
        parameters=[p for n,p in model.named_parameters() if n.startswith('latent_detail_refiner.')==branch]
        if reverse:parameters.reverse()
        if parameters:result.append(dict(params=parameters,component='refiner' if branch else 'unet',lr=.003*(.37 if branch else 1)))
    return result[::-1] if reverse else result


@pytest.mark.parametrize('kind',CLASSES)
@pytest.mark.parametrize('storage',['quantized','clipped_float'])
@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
@pytest.mark.parametrize('target',['hybrid','parent'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_moss_refiner_topology_transport_preserves_native_bnb_state(tmp_path,kind,storage,mode,target,dtype,*,damage=None,width=6):
    model=tiny(dtype=dtype);vae=codec();decl=read_vae_declaration(native_metadata(vae));attach(model,decl);model._moss_refiner_codec=decl
    model.local_refiner_training_mode='joint'
    original_manifest=deepcopy(model.local_refiner_manifest)
    from safetensors.torch import save_file
    from core.models.components.local_refiner import metadata_for
    from moss_image_native_test import CONFIG
    source=tmp_path/'source.safetensors'
    source_state={n:v.contiguous() for n,v in model.state_dict().items()}
    source_state.update({'vae.'+n:v.contiguous() for n,v in vae.state_dict().items()})
    save_file(source_state,str(source),metadata=dict(
        model_type='moss_image',moss_image_config=json.dumps(dict(CONFIG,num_layers=4)),**native_metadata(vae),**metadata_for(model)))
    source.with_name('source_state.json').write_text(json.dumps(dict(global_step=14,gradient_accumulation_steps=2,
        local_refiner_state=dict(manifest=original_manifest,mode='joint'))),encoding='utf-8')
    from core.models.moss_image.model import load_transformer
    reloaded=load_transformer(source,dtype=dtype)
    for name,value in model.state_dict().items():
        torch.testing.assert_close(value,reloaded.state_dict()[name],rtol=0,atol=0)
    old=optimizer(kind,groups(model,'joint'),storage);initialize(old)
    names=owner(model)._build_ema_param_name_map();saved=old.state_dict()
    saved['_sushi_param_names']=[[names[id(p)] for p in g['params']] for g in old.param_groups];saved['_sushi_opt_class']=type(old).__name__
    original=deepcopy(saved)
    rows={n:saved['state'][i] for ns,g in zip(saved['_sushi_param_names'],saved['param_groups']) for n,i in zip(ns,g['params'])}
    if damage:
        name=max((n for n in rows if ('latent_detail_refiner.' in n)==(damage=='refiner')),key=lambda n:rows[n]['state1'].numel())
        key='state2' if 'state2' in rows[name] else 'state1';rows[name][key]=torch.zeros(rows[name]['state1'].numel()+3,dtype=rows[name][key].dtype)
    file=tmp_path/'native-bnb.pt';torch.save(saved,file);saved=torch.load(file,map_location='cpu',weights_only=True)
    options=config(spec=spec_for(model,hybrid=True,parent=target=='parent'),latent_refiner='inherit',
        latent_refiner_width=width,latent_refiner_resize_policy='truncate' if width<6 else 'preserve',
        latent_refiner_training_mode=mode,bundle_vae=True)
    trainer=owner(model);trainer.config=options;trainer.model_path=str(source);trainer.vae=vae;trainer.seed=23
    configure_training_topology(model,options,resuming=True)
    from core.models.moss_image.local_refiner import configure_training,prepare_training
    configure_training(trainer);prepare_training(model)
    assert model.latent_detail_refiner.spec.width==width
    prior=dict(reloaded.named_parameters())
    for name,parameter in model.named_parameters():
        if name in prior and not name.startswith('latent_detail_refiner.'):
            torch.testing.assert_close(parameter,prior[name],rtol=0,atol=0)
    current=optimizer(kind,groups(model,mode,reverse=True),storage)
    baseline=deepcopy(model.state_dict())
    try:
        states=prepare_optimizer(trainer,[current],[saved])
        states=prepare_optimizer_states(trainer,[current],states)
    except ValueError:
        assert not current.state
        for n,v in baseline.items():assert torch.equal(v,model.state_dict()[n])
        raise
    paths=[[trainer._build_ema_param_name_map()[id(p)] for p in g['params']] for g in current.param_groups]
    assert BaseTrainer._load_optimizer_state_by_parameter_name(trainer,current,states[0],states[0]['_sushi_param_names'],paths,'native-bnb.pt')
    active={id(p) for g in current.param_groups for p in g['params']};parked=getattr(trainer,'_local_refiner_parked',{}).get('entries',{})
    compared=0;reset=[]
    for n,p in model.named_parameters():
        name='transformer.'+n
        if name not in rows:assert not current.state.get(p);continue
        row=current.state.get(p) if id(p) in active else parked[name]['state']
        if width!=6 and n.startswith('latent_detail_refiner.'):
            assert not row;reset.append(name);continue
        same(row,rows[name])
        for key,value in row.items():
            if torch.is_tensor(value):assert value.dtype==rows[name][key].dtype and value.device.type=='cpu'
        for key in ('state1','state2'):
            if key in row:torch.testing.assert_close(decoded(row,key),decoded(rows[name],key),rtol=0,atol=0)
        compared+=1
    assert compared+len(reset)==len(rows)
    if width!=6:assert reset
    same(original,old.state_dict()|{'_sushi_opt_class':type(old).__name__,'_sushi_param_names':original['_sushi_param_names']})
    again=optimizer(kind,groups(model,mode),storage);again_paths=[[trainer._build_ema_param_name_map()[id(p)] for p in g['params']] for g in again.param_groups]
    loaded=current.state_dict();loaded['_sushi_param_names']=paths;loaded['_sushi_opt_class']=type(current).__name__
    assert BaseTrainer._load_optimizer_state_by_parameter_name(trainer,again,loaded,paths,again_paths,'ordinary.pt')
    for p,row in current.state.items():same(row,again.state[p])
    for n,v in baseline.items():assert torch.equal(v,model.state_dict()[n])
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('kind',CLASSES)
@pytest.mark.parametrize('mode',['joint','refiner_only'])
@pytest.mark.parametrize('damage',['body','refiner'])
@pytest.mark.parametrize('storage',['quantized','clipped_float'])
def test_moss_bnb_bad_individual_moment_refuses_before_install(tmp_path,kind,mode,damage,storage):
    with pytest.raises(ValueError,match='moment|shape'):
        test_moss_refiner_topology_transport_preserves_native_bnb_state(tmp_path,kind,storage,mode,'hybrid',torch.float32,damage=damage)


@pytest.mark.parametrize('kind',CLASSES)
@pytest.mark.parametrize('storage',['quantized','clipped_float'])
@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
@pytest.mark.parametrize('target',['hybrid','parent'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('width',[4,8])
def test_bnb_width_topology_migration_uses_native_configuration_port(tmp_path,kind,storage,mode,target,dtype,width):
    test_moss_refiner_topology_transport_preserves_native_bnb_state(tmp_path,kind,storage,mode,target,dtype,width=width)


@pytest.mark.parametrize('kind',CLASSES)
@pytest.mark.parametrize('storage',['quantized','clipped_float'])
@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
@pytest.mark.parametrize('width',[4,8])
def test_bnb_bad_resized_refiner_moments_refuse_before_reset(tmp_path,kind,storage,mode,width):
    with pytest.raises(ValueError,match='moment|shape'):
        test_moss_refiner_topology_transport_preserves_native_bnb_state(tmp_path,kind,storage,mode,'parent',torch.float32,
            damage='refiner',width=width)
