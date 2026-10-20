"""CPU packed-state transport; CUDA update kernels and placement remain untested."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from core.models.moss_image import schedule_free as sf
from core.models.moss_image.depth_schedule_free import prepare_transition
from core.training.base_trainer import BaseTrainer
from core.training.optimizers import adamw8bit_ringbuffer as rb
from moss_image_schedule_free_test import same


def fixture(monkeypatch,dtype,target,reverse=False):
    monkeypatch.setattr(rb,'get_extension',lambda:SimpleNamespace(init_quantization_maps=lambda *args:None))
    source_shapes={'transformer.body.weight':(33,17),
        'transformer.rewiring_multiscale.keep.weight':(17,31),
        'transformer.rewiring_multiscale.change.weight':(19,29),
        'transformer.rewiring_multiscale.remove.weight':(23,13)}
    source={name:torch.nn.Parameter(torch.linspace(-.8,.7,torch.tensor(shape).prod().item()).reshape(shape).to(dtype))
        for name,shape in source_shapes.items()}
    names=list(source);groups=[[names[0]],names[1:]]
    old=rb.AdamW8bit_RingBuffer([dict(params=[source[n] for n in g],lr=.003*(i+1)) for i,g in enumerate(groups)],use_8bit=True,schedule_free=True)
    own=SimpleNamespace(optimizer=old,config={},_build_ema_param_name_map=lambda:{id(p):n for n,p in source.items()})
    sf.initialize(own)
    for n,p in source.items():
        z,scale=rb.quantize_blockwise_inplace(p.float()+.13)
        old.state[p]=dict(z=z,exp_avg_sq=torch.arange(p.numel()).remainder(256).to(torch.uint8),
            absmax_z=scale,absmax2=torch.full_like(scale,.07),is_8bit=True)
    old.k=old.step_count=7;old.weight_sum=.0007;old.lr_max=.006
    for i,g in enumerate(old.param_groups):g[sf.GROUP_STATE]=dict(weight_sum=.0003*(i+1),lr_max=g['lr'])
    payload=old.state_dict();payload['_sushi_param_names']=groups;payload['_sushi_opt_class']=type(old).__name__
    live={names[0]:source[names[0]],names[1]:source[names[1]]}
    fresh=[]
    if target=='resize':
        live[names[2]]=torch.nn.Parameter(torch.zeros(7,13,dtype=dtype));fresh.append(names[2].removeprefix('transformer.'))
    new_name='transformer.rewiring_multiscale.fresh.weight'
    live[new_name]=torch.nn.Parameter(torch.full((11,19),.2,dtype=dtype));fresh.append(new_name.removeprefix('transformer.'))
    current=[[names[0]],[n for n in live if n!=names[0]]]
    order=[1,0] if reverse else [0,1]
    opt=rb.AdamW8bit_RingBuffer([dict(params=[live[n] for n in current[i]],lr=old.param_groups[i]['lr']) for i in order],use_8bit=True,schedule_free=True)
    model=torch.nn.Module();model._dit_structure_transition=dict(architecture="moss_image",fresh_parameters=fresh)
    trainer=SimpleNamespace(transformer=model,optimizer=opt,config=dict(optimizer_schedule_free=True),
        _build_ema_param_name_map=lambda:{id(p):n for n,p in live.items()},
        _optimizer_state_entry_fits_param=BaseTrainer._optimizer_state_entry_fits_param)
    sf.initialize(trainer)
    return trainer,payload,{n:list(s) for n,s in source_shapes.items()},live,order


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16,torch.float16])
@pytest.mark.parametrize('target',['flat','resize'])
@pytest.mark.parametrize('reverse',[False,True])
def test_packed_transport_and_preview_preserve_codes_scales_clocks_and_y(tmp_path,monkeypatch,dtype,target,reverse):
    trainer,payload,shapes,live,order=fixture(monkeypatch,dtype,target,reverse)
    original=deepcopy(payload)
    prepare_transition(trainer,payload,7,shapes)
    sf.validate_payload(trainer,payload)
    assert trainer.transformer._dit_structure_transition['schedule_free']['group_sources']==order
    assert len(payload['state'])==2
    for paths,group in zip(payload['_sushi_param_names'],payload['param_groups']):
        for name,number in zip(paths,group['params']):
            old_number=next(k for ns,gs in zip(original['_sushi_param_names'],original['param_groups']) for n,k in zip(ns,gs['params']) if n==name) if name in shapes else None
            if number in payload['state']:same(payload['state'][number],original['state'][old_number])
            else:assert 'rewiring_multiscale.' in name
    file=tmp_path/'optimizer.pt';torch.save(payload,file);loaded=torch.load(file,weights_only=True)
    same(payload,loaded)
    # Only CUDA-only scale placement is substituted; use the real uint8 loader and eval math.
    from core.training.optimizers import host_state_allocator as placement
    native=placement.place_loaded_state_tensor
    monkeypatch.setattr(placement,'place_loaded_state_tensor',lambda opt,p,key,value:value.clone() if placement.is_absmax_key(key) else native(opt,p,key,value))
    trainer.optimizer.load_state_dict(loaded)
    sf.restore_group_averages(trainer,loaded)
    before={n:p.detach().clone() for n,p in live.items()};state=deepcopy(trainer.optimizer.state_dict());rng=torch.get_rng_state().clone()
    qmap=rb.create_quantization_map(signed=True).double()
    with sf.evaluation(trainer):
        for group in trainer.optimizer.param_groups:
            beta=group['betas'][0]
            for p in group['params']:
                name=trainer._build_ema_param_name_map()[id(p)];row=trainer.optimizer.state.get(p)
                if not row:assert torch.equal(p,before[name]);continue
                decoded=torch.stack([qmap[int(code)]*row['absmax_z'][i//256].double() for i,code in enumerate(row['z'])]).reshape(p.shape)
                expected=(before[name].double()-(1-beta)*decoded)/beta
                torch.testing.assert_close(p.double(),expected,rtol=.015 if dtype!=torch.float32 else 2e-6,atol=.004 if dtype!=torch.float32 else 2e-6)
                assert row['z'].dtype==torch.uint8 and row['absmax_z'].dtype==torch.float32
        torch.rand(5)
    for name,p in live.items():assert torch.equal(p,before[name])
    same(state,trainer.optimizer.state_dict());assert torch.equal(rng,torch.get_rng_state())
    assert trainer.optimizer.k==trainer.optimizer.step_count==7 and not torch.cuda.is_initialized()


@pytest.mark.parametrize('damage',['z_stride','variance_stride','scale_stride','negative_scale','nan_scale','scale_dtype','code_dtype','scale_count'])
@pytest.mark.parametrize('removed',[False,True])
def test_packed_source_is_validated_before_discarding_structural_slots(monkeypatch,damage,removed):
    trainer,payload,shapes,live,order=fixture(monkeypatch,torch.float32,'flat')
    row=payload['state'][3 if removed else 0]
    def strided(value):
        storage=torch.zeros(value.numel()*2,dtype=value.dtype);storage[::2]=value;return storage[::2]
    if damage=='z_stride':row['z']=strided(row['z'])
    elif damage=='variance_stride':row['exp_avg_sq']=strided(row['exp_avg_sq'])
    elif damage=='scale_stride':row['absmax_z']=strided(row['absmax_z'])
    elif damage=='negative_scale':row['absmax2'][0]=-1
    elif damage=='nan_scale':row['absmax_z'][0]=float('nan')
    elif damage=='scale_dtype':row['absmax_z']=row['absmax_z'].half()
    elif damage=='code_dtype':row['z']=row['z'].float()
    else:row['absmax2']=row['absmax2'][:-1]
    with pytest.raises(ValueError,match='Schedule-Free'):prepare_transition(trainer,payload,7,shapes)
    assert not trainer.optimizer.state and not torch.cuda.is_initialized()
