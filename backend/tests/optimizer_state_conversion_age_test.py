"""Supported packed format migrations must preserve each owner's age."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
import bitsandbytes as bnb
from core.training.optimizers import adamw8bit_ringbuffer as rb
from core.training.optimizers import lion8bit_ringbuffer as lion
from core.training.optimizers.optimizer_state_convert import maybe_convert_optimizer_state,detect_state_format


def fixture(monkeypatch,algorithm,direction,mixed,legacy=False,parameters=None):
    monkeypatch.setattr(rb,'get_extension',lambda:SimpleNamespace(init_quantization_maps=lambda *a:None))
    monkeypatch.setattr(lion,'get_extension',lambda:SimpleNamespace(init_quantization_maps=lambda *a:None))
    parameters=parameters or [torch.nn.Parameter(torch.ones(n)) for n in ([8,300,400] if mixed else [300,400])]
    ages=[2,7,3] if mixed else [7,3]
    bnb_class=bnb.optim.AdamW8bit if algorithm=='adamw' else bnb.optim.Lion8bit
    rb_class=rb.AdamW8bit_RingBuffer if algorithm=='adamw' else lion.Lion8bit_RingBuffer
    if direction=='bnb_to_rb':
        source=bnb_class(parameters,min_8bit_size=64)
        for index,(p,age) in enumerate(zip(parameters,ages)):
            source.init_state(source.param_groups[0],p,0,index);source.state[p]['step']=age
            for key in ('state1','state2'):
                if key in source.state[p]:
                    value=source.state[p][key]
                    if value.dtype==torch.uint8:value.copy_((torch.arange(p.numel())*(1 if key=='state1' else 3)+index).remainder(256).reshape_as(value).to(torch.uint8))
            for key in ('absmax1','absmax2'):
                if key in source.state[p]:source.state[p][key].fill_(.125 if key=='absmax1' else .25)
        target=rb_class(parameters,use_8bit=True)
    else:
        source=rb_class(parameters,use_8bit=True);source.step_count=11
        for p,age in zip(parameters,ages):
            packed=p.numel()>64
            first=torch.arange(p.numel()).remainder(256).to(torch.uint8).reshape_as(p) if packed else torch.zeros_like(p)
            row=dict(exp_avg=first,is_8bit=packed)
            if not legacy:row['step']=age
            if algorithm=='adamw':
                row['exp_avg_sq']=first.roll(3) if packed else first.clone()
                if packed:row.update(absmax1=torch.ones((p.numel()+255)//256),absmax2=torch.ones((p.numel()+255)//256))
            elif packed:row['absmax']=torch.ones((p.numel()+255)//256)
            source.state[p]=row
        target=bnb_class(parameters,min_8bit_size=64)
    saved=source.state_dict();saved['_sushi_opt_class']=type(source).__name__
    # Lion has no native global counter; this explicit legacy hint is synthetic.
    if direction=='rb_to_bnb':saved['step_count']=11
    saved['_sushi_param_names']=[[f'transformer.owner{i}' for i in range(len(parameters))]]
    return saved,target,ages


CASES=[(direction,mixed,legacy) for direction in ('bnb_to_rb','rb_to_bnb') for mixed in (False,True)
    for legacy in ([False,True] if direction=='rb_to_bnb' else [False])]


@pytest.mark.parametrize('algorithm',['adamw','lion'])
@pytest.mark.parametrize('direction,mixed,legacy',CASES)
def test_conversion_preserves_owner_ages_and_packed_payload(monkeypatch,algorithm,direction,mixed,legacy):
    saved,target,ages=fixture(monkeypatch,algorithm,direction,mixed,legacy);before=deepcopy(saved)
    assert detect_state_format(saved)==('bnb_' if direction=='bnb_to_rb' else 'rb_')+algorithm+'8bit'
    result,carry=maybe_convert_optimizer_state(saved,target)
    assert result is not None
    expected_carry=11 if direction=='rb_to_bnb' else max(ages)
    assert carry==expected_carry
    assert result['_sushi_param_names']==saved['_sushi_param_names']
    assert result['param_groups']==saved['param_groups']
    for number,age in enumerate(ages):
        if mixed and number==0:
            assert number not in result['state'];continue
        row=result['state'][number];assert row['step']==(11 if legacy else age)
        source=saved['state'][number]
        a,b=('state1','exp_avg') if direction=='bnb_to_rb' else ('exp_avg','state1')
        assert torch.equal(source[a],row[b]) and row[b].dtype==torch.uint8
        if algorithm=='adamw':
            a,b=('state2','exp_avg_sq') if direction=='bnb_to_rb' else ('exp_avg_sq','state2')
            assert torch.equal(source[a],row[b])
        if algorithm=='adamw':
            for key in ('absmax1','absmax2'):assert torch.equal(source[key],row[key])
        else:
            a,b=('absmax1','absmax') if direction=='bnb_to_rb' else ('absmax','absmax1')
            assert torch.equal(source[a],row[b])
    if direction=='bnb_to_rb':assert result['step_count']==carry
    for number,row in saved['state'].items():
        for key,value in row.items():
            if torch.is_tensor(value):assert torch.equal(value,before['state'][number][key])
            else:assert value==before['state'][number][key]
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('direction',['bnb_to_rb','rb_to_bnb'])
@pytest.mark.parametrize('value',[-1,1.5,True,float('nan'),float('inf'),'7',torch.tensor([1,2])])
def test_invalid_owner_age_refuses_conversion(monkeypatch,direction,value):
    saved,target,_=fixture(monkeypatch,'adamw',direction,False)
    saved['state'][0]['step']=value
    assert maybe_convert_optimizer_state(saved,target)==(None,0)


class Loader:
    from core.training.base_trainer import BaseTrainer as _base
    _load_optimizer_state_by_parameter_name=_base._load_optimizer_state_by_parameter_name
    _remap_optimizer_state_by_group_prefix=_base._remap_optimizer_state_by_group_prefix
    _optimizer_state_entry_fits_param=staticmethod(_base._optimizer_state_entry_fits_param)
    _load_one_optimizer_state=_base._load_one_optimizer_state
    log_prefix='[conversion-test]'
    device=torch.device('cpu')
    optimizer_state_host_resident=False


@pytest.mark.parametrize('algorithm',['adamw','lion'])
@pytest.mark.parametrize('direction',['bnb_to_rb','rb_to_bnb'])
def test_real_moss_named_loader_preserves_owner_age_and_codes(monkeypatch,algorithm,direction):
    from moss_image_structure_transition_test import tiny
    from core.training.optimizers import host_state_allocator
    # Symbolic CPU placement replaces CUDA-only scale placement, not optimizer loading.
    monkeypatch.setattr(host_state_allocator,'place_loaded_state_tensor',
        lambda optimizer,param,key,value:value.to(param.device))
    model=tiny();owners=[(n,p) for n,p in model.named_parameters() if p.numel()>256][:2]
    saved,target,ages=fixture(monkeypatch,algorithm,direction,False,parameters=[p for _,p in owners])
    saved['_sushi_param_names']=[['transformer.'+n for n,_ in owners]]
    expected,_=maybe_convert_optimizer_state(saved,target)
    target.param_groups[0]['params'].reverse()
    trainer=Loader();trainer.transformer=model
    trainer._build_ema_param_name_map=lambda:{id(p):'transformer.'+n for n,p in model.named_parameters()}
    before=deepcopy(model.state_dict())
    assert trainer._load_one_optimizer_state(target,saved,'test.pt')
    for i,(_,p) in enumerate(owners):
        assert target.state[p]['step']==ages[i]
        for key,value in expected['state'][i].items():
            if torch.is_tensor(value):assert torch.equal(target.state[p][key],value)
    for key,value in before.items():assert torch.equal(model.state_dict()[key],value)
    if direction=='bnb_to_rb':assert target.step_count==max(ages)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('direction',['bnb_to_rb','rb_to_bnb'])
@pytest.mark.parametrize('failure',['invalid_age','missing_second_moment','all_float'])
@pytest.mark.parametrize('transitioning',[False,True])
def test_failed_foreign_conversion_never_reaches_native_loader(monkeypatch,direction,failure,transitioning):
    saved,target,_=fixture(monkeypatch,'adamw',direction,False)
    saved.pop('_sushi_param_names')
    if failure=='invalid_age':saved['state'][0]['step']=-1
    elif failure=='missing_second_moment':saved['state'][0].pop('state2' if direction=='bnb_to_rb' else 'exp_avg_sq')
    else:
        for row in saved['state'].values():
            for key in ('state1','state2','exp_avg','exp_avg_sq'):
                if key in row:row[key]=row[key].float()
    monkeypatch.setattr(target,'load_state_dict',lambda *a,**kw:pytest.fail('Foreign layout reached native loader'))
    trainer=Loader()
    if transitioning:
        trainer.transformer=SimpleNamespace(_dit_structure_transition={'architecture':'moss_image'})
        with pytest.raises(RuntimeError,match='Structural continuation refuses an optimizer reset') as error:
            trainer._load_one_optimizer_state(target,saved,'invalid.pt')
        assert isinstance(error.value.__cause__,ValueError)
        assert 'valid optimizer format conversion' in str(error.value.__cause__)
    else:assert trainer._load_one_optimizer_state(target,saved,'invalid.pt') is False
    assert not target.state
