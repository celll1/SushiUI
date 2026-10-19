"""Native depth surgery, local repair, topology and named-state continuity."""
from copy import deepcopy

import pytest
import torch

from core.depth.conversion import construct, preview
from core.depth.examples import capture, evaluate
from core.depth.fitting import fit
from core.depth.optimizer import remap_ema, remap_named_optimizer
from core.depth.ports import port_for
from anima_token_lift_training_test import tiny, topology
from anima_local_refiner_test import call


def options(**kwargs):
    from api.param_defaults import DEPTH_CONVERSION_DEFAULTS
    return dict(deepcopy(DEPTH_CONVERSION_DEFAULTS), **kwargs)


def native_call(model, args, kwargs):
    return model(*args, **kwargs)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('rewired', [False, True])
def test_identity_addition_preserves_real_anima_and_has_gradients(dtype, rewired):
    from core.models.anima.residual_unet import restore_topology
    torch.manual_seed(7)
    model = tiny(dtype=dtype, aligned=False)
    for block in model.blocks:
        for name, p in block.named_parameters():
            if name.startswith('adaln_'):
                torch.nn.init.normal_(p, std=.12)
    if rewired:
        restore_topology(model, topology(model, legacy=True))
    before = deepcopy(model.state_dict())
    student, plan = construct(model, 'anima', dict(remove=[], insert=[dict(before=3, donor=2, count=2)]))
    x, t, text = torch.randn(1,2,1,8,8).to(dtype), torch.tensor([.4]).to(dtype), torch.randn(1,3,12).to(dtype)
    with torch.no_grad():
        torch.testing.assert_close(call(student,x,t,text), call(model,x,t,text), atol=0, rtol=0)
    assert len(student.blocks) == 8 and student.num_blocks == 8
    assert all(torch.equal(value, model.state_dict()[key]) for key,value in before.items())
    call(student,x,t,text).float().square().mean().backward()
    assert student.blocks[3].self_attn.output_proj.weight.grad.abs().sum() > 0
    assert model.blocks[3].self_attn.output_proj.weight.grad is None
    assert plan['parameter_map']['blocks.3.mlp.layer2.weight'] == 'blocks.5.mlp.layer2.weight'


def test_delete_rebases_hybrid_and_rejects_owned_endpoints():
    from core.models.anima.residual_unet import restore_topology
    from core.rewiring.hybrid_spec import default_hybrid_spec
    model=tiny(aligned=False)
    spec=default_hybrid_spec(topology(model,legacy=True),{'main':24})
    restore_topology(model,spec)
    protected={i[k] for i in spec['skips'] for k in ('source_after','destination_before')}
    index=next(i for i in (2,3,4) if i not in protected)
    student,plan=construct(model,'anima',dict(remove=[index],insert=[]))
    assert len(student.blocks)==5
    assert student.rewiring_modules.declaration==plan['target_topology']
    assert plan['target_topology']['regions'][0]['end_block']==4
    for index in protected:
        with pytest.raises(ValueError,match='endpoint'):
            preview(model,'anima',dict(remove=[index],insert=[]))


def test_legacy_parent_copy_preserves_output():
    from dit_structure_transition_test import config
    from core.models.anima.residual_unet import configure_training_topology
    model=tiny()
    configure_training_topology(model,config('preserve_nd',topology(model)),resuming=True)
    model._dit_structure_transition={'historical':True}
    student,plan=construct(model,'anima',dict(remove=[],insert=[dict(before=3,donor=2,count=1)]))
    assert not hasattr(student,'_dit_structure_transition') and model._dit_structure_transition=={'historical':True}
    x,t,text=torch.randn(1,4,1,8,8),torch.tensor([.4]),torch.randn(1,3,12)
    with torch.no_grad():
        torch.testing.assert_close(call(student,x,t,text),call(model,x,t,text),atol=3e-5,rtol=3e-5)


@pytest.mark.parametrize('parent',[False,True])
def test_hybrid_and_common_parent_hooks_preserve_private_identity(parent):
    from hybrid_qwen_test import model_and_spec,_forward
    from core.models.qwen_image_21.residual_unet import restore_topology
    from core.models.components.parent_grid import ParentGrid
    model,hybrid,base=model_and_spec()
    spec=dict(base,regions=[],parent_grid=ParentGrid(16,32).declaration()) if parent else hybrid
    restore_topology(model,spec)
    if parent:assert model._parent_grid_hooks
    grid=torch.randn(1,8,12,8)
    student,plan=construct(model,'qwen_image_21',dict(remove=[],insert=[dict(before=3,donor=2,count=1)]))
    with torch.no_grad():
        torch.testing.assert_close(_forward(student,grid),_forward(model,grid),atol=0,rtol=0)
    if parent:
        assert student._parent_grid_hooks is not model._parent_grid_hooks
        assert all(a.id!=b.id for a,b in zip(student._parent_grid_hooks,model._parent_grid_hooks))


@pytest.mark.parametrize('operations', [dict(remove=[True],insert=[]),dict(remove=[0,0],insert=[]),
    dict(remove=list(range(6)),insert=[]),dict(remove=[],insert=[]),
    dict(remove=[],insert=[dict(before=99,donor=2,count=1)])])
def test_invalid_plan_does_not_mutate_source(operations):
    model=tiny(aligned=False)
    before=deepcopy(model.state_dict())
    with pytest.raises(ValueError):construct(model,'anima',operations)
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in before.items())


def test_capture_evaluation_and_cancellation_do_not_leave_hooks():
    model=torch.nn.Linear(3,3)
    with capture(model,limit=4,max_bytes=10000,seed=4) as rows:
        for _ in range(12):model(torch.randn(2,3))
    assert len(rows)==4 and {1,12} <= {r['ordinal'] for r in rows}
    assert not model._forward_hooks
    metrics=evaluate(model,rows,native_call)
    assert metrics['all']['mse']==0 and 'early' in metrics and 'late' in metrics
    with pytest.raises(ValueError,match='budget'):
        with capture(model,limit=4,max_bytes=1,seed=4):model(torch.ones(2,3))
    assert not model._forward_hooks


def test_named_optimizer_and_ema_survive_index_shifts():
    model=tiny(aligned=False)
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    for p in model.parameters():p.grad=torch.ones_like(p)
    opt.step();opt.zero_grad(set_to_none=True)
    state=deepcopy(opt.state_dict())
    source_names={id(p):'transformer.'+n for n,p in model.named_parameters()}
    state['_sushi_param_names']=[[source_names[id(p)] for p in group['params']] for group in opt.param_groups]
    state['_sushi_opt_class']='AdamW'
    student,plan=construct(model,'anima',dict(remove=[2],insert=[dict(before=4,donor=4,count=1)]))
    mapped=remap_named_optimizer(state,plan,prefix='transformer.')
    old='transformer.blocks.3.mlp.layer2.weight';new='transformer.blocks.2.mlp.layer2.weight'
    key=state['param_groups'][0]['params'][state['_sushi_param_names'][0].index(old)]
    assert new in mapped['_sushi_param_names'][0]
    assert torch.equal(mapped['state'][key]['exp_avg'],state['state'][key]['exp_avg'])
    shadow={name:p.detach().clone() for name,p in model.named_parameters()}
    ema=remap_ema(shadow,plan,dict(student.named_parameters()))
    assert torch.equal(ema['blocks.2.mlp.layer2.weight'],shadow['blocks.3.mlp.layer2.weight'])
    assert set(ema)==set(dict(student.named_parameters()))
    plan['fitted_parameters']=['blocks.2.mlp.layer2.weight']
    assert key not in remap_named_optimizer(state,plan,prefix='transformer.')['state']


def test_converted_named_state_loads_through_normal_trainer_and_updates():
    from types import SimpleNamespace
    from core.training.base_trainer import BaseTrainer
    source=tiny(aligned=False)
    optimizer=torch.optim.AdamW(source.parameters(),lr=.001)
    for p in source.parameters():p.grad=torch.ones_like(p)
    optimizer.step();optimizer.zero_grad(set_to_none=True)
    saved=optimizer.state_dict()
    saved['_sushi_param_names']=[[name for name,_ in source.named_parameters()]]
    saved['_sushi_opt_class']='AdamW'
    student,plan=construct(source,'anima',dict(remove=[2],insert=[dict(before=4,donor=4,count=1)]))
    mapped=remap_named_optimizer(saved,plan)
    live=torch.optim.AdamW(student.parameters(),lr=.001)
    trainer=SimpleNamespace(log_prefix='[Depth test]',
        _optimizer_state_entry_fits_param=BaseTrainer._optimizer_state_entry_fits_param)
    assert BaseTrainer._load_optimizer_state_by_parameter_name(trainer,live,mapped,
        mapped['_sushi_param_names'],[[name for name,_ in student.named_parameters()]],'depth test')
    retained=student.blocks[2].mlp.layer2.weight
    assert int(live.state[retained]['step'])==1
    assert not live.state[student.blocks[3].mlp.layer2.weight]
    for parameter in student.parameters():parameter.grad=torch.ones_like(parameter)
    live.step()
    assert int(live.state[retained]['step'])==2


@pytest.mark.parametrize('scope',['local','all'])
def test_local_global_fit_uses_only_private_blocks_and_holdout_gate(scope):
    torch.manual_seed(63)
    model=tiny(aligned=False)
    for block in model.blocks:
        for name,p in block.named_parameters():
            if name.startswith('adaln_'):torch.nn.init.normal_(p,std=.12)
    rows=[]
    for index in range(8):
        x,t,text=torch.randn(1,2,1,4,4),torch.tensor([.1+.1*index]),torch.randn(1,3,12)
        kwargs=dict(x=x,timesteps=t,context=text,padding_mask=x.new_zeros(1,1,4,4))
        with torch.no_grad():target=model(**kwargs).detach()
        rows.append(dict(args=(),kwargs=kwargs,target=target,prompt=int(index>=6),fraction=index/7))
    before=deepcopy(model.state_dict())
    student,plan=construct(model,'anima',dict(remove=[2],insert=[]))
    fit(model,student,plan,rows[:6],rows[6:],options(local_updates=12,global_updates=24,
        learning_rate=.001,max_relative_rms=10,global_scope=scope),native_call)
    assert plan['metrics']['after']['all']['mse'] < plan['metrics']['before']['all']['mse']
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in before.items())
    assert plan['fitted_parameters'] and all(n.startswith('blocks.') for n in plan['fitted_parameters'])
    if scope=='local':
        assert all(n.startswith(('blocks.1.','blocks.2.')) for n in plan['fitted_parameters'])
        assert torch.equal(student.blocks[0].mlp.layer2.weight,model.blocks[0].mlp.layer2.weight)
    student,plan=construct(model,'anima',dict(remove=[2],insert=[]))
    with pytest.raises(ValueError,match='tolerance'):
        fit(model,student,plan,rows[:6],rows[6:],options(local_updates=0,global_updates=0,
            max_relative_rms=0),native_call)
def test_bf16_repair_updates_use_fp32_moments_and_stochastic_writeback():
    from core.depth.repair_optimizer import StochasticAdamW
    torch.manual_seed(41)
    parameter=torch.nn.Parameter(torch.ones(8192,dtype=torch.bfloat16))
    optimizer=StochasticAdamW([parameter],lr=1e-4,weight_decay=0.)
    parameter.grad=torch.ones_like(parameter)
    optimizer.step()
    assert parameter.dtype==torch.bfloat16 and (parameter<1).any()
    assert optimizer.state[parameter]['exp_avg'].dtype==torch.float32
    assert optimizer.state[parameter]['exp_avg_sq'].dtype==torch.float32
    assert abs(float(parameter.float().mean())-(1.-1e-4))<2e-5
