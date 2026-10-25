"""Forward, metadata and continuation gates for the explicit coarse branch scalar."""
import copy
from types import SimpleNamespace
import pytest
import torch
from torch.nn import functional as F
from multiscale_test_models import source
from core.depth.conversion import construct
from core.rewiring.multiscale import FineResNet, install, DetailStage
from core.rewiring.multiscale_spec import coarse_scale, override_coarse_scale, same_except_coarse_scale
from core.rewiring.spec import validate_spec, checkpoint_metadata, read_checkpoint_metadata

@pytest.mark.parametrize('value',[None,True,False,0,-1,1e-7,1.1,float('inf'),float('nan'),'0.01'])
def test_invalid_scalar_refused(value):
    with pytest.raises(ValueError):coarse_scale({'coarse_scale':value})

@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_identity_matches_legacy_forward_exactly(dtype):
    torch.manual_seed(185)
    module=FineResNet(12,8).to(dtype)
    torch.nn.init.normal_(module.conv2.weight,std=.02)
    f=torch.randn(2,8,8,8,dtype=dtype);c=torch.randn(2,12,4,4,dtype=dtype);t=torch.randn(2,12,dtype=dtype)
    value=module.conv1(F.silu(module.normalize(module.norm1,f)))
    semantic=F.interpolate(module.coarse(c),size=f.shape[-2:],mode='nearest')
    time=module.condition(F.silu(t))[:,:,None,None]
    old=f+module.conv2(F.silu(module.normalize(module.norm2,value+semantic+time)))
    torch.testing.assert_close(module(f,c,t),old,atol=0,rtol=0)
    module.coarse_scale=.01
    changed=module(f,c,t)
    assert not torch.equal(changed,old)
    changed.float().square().mean().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in module.parameters())

def equipped():
    teacher,forward=source(hybrid=True)
    student,_=construct(teacher,'anima',dict(remove=[],insert=[],multiscale_regions=[dict(region='middle',width=8)]))
    return student,forward

def test_explicit_scale_roundtrip_and_reinstall_preserve_parameter_identity():
    model,_=equipped();base=model._residual_unet_spec
    config={'training_method':'full_finetune','multiscale_coarse_scale':.01}
    spec=override_coarse_scale(base,config)
    assert base['multiscale_regions']==[{'region':'middle','width':8}]
    assert same_except_coarse_scale(spec,base)
    assert read_checkpoint_metadata(checkpoint_metadata(spec))==spec
    params={n:id(p) for n,p in model.named_parameters()}
    install(model,spec)
    assert all(s.coarse_scale==.01 for s in model.rewiring_multiscale.regions['middle'].steps.values())
    assert {n:id(p) for n,p in model.named_parameters()}==params
    install(model,base)
    assert all(s.coarse_scale==1 for s in model.rewiring_multiscale.regions['middle'].steps.values())

def test_inherit_is_untouched_and_other_graphs_are_refused():
    model,_=equipped();spec=model._residual_unet_spec
    assert override_coarse_scale(spec,{}) is spec
    assert override_coarse_scale(spec,{'multiscale_coarse_scale':None}) is spec
    for bad in (None,dict(spec,multiscale_regions=[])):
        with pytest.raises(ValueError,match='installed'):override_coarse_scale(bad,{'training_method':'full','multiscale_coarse_scale':.01})
    with pytest.raises(ValueError,match='Full'):override_coarse_scale(spec,{'training_method':'lora','multiscale_coarse_scale':.01})
    edited=copy.deepcopy(spec);edited['multiscale_regions'][0]['width']=9
    assert not same_except_coarse_scale(spec,edited)

def test_nonunit_checkpointed_backward_matches_eager():
    torch.manual_seed(186)
    a=DetailStage({'start_block':2,'end_block':3},12,8)
    a.steps['2'].coarse_scale=.01
    torch.nn.init.normal_(a.steps['2'].conv2.weight,std=.03)
    b=copy.deepcopy(a);f=torch.randn(2,8,8,8);h=torch.randn(2,16,12);t=torch.randn(2,12)
    for module,checkpoint in ((a,False),(b,True)):
        module.step(2,f,h,t,checkpoint=checkpoint).square().mean().backward()
    for x,y in zip(a.parameters(),b.parameters()):
        if x.grad is None:assert y.grad is None
        else:torch.testing.assert_close(x.grad,y.grad,atol=0,rtol=0)

def test_full_runtime_override_admission_and_inheritance():
    from core.models.anima.residual_unet import configure_training_topology
    model,_=equipped();ids=[id(p) for p in model.parameters()]
    config={'training_method':'full_finetune','multiscale_coarse_scale':.01}
    configure_training_topology(model,config,resuming=True)
    assert model._residual_unet_spec['multiscale_regions'][0]['coarse_scale']==.01
    assert [id(p) for p in model.parameters()]==ids
    configure_training_topology(model,config,resuming=True)
    assert [id(p) for p in model.parameters()]==ids

def test_scale_only_refuses_unnamed_or_missing_optimizer_state():
    from core.training.multiscale_optimizer import validate_saved_optimizer
    trainer=SimpleNamespace(config={'multiscale_coarse_scale':.01})
    opt=torch.optim.AdamW([torch.nn.Parameter(torch.ones(2))])
    with pytest.raises(ValueError,match='same saved'):validate_saved_optimizer(trainer,opt,{})
    with pytest.raises(ValueError,match='complete'):validate_saved_optimizer(trainer,opt,{'_sushi_opt_class':'AdamW','state':{0:{'step':1}}})

@pytest.mark.parametrize('value',[None,.01,1.])
def test_public_contract_and_real_yaml(value):
    from api.routes import TrainingRunCreateRequest
    from core.training.training_config import TrainingConfigGenerator as C
    import yaml
    request=TrainingRunCreateRequest(training_method='full_finetune',base_model_path='base.safetensors',multiscale_coarse_scale=value)
    assert request.multiscale_coarse_scale==value
    text=C.generate_full_finetune_config(dict(total_steps=2,multiscale_coarse_scale=value),
        run_name='scale-test',base_model_path='base.safetensors',output_dir='output',dataset_path='data')
    train=yaml.safe_load(text)['config']['process'][0]['train']
    assert ('multiscale_coarse_scale' not in train) if value is None else train['multiscale_coarse_scale']==value

@pytest.mark.parametrize('value',[True,'0.01',0,-1,1e-7,1.1,float('inf'),float('nan')])
def test_public_rejects_invalid_scalar(value):
    from api.routes import TrainingRunCreateRequest
    with pytest.raises(ValueError):TrainingRunCreateRequest(training_method='full_finetune',base_model_path='base.safetensors',multiscale_coarse_scale=value)

def test_actual_native_checkpoint_reload_keeps_scale_and_forward(tmp_path):
    from safetensors.torch import save_file
    from core.models.anima.residual_unet import restore_topology,model_topology_metadata
    from core.models.anima.anima_loader import load_anima_dit
    from core.depth.ports import port_for
    from core.rewiring.spec import canonical_json
    model,forward=equipped()
    spec=override_coarse_scale(model._residual_unet_spec,{'training_method':'full','multiscale_coarse_scale':.01})
    restore_topology(model,spec)
    for stage in model.rewiring_multiscale.regions['middle'].steps.values():
        torch.nn.init.normal_(stage.conv2.weight,std=.02)
    model.eval();path=tmp_path/'scaled.safetensors'
    save_file(model.state_dict(),str(path),metadata=dict(transformer_config=canonical_json(port_for('anima').config(model)),**model_topology_metadata(model)))
    loaded=load_anima_dit(str(path),device='cpu',dtype=torch.float32).eval()
    assert loaded._residual_unet_spec==spec
    assert all(step.coarse_scale==.01 for step in loaded.rewiring_multiscale.regions['middle'].steps.values())
    assert set(loaded.state_dict())==set(model.state_dict())
    from core.models.anima.anima_attention import set_attention_backend
    from core.attention import AttentionMode
    for network in (loaded,model):
        set_attention_backend(network,'native',AttentionMode.INFERENCE)
        for parameter in network.parameters():parameter.data=parameter.data.clone()
    assert all(torch.equal(value,loaded.state_dict()[name]) for name,value in model.state_dict().items())
    with torch.no_grad():torch.testing.assert_close(forward(loaded),forward(model),atol=0,rtol=0)

def test_clearing_override_inherits_scale_through_legacy_explicit_spec():
    from core.models.anima.residual_unet import configure_training_topology
    model,_=equipped();legacy=copy.deepcopy(model._residual_unet_spec)
    config={'training_method':'full','multiscale_coarse_scale':.01,'dit_rewiring_spec':legacy}
    configure_training_topology(model,config,resuming=True)
    config.update(multiscale_coarse_scale=None,dit_rewiring_spec=legacy)
    configure_training_topology(model,config,resuming=True)
    assert model._residual_unet_spec['multiscale_regions'][0]['coarse_scale']==.01
    explicit=copy.deepcopy(legacy);explicit['multiscale_regions'][0]['coarse_scale']=1.
    config['dit_rewiring_spec']=explicit
    with pytest.raises(ValueError,match='Explicit inherited'):configure_training_topology(model,config,resuming=True)

def test_probe_accepts_real_batched_encoder_per_item_contract():
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
    from probe_cnn_scale_epsilon import singleton_condition
    raw={'prompt_embeds':torch.randn(7,1024),'source_mask':torch.ones(7),'t5_input_ids':torch.zeros(5,dtype=torch.long),'t5_attn_mask':torch.ones(5)}
    batched=singleton_condition(raw)
    assert batched['prompt_embeds'].shape==(1,7,1024) and batched['t5_input_ids'].shape==(1,5)
    assert singleton_condition(batched)['prompt_embeds'] is batched['prompt_embeds']
    with pytest.raises(ValueError):singleton_condition(dict(batched,t5_input_ids=torch.zeros(2,5,dtype=torch.long)))

def test_explicit_scale_is_logged_for_production_admission(capsys):
    from core.models.anima.residual_unet import configure_training_topology
    model,_=equipped()
    configure_training_topology(model,{'training_method':'full','multiscale_coarse_scale':.01},resuming=True)
    assert 'Multiscale coarse scale=0.01: 1 region(s)' in capsys.readouterr().out
